"""A CARLA session that always cleans up after itself."""

from __future__ import annotations

import logging
import queue
from types import TracebackType

import carla
import numpy as np

from src.sim.config import CameraConfig, SimConfig, town_of
from src.sim.images import bgra_to_bgr
from src.sim.sync import wait_for_frame

log = logging.getLogger(__name__)

OUR_ACTOR_TYPES = ("vehicle.", "walker.", "controller.", "sensor.")


def find_spawned_actors(world: carla.World) -> list[carla.Actor]:
    """Vehicles, walkers and sensors on the server.

    The actor list is only refreshed by a simulation step, so this takes one.
    """
    if world.get_settings().synchronous_mode:
        world.tick()
    else:
        world.wait_for_tick(10.0)
    return [a for a in world.get_actors() if a.type_id.startswith(OUR_ACTOR_TYPES)]


class Camera:
    """An RGB camera whose images are matched to simulation steps."""

    def __init__(self, actor: carla.Sensor, timeout_s: float) -> None:
        self.actor = actor
        self._timeout_s = timeout_s
        self._queue: queue.Queue[carla.Image] = queue.Queue()
        actor.listen(self._queue.put)

    def read(self, frame: int) -> np.ndarray:
        image = wait_for_frame(self._queue, frame, self._timeout_s)
        return bgra_to_bgr(image.raw_data, image.width, image.height)


class CarlaSession:
    """Connect, switch to synchronous mode, and undo everything on exit.

    Use it in a `with` block. Exit runs after normal completion, exceptions and
    Ctrl+C, so the server is never left waiting for a tick.
    """

    def __init__(self, config: SimConfig) -> None:
        self.config = config
        self.client = carla.Client(config.server.host, config.server.port)
        self.client.set_timeout(config.server.timeout_s)
        self._actors: list[carla.Actor] = []
        self._original: carla.WorldSettings | None = None
        self.world: carla.World

    def __enter__(self) -> CarlaSession:
        client_v, server_v = self.client.get_client_version(), self.client.get_server_version()
        if client_v != server_v:
            raise RuntimeError(f"version mismatch: client {client_v}, server {server_v}")
        log.info("Connected to CARLA %s", server_v)
        try:
            self._prepare_world()
        except BaseException:
            self.close()  # __exit__ is not called when __enter__ fails
            raise
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    def _prepare_world(self) -> None:
        cfg = self.config.world
        self.world = self.client.get_world()
        running = town_of(self.world.get_map().name)
        if running != cfg.town:
            # Switching towns inside a running server can crash it at Low quality.
            raise RuntimeError(f"CARLA is running {running}, not {cfg.town}. Close it and run "
                               f"scripts/start_carla.py --town {cfg.town}")
        self._original = self.world.get_settings()
        if self._original.synchronous_mode:
            # A killed script left this behind. Restoring it would freeze the server.
            log.warning("Server was left in synchronous mode; it will be reset on exit")
            self._original.synchronous_mode = False
            self._original.fixed_delta_seconds = None
        settings = self.world.get_settings()
        settings.synchronous_mode = True
        settings.fixed_delta_seconds = cfg.fixed_delta_s
        self.world.apply_settings(settings)
        self._remove_leftovers()

    def _remove_leftovers(self) -> None:
        """Remove actors from a script that was killed. This project owns the server."""
        leftovers = find_spawned_actors(self.world)
        for actor in sorted(leftovers, key=lambda a: not a.type_id.startswith("sensor.")):
            actor.destroy()
        if leftovers:
            self.world.tick()
            log.warning("Removed %d actors left by an earlier script", len(leftovers))

    def tick(self) -> int:
        """Advance one step and return its frame number."""
        return self.world.tick()

    def spawn_ego(self) -> carla.Vehicle:
        cfg = self.config.ego
        blueprint = self.world.get_blueprint_library().find(cfg.blueprint)
        blueprint.set_attribute("role_name", "hero")
        points = self.world.get_map().get_spawn_points()
        if not 0 <= cfg.spawn_index < len(points):
            raise ValueError(f"spawn_index must be 0..{len(points) - 1}, got {cfg.spawn_index}")
        vehicle = self.world.spawn_actor(blueprint, points[cfg.spawn_index])
        self._actors.append(vehicle)
        log.info("Spawned %s (id %d)", vehicle.type_id, vehicle.id)
        return vehicle

    def try_spawn(
        self,
        blueprint: carla.ActorBlueprint,
        pose: carla.Transform,
        attach_to: carla.Actor | None = None,
    ) -> carla.Actor | None:
        """Spawn an actor that will be cleaned up, or return None if it is blocked."""
        actor = self.world.try_spawn_actor(blueprint, pose, attach_to=attach_to)
        if actor is not None:
            self._actors.append(actor)
        return actor

    def attach_camera(
        self, vehicle: carla.Vehicle, cfg: CameraConfig, kind: str = "rgb"
    ) -> Camera:
        """Attach a camera. `kind` is a CARLA camera name such as 'rgb'."""
        blueprint = self.world.get_blueprint_library().find(f"sensor.camera.{kind}")
        blueprint.set_attribute("image_size_x", str(cfg.width))
        blueprint.set_attribute("image_size_y", str(cfg.height))
        blueprint.set_attribute("fov", str(cfg.fov_deg))
        pose = carla.Transform(
            carla.Location(x=cfg.x, y=cfg.y, z=cfg.z), carla.Rotation(pitch=cfg.pitch_deg)
        )
        actor = self.world.spawn_actor(blueprint, pose, attach_to=vehicle)
        self._actors.append(actor)
        return Camera(actor, self.config.server.sensor_timeout_s)

    def close(self) -> None:
        """Remove our actors and restore the settings. Safe to call twice."""
        actors, self._actors = self._actors[::-1], []  # sensors before their car
        for actor in actors:
            try:
                if isinstance(actor, (carla.Sensor, carla.WalkerAIController)):
                    actor.stop()
            except RuntimeError as error:
                log.debug("Could not stop an actor: %s", error)
        if actors:
            # One batch ignores actors that CARLA has already removed itself, such as
            # walkers that were hit and cars that got stuck.
            try:
                self.client.apply_batch_sync(
                    [carla.command.DestroyActor(actor.id) for actor in actors], False
                )
            except RuntimeError:
                log.exception("Could not remove the actors")
        original, self._original = self._original, None
        if original is not None:
            try:
                if actors:
                    self.world.tick()  # let the server process the removals
                    ours = {actor.id for actor in actors}
                    left = [a.id for a in self.world.get_actors() if a.id in ours]
                    if left:
                        log.error("CARLA did not remove actors %s", left)
            except RuntimeError:
                log.exception("Final tick failed")
            try:
                self.world.apply_settings(original)
            except RuntimeError:
                log.exception("Could not restore the world settings")
            log.info("Cleaned up %d actors and restored settings", len(actors))
