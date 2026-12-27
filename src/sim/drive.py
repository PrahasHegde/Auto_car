"""Let the agent drive one route in CARLA, and score it with the simulator's ground truth.

The agent receives only `Observation` objects. Everything else here is scoring.
"""

from __future__ import annotations

import logging
import math
import random
import time
from collections.abc import Callable
from dataclasses import dataclass, field

import carla
import numpy as np

from src.control.config import ControlConfig
from src.evaluation.driving import ContactCounter
from src.evaluation.objects import box_iou
from src.perception.distance import CameraGeometry
from src.planning.agent import Command, Debug, DrivingAgent, DrivingConfig, Observation
from src.planning.route import Pose, Route
from src.sim.routes import random_route
from src.sim.session import Camera, CarlaSession

log = logging.getLogger(__name__)


@dataclass
class DriveResult:
    outcome: str = "time limit"
    route_m: float = 0.0
    driven_m: float = 0.0
    collisions: list[dict] = field(default_factory=list)
    red_lights_met: int = 0
    red_violations: list[dict] = field(default_factory=list)
    rows: list[dict] = field(default_factory=list)
    distance_pairs: list[tuple[str, float, float]] = field(default_factory=list)
    agent_ms: list[float] = field(default_factory=list)


def camera_geometry(session: CarlaSession) -> CameraGeometry:
    c = session.config.camera
    return CameraGeometry(c.width, c.height, c.fov_deg, c.x, c.z)


def lights_on_route(world: carla.World, route: Route) -> dict[float, carla.TrafficLight]:
    """The traffic light that controls each junction entry of the route."""
    entries = route.distance[np.flatnonzero(route.in_junction[1:] & ~route.in_junction[:-1]) + 1]
    found = {}
    stops = [(light, stop.transform) for light in world.get_actors().filter("traffic.traffic_light*")
             for stop in light.get_stop_waypoints()]
    for entry in entries:
        near = (route.distance > entry - 20) & (route.distance <= entry)
        for light, stop in stops:
            gap = np.hypot(*(route.points[near] - (stop.location.x, stop.location.y)).T)
            if len(gap) and gap.min() < 1.0:
                heading = route.heading_at(float(route.distance[near][gap.argmin()]))
                if math.cos(heading - math.radians(stop.rotation.yaw)) > 0.7:
                    found[float(entry)] = light
    return found


def true_boxes(actors: list[carla.Actor], camera: carla.Actor, geometry: CameraGeometry
               ) -> list[tuple[str, tuple[float, float, float, float], float]]:
    """Picture box and true distance of every actor in front of the camera."""
    matrix = np.array(camera.get_transform().get_inverse_matrix())
    result = []
    for actor in actors:
        corners = actor.bounding_box.get_world_vertices(actor.get_transform())
        points = matrix @ np.array([(p.x, p.y, p.z, 1.0) for p in corners]).T
        if points[0].min() < 0.5 or points[0].min() > 50:
            continue
        u = geometry.width / 2 + geometry.focal * points[1] / points[0]
        v = geometry.height / 2 - geometry.focal * points[2] / points[0]
        box = (max(u.min(), 0), max(v.min(), 0), min(u.max(), geometry.width),
               min(v.max(), geometry.height))
        if box[2] > box[0] and box[3] > box[1]:
            result.append((actor.type_id.split(".")[0], box, float(points[0].min())))
    return result


class RouteDrive:
    """One route from start to end."""

    def __init__(self, session: CarlaSession, ego: carla.Vehicle, camera: Camera, route: Route,
                 driving: DrivingConfig, control: ControlConfig, lane_model, object_model) -> None:
        self.session, self.ego, self.camera, self.route = session, ego, camera, route
        self.dt = session.config.world.fixed_delta_s
        self.geometry = camera_geometry(session)
        self.agent = DrivingAgent(route, self.geometry, driving, control, self.dt, lane_model,
                                  object_model)
        self.front = driving.car.front_m
        self.lights = lights_on_route(session.world, route)
        self.result = DriveResult(route_m=route.length)
        self._contacts = ContactCounter()
        self._pending: list[carla.CollisionEvent] = []
        blueprint = session.world.get_blueprint_library().find("sensor.other.collision")
        self._sensor = session.try_spawn(blueprint, carla.Transform(), attach_to=ego)
        self._sensor.listen(self._pending.append)

    def run(self, max_s: float, stuck_s: float = 60.0,
            on_frame: Callable[[np.ndarray, Debug, Command, float, DriveResult], None] | None = None,
            before_tick: Callable[[float, float], None] | None = None) -> DriveResult:
        """Drive until the end, a time limit, or no progress. `before_tick` stages scenarios."""
        result, passed, met = self.result, set(), set()
        last_moved = 0.0
        frame = self.session.tick()
        for step in range(int(max_s / self.dt)):
            now = step * self.dt
            image = self.camera.read(frame)
            transform, velocity = self.ego.get_transform(), self.ego.get_velocity()
            speed = math.hypot(velocity.x, velocity.y)
            observation = Observation(
                image, Pose(transform.location.x, transform.location.y,
                            math.radians(transform.rotation.yaw)),
                math.radians(transform.rotation.pitch), speed)
            begin = time.perf_counter()
            command, debug = self.agent.step(observation)
            result.agent_ms.append(1000 * (time.perf_counter() - begin))
            progress = debug.progress_m
            result.driven_m = max(result.driven_m, progress)

            self._score(now, progress, speed, debug, passed, met, step)
            cross, heading = self.agent.position.errors(observation.pose)
            result.rows.append({
                "time_s": round(now, 2), "progress_m": round(progress, 2),
                "speed_mps": round(speed, 3), "state": debug.decision.state.value,
                "steer_source": debug.steer_source, "target_mps": round(debug.decision.target_mps, 2),
                "light": debug.colour or "", "cross_track_m": round(cross, 3),
                "heading_deg": round(math.degrees(heading), 2),
                "lead_gap_m": "" if debug.lead is None else round(debug.lead.gap_m, 2),
                "steer": round(command.steer, 4), "throttle": round(command.throttle, 3),
                "brake": round(command.brake, 3), "x": round(transform.location.x, 2),
                "y": round(transform.location.y, 2)})
            if on_frame is not None:
                on_frame(image, debug, command, speed, result)
            if progress > self.route.length - 2.0:
                result.outcome = "completed"
                break
            if abs(cross) > 6.0:
                result.outcome = "left the route"
                break
            if step % 200 == 0:
                log.info("%4.0f s  %4.0f m  %4.1f m/s  %-15s light %-6s lead %s  by %s", now, progress,
                         speed, debug.decision.state.value, debug.colour,
                         "-" if debug.lead is None else f"{debug.lead.gap_m:.1f} m",
                         debug.steer_source)
            if speed > 0.3:
                last_moved = now
            # Red lights in CARLA can last a while, so waiting for one is allowed for longer.
            if now - last_moved > (2 * stuck_s if debug.colour == "red" else stuck_s):
                result.outcome = "stuck"
                break
            self.ego.apply_control(carla.VehicleControl(
                throttle=command.throttle, brake=command.brake, steer=command.steer))
            if before_tick is not None:
                before_tick(now, progress)
            frame = self.session.tick()
        result.collisions = self._contacts.events
        self._sensor.stop()
        return result

    def _score(self, now: float, progress: float, speed: float, debug: Debug, passed: set,
               met: set, step: int) -> None:
        while self._pending:
            other = self._pending.pop(0).other_actor
            if self._contacts.add(now, other.id, other.type_id, speed):
                log.warning("Collision with %s at %.0f m, %.1f m/s", other.type_id, progress, speed)
        for entry, light in self.lights.items():
            red = light.get_state() == carla.TrafficLightState.Red
            if red and 0 < entry - progress < 25:
                met.add(entry)
            # Town01 and Town02 have no painted stop line. The junction entry is the line.
            if entry not in passed and progress + self.front >= entry:
                passed.add(entry)
                if red:
                    self.result.red_violations.append(
                        {"time_s": round(now, 2), "progress_m": round(progress, 1),
                         "speed_mps": round(speed, 2), "agent_saw": debug.colour or "none"})
                    log.warning("Red light passed at %.0f m; the agent saw: %s", progress,
                                debug.colour)
        self.result.red_lights_met = len(met)
        if step % 10 == 0 and debug.detections:
            actors = [a for a in self.session.world.get_actors()
                      if a.type_id.startswith(("vehicle.", "walker.")) and a.id != self.ego.id]
            for kind, box, true_m in true_boxes(actors, self.camera.actor, self.geometry):
                scored = [(box_iou(box, d.box), distance)
                          for d, distance in zip(debug.detections, debug.distances)
                          if not d.name.startswith("light_") and d.box[3] < self.geometry.height - 2]
                best = max(scored, default=(0.0, 0.0))
                if best[0] > 0.6 and math.isfinite(best[1]):
                    self.result.distance_pairs.append((kind, true_m, best[1]))


def place_ego(session: CarlaSession, ego: carla.Vehicle, camera: Camera, pose: carla.Transform,
              length_m: float, spacing_m: float, seed: int, settle_ticks: int = 30) -> Route:
    """Put the car at a start point and make its route."""
    ego.set_transform(pose)
    ego.set_target_velocity(carla.Vector3D())
    ego.set_target_angular_velocity(carla.Vector3D())
    for _ in range(settle_ticks):
        ego.apply_control(carla.VehicleControl(brake=1.0))
        camera.read(session.tick())
    return random_route(session.world.get_map(), pose.location, length_m, spacing_m, seed)


def start_pose(session: CarlaSession, seed: int) -> tuple[int, carla.Transform]:
    points = session.world.get_map().get_spawn_points()
    index = random.Random(seed).randrange(len(points))
    return index, points[index]
