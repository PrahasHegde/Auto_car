"""Spawn background traffic and pedestrians."""

from __future__ import annotations

import logging
import random

import carla

from src.sim.session import CarlaSession

log = logging.getLogger(__name__)


class Traffic:
    """NPC vehicles and walkers. Use in a `with` block inside a CarlaSession."""

    def __init__(self, session: CarlaSession, seed: int, port: int = 8000) -> None:
        self._session = session
        self._rng = random.Random(seed)
        self.manager = session.client.get_trafficmanager(port)
        self.manager.set_random_device_seed(seed)
        session.world.set_pedestrians_seed(seed)

    def __enter__(self) -> Traffic:
        # The traffic manager must step together with the world.
        self.manager.set_synchronous_mode(True)
        return self

    def __exit__(self, *_: object) -> None:
        self.manager.set_synchronous_mode(False)

    def drive(self, vehicle: carla.Vehicle, lane_offset_m: float = 0.0) -> None:
        """Let the traffic manager drive a vehicle and control its lights."""
        vehicle.set_autopilot(True, self.manager.get_port())
        self.manager.update_vehicle_lights(vehicle, True)
        self.manager.auto_lane_change(vehicle, False)
        self.manager.vehicle_lane_offset(vehicle, lane_offset_m)

    def spawn_vehicles(self, count: int, two_wheeler_share: float) -> int:
        library = self._session.world.get_blueprint_library().filter("vehicle.*")
        cars = [b for b in library if int(b.get_attribute("number_of_wheels")) >= 4]
        bikes = [b for b in library if int(b.get_attribute("number_of_wheels")) == 2]
        points = self._session.world.get_map().get_spawn_points()
        self._rng.shuffle(points)
        spawned = 0
        for point in points:
            if spawned == count:
                break
            blueprint = self._rng.choice(
                bikes if self._rng.random() < two_wheeler_share else cars
            )
            if blueprint.has_attribute("color"):
                colors = blueprint.get_attribute("color").recommended_values
                blueprint.set_attribute("color", self._rng.choice(colors))
            vehicle = self._session.try_spawn(blueprint, point)
            if vehicle is not None:
                self.drive(vehicle)
                spawned += 1
        return spawned

    def spawn_walkers(self, count: int, crossing_share: float) -> int:
        world = self._session.world
        blueprints = list(world.get_blueprint_library().filter("walker.pedestrian.*"))
        world.set_pedestrians_cross_factor(crossing_share)
        walkers = []
        for _ in range(count * 3):  # some random places are already taken
            if len(walkers) == count:
                break
            location = world.get_random_location_from_navigation()
            if location is None:
                continue
            blueprint = self._rng.choice(blueprints)
            if blueprint.has_attribute("is_invincible"):
                blueprint.set_attribute("is_invincible", "false")
            walker = self._session.try_spawn(blueprint, carla.Transform(location))
            if walker is not None:
                walkers.append(walker)
        self._session.tick()  # walkers must exist before a controller can join
        blueprint = world.get_blueprint_library().find("controller.ai.walker")
        controllers = [
            self._session.try_spawn(blueprint, carla.Transform(), attach_to=w) for w in walkers
        ]
        self._session.tick()
        for controller in controllers:
            if controller is None:
                continue
            controller.start()
            target = world.get_random_location_from_navigation()
            if target is not None:
                controller.go_to_location(target)
            controller.set_max_speed(self._rng.uniform(0.8, 1.8))
        return len(walkers)
