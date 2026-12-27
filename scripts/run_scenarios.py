"""Stage dangerous moments in Town01 and check how the complete stack reacts.

The agent is not told about them. Ground truth is used only to stage and to score.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
from dataclasses import replace
from datetime import datetime
from pathlib import Path

from _bootstrap import DEFAULT_CONFIG, ROOT

from drive import load_models

import carla
import cv2
import numpy as np

from src.control.config import load_control_config
from src.evaluation.driving import shares
from src.evaluation.overlay import draw
from src.planning.agent import load_driving_config
from src.planning.route import Route, wrap_angle
from src.sim.config import load_config
from src.sim.drive import RouteDrive, camera_geometry, lights_on_route, place_ego
from src.sim.session import CarlaSession

log = logging.getLogger("run_scenarios")
NAMES = ("lead_stops", "walker_early", "walker_late", "red_light", "walker_turn", "walker_blind")


def straight_start(session: CarlaSession, free_m: float) -> tuple[int, carla.Transform]:
    """The first spawn point with a long straight road ahead and no junction."""
    world_map = session.world.get_map()
    for index, pose in enumerate(world_map.get_spawn_points()):
        ahead = [world_map.get_waypoint(pose.location)]
        while len(ahead) < free_m / 2 and (n := ahead[-1].next(2.0)) and not n[0].is_junction:
            ahead.append(n[0])
        turn = abs(ahead[-1].transform.rotation.yaw - ahead[0].transform.rotation.yaw) % 360
        if len(ahead) >= free_m / 2 and min(turn, 360 - turn) < 5:
            return index, pose
    raise RuntimeError("no suitable straight road")


def light_start(session: CarlaSession) -> tuple[int, carla.Transform]:
    """The first spawn point with a traffic light 50 to 120 m ahead."""
    from src.sim.routes import random_route

    world_map = session.world.get_map()
    for index, pose in enumerate(world_map.get_spawn_points()):
        route = random_route(world_map, pose.location, 180, 1.0, 1)
        entry = route.next_junction(0.0)
        if entry is not None and 50 < entry < 120 and entry in lights_on_route(session.world, route):
            return index, pose
    raise RuntimeError("no suitable junction")


def turn_start(session: CarlaSession) -> tuple[int, carla.Transform]:
    """The first spawn point whose route turns right at a junction 40 to 90 m ahead."""
    from src.sim.routes import random_route

    world_map = session.world.get_map()
    for index, pose in enumerate(world_map.get_spawn_points()):
        route = random_route(world_map, pose.location, 130, 1.0, 1)
        entry = route.next_junction(0.0)
        if entry is None or not 40 < entry < 90:
            continue
        turn = wrap_angle(route.heading_at(entry + 20) - route.heading_at(entry - 3))
        if math.radians(70) < turn < math.radians(110):
            return index, pose
    raise RuntimeError("no suitable right turn")


def pose_on_route(route: Route, distance: float, right: float, z: float) -> carla.Transform:
    x, y = route.point_at(distance)
    heading = route.heading_at(distance)
    return carla.Transform(
        carla.Location(x - right * math.sin(heading), y + right * math.cos(heading), z),
        carla.Rotation(yaw=math.degrees(heading)))


def gap_between(ego: carla.Vehicle, other: carla.Actor) -> float:
    """Shortest true distance between the outlines of two actors, on the ground."""
    def outline(actor):
        corners = actor.bounding_box.get_world_vertices(actor.get_transform())
        points = np.array([(c.x, c.y) for c in corners], dtype=np.float32)
        return cv2.convexHull(points)[:, 0]

    def edge_points(hull):
        return np.concatenate([np.linspace(a, b, 40) for a, b in zip(hull, np.roll(hull, -1, 0))])

    a, b = edge_points(outline(ego)), edge_points(outline(other))
    return float(np.linalg.norm(a[:, None] - b[None], axis=2).min())


def run(name: str, models, out: Path, video: bool) -> dict:
    sim = load_config(DEFAULT_CONFIG)
    driving = load_driving_config(ROOT / "configs" / "driving.yaml")
    control = load_control_config(ROOT / "configs" / "control.yaml")
    with CarlaSession(sim) as session:
        session.world.set_weather(carla.WeatherParameters(sun_altitude_angle=60, cloudiness=5))
        if name == "red_light":
            index, pose = light_start(session)
        elif name in ("walker_turn", "walker_blind"):
            index, pose = turn_start(session)
        else:
            index, pose = straight_start(session, 170)
        session.config = replace(sim, ego=replace(sim.ego, spawn_index=index))
        ego = session.spawn_ego()
        camera = session.attach_camera(ego, sim.camera)
        length = {"red_light": 180.0, "walker_turn": 130.0, "walker_blind": 130.0}.get(name, 150.0)
        route = place_ego(session, ego, camera, pose, length, control.route.spacing_m, 1)
        library, ground = session.world.get_blueprint_library(), ego.get_location().z
        other, light, closest, wait_from = None, None, [math.inf], [None]
        if name == "lead_stops":
            other = session.try_spawn(library.find("vehicle.audi.tt"),
                                      pose_on_route(route, 30, 0, ground + 0.3))
        elif name in ("walker_turn", "walker_blind"):
            # Walks in the direction of our right turn: 2 m to its left and in view, or crossing to
            # its inner side, where the camera loses sight. The light is green.
            entry = route.next_junction(0.0)
            for signal in session.world.get_actors().filter("traffic.traffic_light*"):
                signal.set_state(carla.TrafficLightState.Green)
                signal.freeze(True)
            turn_at = entry + (9.0 if name == "walker_turn" else 6.0)
            after = route.heading_at(entry + 20)
            other = session.try_spawn(library.find("walker.pedestrian.0015"),
                                      pose_on_route(route, turn_at, -2.0, ground + 1.2))
        elif name.startswith("walker"):
            other = session.try_spawn(library.find("walker.pedestrian.0015"),
                                      pose_on_route(route, 70, 4.5, ground + 1.2))
        else:
            entry = route.next_junction(0.0)
            light = lights_on_route(session.world, route)[entry]
            light.set_state(carla.TrafficLightState.Red)
            light.freeze(True)
        if light is None and other is None:
            raise RuntimeError("could not place the other actor")
        for _ in range(10):
            camera.read(session.tick())
        drive = RouteDrive(session, ego, camera, route, driving, control, *models)
        geometry, writer = camera_geometry(session), None
        if video:
            writer = cv2.VideoWriter(str(out / f"{name}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                                     20.0, (1280, 720))
        started = [False]

        def stage(now: float, progress: float) -> None:
            if other is not None and ego.get_velocity().length() > 0.5:
                closest[0] = min(closest[0], gap_between(ego, other))
            if name == "lead_stops":
                if now < 14:
                    other.enable_constant_velocity(carla.Vector3D(4.0, 0, 0))
                elif now < 24:  # stops at once, much harder than a real car could
                    other.disable_constant_velocity()
                    other.apply_control(carla.VehicleControl(brake=1.0))
                else:
                    other.enable_constant_velocity(carla.Vector3D(9.0, 0, 0))
            elif name in ("walker_turn", "walker_blind"):
                if progress > turn_at - 8.0 or started[0]:
                    started[0] = started[0] or now
                    # After a while the person walks off to the left, or we would follow forever.
                    way = after - (1.2 if now - started[0] > 7 else 0.0)
                    other.apply_control(carla.WalkerControl(
                        carla.Vector3D(math.cos(way), math.sin(way), 0),
                        0.8 if name == "walker_turn" else 1.0, False))
            elif name.startswith("walker"):
                trigger = 25.0 if name == "walker_early" else 14.0
                if 70 - progress - driving.car.front_m < trigger or started[0]:
                    started[0] = True
                    heading = route.heading_at(70)
                    across = carla.Vector3D(math.sin(heading), -math.cos(heading), 0)
                    other.apply_control(carla.WalkerControl(
                        across, 1.5 if name == "walker_early" else 2.5, False))
            else:
                speed = ego.get_velocity().length()
                if wait_from[0] is None and speed < 0.1 and now > 3:
                    wait_from[0] = (now, route.next_junction(0.0) - progress)
                if wait_from[0] is not None and now > wait_from[0][0] + 8:
                    light.set_state(carla.TrafficLightState.Green)
                if progress > route.next_junction(0.0) and started[0] is False:
                    started[0] = True
                    light.freeze(False)  # CARLA froze every light in the town, so let them go on

        def on_frame(image, debug, command, speed, result):
            if writer is not None:
                writer.write(draw(image, debug, command, speed, geometry, name.replace("_", " ")))

        try:
            result = drive.run(max_s=90, on_frame=on_frame, before_tick=stage)
        finally:
            if writer is not None:
                writer.release()
            if light is not None:
                light.freeze(False)
            elif name in ("walker_turn", "walker_blind"):
                next(iter(session.world.get_actors().filter("traffic.traffic_light*"))).freeze(False)
        report = {"scenario": name, "outcome": result.outcome, "collisions": result.collisions,
                  "red_violations": result.red_violations,
                  "states": shares([r["state"] for r in result.rows]),
                  "lowest_speed_after_5s_mps": min(r["speed_mps"] for r in result.rows
                                                   if r["time_s"] > 5)}
        if other is not None:
            report["closest_gap_while_moving_m"] = round(closest[0], 2)
        elif wait_from[0]:
            report["waited_m_before_junction"] = round(wait_from[0][1], 1)
        return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", choices=NAMES)
    parser.add_argument("--video", action="store_true")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    root = load_config(DEFAULT_CONFIG).output.root
    out = args.out or Path(root) / f"scenarios_{datetime.now():%Y%m%d_%H%M%S}"
    out.mkdir(parents=True, exist_ok=True)
    models = load_models()
    reports = []
    for name in [args.only] if args.only else NAMES:
        reports.append(run(name, models, out, args.video))
        log.info("%s", json.dumps(reports[-1]))
    (out / "scenarios.json").write_text(json.dumps(reports, indent=2), encoding="utf-8")
    good = [r["outcome"] == "completed" and not r["collisions"] and not r["red_violations"]
            and r.get("closest_gap_while_moving_m", 9.0) >= (0.5 if r["scenario"] in NAMES[4:]
                                                             else 1.0) for r in reports]
    print(f"\n{sum(good)} of {len(good)} scenarios passed. Saved in {out}")
    return 0 if all(good) else 1


if __name__ == "__main__":
    raise SystemExit(main())
