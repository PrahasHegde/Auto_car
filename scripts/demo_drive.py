"""Demo video, step 1: drive the scenes and save what is needed to draw them again.

The car drives exactly as in the final test, from the same 640x360 pictures. CARLA's recorder
saves the movement, and a second file saves what the agent saw and decided. Step 2 is
scripts/demo_render.py.
"""

from __future__ import annotations

import argparse
import logging
import math
import pickle
import random
from dataclasses import replace
from pathlib import Path

from _bootstrap import DEFAULT_CONFIG, ROOT

from drive import load_models, set_headlights
from run_scenarios import pose_on_route, straight_start

import carla
import numpy as np

from src.control.config import load_control_config
from src.planning.agent import load_driving_config
from src.sim.config import load_config
from src.sim.dataset_config import load_dataset_config
from src.sim.drive import RouteDrive, place_ego, start_pose
from src.sim.recorder import make_weather
from src.sim.session import CarlaSession
from src.sim.traffic import Traffic

TOWN = "Town02"
SCENES = {  # name: (weather, seed or None for the staged one, longest time in seconds)
    "sunset": ("clear_sunset", 809, 110),
    "rain": ("rain_day", 807, 110),
    "night": ("clear_night", 832, 110),
    "walker": ("clear_day", None, 25),
}
WALKER_AT_M, WALKER_TRIGGER_M, WALKER_SPEED = 60.0, 14.0, 2.5


def frame_data(debug, command, speed: float, row: dict) -> dict:
    lead = next((t.last.box for t in debug.tracks if t.id == debug.lead_id), None)
    return {"boxes": [(d.name, d.box, dist) for d, dist in zip(debug.detections, debug.distances)],
            "lead_box": lead, "lead_m": None if debug.lead is None else debug.lead.gap_m,
            "mask": np.packbits(debug.mask), "target": debug.target, "light": debug.colour,
            "state": debug.decision.state.value, "speed": speed, "steer": command.steer,
            "throttle": command.throttle, "brake": command.brake,
            "x": row["x"], "y": row["y"], "time_s": row["time_s"]}


def record(name: str, models, out: Path) -> None:
    weather_name, seed, longest = SCENES[name]
    sim = load_config(DEFAULT_CONFIG)
    sim = replace(sim, world=replace(sim.world, town=TOWN))
    driving = load_driving_config(ROOT / "configs" / "driving.yaml")
    control = load_control_config(ROOT / "configs" / "control.yaml")
    data = load_dataset_config(ROOT / "configs" / "dataset.yaml")
    weather, staged = data.weathers[weather_name], seed is None
    with CarlaSession(sim) as session:
        index, pose = straight_start(session, 110) if staged else start_pose(session, seed)
        session.config = replace(sim, ego=replace(sim.ego, spawn_index=index))
        session.world.set_weather(make_weather(weather, random.Random(seed or 1)))
        ego = session.spawn_ego()
        set_headlights(ego, weather.sun_altitude < 15 or weather.precipitation > 0)
        camera = session.attach_camera(ego, sim.camera)
        with Traffic(session, seed or 1) as traffic:
            walker, started, stage = None, [False], None
            if not staged:
                traffic.spawn_vehicles(20, data.traffic.two_wheeler_share)
                traffic.spawn_walkers(30, data.traffic.crossing_share)
            route = place_ego(session, ego, camera, pose, 100.0 if staged else 400.0,
                              control.route.spacing_m, seed or 1)
            if staged:
                library, ground = session.world.get_blueprint_library(), ego.get_location().z
                walker = session.try_spawn(library.find("walker.pedestrian.0015"),
                                           pose_on_route(route, WALKER_AT_M, 4.5, ground + 1.2))
                if walker is None:
                    raise RuntimeError("could not place the pedestrian")
                for _ in range(10):
                    camera.read(session.tick())

                def stage(now: float, progress: float) -> None:
                    near = WALKER_AT_M - progress - driving.car.front_m < WALKER_TRIGGER_M
                    if near or started[0]:
                        started[0] = True
                        h = route.heading_at(WALKER_AT_M)
                        walker.apply_control(carla.WalkerControl(
                            carla.Vector3D(math.sin(h), -math.cos(h), 0), WALKER_SPEED, False))

            drive = RouteDrive(session, ego, camera, route, driving, control, *models)
            frames: list[dict] = []
            session.client.start_recorder(str(out / f"{name}.log"), True)
            try:
                result = drive.run(max_s=longest, before_tick=stage, on_frame=lambda _, debug,
                                   command, speed, res: frames.append(
                                       frame_data(debug, command, speed, res.rows[-1])))
            finally:
                session.client.stop_recorder()
    meta = {"name": name, "town": TOWN, "weather": weather_name, "seed": seed, "staged": staged,
            "outcome": result.outcome, "collisions": result.collisions,
            "red_violations": result.red_violations}
    (out / f"{name}.pkl").write_bytes(pickle.dumps({"meta": meta, "frames": frames}))
    print(meta, len(frames), "frames")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scenes", nargs="+", choices=SCENES, default=list(SCENES))
    parser.add_argument("--out", type=Path, default=Path(r"C:\carla_av\runs\demo"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    args.out.mkdir(parents=True, exist_ok=True)
    models = load_models()
    for name in args.scenes:
        record(name, models, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
