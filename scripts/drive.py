"""Drive routes with the complete stack: camera in, steering and pedals out.

Example: python scripts/drive.py --routes 1 --seed 500 --show --video
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import random
import time
from contextlib import nullcontext
from dataclasses import replace
from datetime import datetime
from pathlib import Path

from _bootstrap import DEFAULT_CONFIG, ROOT

from src.perception.object_detector import ObjectDetector  # sets YOLO_CONFIG_DIR

import carla
import cv2
import numpy as np
import yaml

from src.control.config import load_control_config
from src.evaluation.driving import distance_errors, shares
from src.evaluation.overlay import draw
from src.perception.lane_model import LearnedLaneDetector
from src.planning.agent import load_driving_config
from src.sim.config import load_config
from src.sim.dataset_config import load_dataset_config
from src.sim.drive import RouteDrive, camera_geometry, place_ego, start_pose
from src.sim.landmarks import munich_town, munich_weather
from src.sim.recorder import make_weather
from src.sim.session import CarlaSession
from src.sim.traffic import Traffic

log = logging.getLogger("drive")


def load_models() -> tuple[LearnedLaneDetector, ObjectDetector]:
    lanes = yaml.safe_load((ROOT / "configs" / "lanes.yaml").read_text(encoding="utf-8"))["model"]
    objects = yaml.safe_load((ROOT / "configs" / "objects.yaml").read_text(encoding="utf-8"))["model"]
    return (LearnedLaneDetector(ROOT / lanes["weights"], "cuda", lanes["threshold"]),
            ObjectDetector(ROOT / objects["weights"], objects["image_size"], objects["confidence"],
                           objects["nms_iou"], "cuda"))


def set_headlights(ego: carla.Vehicle, on: bool) -> None:
    state = carla.VehicleLightState
    ego.set_light_state(state(state.LowBeam | state.Position) if on else state.NONE)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--town", default="Town01")
    parser.add_argument("--routes", type=int, default=1)
    parser.add_argument("--seed", type=int, default=500)
    parser.add_argument("--length", type=float, default=400.0)
    parser.add_argument("--weather", nargs="+", default=["clear_day"],
                        help="one or more names, used in turn, or 'all'")
    parser.add_argument("--vehicles", type=int, default=20)
    parser.add_argument("--walkers", type=int, default=30)
    parser.add_argument("--munich", action="store_true",
                        help="add the Munich landmarks; only for Town02, and not for tests")
    parser.add_argument("--show", action="store_true", help="live window; press q to stop")
    parser.add_argument("--video", action="store_true", help="save an mp4 of each route")
    parser.add_argument("--out", type=Path, help="default: a new folder in the output root")
    args = parser.parse_args()
    if args.munich and args.town != "Town02":
        parser.error("--munich needs --town Town02")
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    sim = load_config(DEFAULT_CONFIG)
    sim = replace(sim, world=replace(sim.world, town=args.town))
    driving = load_driving_config(ROOT / "configs" / "driving.yaml")
    control = load_control_config(ROOT / "configs" / "control.yaml")
    data = load_dataset_config(ROOT / "configs" / "dataset.yaml")
    names = list(data.weathers) if args.weather == ["all"] else args.weather
    if unknown := set(names) - set(data.weathers):
        parser.error(f"unknown weather {unknown}; choose from {', '.join(data.weathers)}")
    out = args.out or Path(sim.output.root) / f"drive_{datetime.now():%Y%m%d_%H%M%S}"
    models = load_models()
    results = []
    out.mkdir(parents=True, exist_ok=True)
    for seed in range(args.seed, args.seed + args.routes):
        weather_name = names[(seed - args.seed) % len(names)]
        weather = data.weathers[weather_name]
        # A fresh session each time, so routes cannot affect each other.
        with CarlaSession(sim) as session, munich_town(session) if args.munich else nullcontext():
            index, pose = start_pose(session, seed)
            session.config = replace(sim, ego=replace(sim.ego, spawn_index=index))
            session.world.set_weather(munich_weather() if args.munich
                                      else make_weather(weather, random.Random(seed)))
            ego = session.spawn_ego()
            set_headlights(ego, weather.sun_altitude < 15 or weather.precipitation > 0)
            camera = session.attach_camera(ego, sim.camera)
            with Traffic(session, seed) as traffic:
                cars = traffic.spawn_vehicles(args.vehicles, data.traffic.two_wheeler_share)
                people = traffic.spawn_walkers(args.walkers, data.traffic.crossing_share)
                route = place_ego(session, ego, camera, pose, args.length,
                                  control.route.spacing_m, seed)
                drive = RouteDrive(session, ego, camera, route, driving, control, *models)
                geometry, writer = camera_geometry(session), None
                if args.video:
                    writer = cv2.VideoWriter(str(out / f"seed{seed}.mp4"),
                                             cv2.VideoWriter_fourcc(*"mp4v"), 20.0, (1280, 720))

                def on_frame(image, debug, command, speed, result):
                    if writer is None and not args.show:
                        return
                    view = draw(image, debug, command, speed, geometry,
                                f"route {debug.progress_m:.0f}/{result.route_m:.0f} m")
                    if writer is not None:
                        writer.write(view)
                    if args.show:
                        cv2.imshow("CARLA self-driving (q to stop)", view)
                        if cv2.waitKey(1) & 0xFF == ord("q"):
                            raise KeyboardInterrupt

                begin = time.perf_counter()
                try:
                    result = drive.run(max_s=args.length / 1.0 + 60, on_frame=on_frame)
                finally:
                    if writer is not None:
                        writer.release()
                wall = time.perf_counter() - begin
        rows = result.rows
        summary = {
            "seed": seed, "town": args.town, "munich": args.munich, "weather": weather_name, "vehicles": cars,
            "walkers": people, "outcome": result.outcome,
            "route_m": round(result.route_m, 1),
            "completion": round(min(1.0, result.driven_m / (result.route_m - 2.0)), 4),
            "driven_m": round(result.driven_m, 1), "sim_time_s": round(rows[-1]["time_s"], 1),
            "collisions": result.collisions, "red_lights_met": result.red_lights_met,
            "red_violations": result.red_violations,
            "states": shares([r["state"] for r in rows]),
            "steer_source": shares([r["steer_source"] for r in rows]),
            "cross_track_mean_m": round(float(np.mean([abs(r["cross_track_m"]) for r in rows])), 3),
            "cross_track_max_m": round(max(abs(r["cross_track_m"]) for r in rows), 3),
            "agent_fps": round(1000 / float(np.mean(result.agent_ms)), 1),
            "loop_fps": round(len(rows) / wall, 1),
            "distance_error": {k: distance_errors([p[1:] for p in result.distance_pairs if p[0] == k])
                               for k in ("vehicle", "walker")},
            "distance_pairs": [[k, round(t, 2), round(e, 2)] for k, t, e in result.distance_pairs],
        }
        results.append(summary)
        log.info("%s", json.dumps({k: v for k, v in summary.items() if k != "distance_pairs"}))
        with (out / f"seed{seed}.csv").open("w", newline="", encoding="utf-8") as handle:
            table = csv.DictWriter(handle, rows[0].keys())
            table.writeheader()
            table.writerows(rows)
        (out / "summary.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    done = sum(r["outcome"] == "completed" for r in results)
    print(f"\n{done} of {len(results)} routes completed, "
          f"{sum(len(r['collisions']) for r in results)} collisions, "
          f"{sum(len(r['red_violations']) for r in results)} red lights passed\nSaved in {out}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("Stopped by the user")
        raise SystemExit(130)
