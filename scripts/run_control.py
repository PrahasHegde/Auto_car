"""Phase 4: follow true route points with Pure Pursuit and PID, and plot the errors.

No camera, traffic or traffic lights are used. This tests only the controllers.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import time
from pathlib import Path

from _bootstrap import DEFAULT_CONFIG, ROOT

import carla
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.control.config import ControlConfig, load_control_config
from src.control.pure_pursuit import PurePursuit
from src.control.speed import SpeedController
from src.planning.route import Pose, RouteTracker, plan_speeds, to_vehicle_frame
from src.sim.config import load_config
from src.sim.routes import random_route
from src.sim.session import CarlaSession

log = logging.getLogger("run_control")
FIELDS = ("time_s", "x", "y", "progress_m", "in_junction", "cross_track_m", "heading_deg",
          "speed_mps", "reference_mps", "plan_mps", "steer", "throttle", "brake")


def drive(session: CarlaSession, ego: carla.Vehicle, cfg: ControlConfig, seed: int,
          pose: carla.Transform) -> tuple[list[dict], bool, float]:
    """Drive one route. Returns the log, whether the end was reached, and the route length."""
    dt = session.config.world.fixed_delta_s
    route = random_route(session.world.get_map(), pose.location, cfg.route.length_m,
                         cfg.route.spacing_m, seed)
    speeds = plan_speeds(route, cfg.speed.cruise_mps, cfg.speed.max_lateral_mps2,
                         cfg.speed.deceleration_mps2)
    ego.set_transform(pose)
    ego.set_target_velocity(carla.Vector3D())
    ego.set_target_angular_velocity(carla.Vector3D())
    for _ in range(30):  # settle on the wheels
        ego.apply_control(carla.VehicleControl(brake=1.0))
        session.tick()
    tracker, pursuit = RouteTracker(route), PurePursuit(cfg.steering)
    controller = SpeedController(cfg.pid, cfg.speed.acceleration_mps2, dt)
    rows: list[dict] = []
    still = 0
    for step in range(int(route.length / 1.0 / dt)):  # allows an average of 1 m/s
        transform, velocity = ego.get_transform(), ego.get_velocity()
        yaw = math.radians(transform.rotation.yaw)
        speed = math.hypot(velocity.x, velocity.y)
        centre = Pose(transform.location.x, transform.location.y, yaw)
        progress = tracker.update(centre.x, centre.y)
        cross, heading = tracker.errors(centre)
        if progress > route.length - 2.0:
            return rows, True, route.length
        half = cfg.steering.wheelbase_m / 2
        rear = Pose(centre.x - half * math.cos(yaw), centre.y - half * math.sin(yaw), yaw)
        # Measured from the rear axle, which is half a wheelbase behind the centre.
        target = route.point_at(progress - half + pursuit.lookahead(speed))
        steer = pursuit.steer(*to_vehicle_frame(target, rear), speed)
        plan = float(np.interp(progress + speed * cfg.speed.preview_s, route.distance, speeds))
        throttle, brake = controller.step(max(plan, 1.0), speed)
        ego.apply_control(carla.VehicleControl(throttle=throttle, brake=brake, steer=steer))
        rows.append(dict(zip(FIELDS, (
            step * dt, centre.x, centre.y, progress, int(route.junction_at(progress)), cross,
            math.degrees(heading), speed, controller.reference, plan, steer, throttle, brake))))
        still = still + 1 if speed < 0.1 else 0
        if still > 10 / dt:
            log.error("Seed %d: the car is stuck at %.0f m", seed, progress)
            break
        session.tick()
    return rows, False, route.length


def summarise(rows: list[dict]) -> dict:
    def stats(values: np.ndarray) -> dict:
        if not len(values):
            return {}
        v = np.abs(values)
        return {"mean": round(float(v.mean()), 3), "p95": round(float(np.percentile(v, 95)), 3),
                "max": round(float(v.max()), 3)}

    column = {f: np.array([r[f] for r in rows]) for f in FIELDS}
    junction = column["in_junction"] == 1
    return {
        "cross_track_m": stats(column["cross_track_m"]),
        "cross_track_m_junction": stats(column["cross_track_m"][junction]),
        "cross_track_m_road": stats(column["cross_track_m"][~junction]),
        "heading_deg": stats(column["heading_deg"]),
        "speed_error_mps": stats(column["speed_mps"] - column["reference_mps"]),
    }


def plot(rows: list[dict], path: Path, title: str) -> None:
    """Three panels with one axis each, for a single route."""
    x = [r["progress_m"] for r in rows]
    fig, axes = plt.subplots(3, 1, figsize=(9, 7), sharex=True, facecolor="white")
    for ax in axes:
        start = None
        for i, r in enumerate(rows + [{"in_junction": 0}]):
            if r["in_junction"] and start is None:
                start = x[i]
            elif not r["in_junction"] and start is not None:
                ax.axvspan(start, x[min(i, len(x) - 1)], color="#f2f2f2", lw=0)
                start = None
        ax.grid(axis="y", color="#ececec")
        ax.set_axisbelow(True)
        ax.tick_params(colors="#666666", length=0)
        for side in ax.spines.values():
            side.set_visible(False)
    axes[0].plot(x, [r["cross_track_m"] for r in rows], color="#257de0", lw=2)
    axes[0].set_title("Sideways distance from the route, m (positive = right)", loc="left",
                      fontsize=10)
    axes[1].plot(x, [r["heading_deg"] for r in rows], color="#257de0", lw=2)
    axes[1].set_title("Heading error, degrees", loc="left", fontsize=10)
    axes[2].plot(x, [r["reference_mps"] for r in rows], color="#f47230", lw=2, ls="--",
                 label="Target")
    axes[2].plot(x, [r["speed_mps"] for r in rows], color="#257de0", lw=2, label="Actual")
    axes[2].set_title("Speed, m/s", loc="left", fontsize=10)
    axes[2].set_ylim(bottom=0)
    axes[2].legend(frameon=False, ncol=2, loc="upper right", bbox_to_anchor=(1, 1.18))
    axes[2].set_xlabel("Distance along the route, m (grey = junction)", color="#666666")
    fig.suptitle(title, x=0.01, ha="left", fontsize=12, color="#191919")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--routes", type=int, default=10)
    parser.add_argument("--seed", type=int, default=300)
    parser.add_argument("--out", type=Path, default=ROOT / "docs" / "results")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    sim, cfg = load_config(DEFAULT_CONFIG), load_control_config(ROOT / "configs" / "control.yaml")
    args.out.mkdir(parents=True, exist_ok=True)
    logs, routes = [], []
    with CarlaSession(sim) as session:
        points = session.world.get_map().get_spawn_points()
        ego = session.spawn_ego()
        session.tick()
        for i in range(args.routes):
            seed = args.seed + i
            begin = time.perf_counter()
            rows, done, length = drive(session, ego, cfg, seed, points[seed * 37 % len(points)])
            summary = {"seed": seed, "completed": done, "length_m": round(length, 1),
                       "sim_time_s": round(len(rows) * sim.world.fixed_delta_s, 1),
                       "steps_per_s": round(len(rows) / (time.perf_counter() - begin)),
                       **summarise(rows)}
            log.info("%s", json.dumps(summary))
            logs.append(rows)
            routes.append(summary)
    if not any(logs):
        return 1
    result = {"town": sim.world.town, "completed": sum(r["completed"] for r in routes),
              "routes": len(routes), "all": summarise([r for rows in logs for r in rows]),
              "per_route": routes}
    (args.out / "control.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    with (args.out / "control_route.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, FIELDS)
        writer.writeheader()
        writer.writerows({k: round(v, 4) for k, v in r.items()} for r in logs[0])
    plot(logs[0], args.out / "control.png",
         f"Route following in {sim.world.town}, true route points, seed {args.seed}")
    print(json.dumps({k: v for k, v in result.items() if k != "per_route"}, indent=2))
    return 0 if result["completed"] == result["routes"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
