"""Phase 0 demo: spawn a car, save camera frames, measure speed, clean up."""

from __future__ import annotations

import argparse
import json
import logging
import subprocess
import time
from datetime import datetime
from pathlib import Path

from _bootstrap import DEFAULT_CONFIG

import carla
import cv2
import psutil

from src.sim.config import load_config
from src.sim.session import CarlaSession

log = logging.getLogger("capture_frames")


def gpu_memory_mib() -> int | None:
    """Total GPU memory in use by all programs, or None if unavailable."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, check=True, timeout=10,
        ).stdout
        return int(out.split()[0])
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return None


def carla_ram_mib() -> float:
    total = 0
    for process in psutil.process_iter(["name", "memory_info"]):
        if (process.info["name"] or "").startswith("CarlaUE4") and process.info["memory_info"]:
            total += process.info["memory_info"].rss
    return total / 2**20


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--ticks", type=int, default=200)
    parser.add_argument("--save-every", type=int, default=20)
    parser.add_argument("--fail-at", type=int, help="raise an error at this tick, to test cleanup")
    args = parser.parse_args()
    if args.ticks < 1 or args.save_every < 1:
        parser.error("--ticks and --save-every must be at least 1")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    cfg = load_config(args.config)
    out_dir = Path(cfg.output.root) / f"phase0_{datetime.now():%Y%m%d_%H%M%S}"

    with CarlaSession(cfg) as session:
        out_dir.mkdir(parents=True)  # only once connected, so failures leave no empty folder
        leftovers = [a for a in session.world.get_actors()
                     if a.type_id.startswith(("vehicle.", "walker.", "sensor."))]
        log.info("Vehicles, walkers and sensors before spawning: %d", len(leftovers))
        ego = session.spawn_ego()
        camera = session.attach_camera(ego, cfg.camera)
        for _ in range(20):  # let the car settle on its wheels
            camera.read(session.tick())
        start_location = ego.get_location()

        saved = 0
        loop_s = 0.0
        for i in range(args.ticks):
            if i == args.fail_at:
                raise RuntimeError("deliberate failure requested by --fail-at")
            begin = time.perf_counter()
            ego.apply_control(carla.VehicleControl(throttle=0.3))
            image = camera.read(session.tick())
            loop_s += time.perf_counter() - begin
            if i % args.save_every == 0:
                path = out_dir / f"frame_{i:05d}.png"
                if not cv2.imwrite(str(path), image):
                    raise OSError(f"could not write {path}")
                saved += 1
        stats = {
            "town": cfg.world.town,
            "ticks": args.ticks,
            "frames_saved": saved,
            "loop_fps": round(args.ticks / loop_s, 1),
            "distance_m": round(ego.get_location().distance(start_location), 1),
            "gpu_memory_used_all_programs_mib": gpu_memory_mib(),
            "carla_ram_mib": round(carla_ram_mib()),
            "system_ram_available_mib": round(psutil.virtual_memory().available / 2**20),
        }
    (out_dir / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=2))
    log.info("Saved %d frames to %s", saved, out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
