"""Record the labelled dataset. Run it again to continue after an interruption."""

from __future__ import annotations

import argparse
import logging
import time
from dataclasses import replace
from pathlib import Path

from _bootstrap import DEFAULT_CONFIG, ROOT

import carla
import yaml

from src.sim.config import load_config, town_of
from src.sim.dataset_config import load_dataset_config, plan_sessions
from src.sim.labeling import CLASS_NAMES
from src.sim.recorder import SessionRecorder

log = logging.getLogger("record_dataset")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--dataset", type=Path, default=ROOT / "configs" / "dataset.yaml")
    parser.add_argument("--split", choices=("train", "val", "test"), action="append",
                        help="record only this split; may be repeated")
    parser.add_argument("--weather", help="record only this weather")
    parser.add_argument("--frames", type=int, help="frames per session, for a quick trial")
    parser.add_argument("--root", type=Path, help="different output folder, for a quick trial")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        datefmt="%H:%M:%S")
    sim, data = load_config(args.config), load_dataset_config(args.dataset)
    if args.frames and not args.root:
        parser.error("--frames is for trials; also give --root so the real dataset stays intact")
    if args.root:
        data = replace(data, root=args.root)

    plans = [p for p in plan_sessions(data)
             if (not args.split or p.split in args.split)
             and (not args.weather or p.weather == args.weather)]
    if args.frames:
        plans = [replace(p, frames=args.frames) for p in plans]
    recorders = [SessionRecorder(sim, data, p) for p in plans]
    todo = [r for r in recorders if not r.meta_path.exists()]
    log.info("%d sessions selected, %d already complete", len(recorders),
             len(recorders) - len(todo))
    if not todo:
        return 0

    client = carla.Client(sim.server.host, sim.server.port)
    client.set_timeout(sim.server.timeout_s)
    town = town_of(client.get_world().get_map().name)
    # Changing town inside a running server is slow and unstable, so skip those sessions.
    here = [r for r in todo if r.plan.town == town]
    if len(here) < len(todo):
        others = sorted({r.plan.town for r in todo} - {town})
        log.warning("CARLA is running %s. Restart it with --town %s for the other %d sessions",
                    town, others[0], len(todo) - len(here))
    for i, recorder in enumerate(here, 1):
        started = time.monotonic()
        count = recorder.record()
        log.info("[%d/%d] %s: %d frames in %.0f s", i, len(here), recorder.plan.name, count,
                 time.monotonic() - started)
    (data.root / "data.yaml").write_text(yaml.safe_dump({
        "path": str(data.root), "train": "images/train", "val": "images/val",
        "test": "images/test", "names": dict(enumerate(CLASS_NAMES)),
    }, sort_keys=False), encoding="utf-8")
    return 0 if len(here) == len(todo) else 2


if __name__ == "__main__":
    raise SystemExit(main())
