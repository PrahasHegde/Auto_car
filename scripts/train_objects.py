"""Fine-tune YOLO11n on Town01. CARLA must be closed."""

from __future__ import annotations

import argparse
import logging
import os
import shutil
from pathlib import Path

from _bootstrap import ROOT

os.environ.setdefault("YOLO_CONFIG_DIR", r"C:\carla_av\ultralytics")

import psutil
import torch
import yaml

from src.sim.dataset_config import load_dataset_config

log = logging.getLogger("train_objects")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "objects.yaml")
    parser.add_argument("--resume", action="store_true", help="continue an interrupted training")
    parser.add_argument("--quick", type=float, metavar="SHARE",
                        help="one epoch on this share of the data, to measure speed")
    parser.add_argument("--workers", type=int, help="override the loader processes in the config")
    parser.add_argument("--image-size", type=int, help="override the size in the config")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if any((p.info["name"] or "").startswith("CarlaUE4") for p in psutil.process_iter(["name"])):
        log.error("Close CARLA first: training and CARLA do not fit in memory together")
        return 1
    if not torch.cuda.is_available():
        log.error("CUDA is not available")
        return 1

    from ultralytics import YOLO, settings
    from ultralytics.models.yolo.detect import DetectionTrainer

    class LowMemoryTrainer(DetectionTrainer):
        """Load validation pictures in the main process.

        Ultralytics starts twice as many loader processes for validation as for training and
        keeps them all. On Windows each one reserves more than 2 GB.
        """

        def get_dataloader(self, dataset_path, batch_size=16, rank=0, mode="train"):
            workers = self.args.workers
            self.args.workers = workers if mode == "train" else 0
            try:
                return super().get_dataloader(dataset_path, batch_size, rank, mode)
            finally:
                self.args.workers = workers

    settings.update({"sync": False})  # no usage reporting
    raw = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    model_cfg, cfg = raw["model"], dict(raw["training"])
    runs = Path(r"C:\carla_av\runs")
    name = "objects_quick" if args.quick else "objects"
    last = runs / name / "weights" / "last.pt"
    if args.resume:
        extra = {} if args.workers is None else {"workers": args.workers}
        YOLO(str(last)).train(trainer=LowMemoryTrainer, resume=True, **extra)
    else:
        size = args.image_size or model_cfg["image_size"]
        options = {"batch": cfg.pop("batch_size"), "imgsz": size, **cfg}
        if args.workers is not None:
            options["workers"] = args.workers
        if args.quick:
            options |= {"epochs": 1, "fraction": args.quick, "close_mosaic": 0}
        YOLO(model_cfg["base_weights"]).train(
            trainer=LowMemoryTrainer,
            data=str(load_dataset_config(ROOT / "configs" / "dataset.yaml").root / "data.yaml"),
            project=str(runs), name=name, exist_ok=True, device=0, amp=True, plots=True,
            cache=False, **options)
    if not args.quick:
        best = runs / name / "weights" / "best.pt"
        shutil.copy2(best, ROOT / model_cfg["weights"])
        log.info("Best weights copied to %s", model_cfg["weights"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
