"""Train the lane network on Town01. CARLA must be closed."""

from __future__ import annotations

import argparse
import csv
import logging
import os
import time
from pathlib import Path

from _bootstrap import DEFAULT_CONFIG, ROOT

os.environ.setdefault("TORCH_HOME", r"C:\carla_av\weights\torch")

import psutil
import torch
import yaml
from torch.utils.data import DataLoader, Subset

from src.perception.camera import intrinsics
from src.perception.lane_data import LaneDataset
from src.perception.lane_model import LaneNet
from src.sim.config import load_config
from src.sim.dataset_config import load_dataset_config

log = logging.getLogger("train_lanes")


def carla_is_running() -> bool:
    return any((p.info["name"] or "").startswith("CarlaUE4")
               for p in psutil.process_iter(["name"]))


def lane_loss(logits: torch.Tensor, truth: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Per-pixel cross-entropy plus Dice, which rewards overlap of the whole shape."""
    pixel = torch.nn.functional.binary_cross_entropy_with_logits(logits, truth, reduction="none")
    pixel = (pixel * valid).sum() / valid.sum().clamp(min=1)
    p = torch.sigmoid(logits) * valid
    t = truth * valid
    overlap = (p * t).sum((1, 2))
    dice = 1 - (2 * overlap + 1) / (p.sum((1, 2)) + t.sum((1, 2)) + 1)
    return pixel + dice.mean()


@torch.inference_mode()
def validate(model: LaneNet, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    total, count = 0.0, 0
    for images, truth, _ in loader:
        with torch.autocast(device.type, dtype=torch.float16):
            logits = model(images.to(device).float())
        predicted, real = logits > 0, truth.to(device) > 0
        inter = (predicted & real).sum((1, 2)).float()
        union = (predicted | real).sum((1, 2)).float().clamp(min=1)
        total += float((inter / union).sum())
        count += len(images)
    return total / count


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "lanes.yaml")
    parser.add_argument("--quick", action="store_true", help="tiny run to test the script")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    if carla_is_running():
        log.error("Close CARLA first: training and CARLA do not fit in memory together")
        return 1
    if not torch.cuda.is_available():
        log.error("CUDA is not available")
        return 1
    raw = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    cfg = raw["training"]
    camera = load_config(DEFAULT_CONFIG).camera
    k = intrinsics(camera.width, camera.height, camera.fov_deg)
    root = load_dataset_config(ROOT / "configs" / "dataset.yaml").root
    torch.manual_seed(cfg["seed"])
    device = torch.device("cuda")

    train_set = LaneDataset(root, "train", k, raw["camera_height_m"], cfg)
    val_set = LaneDataset(root, "val", k, raw["camera_height_m"], None)
    if args.quick:
        train_set, val_set = Subset(train_set, range(160)), Subset(val_set, range(80))
    epochs = 1 if args.quick else cfg["epochs"]
    options = {"batch_size": cfg["batch_size"], "num_workers": cfg["workers"],
               "pin_memory": True, "persistent_workers": True}
    train_loader = DataLoader(train_set, shuffle=True, drop_last=True, **options)
    val_loader = DataLoader(val_set, **options)
    log.info("%d training and %d validation frames", len(train_set), len(val_set))

    model = LaneNet(pretrained_backbone=True).to(device)
    log.info("%.2f million parameters", sum(p.numel() for p in model.parameters()) / 1e6)
    optimizer = torch.optim.AdamW(model.parameters(), cfg["learning_rate"],
                                  weight_decay=cfg["weight_decay"])
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, cfg["learning_rate"],
                                                   total_steps=epochs * len(train_loader))
    scaler = torch.amp.GradScaler("cuda")
    weights = ROOT / raw["model"]["weights"]
    if args.quick:
        weights = weights.with_name("quick_test.pt")
    weights.parent.mkdir(parents=True, exist_ok=True)
    history, best = [], -1.0
    for epoch in range(1, epochs + 1):
        model.train()
        started, running = time.monotonic(), 0.0
        for images, truth, valid in train_loader:
            images = images.to(device, non_blocking=True).float()
            truth, valid = truth.to(device, non_blocking=True), valid.to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.float16):
                logits = model(images)
            loss = lane_loss(logits.float(), truth, valid)
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            schedule.step()
            running += loss.item()
        iou = validate(model, val_loader, device)
        history.append({"epoch": epoch, "train_loss": round(running / len(train_loader), 5),
                        "val_iou": round(iou, 5)})
        log.info("epoch %2d  loss %.4f  Town01 validation IoU %.4f  %.0f s  GPU peak %.0f MiB",
                 epoch, history[-1]["train_loss"], iou, time.monotonic() - started,
                 torch.cuda.max_memory_allocated() / 2**20)
        if iou > best:
            best = iou
            torch.save({"model": model.state_dict(), "epoch": epoch, "val_iou": iou,
                        "config": cfg}, weights)
        with weights.with_suffix(".csv").open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, history[0])
            writer.writeheader()
            writer.writerows(history)
    log.info("Best validation IoU %.4f, saved to %s", best, weights)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
