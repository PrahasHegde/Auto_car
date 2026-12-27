"""Compare the lane methods: accuracy, robustness and speed.

Develop with `--split val` (Town01). Run `--split test` (Town02) only for final scores.
"""

from __future__ import annotations

import argparse
import json
import logging
import platform
import time
from collections import defaultdict
from pathlib import Path

from _bootstrap import DEFAULT_CONFIG, ROOT

import cv2
import matplotlib
import numpy as np
import psutil
import torch
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.evaluation.lanes import LaneScore, centre_offset_m, mask_iou
from src.perception.camera import intrinsics
from src.perception.lane_classical import ClassicalLaneConfig, ClassicalLaneDetector
from src.perception.lane_data import load_frame, moved_camera_homography, read_lane_frames
from src.perception.lane_model import LearnedLaneDetector
from src.sim.config import load_config
from src.sim.dataset_config import load_dataset_config

log = logging.getLogger("evaluate_lanes")
FIXED, CLASSICAL, LEARNED = "Fixed shape", "OpenCV", "Neural network"
COLORS = {LEARNED: "#257de0", CLASSICAL: "#f47230", FIXED: "#00b894"}
MARKERS = {LEARNED: "o", CLASSICAL: "s", FIXED: "D"}


class FixedShape:
    """Ignores the picture and always answers with the average training lane."""

    def __init__(self, root: Path) -> None:
        total, rows = 0.0, read_lane_frames(root, "train")[::5]
        for row in rows:
            total = total + load_frame(root, "train", row["stem"])[1].astype(np.float64)
        self.mask = total / len(rows) > 0.5

    def predict(self, image: np.ndarray) -> np.ndarray:
        return self.mask


def measure_fps(detector, images: list[np.ndarray]) -> dict[str, float]:
    """One picture at a time, from BGR image to finished mask in normal memory."""
    for image in images[:20]:
        detector.predict(image)  # the first calls are slow and not typical
    times = []
    for image in images:
        begin = time.perf_counter()
        detector.predict(image)
        times.append(time.perf_counter() - begin)
    return {"fps": round(1 / float(np.mean(times)), 1),
            "p95_ms": round(1000 * float(np.percentile(times, 95)), 2)}


def plot(by_weather: dict, path: Path, split: str, town: str) -> None:
    weathers = list(by_weather[LEARNED])
    order = sorted(weathers, key=lambda w: by_weather[LEARNED][w]["mean_iou"])
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), sharey=True, facecolor="white")
    panels = (("mean_iou", "Mean IoU (higher is better)"),
              ("p95_centre_error_m", "Lane-centre error at 10 m, 95th percentile (m, lower is better)"))
    for ax, (key, title) in zip(axes, panels):
        for y in range(len(order)):
            ax.axhline(y, color="#ececec", lw=1, zorder=0)
        for name in (LEARNED, CLASSICAL, FIXED):
            values = [by_weather[name][w][key] for w in order]
            ax.plot(values, range(len(order)), MARKERS[name], color=COLORS[name], ms=9,
                    mec="white", mew=1.5, label=name, clip_on=False)
        ax.set_title(title, fontsize=10, color="#191919", loc="left")
        ax.tick_params(colors="#666666", length=0)
        for side in ax.spines.values():
            side.set_visible(False)
    axes[0].set_yticks(range(len(order)), [w.replace("_", " ") for w in order])
    axes[1].set_xlim(left=0)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncols=3, frameon=False, labelcolor="#191919")
    fig.suptitle(f"Lane detection by weather, {town} ({split} set)", x=0.01, ha="left",
                 color="#191919", fontsize=12)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("val", "test"), default="val")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    raw = yaml.safe_load((ROOT / "configs" / "lanes.yaml").read_text(encoding="utf-8"))
    sim = load_config(DEFAULT_CONFIG)
    k = intrinsics(sim.camera.width, sim.camera.height, sim.camera.fov_deg)
    height_m, at_m = raw["camera_height_m"], raw["evaluation"]["centre_distance_m"]
    data = load_dataset_config(ROOT / "configs" / "dataset.yaml")
    town = data.splits[args.split].town
    weights, threshold = ROOT / raw["model"]["weights"], raw["model"]["threshold"]
    classical = ClassicalLaneDetector(ClassicalLaneConfig(**raw["classical"]), k, height_m)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    methods = {LEARNED: LearnedLaneDetector(weights, device, threshold), CLASSICAL: classical,
               FIXED: FixedShape(data.root)}

    rows = read_lane_frames(data.root, args.split)
    log.info("%d frames from %s", len(rows), town)
    total = {n: LaneScore() for n in methods}
    moved = {n: LaneScore() for n in methods}
    weather: dict = {n: defaultdict(LaneScore) for n in methods}
    rng = np.random.default_rng(0)
    speed_images, worst = [], []
    for i, row in enumerate(rows):
        image, truth = load_frame(data.root, args.split, row["stem"])
        if i % max(1, len(rows) // 200) == 0 and len(speed_images) < 200:
            speed_images.append(image)
        true_m = centre_offset_m(truth, at_m, k, height_m)
        # The same frame as if the car were off-centre and angled (simulated).
        h = moved_camera_homography(k, height_m, rng.uniform(-8, 8), rng.uniform(-0.8, 0.8))
        size = (image.shape[1], image.shape[0])
        moved_image = cv2.warpPerspective(image, h, size, borderMode=cv2.BORDER_REFLECT_101)
        near = cv2.INTER_NEAREST
        moved_truth = cv2.warpPerspective(truth.astype(np.uint8), h, size, flags=near) > 0
        valid = cv2.warpPerspective(np.ones(truth.shape, np.uint8), h, size, flags=near) > 0
        moved_m = centre_offset_m(moved_truth, at_m, k, height_m)
        for name, method in methods.items():
            predicted = method.predict(image)
            iou, predicted_m = mask_iou(predicted, truth), centre_offset_m(predicted, at_m, k,
                                                                           height_m)
            total[name].add(iou, predicted_m, true_m)
            weather[name][row["weather"]].add(iou, predicted_m, true_m)
            if name == LEARNED:
                worst.append((iou, row["stem"]))
            predicted = method.predict(moved_image) & valid
            moved[name].add(mask_iou(predicted, moved_truth & valid),
                            centre_offset_m(predicted, at_m, k, height_m), moved_m)

    speed = {f"{LEARNED} (GPU)": measure_fps(methods[LEARNED], speed_images)} \
        if device == "cuda" else {}
    speed[f"{LEARNED} (CPU)"] = measure_fps(LearnedLaneDetector(weights, "cpu", threshold),
                                            speed_images)
    speed[f"{CLASSICAL} (CPU)"] = measure_fps(classical, speed_images)

    result = {
        "split": args.split, "town": town, "frames": len(rows),
        "overall": {n: s.summary() for n, s in total.items()},
        "simulated_off_centre": {n: s.summary() for n, s in moved.items()},
        "by_weather": {n: {w: s.summary() for w, s in sorted(ws.items())}
                       for n, ws in weather.items()},
        "speed": speed,
        "machine": {"gpu": torch.cuda.get_device_name(0) if device == "cuda" else None,
                    "cpu": platform.processor(),
                    "carla_running": any((p.info["name"] or "").startswith("CarlaUE4")
                                         for p in psutil.process_iter(["name"]))},
        "worst_learned_frames": sorted(worst)[:12],
    }
    out = ROOT / "docs" / "results"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"lanes_{args.split}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    plot(result["by_weather"], out / f"lanes_{args.split}.png", args.split, town)
    for title in ("overall", "simulated_off_centre"):
        print(f"\n{title}\n{'':16}{'IoU':>8}{'worst 5%':>10}{'centre med':>12}{'centre p95':>12}"
              f"{'not found %':>13}")
        for name, s in result[title].items():
            print(f"{name:16}{s['mean_iou']:8.3f}{s['worst_5pct_iou']:10.3f}"
                  f"{s['median_centre_error_m']:12.3f}{s['p95_centre_error_m']:12.3f}"
                  f"{s['lane_not_found_pct']:13.2f}")
    print("\nspeed", json.dumps(speed, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
