"""Score the object detector: mAP per class, recall by distance and weather, speed.

Develop with `--split val` (Town01). Run `--split test` (Town02) only for final scores.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from collections import Counter, defaultdict
from pathlib import Path

from _bootstrap import ROOT

from src.perception.object_detector import CLASS_NAMES, ObjectDetector  # sets YOLO_CONFIG_DIR

import cv2
import matplotlib
import numpy as np
import torch
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.evaluation.objects import LIGHTS, match_boxes
from src.sim.dataset_config import load_dataset_config

log = logging.getLogger("evaluate_objects")
RANGES_M = ((0, 10), (10, 20), (20, 30), (30, 45), (45, 1000))
GROUPS = {"Vehicle": (0,), "Pedestrian": (1,), "Traffic light": LIGHTS}
COLORS = {"Vehicle": "#257de0", "Pedestrian": "#f47230", "Traffic light": "#00b894"}
MARKERS = {"Vehicle": "o", "Pedestrian": "s", "Traffic light": "D"}


def range_name(low: int, high: int) -> str:
    return f"{low}-{high} m" if high < 1000 else f"over {low} m"


def read_truth(path: Path, width: int, height: int) -> tuple[list[int], list[tuple]]:
    classes, boxes = [], []
    for line in path.read_text(encoding="utf-8").splitlines():
        c, cx, cy, w, h = line.split()
        x, y, w, h = float(cx) * width, float(cy) * height, float(w) * width, float(h) * height
        classes.append(int(c))
        boxes.append((x - w / 2, y - h / 2, x + w / 2, y + h / 2))
    return classes, boxes


def plot_recall(recall: dict, path: Path, title: str) -> None:
    names = [range_name(*r) for r in RANGES_M]
    fig, ax = plt.subplots(figsize=(8, 4.2), facecolor="white")
    for group, values in recall.items():
        y = [values[n]["recall"] for n in names]
        ax.plot(names, [np.nan if v is None else v for v in y], color=COLORS[group], lw=2,
                marker=MARKERS[group], ms=8, mec="white", mew=1.5, label=group, clip_on=False)
    ax.set_ylim(0, 1)
    ax.set_title(title, loc="left", fontsize=11, color="#191919", pad=12)
    ax.set_ylabel("Share of objects found", color="#666666")
    ax.set_xlabel("Distance from the camera", color="#666666")
    ax.grid(axis="y", color="#ececec")
    ax.set_axisbelow(True)
    ax.tick_params(colors="#666666", length=0)
    for side in ax.spines.values():
        side.set_visible(False)
    ax.legend(frameon=False, loc="lower left", labelcolor="#191919")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("val", "test"), default="val")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    cfg = yaml.safe_load((ROOT / "configs" / "objects.yaml").read_text(encoding="utf-8"))["model"]
    data = load_dataset_config(ROOT / "configs" / "dataset.yaml")
    town = data.splits[args.split].town
    device = "cuda" if torch.cuda.is_available() else "cpu"
    detector = ObjectDetector(ROOT / cfg["weights"], cfg["image_size"], cfg["confidence"], cfg["nms_iou"],
                              device)

    # Part 1: standard mAP, computed by Ultralytics over all confidence levels.
    scores = detector.model.val(data=str(data.root / "data.yaml"), split=args.split,
                                imgsz=cfg["image_size"], batch=4, workers=0, device=device,
                                plots=False, verbose=False, project=r"C:\carla_av\runs",
                                name=f"objects_eval_{args.split}", exist_ok=True).box
    per_class = {CLASS_NAMES[c]: {"map50": round(float(scores.ap50[i]), 4),
                                  "map50_95": round(float(scores.ap[i]), 4)}
                 for i, c in enumerate(scores.ap_class_index)}

    # Part 2: behaviour at the confidence limit used for driving.
    found_by_range: dict = {g: defaultdict(lambda: [0, 0]) for g in GROUPS}
    found_by_weather: dict = defaultdict(lambda: [0, 0])
    totals = {name: Counter() for name in CLASS_NAMES}
    light_confusion: Counter = Counter()
    speed_images: list[np.ndarray] = []
    rows = [json.loads(line) for p in sorted((data.root / "meta" / args.split).glob("*.jsonl"))
            for line in p.read_text(encoding="utf-8").splitlines()]
    for i, row in enumerate(rows):
        image = cv2.imread(str(data.root / "images" / args.split / f"{row['stem']}.jpg"))
        if i % max(1, len(rows) // 200) == 0 and len(speed_images) < 200:
            speed_images.append(image)
        height, width = image.shape[:2]
        classes, boxes = read_truth(data.root / "labels" / args.split / f"{row['stem']}.txt",
                                    width, height)
        found = detector.detect(image)
        found_boxes = [d.box for d in found]
        same = np.array([[c == d.class_id for d in found] for c in classes],
                        dtype=bool).reshape(len(classes), len(found))
        matches = match_boxes(boxes, found_boxes, 0.5, same)
        for d in found:
            totals[d.name]["detections"] += 1
        for t, match in enumerate(matches):
            hit = match is not None
            name = CLASS_NAMES[classes[t]]
            totals[name]["objects"] += 1
            totals[name]["found"] += hit
            found_by_weather[row["weather"]][0] += hit
            found_by_weather[row["weather"]][1] += 1
            distance = row["distances_m"][t]
            if distance is None:
                continue
            group = next(g for g, members in GROUPS.items() if classes[t] in members)
            for low, high in RANGES_M:
                if low <= distance < high:
                    found_by_range[group][range_name(low, high)][0] += hit
                    found_by_range[group][range_name(low, high)][1] += 1
        # Which colour was reported for each true light, whatever the class?
        lights = [t for t, c in enumerate(classes) if c in LIGHTS]
        light_found = [d for d in found if d.class_id in LIGHTS]
        any_colour = match_boxes([boxes[t] for t in lights], [d.box for d in light_found], 0.5)
        for t, match in zip(lights, any_colour):
            seen = "not found" if match is None else light_found[match].name
            light_confusion[f"{CLASS_NAMES[classes[t]]} -> {seen}"] += 1

    speed = {}
    for where, images in ((device, speed_images), ("cpu", speed_images[:60])):
        timed = ObjectDetector(ROOT / cfg["weights"], cfg["image_size"], cfg["confidence"],
                               cfg["nms_iou"], where)
        for image in images[:20]:
            timed.detect(image)
        times = []
        for image in images:
            begin = time.perf_counter()
            timed.detect(image)
            times.append(time.perf_counter() - begin)
        speed[where] = {"fps": round(1 / float(np.mean(times)), 1),
                        "p95_ms": round(1000 * float(np.percentile(times, 95)), 1)}

    def share(pair: list[int]) -> dict:
        return {"recall": round(pair[0] / pair[1], 4) if pair[1] else None, "objects": pair[1]}

    recall_range = {g: {range_name(*r): share(v[range_name(*r)]) for r in RANGES_M}
                    for g, v in found_by_range.items()}
    result = {
        "split": args.split, "town": town, "frames": len(rows), "image_size": cfg["image_size"],
        "map50": round(float(scores.map50), 4), "map50_95": round(float(scores.map), 4),
        "per_class": per_class,
        "at_confidence": cfg["confidence"],
        "precision_recall": {n: {
            "objects": c["objects"],
            "recall": round(c["found"] / c["objects"], 4) if c["objects"] else None,
            "precision": round(c["found"] / c["detections"], 4) if c["detections"] else None,
        } for n, c in totals.items()},
        "recall_by_distance": recall_range,
        "recall_by_weather": {w: share(v) for w, v in sorted(found_by_weather.items())},
        "light_colour": dict(sorted(light_confusion.items())),
        "speed": speed,
    }
    out = ROOT / "docs" / "results"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"objects_{args.split}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    plot_recall(recall_range, out / f"objects_recall_{args.split}.png",
                f"Objects found at each distance, {town} ({args.split} set)")

    print(f"\n{town} ({args.split}), {len(rows)} frames\n{'class':14}{'mAP50':>8}{'mAP50-95':>10}"
          f"{'recall':>8}{'precision':>11}{'objects':>9}")
    for name in CLASS_NAMES:
        ap, pr = per_class.get(name, {"map50": 0, "map50_95": 0}), result["precision_recall"][name]
        print(f"{name:14}{ap['map50']:8.3f}{ap['map50_95']:10.3f}{pr['recall'] or 0:8.3f}"
              f"{pr['precision'] or 0:11.3f}{pr['objects']:9}")
    print(f"{'all':14}{result['map50']:8.3f}{result['map50_95']:10.3f}")
    print("\nrecall by distance")
    for group, values in recall_range.items():
        print(f"  {group:14}" + "  ".join(f"{n}: {v['recall']} ({v['objects']})"
                                          for n, v in values.items()))
    print("recall by weather", {w: v["recall"] for w, v in result["recall_by_weather"].items()})
    print("light colours", result["light_colour"])
    print("speed", result["speed"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
