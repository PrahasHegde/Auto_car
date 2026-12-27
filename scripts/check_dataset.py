"""Check the dataset, count classes and draw samples for a human to review."""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from _bootstrap import DEFAULT_CONFIG, ROOT

import cv2
import numpy as np

from src.perception.camera import intrinsics
from src.sim.config import load_config
from src.sim.dataset_config import load_dataset_config
from src.sim.labeling import CLASS_NAMES, LIGHT_GREEN, LIGHT_RED, LIGHT_YELLOW

COLORS = [(255, 160, 0), (255, 0, 255), (0, 0, 255), (0, 220, 255), (0, 255, 0)]  # BGR


def read_labels(path: Path, width: int, height: int) -> list[tuple[int, int, int, int, int]]:
    boxes = []
    for line in path.read_text(encoding="utf-8").splitlines():
        cls, cx, cy, w, h = line.split()
        x, y, bw, bh = (float(v) for v in (cx, cy, w, h))
        if not (0 <= int(cls) < len(CLASS_NAMES) and 0 < bw <= 1 and 0 < bh <= 1
                and x - bw / 2 >= -1e-5 and x + bw / 2 <= 1 + 1e-5
                and y - bh / 2 >= -1e-5 and y + bh / 2 <= 1 + 1e-5):
            raise ValueError(f"bad label in {path}: {line}")
        boxes.append((int(cls), round((x - bw / 2) * width), round((y - bh / 2) * height),
                      round((x + bw / 2) * width), round((y + bh / 2) * height)))
    return boxes


def lit_lamp(crop: np.ndarray) -> int | None:
    """Guess the light colour from the picture alone: red on top, green at the bottom."""
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV).astype(float)
    glow = hsv[:, :, 1] * hsv[:, :, 2]
    thirds = [part.max() for part in np.array_split(glow, 3, axis=0)]
    order = np.argsort(thirds)
    if thirds[order[2]] < 1.3 * thirds[order[1]]:
        return None  # not clear enough to judge
    return (LIGHT_RED, LIGHT_YELLOW, LIGHT_GREEN)[order[2]]


def paint_offsets_m(image: np.ndarray, mask: np.ndarray, k: np.ndarray, height_m: float) -> list:
    """Sideways distance from the lane label's left edge to the yellow paint in the picture.

    This tests the lane labels against the picture. It should be close to zero.
    """
    yellowness = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)[:, :, 2].astype(float)
    offsets = []
    for row in range(250, 335, 6):
        px_per_m = (row - k[1, 2]) / height_m
        label = np.flatnonzero(mask[row])
        if len(label) < 50 or label[0] < px_per_m:
            continue
        start = int(label[0] - px_per_m)
        near_edge = yellowness[row, start:int(label[0] + px_per_m)]
        paint = np.flatnonzero(near_edge - np.median(yellowness[row]) > 15)
        if len(paint) >= 2:
            offsets.append((start + paint.mean() - label[0]) / px_per_m)
    return offsets


def draw(image: np.ndarray, mask: np.ndarray, boxes: list, lane_valid: bool) -> np.ndarray:
    out = image.copy()
    if lane_valid:
        out[mask > 0] = (0.6 * out[mask > 0] + 0.4 * np.array([200, 200, 0])).astype(np.uint8)
    for cls, x0, y0, x1, y1 in boxes:
        cv2.rectangle(out, (x0 - 1, y0 - 1), (x1, y1), COLORS[cls], 1)
        cv2.putText(out, CLASS_NAMES[cls], (x0, max(8, y0 - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.35,
                    COLORS[cls], 1, cv2.LINE_AA)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path)
    parser.add_argument("--samples", type=int, default=6, help="samples per weather")
    args = parser.parse_args()
    config = load_dataset_config(ROOT / "configs" / "dataset.yaml")
    root = args.root or config.root
    rng = random.Random(0)
    camera = load_config(DEFAULT_CONFIG).camera
    k = intrinsics(camera.width, camera.height, camera.fov_deg)
    paint: dict[str, list[float]] = defaultdict(list)
    problems: list[str] = []
    sheets: dict[str, list] = defaultdict(list)
    print(f"{'split':6}{'town':8}{'frames':>7}{'lanes':>7}" + "".join(f"{n:>14}" for n in CLASS_NAMES)
          + f"{'empty':>7}")
    agreement: Counter = Counter()
    disagreements: list[str] = []
    for split, split_cfg in config.splits.items():
        rows = [json.loads(line) for path in sorted((root / "meta" / split).glob("*.jsonl"))
                for line in path.read_text(encoding="utf-8").splitlines()]
        stems = {r["stem"] for r in rows}
        for kind in ("images", "labels", "lane_masks"):
            found = {p.stem for p in (root / kind / split).glob("*")}
            if found != stems:
                problems.append(f"{split}/{kind}: {len(stems - found)} missing, "
                                f"{len(found - stems)} extra")
        if wrong := {r["town"] for r in rows} - {split_cfg.town}:
            problems.append(f"{split} contains frames from {wrong}")
        counts: Counter = Counter()
        empty = lanes = 0
        for row in rows:
            image = cv2.imread(str(root / "images" / split / f"{row['stem']}.jpg"))
            if image is None:
                problems.append(f"unreadable image {row['stem']}")
                continue
            height, width = image.shape[:2]
            boxes = read_labels(root / "labels" / split / f"{row['stem']}.txt", width, height)
            if len(boxes) != len(row["distances_m"]):
                problems.append(f"{row['stem']}: label and metadata counts differ")
            counts.update(b[0] for b in boxes)
            empty += not boxes
            lanes += row["lane_valid"]
            if row["lane_valid"]:
                mask = cv2.imread(str(root / "lane_masks" / split / f"{row['stem']}.png"), 0)
                paint[split] += paint_offsets_m(image, mask, k, camera.z)
            for cls, x0, y0, x1, y1 in boxes:
                if cls >= LIGHT_RED and y1 - y0 >= 15:
                    guess = lit_lamp(image[y0:y1, x0:x1])
                    verdict = ("unclear" if guess is None else
                               "agree" if guess == cls else "disagree")
                    agreement[verdict] += 1
                    if verdict == "disagree":
                        disagreements.append(f"{row['stem']} labelled {CLASS_NAMES[cls]}, looks "
                                             f"{CLASS_NAMES[guess]}, box {(x0, y0, x1, y1)}")
            sheets[f"{split}_{row['weather']}"].append((row, boxes))
        print(f"{split:6}{split_cfg.town:8}{len(rows):7}{lanes:7}"
              + "".join(f"{counts[i]:14}" for i in range(len(CLASS_NAMES))) + f"{empty:7}")
    print(f"\nLight colour label compared with the picture (lights 15 px or taller): "
          f"{dict(agreement)}")
    for line in disagreements[:20]:
        print("  differs:", line)

    for split, offsets in paint.items():
        middle = float(np.median(offsets))
        print(f"Yellow paint compared with the lane label's left edge, {split}: "
              f"median {middle:+.3f} m over {len(offsets)} rows")
        if abs(middle) > 0.12:
            problems.append(f"{split}: lane labels do not line up with the painted line")

    out_dir = root / "samples"
    out_dir.mkdir(exist_ok=True)
    for name, items in sheets.items():
        split = name.split("_")[0]
        picked = rng.sample(items, min(args.samples, len(items)))
        tiles = []
        for row, boxes in picked:
            image = cv2.imread(str(root / "images" / split / f"{row['stem']}.jpg"))
            mask = cv2.imread(str(root / "lane_masks" / split / f"{row['stem']}.png"), 0)
            tiles.append(draw(image, mask, boxes, row["lane_valid"]))
        while len(tiles) % 3:
            tiles.append(np.zeros_like(tiles[0]))
        grid = np.vstack([np.hstack(tiles[i:i + 3]) for i in range(0, len(tiles), 3)])
        cv2.imwrite(str(out_dir / f"{name}.jpg"), grid)
    print(f"Sample sheets: {out_dir}")
    for problem in problems:
        print("PROBLEM:", problem)
    print("Integrity: " + ("FAILED" if problems else "OK"))
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
