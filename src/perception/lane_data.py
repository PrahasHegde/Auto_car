"""Training data for the lane network."""

from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset


def read_lane_frames(root: Path, split: str) -> list[dict]:
    """Metadata of every frame with a usable lane label."""
    rows = [json.loads(line) for path in sorted((root / "meta" / split).glob("*.jsonl"))
            for line in path.read_text(encoding="utf-8").splitlines()]
    return [row for row in rows if row["lane_valid"]]


def load_frame(root: Path, split: str, stem: str) -> tuple[np.ndarray, np.ndarray]:
    image = cv2.imread(str(root / "images" / split / f"{stem}.jpg"))
    mask = cv2.imread(str(root / "lane_masks" / split / f"{stem}.png"), cv2.IMREAD_GRAYSCALE)
    if image is None or mask is None:
        raise FileNotFoundError(f"image or mask of {stem} is missing in {root}")
    return image, mask > 0


def moved_camera_homography(
    k: np.ndarray, camera_height_m: float, yaw_deg: float, right_m: float
) -> np.ndarray:
    """Pixel mapping after the camera turns right by `yaw_deg` and moves right by `right_m`.

    Turning is exact for the whole picture. Moving is exact for the flat road only,
    which is the part that matters for lanes.
    """
    angle = math.radians(yaw_deg)
    turn = np.array([[math.cos(angle), 0, -math.sin(angle)], [0, 1, 0],
                     [math.sin(angle), 0, math.cos(angle)]])
    # Every road point has y = camera height, so moving becomes part of a 3x3 matrix.
    move = np.eye(3)
    move[0, 1] = -right_m / camera_height_m
    return k @ turn @ move @ np.linalg.inv(k)


class LaneDataset(Dataset):
    """Returns (RGB uint8 image, lane mask, valid pixels)."""

    def __init__(self, root: Path, split: str, k: np.ndarray, camera_height_m: float,
                 augment: dict[str, float] | None) -> None:
        self.root, self.split = root, split
        self.k, self.height_m, self.augment = k, camera_height_m, augment
        self.stems = [row["stem"] for row in read_lane_frames(root, split)]

    def __len__(self) -> int:
        return len(self.stems)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        image, mask = load_frame(self.root, self.split, self.stems[index])
        valid = np.ones(mask.shape, np.uint8)
        if self.augment:
            image, mask, valid = self._augment(image, mask, valid)
        rgb = torch.from_numpy(image[:, :, ::-1].copy()).permute(2, 0, 1)
        return rgb, torch.from_numpy(mask.astype(np.float32)), torch.from_numpy(
            valid.astype(np.float32))

    def _augment(self, image, mask, valid):
        def uniform(low: float, high: float) -> float:
            return float(torch.empty(1).uniform_(low, high))  # seeded per worker by PyTorch

        cfg = self.augment
        if uniform(0, 1) < cfg["move_probability"]:
            h = moved_camera_homography(
                self.k, self.height_m, uniform(-cfg["max_yaw_deg"], cfg["max_yaw_deg"]),
                uniform(-cfg["max_shift_m"], cfg["max_shift_m"]))
            size = (image.shape[1], image.shape[0])
            image = cv2.warpPerspective(image, h, size, borderMode=cv2.BORDER_REFLECT_101)
            mask = cv2.warpPerspective(mask.astype(np.uint8), h, size, flags=cv2.INTER_NEAREST) > 0
            # Pixels from outside the original picture have no true label.
            valid = cv2.warpPerspective(valid, h, size, flags=cv2.INTER_NEAREST)
        # No mirror images: the centre line is always on our left in these towns.
        changed = image.astype(np.float32) * uniform(0.6, 1.4) + uniform(-25, 25)
        gray = changed.mean(axis=2, keepdims=True)
        changed = gray + (changed - gray) * uniform(0.6, 1.4)
        if uniform(0, 1) < 0.2:
            changed = cv2.GaussianBlur(changed, (5, 5), 0)
        return np.clip(changed, 0, 255).astype(np.uint8), mask, valid
