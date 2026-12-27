"""Scores for lane masks."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


def mask_iou(predicted: np.ndarray, truth: np.ndarray) -> float:
    """Intersection over union. Two empty masks agree perfectly."""
    union = np.logical_or(predicted, truth).sum()
    return 1.0 if union == 0 else float(np.logical_and(predicted, truth).sum() / union)


def centre_offset_m(
    mask: np.ndarray, distance_m: float, k: np.ndarray, camera_height_m: float
) -> float | None:
    """Sideways position of the lane centre at a distance ahead (right is positive).

    None if the lane is not visible in that image row.
    """
    row = round(k[1, 1] * camera_height_m / distance_m + k[1, 2])
    columns = np.flatnonzero(mask[row]) if 0 <= row < mask.shape[0] else np.array([])
    if len(columns) == 0:
        return None
    centre = (columns[0] + columns[-1] + 1) / 2
    return float((centre - k[0, 2]) * distance_m / k[0, 0])


@dataclass
class LaneScore:
    """Collects results over many frames."""

    ious: list[float] = field(default_factory=list)
    centre_errors_m: list[float] = field(default_factory=list)
    centre_missing: int = 0

    def add(self, iou: float, predicted_m: float | None, true_m: float | None) -> None:
        self.ious.append(iou)
        if true_m is None:
            return
        if predicted_m is None:
            self.centre_missing += 1
        else:
            self.centre_errors_m.append(abs(predicted_m - true_m))

    def summary(self) -> dict[str, float | int | None]:
        errors = np.array(self.centre_errors_m)
        judged = len(errors) + self.centre_missing
        return {
            "frames": len(self.ious),
            "mean_iou": round(float(np.mean(self.ious)), 4) if self.ious else None,
            "worst_5pct_iou": round(float(np.percentile(self.ious, 5)), 4) if self.ious else None,
            "median_centre_error_m": round(float(np.median(errors)), 3) if len(errors) else None,
            "p95_centre_error_m": round(float(np.percentile(errors, 95)), 3) if len(errors) else None,
            "lane_not_found_pct": round(100 * self.centre_missing / judged, 2) if judged else None,
        }
