"""Metres from a single picture, assuming a flat road."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class CameraGeometry:
    width: int
    height: int
    fov_deg: float
    forward_m: float   # camera position from the car's centre
    height_m: float

    @property
    def focal(self) -> float:
        return self.width / (2 * math.tan(math.radians(self.fov_deg) / 2))

    def road_distance(self, row: float | np.ndarray, pitch_rad: float = 0.0) -> float | np.ndarray:
        """Forward distance from the camera of a road point in this pixel row.

        `pitch_rad` is positive when the nose points up. Rows at or above the horizon give inf.
        """
        angle = np.arctan((np.asarray(row, dtype=float) - self.height / 2) / self.focal) - pitch_rad
        with np.errstate(divide="ignore"):
            result = np.where(angle > 1e-3, self.height_m / np.tan(np.maximum(angle, 1e-3)), np.inf)
        return float(result) if result.ndim == 0 else result

    def right(self, column: float | np.ndarray, distance: float | np.ndarray):
        return (column - self.width / 2) / self.focal * distance

    def size_distance(self, pixels: float, metres: float) -> float:
        """Distance of an upright object of known height."""
        return self.focal * metres / max(pixels, 1e-6)
