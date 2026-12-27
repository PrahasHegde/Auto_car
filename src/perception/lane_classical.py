"""Lane detection without learning: colour, edges, top-down view, curve fitting."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class ClassicalLaneConfig:
    near_m: float
    far_m: float
    half_width_m: float
    metres_per_px_x: float
    metres_per_px_z: float
    lane_width_m: float
    yellow_threshold: float
    kerb_threshold: float
    yellow_weight: float
    max_centre_offset_m: float
    max_slope: float
    max_curvature: float
    inlier_m: float
    hypotheses: int
    max_points: int
    min_score: float
    draw_far_m: float


class ClassicalLaneDetector:
    """Finds the yellow line on the left and the dark kerb line on the right.

    Both lines are shifted by half a lane so that they vote for one centre curve
    x = a*z^2 + b*z + c, in metres, with z forward and x to the right.
    """

    def __init__(self, cfg: ClassicalLaneConfig, k: np.ndarray, camera_height_m: float) -> None:
        self.cfg, self.k, self.height_m = cfg, k, camera_height_m
        self.top_size = (round(2 * cfg.half_width_m / cfg.metres_per_px_x),
                         round((cfg.far_m - cfg.near_m) / cfg.metres_per_px_z))
        w, h = self.top_size
        corners = np.array([[-cfg.half_width_m, cfg.far_m], [cfg.half_width_m, cfg.far_m],
                            [cfg.half_width_m, cfg.near_m], [-cfg.half_width_m, cfg.near_m]])
        self.to_top = cv2.getPerspectiveTransform(
            self._road_to_pixels(corners).astype(np.float32),
            np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float32))

    def _road_to_pixels(self, xz: np.ndarray) -> np.ndarray:
        x, z = xz[:, 0], xz[:, 1]
        return np.stack([self.k[0, 0] * x / z + self.k[0, 2],
                         self.k[1, 1] * self.height_m / z + self.k[1, 2]], axis=1)

    def find_line_points(self, image: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Points that may lie on a line: (centre x they vote for, z, weight)."""
        cfg = self.cfg
        top = cv2.warpPerspective(image, self.to_top, self.top_size)
        seen = cv2.warpPerspective(np.full(image.shape[:2], 255, np.uint8), self.to_top,
                                   self.top_size, flags=cv2.INTER_NEAREST)
        seen = cv2.erode(seen, np.ones((5, 5), np.uint8)) > 0

        # Yellow stands out in the b channel of Lab, whatever the brightness.
        yellowness = cv2.GaussianBlur(cv2.cvtColor(top, cv2.COLOR_BGR2LAB)[:, :, 2], (3, 3), 0)
        road = float(np.median(yellowness[seen]))
        yellow = seen & (yellowness.astype(float) - road > cfg.yellow_threshold)
        # The kerb is a thin dark line. A closing fills it; the difference reveals it.
        gray = cv2.GaussianBlur(cv2.cvtColor(top, cv2.COLOR_BGR2GRAY), (3, 5), 0)
        kerb = seen & (cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, np.ones((1, 15), np.uint8))
                       > cfg.kerb_threshold)

        half = cfg.lane_width_m / 2
        parts = []
        for found, shift, weight in ((yellow, half, cfg.yellow_weight), (kerb, -half, 1.0)):
            rows, cols = np.nonzero(found)
            x = (cols + 0.5) * cfg.metres_per_px_x - cfg.half_width_m
            z = cfg.far_m - (rows + 0.5) * cfg.metres_per_px_z
            on_side = x < 0 if shift > 0 else x > 0
            parts.append(np.stack([x + shift, z, np.full(len(x), weight)])[:, on_side])
        points = np.concatenate(parts, axis=1)
        return points[0], points[1], points[2]

    def fit(self, image: np.ndarray) -> np.ndarray | None:
        """Coefficients (a, b, c) of the lane centre, or None if nothing convincing is found."""
        cfg = self.cfg
        x, z, weight = self.find_line_points(image)
        if len(x) < 30:
            return None
        rng = np.random.default_rng(0)  # the same picture always gives the same answer
        if len(x) > cfg.max_points:
            pick = rng.choice(len(x), cfg.max_points, replace=False, p=weight / weight.sum())
            x, z, weight = x[pick], z[pick], np.ones(cfg.max_points)
        # RANSAC: try curves through 3 random points and keep the one most points agree with.
        trio = rng.integers(0, len(x), (cfg.hypotheses, 3))
        a = np.stack([z[trio] ** 2, z[trio], np.ones(trio.shape)], axis=2)
        good = np.abs(np.linalg.det(a)) > 1.0
        if not good.any():
            return None
        curves = np.linalg.solve(a[good], x[trio][good][:, :, None])[:, :, 0]
        start = curves @ np.array([cfg.near_m**2, cfg.near_m, 1.0])
        slope = 2 * curves[:, 0] * cfg.near_m + curves[:, 1]
        curves = curves[(np.abs(curves[:, 0]) < cfg.max_curvature) & (np.abs(slope) < cfg.max_slope)
                        & (np.abs(start) < cfg.max_centre_offset_m)]
        if len(curves) == 0:
            return None
        powers = np.stack([z**2, z, np.ones_like(z)])
        close = np.abs(curves @ powers - x) < cfg.inlier_m
        scores = close @ weight
        best = int(np.argmax(scores))
        if scores[best] < cfg.min_score:
            return None
        use = close[best]
        return np.polyfit(z[use], x[use], 2, w=np.sqrt(weight[use]))

    def predict(self, image: np.ndarray) -> np.ndarray:
        """Boolean mask of the car's own lane. All False if no lane is found."""
        mask = np.zeros(image.shape[:2], np.uint8)
        curve = self.fit(image)
        if curve is None:
            return mask.astype(bool)
        z = np.linspace(1.5, self.cfg.draw_far_m, 80)
        centre, half = np.polyval(curve, z), self.cfg.lane_width_m / 2
        left = self._road_to_pixels(np.stack([centre - half, z], 1))
        right = self._road_to_pixels(np.stack([centre + half, z], 1))
        outline = np.clip(np.concatenate([left, right[::-1]]), -10_000, 10_000)
        cv2.fillPoly(mask, [np.round(outline).astype(np.int32)], 1)
        return mask.astype(bool)
