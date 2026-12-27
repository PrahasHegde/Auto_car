"""Turn a lane mask into centre points in metres."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.perception.distance import CameraGeometry


@dataclass(frozen=True)
class LaneConfig:
    width_m: float
    min_width_m: float
    max_width_m: float
    near_m: float
    far_m: float
    min_lookahead_m: float
    hold_distance_m: float
    hold_speed_mps: float
    backup_speed_mps: float
    junction_before_m: float
    junction_after_m: float


def lane_centre(mask: np.ndarray, camera: CameraGeometry, cfg: LaneConfig,
                pitch_rad: float = 0.0) -> np.ndarray:
    """Centre points (N, 2) as (forward, right) metres from the car's centre, nearest first."""
    points = []
    last = mask.shape[1] - 1
    for row in range(mask.shape[0] - 1, mask.shape[0] // 2, -2):
        distance = camera.road_distance(row + 0.5, pitch_rad)
        if distance < cfg.near_m:
            continue
        if distance > cfg.far_m:
            break
        padded = np.concatenate([[0], mask[row].astype(np.int8), [0]])
        starts, ends = np.flatnonzero(np.diff(padded) == 1), np.flatnonzero(np.diff(padded) == -1)
        if not len(starts):
            continue
        widest = int(np.argmax(ends - starts))
        left_px, right_px = int(starts[widest]), int(ends[widest]) - 1
        left = camera.right(left_px, distance)
        right = camera.right(right_px + 1, distance)
        # An edge outside the picture is unknown, so measure from the other one.
        cut_left, cut_right = left_px <= 1, right_px >= last - 1
        if cut_left and cut_right:
            continue
        if cut_left:
            centre = right - cfg.width_m / 2
        elif cut_right:
            centre = left + cfg.width_m / 2
        elif cfg.min_width_m <= right - left <= cfg.max_width_m:
            centre = (left + right) / 2
        else:
            continue
        points.append((distance + camera.forward_m, centre))
    return np.array(points, dtype=float).reshape(-1, 2)


def point_at_radius(points: np.ndarray, radius: float, tolerance: float = 1.0) -> np.ndarray | None:
    """The path point at `radius` metres from the origin, or None if none is close enough."""
    if len(points) < 3:
        return None
    gap = np.abs(np.linalg.norm(points, axis=1) - radius)
    near = gap < tolerance
    return np.median(points[near], axis=0) if near.sum() >= 2 else None
