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


def _shift_edge(edge: np.ndarray, offset: float) -> np.ndarray:
    """Move an edge sideways, at right angles to its own direction.

    In a bend the lane runs at an angle to the picture rows. Moving along the rows
    would put the centre too close to the visible edge.
    """
    if len(edge) < 5:
        return np.empty((0, 2))
    # Direction over about 1.5 m on each side, so that pixel steps do not matter.
    along = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(edge, axis=0), axis=1))])
    ahead = np.stack([np.interp(along + 1.5, along, edge[:, i]) for i in (0, 1)], axis=1)
    behind = np.stack([np.interp(along - 1.5, along, edge[:, i]) for i in (0, 1)], axis=1)
    direction = ahead - behind
    length = np.linalg.norm(direction, axis=1, keepdims=True)
    keep = length[:, 0] > 0.3
    normal = np.stack([-direction[:, 1], direction[:, 0]], axis=1)[keep] / length[keep]
    return edge[keep] + normal * offset  # a positive offset is to the right


def lane_centre(mask: np.ndarray, camera: CameraGeometry, cfg: LaneConfig,
                pitch_rad: float = 0.0) -> np.ndarray:
    """Centre points (N, 2) as (forward, right) metres from the car's centre, nearest first."""
    centres, only_left, only_right = [], [], []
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
        forward = distance + camera.forward_m
        # An edge outside the picture is unknown, so measure from the other one.
        cut_left, cut_right = left_px <= 1, right_px >= last - 1
        if cut_left and not cut_right:
            only_right.append((forward, right))
        elif cut_right and not cut_left:
            only_left.append((forward, left))
        elif not cut_left and cfg.min_width_m <= right - left <= cfg.max_width_m:
            centres.append((forward, (left + right) / 2))
    parts = [np.array(centres, dtype=float).reshape(-1, 2),
             _shift_edge(np.array(only_left, dtype=float).reshape(-1, 2), cfg.width_m / 2),
             _shift_edge(np.array(only_right, dtype=float).reshape(-1, 2), -cfg.width_m / 2)]
    points = np.concatenate(parts)
    return points[np.argsort(points[:, 0], kind="stable")]


def point_at_radius(points: np.ndarray, radius: float, tolerance: float = 1.0) -> np.ndarray | None:
    """The path point at `radius` metres from the origin, or None if none is close enough."""
    if len(points) < 3:
        return None
    gap = np.abs(np.linalg.norm(points, axis=1) - radius)
    near = gap < tolerance
    return np.median(points[near], axis=0) if near.sum() >= 2 else None
