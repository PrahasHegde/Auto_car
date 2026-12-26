"""Pinhole camera geometry."""

from __future__ import annotations

import math

import numpy as np


def intrinsics(width: int, height: int, fov_deg: float) -> np.ndarray:
    """3x3 matrix that maps camera coordinates to pixels."""
    focal = width / (2.0 * math.tan(math.radians(fov_deg) / 2.0))
    return np.array([[focal, 0.0, width / 2.0], [0.0, focal, height / 2.0], [0.0, 0.0, 1.0]])


def world_to_camera(points: np.ndarray, world_to_sensor: np.ndarray) -> np.ndarray:
    """Convert Nx3 world points to camera axes (x right, y down, z forward).

    `world_to_sensor` is the 4x4 inverse transform of the sensor, whose own axes
    are x forward, y right, z up.
    """
    points = np.asarray(points, dtype=float).reshape(-1, 3)
    sensor = (world_to_sensor @ np.c_[points, np.ones(len(points))].T).T
    return np.stack([sensor[:, 1], -sensor[:, 2], sensor[:, 0]], axis=1)


def project(camera_points: np.ndarray, k: np.ndarray) -> np.ndarray:
    """Project Nx3 camera points to Nx2 pixels. Every point must have z > 0."""
    if np.any(camera_points[:, 2] <= 0):
        raise ValueError("cannot project points at or behind the camera")
    pixels = (k @ camera_points.T).T
    return pixels[:, :2] / pixels[:, 2:3]
