"""A route as a list of points, and where the car is on it.

CARLA uses x forward, y to the right and yaw clockwise, so a positive sideways
error means that the car is to the right of the route.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Pose:
    x: float
    y: float
    yaw_rad: float


def wrap_angle(angle: float) -> float:
    """Bring an angle into (-pi, pi]."""
    return math.atan2(math.sin(angle), math.cos(angle))


def to_vehicle_frame(points: np.ndarray, pose: Pose) -> np.ndarray:
    """World points (N, 2) as (forward, right) metres from the car."""
    c, s = math.cos(pose.yaw_rad), math.sin(pose.yaw_rad)
    offset = np.asarray(points, dtype=float) - (pose.x, pose.y)
    return np.stack([offset[..., 0] * c + offset[..., 1] * s,
                     -offset[..., 0] * s + offset[..., 1] * c], axis=-1)


class Route:
    """Points of the lane centre, with the distance along the route of each one."""

    def __init__(self, points: np.ndarray, in_junction: np.ndarray) -> None:
        points = np.asarray(points, dtype=float)
        if points.ndim != 2 or points.shape[1] != 2 or len(points) < 3:
            raise ValueError("a route needs at least three (x, y) points")
        if len(in_junction) != len(points):
            raise ValueError("in_junction must have one value per point")
        steps = np.linalg.norm(np.diff(points, axis=0), axis=1)
        if np.any(steps < 1e-6):
            raise ValueError("a route must not repeat a point")
        self.points = points
        self.in_junction = np.asarray(in_junction, dtype=bool)
        self.distance = np.concatenate([[0.0], np.cumsum(steps)])
        self.length = float(self.distance[-1])

    def point_at(self, distance: float) -> np.ndarray:
        return np.array([np.interp(distance, self.distance, self.points[:, i]) for i in (0, 1)])

    def heading_at(self, distance: float) -> float:
        """Direction over the metre on each side, so that it changes smoothly in bends."""
        dx, dy = (self.point_at(min(self.length, distance + 1.0))
                  - self.point_at(max(0.0, distance - 1.0)))
        return math.atan2(dy, dx)

    def junction_at(self, distance: float) -> bool:
        i = int(np.clip(np.searchsorted(self.distance, distance), 0, len(self.points) - 1))
        return bool(self.in_junction[i])

    def junction_between(self, start: float, end: float) -> bool:
        """Whether any route point between two distances lies in a junction."""
        near = (self.distance >= start) & (self.distance <= end)
        return bool(self.in_junction[near].any())

    def next_junction(self, distance: float) -> float | None:
        """Distance along the route of the next junction entry ahead, or None."""
        entries = np.flatnonzero(self.in_junction[1:] & ~self.in_junction[:-1]) + 1
        ahead = self.distance[entries][self.distance[entries] > distance]
        return float(ahead[0]) if len(ahead) else None

    def curvature(self, half_window_m: float = 2.0) -> np.ndarray:
        """How sharply the route bends at each point, in 1/m."""
        result = np.empty(len(self.points))
        for i, d in enumerate(self.distance):
            low, high = max(0.0, d - half_window_m), min(self.length, d + half_window_m)
            a, b, c = self.point_at(low), self.point_at((low + high) / 2), self.point_at(high)
            turn = wrap_angle(math.atan2(*(c - b)[::-1]) - math.atan2(*(b - a)[::-1]))
            result[i] = abs(turn) / ((high - low) / 2)
        return result


class RouteTracker:
    """Follows the car's progress. It searches only nearby, so crossing roads cannot confuse it."""

    def __init__(self, route: Route, back_m: float = 3.0, ahead_m: float = 10.0) -> None:
        self.route = route
        self.progress = 0.0
        self._back, self._ahead = back_m, ahead_m

    def update(self, x: float, y: float) -> float:
        """Return the distance along the route of the nearest route position."""
        r = self.route
        first = max(0, int(np.searchsorted(r.distance, self.progress - self._back)) - 1)
        last = min(len(r.points) - 1,
                   int(np.searchsorted(r.distance, self.progress + self._ahead)) + 1)
        a, b = r.points[first:last], r.points[first + 1:last + 1]
        segment = b - a
        t = np.clip(((np.array([x, y]) - a) * segment).sum(1) / (segment ** 2).sum(1), 0.0, 1.0)
        gap = np.hypot(*((a + segment * t[:, None]) - (x, y)).T)
        i = int(np.argmin(gap))
        self.progress = float(r.distance[first + i] + t[i] * np.linalg.norm(segment[i]))
        return self.progress

    def errors(self, pose: Pose) -> tuple[float, float]:
        """(metres right of the route, radians turned right of it) at the current progress."""
        heading = self.route.heading_at(self.progress)
        dx, dy = np.array([pose.x, pose.y]) - self.route.point_at(self.progress)
        return (float(-dx * math.sin(heading) + dy * math.cos(heading)),
                wrap_angle(pose.yaw_rad - heading))


def plan_speeds(route: Route, cruise: float, max_lateral: float, deceleration: float) -> np.ndarray:
    """Target speed at each route point: slow for bends, brake in time, stop at the end."""
    speeds = np.minimum(cruise, np.sqrt(max_lateral / np.maximum(route.curvature(), 1e-6)))
    speeds[-1] = 0.0
    for i in range(len(speeds) - 2, -1, -1):
        gap = route.distance[i + 1] - route.distance[i]
        speeds[i] = min(speeds[i], math.sqrt(speeds[i + 1] ** 2 + 2 * deceleration * gap))
    return speeds
