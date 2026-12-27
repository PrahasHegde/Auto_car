"""The space that the car's body will really cover, which in a turn is wider than its route."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from src.planning.route import Pose, Route, to_vehicle_frame, wrap_angle


@dataclass(frozen=True)
class SweepConfig:
    length_m: float        # how far ahead to simulate the car
    step_m: float
    beside_margin_m: float # free space wanted next to the car, for objects already beside it
    turn_deg: float        # from this change of direction, the car counts as turning


@dataclass
class Sweep:
    """Future poses of the car, and how far it has driven at each one."""
    poses: list[Pose]
    travel: np.ndarray

    @property
    def turn_rad(self) -> float:
        first = self.poses[0].yaw_rad
        return max(abs(wrap_angle(p.yaw_rad - first)) for p in self.poses)


def predict_sweep(pose: Pose, route: Route, progress: float, lookahead_m: float, wheelbase_m: float,
                  max_angle_rad: float, config: SweepConfig) -> Sweep:
    """Drive a simple model of the car along the route with the same steering rule as the car."""
    half = wheelbase_m / 2
    c, s = math.cos(pose.yaw_rad), math.sin(pose.yaw_rad)
    x, y, yaw = pose.x - half * c, pose.y - half * s, pose.yaw_rad  # the rear axle
    limit = math.tan(max_angle_rad) / wheelbase_m
    poses, travel = [pose], [0.0]
    rear = progress - half
    while travel[-1] < config.length_m and rear + lookahead_m < route.length:
        forward, right = to_vehicle_frame(route.point_at(rear + lookahead_m), Pose(x, y, yaw))
        bend = 2 * right / max(forward ** 2 + right ** 2, 1e-6)
        bend = min(limit, max(-limit, bend))
        yaw += bend * config.step_m
        x += config.step_m * math.cos(yaw)
        y += config.step_m * math.sin(yaw)
        rear += config.step_m
        poses.append(Pose(x + half * math.cos(yaw), y + half * math.sin(yaw), yaw))
        travel.append(travel[-1] + config.step_m)
    return Sweep(poses, np.array(travel))


def first_contact(sweep: Sweep, points: np.ndarray, velocity: np.ndarray, speed: float,
                  horizon_s: float, front_m: float, half_width_m: float, margin_m: float,
                  beside_margin_m: float) -> float | None:
    """Metres the car can still drive before its body reaches one of the points, or None.

    `velocity` moves the points while the car drives. Points behind the front bumper at the
    start need less room, or the car could never leave a wall or a person standing beside it.
    """
    now = to_vehicle_frame(points, sweep.poses[0])
    margin = np.where(now[:, 0] < front_m, beside_margin_m, margin_m)
    for pose, travel in zip(sweep.poses, sweep.travel):
        after = min(travel / max(speed, 1.0), horizon_s)
        there = to_vehicle_frame(points + velocity * after, pose)
        hit = (np.abs(there[:, 0]) <= front_m) & (np.abs(there[:, 1]) <= half_width_m + margin)
        if hit.any():
            # Reached by the front bumper: correct for the step size. Otherwise by the side.
            depth = float(np.max(front_m - there[hit, 0]))
            step = sweep.travel[1] if len(sweep.travel) > 1 else 0.0
            return max(0.0, travel - depth) if travel > 0 and depth <= step else float(travel)
    return None
