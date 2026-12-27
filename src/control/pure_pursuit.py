"""Pure Pursuit: steer along the circle that passes through a point ahead."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SteeringConfig:
    wheelbase_m: float
    max_angle_deg: float
    lookahead_min_m: float
    lookahead_time_s: float
    lookahead_max_m: float
    speed_curve: list[list[float]]  # [km/h, share of the steering that the car applies]


class PurePursuit:
    def __init__(self, config: SteeringConfig) -> None:
        self.config = config

    def lookahead(self, speed: float) -> float:
        c = self.config
        return min(c.lookahead_max_m, max(c.lookahead_min_m, speed * c.lookahead_time_s))

    def steer(self, forward: float, right: float, speed: float = 0.0) -> float:
        """Steering from -1 (left) to 1 (right) to reach a point given from the rear axle."""
        distance_sq = forward ** 2 + right ** 2
        if distance_sq < 1e-6:
            return 0.0
        # 2 L sin(alpha) / Ld, where sin(alpha) = right / Ld
        angle = math.atan(2 * self.config.wheelbase_m * right / distance_sq)
        # The car turns its wheels less at speed, so ask for more to get the angle we want.
        speeds, shares = zip(*self.config.speed_curve)
        applied = float(np.interp(speed * 3.6, speeds, shares))
        return max(-1.0, min(1.0, angle / math.radians(self.config.max_angle_deg) / applied))
