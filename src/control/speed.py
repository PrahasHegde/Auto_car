"""PID speed control with throttle and brake."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class PidConfig:
    kp: float
    ki: float
    kd: float
    integral_limit: float
    brake_deadband: float


class SpeedController:
    def __init__(self, config: PidConfig, acceleration: float, dt: float) -> None:
        self.config = config
        self._acceleration, self._dt = acceleration, dt
        self.reset()

    def reset(self) -> None:
        self.reference = 0.0  # the target after limiting how fast it may rise
        self._integral = 0.0
        self._last_speed: float | None = None

    def step(self, target: float, speed: float) -> tuple[float, float]:
        """Return (throttle, brake), each from 0 to 1."""
        c = self.config
        # Raise the reference gradually, starting from the present speed.
        self.reference = min(target, max(self.reference, speed) + self._acceleration * self._dt)
        self.reference = min(self.reference, speed + 2.0) if target > speed else self.reference
        error = self.reference - speed
        # The change of speed is used, not of the error, so a new target causes no jump.
        rate = 0.0 if self._last_speed is None else (speed - self._last_speed) / self._dt
        self._last_speed = speed
        proposed = self._integral + c.ki * error * self._dt
        proposed = max(-c.integral_limit, min(c.integral_limit, proposed))
        output = c.kp * error + proposed - c.kd * rate
        if -1.0 < output < 1.0 or error * proposed < 0:  # do not wind up at full pedal
            self._integral = proposed
        if target <= 0.0 and speed < 0.5:
            self._integral = 0.0
            return 0.0, 0.5  # hold the car still
        output = max(-1.0, min(1.0, output))
        if output >= 0:
            return output, 0.0
        return 0.0, -output if -output > c.brake_deadband else 0.0
