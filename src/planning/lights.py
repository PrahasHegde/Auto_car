"""Pick the traffic light for our lane and remember its colour."""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class LightConfig:
    height_m: float
    range_m: float
    position_tolerance_m: float
    min_right_m: float
    max_right_m: float
    stop_before_junction_m: float
    min_view_m: float
    confirm_frames: int
    forget_s: float
    yellow_to_green_s: float
    give_up_s: float


@dataclass(frozen=True)
class SeenLight:
    colour: str          # red, yellow or green
    route_m: float       # position along the route
    right_m: float       # metres to the right of the route
    distance_m: float    # from the camera
    confidence: float


class LightMemory:
    """Colour of the light at the next junction. A single wrong frame does not change it."""

    def __init__(self, config: LightConfig, dt: float) -> None:
        self.config, self._dt = config, dt
        self._junction: float | None = None
        self._clear()

    def _clear(self) -> None:
        self.colour: str | None = None
        self.stop_at: float | None = None
        self._candidate: str | None = None
        self._count = 0
        self._unseen = 0
        self._since_yellow = math.inf

    def choose(self, lights: list[SeenLight], junction_m: float) -> SeenLight | None:
        c = self.config
        ours = [s for s in lights if abs(s.route_m - junction_m) <= c.position_tolerance_m
                and c.min_right_m <= s.right_m <= c.max_right_m]
        return min(ours, key=lambda s: s.distance_m, default=None)

    def update(self, lights: list[SeenLight], junction_m: float | None, progress_m: float,
               speed: float) -> str | None:
        """Return the colour that applies now, or None if no light is known."""
        if junction_m != self._junction:
            self._junction = junction_m
            self._clear()
        if junction_m is None or junction_m - progress_m > self.config.range_m:
            return None
        if self.stop_at is None:
            self.stop_at = junction_m - self.config.stop_before_junction_m
        self._since_yellow += self._dt
        seen = self.choose(lights, junction_m)
        if seen is None:
            self._unseen += 1
            self._count = 0
            # Red is kept until another colour is seen. Forgetting it would be dangerous.
            if self.colour != "red" and self._unseen * self._dt > self.config.forget_s \
                    and speed > 0.5 and progress_m < self.stop_at:
                self.colour = None
            # Stopped where the light cannot be seen. Waiting forever would block the road.
            if self._unseen * self._dt > self.config.give_up_s:
                self.colour = None
            return self.colour
        self._unseen = 0
        colour = seen.colour
        if colour == "green" and self._since_yellow < self.config.yellow_to_green_s:
            colour = "red"
        self._count = self._count + 1 if colour == self._candidate else 1
        self._candidate = colour
        if self._count >= self.config.confirm_frames:
            self.colour = colour
            if colour == "yellow":
                self._since_yellow = 0.0
        return self.colour
