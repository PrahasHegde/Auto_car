"""The decision: cruise, follow, stop or brake hard."""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum


class State(str, Enum):
    CRUISE = "CRUISE"
    FOLLOW = "FOLLOW"
    STOP = "STOP"
    EMERGENCY_BRAKE = "EMERGENCY_BRAKE"


@dataclass(frozen=True)
class BehaviorConfig:
    comfort_mps2: float
    yellow_mps2: float
    hard_mps2: float
    standstill_gap_m: float
    time_gap_s: float
    min_ttc_s: float
    contact_gap_m: float
    release_frames: int
    keep_clear_m: float


@dataclass(frozen=True)
class Lead:
    gap_m: float      # from our front bumper
    speed_mps: float  # along our path; negative when it comes towards us
    visible: bool = True  # False for somebody who is only remembered: slow down, but gently


@dataclass(frozen=True)
class Decision:
    state: State
    target_mps: float
    full_brake: bool = False


class StateMachine:
    def __init__(self, config: BehaviorConfig) -> None:
        self.config = config
        self.state = State.CRUISE
        self._calm = 0
        self._stopping = False
        self._committed = False

    def _is_emergency(self, speed: float, lead: Lead | None) -> bool:
        if lead is None or speed < 0.3 or not lead.visible:
            return False
        c = self.config
        closing = speed - lead.speed_mps
        if lead.gap_m < c.contact_gap_m and closing > -0.5:
            return True
        if closing <= 0.3:
            return False
        room = max(lead.gap_m - c.contact_gap_m, 0.1)
        # Braking needed to match its speed before touching it.
        return closing ** 2 / (2 * room) > c.hard_mps2 or lead.gap_m / closing < c.min_ttc_s

    def _must_stop(self, speed: float, colour: str | None, stop_gap: float | None) -> bool:
        """Red or yellow light ahead. `stop_gap` is the distance to the stopping point."""
        c = self.config
        if colour is None or stop_gap is None or colour == "green":
            self._stopping = self._committed = False
            return False
        needed = speed ** 2 / (2 * max(stop_gap, 0.1))
        if self._stopping:
            return True
        if self._committed and speed > 1.0:
            return False  # still rolling through
        limit = c.yellow_mps2 if colour == "yellow" else c.hard_mps2 + 1.0
        if speed > 1.0 and needed > limit:
            self._committed = True  # too late to stop before the junction
            return False
        self._stopping = True
        return True

    def step(self, speed: float, cruise: float, lead: Lead | None, colour: str | None,
             stop_gap: float | None) -> Decision:
        c = self.config
        stop = self._must_stop(speed, colour, stop_gap)
        if colour == "green" and stop_gap is not None and stop_gap > -0.5 and lead is not None \
                and lead.speed_mps < 0.5 and lead.gap_m < stop_gap + c.keep_clear_m:
            stop = True  # the way is blocked: wait where the light can still be seen
        if self._is_emergency(speed, lead):
            self._calm = 0
            self.state = State.EMERGENCY_BRAKE
            return Decision(self.state, 0.0, True)
        if self.state is State.EMERGENCY_BRAKE:
            # Leave only after the danger has been gone for a while.
            self._calm += 1
            if self._calm < c.release_frames:
                return Decision(self.state, 0.0, True)
        options = [(cruise, State.CRUISE)]
        if lead is not None:
            wanted = c.standstill_gap_m + c.time_gap_s * speed
            lead_speed = max(lead.speed_mps, 0.0)
            room = lead.gap_m - c.standstill_gap_m
            # Never faster than the speed from which comfortable braking is enough.
            safe = math.sqrt(lead_speed ** 2 + 2 * c.comfort_mps2 * room) if room > 0 else 0.0
            follow = min(safe, max(0.0, lead_speed + 0.5 * (lead.gap_m - wanted)))
            if lead_speed < 0.5 and room > 0:
                follow = safe  # drive up to a standing object
            margin = 0.3 if self.state is State.FOLLOW else 0.0
            if follow < cruise + margin:
                options.append((min(follow, cruise), State.FOLLOW))
        if stop and stop_gap is not None:
            options.append((min(cruise, math.sqrt(2 * c.comfort_mps2 * max(stop_gap, 0.0))),
                            State.STOP))
        # The slowest option wins. On a tie, the later and more cautious one does.
        target, self.state = min(reversed(options), key=lambda o: o[0])
        if target < 0.3:
            target = 0.0
        return Decision(self.state, target)
