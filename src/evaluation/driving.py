"""Scores for a drive. Plain data in, plain numbers out."""

from __future__ import annotations

from collections import Counter

import numpy as np

RANGES_M = ((0, 10), (10, 20), (20, 30), (30, 45))


class ContactCounter:
    """Counts collisions. Continuous contact with one object counts once."""

    def __init__(self, gap_s: float = 2.0) -> None:
        self._gap_s = gap_s
        self._last: dict[int, float] = {}
        self.events: list[dict] = []

    def add(self, time_s: float, other_id: int, other: str, speed: float) -> bool:
        new = time_s - self._last.get(other_id, -1e9) > self._gap_s
        self._last[other_id] = time_s
        if new:
            self.events.append({"time_s": round(time_s, 2), "other": other,
                                "speed_mps": round(speed, 2)})
        return new


def distance_errors(pairs: list[tuple[float, float]]) -> dict:
    """Error of the estimated distance, grouped by the true distance."""
    result = {}
    for low, high in RANGES_M:
        chosen = np.array([(t, e) for t, e in pairs if low <= t < high])
        if len(chosen):
            error = chosen[:, 1] - chosen[:, 0]
            result[f"{low}-{high} m"] = {
                "count": len(chosen), "median_abs_m": round(float(np.median(abs(error))), 2),
                "p90_abs_m": round(float(np.percentile(abs(error), 90)), 2),
                "bias_m": round(float(np.median(error)), 2)}
    return result


def shares(values: list[str]) -> dict[str, float]:
    count = Counter(values)
    return {k: round(v / len(values), 4) for k, v in count.most_common()}
