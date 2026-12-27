"""Follow objects from frame to frame and estimate how fast they move.

Positions are kept in world coordinates, so the car's own motion does not matter.
Each track is a Kalman filter that expects objects to keep a constant velocity.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class TrackingConfig:
    pixel_noise: float
    base_noise_m: float
    acceleration_noise: float
    gate_m: float
    min_hits: int
    max_missed_s: float
    blind_missed_s: float
    blind_range_m: float
    walker_missed_s: float
    edge_px: float


@dataclass(frozen=True)
class Measurement:
    x: float
    y: float
    # From the centre to each end of the box's lower edge, in world directions. A bus standing
    # across the road is much wider than a car seen from behind.
    ends: tuple[tuple[float, float], tuple[float, float]]
    distance_m: float
    label: str
    box: tuple[float, float, float, float]
    in_front: bool = False  # covers the middle of the picture
    edge_px: float = math.inf  # from the box to the nearest side of the picture


@dataclass
class Track:
    id: int
    state: np.ndarray            # x, y, vx, vy
    covariance: np.ndarray
    last: Measurement
    hits: int = 1
    missed: int = 0
    labels: dict[str, int] = field(default_factory=dict)
    in_path: bool = False        # decided by the planner while the object is visible

    @property
    def is_walker(self) -> bool:
        return max(self.labels, key=self.labels.get) == "pedestrian"

    @property
    def position(self) -> np.ndarray:
        return self.state[:2]

    def outline(self, count: int = 9) -> np.ndarray:
        """Points along the visible lower edge."""
        share = np.linspace(0, 1, count)[:, None]
        first, second = (np.array(e) for e in self.last.ends)
        return self.position + first * (1 - share) + second * share

    @property
    def velocity(self) -> np.ndarray:
        return self.state[2:]


class Tracker:
    def __init__(self, config: TrackingConfig, dt: float, focal: float, camera_height: float) -> None:
        self.config, self.dt = config, dt
        self._pixel_to_m = config.pixel_noise / (focal * camera_height)
        self.tracks: list[Track] = []
        self._next_id = 1
        self._f = np.eye(4)
        self._f[0, 2] = self._f[1, 3] = dt
        g = np.array([[dt * dt / 2, 0], [0, dt * dt / 2], [dt, 0], [0, dt]])
        self._q = g @ g.T * config.acceleration_noise ** 2
        self._h = np.eye(2, 4)

    def noise(self, distance: float) -> float:
        """Expected error in metres. A pixel is worth more metres far away."""
        return self.config.base_noise_m + self._pixel_to_m * distance ** 2

    def update(self, measurements: list[Measurement]) -> list[Track]:
        """Advance one frame and return the tracks that are certain enough to use."""
        for t in self.tracks:
            t.state = self._f @ t.state
            t.covariance = self._f @ t.covariance @ self._f.T + self._q
            t.missed += 1
        pairs = sorted(
            (math.hypot(m.x - t.state[0], m.y - t.state[1]) / (self.config.gate_m
                                                              + 2 * self.noise(m.distance_m)), i, j)
            for i, t in enumerate(self.tracks) for j, m in enumerate(measurements))
        used_t: set[int] = set()
        used_m: set[int] = set()
        for ratio, i, j in pairs:
            if ratio > 1.0:
                break
            if i in used_t or j in used_m:
                continue
            used_t.add(i)
            used_m.add(j)
            self._correct(self.tracks[i], measurements[j])
        for j, m in enumerate(measurements):
            if j not in used_m:
                r = self.noise(m.distance_m) ** 2
                self.tracks.append(Track(self._next_id, np.array([m.x, m.y, 0.0, 0.0]),
                                         np.diag([r, r, 9.0, 9.0]), m, labels={m.label: 1}))
                self._next_id += 1
        self.tracks = [t for t in self.tracks if t.missed <= self._patience(t)]
        return [t for t in self.tracks if t.hits >= self.config.min_hits]

    def _patience(self, t: Track) -> float:
        """How many frames a track may stay unseen."""
        c = self.config
        if t.hits < c.min_hits:
            return 1  # seen only once or twice, so probably a false detection
        if t.last.in_front and t.last.distance_m < c.blind_range_m:
            return c.blind_missed_s / self.dt
        if t.is_walker and t.last.edge_px < c.edge_px:
            return c.walker_missed_s / self.dt  # still there, only outside the picture
        return c.max_missed_s / self.dt

    def _correct(self, t: Track, m: Measurement) -> None:
        r = np.eye(2) * self.noise(m.distance_m) ** 2
        gain = t.covariance @ self._h.T @ np.linalg.inv(self._h @ t.covariance @ self._h.T + r)
        t.state = t.state + gain @ (np.array([m.x, m.y]) - self._h @ t.state)
        t.covariance = (np.eye(4) - gain @ self._h) @ t.covariance
        t.last, t.missed = m, 0
        t.hits += 1
        t.labels[m.label] = t.labels.get(m.label, 0) + 1
