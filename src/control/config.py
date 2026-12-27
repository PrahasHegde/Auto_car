"""Settings of route following, loaded from configs/control.yaml."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

from src.control.pure_pursuit import SteeringConfig
from src.control.speed import PidConfig


@dataclass(frozen=True)
class RouteConfig:
    spacing_m: float
    length_m: float


@dataclass(frozen=True)
class SpeedConfig:
    cruise_mps: float
    max_lateral_mps2: float
    acceleration_mps2: float
    deceleration_mps2: float
    preview_s: float


@dataclass(frozen=True)
class ControlConfig:
    route: RouteConfig
    speed: SpeedConfig
    steering: SteeringConfig
    pid: PidConfig


def load_control_config(path: str | Path) -> ControlConfig:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return ControlConfig(RouteConfig(**raw["route"]), SpeedConfig(**raw["speed"]),
                         SteeringConfig(**raw["steering"]), PidConfig(**raw["pid"]))
