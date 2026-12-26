"""Dataset settings and the plan of recording sessions."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

from src.sim.config import _build
from src.sim.labeling import LabelRules


@dataclass(frozen=True)
class SplitConfig:
    town: str
    sessions_per_weather: int
    frames_per_session: int
    first_seed: int


@dataclass(frozen=True)
class TrafficConfig:
    vehicles: int
    walkers: int
    two_wheeler_share: float
    crossing_share: float
    max_ego_lane_offset_m: float
    green_s: float
    yellow_s: float
    red_s: float


@dataclass(frozen=True)
class SamplingConfig:
    warmup_ticks: int
    every_ticks: int
    min_move_m: float
    max_still_s: float
    light_settle_ticks: int
    max_ticks_per_frame: int


@dataclass(frozen=True)
class LaneConfig:
    start_m: float
    length_m: float
    step_m: float
    min_pixels: int


@dataclass(frozen=True)
class WeatherConfig:
    cloudiness: float
    precipitation: float
    deposits: float
    fog: float
    sun_altitude: float


@dataclass(frozen=True)
class DatasetConfig:
    root: Path
    splits: dict[str, SplitConfig]
    traffic: TrafficConfig
    sampling: SamplingConfig
    rules: LabelRules
    max_light_angle_deg: float
    lane: LaneConfig
    weathers: dict[str, WeatherConfig]


@dataclass(frozen=True)
class SessionPlan:
    name: str
    split: str
    town: str
    weather: str
    seed: int
    frames: int


def load_dataset_config(path: str | Path) -> DatasetConfig:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    splits = {n: _build(SplitConfig, f"splits.{n}", s) for n, s in raw["splits"].items()}
    if set(splits) != {"train", "val", "test"}:
        raise ValueError("splits must be exactly train, val and test")
    if splits["test"].town in {splits["train"].town, splits["val"].town}:
        raise ValueError("the test town must not be used for training or validation")
    labels = dict(raw["labels"])
    max_angle = labels.pop("max_light_angle_deg")
    config = DatasetConfig(
        root=Path(raw["root"]),
        splits=splits,
        traffic=_build(TrafficConfig, "traffic", raw["traffic"]),
        sampling=_build(SamplingConfig, "sampling", raw["sampling"]),
        rules=_build(LabelRules, "labels", labels),
        max_light_angle_deg=max_angle,
        lane=_build(LaneConfig, "lane", raw["lane"]),
        weathers={n: _build(WeatherConfig, f"weathers.{n}", w) for n, w in raw["weathers"].items()},
    )
    seeds = [plan.seed for plan in plan_sessions(config)]
    if len(seeds) != len(set(seeds)):
        raise ValueError("two sessions share a seed; move the first_seed values apart")
    return config


def plan_sessions(config: DatasetConfig) -> list[SessionPlan]:
    plans = []
    for split, cfg in config.splits.items():
        seed = cfg.first_seed
        for repeat in range(cfg.sessions_per_weather):
            for weather in config.weathers:
                plans.append(SessionPlan(f"{cfg.town}_{weather}_{seed}", split, cfg.town,
                                         weather, seed, cfg.frames_per_session))
                seed += 1
    return plans
