"""Typed settings loaded from YAML."""

from __future__ import annotations

from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, TypeVar

import yaml

T = TypeVar("T")


@dataclass(frozen=True)
class ServerConfig:
    executable: str
    host: str
    port: int
    timeout_s: float
    sensor_timeout_s: float
    quality: str
    graphics_api: str
    texture_pool_mb: int
    map_files: dict[str, str]
    window_width: int
    window_height: int

    def __post_init__(self) -> None:
        if self.graphics_api not in ("dx11", "dx12"):
            raise ValueError(f"graphics_api must be dx11 or dx12, got {self.graphics_api}")


@dataclass(frozen=True)
class WorldConfig:
    town: str
    fixed_delta_s: float
    seed: int

    def __post_init__(self) -> None:
        # CARLA physics needs steps of 0.1 s or less.
        if not 0.0 < self.fixed_delta_s <= 0.1:
            raise ValueError(f"fixed_delta_s must be in (0, 0.1], got {self.fixed_delta_s}")


@dataclass(frozen=True)
class EgoConfig:
    blueprint: str
    spawn_index: int


@dataclass(frozen=True)
class CameraConfig:
    width: int
    height: int
    fov_deg: float
    x: float
    y: float
    z: float
    pitch_deg: float

    def __post_init__(self) -> None:
        if self.width <= 0 or self.height <= 0:
            raise ValueError("camera width and height must be positive")
        if not 0.0 < self.fov_deg < 180.0:
            raise ValueError(f"fov_deg must be in (0, 180), got {self.fov_deg}")


@dataclass(frozen=True)
class OutputConfig:
    root: str


@dataclass(frozen=True)
class SimConfig:
    server: ServerConfig
    world: WorldConfig
    ego: EgoConfig
    camera: CameraConfig
    output: OutputConfig


def town_of(map_name: str) -> str:
    """'Carla/Maps/Town02_Opt' -> 'Town02'. The _Opt maps have the same roads."""
    return map_name.split("/")[-1].removesuffix("_Opt")


def _build(cls: type[T], section: str, raw: Any) -> T:
    """Create a dataclass, rejecting missing and misspelled keys."""
    if not isinstance(raw, dict):
        raise ValueError(f"config section '{section}' is missing or not a mapping")
    expected = {f.name for f in fields(cls)}  # type: ignore[arg-type]
    if missing := expected - raw.keys():
        raise ValueError(f"config section '{section}' is missing {sorted(missing)}")
    if unknown := raw.keys() - expected:
        raise ValueError(f"config section '{section}' has unknown keys {sorted(unknown)}")
    return cls(**raw)


def load_config(path: str | Path) -> SimConfig:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    return SimConfig(
        server=_build(ServerConfig, "server", raw.get("server")),
        world=_build(WorldConfig, "world", raw.get("world")),
        ego=_build(EgoConfig, "ego", raw.get("ego")),
        camera=_build(CameraConfig, "camera", raw.get("camera")),
        output=_build(OutputConfig, "output", raw.get("output")),
    )
