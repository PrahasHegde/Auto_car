"""Start the CARLA server and wait until it answers."""

from __future__ import annotations

import argparse
import logging
import os
import subprocess
import time
from pathlib import Path

from _bootstrap import DEFAULT_CONFIG

import carla

from src.sim.config import ServerConfig, load_config
from src.sim.engine_ini import carla_overrides

log = logging.getLogger("start_carla")

# CARLA's per-user settings. Editing these leaves the CARLA install unchanged.
USER_ENGINE_INI = (
    Path(os.environ["LOCALAPPDATA"]) / "CarlaUE4/Saved/Config/WindowsNoEditor/Engine.ini"
)


def write_engine_settings(town: str, texture_pool_mb: int, video: bool) -> None:
    old = USER_ENGINE_INI.read_text(encoding="utf-8-sig") if USER_ENGINE_INI.exists() else ""
    USER_ENGINE_INI.parent.mkdir(parents=True, exist_ok=True)
    USER_ENGINE_INI.write_text(carla_overrides(old, town, texture_pool_mb, video), encoding="utf-8")


def server_status(cfg: ServerConfig, timeout_s: float = 5.0) -> str | None:
    """Return 'version, town' once the server is usable, otherwise None."""
    try:
        client = carla.Client(cfg.host, cfg.port)
        client.set_timeout(timeout_s)
        version = client.get_server_version()
        # The version is available before the town has loaded, so ask for both.
        town = client.get_world().get_map().name.split("/")[-1]
        return f"{version}, {town}"
    except RuntimeError:
        return None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--town", help="override the town in the config")
    parser.add_argument("--wait", type=float, default=240.0, help="seconds to wait")
    parser.add_argument("--offscreen", action="store_true", help="run without a window")
    parser.add_argument("--video", action="store_true", help="sharper and further view; never for tests")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    config = load_config(args.config)
    cfg = config.server

    if status := server_status(cfg):
        log.info("CARLA is already running (%s)", status)
        return 0
    if not Path(cfg.executable).exists():
        log.error("CARLA not found at %s", cfg.executable)
        return 1
    town = args.town or config.world.town
    town = cfg.map_files.get(town, town)
    if not (Path(cfg.executable).parent / f"CarlaUE4/Content/Carla/Maps/{town}.umap").exists():
        log.error("CARLA has no map called %s", town)
        return 1
    write_engine_settings(town, cfg.texture_pool_mb, args.video)
    command = [
        cfg.executable,
        f"-{cfg.graphics_api}",
        f"-quality-level={cfg.quality}",
        f"-carla-rpc-port={cfg.port}",
        "-windowed",
        f"-ResX={cfg.window_width}",
        f"-ResY={cfg.window_height}",
    ]
    if args.offscreen:
        command.append("-RenderOffScreen")
    process = subprocess.Popen(command)
    started = time.monotonic()
    while time.monotonic() - started < args.wait:
        if status := server_status(cfg):
            log.info("CARLA ready (%s) after %.0f s", status, time.monotonic() - started)
            return 0
        if process.poll() is not None:
            log.error("CARLA exited early with code %s", process.returncode)
            return 1
        time.sleep(1.0)
    log.error("CARLA did not answer within %.0f s", args.wait)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
