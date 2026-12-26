"""Start the CARLA server and wait until it answers."""

from __future__ import annotations

import argparse
import logging
import subprocess
import time
from pathlib import Path

from _bootstrap import DEFAULT_CONFIG

import carla

from src.sim.config import ServerConfig, load_config

log = logging.getLogger("start_carla")


def server_version(cfg: ServerConfig, timeout_s: float = 5.0) -> str | None:
    try:
        client = carla.Client(cfg.host, cfg.port)
        client.set_timeout(timeout_s)
        version = client.get_server_version()
        client.get_world().get_map()  # the version answers before the town has loaded
        return version
    except RuntimeError:
        return None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--wait", type=float, default=240.0, help="seconds to wait")
    parser.add_argument("--offscreen", action="store_true", help="run without a window")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    config = load_config(args.config)
    cfg = config.server

    if version := server_version(cfg):
        log.info("CARLA %s is already running", version)
        return 0
    if not Path(cfg.executable).exists():
        log.error("CARLA not found at %s", cfg.executable)
        return 1
    command = [
        cfg.executable,
        # Open our town directly; the default town needs far more memory.
        f"/Game/Carla/Maps/{config.world.town}",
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
        if version := server_version(cfg):
            log.info("CARLA %s ready after %.0f s", version, time.monotonic() - started)
            return 0
        if process.poll() is not None:
            log.error("CARLA exited early with code %s", process.returncode)
            return 1
        time.sleep(1.0)
    log.error("CARLA did not answer within %.0f s", args.wait)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
