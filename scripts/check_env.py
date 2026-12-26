"""Check the machine, packages and CARLA install. Does not need a running server."""

from __future__ import annotations

import importlib.metadata as metadata
import platform
import shutil
import sys
from pathlib import Path

from _bootstrap import DEFAULT_CONFIG

import psutil
import torch

from src.sim.config import load_config


def main() -> int:
    cfg = load_config(DEFAULT_CONFIG)
    failures = 0

    def report(name: str, value: str, ok: bool = True) -> None:
        nonlocal failures
        failures += not ok
        print(f"[{'OK' if ok else 'FAIL':4}] {name:14} {value}")

    report("Python", platform.python_version(), sys.version_info[:2] == (3, 12))
    report("carla", metadata.version("carla"), metadata.version("carla") == "0.9.16")
    report("torch", torch.__version__)
    if torch.cuda.is_available():
        free, total = torch.cuda.mem_get_info()
        name = torch.cuda.get_device_name(0)
        report("GPU", f"{name}, {free / 2**30:.1f} of {total / 2**30:.1f} GiB free")
    else:
        report("GPU", "CUDA is not available", False)
    memory = psutil.virtual_memory()
    report("RAM", f"{memory.available / 2**30:.1f} of {memory.total / 2**30:.1f} GiB available")
    report("Disk", f"{shutil.disk_usage('C:/').free / 2**30:.1f} GiB free")
    report("CARLA", cfg.server.executable, Path(cfg.server.executable).exists())
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
