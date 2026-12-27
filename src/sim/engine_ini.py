"""Edit Unreal Engine .ini text.

Python's configparser cannot be used: Unreal files repeat the same key (for
example many `Paths=` lines), and configparser would reject or drop them.
"""

from __future__ import annotations

from collections.abc import Mapping


def set_values(text: str, section: str, values: Mapping[str, str]) -> str:
    """Return `text` with `values` set in `[section]`, leaving the rest unchanged."""
    lines = text.splitlines()
    header = f"[{section}]"
    new = [f"{key}={value}" for key, value in values.items()]
    try:
        start = next(i for i, line in enumerate(lines) if line.strip() == header)
    except StopIteration:
        separator = [""] if lines else []
        return "\n".join([*lines, *separator, header, *new]) + "\n"

    end = next(
        (i for i in range(start + 1, len(lines)) if lines[i].strip().startswith("[")), len(lines)
    )
    kept = [line for line in lines[start + 1 : end] if line.split("=", 1)[0].strip() not in values]
    return "\n".join([*lines[: start + 1], *new, *kept, *lines[end:]]) + "\n"


# For the video only: draw distant objects, and keep textures and edges sharp.
VIDEO = {"r.ViewDistanceScale": "10", "r.MaxAnisotropy": "8", "r.PostProcessAAQuality": "4"}


def carla_overrides(text: str, town: str, texture_pool_mb: int, video: bool = False) -> str:
    """Make CARLA open `town` directly and limit its texture memory.

    The video settings are removed again on a normal start, so that tests always see the same picture.
    """
    path = f"/Game/Carla/Maps/{town}.{town}"
    text = set_values(
        text,
        "/Script/EngineSettings.GameMapsSettings",
        {"GameDefaultMap": path, "ServerDefaultMap": path},
    )
    text = "\n".join(line for line in text.splitlines()
                     if line.split("=", 1)[0].strip() not in VIDEO) + "\n"
    return set_values(text, "SystemSettings",
                      {"r.Streaming.PoolSize": str(texture_pool_mb)} | (VIDEO if video else {}))
