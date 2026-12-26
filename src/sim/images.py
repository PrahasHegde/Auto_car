"""Image conversion that does not need the simulator."""

from __future__ import annotations

import numpy as np


def bgra_to_bgr(raw: bytes | memoryview, width: int, height: int) -> np.ndarray:
    """Turn CARLA's raw BGRA bytes into an OpenCV-style BGR image.

    The result is a copy, so it stays valid after CARLA frees its buffer.
    """
    flat = np.frombuffer(raw, dtype=np.uint8)
    expected = width * height * 4
    if flat.size != expected:
        raise ValueError(f"expected {expected} bytes for {width}x{height}, got {flat.size}")
    return flat.reshape(height, width, 4)[:, :, :3].copy()
