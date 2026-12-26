"""Match sensor data to the simulation step that produced it."""

from __future__ import annotations

import queue
import time
from typing import Protocol, TypeVar


class HasFrame(Protocol):
    frame: int


F = TypeVar("F", bound=HasFrame)


def wait_for_frame(source: "queue.Queue[F]", frame: int, timeout_s: float) -> F:
    """Return the item for `frame`, discarding older ones.

    Sensor data arrives on another thread, so the newest item in the queue may
    still belong to an earlier step.
    """
    deadline = time.monotonic() + timeout_s
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError(f"no sensor data for frame {frame} within {timeout_s} s")
        try:
            item = source.get(timeout=remaining)
        except queue.Empty:
            continue
        if item.frame == frame:
            return item
        if item.frame > frame:
            raise RuntimeError(f"sensor data for frame {frame} was lost (got {item.frame})")
