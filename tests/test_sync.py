import queue
from dataclasses import dataclass

import pytest

from src.sim.sync import wait_for_frame


@dataclass
class Item:
    frame: int


def filled(*frames: int) -> "queue.Queue[Item]":
    q: queue.Queue[Item] = queue.Queue()
    for frame in frames:
        q.put(Item(frame))
    return q


def test_skips_older_frames() -> None:
    assert wait_for_frame(filled(1, 2, 3), 3, 0.1).frame == 3


def test_times_out_when_nothing_arrives() -> None:
    with pytest.raises(TimeoutError):
        wait_for_frame(filled(1), 2, 0.05)


def test_reports_a_lost_frame() -> None:
    with pytest.raises(RuntimeError, match="lost"):
        wait_for_frame(filled(5), 4, 0.1)
