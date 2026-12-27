import struct

import pytest

from src.sim.recording import without_actors


def text(value: str) -> bytes:
    return struct.pack("<H", len(value)) + value.encode()


def actor(number: int, kind: str) -> bytes:
    attribute = b"\x01" + text("role_name") + text("hero")
    return (struct.pack("<IB6fI", number, 1, *[0.0] * 6, number) + text(kind)
            + struct.pack("<H", 1) + attribute)


def recording(*actors: bytes) -> bytes:
    added = struct.pack("<H", len(actors)) + b"".join(actors)
    header = struct.pack("<H", 2) + text("CARLA_RECORDER") + bytes(8) + text("Town02_Opt")
    return header + struct.pack("<BI", 2, len(added)) + added + struct.pack("<BI", 6, 3) + b"abc"


def test_only_the_chosen_actors_are_removed():
    car, wall = actor(1, "vehicle.tesla.model3"), actor(2, "static.prop.mesh")
    result, removed = without_actors(recording(wall, car, wall), "static.prop.mesh")
    assert removed == 2
    assert result == recording(car)


def test_other_files_are_refused():
    with pytest.raises(ValueError):
        without_actors(struct.pack("<H", 1) + text("something else") + bytes(20), "static")
