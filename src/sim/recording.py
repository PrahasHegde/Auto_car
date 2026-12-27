"""Remove placed buildings from a copy of a CARLA recording.

CARLA 0.9.16 did not bring back any vehicle when a recording also held the hundreds of parts of the
Munich landmarks. The parts are built again for filming anyway, so the copy does not need them.

A recording is a header and then packets: one byte for the kind, four for the size, and the data.
"""

from __future__ import annotations

import struct

EVENT_ADD = 2  # the packet that lists new actors


def _text(data: bytes, at: int) -> tuple[bytes, int]:
    size = struct.unpack_from("<H", data, at)[0]
    return data[at + 2:at + 2 + size], at + 2 + size


def _filter_added(data: bytes, prefix: bytes) -> tuple[bytes, int]:
    count, at = struct.unpack_from("<H", data)[0], 2
    kept, removed = [], 0
    for _ in range(count):
        begin = at
        at += 4 + 1 + 24 + 4  # id, kind, position and rotation, number of the description
        name, at = _text(data, at)
        attributes = struct.unpack_from("<H", data, at)[0]
        at += 2
        for _ in range(attributes):
            _, at = _text(data, at + 1)
            _, at = _text(data, at)
        if name.startswith(prefix):
            removed += 1
        else:
            kept.append(data[begin:at])
    if at != len(data):
        raise ValueError("this recording has an unknown format")
    return struct.pack("<H", len(kept)) + b"".join(kept), removed


def without_actors(recording: bytes, prefix: str) -> tuple[bytes, int]:
    """A copy of the recording without the actors whose type starts with prefix, and their number."""
    magic, at = _text(recording, 2)
    if magic != b"CARLA_RECORDER":
        raise ValueError("this is not a CARLA recording")
    _, at = _text(recording, at + 8)  # date, then the name of the map
    parts, total = [recording[:at]], 0
    while at < len(recording):
        kind, size = struct.unpack_from("<BI", recording, at)
        data = recording[at + 5:at + 5 + size]
        at += 5 + size
        if kind == EVENT_ADD:
            data, removed = _filter_added(data, prefix.encode())
            total += removed
        parts.append(struct.pack("<BI", kind, len(data)) + data)
    return b"".join(parts), total
