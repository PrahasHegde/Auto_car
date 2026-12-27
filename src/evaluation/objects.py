"""Matching detections to labels, for scores that mAP does not show."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

Box = Sequence[float]
LIGHTS = (2, 3, 4)


def box_iou(a: Box, b: Box) -> float:
    width = min(a[2], b[2]) - max(a[0], b[0])
    height = min(a[3], b[3]) - max(a[1], b[1])
    if width <= 0 or height <= 0:
        return 0.0
    overlap = width * height
    area = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1])
    return overlap / (area - overlap)


def match_boxes(
    truth: Sequence[Box], found: Sequence[Box], min_iou: float, allowed: np.ndarray | None = None
) -> list[int | None]:
    """For each true box, the index of its detection or None.

    `found` must be sorted by confidence. Each detection is used at most once.
    `allowed[t, f]` can forbid pairs, for example of different classes.
    """
    result: list[int | None] = [None] * len(truth)
    for f, found_box in enumerate(found):
        best, best_iou = None, min_iou
        for t, true_box in enumerate(truth):
            if result[t] is not None or (allowed is not None and not allowed[t, f]):
                continue
            iou = box_iou(true_box, found_box)
            if iou >= best_iou:
                best, best_iou = t, iou
        if best is not None:
            result[best] = f
    return result
