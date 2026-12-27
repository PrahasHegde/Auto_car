"""Second opinion on a traffic light: which of its three lamps is lit?

Red is always at the top, yellow in the middle and green at the bottom. This uses the picture
only, and does not depend on the neural network that found the light.
"""

from __future__ import annotations

import cv2
import numpy as np

ORDER = ("red", "yellow", "green")  # from top to bottom, and from most to least cautious


def lit_lamp(image: np.ndarray, box: tuple[float, float, float, float], min_height_px: float = 24.0,
             min_share: float = 0.6) -> str | None:
    """Colour of the lit lamp, or None if the picture does not show it clearly."""
    height, width = image.shape[:2]
    left, top, right, bottom = box
    if bottom - top < min_height_px or top <= 1 or bottom >= height - 1:
        return None  # too small, or cut off, so that the lamp's place is unknown
    crop = image[int(top):int(np.ceil(bottom)), max(int(left), 0):min(int(np.ceil(right)), width)]
    if crop.shape[1] < 4:
        return None
    hue, saturation, value = cv2.split(cv2.cvtColor(crop, cv2.COLOR_BGR2HSV))
    glow = (saturation > 110) & (value > 130)
    # OpenCV's hue runs from 0 to 179. CARLA's red lamp is an orange red.
    colour = {"red": glow & ((hue <= 14) | (hue >= 168)), "yellow": glow & (hue > 14) & (hue <= 38),
              "green": glow & (hue > 38) & (hue <= 90)}
    rows = np.arange(crop.shape[0]) / crop.shape[0]
    total = sum(int(m.sum()) for m in colour.values())
    if total < 0.02 * glow.size:
        return None
    name = max(colour, key=lambda k: int(colour[k].sum()))
    lamp = colour[name]
    if lamp.sum() < min_share * total:
        return None
    place = float((lamp.sum(axis=1) * rows).sum() / lamp.sum())
    third = {"red": (0.0, 0.45), "yellow": (0.28, 0.65), "green": (0.45, 1.0)}[name]
    return name if third[0] <= place <= third[1] else None


def cautious(first: str, second: str | None) -> str:
    """When two opinions differ, believe the one that asks for more care."""
    return first if second is None else min(first, second, key=ORDER.index)
