"""Pictures for the Munich buildings, drawn with OpenCV. No photos are used."""

from __future__ import annotations

import cv2
import numpy as np

STONE, STONE_DARK, STONE_LIGHT = (122, 117, 106), (74, 71, 64), (146, 141, 129)  # RGB
GLASS, BRICK, ROOF = (38, 44, 54), (116, 62, 48), (124, 60, 45)


def canvas(width: int, height: int, colour: tuple[int, int, int], noise: float = 5.0) -> np.ndarray:
    grain = np.random.default_rng(1).normal(0, noise, (height // 4, width // 4, 1))
    grain = cv2.resize(grain, (width, height), interpolation=cv2.INTER_LINEAR)[..., None]
    return np.clip(np.full((height, width, 3), colour, float) + grain, 0, 255).astype(np.uint8)


def stones(image: np.ndarray, rows: int, colour: tuple[int, int, int]) -> None:
    height, width = image.shape[:2]
    step = height / rows
    for i in range(rows):
        y = int(i * step)
        cv2.line(image, (0, y), (width, y), colour, 1)
        for x in np.arange((i % 2) * step, width, 2 * step):
            cv2.line(image, (int(x), y), (int(x), int(y + step)), colour, 1)


def pointed(image: np.ndarray, x: float, top: float, bottom: float, width: float,
            colour: tuple[int, int, int], thickness: int = -1) -> None:
    """A pointed (Gothic) arch, from its tip down to its sill."""
    half, rise = width / 2, width * 0.85
    t = np.linspace(0, 1, 14)
    left = [(x - half + half * u ** 1.8, top + rise * (1 - u) ** 1.0 * (1 - 0.35 * u)) for u in t]
    right = [(2 * x - a, b) for a, b in left[::-1]]
    shape = np.array([(x - half, bottom), *left, *right, (x + half, bottom)], np.int32)
    if thickness < 0:
        cv2.fillPoly(image, [shape], colour, cv2.LINE_AA)
    else:
        cv2.polylines(image, [shape], True, colour, thickness, cv2.LINE_AA)


def gothic_window(image: np.ndarray, x: float, top: float, bottom: float, width: float,
                  lights: int = 2) -> None:
    """A stone frame with narrow windows and a round ornament above them."""
    pointed(image, x, top - 0.10 * width, bottom, width * 1.25, STONE_DARK)
    pointed(image, x, top, bottom, width * 1.08, STONE_LIGHT)
    pointed(image, x, top + 0.05 * width, bottom, width * 0.95, STONE_DARK)
    each = width * 0.95 / lights
    head = top + width * 0.55
    for i in range(lights):
        middle = x + (i - (lights - 1) / 2) * each
        pointed(image, middle, head, bottom - 3, each * 0.8, GLASS)
        cv2.line(image, (int(middle), int(head + each)), (int(middle), int(bottom - 3)), (70, 70, 68), 2)
        y = int((head + bottom) / 2 + each * 0.4)
        cv2.line(image, (int(middle - each * .4), y), (int(middle + each * .4), y), (70, 70, 68), 2)
    cv2.circle(image, (int(x), int(top + width * 0.42)), int(width * 0.14), GLASS, -1, cv2.LINE_AA)
    cv2.circle(image, (int(x), int(top + width * 0.42)), int(width * 0.14), STONE_LIGHT, 3, cv2.LINE_AA)


def buttress(image: np.ndarray, width: int = 34) -> None:
    """Half a pillar at each side, so that repeated pictures join into whole pillars."""
    height, full = image.shape[:2]
    for left, right in ((0, width), (full - width, full)):
        cv2.rectangle(image, (left, 0), (right, height), STONE_LIGHT, -1)
    cv2.line(image, (width, 0), (width, height), STONE_DARK, 4)
    cv2.line(image, (full - width, 0), (full - width, height), STONE_DARK, 4)


def ledge(image: np.ndarray, y: int, thick: int = 16) -> None:
    width = image.shape[1]
    cv2.rectangle(image, (0, y), (width, y + thick), STONE_LIGHT, -1)
    cv2.rectangle(image, (0, y + thick), (width, y + thick + 7), STONE_DARK, -1)


def flowers(image: np.ndarray, y: int) -> None:
    """The red geraniums on the balconies."""
    rng = np.random.default_rng(3)
    width = image.shape[1]
    for _ in range(420):
        x, dy = rng.integers(0, width), rng.integers(0, 26)
        colour = (45, 95, 40) if rng.random() < 0.45 else (200, 28, 40)
        cv2.circle(image, (int(x), int(y + dy)), int(rng.integers(3, 7)), colour, -1, cv2.LINE_AA)


def balustrade(image: np.ndarray, top: int, bottom: int) -> None:
    width = image.shape[1]
    cv2.rectangle(image, (0, top), (width, bottom), STONE_DARK, -1)
    for x in range(16, width, 32):
        pointed(image, x, top + 6, bottom - 2, 22, STONE_LIGHT, 4)
    cv2.rectangle(image, (0, top), (width, top + 8), STONE_LIGHT, -1)


def hall_ground(size: int = 512) -> np.ndarray:
    image = canvas(size, size, STONE)
    stones(image, 16, (104, 100, 90))
    pointed(image, size / 2, 60, size, size * 0.74, STONE_DARK)
    pointed(image, size / 2, 78, size, size * 0.66, STONE_LIGHT)
    pointed(image, size / 2, 96, size, size * 0.56, (28, 26, 26))
    cv2.rectangle(image, (int(size * .27), 330), (int(size * .73), 480), (92, 74, 50), -1)   # shop window
    cv2.rectangle(image, (int(size * .29), 342), (int(size * .71), 470), (214, 176, 104), -1)
    cv2.line(image, (size // 2, 330), (size // 2, 480), (70, 56, 40), 8)
    buttress(image)
    ledge(image, 0, 18)
    return image


def hall_floor(size: int = 512, balcony: bool = False, lights: int = 2) -> np.ndarray:
    image = canvas(size, size, STONE)
    stones(image, 16, (108, 104, 94))
    bottom = 400 if balcony else 430
    for x in (0.3, 0.7):
        gothic_window(image, size * x, 86, bottom, size * 0.24, lights)
    buttress(image)
    if balcony:
        balustrade(image, 410, 490)
        flowers(image, 392)
    else:
        for x in range(60, size - 40, 56):
            cv2.circle(image, (x, 466), 15, STONE_DARK, 4, cv2.LINE_AA)
    ledge(image, 0, 16)
    return image


def hall_top(size: int = 512) -> np.ndarray:
    image = canvas(size, size, STONE)
    balustrade(image, 0, 96)
    ledge(image, 100, 14)
    for x in (0.24, 0.5, 0.76):
        gothic_window(image, size * x, 170, 440, size * 0.15, 1)
    buttress(image)
    ledge(image, 470, 14)
    return image


def roof(size: int = 256, colour: tuple[int, int, int] = ROOF) -> np.ndarray:
    image = canvas(size, size, colour, 9)
    dark = tuple(int(c * 0.72) for c in colour)
    for row in range(16):
        y = row * size // 16
        cv2.line(image, (0, y), (size, y), dark, 3)
        for x in range((row % 2) * 8, size, 16):
            cv2.line(image, (x, y), (x, y + size // 16), dark, 1)
    return image


def four_sides(face: np.ndarray) -> np.ndarray:
    """The column model shows a quarter of the picture's width on each side."""
    return np.hstack([face] * 4)


def clock(image: np.ndarray, x: int, y: int, radius: int) -> None:
    cv2.circle(image, (x, y), radius + 10, STONE_LIGHT, -1, cv2.LINE_AA)
    cv2.circle(image, (x, y), radius + 3, (190, 150, 60), -1, cv2.LINE_AA)
    cv2.circle(image, (x, y), radius, (24, 34, 58), -1, cv2.LINE_AA)
    for hour in range(12):
        a = np.radians(30 * hour)
        p, q = [(int(x + r * np.sin(a)), int(y - r * np.cos(a))) for r in (radius * .72, radius * .92)]
        cv2.line(image, p, q, (232, 196, 92), 5, cv2.LINE_AA)
    for angle, length, thick in ((330, .5, 7), (60, .75, 5)):  # 11:10
        a = np.radians(angle)
        cv2.line(image, (x, y), (int(x + radius * length * np.sin(a)), int(y - radius * length * np.cos(a))),
                 (240, 205, 100), thick, cv2.LINE_AA)


def hall_tower(width: int = 256, height: int = 1024) -> np.ndarray:
    """One side of the clock tower: 44 m high and 11 m wide."""
    image = canvas(width, height, STONE)
    stones(image, 64, (108, 104, 94))
    m = height / 44  # pixels per metre
    balustrade(image, 0, int(1.6 * m))
    clock(image, width // 2, int(6.2 * m), int(3.0 * m))
    ledge(image, int(10.4 * m), 8)
    for x in (0.3, 0.7):
        gothic_window(image, width * x, 11.8 * m, 18.4 * m, width * 0.24, 2)
    ledge(image, int(19 * m), 8)
    pointed(image, width / 2, 20 * m, 28 * m, width * 0.72, STONE_LIGHT)       # the Glockenspiel
    pointed(image, width / 2, 20.6 * m, 28 * m, width * 0.62, (46, 58, 70))
    for level, colours in ((24.4, ((190, 50, 45), (60, 90, 160), (215, 180, 70), (60, 130, 80), (190, 50, 45))),
                           (27.4, ((215, 180, 70), (190, 50, 45), (235, 230, 220), (60, 90, 160), (60, 130, 80)))):
        for i, colour in enumerate(colours):
            x = int(width * (0.29 + 0.105 * i))
            cv2.circle(image, (x, int((level - 1.5) * m)), 5, (226, 190, 160), -1, cv2.LINE_AA)
            cv2.rectangle(image, (x - 6, int((level - 1.3) * m)), (x + 6, int(level * m)), colour, -1)
        cv2.rectangle(image, (int(width * .2), int(level * m)), (int(width * .8), int((level + .35) * m)),
                      (200, 160, 70), -1)
    ledge(image, int(29 * m), 8)
    for x in (0.3, 0.7):
        gothic_window(image, width * x, 29.8 * m, 35 * m, width * 0.24, 2)
    ledge(image, int(35.6 * m), 8)
    for wide, top, colour in ((.72, 36.6, STONE_LIGHT), (.60, 37.1, STONE_DARK), (.48, 37.6, (24, 22, 22))):
        pointed(image, width / 2, top * m, height, width * wide, colour)  # the gate
    for left, right in ((0, 22), (width - 22, width)):
        cv2.rectangle(image, (left, 0), (right, height), STONE_LIGHT, -1)
    return image


def lancets(width: int = 128, height: int = 512, count: int = 2, metres: float = 28.0) -> np.ndarray:
    """A stone tower side with tall openings near its top."""
    image = canvas(width, height, STONE)
    m = height / metres
    for i in range(count):
        x = width * (i + 1) / (count + 1)
        pointed(image, x, 1.2 * m, 6.5 * m, width * 0.55 / count, STONE_DARK)
        pointed(image, x, 1.5 * m, 6.5 * m, width * 0.40 / count, (30, 30, 34))
    ledge(image, 0, 5)
    ledge(image, int(7.2 * m), 5)
    for left, right in ((0, 10), (width - 10, width)):
        cv2.rectangle(image, (left, 0), (right, height), STONE_LIGHT, -1)
    return image


def plain(colour: tuple[int, int, int], size: int = 64, noise: float = 6.0) -> np.ndarray:
    return canvas(size, size, colour, noise)


def brick_tower(width: int = 256, height: int = 1024) -> np.ndarray:
    """One side of a tower of the Frauenkirche: 56 m high and 14 m wide."""
    image = canvas(width, height, BRICK)
    dark = tuple(int(c * 0.75) for c in BRICK)
    for y in range(0, height, 6):
        cv2.line(image, (0, y), (width, y), tuple(int(c * 0.9) for c in BRICK), 1)
    m = height / 56
    clock(image, width // 2, int(6 * m), int(2.6 * m))
    for top in (12, 26, 40):
        pointed(image, width / 2, top * m, (top + 10.5) * m, width * 0.34, dark)
        pointed(image, width / 2, (top + 0.8) * m, (top + 10.2) * m, width * 0.20, (40, 32, 30))
        cv2.rectangle(image, (0, int((top - 1) * m)), (width, int((top - 0.6) * m)), (196, 182, 160), -1)
    for left, right in ((0, 26), (width - 26, width)):
        cv2.rectangle(image, (left, 0), (right, height), tuple(int(c * 1.12) for c in BRICK), -1)
    return image


def office(size: int = 128) -> np.ndarray:
    """One floor of the BMW tower: a silver band and a band of windows."""
    image = canvas(size, size, (176, 180, 184), 3)
    cv2.rectangle(image, (0, int(size * .42)), (size, int(size * .86)), (40, 50, 62), -1)
    for x in range(0, size, size // 4):
        cv2.line(image, (x, int(size * .42)), (x, int(size * .86)), (120, 126, 132), 3)
    return image


def stripes(size: int = 128) -> np.ndarray:
    image = canvas(size, size, (225, 225, 222), 3)
    image[: size // 2] = (190, 40, 38)
    return image
