"""Simplified Munich landmarks, built in the running simulator.

CARLA cannot load new 3D models without its source build. But it can place its own models at any
size, and paint some of them with any picture. The buildings are made of four such parts:

- a wall that repeats a picture (one window section covers a whole front),
- a square column for towers,
- a round pillar; pillars inside each other make domes and bowls,
- a thin tapered pole for spires.

Parts are as high as their size demands. What is too much disappears into the ground.
The landmarks are for the video only. No test of the driving uses them.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass

import carla
import numpy as np

from src.sim import facades as f

log = logging.getLogger(__name__)

STATIC = "/Game/Carla/Static/"
MODELS = {  # path, width at scale 1, height of the top above the model's origin at scale 1
    "wall": ("Other/SM_Plane", 12.0, 5.0),
    "column": ("Building/ConstructionSite/SM_concreteColumnSmall", 0.25, 2.0),
    "pillar": ("Bridge/SM_BridgePilar", 4.0, 8.48),
    "fountain": ("Static/SM_Fountain", 8.4, 6.92),
    "gate": ("Building/Museum/SM_MuseumGate", 33.15, 26.36),
    "disc": ("TrafficSign/PostSigns/SM_RoundSign", 0.68, 0.04),      # lies flat after a roll of 90
    "drum": ("/Engine/BasicShapes/Cylinder", 1.0, 0.5),              # dark grey, cannot be painted
}
GOLD, COPPER, BRONZE = (206, 158, 48), (92, 128, 110), (70, 84, 74)


@dataclass(frozen=True)
class Part:
    model: str
    scale: float
    x: float
    y: float
    z: float
    yaw: float = 0.0
    pitch: float = 0.0
    roll: float = 0.0
    paint: str | None = None


def part(model: str, width: float, x: float, y: float, top: float, paint: str | None = None,
         yaw: float = 0.0) -> Part:
    """A part with the given width whose highest point is at height top."""
    _, full, up = MODELS[model]
    scale = width / full
    return Part(model, scale, x, y, top - up * scale, yaw, 0.0,
                90.0 if model == "disc" else 0.0, paint)


def spire(height: float, x: float, y: float, bottom: float, width: float | None = None,
          paint: str = "stone", steps: int = 4) -> list[Part]:
    """A pointed top from columns inside each other, each turned by 45 degrees."""
    width = width or height * 0.2
    return [part("column", width * (1 - i / steps) ** 0.8, x, y, bottom + height * (i + 1) / steps, paint,
                 45.0 * (i % 2)) for i in range(steps)]


def dome(radius: float, x: float, y: float, bottom: float, profile: list[tuple[float, float]],
         paint: str, steps: int = 14) -> list[Part]:
    """A round body from pillars inside each other. Profile: (height, radius), both times radius."""
    heights, radii = np.array(profile).T
    parts = []
    for h in np.linspace(heights[0], heights[-1], steps + 1)[1:]:
        r = float(np.interp(h, heights, radii)) * radius
        if r > 0.05:
            parts.append(part("pillar", 2 * r, x, y, bottom + float(h) * radius, paint))
    return parts


def town_hall(x: float, y: float) -> list[Part]:
    """New Town Hall (Neues Rathaus). Its front is at x and looks towards +x. Middle at y."""
    bay = 5.5
    width = 12 * bay
    parts = []
    # Lower floors stand a little further out and hide the lower part of the walls behind them.
    for i, paint in enumerate(("hall_ground", "hall_balcony", "hall_floor", "hall_top")):
        parts.append(part("wall", width, x - 0.3 * i, y, bay * (i + 1), paint, 180.0))
    eaves = 4 * bay
    for side in (-1, 1):  # side walls
        for i, paint in enumerate(("hall_ground", "hall_floor", "hall_floor", "hall_top")):
            parts.append(part("wall", width, x - 0.4 - width / 2, y + side * (width / 2 - 0.3 * i), bay * (i + 1),
                              paint, -90.0 if side > 0 else 90.0))
    # The roof is made of four small walls that lean back.
    lean, piece = math.radians(52), width / 4
    scale, half = piece / 12, 5 * piece / 12
    for i in range(4):
        parts.append(Part("wall", scale, x - 1.4 - half * math.cos(lean), y + (i - 1.5) * piece,
                          eaves - 1.5 + half * math.sin(lean), 180.0, math.degrees(lean) - 90, 0.0, "roof"))
    for i in range(13):  # pinnacles between the window sections
        at = y - width / 2 + i * bay
        parts.append(part("column", 1.0, x - 0.4, at, eaves + 0.8, "stone"))
        parts.extend(spire(4.0, x - 0.4, at, eaves + 0.8))
    for middle in (-22.0, -11.0, 11.0, 22.0):  # stepped gables
        for k, top in enumerate((10.5, 8.6, 6.4)):
            for side in ((-1, 1) if k else (0,)):
                at = y + middle + side * k * 2.2
                parts.append(part("column", 2.2, x - 2.6, at, eaves + top, "gable"))
                parts.extend(spire(2.4, x - 2.6, at, eaves + top - 0.2))
    for side in (-1, 1):  # corner towers
        at = y + side * (width / 2 - 0.8)
        parts.append(part("column", 4.6, x - 1.6, at, eaves + 7, "turret", 0.0))
        parts.extend(spire(10.0, x - 1.6, at, eaves + 7.0, 3.6, steps=7))
    # The clock tower
    front = x + 1.5
    tx = front - 5.5
    parts.append(part("column", 11.0, tx, y, 44.0, "tower"))
    for sx in (-1, 1):
        for sy in (-1, 1):
            parts.extend(spire(8.0, tx + sx * 4.3, y + sy * 4.3, 44.0))
    parts.append(part("column", 6.6, tx, y, 53.0, "belfry"))
    parts.append(part("column", 6.6, tx, y, 53.0, "belfry", 45.0))
    for i in range(8):
        a = math.radians(45 * i)
        parts.extend(spire(5.0, tx + 2.9 * math.cos(a), y + 2.9 * math.sin(a), 53.0))
    for width_, top in ((4.8, 56.5), (3.8, 60.0), (2.8, 63.0)):
        parts.append(part("column", width_, tx, y, top, "belfry"))
        parts.append(part("column", width_, tx, y, top, "belfry", 45.0))
    parts.extend(spire(12.0, tx, y, 63.0, 2.0, steps=6))
    return parts


def mary_column(x: float, y: float) -> list[Part]:
    """Mariensaeule: a red marble column with a golden figure."""
    parts = [part("column", w, x, y, top, "stone") for w, top in ((6.0, 0.4), (5.0, 0.8), (2.2, 3.4), (2.6, 3.7))]
    # A pillar is only 2.25 times as high as it is wide, so several stand on top of each other.
    parts.extend(part("pillar", 1.3, x, y, 6.2 + 2.4 * i, "marble") for i in range(4))
    parts.extend(part("disc", w, x, y, z) for w, z in ((1.6, 13.2), (1.9, 13.35), (2.1, 13.5)))
    # The golden figure: a wide robe, shoulders, a head and a crown.
    parts.extend(dome(1.0, x, y, 13.5, [(0, .60), (.8, .50), (1.6, .36), (2.1, .40), (2.4, .34), (2.55, .12),
                                         (2.65, .20), (2.95, .22), (3.1, .16), (3.2, .22), (3.3, .22)], "gold", 24))
    return parts


def fish_fountain(x: float, y: float) -> list[Part]:
    """Fischbrunnen."""
    return [part("fountain", 7.0, x, y, 7.0 * 6.92 / 8.4, "bronze")]


def cathedral(x: float, y: float) -> list[Part]:
    """Frauenkirche: two brick towers with round copper tops."""
    parts = []
    for side in (-1, 1):
        at = y + side * 13.0
        parts.append(part("column", 14.0, x, at, 74.0, "brick_tower"))
        for yaw in (0.0, 45.0):
            parts.append(part("column", 12.6, x, at, 84.0, "brick", yaw))
        parts.extend(dome(5.8, x, at, 84.0, [(0, 1.0), (.25, 1.07), (.55, 1.03), (.85, .86), (1.1, .62), (1.3, .34),
                                             (1.45, .16)], "copper", 16))
        parts.extend(dome(1.0, x, at, 92.2, [(0, .5), (2.0, .4), (2.3, .9), (3.0, .9), (3.4, .3)], "gold", 6))
    parts.append(part("column", 30.0, x - 26, y, 34.0, "brick"))
    return parts


def olympic_tower(x: float, y: float) -> list[Part]:
    parts = [part("column", 9.0, x, y, 140.0, "concrete", yaw) for yaw in (0.0, 45.0)]
    for z, width in ((118, 17), (122, 21), (126, 23), (130, 23), (135, 19), (139, 15)):
        parts.append(part("disc", width, x, y, z))
    for z, width in ((120, 17), (124, 20), (128, 20), (132.5, 16), (137, 13)):
        parts.append(Part("drum", width, x, y, z - width / 2 + 3))
    for width, top in ((5.0, 158), (3.4, 174), (2.0, 188)):
        parts.append(part("column", width, x, y, top, "stripes"))
    return parts


def bmw_tower(x: float, y: float) -> list[Part]:
    """BMW headquarters: four round towers around a core."""
    parts = [part("column", 10.0, x, y, 78.0, "concrete")]
    for sx in (-1, 1):
        for sy in (-1, 1):
            at = x + sx * 8.6, y + sy * 8.6
            for top in (72.0, 34.5):  # two storeys of pillars; the gap is the technical floor
                parts.append(part("pillar", 16.5, *at, top, "office"))
            parts.append(part("pillar", 13.0, *at, 38.0, "dark"))
            parts.append(part("disc", 14.0, *at, 73.0))
    return parts


def victory_gate(x: float, y: float) -> list[Part]:
    """Siegestor, seen from the west, with a simple chariot group on top."""
    top = 22.0
    parts = [part("gate", 33.15 * top / 26.36, x, y, top, "gate")]
    # The model has a gable. The real gate has a flat top, so four low walls hide the gable.
    for i in (-1, 0, 1):
        parts.append(part("wall", 6.6, x - 7.4, y + 6.6 * i, top + 0.6, "gate_top"))
        parts.append(part("wall", 6.6, x + 7.4, y + 6.6 * i, top + 0.6, "gate_top", 180.0))
    for side in (-1, 1):
        for i in (-1, 0, 1):
            parts.append(part("wall", 5.0, x + 5.0 * i, y + side * 9.9, top + 0.6, "gate_top",
                              -90.0 if side > 0 else 90.0))
    # The figure of a fountain stands for Bavaria in her chariot. Its basin is inside the walls.
    parts.append(part("fountain", 9.0, x, y, top + 5.2, "bronze"))
    return parts


def munich() -> list[Part]:
    return [*town_hall(-44, 190), *mary_column(-27, 181), *fish_fountain(-27, 204), *cathedral(-125, 226),
            *bmw_tower(246, 191), *victory_gate(209, 238), *olympic_tower(55, -130)]


# The town's own buildings, walls and plants in these areas are hidden: x0, x1, y0, y1.
CLEAR = [(-120, -13.5, 146, 234), (222, 275, 163, 217), (196.5, 226, 214, 262)]


PAINTS = {
    "hall_ground": f.hall_ground,
    "hall_balcony": lambda: f.hall_floor(balcony=True),
    "hall_floor": f.hall_floor,
    "hall_top": f.hall_top,
    "roof": f.roof,
    "tower": lambda: f.four_sides(f.hall_tower()),
    "stone": lambda: f.plain(f.STONE_LIGHT),
    "belfry": lambda: f.four_sides(f.lancets(metres=26.4)),
    "gable": lambda: f.four_sides(f.lancets(64, 256, 1, 8.8)),
    "turret": lambda: f.four_sides(f.lancets(metres=18.4)),
    "gold": lambda: f.plain(GOLD),
    "bronze": lambda: f.plain(BRONZE),
    "marble": lambda: f.plain((128, 58, 46), noise=14),
    "brick": lambda: f.plain(f.BRICK),
    "brick_tower": lambda: f.four_sides(f.brick_tower()),
    "concrete": lambda: f.plain((150, 150, 148)),
    "dark": lambda: f.plain((44, 48, 54)),
    "office": f.office,
    "stripes": f.stripes,
    "gate_top": lambda: f.plain((186, 176, 154)),
    "gate": lambda: f.plain((186, 176, 154)),
    "copper": lambda: f.plain(COPPER),
}


def to_texture(image: np.ndarray) -> carla.TextureColor:
    height, width = image.shape[:2]
    texture = carla.TextureColor(width, height)
    for y, row in enumerate(image.tolist()):
        for x, (r, g, b) in enumerate(row):
            texture.set(x, y, carla.Color(r, g, b, 255))
    return texture


def clear_ground(world: carla.World, areas: list[tuple[float, float, float, float]]) -> set[int]:
    """Hide what stands in the areas. Returns the hidden ids, to show them again later."""
    labels = carla.CityObjectLabel
    ids = set()
    for label in (labels.Buildings, labels.Walls, labels.Fences, labels.Static, labels.Other,
                  labels.Vegetation, labels.Dynamic):
        for item in world.get_environment_objects(label):
            at = item.transform.location
            if any(x0 < at.x < x1 and y0 < at.y < y1 for x0, x1, y0, y1 in areas):
                ids.add(item.id)
    if ids:
        world.enable_environment_objects(ids, False)
    return ids


def munich_weather() -> carla.WeatherParameters:
    """A pale grey sky. More clouds than this turn the sky black at Low quality."""
    weather = carla.WeatherParameters.CloudyNoon
    weather.cloudiness, weather.fog_density = 25.0, 0.0
    weather.sun_azimuth_angle, weather.sun_altitude_angle = 130.0, 42.0
    return weather


def build(session, parts: list[Part]) -> int:
    """Place and paint the parts. The session removes them again when it ends.

    Objects have no name that we can choose. So all parts with the same paint are placed together,
    and the names that are new after that belong to them.
    """
    world = session.world
    blueprint = world.get_blueprint_library().find("static.prop.mesh")
    known = set(world.get_names_of_all_objects())
    for paint in sorted({p.paint for p in parts}, key=str):
        for p in (q for q in parts if q.paint == paint):
            path = MODELS[p.model][0]
            path = path if path.startswith("/") else STATIC + path
            blueprint.set_attribute("mesh_path", f"{path}.{path.rsplit('/', 1)[1]}")
            blueprint.set_attribute("scale", f"{p.scale:.4f}")
            where = carla.Transform(carla.Location(p.x, p.y, p.z), carla.Rotation(p.pitch, p.yaw, p.roll))
            if session.try_spawn(blueprint, where) is None:
                log.warning("could not place %s", p)
        session.tick()
        now = set(world.get_names_of_all_objects())
        if paint is not None:
            picture = PAINTS[paint]()
            if any(p.model == "wall" for p in parts if p.paint == paint):
                picture = np.rot90(picture, -1)  # this model shows its picture lying on its side
            world.apply_color_texture_to_objects(sorted(now - known), carla.MaterialParameter.Diffuse,
                                                 to_texture(picture))
        known = now
    return len(parts)


@contextmanager
def munich_town(session) -> Iterator[None]:
    """Town02 with the Munich landmarks. The hidden buildings come back at the end."""
    hidden = clear_ground(session.world, CLEAR)
    try:
        log.info("%d parts placed", build(session, munich()))
        yield
    finally:
        if hidden:
            session.world.enable_environment_objects(hidden, True)
