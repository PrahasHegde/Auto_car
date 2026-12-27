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
    "spire": ("Dynamic/Construction/SM_TrafficCones_02", 0.46, 1.18),
}
GOLD, COPPER = (214, 168, 60), (112, 142, 122)


@dataclass(frozen=True)
class Part:
    model: str
    scale: float
    x: float
    y: float
    z: float
    yaw: float = 0.0
    pitch: float = 0.0
    paint: str | None = None


def part(model: str, width: float, x: float, y: float, top: float, paint: str | None = None,
         yaw: float = 0.0) -> Part:
    """A part with the given width whose highest point is at height top."""
    _, full, up = MODELS[model]
    scale = width / full
    return Part(model, scale, x, y, top - up * scale, yaw, 0.0, paint)


def spire(height: float, x: float, y: float, bottom: float) -> Part:
    """The pole has a wide foot, which is hidden inside the part below."""
    return Part("spire", 1.2 * height / 1.18, x, y, bottom - 0.2 * height)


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
                          eaves - 1.5 + half * math.sin(lean), 180.0, math.degrees(lean) - 90, "roof"))
    for i in range(13):  # pinnacles between the window sections
        at = y - width / 2 + i * bay
        parts.append(part("column", 1.0, x - 0.4, at, eaves + 0.8, "stone"))
        parts.append(spire(4.0, x - 0.4, at, eaves + 0.8))
    for middle in (-22.0, -11.0, 11.0, 22.0):  # stepped gables
        for k, top in enumerate((10.5, 8.6, 6.4)):
            for side in ((-1, 1) if k else (0,)):
                at = y + middle + side * k * 2.2
                parts.append(part("column", 2.2, x - 2.6, at, eaves + top, "gable"))
                parts.append(spire(2.4, x - 2.6, at, eaves + top - 0.2))
    for side in (-1, 1):  # corner towers
        at = y + side * (width / 2 - 0.8)
        parts.append(part("column", 4.6, x - 1.6, at, eaves + 7, "turret", 0.0))
        parts.append(spire(10.0, x - 1.6, at, eaves + 6.6))
    # The clock tower
    front = x + 1.5
    tx = front - 5.5
    parts.append(part("column", 11.0, tx, y, 44.0, "tower"))
    for sx in (-1, 1):
        for sy in (-1, 1):
            parts.append(spire(8.0, tx + sx * 4.3, y + sy * 4.3, 44.0))
    parts.append(part("column", 6.6, tx, y, 53.0, "belfry"))
    parts.append(part("column", 6.6, tx, y, 53.0, "belfry", 45.0))
    for i in range(8):
        a = math.radians(45 * i)
        parts.append(spire(5.0, tx + 2.9 * math.cos(a), y + 2.9 * math.sin(a), 53.0))
    for width_, top in ((4.8, 56.5), (3.8, 60.0), (2.8, 63.0)):
        parts.append(part("column", width_, tx, y, top, "belfry"))
        parts.append(part("column", width_, tx, y, top, "belfry", 45.0))
    parts.append(spire(12.0, tx, y, 63.0))
    return parts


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
    "copper": lambda: f.plain(COPPER),
}


def to_texture(image: np.ndarray) -> carla.TextureColor:
    height, width = image.shape[:2]
    texture = carla.TextureColor(width, height)
    for y, row in enumerate(image.tolist()):
        for x, (r, g, b) in enumerate(row):
            texture.set(x, y, carla.Color(r, g, b, 255))
    return texture


def clear_ground(world: carla.World, area: tuple[float, float, float, float]) -> int:
    """Hide the town's own buildings, walls and plants inside x0, x1, y0, y1."""
    x0, x1, y0, y1 = area
    labels = carla.CityObjectLabel
    ids = set()
    for label in (labels.Buildings, labels.Walls, labels.Fences, labels.Static, labels.Other,
                  labels.Vegetation, labels.Dynamic):
        for item in world.get_environment_objects(label):
            at = item.transform.location
            if x0 < at.x < x1 and y0 < at.y < y1:
                ids.add(item.id)
    if ids:
        world.enable_environment_objects(ids, False)
    return len(ids)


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
            blueprint.set_attribute("mesh_path", f"{STATIC}{path}.{path.rsplit('/', 1)[1]}")
            blueprint.set_attribute("scale", f"{p.scale:.4f}")
            where = carla.Transform(carla.Location(p.x, p.y, p.z), carla.Rotation(p.pitch, p.yaw, 0.0))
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
