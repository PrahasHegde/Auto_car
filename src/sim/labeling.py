"""Turn CARLA ground truth into training labels. Pure NumPy and OpenCV.

This is used only to build datasets, never while driving.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import cv2
import numpy as np

from src.perception.camera import project, world_to_camera

CLASS_NAMES = ("vehicle", "pedestrian", "light_red", "light_yellow", "light_green")
VEHICLE, PEDESTRIAN, LIGHT_RED, LIGHT_YELLOW, LIGHT_GREEN = range(5)
LIGHT_CLASSES = {"Red": LIGHT_RED, "Yellow": LIGHT_YELLOW, "Green": LIGHT_GREEN}

# CARLA 0.9.16 semantic tags.
TAG_ROAD, TAG_TRAFFIC_LIGHT, TAG_PEDESTRIAN, TAG_ROAD_LINE = 1, 7, 12, 24
# Rider, car, truck, bus, train, motorcycle, bicycle. A rider has the same id as
# the bike, so both end up in one box.
TAGS_VEHICLE = (13, 14, 15, 16, 17, 18, 19)

NEAR_M = 0.3  # points closer than this cannot be projected reliably
Box = tuple[int, int, int, int]  # left, top, right, bottom; right and bottom exclusive


@dataclass(frozen=True)
class LabelRules:
    min_height_px: int
    min_width_px: int
    min_light_height_px: int
    min_light_width_px: int
    min_pixels: int
    # Visible pixels divided by the area of the object's full projected box.
    min_visible_ratio: float


@dataclass(frozen=True)
class SegmentedObject:
    object_id: int
    kind: str  # "vehicle", "pedestrian" or "light"
    box: Box
    pixels: int


@dataclass(frozen=True)
class Label:
    class_id: int
    box: Box
    object_id: int

    def yolo_line(self, width: int, height: int) -> str:
        left, top, right, bottom = self.box
        cx, cy = (left + right) / 2 / width, (top + bottom) / 2 / height
        w, h = (right - left) / width, (bottom - top) / height
        return f"{self.class_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}"


def decode_segmentation(bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Split an instance-segmentation image into (semantic tags, 16-bit ids)."""
    ids = bgr[:, :, 1].astype(np.int32) + bgr[:, :, 0].astype(np.int32) * 256
    return bgr[:, :, 2], ids


def find_objects(tags: np.ndarray, ids: np.ndarray) -> list[SegmentedObject]:
    """Tight boxes around the visible pixels of every relevant object."""
    found: list[SegmentedObject] = []
    for kind, wanted in (
        ("vehicle", TAGS_VEHICLE),
        ("pedestrian", (TAG_PEDESTRIAN,)),
        ("light", (TAG_TRAFFIC_LIGHT,)),
    ):
        rows, cols = np.nonzero(np.isin(tags, wanted))
        pixel_ids = ids[rows, cols]
        for object_id in np.unique(pixel_ids):
            mine = pixel_ids == object_id
            r, c = rows[mine], cols[mine]
            box = (int(c.min()), int(r.min()), int(c.max()) + 1, int(r.max()) + 1)
            found.append(SegmentedObject(int(object_id), kind, box, int(mine.sum())))
    return found


def projected_box_area(
    corners_world: np.ndarray, world_to_sensor: np.ndarray, k: np.ndarray, width: int, height: int
) -> float | None:
    """Image area of a 3D box as if nothing blocked it, or None if too close."""
    corners = world_to_camera(corners_world, world_to_sensor)
    if np.any(corners[:, 2] < NEAR_M):
        return None
    pixels = np.clip(project(corners, k), (0, 0), (width, height))
    size = pixels.max(axis=0) - pixels.min(axis=0)
    return float(size[0] * size[1])


def make_labels(
    objects: list[SegmentedObject],
    facing_lights: Mapping[int, str],
    full_areas: Mapping[int, float],
    rules: LabelRules,
    ego_id: int,
    image_size: tuple[int, int],
) -> tuple[list[Label], dict[str, int]]:
    """Apply the size and occlusion rules.

    facing_lights: light id -> state, only for lights facing the camera.
    full_areas: object id -> unblocked image area. Parked cars that belong to the
        town have no entry, so only the size rules apply to them.
    image_size: (width, height). Lights cut off by the image edge are dropped, because
        the lit lamp may be outside the picture.
    """
    labels: list[Label] = []
    dropped = {"small": 0, "occluded": 0, "cut_off": 0}
    width, height = image_size
    for obj in objects:
        if obj.object_id == ego_id:
            continue
        if obj.kind == "light":
            state = facing_lights.get(obj.object_id)
            if state not in LIGHT_CLASSES:
                continue
            class_id = LIGHT_CLASSES[state]
            min_h, min_w = rules.min_light_height_px, rules.min_light_width_px
        else:
            class_id = VEHICLE if obj.kind == "vehicle" else PEDESTRIAN
            min_h, min_w = rules.min_height_px, rules.min_width_px
        left, top, right, bottom = obj.box
        if bottom - top < min_h or right - left < min_w or obj.pixels < rules.min_pixels:
            dropped["small"] += 1
            continue
        if obj.kind == "light" and (left == 0 or top == 0 or right == width or bottom == height):
            dropped["cut_off"] += 1
            continue
        area = full_areas.get(obj.object_id)
        if area is not None and area > 0 and obj.pixels / area < rules.min_visible_ratio:
            dropped["occluded"] += 1
            continue
        labels.append(Label(class_id, obj.box, obj.object_id))
    return labels, dropped


def light_faces_camera(
    camera_xy: np.ndarray, light_xy: np.ndarray, travel_xy: np.ndarray, max_angle_deg: float
) -> bool:
    """True if the light is meant for traffic looking the way the camera looks at it.

    `travel_xy` is the driving direction of the lane that the light controls.
    """
    view = np.asarray(light_xy, float) - np.asarray(camera_xy, float)
    norm = np.linalg.norm(view) * np.linalg.norm(travel_xy)
    if norm == 0:
        return False
    return bool(np.dot(view, travel_xy) / norm >= np.cos(np.radians(max_angle_deg)))


def lane_mask(
    left_world: np.ndarray,
    right_world: np.ndarray,
    world_to_sensor: np.ndarray,
    k: np.ndarray,
    tags: np.ndarray,
) -> np.ndarray:
    """Fill the lane between two matching edge lines, keeping visible road only."""
    height, width = tags.shape
    mask = np.zeros((height, width), np.uint8)
    left = world_to_camera(left_world, world_to_sensor)
    right = world_to_camera(right_world, world_to_sensor)
    for i in range(len(left) - 1):
        quad = np.stack([left[i], left[i + 1], right[i + 1], right[i]])
        if np.any(quad[:, 2] < NEAR_M):
            continue
        # Large values overflow OpenCV's integers; far outside is far enough.
        pixels = np.clip(project(quad, k), -10_000, 10_000)
        cv2.fillPoly(mask, [np.round(pixels).astype(np.int32)], 255)
    mask[~np.isin(tags, (TAG_ROAD, TAG_ROAD_LINE))] = 0
    return mask
