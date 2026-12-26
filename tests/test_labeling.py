import numpy as np
import pytest

from src.perception.camera import intrinsics
from src.sim.labeling import (
    LIGHT_RED, PEDESTRIAN, VEHICLE, Label, LabelRules, SegmentedObject, decode_segmentation,
    find_objects, lane_mask, light_faces_camera, make_labels, projected_box_area,
)

RULES = LabelRules(min_height_px=8, min_width_px=4, min_light_height_px=6, min_light_width_px=3,
                   min_pixels=12, min_visible_ratio=0.15)
K = intrinsics(640, 360, 90.0)


def seg_object(object_id: int = 7, kind: str = "vehicle", box=(10, 10, 30, 30), pixels=300):
    return SegmentedObject(object_id, kind, box, pixels)


def run(objects, lights=None, areas=None, ego_id=1):
    return make_labels(objects, lights or {}, areas or {}, RULES, ego_id, (640, 360))


def test_decode_uses_red_for_tag_and_green_blue_for_id() -> None:
    tags, ids = decode_segmentation(np.array([[[2, 44, 14]]], np.uint8))  # blue, green, red
    assert (tags[0, 0], ids[0, 0]) == (14, 2 * 256 + 44)


def test_rider_and_bike_share_one_box() -> None:
    tags, ids = np.zeros((20, 20), np.uint8), np.zeros((20, 20), np.int32)
    tags[2:8, 5:9], ids[2:8, 5:9] = 13, 42
    tags[8:14, 3:12], ids[8:14, 3:12] = 19, 42
    (obj,) = find_objects(tags, ids)
    assert obj == SegmentedObject(42, "vehicle", (3, 2, 12, 14), 24 + 54)


def test_neighbouring_cars_stay_separate() -> None:
    tags, ids = np.full((10, 20), 14, np.uint8), np.zeros((10, 20), np.int32)
    ids[:, :10], ids[:, 10:] = 5, 6
    assert [o.box for o in find_objects(tags, ids)] == [(0, 0, 10, 10), (10, 0, 20, 10)]


def test_yolo_line_is_centre_and_size_as_fractions() -> None:
    assert Label(1, (0, 0, 320, 180), 7).yolo_line(640, 360) == (
        "1 0.250000 0.250000 0.500000 0.500000")


def test_ego_is_never_labelled() -> None:
    assert run([seg_object(object_id=1)])[0] == []


def test_mostly_hidden_object_is_dropped() -> None:
    labels, dropped = run([seg_object(pixels=100)], areas={7: 1000.0})
    assert labels == [] and dropped["occluded"] == 1
    assert run([seg_object(pixels=600)], areas={7: 1000.0})[0][0].class_id == VEHICLE


def test_tiny_object_is_dropped() -> None:
    labels, dropped = run([seg_object(kind="pedestrian", box=(0, 0, 4, 7), pixels=20)])
    assert labels == [] and dropped["small"] == 1
    assert run([seg_object(kind="pedestrian")])[0][0].class_id == PEDESTRIAN


def test_only_facing_lights_are_labelled() -> None:
    light = seg_object(kind="light", box=(5, 5, 9, 15), pixels=30)
    assert run([light])[0] == []
    assert run([light], lights={7: "Red"})[0][0].class_id == LIGHT_RED
    assert run([light], lights={7: "Off"})[0] == []


@pytest.mark.parametrize("box", [(0, 5, 9, 25), (5, 0, 9, 20), (630, 5, 640, 25)])
def test_light_cut_off_by_the_image_edge_is_dropped(box) -> None:
    light = seg_object(kind="light", box=box, pixels=50)
    labels, dropped = run([light], lights={7: "Green"})
    assert labels == [] and dropped["cut_off"] == 1


@pytest.mark.parametrize(("travel", "expected"), [((1, 0), True), ((-1, 0), False), ((0, 1), False)])
def test_light_direction(travel, expected) -> None:
    result = light_faces_camera(np.array([0, 0]), np.array([20, 3]), np.array(travel), 50)
    assert result is expected


def test_projected_area_is_clipped_and_handles_close_objects() -> None:
    def corners(x0, x1):
        return np.array([[x, y, z] for x in (x0, x1) for y in (-1, 1) for z in (-1, 1)], float)
    # The near face is at 10 m: 2 m wide and high -> 64 x 64 px.
    assert projected_box_area(corners(10, 12), np.eye(4), K, 640, 360) == pytest.approx(64 * 64)
    assert projected_box_area(corners(1, 3), np.eye(4), K, 640, 360) == pytest.approx(640 * 360)
    assert projected_box_area(corners(-1, 1), np.eye(4), K, 640, 360) is None


def test_lane_mask_covers_lane_and_respects_occlusion() -> None:
    x = np.arange(0.0, 30.0)
    left = np.stack([x, np.full_like(x, -2), np.full_like(x, -1.6)], 1)
    right = left * (1, -1, 1)
    tags = np.ones((360, 640), np.uint8)
    tags[250:300, 300:340] = 14  # a car stands in the lane
    mask = lane_mask(left, right, np.eye(4), K, tags)
    assert mask[340, 320] == 255  # road in front of us
    assert mask[275, 320] == 0  # hidden by the car
    assert mask[100, 320] == 0  # sky
    assert mask[230, 100] == 0  # beside the lane
