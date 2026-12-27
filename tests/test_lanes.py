import cv2
import numpy as np
import pytest
import yaml
from pathlib import Path

from src.evaluation.lanes import LaneScore, centre_offset_m, mask_iou
from src.perception.camera import intrinsics
from src.perception.lane_classical import ClassicalLaneConfig, ClassicalLaneDetector

K = intrinsics(640, 360, 90.0)
RAW = yaml.safe_load((Path(__file__).parents[1] / "configs" / "lanes.yaml").read_text("utf-8"))


@pytest.fixture
def detector() -> ClassicalLaneDetector:
    return ClassicalLaneDetector(ClassicalLaneConfig(**RAW["classical"]), K, 1.6)


def road(detector: ClassicalLaneDetector, centre) -> tuple[np.ndarray, np.ndarray]:
    """A drawn road with a yellow left line and a dark kerb, plus its true lane mask."""
    image, mask = np.full((360, 640, 3), 150, np.uint8), np.zeros((360, 640), np.uint8)
    z = np.linspace(2.0, 45.0, 200)

    def strip(x0, x1):
        a = detector._road_to_pixels(np.stack([centre(z) + x0, z], 1))
        b = detector._road_to_pixels(np.stack([centre(z) + x1, z], 1))
        return [np.round(np.concatenate([a, b[::-1]])).astype(np.int32)]

    cv2.fillPoly(image, strip(-2.08, -1.92), (40, 200, 230))
    cv2.fillPoly(image, strip(1.92, 2.08), (30, 30, 30))
    cv2.fillPoly(mask, strip(-2.0, 2.0), 1)
    return image, mask.astype(bool)


def test_iou_example_from_the_guide() -> None:
    a, b = np.zeros(200, bool), np.zeros(200, bool)
    a[:100], b[20:120] = True, True
    assert mask_iou(a, b) == pytest.approx(80 / 120)


def test_iou_edge_cases() -> None:
    empty, full = np.zeros((2, 2), bool), np.ones((2, 2), bool)
    assert mask_iou(empty, empty) == 1.0
    assert mask_iou(empty, full) == 0.0


@pytest.mark.parametrize("centre", [lambda z: 0 * z, lambda z: 0 * z + 0.4,
                                    lambda z: 0.004 * z**2, lambda z: -0.004 * z**2])
def test_classical_finds_straight_shifted_and_curved_lanes(detector, centre) -> None:
    image, truth = road(detector, centre)
    predicted = detector.predict(image)
    assert mask_iou(predicted, truth) > 0.85
    assert centre_offset_m(predicted, 10.0, K, 1.6) == pytest.approx(centre(10.0), abs=0.1)


def test_classical_reports_nothing_on_an_empty_road(detector) -> None:
    assert not detector.predict(np.full((360, 640, 3), 120, np.uint8)).any()


def test_centre_offset_is_none_without_a_lane() -> None:
    assert centre_offset_m(np.zeros((360, 640), bool), 10.0, K, 1.6) is None


def test_score_counts_missing_lanes_separately() -> None:
    score = LaneScore()
    score.add(0.9, 0.1, 0.0)
    score.add(0.0, None, 0.0)
    score.add(0.5, 0.3, None)  # truth not visible at this distance: not judged
    result = score.summary()
    assert result["lane_not_found_pct"] == 50.0
    assert result["median_centre_error_m"] == pytest.approx(0.1)


@pytest.mark.parametrize(("yaw", "right"), [(0.0, 0.7), (8.0, 0.0), (-5.0, -0.5)])
def test_moved_camera_matches_real_geometry(yaw: float, right: float) -> None:
    from src.perception.camera import project
    from src.perception.lane_data import moved_camera_homography

    road_points = np.array([[-2.0, 1.6, 6.0], [2.0, 1.6, 12.0], [0.5, 1.6, 30.0]])
    h = moved_camera_homography(K, 1.6, yaw, right)
    warped = np.c_[project(road_points, K), np.ones(3)] @ h.T
    # Move the points into the new camera by hand and project them again.
    moved = road_points - [right, 0, 0]
    a = np.radians(yaw)
    turned = np.stack([moved[:, 0] * np.cos(a) - moved[:, 2] * np.sin(a), moved[:, 1],
                       moved[:, 0] * np.sin(a) + moved[:, 2] * np.cos(a)], axis=1)
    np.testing.assert_allclose(warped[:, :2] / warped[:, 2:], project(turned, K), atol=1e-6)


def test_network_output_has_the_image_size() -> None:
    torch = pytest.importorskip("torch")
    from src.perception.lane_model import LaneNet

    with torch.inference_mode():
        out = LaneNet().eval()(torch.zeros(1, 3, 360, 640))
    assert out.shape == (1, 360, 640)
