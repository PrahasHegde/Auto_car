import numpy as np
import pytest

from src.evaluation.objects import box_iou, match_boxes
from src.perception.object_detector import CLASS_NAMES, ObjectDetector
from src.sim import labeling

A, B = (0, 0, 10, 10), (20, 0, 30, 10)


def test_box_iou() -> None:
    assert box_iou(A, A) == 1.0
    assert box_iou(A, B) == 0.0
    assert box_iou(A, (5, 0, 15, 10)) == pytest.approx(50 / 150)


def test_each_detection_is_used_once() -> None:
    # Two people on almost the same spot, but only one detection.
    assert match_boxes([A, (1, 0, 11, 10)], [A], 0.5) == [0, None]


def test_most_confident_detection_wins() -> None:
    assert match_boxes([A], [(1, 0, 11, 10), A], 0.5) == [0]


def test_forbidden_pairs_are_not_matched() -> None:
    assert match_boxes([A], [A], 0.5, np.array([[False]])) == [None]


def test_detector_and_labels_use_the_same_classes() -> None:
    assert CLASS_NAMES == labeling.CLASS_NAMES


def test_missing_weights_are_an_error(tmp_path) -> None:
    with pytest.raises(FileNotFoundError):
        ObjectDetector(tmp_path / "yolo11n.pt", 640, 0.25, 0.6, "cpu")
