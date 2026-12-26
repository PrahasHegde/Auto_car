import numpy as np
import pytest

from src.perception.camera import intrinsics, project, world_to_camera


def test_focal_length_for_our_camera() -> None:
    k = intrinsics(640, 360, 90.0)
    assert k[0, 0] == pytest.approx(320.0)
    assert (k[0, 2], k[1, 2]) == (320.0, 180.0)


def test_axes_are_swapped_correctly() -> None:
    # 10 m ahead, 2 m to the right, 1 m up in CARLA axes.
    np.testing.assert_allclose(world_to_camera([[10, 2, 1]], np.eye(4)), [[2, -1, 10]])


def test_road_point_matches_the_flat_road_formula() -> None:
    # Camera 1.6 m above the road, point 20 m ahead: 320 * 1.6 / 20 = 25.6 px below centre.
    point = world_to_camera([[20, 0, -1.6]], np.eye(4))
    np.testing.assert_allclose(project(point, intrinsics(640, 360, 90)), [[320, 205.6]])


def test_points_behind_the_camera_are_rejected() -> None:
    with pytest.raises(ValueError):
        project(np.array([[0.0, 0.0, -1.0]]), np.eye(3))
