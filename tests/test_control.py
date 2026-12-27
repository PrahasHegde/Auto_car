import math

import numpy as np
import pytest

from src.control.config import load_control_config
from src.control.pure_pursuit import PurePursuit
from src.control.speed import SpeedController
from src.planning.route import (Pose, Route, RouteTracker, plan_speeds, to_vehicle_frame,
                                wrap_angle)

CFG = load_control_config("configs/control.yaml")


def straight(n=100):
    return Route(np.stack([np.arange(n, dtype=float), np.zeros(n)], 1), np.zeros(n, bool))


def corner():
    """30 m straight, a right turn of radius 6 m, then 30 m straight."""
    a = [(x, 0.0) for x in np.arange(0, 30, 1.0)]
    b = [(30 + 6 * math.sin(t), 6 - 6 * math.cos(t)) for t in np.arange(0, math.pi / 2, 1 / 6)]
    c = [(36.0, 6 + y) for y in np.arange(0, 30, 1.0)]
    points = np.array(a + b + c)
    return Route(points, (points[:, 0] >= 30) & (points[:, 1] < 6))


def test_right_is_positive_in_the_vehicle_frame():
    # Facing +y in CARLA means that -x is on the right.
    assert to_vehicle_frame(np.array([[-2.0, 5.0]]), Pose(0, 0, math.pi / 2))[0] == \
        pytest.approx([5.0, 2.0])


def test_wrap_angle():
    assert wrap_angle(math.radians(350)) == pytest.approx(math.radians(-10))


def test_tracker_errors_have_the_right_sign():
    tracker = RouteTracker(straight())
    assert tracker.update(5.3, 1.0) == pytest.approx(5.3)
    side, heading = tracker.errors(Pose(5.3, 1.0, 0.1))
    assert (side, heading) == pytest.approx((1.0, 0.1))


def test_tracker_does_not_jump_to_a_crossing_part_of_the_route():
    # The route passes (20, 0), loops round, and crosses the same place much later.
    points = np.array([(x, 0) for x in range(41)] + [(40, y) for y in range(1, 21)]
                      + [(x, 20) for x in range(39, 19, -1)] + [(20, y) for y in range(19, -21, -1)],
                      dtype=float)
    tracker = RouteTracker(Route(points, np.zeros(len(points), bool)))
    for x in range(21):
        tracker.update(x, 0.0)
    assert tracker.progress == pytest.approx(20.0)


def test_next_junction():
    route = corner()
    entry = route.next_junction(0.0)
    assert entry == pytest.approx(30.0, abs=1.0)
    assert route.next_junction(entry + 1) is None


def test_route_rejects_repeated_points():
    with pytest.raises(ValueError):
        Route(np.zeros((5, 2)), np.zeros(5, bool))


def test_speed_plan_slows_for_the_bend_and_stops_at_the_end():
    route = corner()
    speeds = plan_speeds(route, 8.33, 2.0, 2.0)
    bend = speeds[(route.distance > 31) & (route.distance < 38)]
    assert bend.max() < 4.5 and speeds[5] > 7.0 and speeds[-1] == 0.0
    braking = (speeds[:-1] ** 2 - speeds[1:] ** 2) / (2 * np.diff(route.distance))
    assert braking.max() <= 2.0 + 1e-6


def test_pure_pursuit_matches_the_worked_example():
    # Guide, section 8: L = 2.9 m, Ld = 8 m, alpha = 10 degrees gives 7.2 degrees.
    alpha = math.radians(10)
    steering = PurePursuit(type(CFG.steering)(2.9, 70.0, 4, 0.6, 12, [[0, 1.0], [20, 0.9]]))
    angle = steering.steer(8 * math.cos(alpha), 8 * math.sin(alpha)) * 70
    assert angle == pytest.approx(7.18, abs=0.05)
    assert steering.steer(8.0, 1.0, 20 / 3.6) == pytest.approx(steering.steer(8.0, 1.0) / 0.9)
    assert steering.steer(8.0, -1.0) < 0 < steering.steer(8.0, 1.0)


def test_integral_does_not_wind_up():
    controller = SpeedController(CFG.pid, 2.0, 0.05)
    for _ in range(2000):  # blocked for 100 seconds with the target at 8 m/s
        controller.step(8.0, 0.0)
    assert abs(controller._integral) <= CFG.pid.integral_limit


def test_car_is_held_when_the_target_is_zero():
    throttle, brake = SpeedController(CFG.pid, 2.0, 0.05).step(0.0, 0.0)
    assert throttle == 0.0 and brake > 0.0


def test_controllers_follow_a_corner_with_a_simple_car_model():
    route, dt = corner(), 0.05
    tracker, steering = RouteTracker(route), PurePursuit(CFG.steering)
    controller = SpeedController(CFG.pid, CFG.speed.acceleration_mps2, dt)
    speeds = plan_speeds(route, 8.33, 2.0, 2.0)
    x = y = yaw = v = 0.0  # position of the rear axle
    worst = 0.0
    for _ in range(1200):
        s = tracker.update(x, y)
        if s > route.length - 3:
            break
        worst = max(worst, abs(tracker.errors(Pose(x, y, yaw))[0]))
        target = route.point_at(s + steering.lookahead(v))
        steer = steering.steer(*to_vehicle_frame(target, Pose(x, y, yaw)))
        throttle, brake = controller.step(float(np.interp(s, route.distance, speeds)), v)
        v = max(0.0, v + (4 * throttle - 8 * brake - 0.1 * v) * dt)
        x, y = x + v * math.cos(yaw) * dt, y + v * math.sin(yaw) * dt
        yaw += v / CFG.steering.wheelbase_m * math.tan(steer * math.radians(70)) * dt
    assert tracker.progress > route.length - 3
    assert worst < 0.8
