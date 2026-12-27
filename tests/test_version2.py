"""One test for each cause of failure that the final test of version 1 showed."""

import math

import numpy as np
import pytest

from src.perception.lamp import cautious, lit_lamp
from src.perception.object_detector import Detection
from src.perception.tracking import Measurement, Tracker
from src.planning.agent import DrivingAgent, Observation
from src.planning.behavior import Lead, State, StateMachine
from src.planning.lights import LightMemory
from src.planning.route import Pose, Route
from src.planning.sweep import first_contact, predict_sweep
from tests.test_driving import CAMERA, CFG, CONTROL, DT, FakeLane, FakeObjects, light

LAMPS = {"red": (0.2, (30, 60, 255)), "yellow": (0.5, (20, 220, 250)), "green": (0.8, (60, 230, 40))}


def lamp_picture(colour, place=None):
    image = np.full((360, 640, 3), 30, np.uint8)
    share, bgr = LAMPS[colour]
    row = int(100 + 60 * (share if place is None else place))
    image[row - 8:row + 8, 402:418] = bgr
    return image


@pytest.mark.parametrize("colour", LAMPS)
def test_lit_lamp(colour):
    assert lit_lamp(lamp_picture(colour), (400, 100, 420, 160)) == colour


def test_lit_lamp_says_nothing_when_unsure():
    assert lit_lamp(np.full((360, 640, 3), 30, np.uint8), (400, 100, 420, 160)) is None
    assert lit_lamp(lamp_picture("red", place=0.8), (400, 100, 420, 160)) is None  # wrong place
    assert lit_lamp(lamp_picture("red"), (400, 100, 410, 115)) is None             # too small


def test_the_more_careful_opinion_wins():
    assert cautious("green", "red") == "red" and cautious("red", "green") == "red"
    assert cautious("green", None) == "green"


def test_green_right_after_yellow_is_not_believed():
    memory = LightMemory(CFG.light, DT)
    for colour in ["yellow"] * 5 + ["green"] * 60:
        seen = memory.update([light(colour)], 50.0, 39.0, 0.0)
    assert seen == "red"
    for _ in range(200):
        seen = memory.update([light("green")], 50.0, 39.0, 0.0)
    assert seen == "green"


def test_a_car_that_stopped_must_obey_yellow():
    machine = StateMachine(CFG.behavior)
    assert machine.step(8, 8, None, "yellow", 5.0).state is State.CRUISE  # too late to stop
    machine.step(0.2, 8, Lead(3, 0), "yellow", 0.5)
    assert machine.step(0.2, 8, None, "yellow", 0.5).state is State.STOP


def test_waits_where_the_light_is_visible_when_the_way_is_blocked():
    machine = StateMachine(CFG.behavior)
    blocked = machine.step(3, 8, Lead(12, 0), "green", 2.0)
    assert blocked.state is State.STOP
    assert machine.step(0, 8, None, "green", 0.0).state is State.CRUISE


def right_turn():
    straight = np.stack([np.arange(0, 20.0), np.zeros(20)], 1)
    angle = np.linspace(0, math.pi / 2, 10)
    bend = np.stack([20 + 6 * np.sin(angle), 6 - 6 * np.cos(angle)], 1)
    after = np.stack([np.full(30, 26.0), np.arange(7, 37.0)], 1)
    points = np.concatenate([straight, bend, after])
    return Route(points, np.zeros(len(points), bool))


def test_the_body_reaches_wider_than_the_route_in_a_turn():
    route = right_turn()
    pose = Pose(23.0, 0.3, math.radians(25))  # late in the turn, as in runs 814 and 818
    sweep = predict_sweep(pose, route, 23.0, 3.0, 3.0, math.radians(70), CFG.sweep)
    c, s = math.cos(pose.yaw_rad), math.sin(pose.yaw_rad)
    corner = np.array([[pose.x + 2.6 * c + 1.0 * s, pose.y + 2.6 * s - 1.0 * c]])  # front left
    assert np.linalg.norm(route.points - corner, axis=1).min() > 1.4  # outside the old strip
    contact = first_contact(sweep, corner, np.zeros(2), 2.0, 2.5, 2.4, 1.0, 0.4, 0.15)
    assert contact is not None and contact < 2.0


def test_nothing_is_hit_beside_a_straight_road():
    route = Route(np.stack([np.arange(0, 60.0), np.zeros(60)], 1), np.zeros(60, bool))
    sweep = predict_sweep(Pose(5, 0, 0), route, 5.0, 3.0, 3.0, 1.2, CFG.sweep)
    side = np.array([[12.0, 1.6]])
    assert first_contact(sweep, side, np.zeros(2), 8, 2.5, 2.4, 1.0, 0.4, 0.15) is None
    ahead = first_contact(sweep, np.array([[12.0, 0.0]]), np.zeros(2), 8, 2.5, 2.4, 1.0, 0.4, 0.15)
    assert ahead == pytest.approx(12 - 5 - 2.4, abs=0.05)


def test_a_walker_who_left_the_picture_is_remembered():
    def after(seconds, edge):
        tracker = Tracker(CFG.tracking, DT, 320, 1.6)
        seen = Measurement(8, -5, ((0, -0.2), (0, 0.2)), 7.0, "pedestrian", (5, 0, 20, 250), False, edge)
        for _ in range(10):
            tracker.update([seen])
        for _ in range(round(seconds / DT)):
            left = tracker.update([])
        return left
    assert after(3.0, edge=5.0) and not after(3.0, edge=300.0) and not after(8.0, edge=5.0)


def drive_past(make, speed=8.0, steps=70):
    """States while an object, given as a function of its distance, comes closer."""
    points = np.stack([np.arange(0, 200.0), np.zeros(200)], 1)
    objects = FakeObjects([])
    agent = DrivingAgent(Route(points, np.zeros(200, bool)), CAMERA, CFG, CONTROL, DT, FakeLane(), objects)
    states, x = [], 5.0
    for i in range(steps):
        objects.found = make(60.0 - x - 6.0 * i * DT - 1.5 - 5.0)
        obs = Observation(np.zeros((360, 640, 3), np.uint8), Pose(x, 0, 0), 0.0, speed)
        states.append(agent.step(obs)[1].decision.state)
        x += speed * DT
    return states


def test_no_braking_for_an_oncoming_fire_truck():
    def truck(z):  # 2.9 m wide and 8.5 m long, in the middle of the other lane
        if z < 4:
            return []
        left, right = 320 - 320 * 5.45 / z, 320 - 320 * 2.55 / (z + 8.5)
        return [Detection(0, 0.9, (max(left, 0.0), 60.0, right, 180 + 320 * 1.6 / z))]
    assert State.EMERGENCY_BRAKE not in drive_past(truck)


def test_no_braking_for_a_truck_standing_in_the_other_lane():
    objects, speed, x, states = FakeObjects([]), 8.0, 5.0, []
    points = np.stack([np.arange(0, 200.0), np.zeros(200)], 1)
    agent = DrivingAgent(Route(points, np.zeros(200, bool)), CAMERA, CFG, CONTROL, DT, FakeLane(), objects)
    for _ in range(77):  # until we are right beside it
        z = 40 - x - 1.5
        left, right = 320 - 320 * 5.45 / z, 320 - 320 * 2.55 / (z + 8.5)
        objects.found = [Detection(0, 0.9, (max(left, 0.0), 60.0, right,
                                          min(360.0, 180 + 320 * 1.6 / z)))]
        obs = Observation(np.zeros((360, 640, 3), np.uint8), Pose(x, 0, 0), 0.0, speed)
        states.append(agent.step(obs)[1].decision.state)
        x += speed * DT
    assert State.EMERGENCY_BRAKE not in states


def test_a_bus_standing_across_our_lane_is_never_taken_for_one_beside_it():
    # From 6 m left of us to 1.2 m left at its rear end: outside the car, inside the margin.
    class HiddenLane:
        def predict(self, image):
            mask = FakeLane().predict(image).copy()
            mask[:int(180 + 320 * 1.6 / 8) - 4] = False  # the bus hides everything beyond it
            return mask

    points = np.stack([np.arange(0, 100.0), np.zeros(100)], 1)
    bus = Detection(0, 0.9, (320 - 320 * 6 / 8, 40.0, 320 - 320 * 1.2 / 8, 180 + 320 * 1.6 / 8))
    agent = DrivingAgent(Route(points, np.zeros(100, bool)), CAMERA, CFG, CONTROL, DT, HiddenLane(),
                         FakeObjects([bus]))
    obs = Observation(np.zeros((360, 640, 3), np.uint8), Pose(5.0, 0.0, 0.0), 0.0, 8.0)
    for _ in range(12):
        state = agent.step(obs)[1].decision.state
    assert state in (State.FOLLOW, State.EMERGENCY_BRAKE)


def test_a_remembered_person_slows_the_car_gently():
    machine = StateMachine(CFG.behavior)
    decision = machine.step(4, 8, Lead(2, 0, visible=False), None, None)
    assert decision.state is State.FOLLOW and decision.target_mps == 0 and not decision.full_brake
    assert StateMachine(CFG.behavior).step(4, 8, Lead(2, 0), None, None).full_brake


def test_still_brakes_for_an_oncoming_truck_in_our_lane():
    def truck(z):
        z = max(z, 2.0)
        return [Detection(0, 0.9, (320 - 320 * 1.4 / z, 60.0, 320 + 320 * 1.4 / z,
                                   min(359.0, 180 + 320 * 1.6 / z)))]
    assert State.EMERGENCY_BRAKE in drive_past(truck)
