import math

import numpy as np
import pytest

from src.control.config import load_control_config
from src.perception.distance import CameraGeometry
from src.perception.lane_path import lane_centre, point_at_radius
from src.perception.object_detector import CLASS_NAMES, Detection
from src.perception.tracking import Measurement, Tracker
from src.planning.agent import DrivingAgent, Observation, load_driving_config
from src.planning.behavior import Lead, State, StateMachine
from src.planning.lights import LightMemory, SeenLight
from src.planning.route import Pose, Route

CFG = load_driving_config("configs/driving.yaml")
CONTROL = load_control_config("configs/control.yaml")
CAMERA = CameraGeometry(640, 360, 90.0, 1.5, 1.6)
DT = 0.05


# -- distance ---------------------------------------------------------------------------

def test_road_distance_matches_the_worked_example():
    assert CAMERA.road_distance(180 + 25.6) == pytest.approx(20.0)
    assert CAMERA.road_distance(100) == math.inf


def test_nose_down_is_corrected():
    pitch = -math.radians(2)
    row = 180 + 320 * math.tan(math.atan(1.6 / 15) + pitch)
    assert CAMERA.road_distance(row, pitch) == pytest.approx(15.0)


def lane_mask(offset=0.0, width=4.0):
    mask = np.zeros((360, 640), bool)
    for row in range(190, 360):
        z = CAMERA.road_distance(row + 0.5)
        columns = [320 + 320 * (offset + side * width / 2) / z for side in (-1, 1)]
        mask[row, max(0, round(columns[0])):max(0, round(columns[1]))] = True
    return mask


@pytest.mark.parametrize("offset", [-0.8, 0.0, 0.8])
def test_lane_centre(offset):
    points = lane_centre(lane_mask(offset), CAMERA, CFG.lane)
    assert len(points) > 10
    assert np.allclose(points[:, 1], offset, atol=0.1)


def test_lane_centre_when_one_edge_is_outside_the_picture():
    points = lane_centre(lane_mask(2.0), CAMERA, CFG.lane)
    near = points[points[:, 0] < 5.0]
    assert len(near) and np.allclose(near[:, 1], 2.0, atol=0.1)


def test_lane_centre_in_a_left_bend_with_the_left_edge_outside_the_picture():
    # Lane centre on a circle of radius 9 m around (0, -9), so it starts straight ahead.
    mask = np.zeros((360, 640), bool)
    columns = np.arange(640) + 0.5
    for row in range(190, 360):
        z = CAMERA.road_distance(row + 0.5)
        radius = np.hypot(z + CAMERA.forward_m, (columns - 320) / 320 * z + 9)
        mask[row] = (radius > 7) & (radius < 11) & ((columns - 320) / 320 * z > -9)
    target = point_at_radius(lane_centre(mask, CAMERA, CFG.lane), 5.0)
    assert np.hypot(target[0], target[1] + 9) == pytest.approx(9.0, abs=0.25)


def test_empty_mask_gives_no_target():
    assert point_at_radius(lane_centre(np.zeros((360, 640), bool), CAMERA, CFG.lane), 6.0) is None


# -- tracking ---------------------------------------------------------------------------

def measure(x, y=0.0, distance=10.0):
    return Measurement(x, y, ((0, -0.9), (0, 0.9)), distance, "vehicle", (0, 0, 1, 1))


def test_tracker_estimates_speed_despite_noise():
    tracker, rng = Tracker(CFG.tracking, DT, 320, 1.6), np.random.default_rng(0)
    for i in range(60):
        tracks = tracker.update([measure(20 + 5 * i * DT + rng.normal(0, 0.2))])
    assert len(tracks) == 1
    assert tracks[0].velocity[0] == pytest.approx(5.0, abs=0.8)


def test_track_survives_short_gaps_but_not_long_ones():
    tracker = Tracker(CFG.tracking, DT, 320, 1.6)
    for _ in range(5):
        tracker.update([measure(20)])
    assert tracker.update([]) and tracker.update([])
    for _ in range(20):
        remaining = tracker.update([])
    assert not remaining


def test_a_large_object_right_in_front_is_not_forgotten():
    tracker = Tracker(CFG.tracking, DT, 320, 1.6)
    bus = Measurement(8, 0, ((0, -2), (0, 3)), 3.0, "vehicle", (100, 0, 640, 360), True)
    for _ in range(5):
        tracker.update([bus])
    for _ in range(40):  # the detector does not see it for two seconds
        remaining = tracker.update([])
    assert remaining


def test_a_single_false_detection_is_ignored():
    tracker = Tracker(CFG.tracking, DT, 320, 1.6)
    assert not tracker.update([measure(8)])
    assert not tracker.update([])


# -- traffic lights ---------------------------------------------------------------------

def light(colour, route_m=50.0, right=2.5, distance=20.0):
    return SeenLight(colour, route_m, right, distance, 0.9)


def test_light_of_another_junction_or_lane_is_ignored():
    memory = LightMemory(CFG.light, DT)
    for _ in range(5):
        colour = memory.update([light("red", 80), light("red", right=-6)], 50.0, 25.0, 5.0)
    assert colour is None


def test_one_wrong_frame_does_not_change_the_colour():
    memory = LightMemory(CFG.light, DT)
    for _ in range(3):
        memory.update([light("red")], 50.0, 25.0, 5.0)
    assert memory.update([light("green")], 50.0, 25.0, 5.0) == "red"
    assert memory.update([light("green")], 50.0, 25.0, 5.0) == "green"


def test_red_is_remembered_when_the_light_is_hidden():
    memory = LightMemory(CFG.light, DT)
    for _ in range(3):
        memory.update([light("red")], 50.0, 38.0, 1.0)
    for _ in range(400):
        colour = memory.update([], 50.0, 39.0, 0.0)
    assert colour == "red"


# -- state machine ----------------------------------------------------------------------

def test_cruise_follow_and_emergency():
    machine = StateMachine(CFG.behavior)
    assert machine.step(8, 8, None, None, None).state is State.CRUISE
    follow = machine.step(8, 8, Lead(15, 4), None, None)
    assert follow.state is State.FOLLOW and follow.target_mps < 8
    crash = machine.step(8, 8, Lead(6, 0), None, None)
    assert crash.state is State.EMERGENCY_BRAKE and crash.full_brake


def test_emergency_needs_several_calm_frames_to_end():
    machine = StateMachine(CFG.behavior)
    machine.step(8, 8, Lead(5, 0), None, None)
    states = [machine.step(4, 8, None, None, None).state for _ in range(12)]
    assert states[0] is State.EMERGENCY_BRAKE and states[-1] is State.CRUISE


def test_red_light_stops_the_car_and_green_releases_it():
    machine = StateMachine(CFG.behavior)
    assert machine.step(8, 8, None, "red", 20.0).state is State.STOP
    assert machine.step(0, 8, None, "red", 0.0).target_mps == 0.0
    assert machine.step(0, 8, None, "green", 0.0).state is State.CRUISE


def test_yellow_light_is_passed_only_when_it_is_too_late_to_stop():
    assert StateMachine(CFG.behavior).step(8, 8, None, "yellow", 5.0).state is State.CRUISE
    assert StateMachine(CFG.behavior).step(8, 8, None, "yellow", 20.0).state is State.STOP


def test_car_stops_before_a_standing_object():
    machine, gap, speed = StateMachine(CFG.behavior), 40.0, 8.0
    for _ in range(600):
        target = machine.step(speed, 8.0, Lead(gap, 0.0), None, None).target_mps
        speed += float(np.clip(target - speed, -3 * DT, 2 * DT))
        gap -= speed * DT
    assert speed < 0.1 and 3.0 < gap < 5.0


# -- whole agent, with stand-ins for the two networks -------------------------------------

class FakeLane:
    def predict(self, image):
        return lane_mask()


class FakeObjects:
    def __init__(self, found):
        self.found = found

    def detect(self, image):
        return self.found


def run_agent(found, junction=False, steps=12):
    points = np.stack([np.arange(0, 100.0), np.zeros(100)], 1)
    route = Route(points, (points[:, 0] > 25) & (points[:, 0] < 40) & junction)
    agent = DrivingAgent(route, CAMERA, CFG, CONTROL, DT, FakeLane(), FakeObjects(found))
    obs = Observation(np.zeros((360, 640, 3), np.uint8), Pose(5.0, 0.0, 0.0), 0.0, 8.0)
    for _ in range(steps):
        command, debug = agent.step(obs)
    return command, debug


def test_agent_drives_straight_on_an_empty_road():
    command, debug = run_agent([])
    assert debug.decision.state is State.CRUISE and debug.steer_source == "lane"
    assert command.steer == pytest.approx(0.0, abs=0.01)


@pytest.mark.parametrize("label", ["vehicle", "pedestrian"])
def test_agent_brakes_for_anything_in_its_path(label):
    bottom = 180 + 320 * 1.6 / 7.0  # 7 m from the camera
    box = Detection(CLASS_NAMES.index(label), 0.9, (290.0, 180.0, 350.0, bottom))
    assert run_agent([box])[0].brake == 1.0


def test_agent_brakes_for_the_end_of_a_bus_standing_across_the_road():
    # 8 m away, from 0.5 m left of us to 8 m right: its centre is far outside our path.
    bus = Detection(0, 0.9, (320 - 320 * 0.5 / 8, 60.0, 639.0, 180 + 320 * 1.6 / 8))
    assert run_agent([bus])[1].decision.state in (State.FOLLOW, State.EMERGENCY_BRAKE)


def test_agent_ignores_an_oncoming_car_in_the_other_lane():
    # Its front is 7 m away and its rear 11.5 m, between 3.1 m and 4.9 m to the left.
    car = Detection(0, 0.9, (320 - 320 * 4.9 / 7, 150.0, 320 - 320 * 3.1 / 11.5, 180 + 320 * 1.6 / 7))
    assert run_agent([car])[1].decision.state is State.CRUISE


def test_agent_ignores_an_object_on_the_pavement():
    bottom = 180 + 320 * 1.6 / 10.0
    left = 320 + 320 * 5.0 / 10.0  # 5 m to the right
    _, debug = run_agent([Detection(1, 0.9, (left, 180.0, left + 20, bottom))])
    assert debug.decision.state is State.CRUISE


def test_agent_ignores_a_car_passing_beside_it_but_not_one_right_in_front():
    beside = Detection(0, 0.9, (0.0, 150.0, 178.0, 360.0))
    assert run_agent([beside])[1].decision.state is State.CRUISE
    in_front = Detection(0, 0.9, (0.0, 100.0, 420.0, 360.0))
    assert run_agent([in_front])[1].decision.state is State.EMERGENCY_BRAKE


def test_agent_brakes_for_a_walker_about_to_step_in_front_of_it():
    class Walker(FakeObjects):
        side = 4.6

        def detect(self, image):
            self.side -= 1.5 * DT
            z, middle = 10.0, 320 + 320 * self.side / 10.0
            return [Detection(1, 0.9, (middle - 8, 170.0, middle + 8, 180 + 320 * 1.6 / z))]

    points = np.stack([np.arange(0, 100.0), np.zeros(100)], 1)
    agent = DrivingAgent(Route(points, np.zeros(100, bool)), CAMERA, CFG, CONTROL, DT, FakeLane(),
                         Walker([]))
    obs = Observation(np.zeros((360, 640, 3), np.uint8), Pose(5.0, 0.0, 0.0), 0.0, 8.0)
    states = [agent.step(obs)[1].decision.state for _ in range(20)]
    assert states[-1] in (State.FOLLOW, State.EMERGENCY_BRAKE)  # while still 3 m to the side


def test_agent_stops_for_our_red_light():
    z = 19.5  # stands at the junction entry, 2.5 m to the right
    size, column = 320 * 1.25 / z, 320 + 320 * 2.5 / z
    red = Detection(2, 0.9, (column - 4, 150.0, column + 4, 150.0 + size))
    _, debug = run_agent([red], junction=True)
    assert debug.colour == "red" and debug.decision.state is State.STOP
