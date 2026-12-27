"""The driving agent: one picture in, steering and pedals out.

It only ever receives an `Observation`. It has no access to the simulator.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml

from src.control.config import ControlConfig
from src.control.pure_pursuit import PurePursuit
from src.control.speed import SpeedController
from src.perception.distance import CameraGeometry
from src.perception.lamp import cautious, lit_lamp
from src.perception.lane_path import LaneConfig, lane_centre, point_at_radius
from src.perception.object_detector import Detection
from src.perception.tracking import Measurement, Track, Tracker, TrackingConfig
from src.planning.behavior import BehaviorConfig, Decision, Lead, State, StateMachine
from src.planning.lights import LightConfig, LightMemory, SeenLight
from src.planning.route import Pose, Route, RouteTracker, plan_speeds, to_vehicle_frame
from src.planning.sweep import Sweep, SweepConfig, first_contact, predict_sweep

LANE, JUNCTION, HOLD, BACKUP = "lane", "junction", "hold", "backup"


@dataclass(frozen=True)
class Observation:
    image: np.ndarray    # BGR camera picture
    pose: Pose
    pitch_rad: float
    speed_mps: float


@dataclass(frozen=True)
class CarConfig:
    front_m: float
    half_width_m: float
    tyre_inset_m: float


@dataclass(frozen=True)
class PathConfig:
    margin_m: float
    range_m: float
    prediction_s: float
    min_predict_hits: int
    walker_max_mps: float
    other_lane_m: float
    free_beyond_m: list[float]
    oncoming_mps: float
    oncoming_width_m: float


@dataclass(frozen=True)
class DrivingConfig:
    car: CarConfig
    lane: LaneConfig
    tracking: TrackingConfig
    path: PathConfig
    sweep: SweepConfig
    light: LightConfig
    behavior: BehaviorConfig


def load_driving_config(path: str | Path) -> DrivingConfig:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return DrivingConfig(CarConfig(**raw["car"]), LaneConfig(**raw["lane"]),
                         TrackingConfig(**raw["tracking"]), PathConfig(**raw["path"]),
                         SweepConfig(**raw["sweep"]),
                         LightConfig(**raw["light"]), BehaviorConfig(**raw["behavior"]))


@dataclass
class Command:
    steer: float
    throttle: float
    brake: float


@dataclass
class Debug:
    """Everything the overlay and the log need."""
    decision: Decision
    steer_source: str
    progress_m: float
    colour: str | None
    lead: Lead | None
    lead_id: int | None
    detections: list[Detection]
    distances: list[float]
    tracks: list[Track]
    mask: np.ndarray
    target: tuple[float, float]              # steering point, metres from the car's centre
    lane_points: np.ndarray = field(default_factory=lambda: np.empty((0, 2)))


class DrivingAgent:
    def __init__(self, route: Route, camera: CameraGeometry, driving: DrivingConfig,
                 control: ControlConfig, dt: float, lane_model, object_model) -> None:
        self.cfg, self.control, self.camera, self.route = driving, control, camera, route
        self.dt = dt
        self.lane_model, self.object_model = lane_model, object_model
        self.position = RouteTracker(route)
        self.speeds = plan_speeds(route, control.speed.cruise_mps, control.speed.max_lateral_mps2,
                                  control.speed.deceleration_mps2)
        self.pursuit = PurePursuit(control.steering)
        self.pedals = SpeedController(control.pid, control.speed.acceleration_mps2, dt)
        self.tracker = Tracker(driving.tracking, dt, camera.focal, camera.height_m)
        self.light = LightMemory(driving.light, dt)
        self.machine = StateMachine(driving.behavior)
        self._held: np.ndarray | None = None  # last lane centre, in world coordinates
        self._held_at = -math.inf

    # -- perception ---------------------------------------------------------------------

    def _to_world(self, forward: float, right: float, pose: Pose) -> tuple[float, float]:
        c, s = math.cos(pose.yaw_rad), math.sin(pose.yaw_rad)
        return pose.x + forward * c - right * s, pose.y + forward * s + right * c

    def _locate(self, detections: list[Detection], obs: Observation
                ) -> tuple[list[Measurement], list[SeenLight], list[float]]:
        cam = self.camera
        obstacles, lights, distances = [], [], []
        for d in detections:
            left, top, right, bottom = d.box
            middle = (left + right) / 2
            if d.name.startswith("light_"):
                z = cam.size_distance(bottom - top, self.cfg.light.height_m)
                x, y = self._to_world(z + cam.forward_m, cam.right(middle, z), obs.pose)
                along, side = self._on_route(np.array([x, y]))
                colour = cautious(d.name[6:], lit_lamp(obs.image, d.box))
                lights.append(SeenLight(colour, along, side, z, d.confidence))
            else:
                road = z = cam.road_distance(bottom, obs.pitch_rad)  # where it touches the road
                if d.name == "vehicle":
                    z = max(z - self.cfg.car.tyre_inset_m, 0.5)
                if z < self.cfg.path.range_m + 10 and not self._is_beside(d, road):
                    x, y = self._to_world(z + cam.forward_m, cam.right(middle, road), obs.pose)
                    ends = []
                    for column in (left, right):
                        ex, ey = self._to_world(z + cam.forward_m, cam.right(column, road), obs.pose)
                        ends.append((ex - x, ey - y))
                    obstacles.append(Measurement(x, y, tuple(ends), z, d.name, d.box,
                                                 left < cam.width / 2 < right,
                                                 min(left, cam.width - right)))
            distances.append(z)
        return obstacles, lights, distances

    def _is_beside(self, d: Detection, distance: float) -> bool:
        """Whether an object is next to the car rather than in front of it.

        When a side of the picture cuts its box, the visible part says little about its real
        position. Check only whether it reaches into the width of our own car. A walker's box is
        trusted until the bottom of the picture cuts it as well.
        """
        cam = self.camera
        left, _, right, bottom = d.box
        if d.name != "vehicle" and bottom < cam.height - 2:
            return False
        reach = cam.focal * self.cfg.car.half_width_m / distance
        return ((left <= 2 and right < cam.width / 2 - reach)
                or (right >= cam.width - 2 and left > cam.width / 2 + reach))

    def _on_route(self, point: np.ndarray) -> tuple[float, float]:
        """Position of a world point along the route ahead, and metres to the right of it."""
        r, s = self.route, self.position.progress
        near = np.flatnonzero((r.distance >= s - 3) & (r.distance <= s + self.cfg.path.range_m + 10))
        i = int(near[np.argmin(np.linalg.norm(r.points[near] - point, axis=1))])
        heading = r.heading_at(float(r.distance[i]))
        dx, dy = point - r.points[i]
        return (float(r.distance[i]) + dx * math.cos(heading) + dy * math.sin(heading),
                -dx * math.sin(heading) + dy * math.cos(heading))

    # -- planning -----------------------------------------------------------------------

    def _lane_free_beyond(self, front_at: float, obs: Observation, mask: np.ndarray) -> bool:
        """Whether the camera sees our own lane, in the car's full width, past a vehicle's front.

        A vehicle standing across our lane would hide it.
        """
        low, high = self.cfg.path.free_beyond_m
        half = self.cfg.car.half_width_m
        for along in np.arange(front_at + low, front_at + high + 0.1, 1.0):
            if along > self.route.length:
                return False
            x, y = self.route.point_at(along)
            heading = self.route.heading_at(along)
            for side in np.linspace(-half, half, 5):
                world = (x - side * math.sin(heading), y + side * math.cos(heading))
                spot = self.camera.pixel(*to_vehicle_frame(np.array(world), obs.pose), obs.pitch_rad)
                if spot is None or not mask[int(spot[1]), int(spot[0])]:
                    return False
        return True

    def _outline(self, t: Track, beside: bool) -> np.ndarray:
        """Points on the visible edge of an object.

        The box of a truck in the other lane covers its front and its long side. Its far end is drawn as
        if it were as close as the front, which puts it into our lane. So use only its front.
        """
        points = t.outline()
        if not beside:
            return points
        outer = points[0] if abs(self._on_route(points[0])[1]) > abs(self._on_route(points[-1])[1]) \
            else points[-1]
        if t.last.box[0] <= 2:
            return outer[None]  # cut by the picture: we are passing it, and see mostly its side
        return points[np.linalg.norm(points - outer, axis=1) <= self.cfg.path.oncoming_width_m]

    def _find_lead(self, tracks: list[Track], obs: Observation, sweep: Sweep, mask: np.ndarray
                   ) -> tuple[Lead | None, int | None]:
        """The nearest object that is, or soon will be, where the car is going to drive.

        Two checks, and either is enough: a strip along the route, which reaches far, and the
        space that the car's body will really cover, which is exact but reaches less far.
        """
        cfg, speed, best, best_id = self.cfg, obs.speed_mps, None, None
        turning = sweep.turn_rad > math.radians(cfg.sweep.turn_deg)
        for t in tracks:
            walker, trusted = t.is_walker, t.hits >= cfg.path.min_predict_hits
            remembered = walker and t.missed * self.dt > cfg.tracking.max_missed_s
            velocity = t.velocity
            if walker:
                velocity = velocity * min(1.0, cfg.path.walker_max_mps
                                          / max(float(np.linalg.norm(velocity)), 1e-6))
            if remembered and not turning:
                continue  # beside a straight road, a walker outside the picture is not in our way
            along, _ = self._on_route(t.position)
            heading = self.route.heading_at(min(max(along, 0.0), self.route.length))
            v_along = velocity[0] * math.cos(heading) + velocity[1] * math.sin(heading)
            beside = False
            if not walker and not t.last.in_front:  # the middle of the picture is never "beside"
                ends = [self._on_route(p) for p in t.outline(2)]
                beside = (trusted and v_along < -cfg.path.oncoming_mps) or (
                    (min(side for _, side in ends) < -cfg.path.other_lane_m or t.last.box[0] <= 2)
                    and self._lane_free_beyond(min(a for a, _ in ends), obs, mask))
            outline = self._outline(t, beside)
            free = cfg.car.half_width_m + cfg.path.margin_m
            # Check the whole visible width, not only the centre.
            places = [self._on_route(p) for p in outline]
            blocking = [a for a, side in places if abs(side) < free]
            along, side = min(places, key=lambda p: abs(p[1]))
            if blocking:
                along = min(blocking)
            gap = along - self.position.progress - cfg.car.front_m
            inside = bool(blocking) and gap >= -1.0
            # Only walkers: the box of a passing car shrinks at the picture's edge, which looks
            # like sideways movement.
            if not inside and walker and trusted and gap >= -1.0:
                v_side = -velocity[0] * math.sin(heading) + velocity[1] * math.cos(heading)
                # Until the whole car has passed, not only its front.
                wait = (max(gap, 0.0) + 2 * cfg.car.front_m) / max(speed, 1.0)
                later = side + v_side * min(cfg.path.prediction_s, wait)
                inside = abs(v_side) > 0.4 and (abs(later) < free or side * later < 0)
            touch = None
            for moving in ((False, True) if walker and trusted else (False,)):
                at = first_contact(sweep, outline, velocity if moving else np.zeros(2), speed,
                                   cfg.path.prediction_s, cfg.car.front_m, cfg.car.half_width_m,
                                   cfg.path.margin_m, cfg.sweep.beside_margin_m)
                if at is not None:
                    touch = at if touch is None else min(touch, at)
            if touch is not None:
                gap = min(gap, touch) if inside else touch
                inside = True
            if walker:
                v_along = max(v_along, 0.0)  # too noisy to say that somebody walks towards us
            if t.missed and not (walker and turning):
                inside = t.in_path  # an unseen object cannot enter our path by extrapolation
            t.in_path = inside
            if not inside or gap < -1.0 or gap > cfg.path.range_m:
                continue
            if best is None or gap < best.gap_m:
                best, best_id = Lead(gap, v_along if trusted else 0.0, not remembered), t.id
        return best, best_id

    def _steering_point(self, points: np.ndarray, obs: Observation) -> tuple[np.ndarray, str]:
        """Point to steer to, from the rear axle, and where it came from."""
        cfg, s = self.cfg.lane, self.position.progress
        half = self.control.steering.wheelbase_m / 2
        rear = Pose(*self._to_world(-half, 0.0, obs.pose), obs.pose.yaw_rad)
        look = self.pursuit.lookahead(obs.speed_mps)
        by_route = to_vehicle_frame(self.route.point_at(s - half + look), rear)
        if self.route.junction_between(s - cfg.junction_after_m, s + cfg.junction_before_m):
            self._held = None
            return by_route, JUNCTION
        look = max(look, cfg.min_lookahead_m)
        target = point_at_radius(points + (half, 0.0), look)
        if target is not None:
            self._held = np.array([self._to_world(f, r, obs.pose) for f, r in points])
            self._held_at = s
            return target, LANE
        if self._held is not None and s - self._held_at < cfg.hold_distance_m:
            target = point_at_radius(to_vehicle_frame(self._held, rear), look, 2.0)
            if target is not None:
                return target, HOLD
        return by_route, BACKUP

    def step(self, obs: Observation) -> tuple[Command, Debug]:
        cfg, speed = self.cfg, obs.speed_mps
        s = self.position.update(obs.pose.x, obs.pose.y)
        mask = self.lane_model.predict(obs.image)
        detections = self.object_model.detect(obs.image)
        obstacles, lights, distances = self._locate(detections, obs)
        tracks = self.tracker.update(obstacles)
        steering = self.control.steering
        sweep = predict_sweep(obs.pose, self.route, s, self.pursuit.lookahead(speed),
                              steering.wheelbase_m, math.radians(steering.max_angle_deg), cfg.sweep)
        lead, lead_id = self._find_lead(tracks, obs, sweep, mask)

        points = lane_centre(mask, self.camera, cfg.lane, obs.pitch_rad)
        target, source = self._steering_point(points, obs)
        steer = self.pursuit.steer(float(target[0]), float(target[1]), speed)

        # Also look back, so that the car speeds up only after all of it has left a bend.
        window = np.linspace(s - self.cfg.car.front_m, s + speed * self.control.speed.preview_s, 6)
        cruise = float(np.interp(window, self.route.distance, self.speeds).min())
        cruise = max(cruise, 1.0)  # keep rolling to the end of the route
        if source == HOLD:
            cruise = min(cruise, cfg.lane.hold_speed_mps)
        elif source == BACKUP:
            cruise = min(cruise, cfg.lane.backup_speed_mps)

        entry = self.route.next_junction(s)
        colour = self.light.update(lights, entry, s, speed)
        stop_gap = None if self.light.stop_at is None else self.light.stop_at - s
        if colour in ("red", "yellow") and entry is not None:
            ours = self.light.choose(lights, entry)
            if ours is not None and ours.distance_m < 25:
                # Never drive so close that the light leaves the picture.
                stop_gap = min(stop_gap, ours.distance_m - cfg.light.min_view_m)
        decision = self.machine.step(speed, cruise, lead, colour, stop_gap)
        if decision.full_brake:
            throttle, brake = 0.0, 1.0
            self.pedals.reset()
        else:
            throttle, brake = self.pedals.step(decision.target_mps, speed)
        half = self.control.steering.wheelbase_m / 2
        return Command(steer, throttle, brake), Debug(
            decision, source, s, colour, lead, lead_id, detections, distances, tracks, mask,
            (float(target[0]) - half, float(target[1])), points)


__all__ = ["DrivingAgent", "Observation", "Command", "Debug", "DrivingConfig", "State",
           "load_driving_config"]
