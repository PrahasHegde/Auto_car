"""Record one labelled session. Ground truth is used here and only here."""

from __future__ import annotations

import json
import logging
import random
from dataclasses import replace
from pathlib import Path

import carla
import cv2
import numpy as np

from src.perception.camera import intrinsics
from src.sim.config import SimConfig
from src.sim.dataset_config import DatasetConfig, LaneConfig, SessionPlan, WeatherConfig
from src.sim.labeling import (
    decode_segmentation, find_objects, lane_mask, light_faces_camera, make_labels,
    projected_box_area,
)
from src.sim.session import CarlaSession
from src.sim.traffic import Traffic

log = logging.getLogger(__name__)
JPEG_QUALITY = 95


def make_weather(cfg: WeatherConfig, rng: random.Random) -> carla.WeatherParameters:
    def vary(value: float, amount: float) -> float:
        return 0.0 if value == 0 else min(100.0, max(0.0, value + rng.uniform(-amount, amount)))

    return carla.WeatherParameters(
        cloudiness=vary(cfg.cloudiness, 10),
        precipitation=vary(cfg.precipitation, 15),
        precipitation_deposits=vary(cfg.deposits, 15),
        wetness=vary(cfg.deposits, 15),
        fog_density=vary(cfg.fog, 5),
        wind_intensity=10.0,
        sun_azimuth_angle=rng.uniform(0, 360),
        sun_altitude_angle=cfg.sun_altitude + rng.uniform(-4, 4),
    )


def _xyz(v: carla.Location | carla.Vector3D) -> tuple[float, float, float]:
    return (v.x, v.y, v.z)


def ego_lane_edges(
    start: carla.Waypoint, cfg: LaneConfig, height_offset_m: float
) -> tuple[np.ndarray, np.ndarray]:
    """Left and right edge points of the current lane, up to the next junction.

    height_offset_m: visible road height minus map height. In Town02 the road is drawn
    0.22 m above the map, which would make the projected lane too narrow.
    """
    left, right = [], []
    options = start.next(cfg.start_m)
    distance = cfg.start_m
    while distance <= cfg.length_m and len(options) == 1 and not options[0].is_junction:
        waypoint = options[0]
        side = np.array(_xyz(waypoint.transform.get_right_vector())) * waypoint.lane_width / 2
        centre = np.array(_xyz(waypoint.transform.location)) + (0.0, 0.0, height_offset_m)
        left.append(centre - side)
        right.append(centre + side)
        options = waypoint.next(cfg.step_m)
        distance += cfg.step_m
    return np.array(left).reshape(-1, 3), np.array(right).reshape(-1, 3)


class SessionRecorder:
    def __init__(self, sim: SimConfig, data: DatasetConfig, plan: SessionPlan) -> None:
        self.data, self.plan = data, plan
        self.rng = random.Random(plan.seed)
        self.sim = replace(sim, world=replace(sim.world, town=plan.town, seed=plan.seed))
        cam = sim.camera
        self.k = intrinsics(cam.width, cam.height, cam.fov_deg)

    def _folder(self, kind: str) -> Path:
        return self.data.root / kind / self.plan.split

    @property
    def meta_path(self) -> Path:
        """Written last, so its existence means that the session is complete."""
        return self._folder("meta") / f"{self.plan.name}.jsonl"

    def _prepare_folders(self) -> None:
        for kind in ("images", "labels", "lane_masks", "meta"):
            self._folder(kind).mkdir(parents=True, exist_ok=True)
            for old in self._folder(kind).glob(f"{self.plan.name}_*"):
                old.unlink()  # remains of an interrupted recording of this session

    def record(self) -> int:
        self._prepare_folders()
        points = 0
        with CarlaSession(self.sim) as session:
            points = len(session.world.get_map().get_spawn_points())
            session.config = replace(
                self.sim, ego=replace(self.sim.ego, spawn_index=self.rng.randrange(points))
            )
            session.world.set_weather(make_weather(self.data.weathers[self.plan.weather], self.rng))
            lights = [a for a in session.world.get_actors() if a.type_id == "traffic.traffic_light"]
            times = [(a, a.get_green_time(), a.get_yellow_time(), a.get_red_time()) for a in lights]
            try:
                for light in lights:
                    light.set_green_time(self.data.traffic.green_s)
                    light.set_yellow_time(self.data.traffic.yellow_s)
                    light.set_red_time(self.data.traffic.red_s)
                session.world.reset_all_traffic_lights()
                with Traffic(session, self.plan.seed) as traffic:
                    rows = self._run(session, traffic, lights)
            finally:
                for light, green, yellow, red in times:
                    light.set_green_time(green)
                    light.set_yellow_time(yellow)
                    light.set_red_time(red)
        self.meta_path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        return len(rows)

    def _run(
        self, session: CarlaSession, traffic: Traffic, lights: list[carla.TrafficLight]
    ) -> list[dict]:
        cfg, sampling = self.data.traffic, self.data.sampling
        ego = session.spawn_ego()
        rgb = session.attach_camera(ego, self.sim.camera)
        seg = session.attach_camera(ego, self.sim.camera, "instance_segmentation")
        offset = cfg.max_ego_lane_offset_m
        traffic.drive(ego, self.rng.uniform(-offset, offset))
        vehicles = traffic.spawn_vehicles(cfg.vehicles, cfg.two_wheeler_share)
        # From here on, cameras must be read on every tick to keep queues empty.
        walkers = traffic.spawn_walkers(cfg.walkers, cfg.crossing_share)
        log.info("%s: %d vehicles, %d walkers", self.plan.name, vehicles, walkers)

        world_map = session.world.get_map()
        light_info = {}
        for light in lights:
            stops = light.get_stop_waypoints()
            boxes = light.get_light_boxes()
            if stops and boxes:
                direction = stops[0].transform.get_forward_vector()
                light_info[light.id] = (light, np.array([boxes[0].location.x, boxes[0].location.y]),
                                        np.array([direction.x, direction.y]))
        actors = {a.id: a for a in session.world.get_actors()
                  if a.type_id.startswith(("vehicle.", "walker."))}

        rows: list[dict] = []
        states: dict[int, str] = {}
        changed_at: dict[int, int] = {}
        last_location: carla.Location | None = None
        last_saved_tick = 0
        for tick in range(sampling.max_ticks_per_frame * self.plan.frames):
            frame = session.tick()
            image, seg_image = rgb.read(frame), seg.read(frame)
            for light_id, (light, _, _) in light_info.items():
                state = str(light.state)
                if states.get(light_id, state) != state:
                    changed_at[light_id] = tick
                states[light_id] = state
            if tick < sampling.warmup_ticks or tick % sampling.every_ticks:
                continue
            location = ego.get_location()
            moved = last_location is None or location.distance(last_location) >= sampling.min_move_m
            still_s = (tick - last_saved_tick) * self.sim.world.fixed_delta_s
            light_changed = any(t > last_saved_tick for t in changed_at.values())
            if not (moved or still_s >= sampling.max_still_s):
                # Standing still: a new light colour in view is still new information.
                if not (light_changed and self._light_visible(seg_image, light_info)):
                    continue
            row = self._label(world_map, ego, seg.actor, seg_image, light_info, states,
                              changed_at, actors, tick)
            if row is None:
                continue
            stem = f"{self.plan.name}_{len(rows):04d}"
            self._save(stem, image, row)
            rows.append({"stem": stem, "frame": frame, "town": self.plan.town,
                         "weather": self.plan.weather, "seed": self.plan.seed, **row["meta"]})
            last_location, last_saved_tick = location, tick
            if len(rows) == self.plan.frames:
                return rows
        raise RuntimeError(f"{self.plan.name}: only {len(rows)} of {self.plan.frames} frames; "
                           "the car probably got stuck")

    @staticmethod
    def _light_visible(seg_image: np.ndarray, light_info: dict) -> bool:
        tags, ids = decode_segmentation(seg_image)
        return bool(np.isin(ids[tags == 7], list(light_info)).any())

    def _label(self, world_map, ego, camera, seg_image, light_info, states, changed_at, actors,
               tick) -> dict | None:
        """Labels for one frame, or None if a visible light has only just changed."""
        rules = self.data.rules
        pose = camera.get_transform()
        world_to_sensor = np.array(pose.get_inverse_matrix())
        camera_xy = np.array([pose.location.x, pose.location.y])
        tags, ids = decode_segmentation(seg_image)
        height, width = tags.shape
        objects = find_objects(tags, ids)

        facing: dict[int, str] = {}
        areas: dict[int, float] = {}
        distances: dict[int, float] = {}
        for obj in objects:
            if obj.kind == "light" and obj.object_id in light_info:
                light, light_xy, travel = light_info[obj.object_id]
                distances[obj.object_id] = float(np.linalg.norm(light_xy - camera_xy))
                if not light_faces_camera(camera_xy, light_xy, travel,
                                          self.data.max_light_angle_deg):
                    continue
                if tick - changed_at.get(obj.object_id, -10**9) < (
                        self.data.sampling.light_settle_ticks):
                    return None
                facing[obj.object_id] = states[obj.object_id]
                corners = light.get_light_boxes()[0].get_world_vertices(carla.Transform())
            elif obj.kind != "light" and obj.object_id in actors and obj.object_id != ego.id:
                actor = actors[obj.object_id]
                actor_pose = actor.get_transform()
                distances[obj.object_id] = actor_pose.location.distance(pose.location)
                corners = actor.bounding_box.get_world_vertices(actor_pose)
            else:
                continue
            area = projected_box_area(np.array([_xyz(c) for c in corners]), world_to_sensor,
                                      self.k, width, height)
            if area is not None:
                areas[obj.object_id] = area
        labels, dropped = make_labels(objects, facing, areas, rules, ego.id,
                                      (width, height))

        waypoint = world_map.get_waypoint(ego.get_location())
        # The car stands on the visible road, so its height is the true road height.
        height_offset_m = ego.get_location().z - waypoint.transform.location.z
        left, right = ego_lane_edges(waypoint, self.data.lane, height_offset_m)
        mask = lane_mask(left, right, world_to_sensor, self.k, tags)
        lane_ok = not waypoint.is_junction and int((mask > 0).sum()) >= self.data.lane.min_pixels
        return {
            "labels": labels,
            "mask": mask,
            "meta": {
                "in_junction": waypoint.is_junction,
                "lane_valid": lane_ok,
                "dropped": dropped,
                # Same order as the lines in the label file. None: parked car of the town.
                "distances_m": [round(distances[label.object_id], 1)
                                if label.object_id in distances else None for label in labels],
            },
        }

    def _save(self, stem: str, image: np.ndarray, row: dict) -> None:
        height, width = image.shape[:2]
        image_path = self._folder("images") / f"{stem}.jpg"
        mask_path = self._folder("lane_masks") / f"{stem}.png"
        if not cv2.imwrite(str(image_path), image, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY]):
            raise OSError(f"could not write {image_path}")
        if not cv2.imwrite(str(mask_path), row["mask"]):
            raise OSError(f"could not write {mask_path}")
        text = "".join(label.yolo_line(width, height) + "\n" for label in row["labels"])
        (self._folder("labels") / f"{stem}.txt").write_text(text, encoding="utf-8")
