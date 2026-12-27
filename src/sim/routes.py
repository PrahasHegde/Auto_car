"""Make a repeatable random route along CARLA's lanes."""

from __future__ import annotations

import random

import carla
import numpy as np

from src.planning.route import Route


def random_route(world_map: carla.Map, start: carla.Location, length_m: float, spacing_m: float,
                 seed: int) -> Route:
    """Follow the lane from `start`, choosing a random exit at each junction."""
    rng = random.Random(seed)
    waypoint = world_map.get_waypoint(start)
    chosen = [waypoint]
    while len(chosen) * spacing_m < length_m:
        options = waypoint.next(spacing_m)
        if not options:
            break  # the road ends
        # Sort first: CARLA does not promise an order.
        options.sort(key=lambda w: (w.road_id, w.lane_id))
        waypoint = rng.choice(options)
        chosen.append(waypoint)
    points = np.array([(w.transform.location.x, w.transform.location.y) for w in chosen])
    keep = np.concatenate([[True], np.linalg.norm(np.diff(points, axis=0), axis=1) > 0.05])
    return Route(points[keep], np.array([w.is_junction for w in chosen])[keep])
