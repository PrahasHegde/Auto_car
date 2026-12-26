"""List vehicles, walkers and sensors on the server, and its sync setting."""

from __future__ import annotations

from _bootstrap import DEFAULT_CONFIG

import carla

from src.sim.config import load_config


def main() -> int:
    cfg = load_config(DEFAULT_CONFIG).server
    client = carla.Client(cfg.host, cfg.port)
    client.set_timeout(10.0)
    world = client.get_world()
    synchronous = world.get_settings().synchronous_mode
    if not synchronous:
        world.wait_for_tick(10.0)  # refresh the actor list
    actors = [a for a in world.get_actors()
              if a.type_id.startswith(("vehicle.", "walker.", "sensor."))]
    print(f"synchronous_mode={synchronous} leftover_actors={len(actors)}")
    for actor in actors:
        print(f"  {actor.id} {actor.type_id}")
    return 1 if actors or synchronous else 0


if __name__ == "__main__":
    raise SystemExit(main())
