"""Demo video, step 2: replay the recorded drives and film them with sharp cameras.

No network runs here. The car's own pictures were 640x360; these cameras only film the same
movement again, in full HD, from the car's camera position and from behind the car.
"""

from __future__ import annotations

import argparse
import math
import pickle
import random
import shutil
import subprocess
from contextlib import nullcontext
from pathlib import Path

from _bootstrap import DEFAULT_CONFIG, ROOT

import carla
import numpy as np

from src.sim.config import load_config
from src.sim.dataset_config import load_dataset_config
from src.sim.landmarks import munich_town, munich_weather
from src.sim.recorder import make_weather
from src.sim.recording import without_actors
from src.sim.session import Camera, CarlaSession

SIZE = (1920, 1080)
RATE = 20


def video_writer(path: Path) -> subprocess.Popen:
    return subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
         "-s", f"{SIZE[0]}x{SIZE[1]}", "-r", str(RATE), "-i", "-", "-c:v", "libx264",
         "-preset", "veryfast", "-crf", "14", "-pix_fmt", "yuv420p", str(path)],
        stdin=subprocess.PIPE)


def film(session: CarlaSession, folder: Path, name: str, first: int, last: int, views: list[str],
         warmup: int, part: str) -> None:
    """Replay frames first to last of one scene and save one video for each view."""
    saved = pickle.loads((folder / f"{name}.pkl").read_bytes())
    frames, meta = saved["frames"], saved["meta"]
    last = min(last, len(frames) - 1)
    if part != name:  # the edit step needs what the car saw, under the name of the part
        shutil.copyfile(folder / f"{name}.pkl", folder / f"{part}.pkl")
    weather = load_dataset_config(ROOT / "configs" / "dataset.yaml").weathers[meta["weather"]]
    world, client = session.world, session.client
    munich, log = meta.get("munich", False), folder / f"{name}.log"
    if munich:
        warmup += 30  # the replay already runs while the landmarks are being built
    start = max(first - warmup, 0)
    client.set_replayer_ignore_spectator(True)
    if munich:  # with the parts of the landmarks in it, CARLA would not bring back the vehicles
        whole, log = log, folder / f"{name}_film.log"
        log.write_bytes(without_actors(whole.read_bytes(), "static.prop.mesh")[0])
    before = world.get_snapshot().frame
    client.replay_file(str(log), start / RATE, 0.0, 0)
    for _ in range(3):
        session.tick()
    world.set_weather(munich_weather() if munich
                      else make_weather(weather, random.Random(meta["seed"] or 1)))
    with munich_town(session) if munich else nullcontext():
        film_frames(session, folder, part, frames, before - start, last, views)


def film_frames(session: CarlaSession, folder: Path, name: str, frames: list[dict], shift: int,
                last: int, views: list[str]) -> None:
    """`shift` is the simulator's step number minus the number of the saved frame."""
    world, client = session.world, session.client
    ego = next(a for a in world.get_actors().filter("vehicle.*")
               if a.attributes.get("role_name") == "hero")
    sim = session.config.camera
    # Behind and above the car, looking slightly down.
    poses = {"front": carla.Transform(carla.Location(x=sim.x, z=sim.z)),
             "chase": carla.Transform(carla.Location(x=-6.5, z=3.0), carla.Rotation(pitch=-10))}
    blueprint = world.get_blueprint_library().find("sensor.camera.rgb")
    for key, value in {"image_size_x": SIZE[0], "image_size_y": SIZE[1], "fov": sim.fov_deg,
                       "motion_blur_intensity": 0.0, "lens_flare_intensity": 0.0}.items():
        blueprint.set_attribute(key, str(value))
    cameras = {v: Camera(session.try_spawn(blueprint, poses[v], attach_to=ego), 60.0) for v in views}
    writers = {v: video_writer(folder / f"{name}_{v}.mp4") for v in views}
    track = np.array([(f["x"], f["y"]) for f in frames])
    index, offsets, kept, shifts = 0, [], [], []
    try:
        while index < last:
            number = session.tick()
            images = {v: c.read(number) for v, c in cameras.items()}
            here = ego.get_transform().location
            # Which saved frame is this? The step number tells. The replay can be a few steps off, so
            # take the frame with the nearest position, and while the car stands still, the expected one.
            expected = min(number - shift, len(frames) - 1)
            low = max(expected - 6, 0)
            gap = np.hypot(*(track[low:expected + 7] - (here.x, here.y)).T)
            near = np.flatnonzero(gap < gap.min() + 0.02) + low
            index = int(near[np.abs(near - expected).argmin()])
            shifts.append(index - expected)
            offsets.append(math.hypot(*(track[min(index, len(track) - 1)] - (here.x, here.y))))
            kept.append(index)
            for view, image in images.items():
                writers[view].stdin.write(image.tobytes())
    finally:
        client.stop_replayer(False)
        for writer in writers.values():
            writer.stdin.close()
            writer.wait()
    (folder / f"{name}_index.pkl").write_bytes(pickle.dumps(kept))
    print(f"{name}: {len(kept)} pictures, frames {kept[0]} to {kept[-1]}, "
          f"worst position difference {max(offsets):.2f} m, median {np.median(offsets):.3f} m, "
          f"steps off {min(shifts)} to {max(shifts)}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("scene")
    parser.add_argument("first", type=float, help="start, in seconds of the drive")
    parser.add_argument("last", type=float, help="end, in seconds of the drive")
    parser.add_argument("--views", nargs="+", choices=("front", "chase"), default=["front", "chase"])
    parser.add_argument("--save-as", help="name of the filmed part (default: the scene)")
    parser.add_argument("--warmup", type=int, default=20, help="frames to settle before filming")
    parser.add_argument("--folder", type=Path, default=Path(r"C:\carla_av\runs\demo"))
    args = parser.parse_args()
    from dataclasses import replace
    sim = load_config(DEFAULT_CONFIG)
    sim = replace(sim, world=replace(sim.world, town="Town02"))
    with CarlaSession(sim) as session:
        film(session, args.folder, args.scene, round(args.first * RATE), round(args.last * RATE),
             args.views, args.warmup, args.save_as or args.scene)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
