# Project rules

Camera-based self-driving stack in CARLA, built as a resume project. Act as a
senior autonomous-driving engineer and mentor. See `READ/PLAN.md` for phases, open
decisions and metric definitions.

**Current state: plan and decisions D1-D4 approved. All phases (0 to 6) and version 2
of the driving code are complete and tested, and so are the Munich landmarks and the demo video.
The user declined a version 3; ideas are in `READ/future_work.md`. Only start new work when the user asks.**

## Environment
- Windows 11, Ryzen 7 6800H, 16 GB RAM, RTX 3050 Ti Laptop with 4 GB VRAM.
- Packaged CARLA 0.9.16 in `C:\CARLA`, run with `-quality-level=Low`.
- Always start CARLA with `scripts/start_carla.py`. It opens the right town and limits
  texture memory through CARLA's user `Engine.ini`. A plain start loads Town10HD and can
  use up all memory. CARLA ignores a map name on the command line.
- `--video` (start_carla) and `--munich` (drive) are only for show. Never use them for a test.
- A recording that holds the landmark parts replays without vehicles. `demo_render.py` handles this.
- Use DirectX 12. DirectX 11 crashes when a camera is attached.
- To change town, restart CARLA with `--town` and set `world.town` to match. Never call
  `load_world`; it can crash the server at Low quality.
- Plain Town02 crashes at Low quality. The launcher opens `Town02_Opt` instead (`map_files`
  in `configs/sim.yaml`).
- An actor's position reads as (0, 0, 0) until the first tick after spawning.
- In Town02 the visible road is 0.22 m above the map height (0 in Town01). Use the height of
  the car, not of the waypoint, when projecting map points into the picture.
- Lane weights: `weights/lane_lraspp.pt`. Report lane-centre error as well as IoU.
- Object weights: `weights/objects_yolo11n.pt`. Riders are sometimes labelled as
  pedestrians: brake for anything in the path, whatever its label.
- OneDrive can use 6 GB of memory. Ask the user to keep it closed while training or driving.
- Run only one simulator script at a time. `TrafficLight.freeze` freezes every light in the town.
- Seeds 500-707 in Town01 were used in Phase 5. Phase 6 used 800-849 in Town02.
  Version 2 used 900-915 in Town01 and 850-899 in Town02 (tag `v2-tested`).
  Never overwrite `docs/results/evaluation_runs.csv` or `docs/results/v2/`; a new version needs new
  seeds and its own `name` in `configs/evaluation.yaml`.
- Keep Chrome closed during long simulator runs: low memory interrupted the version 2 test.
- Dataset: `C:\carla_av\data\v1`. Check it with `scripts/check_dataset.py`. For lanes, use
  only frames whose metadata says `lane_valid`.
- Python 3.12 virtual environment: `C:\carla_av\venv\Scripts\python.exe`
  (the system default is 3.11). `carla==0.9.16`, PyTorch `cu126` build, OpenCV.
- Never build CARLA or Unreal from source.
- The repository is inside OneDrive. The trained weights (`weights/`) and demo video (`video/`)
  are here but not in Git. The environment, datasets and runs go in
  `C:\carla_av\`.

## Honest results
- When driving, lanes, objects and traffic-light states come only from the RGB camera.
- CARLA ground truth is only for training labels and evaluation.
- Route waypoints, ego pose and speed are allowed for navigation. Use route
  waypoints through junctions, where lane lines disappear.
- `src/perception`, `src/planning` and `src/control` must not import `carla`.
- Train and tune on Town01. Test on Town02. Never mix them.
- Never invent metrics. Report only what the code measured, including failures.

## Engineering
- Structure: `src/{sim,perception,planning,control,evaluation}`, `configs/`,
  `scripts/`, `tests/`.
- YAML configs, type hints, logging, pytest for all non-simulator logic.
- Start with a 640x360 camera, 20 Hz simulation and few NPCs.
- Always destroy spawned actors and restore the world settings on exit, including
  on errors and Ctrl+C.
- Never train while CARLA is running.
- Commit after each working step. Keep datasets, weights and CARLA out of Git.
- State the license of each model or library added, and record it in `READ/PLAN.md`.

## Way of working
- Keep Markdown files in `READ/`, except `README.md` and this file.
- One phase at a time.
- At the end of a phase: run the tests, give the exact commands for the user to
  check it, explain the key ideas simply, update `READ/developer_guide.md`, then STOP
  until the user says "next phase".
- If something fails, find the root cause. Do not fake or skip it.
- `READ/developer_guide.md` must explain the project and its concepts in detail to
  someone reading only that file. Keep its status table accurate, and never
  describe planned work as finished.
