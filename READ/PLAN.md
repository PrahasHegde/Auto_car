# Project plan: camera-based self-driving in CARLA

Status: plan and decisions D1-D4 approved. **All phases, 0 to 6, version 2 and the demo video are complete.**

## 1. Goal

The car follows a route, keeps its lane, stops at red lights, and brakes for
vehicles and pedestrians. It perceives the world through one RGB camera.
It is trained on Town01 and tested on Town02.

## 2. Environment check (2026-12-26)

| Item | Found | Verdict |
|---|---|---|
| GPU | RTX 3050 Ti Laptop, **4 GB VRAM**, 862 MiB already in use | Tight. The CARLA docs recommend 8 GB or more |
| Driver | 566.07, CUDA 12.7 | OK. Use the PyTorch `cu126` build |
| CPU | Ryzen 7 6800H | OK |
| RAM | 15.2 GB usable, **2.6 GB free** during the check | Close Unreal Editor and Chrome before running CARLA |
| Disk C: | **45.4 GB free** | Enough, but it needs managing (see below) |
| CARLA | **`C:\CARLA` does not exist**, no copy in the user folder | Must be downloaded |
| Python | 3.11 is the default; 3.12.15 is installed through `uv` | OK. Build the environment from 3.12.15 |
| `carla` package | 0.9.16 has a Windows wheel for Python 3.12 on PyPI | OK |
| Git, GitHub CLI, FFmpeg, uv | Installed | OK |
| Project folder | Inside **OneDrive**, which is running | Keep large files elsewhere |
| Ports 2000-2002 and 8000 | Free | OK |

CARLA disk use, read from the index of the official zip: 7.8 GB download, 19.4 GB
unpacked. Both exist at once during unpacking, which leaves about 20 GB free, or
about 27 GB once the zip is deleted. Town01 and Town02 are in the standard
package, so the Additional Maps download is not needed.

### Update after Phase 0 (2026-12-27)

CARLA is installed in `C:\CARLA` and the Python environment is in `C:\carla_av\venv`.
Getting CARLA to run on this laptop needed three settings, which `start_carla.py`
applies from `configs/sim.yaml`:

| Setting | Why |
|---|---|
| Open the wanted town directly | CARLA otherwise starts in Town10HD, which used 7.5 GB of memory and 3.9 GB of VRAM |
| Texture pool of 1,000 MB | CARLA's default of 4,000 MB is as large as this GPU's whole memory |
| DirectX 12 | DirectX 11 lost the GPU as soon as a camera was attached |

Measured with one 640x360 RGB camera on Town01, Low quality, no NPCs: 2.4 GB of VRAM
in use by all programs, 2.1 GB of RAM used by CARLA, about 121 simulation steps per
second over 5,000 steps. About 1.7 GB of VRAM is left for both models.

### Update after Phase 1 (2026-12-27)

- The dataset has 4,800 training and 1,200 validation frames from Town01, and 1,520 test
  frames from Town02. It is stored in `C:\carla_av\data\v1` (about 0.7 GB).
- Plain Town02 crashes CARLA 0.9.16 at Low quality, always at the same place. The launcher
  uses `Town02_Opt`, the same town stored in layers. **All Town02 work, including Phase 6,
  must use it.**
- Yellow lights are rare (204 in training), so expect that class to be the weakest.

### Update after Phase 2 (2026-12-27)

- The neural network is used for driving. On Town02 it scored 0.935 mean IoU, against 0.779
  for OpenCV and 0.766 for a fixed shape that ignores the picture.
- IoU alone is misleading here, so the lane-centre error in metres is reported as well.
- The Town02 lane labels from Phase 1 were wrong: that road is drawn 0.22 m above CARLA's
  map. The labels were fixed and Town02 was recorded again. Town01 was not affected.
- For Phase 5: sharp bends are a weak point, and the network ends the lane 1 to 2 m early at
  some junctions.

### Update after Phase 3 (2026-12-27)

- On Town02, YOLO11n scored 0.838 mAP50 and 0.622 mAP50-95. No red light was reported as green.
- It finds 98% of vehicles and 95% of pedestrians within 10 m, but far fewer beyond 30 m.
- Riders are sometimes labelled as pedestrians, so Phase 5 must brake for **any** object in the
  car's path, whatever its label.
- The repository now has an AGPL-3.0 `LICENSE`, as decided in D3.
- OneDrive grew to 6 GB of memory. Keep it closed while training or driving.

### Update after Phase 4 (2026-12-27)

- Ten of ten routes in Town01 were completed with true route points. The mean sideways error was
  0.04 m and the worst was 0.50 m.
- Routes come from our own seeded generator, so no extra libraries were needed.

### Update after Phase 5 (2026-12-27)

- Final check in Town01, one route per weather: 8 of 8 completed, 3.2 km, no collisions, 17 of 17
  red lights obeyed. The four staged dangers passed. The set before it had one collision with a bus,
  whose causes were fixed.
- If the camera loses the lane for more than 8 m, the car follows the route slowly. This is logged as
  `backup` and must be reported in Phase 6.
- The car waits 10 m before the junction, because the light is out of view closer to it.
- Speed depends on the Windows power mode. Note the mode with every FPS result in Phase 6.
- Phase 6 must use new seeds in Town02, and no setting may change after its first run.

### Update after Phase 6 (2026-12-27)

- 50 runs in Town02: 47 completed, 19.0 km, 4 collisions (0.21 per km), 2 of 160 red lights passed.
- `backup` steering was never used. The simulator never crashed.
- Causes of the failures are in the README. They were not fixed, so the result stays an unseen test.
- Seeds 800-849 in Town02 are now used. A second version needs new seeds and its own results.
- Found while filming the demo (not one of the 50 runs): the car stopped, pulled away on yellow and
  entered the junction on red. Add this to the list for version 2.

### Update after version 2 (2026-12-27)

- 50 new runs in Town02 (seeds 850-899): 48 completed, 19.6 km, 4 collisions, 2 of 148 red lights passed.
- 43 of 50 had no collision or red-light violation, the same as version 1. Hard brakes fell from 28 to 12.
- One failure (859) was caused by a version 2 fix: the lamp check takes a sunlit house for a yellow lamp.
- Causes are in the README and the guide. They were not fixed, so the result stays an unseen test.
- Seeds 850-899 in Town02 and 900-915 in Town01 are now used.

## 3. Decisions (approved)

| # | Decision | Recommendation | Why |
|---|---|---|---|
| D1 | CARLA is missing | Download the official 0.9.16 zip, unpack to `C:\CARLA`, delete the zip | Everything depends on it |
| D2 | Where large files go | *Changed after Phase 6: the trained weights and the demo video are now in this folder, but not in Git.* Code stays here. The virtual environment, datasets, weights and run logs go in `C:\carla_av\` | OneDrive would upload gigabytes and can lock files during training |
| D3 | Object detector | Ultralytics YOLO11n, with this repository released under **AGPL-3.0** | Best tooling. AGPL is fine for a public resume project, but restrictive in closed-source products. The alternative is YOLOX-Nano (Apache-2.0), which takes more work |
| D4 | Where to stop at a red light | The light's **state** comes only from the camera. The **stop position** comes from where the route enters the junction | Your rules allow route waypoints for navigation. The README will state this clearly |

## 4. Architecture

```mermaid
flowchart LR
    CAM[RGB camera 640x360] --> LANE[Lane model]
    CAM --> OBJ[Object detector]
    LANE --> GEO[Lane centre in metres]
    OBJ --> DIST[Distance estimate and tracking]
    NAV[Route, ego pose, speed] --> PLAN
    GEO --> PLAN[State machine and target path]
    DIST --> PLAN
    PLAN --> CTRL[Pure Pursuit and PID]
    CTRL --> CAR[Steer, throttle, brake]
    GT[CARLA ground truth] -.-> LABEL[Training labels]
    GT -.-> EVAL[Evaluation only]
```

**How the honesty rule is enforced in code.** The driving agent receives only an
`Observation` object holding the RGB image, speed, ego pose and route. It never
gets the CARLA `world` object. A test fails if `perception`, `planning` or
`control` imports `carla`. Ground truth is read only by the dataset recorder and
the evaluator.

**Steering source.** Between junctions the car steers from the camera lane. Inside
junctions it steers from route waypoints. If the camera loses the lane elsewhere,
the car briefly holds the last estimate and slows down; it does not silently
switch to the route. The time spent in each mode is logged and reported.

```text
src/sim/          connection, synchronous mode, sensors, spawning, cleanup, recorder
src/perception/   lane baseline, lane model, detector, distance, tracking
src/planning/     route following, traffic-light selection, state machine
src/control/      PID, Pure Pursuit
src/evaluation/   metrics, violations, run logging, plots
configs/          YAML settings
scripts/          commands you run
tests/            pytest, no simulator needed
```

## 5. Phases

Each phase ends with passing tests, commands you can run, a simple explanation, an
updated `developer_guide.md`, a commit, and then a stop until you say "next phase".

### Phase 0: Setup
- Install CARLA and the Python environment; initialise Git with a strict `.gitignore`.
- Connect, spawn a car, save camera frames, and remove all actors on exit,
  including after Ctrl+C or an error.
- Measure CARLA's actual VRAM, RAM and frame rate on this laptop.
- **Done when:** frames are saved, a second run finds no leftover actors, and the
  resource use is recorded.

### Phase 1: Dataset
- Synchronous recording at 20 Hz of simulated time, saving only every Nth frame,
  because neighbouring frames are almost identical.
- Five classes: `vehicle`, `pedestrian`, `light_red`, `light_yellow`, `light_green`.
- Boxes come from the instance-segmentation camera, so they fit only what is
  visible. Objects that are too small or mostly hidden are removed.
- Only traffic lights facing the car are labelled.
- Ego-lane masks come from projecting map lane edges into the image and removing
  occluded pixels.
- Starting target: about 6,000 Town01 frames and 1,500 Town02 frames.
- Town01 is split into training and validation by **recording session**, not by
  random frame, so near-duplicates cannot leak.
- **Done when:** you have reviewed label samples from every weather type and class
  counts are reported.

### Phase 2: Lanes
- Baseline: OpenCV colour and edge filtering, perspective warp, curve fitting.
- Model: torchvision LR-ASPP with a MobileNetV3 backbone.
- Both predict the same ego-lane mask and are scored on the same Town02 frames.
- **Done when:** IoU and FPS are reported for both, split by weather.

### Phase 3: Objects
- Fine-tune YOLO11n with CARLA closed.
- **Done when:** mAP per class is reported on Town02, including weak classes.

### Phase 4: Control
- PID speed control and Pure Pursuit steering, using ground-truth waypoints on Town01.
- **Done when:** plots show cross-track error, heading error and speed error.

### Phase 5: Integration
- Distance from camera geometry, simple tracking, the state machine (CRUISE,
  FOLLOW, STOP, EMERGENCY_BRAKE), and a live debug overlay.
- Distance error is measured against ground truth, grouped by range.
- All tuning happens on Town01.
- **Done when:** the car completes Town01 routes and each state has been seen working.

### Phase 6: Evaluation
- Freeze the code and settings, then do 50 seeded runs on Town02: 17 clear,
  17 rain, 16 night.
- Log route completion, collisions per km, red-light violations and FPS to CSV.
- Failed and timed-out runs are included, never dropped.
- Write the README and the demo-video script.
- **Done when:** one command regenerates every table and plot from the CSV.

### Version 2: fixes and a second test
- Fix causes found in Phase 6, tuned in Town01 only, then freeze the code again.
- 50 new seeded runs (850 to 899) on Town02, reported next to version 1.
- **Status:** done. Hard braking roughly halved. Safety did not measurably improve.

### Munich landmarks and demo video (only for show)
- Simplified New Town Hall, Mariensäule, Fischbrunnen, Frauenkirche, Siegestor, BMW tower and Olympic
  Tower, built from CARLA's own models in Town02. No test uses them.
- A Full HD video with the working scenes, the results of both versions and two failures.
- **Status:** done.

A third version was considered and not started. The ideas are in [future_work.md](future_work.md).

## 6. How the metrics are defined

| Metric | Definition |
|---|---|
| Lane IoU | Overlap divided by union of predicted and true ego-lane pixels |
| mAP50, mAP50-95 | Standard detection average precision, reported per class |
| Route completion | Distance travelled along the route divided by route length |
| Collisions per km | Total collisions divided by total km over all runs. Continuous contact counts once |
| Red-light violation | The front of the car enters the junction while its light is red. The towns have no painted stop line, so the junction entry is the line |
| FPS | Measured processing speed on this laptop, with and without CARLA running |

**FPS and real time.** In synchronous mode the simulator waits for our code. The
car can therefore drive correctly even if processing is slower than 20 FPS. We
will report FPS separately and never claim real-time driving unless it is measured.

## 7. Main risks

| Risk | Response |
|---|---|
| 4 GB VRAM is too small for CARLA plus two models | Measure in Phase 0. Then use half precision, run a model on the CPU, or reduce model input size |
| 16 GB RAM runs out | Few NPCs, close other programs, never train while CARLA runs |
| Traffic lights are only a few pixels wide at distance | Measure detection by distance; raise the camera resolution only if the data supports it |
| The light leaves the camera view at the stop line | Check in Phase 1; adjust camera position or stop earlier |
| Lane lines leave the view on sharp bends | Test bends separately and report the failures |
| Night and rain perform worse | Record them in Town01 and report each condition separately |
| Town02 influences tuning | It is used only for final scores in Phases 2, 3 and 6 |

Town01 and Town02 share vehicle models and textures. Success on Town02 shows the
stack handles a new road layout. It does not show that it would work on real roads.

## 8. Licenses

| Component | License | Note |
|---|---|---|
| CARLA code | MIT | |
| CARLA assets | CC-BY | Credit CARLA in the README and video |
| Unreal Engine 4 (inside CARLA) | Epic's own terms | Not redistributed |
| Ultralytics and YOLO11n weights | AGPL-3.0 | See decision D3 |
| PyTorch, torchvision | BSD-style | Pretrained weights may carry terms from their training data |
| OpenCV | Apache-2.0 | |
| NumPy, pandas | BSD-3-Clause, with other permissive parts in NumPy | |
| PyYAML, pytest | MIT | |
| Matplotlib | PSF-style | |
| Pillow | MIT-CMU | Text in the demo video. Already installed with Matplotlib |
| FFmpeg | GPL build | Separate program, only used to write the demo video |

Any later addition will be listed here before it is used.
