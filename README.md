# Camera-based self-driving in CARLA

A simulated car that drives with **one RGB camera**. It follows a route, keeps its lane, stops at red
lights, and brakes for vehicles and pedestrians. It was trained and tuned in one town and tested on
50 new routes in another.

[![The car drives past simplified Munich landmarks](docs/images/demo.gif)](https://github.com/PrahasHegde/Auto_car/releases/download/v2.0/demo_small.mp4)

**[Watch the demo video](https://github.com/PrahasHegde/Auto_car/releases/download/v2.0/demo_small.mp4)** (54 seconds, Full HD, 38 MB) or see the
[release page](https://github.com/PrahasHegde/Auto_car/releases/tag/v2.0).

*From the demo video, replayed in HD. Green: the lane found by the network. The Munich landmarks are
simplified models, added only for the video.*

| 48 of 50 | 43 of 50 | 4 in 19.6 km | 2 of 148 |
|:---:|:---:|:---:|:---:|
| routes completed | with no collision or red-light violation | collisions | red lights passed |

## What this project shows

- **The complete chain:** dataset with automatic labels, two trained networks, distance from geometry,
  tracking, decisions, control and evaluation. All on a laptop with a 4 GB graphics card.
- **A fair test:** separate towns for training and testing, code frozen before each test, every run
  counted, and ranges that show how uncertain the numbers are.
- **Failures explained:** every failure was examined with the video and the log. One was caused by my own fix,
  and that is reported too.
- **No cheating:** the driving code cannot reach the simulator's hidden data, and a test checks that.

**Built with:** Python, PyTorch, OpenCV, Ultralytics YOLO11, CARLA 0.9.16, pytest.

![The four driving states](docs/images/driving_states.jpg)

*The four states. Thick box: what the car is reacting to.*

## Results

The project was tested twice, each time on 50 routes that the car had never driven. Version 2 fixes
problems found in the first test.

| | Version 1 | Version 2 |
|---|---|---|
| Routes completed | 47 of 50 | 48 of 50 |
| Completed with no collision or red-light violation | 43 of 50 | 43 of 50 |
| Collisions | 4 in 19.0 km | 4 in 19.6 km |
| of these, with a pedestrian | 3 | 1 |
| Red lights passed | 2 of 160 | 2 of 148 |
| Emergency brakes from above 3 m/s | 28 (1.47 per km) | 12 (0.61 per km) |

**Version 2 brakes hard about half as often. It is not measurably safer.** The number of collisions
is the same, and both tests are too small to show a small difference. The routes also differ, so
part of any difference can be luck.

<details>
<summary><b>Version 1 in detail</b>: results by weather, and what went wrong</summary>

50 seeded routes of about 400 m in Town02, with 20 vehicles and 30 pedestrians requested. The code
and settings were frozen before the first run, and every run is counted.

<!-- results:start -->
| | Clear | Rain | Night | All |
|---|---|---|---|---|
| Runs | 17 | 17 | 16 | 50 |
| Distance driven | 6.8 km | 6.4 km | 5.8 km | 19.0 km |
| Routes completed | 17 of 17 | 16 of 17 | 14 of 16 | 47 of 50 |
| Mean route completion | 100.0% | 94.8% | 91.8% | 95.6% |
| Completed with no collision or red-light violation | 16 of 17 | 15 of 17 | 12 of 16 | 43 of 50 |
| Collisions | 1 | 1 | 2 | 4 |
| Collisions per km (95% range) | 0.15 (0.00 to 0.82) | 0.16 (0.00 to 0.87) | 0.34 (0.04 to 1.24) | 0.21 (0.06 to 0.54) |
| Red-light violations / red lights met | 0 / 50 | 1 / 53 | 1 / 57 | 2 / 160 |
| Mean / worst sideways error | 0.09 / 1.05 m | 0.09 / 1.09 m | 0.09 / 1.01 m | 0.09 / 1.09 m |
| Agent speed | 27 FPS | 28 FPS | 29 FPS | 28 FPS |
| Whole loop with CARLA and video | 16 FPS | 15 FPS | 16 FPS | 16 FPS |
<!-- results:end -->

Night means 8 clear and 8 rainy nights. The 95% range shows how uncertain a number is with so few
runs. The ranges overlap, so **this test does not prove that night is harder than day**.

The first runs were made in Windows' Silent power mode at 15 FPS. After a change to Performance mode
the agent ran at 29 FPS. The whole loop, which includes CARLA and saving a video, ran at 16.

![Results by condition](docs/results/evaluation_conditions.png)

![Every run](docs/results/evaluation_runs.png)

All runs are in [evaluation_runs.csv](docs/results/evaluation_runs.csv).

#### What went wrong

![Four of the failures](docs/images/evaluation_failures.jpg)

| Failure | Runs | Cause, from the video and log |
|---|---|---|
| Hit a pedestrian while turning right | 814, 818 | The pedestrian was detected 3 m away (picture A). The code checks a strip around the *planned route*, but the car was 0.6 m off the route and its front corner swung wider |
| Hit a pedestrian after turning left | 822 | The pedestrian was outside the camera's view for the last seconds (C shows the last sight of one). There is no side camera |
| Passed a red light | 829 | The detector reported a clearly red light as green for about 2 seconds (B) |
| Passed a red light | 822 | The car stopped for a pedestrian where it could no longer see the light, and drove on because it remembered green |
| Got stuck | 823, 831, 835 | A bus or fire truck stopped across our lane and never moved (D). The car waited until the 60 s limit. In 823 the truck touched our car while it stood still, which counts as a collision |

The car also **brakes too hard for nothing**. There were 28 emergency brakes from above 3 m/s. In five
of the six that were checked by eye, the reason was a vehicle in the opposite lane.

These were not fixed before reporting, because the score would then no longer come from an unseen
test. Version 2 fixes some of them and was tested on new routes.

</details>

### Version 2 in detail

The changes were made and tuned in Town01, then frozen. The test used seeds 850 to 899 in Town02.

| | Clear | Rain | Night | All |
|---|---|---|---|---|
| Routes completed | 16 of 17 | 16 of 17 | 16 of 16 | 48 of 50 |
| Completed with no collision or red-light violation | 16 of 17 | 13 of 17 | 14 of 16 | 43 of 50 |
| Collisions per km (95% range) | 0.00 (0.00 to 0.56) | 0.45 (0.09 to 1.31) | 0.16 (0.00 to 0.88) | 0.20 (0.06 to 0.52) |
| Red-light violations / red lights met | 0 / 59 | 1 / 43 | 1 / 46 | 2 / 148 |

![Four failures of version 2](docs/images/evaluation_failures_v2.jpg)

| Failure | Run | Cause, from the video and log |
|---|---|---|
| Waited at a green light until time ran out | 859 | **Caused by a version 2 fix.** A new check looks at which lamp is lit. At sunset, the beige house behind the light counted as a yellow lamp (A) |
| Hit a car that crossed from the right | 863 | The car was detected (B), but the planner predicts sideways movement only for pedestrians |
| Hit a pedestrian while turning right | 863 | The pedestrian was seen only briefly, at the edge of the picture |
| Touched a standing bus at 0.4 m/s | 854 | The decision kept switching between "blocked" and "free", and the car crept forward each time (C) |
| Hit a car while turning left | 897 | The other car was never in the picture before the impact |
| Passed a red light | 870 | A turning van slowed the car near a yellow light. It could have stopped, but had already decided to drive on (D) |
| Passed a red light | 890 | The car waited for pedestrians where it could not see the light, then trusted the old green |
| Got stuck | 872 | A bus and a pickup blocked the road ahead |

Three drives were interrupted from outside and started again: seeds 887 and 889 because the laptop ran
out of memory, and 890 because the program running the test was closed. No drive was repeated because
of how the car drove. All runs are in [v2/evaluation_runs.csv](docs/results/v2/evaluation_runs.csv).

### Each part on its own (Town02 pictures)

| Part | Result |
|---|---|
| Lane network (LR-ASPP, MobileNetV3) | 0.935 mean IoU, 0.05 m median lane-centre error at 10 m |
| OpenCV lane method, for comparison | 0.779 mean IoU |
| Object detector (YOLO11n) | 0.838 mAP50, 0.622 mAP50-95 |
| Vehicle, pedestrian | 0.750, 0.721 mAP50 |
| Red, yellow, green light | 0.936, 0.865, 0.920 mAP50 |

## How it works

```mermaid
flowchart LR
    CAM[RGB camera 640x360] --> LANE[Lane network]
    CAM --> OBJ[Object detector]
    LANE --> GEO[Lane centre in metres]
    OBJ --> DIST[Distance and tracking]
    NAV[Route, own position, speed] --> PLAN
    GEO --> PLAN[State machine and target path]
    DIST --> PLAN
    PLAN --> CTRL[Pure Pursuit and PID]
    CTRL --> CAR[Steer, throttle, brake]
    GT[CARLA ground truth] -.-> LABEL[Training labels]
    GT -.-> EVAL[Scoring only]
```

- **Lanes:** a segmentation network marks the car's own lane, which is projected onto the road to
  get steering points in metres.
- **Objects:** YOLO11n finds vehicles, pedestrians and lights. Where a box touches the road gives its
  distance. A tracker remembers objects and estimates their speed.
- **Decisions:** a state machine chooses CRUISE, FOLLOW, STOP or EMERGENCY_BRAKE.
- **Control:** Pure Pursuit steers. A PID controller sets throttle and brake.

### What the car is allowed to know

- **Lanes, objects and light colours come only from the camera** while driving.
- The route, the car's own position and its speed come from the simulator, without error.
- In and near junctions, where lane lines disappear, the car steers by the route.
- **The place to stop at a red light comes from the route**, not from the camera: it is 10 m before
  the route enters the junction. These towns have no painted stop line.
- CARLA's ground truth is used only for training labels and scoring. A test fails if the
  perception, planning or control code imports CARLA.

## Limitations

- **It is not safe.** In 38.6 km over both tests it had 8 collisions, 4 of them with pedestrians.
- **50 runs are a small sample.** For version 2 the true collision rate could be between 0.06 and 0.52 per km.
- **Simulation only.** Both towns share the same style, cars and textures. This shows that the
  system handles new streets, not that it would work on real roads.
- **Not shown to be real-time.** The simulator waits for our code, which hides delays.
- One camera facing forward: no view to the side or behind, and no direct depth. The car trusts
  its green light and does not check for cross traffic.
- Distances assume a flat road. Pedestrians on a raised pavement look about 9% too far away.
- The car's position is perfect here. Real GPS is not.

[future_work.md](READ/future_work.md) lists what I would do about these, in order.

## Run it

Needs Windows, an NVIDIA GPU with 4 GB of memory, 16 GB of RAM,
[CARLA 0.9.16](https://github.com/carla-simulator/carla/releases) unpacked in `C:\CARLA`, and
[uv](https://docs.astral.sh/uv/).

```powershell
uv venv C:\carla_av\venv --python 3.12
$py = "C:\carla_av\venv\Scripts\python.exe"
uv pip install --python $py -r requirements-torch.txt
uv pip install --python $py -r requirements.txt
& $py -m pytest
```

The dataset and trained weights are not in Git. Make them with these steps; recording and
training take several hours:

```powershell
& $py scripts\start_carla.py --offscreen --town Town01
& $py scripts\record_dataset.py --split train --split val
# close CARLA, then:
& $py scripts\start_carla.py --offscreen --town Town02
& $py scripts\record_dataset.py --split test
# close CARLA before training:
& $py scripts\train_lanes.py
& $py scripts\train_objects.py
```

Drive, and repeat the test:

```powershell
& $py scripts\start_carla.py --town Town02
& $py scripts\drive.py --town Town02 --seed 800 --show   # watch one route; q stops it
& $py scripts\evaluate_driving.py                        # all runs that are not in the CSV yet
& $py scripts\report_driving.py --csv docs\results\v2\evaluation_runs.csv
```

Drive past the Munich landmarks. This is only for show and was not part of any test:

```powershell
& $py scripts\start_carla.py --town Town02 --video
& $py scripts\drive.py --town Town02 --munich --seed 625 --show
```

![New Town Hall on Marienplatz, built from CARLA's own models](docs/images/munich_town_hall.jpg)

To repeat the test from the start, first give it a new `name` in `configs\evaluation.yaml`.
The same seed gives the same route and the same settings, but traffic can vary slightly.

## Project layout

| Folder | Contents |
|---|---|
| `src/sim` | CARLA connection, traffic, recording, Munich landmarks |
| `src/perception` | Lanes, objects, distance, tracking |
| `src/planning` | Route, traffic lights, state machine, agent |
| `src/control` | Pure Pursuit, PID |
| `src/evaluation` | Metrics and the overlay |
| `configs`, `scripts`, `tests` | Settings, commands, tests that need no simulator |

More to read, in the [READ](READ) folder:

| File | Contents |
|---|---|
| [developer_guide.md](READ/developer_guide.md) | Every part of the project, and the key ideas explained one by one |
| [future_work.md](READ/future_work.md) | What to do next, and why |
| [CARLA.md](READ/CARLA.md) | CARLA from the beginning, with code examples |
| [demo_script.md](READ/demo_script.md) | What the demo video shows and how to make it |
| [PLAN.md](READ/PLAN.md) | Phases, decisions and how each metric is defined |

## Licence and credits

This project is released under [AGPL-3.0](LICENSE), because it uses
[Ultralytics YOLO11](https://github.com/ultralytics/ultralytics), which has the same licence.
[CARLA](https://carla.org) code is MIT, and its assets are CC-BY: the towns, vehicles and
pedestrians in the pictures and videos were made by the CARLA team. The Munich landmarks are put together
from CARLA's models, with drawn surfaces. PyTorch and torchvision use
BSD-style licences, and OpenCV uses Apache-2.0.
