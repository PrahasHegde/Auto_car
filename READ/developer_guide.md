# Developer guide

This guide explains what the project does, how the parts fit together, and the
ideas behind each part. You do not need to have used CARLA before. Basic Python and
school-level trigonometry are enough.

## Status

This guide grows with the project. Sections 1 to 10 cover the **design and concepts**.
Section 11 walks through the code and the measured results. **Section 12 explains the key
ideas one by one**; read it before you present the project.

| Phase | Topic | Status |
|---|---|---|
| 0 | Setup | Done |
| 1 | Dataset | Done |
| 2 | Lanes | Done |
| 3 | Objects | Done |
| 4 | Control | Done |
| 5 | Integration | Done |
| 6 | Evaluation | Done |
| - | Version 2: fixes and a second test | Done |
| - | Munich landmarks and demo video, only for show | Done |

Numbers in worked examples below are calculations for teaching. They are not results.

## 1. The project in one page

A simulated car drives a route through a town. Every 0.05 seconds of simulated time
it repeats one loop:

1. **Sense:** take a picture with the front camera.
2. **Perceive:** find the lane, vehicles, pedestrians and traffic lights.
3. **Estimate:** work out how far away those things are.
4. **Decide:** cruise, follow, stop, or brake hard.
5. **Act:** set the steering, throttle and brake.

```mermaid
flowchart LR
    A[Camera image] --> B[Lane model]
    A --> C[Object detector]
    B --> D[Lane centre in metres]
    C --> E[Object distances]
    R[Route, position, speed] --> F
    D --> F[Decision]
    E --> F
    F --> G[Steer, throttle, brake]
    G --> H[Car moves]
    H --> A
```

This is called a **modular** stack, because each step is a separate part. The
alternative is an **end-to-end** network that turns an image directly into
steering. A modular stack is easier to debug: when the car misses a red light, you
can check whether the detector missed it, the distance was wrong, or the decision
was wrong.

### What the car may know

| Information | While driving | For labels and scoring |
|---|---|---|
| RGB camera image | Yes | Yes |
| Own position and speed | Yes | Yes |
| Planned route | Yes | Yes |
| True positions of other cars and people | **No** | Yes |
| True traffic-light state | **No** | Yes |
| True lane position | **No** | Yes |

The simulator knows everything perfectly, which is called **ground truth**. A car
that drove with ground truth would look impressive but prove nothing about
perception. The driving code will therefore receive only the allowed data, and a
test will check that it cannot reach the simulator directly.

Real cars get their position from GPS, motion sensors and maps. We take it from the
simulator without error, which makes navigation easier than in reality.

## 2. CARLA basics

CARLA is an open-source driving simulator built on Unreal Engine 4. It runs as a
**server** that simulates and draws the world. Our Python program is a **client**
that connects over the network, by default on port 2000.

| Term | Meaning |
|---|---|
| World | The loaded town and everything in it |
| Actor | Anything spawned: a car, a person, a camera |
| Blueprint | The template used to spawn an actor |
| Ego vehicle | The car we control |
| NPC | Other cars and pedestrians |
| Traffic Manager | The CARLA component that drives NPC cars |
| Waypoint | A point on a lane, with position and direction |
| Tick | One simulation step |

### Synchronous mode

By default the simulator runs freely and does not wait for our code. If our code is
slow, the car keeps moving while we are still processing an old image.

In **synchronous mode** the server advances only when we call `world.tick()`. With a
fixed step of 0.05 s, that gives 20 steps per simulated second (20 Hz). Every image
matches a known moment, and labels line up with images.

There is a cost to remember. Because the simulator waits, slow processing never
causes a late reaction. Good driving in this mode does not prove that the system is
fast enough for real time, so FPS is measured separately.

### Cleaning up

Actors stay in the server after a Python script ends. If a script crashes in
synchronous mode, the server also keeps waiting for a tick that never comes and
looks frozen. All scripts must therefore remove their actors and restore the
original settings, even after an error.

### Coordinates

CARLA uses metres, with x forward, y right and z up. Camera images use x right,
y down and z forward. To move a point from the car's axes to the camera's axes:

```text
camera_x = y        camera_y = -z        camera_z = x
```

Mixing up these two systems is one of the most common bugs in this kind of project.

## 3. Camera geometry

### From the world to the image

The **pinhole camera model** describes where a 3D point appears in an image:

```text
u = fx * X / Z + cx
v = fy * Y / Z + cy
```

`X`, `Y`, `Z` are the point in camera axes, `u`, `v` are the pixel column and row,
`(cx, cy)` is the image centre, and `fx`, `fy` are focal lengths in pixels. Dividing
by `Z` is why distant things look small.

The focal length comes from the image width and horizontal field of view (FOV):

```text
fx = width / (2 * tan(FOV / 2))
```

For a 640-pixel image with a 90 degree FOV, `fx = 640 / (2 * 1) = 320` pixels.

### From the image back to metres

One image does not contain depth directly. We recover it with an assumption: **the
road is flat and objects stand on it**. For a level camera at height `h`, a road
point at image row `v` is at distance:

```text
Z = fy * h / (v - cy)
```

For example, take a camera 1.6 m high with `fy = 320`. If the bottom of a car's box
is 25.6 pixels below the image centre, the car is `320 * 1.6 / 25.6 = 20 m` away.

The error grows quickly with distance. With the same camera, a mistake of one pixel
changes the result by about 0.8 m at 20 m, but by about 3.4 m at 40 m. Slopes and
the car's nose dipping under braking add more error.

Applying this idea to the whole road gives **inverse perspective mapping**, or a
bird's-eye view. In that view, lane lines that seemed to meet at the horizon become
roughly parallel, and we can measure in metres.

## 4. The dataset

A neural network learns from examples. Each example is an image plus the correct
answer, called a **label**. Drawing labels by hand takes a long time, but in CARLA
we can generate them automatically.

### Object labels

Alongside the RGB camera we place an **instance segmentation** camera at the same
position. It gives each pixel an object class and an object identity. The smallest
rectangle around one object's pixels is its box.

This also handles **occlusion**, where one object hides another. A pedestrian behind
a wall has no visible pixels and gets no label. Labelling hidden objects would teach
the model to imagine things. The extra camera is used only to make labels, never for
driving.

Each object becomes one line in YOLO format, with positions as fractions of the
image size:

```text
class x_center y_center width height
```

The five classes are vehicle, pedestrian, and red, yellow and green light. Each light
state is its own class, so the detector gives the state directly. We label only
lights that face the car, since the back of a light says nothing about our lane.

### Lane masks

A **mask** is an image that marks which pixels belong to something. Our mask marks
the lane the car is in. We take the lane edges from CARLA's map, project them into
the image, and remove pixels covered by other objects.

### Splitting the data fairly

| Split | Town | Purpose |
|---|---|---|
| Training | Town01 | The model learns from it |
| Validation | Town01, separate recordings | We choose settings with it |
| Test | Town02 | Final score only |

Two mistakes would make results look better than they are:

- **Leakage:** neighbouring video frames are nearly identical. If they were split at
  random, the model would be tested on images it has almost seen. We split by
  recording session instead.
- **Tuning on the test set:** if we keep changing settings until Town02 looks good,
  Town02 is no longer a fair test.

We vary weather and time of day in training so that rain and darkness are not
completely new to the model. This difference between training and test conditions is
called **domain shift**.

## 5. Finding the lane

### Classical method: OpenCV

1. Keep pixels that look like lane paint, using colour and brightness.
2. Find edges, where brightness changes sharply.
3. Warp the road into a bird's-eye view.
4. Fit a curve to the left and right lines.
5. Fill the space between them.

This needs no training and is easy to understand. It relies on hand-chosen
thresholds, so shadows, wet reflections and night can break it.

### Learned method: segmentation

**Semantic segmentation** predicts a class for every pixel. Here the answer is "ego
lane" or "not ego lane". The planned model is LR-ASPP with a MobileNetV3 backbone:

- The **backbone** turns the image into useful features. MobileNet is designed to
  need little computation.
- The **head** turns those features into a mask.
- The backbone starts from weights trained on many ordinary images. Reusing them is
  called **transfer learning**, and it means we need less data.

### Comparing them with IoU

**Intersection over Union** measures how well two regions match:

```text
IoU = overlapping area / combined area
```

If the prediction has 100 pixels, the truth has 100, and 80 overlap, the combined
area is 120 and IoU is 0.67. A perfect match is 1. Plain accuracy would mislead us,
because most pixels are not lane, and a model that finds no lane at all could still
score highly.

### From mask to steering target

The centre of the mask is converted to metres using the flat-road geometry. The
result is a line ahead of the car, which the steering controller follows.

## 6. Finding objects

**Object detection** predicts a box, a class and a confidence for each object. YOLO
("You Only Look Once") does this in a single pass through the network, which makes it
fast. The nano size is the smallest version and suits a 4 GB GPU. **Fine-tuning**
means starting from a model trained on real photos and continuing with our images.

| Term | Meaning |
|---|---|
| Confidence | How sure the model is about a detection |
| Non-maximum suppression | Removes duplicate boxes on one object |
| Precision | Of the detections made, how many are correct |
| Recall | Of the real objects, how many are found |
| AP | Precision summarised over all recall levels, for one class |
| mAP | The average of AP over all classes |
| mAP50 | A box counts as correct if its IoU is at least 0.5 |
| mAP50-95 | The average over IoU limits from 0.5 to 0.95, so it is stricter |

There is a trade-off. A low confidence limit finds more objects but causes false
alarms and sudden braking. A high limit misses real objects. For pedestrians, a miss
is usually worse than a false alarm.

We report every class separately because an average can hide a serious weakness. Small
objects are the hardest: with `fx = 320`, an object 1 m tall at 30 m is only about
11 pixels high.

### Which light applies to us

Several lights may be visible at a junction. The planner has to pick the one for our
lane from its position and size in the image. Only the camera decides its colour. The
stopping position comes from where the planned route enters the junction.

### Tracking

A detector may miss an object for one frame. **Tracking** links detections across
frames, so one miss does not make the car accelerate. It also shows how the distance
to an object changes over time, which gives its relative speed.

## 7. Deciding what to do

A **finite state machine** is always in exactly one state, with clear rules for
moving between states.

| State | When | Action |
|---|---|---|
| CRUISE | Path is clear | Drive at the target speed |
| FOLLOW | Slower vehicle ahead in our path | Keep a safe gap |
| STOP | Red light ahead | Slow smoothly and wait |
| EMERGENCY_BRAKE | Collision is close | Full brake |

EMERGENCY_BRAKE has the highest priority.

### Useful quantities

**Stopping distance** has two parts, the distance covered while reacting and the
distance covered while braking:

```text
distance = speed * reaction_time + speed^2 / (2 * deceleration)
```

At 30 km/h (8.33 m/s), with 0.2 s reaction time and 4 m/s^2 of braking, that is
`1.7 + 8.7 = 10.4 m`. Braking distance grows with the square of speed, so doubling
the speed makes it four times longer.

**Time to collision** is distance divided by closing speed. A car 10 m ahead with a
closing speed of 5 m/s gives 2 s. This is a better danger signal than distance alone.

**Time gap** is the usual rule for following: stay a fixed number of seconds behind,
so the gap grows with speed.

### Avoiding flicker

If the car switched state at exactly one threshold, small measurement errors would
make it jump back and forth. **Hysteresis** uses different limits for entering and
leaving a state. We also require several frames in a row before accepting a change,
except for emergencies, where waiting would be dangerous.

## 8. Controlling the car

### Speed: PID

A PID controller looks at the error, which is target speed minus actual speed:

```text
output = Kp * error + Ki * sum_of_error + Kd * change_of_error
```

- **P** reacts to the present error. Too much causes oscillation.
- **I** removes small errors that remain over time, such as on a hill.
- **D** reacts to how quickly the error changes and damps the response.

A positive output becomes throttle and a negative one becomes brake. When the car
waits at a red light, the I part could keep growing and cause a surge on green. This
is called **integral windup**, and we prevent it by limiting or resetting that term.

### Steering: Pure Pursuit

Imagine looking at a point on the path some distance ahead and steering along the
circular arc that reaches it:

```text
steering_angle = atan(2 * L * sin(alpha) / Ld)
```

`L` is the distance between front and rear axles, `Ld` is the distance to the target
point, and `alpha` is the angle from the car's heading to that point. With `L = 2.9 m`,
`Ld = 8 m` and `alpha = 10 degrees`, the steering angle is about 7.2 degrees.

A short look-ahead distance follows the path closely but can wobble. A long one is
smooth but cuts corners. The look-ahead distance usually increases with speed.

### Why control is tested with perfect waypoints first

If camera lanes and a new controller were tested together, a wobbling car could be
the fault of either one. With perfect waypoints, any remaining error belongs to the
controller. We measure:

- **Cross-track error:** sideways distance from the path.
- **Heading error:** difference between the car's direction and the path's direction.
- **Speed error:** target speed minus actual speed.

### Junctions

Lane lines disappear inside junctions, so there the car follows route waypoints. On
normal roads it steers from the camera lane. We log how often each source is used, so
that the results show how much driving really relied on vision.

## 9. Evaluation

One good demo does not show that a system works. We froze the code and ran 50 routes
on Town02 in clear weather, rain and night. The results are in section 11, Phase 6.

Each run has a **seed**, a number that fixes the random choices such as route and
traffic. The same seed gives the same setup, though physics and pedestrians may still
vary slightly.

| Metric | What it tells us |
|---|---|
| Route completion | How far the car got |
| Collisions per km | How safe it was, adjusted for distance |
| Red-light violations | Whether it obeyed signals |
| FPS | Whether it could run in real time |

These have to be read together. A car that never moves has no collisions, but its
route completion is zero. Fifty runs is also a small sample: zero violations would
mean none were observed, not that they cannot happen.

## 10. Known limits of the design

- One camera has no direct depth, and the flat-road assumption fails on slopes.
- Position comes from the simulator without error.
- Synchronous mode hides delays caused by slow processing.
- Town01 and Town02 look alike, so the test mainly covers new road layouts.
- Nothing here shows that the system would work on real roads.

## 11. What is built so far

### Phase 0: Setup

**Purpose:** start the simulator reliably, put a car in it, get camera images, and
always leave the simulator clean.

| File | Job |
|---|---|
| `configs/sim.yaml` | All settings: town, step size, camera, graphics |
| `src/sim/config.py` | Loads the settings and rejects misspelled or invalid ones |
| `src/sim/session.py` | Connects, spawns, steps the world, cleans up |
| `src/sim/sync.py` | Matches each image to its simulation step |
| `src/sim/images.py` | Converts CARLA's raw bytes to an OpenCV image |
| `src/sim/engine_ini.py` | Edits CARLA's engine settings file |
| `scripts/check_env.py` | Checks Python, GPU, memory and CARLA |
| `scripts/start_carla.py` | Starts CARLA and waits until it is ready |
| `scripts/capture_frames.py` | Drives forward, saves images, measures speed |
| `scripts/check_leftovers.py` | Shows anything left on the server |

Run these from the project folder:

```powershell
$py = "C:\carla_av\venv\Scripts\python.exe"
& $py scripts\check_env.py
& $py scripts\start_carla.py
& $py scripts\capture_frames.py
& $py scripts\check_leftovers.py
& $py -m pytest
```

Images and a `stats.json` file go to `C:\carla_av\runs\phase0_<date>_<time>`. Close the
CARLA window when you are finished.

**How one step works.** `session.tick()` advances the world by 0.05 s and returns a frame
number. The camera sends its image from another thread, so the image may arrive a moment
later. `wait_for_frame` waits for the image with exactly that number. Without this check,
the car could react to an old image, and labels in Phase 1 could describe the wrong moment.

**How cleanup works.** `CarlaSession` is used in a `with` block. Python runs its exit code
after a normal finish, an error, or Ctrl+C. It removes the camera, then the car, and turns
synchronous mode off. If a script is killed outright, no exit code can run, so the next
session repairs the server before it starts.

**How the honesty rule is checked.** `tests/test_no_simulator_access.py` reads the
driving packages' source code and fails if any of them imports CARLA or our simulator code.

#### Measured on this laptop

One 640x360 RGB camera, Town01, Low quality, no NPCs, 5,000 steps:

| Quantity | Result |
|---|---|
| Simulation steps per second | 120.9 |
| GPU memory in use, all programs | 2,356 of 4,096 MiB |
| CARLA system memory | 2,126 MiB |

This is the simulator and camera alone. It is not the speed of the driving system, which
will be lower once the models are running.

#### Debugging story: why CARLA would not run at first

This is a good example of finding a root cause instead of guessing.

1. **Symptom:** CARLA used up all the memory, even with other programs closed.
2. **Measurement:** recording CARLA's own memory showed it was the cause.
3. **Cause:** CARLA was opening Town10HD, its heaviest town. It ignored the town name given
   on the command line. Its texture limit was also as large as the whole GPU memory.
4. **Fix:** set the start town and a smaller limit in CARLA's user settings file.
   Its memory fell from 7.5 GB to 3.6 GB before any camera was added.
5. **A second problem:** DirectX 11, tried along the way, lost the GPU as soon as a camera
   was attached. The same test passed with DirectX 12.

The lesson is to change one thing at a time and measure. DirectX 12 looked guilty at first
only because it had been tested on the heavy town.

#### Something to remember for Phase 1

A car is visible in the test images even though no traffic was spawned, so it appears to
be part of the town itself. Labels based only on CARLA's list of vehicles would miss it,
which would teach the detector to ignore a visible car. Labels made from the segmentation
image should include it. We will check this in Phase 1.

### Phase 1: Dataset

**Purpose:** create thousands of labelled images without drawing a single label by hand.

| File | Job |
|---|---|
| `configs/dataset.yaml` | Sizes, weather types, traffic, and the rules for keeping a label |
| `src/perception/camera.py` | Pinhole geometry: 3D points to pixels |
| `src/sim/labeling.py` | Turns segmentation images into boxes and lane masks |
| `src/sim/traffic.py` | Spawns cars, bikes and pedestrians |
| `src/sim/recorder.py` | Drives one session and saves its frames and labels |
| `src/sim/dataset_config.py` | Reads the settings and plans the sessions |
| `scripts/record_dataset.py` | Records everything, and continues after an interruption |
| `scripts/check_dataset.py` | Checks files, counts classes, draws samples |

```powershell
& $py scripts\check_dataset.py     # needs no simulator
```

To record again from nothing, delete `C:\carla_av\data\v1` first, then:

```powershell
& $py scripts\start_carla.py --offscreen --town Town01
& $py scripts\record_dataset.py --split train --split val
# stop CARLA (it has no window; end CarlaUE4-Win64-Shipping in Task Manager), then:
& $py scripts\start_carla.py --offscreen --town Town02
& $py scripts\record_dataset.py --split test
```

#### What is in the dataset

| Split | Town | Frames | Usable lanes | Vehicle | Pedestrian | Red | Yellow | Green |
|---|---|---|---|---|---|---|---|---|
| Train | Town01 | 4,800 | 3,897 | 3,566 | 4,389 | 1,133 | 204 | 528 |
| Validation | Town01 | 1,200 | 906 | 918 | 1,110 | 346 | 44 | 144 |
| Test | Town02 | 1,520 | 1,211 | 2,386 | 2,727 | 382 | 67 | 232 |

The last five columns count labelled objects. Every split has the same number of frames
from each of eight conditions: clear day, clear sunset, cloudy day, wet day, rainy day,
rainy sunset, clear night and rainy night.

```text
C:\carla_av\data\v1\
  images\<split>\      camera pictures
  labels\<split>\      one line per object, YOLO format
  lane_masks\<split>\  white where the car's own lane is
  meta\<split>\        one file per session: weather, junction flag, object distances
  samples\             pictures with the labels drawn on top
```

Example labels from the unseen town on a rainy night. Blue is a vehicle, pink is a
pedestrian, and teal is the lane:

![Labels on a rainy night in Town02](../docs/images/labels_test_rain_night.jpg)

#### How a label is made

1. The normal camera and an instance-segmentation camera take a picture from the same
   place at the same step.
2. In the segmentation image, the red channel says **what** a pixel is and the other two
   say **which** object it belongs to.
3. We draw the tightest box around each object's pixels.
4. A bike and its rider have the same object number, so they get one vehicle box.
5. For traffic lights, the object number tells us which light it is, and CARLA tells us its
   colour.

#### Which objects are left out, and why

| Rule | Reason |
|---|---|
| Shorter than 10 pixels (7 for lights) | Too small to recognise. A 1.7 m person is 10 pixels tall at about 54 m |
| Visible pixels under 15% of the object's full projected box | Mostly hidden |
| Lights facing other roads | They do not apply to us |
| Lights cut off by the picture edge | The lit lamp may be outside the picture |
| Frames just after a light changes | The picture and the state might not match |

Fully hidden objects have no visible pixels, so they never get a label.

These rules have a cost. A distant car that is visible but too small counts as background,
so a detector that finds it will be marked wrong in Phase 3.

#### How the lane mask is made

CARLA's map gives the centre and width of the lane. We take points along both edges up to
45 m ahead, project them into the picture, and fill the area between them. Pixels that are
not road, such as a car in front, are removed. The mask stops at a junction. Frames inside
or right at a junction are marked `lane_valid: false` and are not used for lanes.

#### How we know that the labels are right

- We looked at samples from different weather types and both towns.
- The checker compares every traffic-light label with the picture itself: red lamps are on
  top and green ones at the bottom. For lights at least 15 pixels tall, 2,082 agreed, 0
  disagreed, and 400 were not clear enough to judge.
- It compares the left edge of the lane label with the yellow paint in the picture. The
  typical difference is under 5 cm in every split. This check was added in Phase 2, after it
  exposed a mistake (see the Phase 2 debugging story).
- It also checks that no file is missing and that no frame is in the wrong town's split.

#### Known limits of the dataset

- Yellow lights are rare, even though we made CARLA's yellow phase longer.
- Training and validation use different recordings but the same streets, so validation
  scores will look better than test scores.
- At Low quality the daytime sky turns black when it is very cloudy.
- Parked cars that belong to the town have no known distance, so only the size rule is
  applied to them.

#### Debugging story: the crash in Town02

CARLA kept crashing while recording Town02. The useful step was replaying the same seeded
session: it stopped at frame 48 every time. A repeatable failure can be tested, so we
changed one thing at a time:

| Change | Result |
|---|---|
| Show the window instead of hiding it | Still stops at frame 48 |
| Larger texture limit | Still stops at frame 48 |
| Distance fields turned off | Still stops at frame 48 |
| Epic quality instead of Low | Works, but slower |
| `Town02_Opt` map, Low quality | Works, and faster |

The fault is inside CARLA, and others have reported similar crashes at Low quality. We did
not fix CARLA; we found a stable way around it.

A second lesson came from a mistake. Some frames had no lane label, and it looked as if
bridges were being missed, so the recording was stopped. Checking showed that all of those
frames were at junctions, where having no label is correct. Test an idea before acting on it.

### Phase 2: Lanes

**Purpose:** find the car's own lane in the picture, and measure which method does it best.

| File | Job |
|---|---|
| `configs/lanes.yaml` | Settings for both methods and for training |
| `src/perception/lane_classical.py` | OpenCV method |
| `src/perception/lane_model.py` | Neural network, and a detector that runs it |
| `src/perception/lane_data.py` | Loads training data and simulates camera movement |
| `src/evaluation/lanes.py` | IoU and lane-centre error |
| `scripts/train_lanes.py` | Trains the network (about 11 minutes on this laptop) |
| `scripts/evaluate_lanes.py` | Compares the methods and draws the chart |

```powershell
& $py scripts\evaluate_lanes.py --split test   # needs no simulator
& $py scripts\train_lanes.py                   # optional; replaces the trained weights
```

#### Results on Town02, a town the network never saw

1,211 frames:

| Method | Mean IoU | Centre error, median | Centre error, 95th percentile | No lane at 10 m |
|---|---|---|---|---|
| **Neural network** | **0.935** | **0.05 m** | **0.59 m** | 7.2% |
| OpenCV | 0.779 | 0.08 m | 2.69 m | 0.3% |
| Fixed shape | 0.766 | 0.19 m | 2.88 m | 0% |

On Town01 validation the network scored 0.981. That is higher because it learned from the
same streets, so 0.935 is the number to quote.

| Speed, one picture at a time | FPS |
|---|---|
| Neural network on the GPU | 76 |
| Neural network on the CPU | 24 |
| OpenCV on the CPU | 221 |

Speed was measured with CARLA closed. It will be lower when both share the GPU.

![Scores by weather](../docs/results/lanes_test.png)

In the examples below, teal is correct, red is wrongly marked as lane, and pink is missed.
The top row is the network and the bottom row is OpenCV:

![Example lanes in Town02](../docs/images/lanes_examples.jpg)

#### Why there is a "fixed shape" method

It ignores the picture and always gives the average lane. It still gets 0.766, because roads
are mostly straight and CARLA's autopilot stays in the middle. Without this reference, 0.779
for OpenCV would sound good. **Always compare with something trivial.**

It also shows why IoU is not enough. We therefore measure the **lane-centre error**: how many
metres the middle of the predicted lane is from the true middle, 10 m ahead. That is what the
steering will use.

#### How the OpenCV method works

1. Warp the road into a top-down view.
2. Look for yellow paint on the left. The Lab colour space separates colour from brightness,
   so this also works at night.
3. Look for the thin dark line of the kerb on the right.
4. Shift both by half a lane so that they vote for one centre curve.
5. Pick the curve with **RANSAC**: draw many curves through random points and keep the one
   that most points agree with. Stray points are ignored.

It knows nothing about cars or junctions, so it paints the lane over them. That costs it some
IoU. Its larger problem is that it sometimes locks onto the wrong line.

#### How the network was trained

- LR-ASPP with a MobileNetV3 backbone: 3.2 million parameters, a small network.
- The backbone started from weights trained on ImageNet photos.
- **Loss:** cross-entropy judges each pixel, and Dice judges the overlap of the whole shape.
- **Augmentation:** we changed brightness and colour, and simulated the car being up to 1 m
  off-centre and turned by up to 10 degrees. Every recorded frame has the car neatly in its
  lane, but a real controller drifts, and the network must recognise the lane then too.
- We did not mirror the pictures, because the centre line is always on our left.
- The version with the best Town01 validation score was kept.

In a test with simulated off-centre views of Town02, the network kept its 0.935 IoU, while the
fixed shape fell to 0.665. These views are computed from normal pictures, so the real test
comes in Phase 5.

#### What still goes wrong

- **Sharp bends:** in the worst frame (IoU 0.31) it found only the nearest part of a bend.
- **Junctions:** in the 7.2% of frames with no lane at 10 m, it ended the lane 1 to 2 m before
  the label did. The lane was still found at 5 m in all of those frames.
- **Night** scores lowest, at 0.914 on clear nights.

#### Debugging story: wrong labels in the test town

The first Town02 score was only 0.816. It would have been easy to say that the network does
not generalise. Instead we looked at the errors: the network reached the painted line, and the
label stopped short of it.

1. **Check without the network:** the yellow paint was 0.28 m outside the label in Town02, but
   only 0.03 m in Town01. So the labels were wrong.
2. **Find the cause:** the labels were 3.53 m wide, but the map says lanes are 4.0 m. A road
   drawn 0.2 m higher than the map would explain this, since `4.0 * 1.6 / 1.8 = 3.56`.
3. **Prove it:** CARLA's visible road in Town02 is exactly 0.22 m above its map. In Town01 the
   difference is zero.
4. **Fix it:** use the road height under the car. Record Town02 again.
5. **Prevent it:** the dataset checker now compares labels with the paint.

Changing test labels after seeing a score is risky, because it can become a way to improve
results unfairly. It was justified here because the proof did not depend on the network, and
the network was not changed between the two tests.

### Phase 3: Objects

**Purpose:** find vehicles, pedestrians and traffic lights, including the colour of the light.

| File | Job |
|---|---|
| `configs/objects.yaml` | Settings for the model and for training |
| `src/perception/object_detector.py` | Runs the trained YOLO11n on one picture |
| `src/evaluation/objects.py` | Box overlap, and matching found boxes to true ones |
| `scripts/train_objects.py` | Trains the detector. `--resume` continues an interrupted run |
| `scripts/evaluate_objects.py` | mAP, recall by distance and weather, light colours, speed |

```powershell
& $py scripts\evaluate_objects.py --split test   # needs no simulator
& $py scripts\train_objects.py                   # optional, 1.5 to 2.5 hours; replaces the weights
```

#### Results on Town02, a town the detector never saw

1,520 frames. Recall and precision are at the confidence limit used for driving, 0.25:

| Class | mAP50 | mAP50-95 | Recall | Precision | Objects |
|---|---|---|---|---|---|
| Vehicle | 0.750 | 0.590 | 0.674 | 0.891 | 2,386 |
| Pedestrian | 0.721 | 0.472 | 0.625 | 0.810 | 2,727 |
| Red light | 0.936 | 0.716 | 0.895 | 0.947 | 382 |
| Yellow light | 0.865 | 0.597 | 0.776 | 0.946 | 67 |
| Green light | 0.920 | 0.736 | 0.892 | 0.963 | 232 |
| **All** | **0.838** | **0.622** | | | |

On Town01 validation, mAP50 was 0.909. As with lanes, the Town02 number is the honest one.

**Recall** is the share of real objects that were found. **Precision** is the share of
detections that were real. **mAP50** combines both over all confidence limits and accepts a
box that overlaps the true one by at least half. **mAP50-95** also demands tighter boxes.

#### Distance matters more than the average

![Objects found at each distance](../docs/results/objects_recall_test.png)

Within 10 m the detector found 98% of vehicles, 95% of pedestrians and every traffic light.
Beyond 30 m it misses many, because they are only a few pixels tall. In town the car needs the
near ones most. The average hides this, so always ask *which* objects were missed.

#### Light colours

Of 382 red lights, 342 were reported red, 40 were not found, and **none was reported green**.
One yellow light was reported green and one green light was reported red, both about 30 m away.

| Speed, one picture at a time | FPS |
|---|---|
| GPU | 61 |
| CPU | 26 |

Measured with CARLA closed.

#### How it was trained

- We **fine-tuned** YOLO11n. It has 2.6 million parameters and already knew everyday photos, so
  it only had to adapt to CARLA and to our five classes.
- Pictures are enlarged to 960 pixels, which helps with small objects.
- Training ran for 40 epochs on Town01. The last epoch was the best, so more epochs might help
  slightly.
- **Mosaic** joins four pictures into one, so that the network sees more variety.
- The hue is changed only slightly, because hue is what separates a red light from a green one.

#### What still goes wrong

![Close objects that were missed](../docs/images/objects_failures.jpg)

Red boxes are missed objects closer than 15 m, and green boxes are detections.

- **Riders:** a cyclist or motorcyclist is sometimes labelled "pedestrian". The person is seen,
  but the label is wrong. So the driving code must brake for anything in its path, whatever the
  label.
- **Partly hidden people**, behind another person or a pole.
- **Dark clothes at night.** Rainy night was the weakest weather, with 58% of objects found.
- **Objects cut off by the edge of the picture.**
- Very small objects have no label. If the detector finds one, it counts as a mistake, so the
  real precision may be a little higher.

#### Debugging story: training kept running out of memory

Training was stopped five times by a guard that watches the memory. There were two causes:

1. Ultralytics loads pictures in helper processes, and on Windows each one reserves more than
   2 GB. It also starts twice as many for validation. We now load validation pictures in the
   main process. One training helper was as fast as two.
2. OneDrive slowly grew to 6 GB. After it was closed, training had enough room.

Training resumed from epoch 16, so finished epochs were not lost. **Lesson:** measure which
program uses the memory before changing the model.

### Phase 4: Control

**Purpose:** steer along a route and hold the right speed. This phase uses true route points, no
camera and no traffic, so any error belongs to the controllers.

| File | Job |
|---|---|
| `configs/control.yaml` | Speeds, look-ahead distance and PID gains |
| `src/planning/route.py` | The route, the car's progress along it, the errors, and the speed plan |
| `src/control/pure_pursuit.py` | Steering |
| `src/control/speed.py` | PID for throttle and brake |
| `src/sim/routes.py` | Makes a repeatable random route from a seed |
| `scripts/run_control.py` | Drives the routes, then writes the numbers and the plot |

```powershell
& $py scripts\start_carla.py --town Town01
& $py scripts\run_control.py          # about one minute
```

#### Results

Ten random routes in Town01, 6 km in total. **All ten were completed.** These routes were not
used for tuning:

| Error | Mean | 95th percentile | Worst |
|---|---|---|---|
| Sideways, everywhere | 0.04 m | 0.23 m | 0.50 m |
| Sideways, in junctions | 0.13 m | 0.37 m | 0.49 m |
| Heading | 1.3 degrees | 8.7 degrees | 20.1 degrees |
| Speed | 0.16 m/s | 0.58 m/s | 1.50 m/s |

A lane is 4 m wide and the car about 2 m, so 0.5 m still keeps it inside its lane on a
straight road.

![Tracking errors on one route](../docs/results/control.png)

On straight roads the error is almost zero. It grows in turns, where the car runs slightly wide.
Some heading error in a turn is normal: only the rear axle points along the path, and we measure
at the middle of the car. The speed error is the difference from a target that rises gradually.
The largest one is at the start, before the car begins to roll.

#### How a route is made and followed

- Start in a lane and keep stepping 1 m forward. At each junction, pick an exit using a random
  generator with a fixed **seed**, so that the same seed always gives the same route.
- To find the car on the route, search only near its last position. Otherwise the car could jump
  to another part of the route where the road crosses itself.

#### The speed plan

In a bend, sideways acceleration is `speed^2 * curvature`. We limit it to 2 m/s^2, which gives a
top speed for every bend. Then we go through the route **backwards** and lower the speeds before
each bend, so that the car can brake in time. The same step makes it stop at the end.

#### What tuning changed

- **Running wide:** CARLA applies less of the steering command at higher speed, for example 90% at
  20 km/h. We read this curve from the car and ask for more steering to make up for it. A shorter
  minimum look-ahead, 3 m instead of 4 m, helped too.
- **Late braking:** the P gain went from 0.35 to 0.6, and the car now reads the speed plan 0.6 s
  ahead.
- An even shorter look-ahead or higher gain scored a little better here. We did not use them,
  because camera lanes are noisy and a very short look-ahead makes a car twitch.

### Phase 5: Integration

**Purpose:** connect everything. One camera picture goes in; steering, throttle and brake come out.

| File | Job |
|---|---|
| `configs/driving.yaml` | Every distance, limit and margin used while driving |
| `src/perception/distance.py` | Picture row to metres |
| `src/perception/lane_path.py` | Lane mask to centre points in metres |
| `src/perception/tracking.py` | Follows objects over time and estimates their speed |
| `src/planning/lights.py` | Picks the light for our lane and remembers its colour |
| `src/planning/behavior.py` | The state machine |
| `src/planning/agent.py` | The agent, which joins all the parts |
| `src/sim/drive.py` | Runs the agent in CARLA and scores it |
| `src/evaluation/overlay.py` | The live debug picture |
| `scripts/drive.py` | Drives random routes with traffic |
| `scripts/run_scenarios.py` | Stages four dangerous moments |

```powershell
& $py scripts\start_carla.py --town Town01
& $py scripts\drive.py --routes 1 --seed 700 --show          # watch it live; q stops it
& $py scripts\run_scenarios.py --video                       # staged dangers
```

![The four states](../docs/images/driving_states.jpg)

The green area is the lane that the network found, and the dot is the point the car steers to.
The thick box is the object that the car is reacting to.

#### Results in Town01

Eight random routes that were not used for tuning, one in each weather, with 30 cars and 50
pedestrians requested:

| Measure | Result |
|---|---|
| Routes completed | 8 of 8 |
| Distance | 3.2 km |
| Collisions | 0 |
| Red lights obeyed | 17 of 17 |
| Sideways distance from the route | 0.05 m on average, 0.97 m at worst |
| Steering source while moving | 80% camera lane, 20% route (in and near junctions) |

Eight routes are too few to say how often the car crashes. **In the eight routes before these, it
hit a bus.** The story is below. Town01 is also the training town. Phase 6 measures the real result
in Town02 over many more routes.

The four staged tests all passed:

| Staged moment | What the car did |
|---|---|
| The car ahead stops at once | Stopped about 4 m behind it |
| A pedestrian walks out 25 m ahead | Slowed and stopped, 3.2 m away at the closest while moving |
| A pedestrian runs out 14 m ahead | Emergency brake, 2.1 m away at the closest while moving |
| Red light, then green | Waited 10 m before the junction, then drove on |

#### How good are the distances?

Median error, in the eight routes:

| True distance | Vehicles | Pedestrians |
|---|---|---|
| 0-10 m | 0.3 m | 0.5 m |
| 10-20 m | 0.4 m | 1.2 m |
| 20-30 m | 0.7 m | 2.0 m |
| 30-45 m | 1.1 m | 3.2 m |

- The box of a car ends at its tyres, which touch the road about 0.7 m inside the bumper. We
  subtract that.
- Pedestrians look too far away. Most of them stand on the pavement, which is higher than the road,
  and our formula assumes that everything stands on the road. This error should be much smaller
  for a pedestrian who is on the road.

#### Speed

Both networks and the planning together ran at about 33 pictures per second with CARLA open. Later
it was about 18, while Windows was in its "Silent" power mode, which is the likely cause. The
simulator needs 20 for real time, and the whole loop with CARLA ran at 9 to 17. CARLA waits for our
code, so driving is not affected, but **we do not claim real-time driving**.

#### Decisions worth explaining

- **The agent cannot cheat.** It only receives an `Observation`: picture, position, pitch and speed.
  A test fails if the driving code imports CARLA.
- **Stopping 10 m early.** In these towns the light stands at the near side of the junction. In our
  check, a car 4.5 m before the junction could not see any of the 36 red lights. So the car waits
  where the light is still in the picture.
- **Which light is ours?** All lights are about 1.25 m tall, so the height of the box gives the
  distance. The light must then stand near the junction entry and to the right of our lane.
- **Red is remembered** until another colour is seen. Forgetting it would be dangerous.
- **A walker's path is predicted** for the time that the whole car needs to pass, not only its front.
- **If the camera loses the lane**, the car uses the last lane that it saw and slows down. After 8 m
  it uses the route and slows further. This is logged as `backup`, and it did not happen in the
  eight routes.

#### Debugging story: the bus

A bus stood across a junction while our car turned. The car braked late, stopped just before it,
and then drove into it at about 8 km/h. There were two causes:

1. Every object was treated as at most 2.4 m wide around its centre. The centre of the bus was
   outside our path, but its rear was not. **Fix:** check the whole visible width.
2. Close up, the bus filled the picture and the detector no longer recognised it. After 0.6 s the
   car forgot it. **Fix:** remember a large object right in front for 4 s.

Each cause now has its own test.

#### More lessons

- **The near miss that looked like a pass.** In the first staged test, the car passed 25 cm from a
  pedestrian without reacting. The test only checked for collisions, so it said "passed". It now
  also demands 1 m of space. A weak test is worse than none, because it gives false confidence.
- **Drifting in bends.** With one lane edge outside the picture, the centre is measured from the
  other edge. We measured straight sideways instead of at right angles to the edge. Correcting it
  reduced the drift in one bend from 0.97 m to 0.61 m.
- **Braking for passing cars.** When a passing car leaves the picture, its box is cut off and seems
  to move into our lane. Most of these false alarms are fixed. One remained in the eight routes, for
  a truck.

#### Known weak points

- The car can still be almost 1 m off the route in sharp bends.
- A false emergency brake could surprise a driver behind us.
- An object that the detector misses is not seen at all. There is no second sensor.
- The car does not check for cross traffic. It trusts its green light.

### Phase 6: Evaluation

**Purpose:** measure how well the finished car drives in a town that it has never seen.

| File | Job |
|---|---|
| `configs/evaluation.yaml` | Town, seeds, weathers, traffic |
| `src/evaluation/campaign.py` | Plans the runs, makes the CSV lines and the totals |
| `scripts/evaluate_driving.py` | Does all runs. It continues after an interruption |
| `scripts/report_driving.py` | Makes every table and plot from the CSV |
| `docs/results/evaluation_runs.csv` | One line for each run |

```powershell
& $py scripts\report_driving.py       # needs no simulator
```

#### How the test was kept fair

- **Frozen code.** The settings were committed before the first run. The script refuses to continue
  if the driving code has changed since then.
- **Rehearsal elsewhere.** The script was first tried in Town01, so Town02 stayed unseen.
- **Every run counts.** A run is only repeated if the simulator itself crashes. That never happened.
- **Each run is its own process**, so one crash cannot damage the next run.
- **Weathers are mixed in time**, so that a laptop that slows down affects all of them equally.

#### Results

| Measure | Result |
|---|---|
| Routes completed | 47 of 50 |
| Completed with no collision or red-light violation | 43 of 50 |
| Distance | 19.0 km |
| Collisions | 4: three pedestrians, one fire truck |
| Collisions per km | 0.21 (95% range 0.06 to 0.54) |
| Red lights passed | 2 of 160 |
| Sideways distance from the route | 0.09 m on average, 1.09 m at worst |
| Agent speed | 15 FPS in Silent mode, 29 FPS in Performance mode |

![Every run](../docs/results/evaluation_runs.png)

Town01 gave 8 of 8 routes without a collision. Town02 shows why one good demo proves little.

#### What a 95% range means

We saw 4 collisions in 19 km, which is 0.21 per km. With other luck it could have been 2 or 7. The
**range** gives the true rates that fit what we saw. Collisions are rare events, so we use the
**Poisson** distribution, and the **Wilson** method for shares such as 43 of 50. The method assumes
that collisions are independent, which is only roughly true.

By weather, 16 of 17 clear, 15 of 17 rainy and 12 of 16 night runs had no problem. It is tempting to
say that night is worse, but the ranges overlap so much that this could be luck.

#### Why it failed

![Four of the failures](../docs/images/evaluation_failures.jpg)

1. **Checking the plan instead of the car (814, 818).** To see if something is in the way, the code
   looks 1.4 m to each side of the *route*. In a right turn the car was 0.6 m left of the route and
   still pointed outwards, so its front corner was outside that strip. The pedestrian was seen, but
   judged to be safely beside us. *Possible fix:* check the area that the real car body will cover.
2. **One camera cannot see sideways (822).** While the car turned left, a pedestrian left the picture
   and was forgotten after 0.6 s. *Possible fix:* a wider or second camera, and a longer memory for
   pedestrians near a turn.
3. **Red reported as green (829).** The light filled a large part of the picture from 3 m away, at
   night in rain. In the Phase 3 test the detector never did this in 382 red lights. A rare mistake
   can be missing from a test and still happen while driving. *Possible fix:* more training pictures
   of close lights, and a rule that yellow cannot turn into green.
4. **Trusting an old green (822).** The car stopped for a pedestrian after it had passed the last
   place where the light was visible. When it drove on, the light had changed. *Possible fix:*
   forget green after a few seconds without seeing it. That must be done carefully, because the car
   could then wait forever.
5. **Blocked by large vehicles (823, 831, 835).** A bus or fire truck stopped across our lane and did
   not move again. We did not find out what held it. Our car cannot reverse or go around, so both
   waited.
6. **Braking for nothing.** There were 28 emergency brakes from above 3 m/s. Five of the six that we
   looked at were for vehicles in the opposite lane. Wide vehicles close to the centre line touch
   the edge of our strip. This is the other side of problem 1: a wider strip would make it worse.

Fixing these now and quoting the same 50 runs would be cheating, because we have seen the answers.
A second version must be tuned in Town01 and tested with new seeds, and reported next to this one.
That is what the next part describes.

### Version 2: fixing the failures

**Purpose:** fix the problems of version 1, then measure honestly whether it helped.

#### What was changed

| Problem in version 1 | Change | Where |
|---|---|---|
| Checked the route, not the car (814, 818) | **Body sweep:** simulate where the car's body will be over the next 14 m and check that area | `src/planning/sweep.py` |
| Forgot pedestrians beside the camera (822) | Remember a pedestrian who left at the picture's edge for 7 s | `src/perception/tracking.py` |
| Red called green (829) | **Second opinion:** look at which lamp is lit, by colour and height. The more careful answer wins | `src/perception/lamp.py` |
| Red called green, second guard | After yellow comes red, so green within 8 s of yellow is not believed | `src/planning/lights.py` |
| Pulled away at yellow (demo) | "Too late to stop" counts only while the car is rolling | `src/planning/behavior.py` |
| Braked for vehicles in the other lane | A vehicle stands beside us if we can see our own lane free beyond it | `src/planning/agent.py` |

`tests/test_version2.py` has a test for each cause. Two staged turns, `walker_turn` and
`walker_blind` in `scripts/run_scenarios.py`, recreate the pedestrian collisions. The closest gap grew
from 0.91 to 3.88 m and from 0.98 to 2.08 m.

#### Result

| Measure | Version 1 | Version 2 |
|---|---|---|
| Routes completed | 47 of 50 | 48 of 50 |
| No collision or red-light violation | 43 of 50 | 43 of 50 |
| Collisions | 4 (3 pedestrians, 1 vehicle) | 4 (1 pedestrian, 3 vehicles) |
| Red lights passed | 2 of 160 | 2 of 148 |
| Emergency brakes from above 3 m/s | 28 in 19.0 km | 12 in 19.6 km |

The drop in hard braking is probably real: if both versions braked equally often, a difference this
large would appear in only about 1 of 80 such comparisons. **Safety did not measurably improve.** Four
collisions against four tells us nothing about which version is better.

In Town01, version 2 had finished 14 of 14 routes without a collision. This is the same lesson as in
Phase 6: a good result where you tuned the system says little about a new place.

#### Why version 2 failed

![Four failures of version 2](../docs/images/evaluation_failures_v2.jpg)

1. **A fix that caused a failure (859).** The lamp check counts coloured pixels inside the light's box.
   The box also contains some background. At sunset, a beige house has the same hue as a yellow lamp and
   covered more pixels than the green lamp. "The more careful answer wins" then made the car wait at
   green until time ran out. The check had been right on all 1,526 lights in the Town01 pictures, but
   those did not include this background. *Possible fix:* compare only the three lamp positions, and
   ignore areas that do not change.
2. **Vehicles are not predicted sideways (863).** The planner asks where a pedestrian will be, but takes
   a vehicle as it is now. A car crossing from the right was seen from 17 m and ignored until it was in
   our lane. Version 1 had the same gap. Prediction was left out because the box of a passing car shrinks
   at the picture's edge, which looks like sideways movement. *Possible fix:* predict vehicles only while
   their whole box is visible.
3. **Flickering decision (854).** Beside a standing bus the answer changed between "blocked" and "free".
   Each "free" moved the car a little, until it touched the bus at 0.4 m/s. *Possible fix:* require
   "free" for a second before moving, as is already done in other places (see hysteresis in section 7).
4. **"Too late to stop" was never checked again (870).** The decision was correct at 16 km/h. Then a
   turning van slowed the car to 9 km/h, and stopping had become easy. *Possible fix:* decide again when
   the speed drops.
5. **Trusting an old green (890).** The car waited 10 s for pedestrians where the light was out of
   view, then drove on. This is the same cause as 822 in version 1. Version 2 forgets a light only after
   40 s, because forgetting sooner could make the car wait forever. One forward camera cannot solve this
   well; a second camera or a wider view could.
6. **Not in the picture (863 pedestrian, 897).** A pedestrian was seen for a moment at the edge, and a car
   not at all before the impact. This is the limit of one forward camera.
7. **Blocked road (872).** The car cannot reverse or overtake.

#### Interrupted runs

Seeds 887 and 889 were interrupted when the laptop ran out of memory, and seed 890 when the program
that ran the test was closed. They were started again from the beginning. This was not a choice based on
how the car drove. The `attempts` column shows this only for 887, because the test script itself was
restarted for the other two.

### Munich landmarks and the demo video

**Purpose:** a better looking demo. The landmarks are **only for show**. No test used them. The
driving code is exactly the version that was tested.

| File | Job |
|---|---|
| `src/sim/landmarks.py` | Which parts stand where, and how they are placed and painted |
| `src/sim/facades.py` | Draws the pictures of walls, windows and roofs |
| `src/sim/recording.py` | Removes the landmark parts from a copy of a recording |
| `scripts/demo_drive.py` | Step 1: drives the scenes and records them |
| `scripts/demo_render.py` | Step 2: replays them in front of Full HD cameras |
| `scripts/demo_edit.py`, `configs/demo.json` | Step 3: adds texts and joins the shots |

```powershell
& $py scripts\start_carla.py --town Town02 --video
& $py scripts\drive.py --town Town02 --munich --seed 625 --show     # drive there live; q stops it
```

![New Town Hall on Marienplatz, with the Frauenkirche behind it](../docs/images/munich_town_hall.jpg)

![BMW tower, Siegestor and Olympic Tower](../docs/images/munich_landmarks.jpg)

| Landmark | Position in Town02 (x, y) |
|---|---|
| New Town Hall, Mariensäule, Fischbrunnen (Marienplatz) | -44, 190 |
| Frauenkirche, behind the square | -125, 226 |
| Siegestor | 209, 238 |
| BMW four-cylinder tower | 246, 191 |
| Olympic Tower | 55, -130 |

These are **simplified models**, not exact copies. The distances between them are not the real ones either.

#### How a building is made without a 3D program

The packaged CARLA cannot load new 3D models; that needs Unreal and a build from source. But two
things are possible in a running simulator:

1. **Place** any model that CARLA already contains, at any size (`static.prop.mesh`).
2. **Paint** some of them with any picture (`apply_color_texture_to_objects`).

So every landmark is made of a few simple parts, like building blocks:

| Part | Used for |
|---|---|
| A flat wall whose picture repeats | House fronts. One drawn window section covers a whole front |
| A square column | Towers. Several inside each other, each thinner and higher, make a spire |
| A round pillar | Round towers. Many inside each other make a dome |
| CARLA's fountain, gate and sign plate | Fischbrunnen, Siegestor, round platforms |

A part is as tall as its size demands. What is too much disappears into the ground. All landmarks
together need about 390 parts, which are built in about 5 seconds.

The pictures are not photos. `facades.py` draws them with rectangles and arches, so no photo by
somebody else is used.

#### What was difficult

- **New objects have no name that we can choose.** To paint them, the code compares the list of all names
  before and after placing. The new names are our parts. So all parts with the same paint are
  placed together.
- **Distant parts vanished.** At Low quality CARLA does not draw small things far away. `--video` raises
  that distance and sharpens the picture. A normal start takes these settings away again. Never use
  `--video` for a test, because the pictures would differ from earlier tests.
- **A grey sky turned black** when the clouds were set above about 60%, at Low quality. The Munich sky
  therefore uses 25%.
- **The replay had no cars.** When a recording also held the hundreds of landmark parts, CARLA brought back
  every pedestrian but no vehicle. An older recording without landmarks worked, which showed the
  difference. `src/sim/recording.py` now removes those parts from a copy of the recording.
- **Which moment is this?** The boxes must be drawn on exactly the right picture. The first method compared
  only the car's position, but a car waiting at a red light is in the same place for many pictures. Now
  the step number tells the moment, and the position confirms it.
- **The town must not stay changed.** Houses that stand in the way are only hidden, and are shown again at
  the end, also after an error.

#### Add your own building

1. Write a function in `landmarks.py` that returns a list of parts, for example a small tower:

   ```python
   def my_tower(x: float, y: float) -> list[Part]:
       return [part("column", 8.0, x, y, 30.0, "brick"),        # 8 m wide, top at 30 m
               *spire(10.0, x, y, 30.0, 6.0, "copper")]         # a 10 m high pointed roof
   ```

2. Add it to `munich()`. If houses stand there, add their area to `CLEAR`.
3. For a new look, draw a picture in `facades.py` and give it a name in `PAINTS`.
4. Drive past it with `drive.py --munich --show`.

#### Why the video is sharper than what the car sees

The networks were trained on 640x360 pictures, so the car must drive with those. For the video, CARLA
records the movement of everything. Then the drive is **replayed** in front of Full HD cameras, and the
boxes and the green lane of the original drive are drawn on top. The car makes no decisions during the
replay. The video says this in small print. [demo_script.md](demo_script.md) has the exact steps.

## 12. The key ideas, explained

This section goes once more through the ideas that carry the project. Each one says what it is, why it
was chosen, what it did here with real numbers, and one sentence to remember. If you understand these,
you can explain the whole project in your own words.

### The project in one minute

> A car in the CARLA simulator drives a route with one 640x360 camera. One neural network finds the lane,
> another finds vehicles, pedestrians and traffic lights. Geometry turns pixels into metres, a state
> machine decides, and two classical controllers steer and set the speed. I trained in one town and
> tested on 50 routes in another. The car completed 48 of 50, and 43 had no collision or red-light
> violation. I then studied every failure to find its cause.

The last sentence matters most. Many projects show a good video. Few can say how often the system
fails and why.

### Design

#### Modular or end-to-end

- **What:** a modular stack has separate parts for seeing, deciding and acting. An end-to-end network
  goes straight from picture to steering.
- **Why modular:** every step can be checked alone. End-to-end needs far more driving data, and when it
  fails, it is hard to say why.
- **Here:** in drive 859 the car waited at a green light. The log showed that the detector said green, the
  lamp check said yellow, and the decision followed the more careful one. So the faulty
  part was clear.
- **The price:** a mistake early in the chain is passed on, and rules must be written by hand.
- **Remember:** *I chose modular because I can find out which part failed.*

#### Ground truth, and not cheating

- **What:** ground truth is the correct answer, which a simulator knows exactly.
- **Rule here:** it may create training labels and scores, but never help the car to drive.
- **How it is enforced:** the agent receives only an `Observation` with picture, position, pitch and speed.
  A test fails if the driving code imports CARLA.
- **What we do use:** exact own position and the planned route. A real car gets these from GPS and maps,
  with errors. This makes our task easier, and we say so.
- **Remember:** *The simulator may be the teacher and the examiner, but not the driver.*

#### Synchronous mode and real time

- **What:** in synchronous mode the simulator waits for our code before it moves on by 0.05 s.
- **Why:** each picture belongs to exactly one moment, and a drive can be repeated.
- **The catch:** slow code has no consequences. A program that needs one second for each picture would
  still drive well, while a real car would have travelled 8 m blind at 30 km/h.
- **Here:** the agent alone ran at 27 pictures per second, the whole loop with CARLA at 15. The simulation
  needs 20. So we do not claim real-time driving.
- **Remember:** *Good driving in synchronous mode proves correct decisions, not enough speed.*

### Seeing

#### From pixels to metres

- **What:** a flat road and a known camera height turn a picture row into a distance:
  `Z = fy * h / (v - cy)`.
- **Why:** it needs no extra sensor. The alternatives are a second camera, radar, lidar or a depth network.
- **Why far objects are uncertain:** the distance is a division by the number of rows below the horizon.
  Far away this number is small, so one row changes much. One pixel is about 0.8 m at 20 m, and
  about 3.4 m at 40 m. The error grows with the **square** of the distance.
- **Here:** the median error for vehicles was 0.3 m below 10 m and 1.1 m at 30 to 45 m. Pedestrians
  were worse, because they stand on a raised pavement and not on the road.
- **Remember:** *One pixel costs centimetres nearby and metres far away.*

#### Transfer learning

- **What:** start from a network that already learned from everyday photos, then train it further on your own.
- **Why:** edges, wheels and people look similar everywhere. Starting from nothing needs much more
  data and time.
- **Here:** the lane network (3.2 million parameters) trained in about 11 minutes on 3,897 pictures.
  YOLO11n (2.6 million) needed 1.5 to 2.5 hours. Both fit in 4 GB of graphics memory.
- **Remember:** *I did not teach the network to see. I taught it what to look for.*

#### Segmentation and detection

- **What:** segmentation labels every pixel. Detection draws a box around each object.
- **Why both:** a lane is a long shape without a fixed size, so a box says little about it. For a car or a
  person, a box is enough to know what it is and where it touches the road.
- **Remember:** *Pixels for surfaces, boxes for things.*

#### Simulated camera movement in training

- **The problem:** all recorded pictures show a car driving neatly in the middle. A real controller drifts,
  and the network would then see a view that it never learned.
- **Name:** the training pictures and the pictures while driving have a different **distribution**. Small
  errors then lead to stranger pictures and larger errors.
- **Here:** training pictures were shifted by up to 1 m and turned by up to 10 degrees. In a test with such
  views, the network kept its IoU of 0.935, while a fixed lane shape fell to 0.665.
- **Remember:** *I also trained on views in which the car is not where it should be.*

#### IoU, and why a trivial method belongs in the table

- **What:** IoU is the overlap of two areas divided by their combined area.
- **The trap:** a method that ignores the picture and always draws the same lane reached 0.766, because
  most roads are straight. The OpenCV method had 0.779, so it was barely better than not looking.
- **Here:** the network reached 0.935. We also measure the lane-centre error in metres, because that is
  what the steering uses. Its median was 0.05 m.
- **Remember:** *A score means nothing until you know what a trivial method gets.*

#### Precision, recall and mAP

- **Precision:** how many of the detections were right. **Recall:** how many of the real objects were found.
- **They pull against each other:** a lower confidence limit finds more objects and raises more false
  alarms. AP summarises this for all limits. mAP is the average over the classes.
- **Why not only mAP:** an average hides things. mAP50 was 0.838, but pedestrians had 0.721 and red
  lights 0.936. Distance matters even more: within 10 m, 95% of the pedestrians were found.
- **Remember:** *Ask which objects were missed, not only how many.*

#### Deciding what a label is

- **What:** a label is an instruction to the network, so doubtful cases need a rule.
- **Example:** traffic lights cut off by the picture edge are left out. The lit lamp may be outside, and the
  network would learn to guess a colour from a dark housing.
- **The same for hidden people:** a person behind a wall gets no label, or the network would learn to
  imagine people.
- **Remember:** *Only label what a careful human could see in the picture.*

#### Tracking

- **What:** connect the detections of one object over time. Here this is a small **Kalman filter**. It
  predicts where the object should be, then corrects that with the new measurement. The less certain the
  measurement, the smaller the correction.
- **Why:** one picture gives a position, but not a speed. A detector also misses single pictures.
- **The difficult choice:** how long should a lost object be remembered? If too short, the car forgets a person
  who is still there. If too long, it brakes for nobody.
- **Here:** normally 0.6 s, 4 s for something large right in front, and 7 s for a pedestrian who left at
  the picture's edge. Each longer time was added after a collision.
- **Remember:** *Not seen is not the same as not there.*

### Deciding

#### State machine

- **What:** the car is in exactly one of four states: cruise, follow, stop or emergency brake.
- **Why not a learned decision:** rules can be read, tested and explained. With a learned one, you would
  need many examples of rare dangers.
- **The price:** rules cover only what somebody thought of. Nobody thought of a house that looks
  like a yellow lamp.
- **Remember:** *Learning for seeing, clear rules for safety.*

#### Hysteresis

- **What:** a different limit for entering and for leaving a state, or a waiting time before a change. A
  thermostat does the same, or it would switch on and off all the time.
- **Here:** a light colour needs 2 pictures in a row, and the car leaves an emergency brake only after
  10 calm pictures.
- **What happens without it:** in drive 854 the answer beside a standing bus changed between "blocked" and
  "free". Each "free" moved the car a little, until it touched the bus.
- **Remember:** *Braking may be instant. Driving on must wait for certainty.*

#### Braking distance and time to collision

- **What:** braking distance is `v^2 / (2a)`, so double speed needs four times the distance. Time to
  collision is distance divided by closing speed.
- **Why the second one:** 10 m behind a car of the same speed is harmless. 10 m before a standing car
  is not. Distance alone cannot tell these apart.
- **Here:** an emergency brake starts when more than 5 m/s² would be needed, or when less than 1.2 s
  remain.
- **Remember:** *Danger is distance and closing speed together.*

#### Stopping 10 m early

- **The problem:** the traffic lights stand at the near side of the junction. From 4.5 m before it, none of
  the 36 red lights that we checked was still in the picture.
- **The choice:** wait 10 m before the junction, where the light stays visible, instead of guessing when it
  turns green.
- **What remains:** if the car must stop beyond that point, it can only remember the last colour. That
  caused a red-light violation in both versions (822 and 890).
- **Remember:** *Where the camera can see decides where the car must stop.*

#### Checking the car, not the plan

- **The failure:** the car detected a pedestrian and still hit them. The code looked for obstacles beside
  the planned **line**. In a right turn the car was 0.6 m beside that line, and its front corner stuck out.
- **Why not a wider strip:** the opposite lane is close. A wider strip would brake for every oncoming bus,
  and false braking was already the most common problem.
- **The fix:** simulate the area that the car's **body** will cover over the next 14 m, and check that. In the
  staged turn the closest gap grew from 0.91 to 3.88 m.
- **Remember:** *Detection is not enough. The geometry of the decision must also be right.*

#### Prediction

- **What:** ask where somebody will be when we get there, not where they are now.
- **Here:** pedestrians are predicted for up to 2.5 s. Vehicles are not predicted sideways, because a box
  that is cut off by the picture edge looks like sideways movement. In drive 863 a car crossed from the
  right. It was seen from 17 m, but counted as "beside us" until it was too late.
- **Remember:** *A position is only half of the information. The other half is the movement.*

#### A second opinion can also be wrong

- **The idea:** one network once called a red light green. So a simple check now looks at which lamp is
  lit, and the more careful answer wins.
- **What happened:** the check was right on 1,526 lights in Town01. In Town02, a beige house at sunset had
  the colour of a yellow lamp. The network was right, the check was wrong, and the car waited at green.
- **The lesson:** "choose the careful answer" is not free. It turns every false alarm of one part into a
  false alarm of the whole car.
- **Remember:** *A safety check needs its own test, on pictures it was not made for.*

### Acting

#### PID and Pure Pursuit

- **PID:** the pedals follow the speed error. P reacts to the error now, I to an error that stays, D to its
  change. Here `Kp = 0.6`, `Ki = 0.08`, and D is not needed.
- **Integral windup:** while the car waits, the I part would keep growing and then push too hard. So
  it is limited.
- **Pure Pursuit:** steer along the circle that leads to a point ahead. A near point follows closely but
  twitches; a far point is smooth but cuts corners. So the distance grows with speed, from 3 to 12 m.
- **Alternative:** model predictive control plans many steps ahead and handles limits better. It needs a
  model of the car and more computation. At 30 km/h the simple method had 0.04 m average error.
- **Remember:** *I used the simplest controller whose error was small enough, and I measured it.*

#### Testing one part at a time

- **What:** the controllers first drove on perfect route points, without camera and traffic.
- **Why:** if a car wobbles with both a new camera lane and a new controller, either could be the cause.
- **Here:** ten routes gave 0.04 m on average and 0.50 m at worst. When the car later drifted by 0.97 m in a
  bend, the controller was already cleared. The cause was in how the lane centre was calculated.
- **Remember:** *First prove the hands, then add the eyes.*

### Testing honestly

#### Separate towns, separate recordings

- **Leakage:** two neighbouring video pictures are almost the same. If one is used for training and the
  other for testing, the test only checks memory. So we split by recording, never by single picture.
- **A new town:** training and tuning use Town01, the test uses Town02. Lane IoU was 0.981 in the known
  town and 0.935 in the new one. Only the second number says something about a new place.
- **What it does not prove:** both towns have the same style. It says nothing about real roads.
- **Remember:** *Test where the system could not have learned the answer.*

#### Frozen code

- **What:** the code was committed before the first test drive, and the test script refuses to continue
  if it has changed.
- **Why:** if you fix something in the middle of a test, the results describe a car that never existed. If you
  fix it after the test and quote the same routes, you have learned the answers by heart.
- **Here:** version 2 got 50 new routes. Its ideas came from failures in Town02, but all tuning was done in
  Town01.
- **Remember:** *First freeze, then measure, then explain.*

#### Small numbers and ranges

- **What:** 4 collisions in 19.6 km is 0.20 per km. With other luck it could have been 2 or 7. The 95% range
  gives the rates that fit what we saw: 0.06 to 0.52.
- **Comparing:** version 1 had 4 collisions and version 2 had 4. This does not prove that they are equally
  safe, only that this test cannot tell them apart. To show that collisions were halved, we would need
  about 600 drives for each version.
- **What can be shown:** hard braking fell from 28 to 12. Such a difference would appear by luck only about
  once in 80 comparisons.
- **The same for night:** it had the worst score in version 1, 12 of 16, but the ranges overlap.
- **Remember:** *I say what the numbers show, and also what they are too small to show.*

#### More tests do not make a better car

- More drives make the measurement more exact. The car itself improves only through changes: better
  training pictures, better rules or more sensors.
- **Remember:** *A better thermometer does not lower the fever.*

#### A passing test can be a bad test

- **Here:** in a staged test the car passed a pedestrian at 25 cm without reacting. The test only asked for
  "no collision", so it passed. It now also demands 1 m of space.
- **Remember:** *Test for what you want, not only against the worst case.*

#### Correcting test data fairly

- **Here:** the first lane score in Town02 was 0.816. The labels were wrong, because the visible road is
  0.22 m above the map. The corrected score was 0.935.
- **Why that was fair:** the proof came from the yellow paint in the pictures and not from the network.
  The network stayed unchanged, and all test labels were recorded again, not only the bad ones.
- **Remember:** *Correct the test only with a proof that does not need your model.*

### Finding causes

#### Seeds and repeatable errors

- **What:** a seed fixes the random choices, so the same number gives the same route and settings.
- **Here:** CARLA crashed in Town02 at picture 48, every time with the same seed. So we could change one
  thing at a time until the crash was gone. The cause was the map at Low quality.
- **Limit:** the same seed does not repeat every detail. Traffic can differ slightly.
- **Remember:** *Make it repeatable first. Then change one thing at a time.*

#### One accident, several causes

- **Here:** the car braked for a bus, stopped, and then drove into it. First, every object was treated as at
  most 2.4 m wide, so the rear of the bus did not count. Second, the detector did not recognise a bus
  that filled the picture, and the car forgot it after 0.6 s.
- **The lesson:** the first cause explained the late braking, but not why the car started again. Ask "why" until
  every part of the event is explained, then write one test for each cause.
- **Remember:** *A fix is finished when a test fails without it.*

### What I would do next

| Step | What it would solve |
|---|---|
| Side cameras or a wider view | People and cars from the side (822, 863, 897), old green lights (890) |
| Predict vehicles sideways, only while the whole box is visible | Crossing cars (863) |
| Compare only the three lamp positions | Waiting at green (859) |
| Wait one second before moving after "free" | Creeping into a bus (854) |
| Check "too late to stop" again when the speed drops | Passing red (870) |
| Many more test drives | Knowing whether the changes really help |

None of this is built. [future_work.md](future_work.md) has the full list with reasons and costs.

## 13. Glossary

| Term | Meaning |
|---|---|
| Actuation | Steering, throttle and brake commands |
| Backbone | The feature-extracting part of a neural network |
| Ego | The car we control |
| FOV | Field of view, how wide the camera sees |
| Ground truth | The correct answer, supplied by the simulator |
| Inference | Running a trained model |
| IPM | Inverse perspective mapping, making a bird's-eye view |
| Latency | Time from image to command |
| Look-ahead | Distance to the point the car steers towards |
| Overfitting | Memorising training data and failing on new data |
| VRAM | Memory on the graphics card |
