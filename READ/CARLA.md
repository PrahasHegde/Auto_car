# CARLA from the beginning

This guide explains what CARLA is, the ideas behind it, and how to use it to build your own
projects. You need basic Python. It is written for **CARLA 0.9.16 on Windows**, the version used in
this project. For how our own self-driving car works, read [developer_guide.md](developer_guide.md).

**Contents**

1. [What CARLA is](#1-what-carla-is)
2. [The big idea: server and client](#2-the-big-idea-server-and-client)
3. [Install and start it](#3-install-and-start-it)
4. [World, towns and actors](#4-world-towns-and-actors)
5. [Positions and directions](#5-positions-and-directions)
6. [Time: the most important concept](#6-time-the-most-important-concept)
7. [Your first complete program](#7-your-first-complete-program)
8. [Moving a car](#8-moving-a-car)
9. [Sensors](#9-sensors)
10. [Roads and waypoints](#10-roads-and-waypoints)
11. [Traffic, people and traffic lights](#11-traffic-people-and-traffic-lights)
12. [Weather](#12-weather)
13. [Create your own scenario](#13-create-your-own-scenario)
14. [Create a dataset](#14-create-a-dataset)
15. [Create your own town](#15-create-your-own-town)
16. [Record and replay](#16-record-and-replay)
17. [Speed and memory](#17-speed-and-memory)
18. [When something goes wrong](#18-when-something-goes-wrong)
19. [How this project uses CARLA](#19-how-this-project-uses-carla)
20. [Practice and quick reference](#20-practice-and-quick-reference)

## 1. What CARLA is

CARLA is a free, open-source **driving simulator** for research. It draws a 3D town, simulates the
physics of cars, and gives you virtual sensors such as cameras and LiDAR. You control everything
from Python.

Why use a simulator?

- **Safe:** a crash costs nothing.
- **Repeatable:** you can test the same street in sun, rain and night.
- **Free labels:** the simulator knows where every object is, so nobody has to draw boxes by hand.
- **Rare events on demand:** you can make a pedestrian run out exactly when you want.

What it cannot do: prove that a system works on real roads. Simulated pictures are cleaner and
simpler than real ones. This difference is called the **sim-to-real gap**.

CARLA is not a game and not a self-driving program. It is the *world*. The driver is your code.

## 2. The big idea: server and client

CARLA is two programs that talk over the network, even on one computer:

```mermaid
flowchart LR
    subgraph Client: your Python script
        A[Your code]
    end
    subgraph Server: CarlaUE4.exe
        B[Physics]
        C[Graphics]
        D[Sensors]
    end
    A -- "spawn, steer, tick" --> B
    D -- "images, positions" --> A
```

| Part | What it is | Its job |
|---|---|---|
| **Server** | `CarlaUE4.exe`, built on the game engine Unreal Engine 4 | Holds the world, moves it, draws it |
| **Client** | Your Python script, using the `carla` package | Asks for things and reads the results |

Three consequences surprise beginners:

1. **The world outlives your script.** If your script ends, the cars it made are still there.
   You must remove them yourself.
2. **Several clients share one world.** Two scripts at once can disturb each other.
3. **Python objects are remote controls.** A `vehicle` in Python is only a handle. The real car is
   in the server.

The `carla` package must have the same version as the server.

The server listens on ports 2000 to 2002 by default. The Traffic Manager, which drives other cars,
uses port 8000.

## 3. Install and start it

On this computer CARLA is already installed in `C:\CARLA`, and Python is in `C:\carla_av\venv`.
Always start it with our script:

```powershell
$py = "C:\carla_av\venv\Scripts\python.exe"
& $py scripts\start_carla.py --town Town01
```

It opens the town you ask for, limits graphics memory and waits until CARLA answers. A plain start
opens Town10HD, which is too heavy for this laptop.

**On another computer:**

1. Download the 0.9.16 Windows zip from the
   [releases page](https://github.com/carla-simulator/carla/releases). It needs about 20 GB when
   unpacked. The CARLA team recommends a graphics card with 8 GB of memory or more.
2. Unpack it. There is no installer.
3. Make a Python environment and run `pip install carla==0.9.16`.
4. Start `CarlaUE4.exe`.

Useful start options:

| Option | Effect |
|---|---|
| `-quality-level=Low` | Simpler graphics, much less memory |
| `-RenderOffScreen` | No window. Cameras still work |
| `-carla-rpc-port=3000` | Use another port |
| `-windowed -ResX=640 -ResY=360` | Small window |

**Moving around in the CARLA window:** hold the right mouse button to look, and use W, A, S, D to
fly. This free camera is called the **spectator**. It is not a sensor and has no effect on cars.

## 4. World, towns and actors

### World and map

The **world** is the loaded town with everything in it. The **map** is only its road network.

```python
import carla

client = carla.Client("127.0.0.1", 2000)
client.set_timeout(20.0)           # seconds to wait before giving up
world = client.get_world()
town_map = world.get_map()
print(town_map.name)
print(client.get_available_maps())
```

| Town | Style |
|---|---|
| Town01, Town02 | Small towns, one lane each way, T-junctions |
| Town03 | Larger, with a roundabout and a tunnel |
| Town04 | Highway loop and a small town |
| Town05 | Grid of streets, several lanes |
| Town10HD | Detailed city centre, heavy |

These are the ones in the standard download. More come in a separate package, "Additional Maps".
Names that end in `_Opt` are the same towns split into **layers**. You can switch parts such as
parked cars or trees off to save memory:

```python
world.unload_map_layer(carla.MapLayer.ParkedVehicles)   # only in an _Opt town
```

Normally you change town with `client.load_world("Town03")`. **On this laptop that can crash CARLA**,
so close it and start it again with `--town`.

### Actors

An **actor** is anything that you can spawn or that takes part in the simulation.

| Actor | Example ID |
|---|---|
| Car, truck, bike | `vehicle.tesla.model3` |
| Person | `walker.pedestrian.0001` |
| Sensor | `sensor.camera.rgb` |
| Object | `static.prop.trafficcone01` |
| Traffic light | `traffic.traffic_light` (already in the town) |

### Blueprints

A **blueprint** is the template for an actor, with settings that you can change before spawning.
Think of a cookie cutter: the blueprint is the cutter, and the actor is the cookie.

```python
library = world.get_blueprint_library()
print([b.id for b in library.filter("vehicle.*")])

blueprint = library.find("vehicle.tesla.model3")
blueprint.set_attribute("color", "255,0,0")       # values are always text
```

### The life of an actor

1. Choose a blueprint.
2. Choose a place. **Spawn points** are safe places on the road.
3. Spawn it.
4. Use it.
5. Destroy it.

```python
import random

spawn_points = town_map.get_spawn_points()
vehicle = None
while vehicle is None:            # try_spawn_actor returns None if the place is taken
    vehicle = world.try_spawn_actor(blueprint, random.choice(spawn_points))
print(vehicle.id, vehicle.type_id)
vehicle.destroy()
```

`spawn_actor` raises an error if the place is taken. `try_spawn_actor` returns `None`.

## 5. Positions and directions

CARLA uses **metres** and **degrees**.

| Class | Holds |
|---|---|
| `carla.Location(x, y, z)` | A position |
| `carla.Rotation(pitch, yaw, roll)` | A direction |
| `carla.Transform(location, rotation)` | Both together |
| `carla.Vector3D(x, y, z)` | A velocity, force and so on |

For a car: **x is forward, y is right, z is up.** Most textbooks have y to the left, so formulas
that you copy may need a changed sign.

- **Yaw:** turning left or right. Seen from above, a positive yaw turns clockwise.
- **Pitch:** nose up or down.
- **Roll:** leaning sideways.

```python
import math

def place(vehicle):
    """Position, direction in degrees, and speed in km/h."""
    where = vehicle.get_transform()
    velocity = vehicle.get_velocity()          # metres per second
    speed = 3.6 * math.hypot(velocity.x, velocity.y)
    return where.location, where.rotation.yaw, speed
```

A place relative to the car can be turned into a place in the town:

```python
def ahead(vehicle, metres):
    """The point this many metres in front of the car."""
    return vehicle.get_transform().transform(carla.Location(x=metres))
```

After spawning, an actor's position reads as (0, 0, 0) until the world has moved one step.

## 6. Time: the most important concept

A simulator does not run smoothly like real life. It moves in small **steps**, also called
**ticks** or frames. In each step the server moves everything a little and makes new sensor data.

There are two separate choices.

**Choice 1: who decides when the next step happens?**

| Mode | Behaviour | Use it for |
|---|---|---|
| **Asynchronous** (default) | The server runs as fast as it can and does not wait for you | Looking around, driving by hand |
| **Synchronous** | The server waits until your code calls `world.tick()` | Almost every serious project |

**Choice 2: how much simulated time passes in one step?**

| Setting | Behaviour |
|---|---|
| Variable step (default) | Depends on how fast the computer is. Results change from run to run |
| **Fixed step** | Always the same, for example 0.05 s, which is 20 steps per simulated second |

**Use synchronous mode with a fixed step.** Imagine that your neural network needs 100 ms. In
asynchronous mode the car moves on while your code still thinks about an old picture. In synchronous
mode the world waits.

```python
settings = world.get_settings()
settings.synchronous_mode = True
settings.fixed_delta_seconds = 0.05     # keep this at 0.1 or less
world.apply_settings(settings)

frame = world.tick()                    # move the world one step; returns its number
```

Three warnings:

- **Only one client may call `tick()`.** With two, time runs at double speed and data gets mixed up.
- **Switch synchronous mode off when you finish.** Otherwise the server waits forever and looks
  frozen.
- **Synchronous mode hides slowness.** If the car drives well because the world waits for it, that
  does not mean that your code is fast enough for a real car. Measure speed separately.

Simulated time and real time are different. Ten simulated seconds may take three or thirty real
seconds.

## 7. Your first complete program

This spawns a car, attaches a camera, lets CARLA drive for 10 simulated seconds, saves pictures and
cleans up. Save it as `first_car.py` and start CARLA first.

```python
# first_car.py
import queue
import random
from pathlib import Path

import carla

OUT = Path(r"C:\carla_av\runs\first_car")
OUT.mkdir(parents=True, exist_ok=True)

client = carla.Client("127.0.0.1", 2000)
client.set_timeout(20.0)
world = client.get_world()
traffic = client.get_trafficmanager(8000)
original = world.get_settings()
actors = []

try:
    # 1. Take control of time.
    settings = world.get_settings()
    settings.synchronous_mode = True
    settings.fixed_delta_seconds = 0.05
    world.apply_settings(settings)
    traffic.set_synchronous_mode(True)

    # 2. Spawn a car.
    library = world.get_blueprint_library()
    point = random.choice(world.get_map().get_spawn_points())
    car = world.spawn_actor(library.find("vehicle.tesla.model3"), point)
    actors.append(car)

    # 3. Attach a camera, 1.5 m forward and 1.6 m up from the car's centre.
    blueprint = library.find("sensor.camera.rgb")
    blueprint.set_attribute("image_size_x", "640")
    blueprint.set_attribute("image_size_y", "360")
    blueprint.set_attribute("fov", "90")
    pose = carla.Transform(carla.Location(x=1.5, z=1.6))
    camera = world.spawn_actor(blueprint, pose, attach_to=car)
    actors.append(camera)
    images = queue.Queue()
    camera.listen(images.put)          # called on another thread for every picture

    # 4. Let CARLA drive.
    car.set_autopilot(True, 8000)

    # 5. The main loop: 200 steps of 0.05 s = 10 simulated seconds.
    for step in range(200):
        frame = world.tick()
        image = images.get(timeout=10)
        while image.frame < frame:     # skip pictures of earlier steps
            image = images.get(timeout=10)
        if step % 20 == 0:
            image.save_to_disk(str(OUT / f"{step:03d}.png"))
            print(step, car.get_location())
finally:
    # 6. Always clean up, even after an error or Ctrl+C.
    for actor in reversed(actors):     # the camera before its car
        if isinstance(actor, carla.Sensor):
            actor.stop()
        actor.destroy()
    traffic.set_synchronous_mode(False)
    world.apply_settings(original)
    print("Cleaned up", len(actors), "actors")
```

Nearly every CARLA program has this shape: **connect, set the time, spawn, loop, clean up.** Learn
this one well and the rest is detail.

The snippets in the next sections continue from step 5: `world`, `client`, `library`, `car` and
`traffic` exist, and synchronous mode is on.

## 8. Moving a car

There are three ways, from most realistic to least.

**1. Pedals and steering wheel.** This is what a self-driving system uses:

```python
car.set_autopilot(False)
car.apply_control(carla.VehicleControl(
    throttle=0.4,      # 0 to 1
    steer=-0.1,        # -1 (left) to 1 (right)
    brake=0.0,         # 0 to 1
    hand_brake=False,
    reverse=False))
for _ in range(40):
    world.tick()
```

The control stays active until you send another one. Throttle is not a speed: 0.4 means "press the
pedal 40%". To hold a speed you need a **controller**, such as PID.

**2. Autopilot.** CARLA's Traffic Manager drives. It uses perfect knowledge of the town, so it is
good for background traffic but does not count as your own self-driving system.

```python
car.set_autopilot(True, 8000)
```

**3. Set the position or speed directly.** This is not realistic, but useful for setting up tests:

```python
car.set_autopilot(False)
car.set_transform(random.choice(world.get_map().get_spawn_points()))
car.set_target_velocity(carla.Vector3D(0, 0, 0))
world.tick()
```

Facts about the car, such as its mass and the largest steering angle of its wheels, are in its
physics settings:

```python
physics = car.get_physics_control()
print(physics.mass, physics.wheels[0].max_steer_angle)
```

## 9. Sensors

A sensor is an actor that you attach to a car. It calls your function whenever it has data.

| Sensor | ID | What it gives |
|---|---|---|
| Colour camera | `sensor.camera.rgb` | A normal picture |
| Depth camera | `sensor.camera.depth` | The distance of every pixel |
| Semantic camera | `sensor.camera.semantic_segmentation` | The class of every pixel |
| Instance camera | `sensor.camera.instance_segmentation` | The class and object number of every pixel |
| LiDAR | `sensor.lidar.ray_cast` | 3D points |
| Radar | `sensor.other.radar` | Distance and speed of points |
| GPS | `sensor.other.gnss` | Latitude and longitude |
| Motion sensor | `sensor.other.imu` | Acceleration and rotation |
| Collision | `sensor.other.collision` | A message when something is hit |
| Lane invasion | `sensor.other.lane_invasion` | A message when a line is crossed |

The first four are cameras. Only the colour camera exists in a real car. The depth, semantic and
instance cameras read the simulator's knowledge, which is called **ground truth**. Use them for
labels and scoring. If your car drives with them, you must say so.

**Important camera settings:** `image_size_x`, `image_size_y`, `fov` (how wide it sees, in degrees)
and `sensor_tick` (seconds between pictures; 0 means every step).

### Turn data into NumPy arrays

```python
import numpy as np

def to_bgr(image):
    """Colour picture for OpenCV. CARLA stores blue, green, red, alpha."""
    data = np.frombuffer(image.raw_data, np.uint8).reshape(image.height, image.width, 4)
    return data[:, :, :3].copy()      # copy, because CARLA reuses the memory

def to_metres(image):
    """Depth picture: the distance is packed into three colours."""
    data = to_bgr(image).astype(np.float64)
    return 1000 * (data[:, :, 2] + 256 * data[:, :, 1] + 65536 * data[:, :, 0]) / (256**3 - 1)

def to_classes(image):
    """Semantic picture: the class number is in the red channel."""
    return to_bgr(image)[:, :, 2]

def to_points(scan):
    """LiDAR scan: x, y, z and brightness of every point."""
    return np.frombuffer(scan.raw_data, np.float32).reshape(-1, 4).copy()
```

Some class numbers in 0.9.16: 1 road, 2 pavement, 7 traffic light, 12 pedestrian, 13 rider, 14 car,
15 truck, 16 bus, 24 road line. Print `carla.CityObjectLabel.names` for all of them. They differ in
older versions, so do not copy lists from old tutorials.

### Two mistakes to avoid

- **Sensor data arrives on another thread, and it can be late.** Always compare `image.frame` with
  the number that `world.tick()` returned, as in the first program.
- **Do little work in the `listen` function.** Put the data in a queue and process it in your loop.

### Event sensors

A collision sensor has no picture. It only reports when something happens:

```python
def on_hit(event):
    push = event.normal_impulse
    print("Hit", event.other_actor.type_id, "force", round(push.length()))

collision = world.spawn_actor(library.find("sensor.other.collision"), carla.Transform(),
                              attach_to=car)
collision.listen(on_hit)
for _ in range(10):
    world.tick()
collision.stop()
collision.destroy()
```

One long contact sends many events. Count contacts with the same object as one collision.

## 10. Roads and waypoints

CARLA's roads are described in a standard format called **OpenDRIVE**. You use it through
**waypoints**. A waypoint is a point in the middle of a lane, with the direction of that lane.

```python
town_map = world.get_map()
waypoint = town_map.get_waypoint(car.get_location())   # the nearest lane point
print("road", waypoint.road_id, "lane", waypoint.lane_id, "width", waypoint.lane_width)
print("in a junction:", waypoint.is_junction)
```

| You want | Use |
|---|---|
| Points further along the lane | `waypoint.next(2.0)` |
| Points behind | `waypoint.previous(2.0)` |
| The lane next to it | `waypoint.get_left_lane()`, `waypoint.get_right_lane()` |
| Points over the whole town | `town_map.generate_waypoints(2.0)` |

`next` returns a **list**, because the road can split at a junction. Choosing one each time gives a
route:

```python
def make_route(start, metres, step=2.0):
    route = [start]
    while len(route) * step < metres:
        options = route[-1].next(step)
        if not options:
            break                       # the road ends
        route.append(random.choice(options))
    return route

route = make_route(waypoint, 100)
for point in route:                     # draw it in the window for 20 seconds
    world.debug.draw_point(point.transform.location + carla.Location(z=0.5), 0.1,
                           carla.Color(0, 255, 0), 20.0)
```

Drawings can also appear in camera pictures, so switch them off when you test perception.

CARLA also includes a route planner and simple driving agents in `C:\CARLA\PythonAPI\carla\agents`.
We wrote our own, because the route is small and it is easier to explain.

## 11. Traffic, people and traffic lights

### Cars: the Traffic Manager

The **Traffic Manager** drives every car that has autopilot on.

```python
npcs = []
for point in random.sample(world.get_map().get_spawn_points(), 10):
    npc = world.try_spawn_actor(random.choice(library.filter("vehicle.*")), point)
    if npc is not None:
        npc.set_autopilot(True, traffic.get_port())
        npcs.append(npc)

traffic.set_random_device_seed(42)                       # repeatable choices
traffic.global_percentage_speed_difference(20)           # 20% below the speed limit
traffic.set_global_distance_to_leading_vehicle(3.0)
traffic.ignore_lights_percentage(npcs[0], 50)            # a bad driver
```

In synchronous mode, also call `traffic.set_synchronous_mode(True)`.

### People

A walking person needs two actors: the body, and a controller that decides where to walk.

```python
body_blueprint = random.choice(library.filter("walker.pedestrian.*"))
place_to_stand = world.get_random_location_from_navigation()     # on a pavement or crossing
walker = world.spawn_actor(body_blueprint, carla.Transform(place_to_stand))
world.tick()                                                     # the body must exist first
controller = world.spawn_actor(library.find("controller.ai.walker"), carla.Transform(),
                               attach_to=walker)
world.tick()
controller.start()
controller.go_to_location(world.get_random_location_from_navigation())
controller.set_max_speed(1.4)                                    # metres per second
```

Remove them in the opposite order:

```python
controller.stop()
controller.destroy()
walker.destroy()
for npc in npcs:
    npc.destroy()
```

You can also move a person directly, without a controller, using `carla.WalkerControl`. That is
better for planned tests.

### Traffic lights

```python
lights = world.get_actors().filter("traffic.traffic_light*")
light = lights[0]
print(light.get_state())                         # Red, Yellow or Green
light.set_state(carla.TrafficLightState.Green)
light.set_green_time(10.0)
for stop in light.get_stop_waypoints():
    print(stop.transform.location.x, stop.transform.location.y)
```

`light.freeze(True)` stops **every** light in the town, not only this one.

A car can ask `car.get_traffic_light_state()`. That is ground truth. A camera-based system must not
use it while driving.

## 12. Weather

```python
world.set_weather(carla.WeatherParameters.HardRainNoon)      # a ready-made one

world.set_weather(carla.WeatherParameters(
    cloudiness=80.0,                # 0 to 100
    precipitation=60.0,             # rain falling
    precipitation_deposits=60.0,    # puddles
    fog_density=10.0,
    sun_altitude_angle=-50.0))      # 90 noon, 0 horizon, below 0 night
```

Weather changes the **pictures**. It does not make the road slippery. For that you must change the
tyre friction yourself. At night, switch the headlights on:

```python
car.set_light_state(carla.VehicleLightState(
    carla.VehicleLightState.LowBeam | carla.VehicleLightState.Position))
```

## 13. Create your own scenario

A **scenario** is a planned situation, such as "a pedestrian runs out 14 m ahead". Random traffic
rarely creates the dangerous moments that you want to test, so you stage them.

The recipe:

1. **Start:** put the car in a known place.
2. **Trigger:** wait until something is true, for example the car is close enough.
3. **Action:** make the dangerous thing happen.
4. **Check:** decide what counts as a pass, *before* you look at the result.
5. **Clean up.**

```python
def pedestrian_runs_out(world, car, trigger_m=20.0, steps=400):
    """A person stands beside the road ahead and crosses when the car is close."""
    library = world.get_blueprint_library()
    lane = world.get_map().get_waypoint(car.get_location()).next(40.0)[0].transform
    side = lane.get_right_vector()
    start = lane.location + carla.Location(side.x * 5, side.y * 5, 1.0)      # 5 m to the right
    walker = world.spawn_actor(library.find("walker.pedestrian.0001"), carla.Transform(start))
    closest, stepped_out = 1e9, False
    car.set_autopilot(True, 8000)           # here CARLA drives; use your own driver instead
    try:
        for _ in range(steps):
            world.tick()
            gap = car.get_location().distance(walker.get_location())
            closest = min(closest, gap)
            if gap < trigger_m:
                stepped_out = True
                left = carla.Vector3D(-side.x, -side.y, 0)
                walker.apply_control(carla.WalkerControl(direction=left, speed=2.0))
        return closest, stepped_out
    finally:
        walker.destroy()

closest, stepped_out = pedestrian_runs_out(world, car)
print("the danger happened:", stepped_out, " closest distance between centres:", round(closest, 1))
```

Lessons from our own scenarios:

- **"No collision" is a weak test.** Our car once passed 25 cm from a pedestrian without reacting,
  and the test said "passed". Also demand a safe distance.
- **Check that the danger really happened.** If the person never stepped out, a pass means nothing.
  This happened in the first version of this very example: the car was parked, so nothing was tested.
- **Use a seed for every random choice**, so that you can repeat a failure. Traffic can still vary
  a little.

See [run_scenarios.py](../scripts/run_scenarios.py) for our four staged tests. For large sets of
scenarios, the CARLA team has a separate tool called
[ScenarioRunner](https://github.com/carla-simulator/scenario_runner).

## 14. Create a dataset

The idea: put a **colour camera** and an **instance camera** in exactly the same place. The first
gives the picture to learn from. The second gives the answer.

1. Spawn both cameras with the same position, size and field of view.
2. In each step, take the pictures with the **same frame number** from both.
3. In the instance picture, the red channel is the class. Green and blue together are the object
   number.
4. All pixels with the same object number belong together. Their smallest and largest row and column
   give the box.
5. Leave out boxes that are too small or mostly hidden.
6. Save only about every tenth step, because neighbouring pictures are nearly identical.

```python
def boxes(instance_image, wanted_class, min_pixels=50):
    """A box (left, top, right, bottom) around each visible object of one class."""
    data = to_bgr(instance_image)
    numbers = data[:, :, 1].astype(int) * 256 + data[:, :, 0]
    found = []
    for number in np.unique(numbers[data[:, :, 2] == wanted_class]):
        rows, columns = np.nonzero((numbers == number) & (data[:, :, 2] == wanted_class))
        if len(rows) >= min_pixels:
            found.append((columns.min(), rows.min(), columns.max(), rows.max()))
    return found
```

This is the principle, not a finished tool. Our recorder has extra rules, for example for traffic
lights that face away. They are explained in section 4 of the
[developer guide](developer_guide.md).

**Use different towns for training and testing.** Otherwise the network may only remember the
streets.

Always draw the labels on some pictures and look at them. In our project, the lane labels in Town02
were wrong at first, and only looking at pictures showed it.

### From 3D to pixels

To know where a 3D point appears in the picture, turn it into the camera's axes and divide by its
depth:

```python
def to_pixel(location, camera, width=640, height=360, fov=90.0):
    """Column and row of a place in the town, or None if it is behind the camera."""
    matrix = np.array(camera.get_transform().get_inverse_matrix())
    forward, right, up, _ = matrix @ np.array([location.x, location.y, location.z, 1.0])
    if forward <= 0.1:
        return None
    focal = width / (2 * math.tan(math.radians(fov) / 2))
    return width / 2 + focal * right / forward, height / 2 - focal * up / forward
```

## 15. Create your own town

From easiest to hardest:

| Way | What you get | Needs |
|---|---|---|
| Add objects to an existing town | Cones, barriers and so on in your own places | Only Python |
| Load your own OpenDRIVE file | Real road shapes, but no buildings | Only Python and an `.xodr` file |
| Convert a real place from OpenStreetMap | A rough version of real streets, no buildings | Only Python and an `.osm` file |
| Build a complete town in Unreal Engine | Everything | CARLA built from source, a large disk and a strong computer |

**Add objects:**

```python
cone = world.spawn_actor(library.find("static.prop.trafficcone01"),
                         carla.Transform(ahead(car, 10)))
world.tick()
cone.destroy()
```

**Load an OpenDRIVE file.** Roads can be drawn in tools such as RoadRunner (paid) and saved as
`.xodr`. This replaces the current town:

<!-- not run here -->
```python
from pathlib import Path

text = Path(r"C:\my_maps\my_road.xodr").read_text(encoding="utf-8")
world = client.generate_opendrive_world(text, carla.OpendriveGenerationParameters(
    vertex_distance=2.0, wall_height=1.0, additional_width=0.6,
    smooth_junctions=True, enable_mesh_visibility=True))
```

For OpenStreetMap, `C:\CARLA\PythonAPI\util\osm_to_xodr.py` turns an `.osm` file into `.xodr`.

> We have **not** tried custom maps on this laptop. Changing the world inside a running server
> has crashed CARLA here, so save your work first.

### Without a source build: place and paint

You can still change how a town looks. CARLA can place its own models at any size, and paint some of
them, while it is running:

<!-- not run here -->
```python
library = world.get_blueprint_library()
wall = library.find("static.prop.mesh")
wall.set_attribute("mesh_path", "/Game/Carla/Static/Other/SM_Plane.SM_Plane")
wall.set_attribute("scale", "2.0")

before = set(world.get_names_of_all_objects())
actor = world.spawn_actor(wall, carla.Transform(carla.Location(x=-44, y=190, z=10)))
world.tick()
names = sorted(set(world.get_names_of_all_objects()) - before)      # the new object

picture = carla.TextureColor(64, 64)
for y in range(64):
    for x in range(64):
        picture.set(x, y, carla.Color(122, 117, 106, 255))
world.apply_color_texture_to_objects(names, carla.MaterialParameter.Diffuse, picture)
```

- Only models whose material has a colour texture can be painted. You find out by trying.
- `world.get_environment_objects(label)` lists the houses, trees and walls of the town, and
  `world.enable_environment_objects(ids, False)` hides them.
- At Low quality, small objects far away are not drawn. `start_carla.py --video` raises that distance.

This is how the Munich landmarks were made: see [landmarks.py](../src/sim/landmarks.py) and the
[developer guide](developer_guide.md).

## 16. Record and replay

CARLA can record the positions of all actors to a small file and play it back. This is useful for
studying a crash from another angle.

```python
client.start_recorder(r"C:\carla_av\runs\my_drive.log")
for _ in range(100):
    world.tick()
client.stop_recorder()
print(client.show_recorder_file_info(r"C:\carla_av\runs\my_drive.log", False)[:300])
```

<!-- not run here -->
```python
client.replay_file(r"C:\carla_av\runs\my_drive.log", 0.0, 0.0, 0)   # start, length (0 = all), camera
```

It records movement, not pictures. For a video, save camera pictures with OpenCV, as `--video` does
in [drive.py](../scripts/drive.py).

A replay can also be filmed again with better cameras. [demo_render.py](../scripts/demo_render.py) does
this for the demo video. Two things to know. The replay
creates **new** actors, so find the car again by its `role_name`. And when a recording also held
hundreds of placed parts, CARLA brought back **no vehicles at all**. [recording.py](../src/sim/recording.py)
removes such parts from a copy of the file.

## 17. Speed and memory

What costs the most, roughly in this order:

1. **The number and size of cameras.** Each one draws the whole scene again.
2. **The town.** Town10HD is much heavier than Town01.
3. **Graphics quality.**
4. **The number of cars and people.**

Ways to help:

- Use `-quality-level=Low`, a small town and one small camera.
- Turn drawing off if you need no camera at all: `settings.no_rendering_mode = True`.
- Never train a neural network while CARLA is running.
- Close the browser and OneDrive on a 16 GB laptop.

On this laptop, with one 640x360 camera in Town01 and no traffic, CARLA made about 121 steps per
second and all programs together used 2.4 GB of graphics memory.

## 18. When something goes wrong

| Problem | Likely cause | What to do |
|---|---|---|
| `time-out ... while waiting for the simulator` | CARLA is not running, is still loading, or is waiting for a tick | Wait, or restart it |
| CARLA looks frozen | A script ended and left synchronous mode on | Run one of our scripts, which repairs it, or restart CARLA |
| `Spawn failed because of collision` | The place is taken | Use another spawn point or `try_spawn_actor` |
| Cars are left over | A script was killed | `& $py scripts\check_leftovers.py` shows them. Our next script removes them |
| Position is (0, 0, 0) | No step has happened since spawning | Call `world.tick()` once |
| Pictures do not match positions | Old sensor data | Compare `image.frame` with the tick number |
| Colours look wrong | CARLA gives BGRA, Matplotlib wants RGB | Reorder the channels |
| Autopilot cars do not move | The Traffic Manager is not in synchronous mode, or uses another port | Check both |
| Version warning | The Python package and server differ | Install the matching `carla` version |

**Known only on this laptop:**

- Use DirectX 12. DirectX 11 crashed when a camera was attached.
- Plain Town02 crashed at Low quality. Our launcher opens `Town02_Opt` instead.
- Do not run two scripts at once.

## 19. How this project uses CARLA

| Concept | Where |
|---|---|
| Starting the server | [start_carla.py](../scripts/start_carla.py) |
| Connecting, synchronous mode, clean-up | [session.py](../src/sim/session.py) |
| Matching pictures to steps | [sync.py](../src/sim/sync.py) |
| Cars and people | [traffic.py](../src/sim/traffic.py) |
| Recording a dataset | [recorder.py](../src/sim/recorder.py) |
| Routes from waypoints | [routes.py](../src/sim/routes.py) |
| Driving and scoring | [drive.py](../src/sim/drive.py) |
| Staged dangers | [run_scenarios.py](../scripts/run_scenarios.py) |
| Placing and painting buildings | [landmarks.py](../src/sim/landmarks.py) |
| Filming a replay | [demo_render.py](../scripts/demo_render.py) |

You can use `CarlaSession` in your own scripts. It does steps 1 and 6 of the first program for you.

The most important rule here is **who may know what**. CARLA can tell you the exact position of every
car and the colour of every light. Our driving code never receives that. It gets the camera
picture, the route, its own position and its speed. The rest is only for labels and scoring.

## 20. Practice and quick reference

### Exercises

1. Run `first_car.py`. Then make the camera look backwards (`carla.Rotation(yaw=180)`).
2. Drive straight with a fixed throttle. Print the speed in every step. Does it stop rising?
3. Make the spectator follow your car, using `world.get_spectator().set_transform(...)`.
4. Attach a depth camera and print the distance of the pixel in the middle.
5. Spawn 10 cars and one person. Remove all of them, then check with `check_leftovers.py`.
6. Follow a list of waypoints by steering towards a point 6 m ahead.
7. Change `trigger_m` in the scenario. At what distance does the autopilot fail to stop?

CARLA's own examples are in `C:\CARLA\PythonAPI\examples`. Good ones to read are `tutorial.py`,
`synchronous_mode.py`, `generate_traffic.py` and `manual_control.py`, where you drive with the
keyboard. Some need extra packages such as `pygame`.

### Quick reference

| Task | Code |
|---|---|
| Connect | `carla.Client("127.0.0.1", 2000)` |
| Get the world | `client.get_world()` |
| Next step | `world.tick()` |
| Find a template | `world.get_blueprint_library().find(id)` |
| Spawn | `world.spawn_actor(blueprint, transform, attach_to=None)` |
| Remove | `actor.destroy()` |
| Drive | `car.apply_control(carla.VehicleControl(...))` |
| Autopilot | `car.set_autopilot(True, 8000)` |
| Position | `car.get_transform()` |
| Speed in m/s | `car.get_velocity().length()` |
| Nearest lane point | `world.get_map().get_waypoint(location)` |
| All cars | `world.get_actors().filter("vehicle.*")` |
| Weather | `world.set_weather(...)` |

### Words

| Word | Meaning |
|---|---|
| Actor | Anything spawned in the world |
| Blueprint | Template for an actor |
| Client, server | Your script, and the simulator |
| Ego vehicle | The car you control |
| Ground truth | What the simulator knows exactly |
| NPC | A car or person that you do not control |
| OpenDRIVE | File format that describes roads |
| Spectator | The free camera of the CARLA window |
| Tick | One step of the simulation |
| Waypoint | A point in the middle of a lane |

### Learn more

- [CARLA documentation for 0.9.16](https://carla.readthedocs.io/en/0.9.16/)
- [Python API reference](https://carla.readthedocs.io/en/0.9.16/python_api/)
- [CARLA on GitHub](https://github.com/carla-simulator/carla)

CARLA's code uses the MIT licence and its assets use CC-BY. If you publish pictures or videos, credit
the CARLA team.
