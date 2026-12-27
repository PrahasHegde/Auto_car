# Demo video: recording plan

Goal: a video of about two minutes that shows what the car does, how it works, and what it gets
wrong. Most viewers decide in the first ten seconds, so driving comes first.

## Before you record

1. Close Chrome, WhatsApp and OneDrive. Plug the laptop in and choose Performance mode.
2. You do not have to film the screen. Every drive of the final test is already saved, with the
   overlay, as `C:\carla_av\runs\phase6\seed<number>\seed<number>.mp4`.
3. Record the staged dangers again, so that they show the final version:

```powershell
$py = "C:\carla_av\venv\Scripts\python.exe"
& $py scripts\start_carla.py --town Town01
& $py scripts\run_scenarios.py --video --out C:\carla_av\runs\demo
```

4. For one shot that shows CARLA and the overlay side by side, run the command below and record
   the screen with **Windows + Shift + S** (choose video) or the Xbox Game Bar (**Windows + G**).

```powershell
& $py scripts\drive.py --town Town01 --seed 700 --show
```

## Shots

| Time | Picture | Say or write |
|---|---|---|
| 0:00-0:10 | `seed832`, from 0:50 to 1:00. Night, stopping at a red light | "This car drives itself with one camera." |
| 0:10-0:20 | Title and the diagram from the README | "Camera in, steering and brakes out. Trained in one town, tested in another." |
| 0:20-0:40 | `seed807`, from 0:35 to 1:05, faster in the waiting part. Rain, red then green | "Green is the lane it found. It reads the light from the camera and waits before the junction." |
| 0:40-1:00 | Scenario `walker_late` | "A staged danger: a pedestrian runs out 14 metres ahead." |
| 1:00-1:10 | Scenario `lead_stops` | "It keeps its distance when the car in front stops." |
| 1:10-1:30 | Result charts from the README | "50 routes in a new town: 47 finished, 43 without any problem. 4 collisions in 19 km." |
| 1:30-1:50 | `seed829`, from 1:22 to 1:31, then `seed818`, from 1:49 to 1:52 | "It also fails. Here it calls a red light green. Here it misjudges a pedestrian in a turn." |
| 1:50-2:00 | GitHub address and credits | "Code, results and all failures are on GitHub." |

Showing failures is deliberate. It proves that you measured honestly and understand the system,
and interviewers will ask about it.

## Rules

- Write "CARLA simulator" on the screen near the start.
- If you speed a clip up, write "2x" on it.
- Do not say "real-time" or "safe". Neither was shown.
- Say that the pedestrian and braking clips are staged and come from Town01, the training town.
- Credit at the end: "Simulator and 3D assets: CARLA (assets CC-BY)."

## Cutting without extra software

FFmpeg is installed. This cuts 10 seconds, starting at 50 seconds:

```powershell
ffmpeg -ss 50 -i C:\carla_av\runs\phase6\seed832\seed832.mp4 -t 10 -c:v libx264 C:\carla_av\runs\clip1.mp4
```

Windows' own Clipchamp can join the clips and add text.
