# Demo video

The finished video is 54 seconds long, Full HD, 20 frames per second and has no sound:

- `video/demo.mp4`: best quality, 140 MB
- `video/demo_small.mp4`: for uploading, 38 MB

| Time | Content |
|---|---|
| 0:00 | Title: driving towards Marienplatz, with the Frauenkirche behind the New Town Hall |
| 0:04 | Stops at red and goes at green on Marienplatz. The waiting part is 20x faster |
| 0:14 | Keeps its lane, with the Siegestor ahead |
| 0:19 | Keeps its distance, with the Olympic Tower ahead |
| 0:23 | Slows down for a red light, with the BMW tower ahead |
| 0:28 | Brakes for a pedestrian. This one is staged |
| 0:33 | Follows a car at night |
| 0:37 | How it works |
| 0:42 | Results of the final test, next to version 1 |
| 0:47 | Two failures from the test |
| 0:51 | Credits |

The Munich landmarks are simplified models, added only for this video. The last picture of the video says so.
The [developer guide](developer_guide.md) explains how they are built.

## Why it is sharper than the other videos

The car sees 640x360 pictures, and the networks were trained on them, so that cannot simply be
changed. Instead, the drive is recorded and then **replayed** in front of Full HD cameras. The boxes
and the green lane are what the car really saw at that moment. The replayed car was never more than
2 cm away from the original drive. The video says this in small print; keep that line.

## Make it again

```powershell
$py = "C:\carla_av\venv\Scripts\python.exe"
& $py scripts\start_carla.py --town Town02 --video

# 1. Drive and record. Every scene, or only some: --scenes centre north
& $py scripts\demo_drive.py

# 2. Film: scene, start and end in seconds
& $py scripts\demo_render.py walker 6 12
& $py scripts\demo_render.py night 51.5 57

# "north" and "centre" are filmed in parts, and each part gets its own name
& $py scripts\demo_render.py north 4 16 --save-as tower
& $py scripts\demo_render.py north 48 55.5 --save-as bmw
& $py scripts\demo_render.py centre 32.5 39 --save-as gate
& $py scripts\demo_render.py centre 172 206 --save-as square

# 3. Put it together. CARLA is not needed any more
& $py scripts\demo_edit.py
```

- CARLA once crashed after several replays in a row. If that happens, start it again and go on with the next one.
- A new drive can differ slightly, so check the times.
- The failures come from the test videos in `C:\carla_av\runs\evaluation_v2`.
- The order and the texts are in `configs/demo.json`.

## When you publish it

- Do not say "real-time" or "safe". Neither was shown.
- Keep the failures. They show that you measured honestly.
- Keep the credit to the CARLA team, and the note about the landmarks.

The small version is attached to the [GitHub release v2.0](https://github.com/PrahasHegde/Auto_car/releases/tag/v2.0), and the README links to it. To
replace it: `gh release upload v2.0 video\demo_small.mp4 --clobber`.
