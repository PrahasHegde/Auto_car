# Demo video

The finished video is 40 seconds long, Full HD, 20 frames per second and has no sound:

- `C:\carla_av\runs\demo\demo.mp4`: best quality, 127 MB
- `C:\carla_av\runs\demo\demo_small.mp4`: for uploading, 30 MB

| Time | Content |
|---|---|
| 0:00 | Title over the driving car |
| 0:03 | Keeps its lane at sunset |
| 0:09 | Stops at red and goes at green, in rain. The waiting part is 20x faster |
| 0:16 | Brakes for a pedestrian. This one is staged |
| 0:21 | Follows a car at night |
| 0:25 | How it works |
| 0:30 | Results of the final test |
| 0:34 | Two failures from the test |
| 0:38 | Credits |

## Why it is sharper than the other videos

The car sees 640x360 pictures, and the networks were trained on them, so that cannot simply be
changed. Instead, the drive is recorded and then **replayed** in front of Full HD cameras. The boxes
and the green lane are what the car really saw at that moment. The replayed car was never more than
1 cm away from the original drive. The video says this in small print; keep that line.

## Make it again

Start CARLA with `--town Town02` first.

```powershell
$py = "C:\carla_av\venv\Scripts\python.exe"
& $py scripts\demo_drive.py                      # 1. drive and record
& $py scripts\demo_render.py walker 6 12         # 2. film each scene: name, start, end in seconds
& $py scripts\demo_render.py sunset 62 72.5
& $py scripts\demo_render.py night 51.5 57
& $py scripts\demo_render.py rain 34 61
& $py scripts\demo_edit.py                       # 3. put it together; CARLA is not needed
```

The order and texts are in `configs/demo.json`. A new drive can differ slightly, so check the times.

## When you publish it

- Do not say "real-time" or "safe". Neither was shown.
- Keep the failures. They show that you measured honestly.
- Keep the credit to the CARLA team.
