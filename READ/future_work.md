# Future work

What could be done next, in the order I would do it. **Nothing on this page is built.** Each idea comes
from something that was measured or seen in the two tests. The numbers in brackets are test drives; their
causes are explained in the [README](../README.md) and the [developer guide](developer_guide.md).

## 1. Small fixes for known failures

These need no new hardware and no new training.

| Fix | Problem it addresses | How to check it |
|---|---|---|
| Compare only the three lamp positions, not every coloured pixel in the box | The car waited at green because of a beige house (859) | Lamp check on sunset pictures with bright backgrounds |
| Require "free" for one second before moving | The car crept into a standing bus (854) | Staged scene: stop beside a bus |
| Predict vehicles sideways, but only while the whole box is in the picture | A car crossed from the right (863) | Staged scene: a crossing car at a junction |
| Check "too late to stop" again when the speed drops | The car passed a red light it could have stopped for (870) | Unit test, then a staged slow van |

**The risk:** every fix can cause a new failure, as the lamp check of version 2 did. So each one needs its
own test first, and tuning stays in Town01.

## 2. See more

One forward camera explains the failures that no rule can fix: people and cars beside the car (822, 863,
897) and lights that are out of view while waiting (822, 890).

| Option | Gain | Cost |
|---|---|---|
| Two side cameras, checked less often than the front one | Sees crossing traffic and people in turns | More graphics memory and time. Must be measured on the 4 GB card |
| One wider front camera | Simple, one picture | Distant objects get smaller, and both networks must be trained again |
| Stereo camera or radar in the simulator | Direct distance and speed | No longer a pure single-camera project |

I would try the side cameras first.

## 3. Better training pictures

- More **close and large vehicles**, because the detector loses a bus that fills the picture.
- More **traffic lights from nearby**, at night and in rain (829).
- More **yellow lights**: training had only 204, against 1,133 red ones.
- A separate class for **riders**, who are sometimes labelled as pedestrians.
- More towns for training. One town teaches one style.

## 4. Measure more precisely

- **More drives.** To show that collisions were halved, about 600 drives per version are needed, not 50.
  At 3 to 4 minutes each, that is about 35 hours per version. It must run in parts, without other programs.
- **The same routes for both versions.** Then luck with the route no longer hides a difference.
- **More dangerous moments.** Staged scenes give an answer faster than waiting for rare events.
- **A new test town**, because Town02 has now been seen in two tests.

## 5. Closer to a real car

| Step | Why |
|---|---|
| Add errors to the car's position | Real GPS is not exact. Here it is perfect |
| Run without waiting (asynchronous mode) | Only this shows whether the computer is fast enough |
| Half precision or TensorRT | Makes the networks faster on the same card |
| Test on real videos, without driving | Shows how large the step from simulation to reality is |
| ROS 2 interface | The common way to connect parts on real robots |

## 6. Research ideas

- Compare this stack with an **end-to-end network** on the same routes.
- Replace the state machine's speed choice with **model predictive control**.
- Use a **depth network** instead of the flat-road formula, and compare the distance errors.

## What should stay the same

1. While driving, the car sees only through its cameras.
2. Freeze the code before a test, use new seeds, and count every drive.
3. Report the failures as clearly as the successes.
