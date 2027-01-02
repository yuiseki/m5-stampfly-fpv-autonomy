# Flying on the position worked out from the gate's corners

English | [日本語](gate-state.ja.md)

The first approach, a network that turns images straight into sticks, never passed the real gate ([flight log](flight-log.md)). When it failed, we could not tell whether it had misread the image or flown badly. So we split the job into three. The structure follows [this video about tAInyPilot](https://www.youtube.com/watch?v=Xip9WiQ0mCw).

```mermaid
flowchart LR
    I["Camera image"] --> C["Corners<br/>U-Net"] -- "8 corners" --> F["State<br/>Kalman filter"]
    F -- "position, velocity, heading" --> P["Policy<br/>small network"] -- "tilt, heading" --> V["ALT_HOLD on the vehicle<br/>400 Hz"]
    F --> H["Formula<br/>height_stick"] -- "climb rate" --> V
    V -- "attitude, flow, height" --> F
```

| Step | What it does | Files |
|---|---|---|
| 1. Corners | A small U-Net finds 8 corners of the gate's front face (4 of the opening, 4 of the outer frame) in the 640×480 image, scaled to 320×240 | `gate_corners.py`, `scripts/train_corners.py` |
| 2. State | A Kalman filter works out position, velocity and heading relative to the gate from the corners, attitude, optical flow and height. Not learned | `gate_filter.py`, `gate_tracker.py` |
| 3. Policy | A small network that sees only the estimated state. Trained with PPO | `Env.state_obs`, `train_teacher.py --state-policy` |

All you need for your own gate is a file with its dimensions (`configs/setups/`). You do not need a reconstruction of your room.

## 1. Corners

- It is trained on rendered images only, without any labels made by hand. The gate and its stand are drawn over photos without a gate (`--photos`) or over synthetic rooms, with changes of brightness, backlight, blur and noise.
- One image takes 6.6 ms on 4 cores of a desktop CPU, 3.2 ms on an Apple M4 Max and 22 to 25 ms on a Raspberry Pi 5 (measured).
- A trap: GroupNorm takes the first axis as the batch. Given a single image without a batch axis it computes something else, and the detection rate on synthetic images fell from 0.83 to 0.18. The code now adds the axis itself.

## 2. State

- The camera's mounting angles and the scale of the optical flow's velocity are estimated in flight. On our vehicle the camera looked down by about 16° on one day and 8° on another.
- Close to the gate its corners leave the picture. The filter then goes on with attitude and optical flow. When we switched the corner corrections off in the records of two real flights, the error grew by 4.2 cm (median) in 0.4 s and 7.4 cm in 1.0 s (17 cm at the 90th percentile). Without optical flow it was 24 cm in 1.0 s.
- Corners that should be out of view are ignored even if the network finds them. It had taken things behind the opening for corners and judged a centred vehicle to be 16 cm off.
- The downward range sensor measures whatever is below: the floor, a stool, a treadmill. When the range changes by more than 7 cm within 0.1 s, the floor has changed, not the vehicle. Near the gate the filter picks the surface that fits the height so far, from those in the setup file and those it has found on the way.
- With `estimator.steady_climb: true` the filter uses the vehicle's climb rate everywhere. Set it if your vehicle runs the `firmware/app/floor_step.hpp` of 2026-12-28 or later.
- Compared with photogrammetry on two real flights, the position was off by 3.5 to 4.6 cm (median) at 0.3 to 0.6 m from the gate. Neither video had been used for training. For about 2 seconds after the start of position hold the error can exceed 30 cm.

### A pose from one image

The filter starts from, and checks itself against, a position worked out from a single image. At first we left the camera's direction free and threw the image away if the direction was impossible. But a few pixels of error in the corners turn that direction by 20 degrees, so more than half of the good real images were lost. Now the fit uses what the vehicle knows, its roll and pitch and the range of the camera's mounting angles. In the records of four real flights the number of images that give a position rose from 3 to 32, 39 to 78, 82 to 196, and 5 to 27.

## 3. Policy

- It is not shown anything the real vehicle cannot know (mass, thrust, delays). Its position gets errors like those measured on the state estimate (`estimator` in `configs/default.yaml`).
- Its job ends 0.3 m behind the gate (`course.hand_over`). When it was also rewarded for stopping there, 124 of 171 failures of vehicles with enough thrust were frames touched after the pass.
- Vehicles that need more than 0.88 motor duty just to hover are left out of the training (`randomize.max_hover_duty`).

### What the policy does not decide (GUIDE)

When the policy also set the thrust, it made the opposite decision in states it had not met in training: it was below the centre and sinking, and took thrust away. So the work is split:

- The policy: tilt forward, back, left and right, and heading.
- A formula (`deploy.height_stick`): the climb rate, from the height difference to the gate's centre.
- The vehicle (ALT_HOLD, 400 Hz): climb rate and attitude. When the motors reach their limit, heading gives way first, then thrust (`firmware/app/mixer_priority.hpp`).

## Testing the whole chain (`scripts/closed_loop_gate.py`)

Rendered images go through the corner network, the filter, the policy and the vehicle model, with the same code as the flight tool. The rooms in the background are those the corner network was trained on, so it is easier than reality.

A gate on a stand that changes with every episode (`setup=gate_on_stand`: a round stool or a small table, 40 to 60 cm high) gave the following. "Uneven motors" means a constant yaw torque like that of our vehicle.

| Policy | Policy alone, uneven motors (4096 episodes) | Policy alone, even motors (4096) | Whole chain (40) |
|---|---|---|---|
| Trained in 5 stages, from a teacher that sees the true position | 0.840 | 0.964 | 27 |
| Trained with the single command below | 0.843 | 0.965 | 29 |

These are from 2026-12-26. With the changes since then, the milk carton gate on a treadmill was passed 40 times out of 40 (before the treadmill's motor hood was added to the simulation, see below).

## Train your own

We do not publish the trained weights. Run this in `sim/` (`$LIM` and the installation are in [setup.md](setup.md)). We used one RTX 3060 with 12 GB (on a GPU, replace `.venv` with `.venv-gpu`).

First measure your gate and write it into `configs/setups/`. Copy the file that is closest:

| Setup | Gate |
|---|---|
| `milk_carton_gate` | Milk cartons on a round stool, opening 42.5 cm. The one we fly now |
| `cardboard_table_short_measured` | Cardboard on a side table, opening 41 cm |
| `gate_on_stand` | The cardboard gate on a different stand in every episode. Use this to train |

If the stool stands on something else, such as a treadmill, write that height into `course.table.stands_on`.

**Corners.** Take about 100 photos of the room you will fly in, without the gate in them. Scale them to one size above 320×240 and put them into an `.npz` as `rgb` (count, height, width, 3, uint8). Without photos, leave out `--photos` and it trains on synthetic rooms alone. 20,000 steps took about 20 minutes.

```sh
$LIM .venv/bin/python scripts/train_corners.py --out checkpoints/corners_mine --steps 20000 \
    --photos <photos.npz> --photo-prob 0.8 --override setup=cardboard_table_short_measured \
    --override course.wall_panels=3 --override course.clutter_boxes=5
```

With `--preview sheet.jpg` it writes a sheet of training images with their corners marked instead of training. Look at it before you train.

**Policy.** One command, from nothing. 80,000,000 steps took about 95 minutes. The success rate during training reached 0.87 after 16,000,000 steps (about 20 minutes) and hardly rose after that.

```sh
ONE="--override setup=gate_on_stand --override course.num_gates=1 --override course.random_num_gates=false --override course.room=[3.6,3.0,2.4]"
FLY="--override course.hand_over=0.3 --override course.stop_beyond=0.6 --override randomize.max_hover_duty=0.88 --override randomize.control_delay=[0.006,0.035]"
$LIM .venv/bin/python scripts/train_teacher.py --state-policy --out checkpoints/state_mine --steps 80000000 $ONE $FLY \
    --override reward.pass_speed=10.0 --override reward.time=0.05
```

For a policy that leaves the climb rate to the vehicle, as we fly now, add `--override action.guide=true`.

Do not leave out `reward.time`. Without it the reward for keeping the gate in the middle of the picture (`reward.perception`, up to 0.05 per step) pays for just hovering in front of the gate. A policy trained for 46,000,000 steps without it had a success rate of about 0 and ran out of time in 0.86 of the episodes.

**Try the whole chain.**

```sh
$LIM .venv/bin/python scripts/closed_loop_gate.py --policy checkpoints/state_mine/teacher.pkl \
    --corners checkpoints/corners_mine/corners.pkl --episodes 40 --override setup=gate_on_stand $FLY
```

`--frames-dir <directory>` writes the vehicle's images with the corners it found. With a policy trained with `action.guide=true`, give that override here too.

## Fly

```sh
sim/.venv/bin/python sim/scripts/watch_gate.py --port <bridge> --net <corner network>     # in your hand: is the position right?
sim/.venv/bin/python sim/scripts/fly_policy.py --port <bridge> --gate-policy <policy> --corners <corner network> \
    --setup milk_carton_gate --duration 8 --i-have-approval
```

The vehicle takes off and climbs to the height of the gate's centre while it looks for the gate and checks the battery, all at once. As soon as it is within 15 cm of that height and sure of its position, the policy takes over. There is no need to hover first, because the position is worked out in flight.

It lands without going to the gate if it is not sure of its position within `--find-timeout` seconds, if the battery is below 3.75 V in hover (`--min-hover-bat`), or if the motors need more than 83 % just to hover (`--max-hover-duty`).

With `--wait-for <file>` it loads everything and waits. While it waits it checks the links, the video and the battery again and again, and prints `READY TO ASK` once two checks in a row were good: only then is the pilot asked. When the file appears it takes off at once, or, if the links have become bad, refuses at once. Nobody is to stand beside a vehicle that takes off half a minute after the word.

Results are in the [flight log](flight-log.md).

## Laps through one gate

Through the gate, round its side back to the front, and through again (`configs/setups/loop_one_gate.yaml`). **On the real vehicle it has worked once in eleven flights, the landing after it not ([flight log](flight-log.md#2026-12-28-three-laps-through-one-gate)). All numbers here are from the simulator.**

- **Left and right.** The policy is trained to go round the left side. `--mirror` flies the same policy mirrored, round the right side.
- **Which way to turn about.** Behind the gate the policy turns to see it again. Ours had learned to turn away from the side it goes round, because that takes less turning. In our room that is towards a wall 25 cm away. `reward.wrong_turn` makes looking to that side cost something. Policies trained with it have not been flown yet.
- **Seen from behind.** The frame looks the same from behind, and the filter knows which side the vehicle is on. From 0.35 m behind the gate on, it uses the corners seen from there.
- **Drift out of view.** In one real flight the vehicle turned all the way round without seeing the gate for 8.4 s, and its estimate drifted by about 0.7 m sideways. `closed_loop_gate.py --flow-drift 0.10` adds a similar drift (0.5 m standard deviation in 8 s). Without it the results look better than they are. The filter estimates the slow error of the flow velocity while it sees the gate, and takes it off while it does not. The simulated drift has the same form as the filter's assumption, so the gain on the real vehicle may be smaller.
- **Seen from the side.** On a lap the gate is seen at angles of 60 to 70 degrees, but the corner network had learned mostly frontal views. `train_corners.py --loop-prob 0.6` draws 60 % of the training images from positions on a lap. On rendered images the detection rate rose from 37 % to 83 % at 55 to 65 degrees and from 10 % to 78 % at 65 to 75 degrees. Frontal views stayed the same.
- **Training.** `estimator.edge_deg=75` tells the training that a gate seen almost edge-on gives no position. Rewards: `reward.perception=0.30`, `reward.time=0.15`, `reward.gate_pass=25`, `reward.crash=20`.
- **Space.** With `course.keep`, the distances from the gate's centre to what stands in front, behind, left and right, the policy learns to stay inside. In flight, `--keep` lands the vehicle when the estimated position leaves it.

### Results in the simulator

The whole chain from images to policy, with the drift above and the gate on a treadmill. The number of episodes with three laps:

| Change | Three laps |
|---|---|
| As of the evening of 2026-12-27 | 15 / 30 |
| Corner network for side views, estimate of the flow's error (same policy) | 25 / 30 |
| Rules for being lost, counting of passes, pose from one image (same policy) | 27 / 30 |
| Policy trained with the measured centre of mass, every second image, new random seeds | 72 / 80 |
| The same with the treadmill's motor hood added (`--box`) | 3 / 40 |
| Filter that accepts surfaces it finds on the way, new random seeds | 105 / 120 |

The first three rows use the same 30 episodes, which we looked at while fixing things, so they are optimistic. In the last row the first pass succeeded in all 120.

Most of what we fixed was not the policy but a rule around it: landing because "the gate is lost" with a position that was almost right, counting a wobble of a few centimetres beside the gate as a pass outside it, and believing two points that fit by chance after a time without seeing the gate.

### Your own room in the simulator

The simulator above knows the gate and what it stands on, and nothing else in the room. We measured our room from photos (131 from a phone, camera positions by COLMAP), took the scale from the gate and placed the furniture as boxes. The first runs in it found what the empty room had hidden:

| In the room, 40 episodes each | Three laps |
|---|---|
| The way back that had 117 / 120 in the empty room | 22 / 40 |
| Slower onto the gate's axis (0.6 m/s) | 19 / 40 |
| Also 0.12 m instead of 0.35 m on behind the gate before it brakes (`--leave`) | 38 / 40 |
| The same, with the estimate 15 cm ahead as in a real flight | 40 / 40 |

These are results of the simulator. Most of the failures were a chair 0.77 m behind the gate. A tape measure is enough for such a model:

```python
from stampfly_fpv.room import Room
# u: metres behind the gate's plane (in front: negative), v: to its right, h: above the floor. Without the gate and its stand
Room.from_boxes([((0.77, 1.16), (-0.35, 0.20), (0.0, 1.0)),       # a chair with a bag on it
                 ((-1.7, 0.3), (1.15, 2.2), (0.0, 0.65))],       # a bed
                bounds=((-2.4, -0.6, 0.0), (1.5, 2.4, 1.9))).save("room.npz")
```

`closed_loop_gate.py --laps 3 --round --room room.npz` then computes the downward sensor's range from it and ends an episode when the vehicle touches something. `--room-reads most` takes the surface that fills most of the sensor's view instead of the nearest one, which fitted our real ranges slightly better.

If you use photos: a gate with the same print on both sides misleads COLMAP. It took the front for the rear and still reported all photos and an error of 0.6 pixels. Check the result against sizes you know.

### Laps on the real firmware in the simulator

The simulator above is a model of our own. After flight 11 we flew the laps on the vehicle's real firmware instead (SILS, [setup](setup.md#sils-the-real-firmware-in-simulation)): `scripts/sils_laps.py` runs the flight tool itself, `fly_policy.fly()`, from the countdown to the landing, with the arguments of a real flight. The room is a grid of heights for the firmware's range and flow sensors, and a flight ends when the vehicle touches something.

```sh
$LIM .venv/bin/python scripts/sils_laps.py --policy checkpoints/state_guide1/teacher.pkl --corners checkpoints/corners_home3/corners.pkl \
    --room room.npz --episodes 20 --thrust-eff 0.84 0.92 -- --laps 3 --round right --turn 0.35 0.8 --way 0.35 0.68 1.05 0.8 1.0 --hand-over 0.02
```

**All numbers in this section are from this simulator, not from flights.** A flight counts when the vehicle passed the gate three times and stood on the floor where it took off.

| Condition, in a model of our room | Three laps and home |
|---|---|
| As in the flights of 2026-12-28 | 43 / 60, and 22 / 30 with other random numbers |
| More sensor noise (`--noise n2`) | 20 / 30 |
| Put down 0.18 to 0.33 m right of the axis | 20 / 30 |
| No false ranges behind the stool (`--stray 0`) | 23 / 30 |
| Camera 15 to 25° down (`--camera-pitch -25 -15`) | 17 / 30 |
| Telemetry up to 0.15 s late every 6 s (`--late 6 0.15`) | 17 / 30 |
| Telemetry up to 0.3 s late every 3 s (`--late 3 0.3`) | 10 / 30 |

So about seven flights in ten, one lap in eleven lost, and late telemetry is the weak point. What it found that our own model had not shown:

- The firmware's landing keeps the vehicle level and holds no place: it drifted up to 1 m while it came down. Now the flight tool brings it down to 0.18 m under guidance, at home, and lands from there.
- The firmware's "hold here" takes effect 0.1 s after the order, and not at all once the landing has begun.
- The firmware's height hold follows a floor that rises slowly (a quilt, the blurred edge of a box). Behind the gate the flight tool no longer corrects the height, except down when the range itself is longer than the gate is high.
- The half circle followed its orders late and came out faster and wider. It now aims by the turn rate it measures.
- From the pass to the next sight of the gate the vehicle flies 2.5 m in 2 s on its velocity alone, and is then 0.11 to 0.13 m off (sd). Between the gate's post and a bed there are 0.3 m to either side. The velocity the vehicle reports is off by 0.1 m/s (rms); the filter adds little to that and cannot take much away.

The failures that are left are of many kinds, a few in a hundred laps each: the post touched from behind or from its outer side, a chair behind the gate, the height lost behind the gate. Tried and taken out again, because they made it worse: a damped spring onto the axis, sinking wherever the height is unknown, an integral against drift (1 of 60 came home), and putting back the speed of before the stool.

## Measure the balance of your vehicle

```sh
sim/.venv/bin/python sim/scripts/balance.py flights/*.csv
```

It works out the offset of the centre of mass and the torque that turns the vehicle from the motor commands in hover. Write the results into `com_offset` in `configs/vehicle/`, and `com_xy` and `yaw_torque_bias` under `randomize`. Ours is 0.4 to 1.0 mm ahead over 13 flights. Before we measured, we assumed 2 mm with an error of 4 mm, so the policy also learned to fly vehicles that do not exist.

## Compare flights

```sh
python3 host/tools/flight_table.py flights/*.csv --last 5
```

It lists all flights with the same figures and marks values far outside those of the other flights with `*`. In the record of a single bad flight you will always find something that looks like the cause. Before you call it one, check in this table whether the good flights had it too.
