# Laps with the position from a map of the room

English | [日本語](room-map.ja.md)

Status: worked out in the simulator on 2026-12-29 and 30. Not flown yet. What was measured on recordings of real
flights, what was measured in the simulator and what is assumed are kept apart below.

The laps of [gate-state.md](gate-state.md) took the position from the gate's corners and the height from the range to
the floor. Fifteen real flights ended at three laps once. This page is the method that replaced it, and the reasons.

```mermaid
flowchart LR
    I["Camera image"] --> C["Corners<br/>U-Net, 41 Hz"] --> F["State<br/>Kalman filter"]
    I --> M["Room map<br/>XFeat + LighterGlue + PnP<br/>6 to 10 Hz, 0.2 s late"] --> F
    F -- "position, velocity, heading,<br/>time without a position" --> P["Policy<br/>small network, 50 Hz"]
    P -- "throttle, tilt, yaw rate" --> V["Vehicle"]
    P -- "throttle, tilt (as ordered)" --> F
    V -- "attitude, flow, climb rate" --> F
```

## Why the corners are not enough

A gate seen through a camera with 82 deg across leaves the picture before the vehicle reaches it. Counted corner by
corner in the training environment (at least four of eight in the picture):

| Speed through the gate | Shortest time with fewer than four corners |
|---|---|
| 0.6 m/s | 1.16 s |
| 1.0 m/s | 0.70 s |
| 1.5 m/s | 0.47 to 0.56 s |

The corners leave about 0.35 m before the gate's plane and return when the vehicle has turned round behind it; turning
faster hardly helps. Seven trainings on the corners alone stayed between 29 % and 66 % of three laps, and the term that
decided it was the error that grows while nothing is seen (without it: 163 of 256 instead of 89).

Real recordings say the same. With the camera-against-the-map path of one flight as the reference, the flight tool's
own estimate was wrong by 3 to 6 cm (std per axis) while the corners were in view and by 6 to 17 cm, with 25 cm of
bias sideways, after 0.6 s without them. The opening leaves 15 cm on each side.

## The room map

[`scripts/room_map.py`](../../sim/scripts/room_map.py). A 3D Gaussian splat of the room is trained from photos (131
photos, 26 minutes with Brush on one GPU). From it 432 views are drawn: a 0.4 m grid over the flight volume, two
heights, eight headings. A picture from the vehicle is matched against the nearest three views (XFeat keypoints,
LighterGlue), the matched keypoints get their 3D points from the splat, and PnP with RANSAC gives the camera's pose.

Measured on the author's recordings (the camera is the vehicle's own, VGA JPEG over Wi-Fi):

| | SIFT | XFeat + LighterGlue |
|---|---|---|
| Hand-held walk, 188 pictures: placed | 49 % | 85 % (30 inliers or more) |
| ... of the 38 without gate corners | 6 | 24 |
| Against photogrammetry (90 pictures) | | median 1.5 cm, 90 % 3.9 cm |
| A real flight, 273 pictures at 10 Hz: placed | | 272 |
| ... of the 87 moments the flight tool had no corners | | 87 |

A position with fewer than 30 inliers is not used (one with 6 to 30 was 48 cm off). The light version (500 keypoints,
three views, four CPU threads, no GPU) takes 99 to 170 ms a picture and differs from the full search by 1.3 cm
(median; 8.1 cm at 99 %). A microcontroller cannot run it, and a Raspberry Pi 5 has not been measured; the plan is a
laptop on the ground. How often positions arrive matters: with gaps of 1.0 s in 30 % of the time a pass fails nine
times as often as with gaps of 0.3 s in 10 %.

## What the filter needed

Found in the closed loop ([`closed_loop_gate.py --map-fix`](../../sim/scripts/closed_loop_gate.py): camera frames
drawn, the corner network, the filter and the flight tool's code as in flight; the map's positions are the true ones
with the measured errors, not drawn and matched).

| Change | Five laps, 12 flights |
|---|---|
| Positions from the map, applied at the time they were true (`GateFilter.position`) | 0 |
| ... the height from them, not from the range to whatever lies below | 0 |
| ... the height predicted from the throttle the policy orders (`order(lift=)`) | 5 |
| ... the vehicle's climb rate used near the gate too (`estimator.steady_climb`) | 9 |

A position arrives 0.2 s late, and a policy that works its own throttle has moved 5 to 10 cm by then: the filter has
to know the throttle. Where the gate stands in the map is learned while its corners are in view (it may have been
moved since the photos; on the real flight the two sources differed by 5 to 10 cm, constantly): with the gate 6 cm off
its place in the map the laps are as good as with none.

## What the policy needed

Setup [`loop_room_map.yaml`](../../sim/configs/setups/loop_room_map.yaml).

- **A cost for coming in from the side** (`reward.cone`). A policy paid for time and passes slid in along the frame:
  34 deg between its path and the gate's normal 15 cm before the gate (median; 59 deg at 90 %). With the cost: 9 deg,
  and half the hits on the post it comes round.
- **The yaw torque as measured** (`randomize.yaw_torque_bias: 3e-4`). With 1e-3 a quarter of the simulated vehicles
  hovered with one motor at full duty, and those fell to the floor in turns. In 14 real flights the diagonal motor
  pairs differed by 0.00 to 0.15 of full duty; 1e-3 gives 0.25 (median) to 0.55.
- **Told what the flight tool knows**: the hover throttle measured before the policy starts (a vehicle with the camera
  hovers at 76 to 85 % duty and has little to spare), and for how long no position has come.
- **Gaps as long as they are**: a position that fails, fails for a stretch, and the next one is 0.2 s late. Trained
  with gaps of 0.3 s a policy turned in the opening 5 cm too early in the closed loop.

Hypotheses that did not hold, so that nobody tries them again: a reward for speed at the pass, telling the policy the
blind time without anything else, a larger room, more exploration in fine-tuning, a heavier cost for time. Training
from scratch with the time cost of this setup ends in hovering in front of the gate.

## Results in the simulator

Training environment, 256 flights of 20 laps (about 90 s each), errors as above:

| Policy | Pushes off: failures per pass | all 20 laps | Pushes on (0.4 /s, 0.25 m/s): per pass |
|---|---|---|---|
| Corners only, best of seven | (3 laps: 66 %) | | |
| Map, cone, yaw torque as measured, gaps 0.3 s | 0.06 % | 99 % | 1.6 % |
| The same in the author's room, gaps 0.5 s | 0.26 to 0.76 % | 86 to 95 % | 1.7 to 2.9 % |

The pushes are not measured: they are the margin. An attempt to measure them on a recording failed (the tilt explained
less than half of the velocity changes seen by the map, so the attempt itself is in doubt).

Closed loop, five laps, 24 flights each, the gate 3 cm off its place in the map: 21, 24, 21 and 21 of 24 for four
policies trained with gaps of 0.5 to 0.6 s; 18 of 24 for the one trained with gaps of 0.3 s.

## Not done

- No flight. The splat is of the room as it was photographed: moving the gate needs new photos.
- In the closed loop the map's positions are modelled, not drawn from the splat and matched.
- The matching runs offline here; it has to run on the ground computer at 6 Hz or more, and the delay of its pictures
  over the network is not measured.
- Whether the difference between corners and map on the real flight is a moved gate or a camera mounting angle is
  not known.
