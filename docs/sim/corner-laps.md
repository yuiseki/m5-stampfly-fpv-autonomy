# Laps on the gate's corners alone

English | [日本語](corner-laps.ja.md)

Status 2026-12-31: three to seven laps through one gate and a landing, on the vehicle's firmware in a simulator, flown by the
flight tool itself. Flown three times on the real vehicle: once three laps and a landing, once a crash after the first pass, once two laps, ended by the vehicle's own height limit ([flight log](flight-log.md)). No map of the room and no second computer: the same corner detector as in
[gate-state.md](gate-state.md), which has flown on a Raspberry Pi 5 alone.

[room-map.md](room-map.md) says that the corners are not enough. That was true of the filter and policies of that time: seven
trained policies made three laps in 29 to 66 % of the flights. The gate is still out of view for 1 to 2 s in every lap. What
changed is how well the vehicle knows its place meanwhile.

## What changed

| | Before | Now |
|---|---|---|
| Without a corner | speed by the vehicle's optical flow | speed by tilt and thrust, less the air's drag; optical flow believed only as far as it was right on a real flight |
| Place 0.5 / 0.8 / 1.2 / 1.6 s after the last corner, on eleven real flights (median) | 12 / 15 / 17 / 21 cm | 7.5 / 11 / 11 / 12 cm |
| Corners seen again | the first pictures could throw it aside | far only with pictures that agree on where to; seven corners that go on agreeing always win |
| Height beside the gate | the vehicle's own, up to 0.4 m wrong behind the stand | the range to the floor where nothing lies |
| Policy | trained with errors of 0.12 m/s while blind | trained with the errors above, and with drag |
| After the last lap | held position behind the gate | flies on until it sees the gate again, comes down in front of it, looking at it |

The drag is 1.1 m/s² for every m/s. It comes from one real flight, whose path the camera and the room map gave.

## Results

The vehicle's firmware in the simulator (`scripts/sils_laps.py`), with the author's room as measured. A flight counts when it made
its laps and came down within 0.35 m of where it was told to. Policies and filter were fixed before; every row has its own seed.

| Condition | Flown | Laps and landing |
|---|---|---|
| 3 laps, policy 21a | 20 | 20 |
| 3 laps, policy 20a, the same flights | 20 | 20 |
| 5 laps | 24 | 23 |
| 7 laps | 16 | 16 |
| 3 laps, telemetry up to 0.3 s late every 8 s | 16 | 14 |
| 3 laps, 4 of 10 pictures used | 16 | 15 |
| 3 laps, camera looking 4 to 20° down | 16 | 16 |
| 3 laps, drag 0.6 instead of 1.1 | 16 | 15 |
| 3 laps, weak motors | 4 | 4 (12 more refused to start: more than 83 % power to hover) |

In all these rows a picture was 71 ms old when the policy first used it. In 22 real flights on the Raspberry Pi 5 it was 94 ms (median
of 1893 pictures). So we repeated the flights with older pictures, the 3 laps with the same seed as the first row:

| Condition | Age of a picture (median, 95 %) | Flown | Laps and landing |
|---|---|---|---|
| 3 laps, as late as the real ones | 94, 108 ms | 24 | 24 |
| 5 laps, as late as the real ones | 94, 108 ms | 16 | 15 |
| 3 laps, later still, 6 of 10 pictures used | 122, 136 ms | 24 | 20 |

The four failures of the last row had flown their 3 laps and saw the gate again, but did not land: the rule wanted a picture younger than
0.12 s, and none was. They flew on until they touched something. Now two pictures with the gate's corners are enough, however late they
come, and it flies one lap more at most. The same 24 flights again: 24 landed.

### With the delays of real flights

A constant delay is too kind. On 25 real flights (240 s) no picture came for more than 0.1 s 67 times, for more than 0.2 s 18 times, once
for 1.5 s, and then all came at once. The simulator now plays back these delays, picture by picture (`configs/measured/picture_delays.txt`).
That showed a second fault: while no picture came, the filter went by the throttle alone and did not use the height the vehicle measured.
In one flight the vehicle climbed 0.6 m unnoticed. Now what it measures counts after 0.15 s without a picture. Before and after are the
same flights:

| Condition | Flown | Before | After |
|---|---|---|---|
| 3 laps | 24 | 23 | 23 |
| 3 laps, new seed | 32 | | 31 |
| 5 laps | 24 | 23 | 23 |
| 7 laps | 16 | 16 | 16 |
| 3 laps, slower computer (a picture is 118 ms old, median) | 16 | 14 | 15 |
| 3 laps, telemetry up to 0.3 s late every 8 s | 16 | 16 | not repeated |
| 3 laps, only the delays of the flight with the 1.5 s, over and over | 24 | 11 | 17 |

Of the four failures after the change outside the last row, two were that one gap of 1.5 s just before the gate: the vehicle flew on blind,
9 cm off to the side, and touched the frame. One was ended by the vehicle's own height or speed limit after the third lap, one turned too
wide on the slower computer after 1.8 s without corners.

16 of 16 is compatible with a true rate of 80 %. The same map of the room with the same filter setting: 15 of 16 and 16 of 16. So the map
adds nothing that these numbers could show.

A second simulator of our own (`scripts/closed_loop_gate.py`), flights not used for any choice: corners alone 89 of 96 (3 laps) and
41 of 48 (5 laps), map 93 of 96 and 46 of 48. This was before the corrections to the filter below.

## The simulated vehicle has to be the real one

The first flights on the firmware failed, then nearly all succeeded, then failed again. Each time the simulated vehicle was not ours:

| | As it came | Real vehicle | Now |
|---|---|---|---|
| Mass | 37 g | 46.7 g | 46.7 g |
| Thrust in hover | 0.32 N | 0.49 to 0.52 N (9 flights) | 0.50 N |
| Motor commands, change from row to row (of 1000) | 214 to 255 | 19 to 38 (6 flights) | 35 to 45 |
| Motors at their limit | 8 to 18 % | 0 to 1 % | 1 to 2 % |
| Drag | none | 1.1 per second | 1.1 |
| Age of a picture when first used, median | 71 ms | 94 ms (22 flights) | 94 ms |

These are the defaults of `sils_laps.py` now. Its results before 2026-12-31, in [gate-state.md](gate-state.md) and the
[flight log](flight-log.md), are of the 37 g vehicle.

And the filter was wrong where only simulations had been used to tune it: replayed on eleven real flights it stayed 1.1 m off
for 10 s of one, with eight corners in view. Those recordings are tests now (`tests/test_gate_filter.py`).

## Try it

```sh
sim/sils_app/build.sh
cd sim
LIM="systemd-run --user --scope -q -p MemoryMax=10G -p MemorySwapMax=0 -p CPUQuota=400% --"
$LIM .venv/bin/python scripts/sils_laps.py --policy <policy>/teacher.pkl --corners <corners>/corners.pkl \
    --setup loop_corners_treadmill --room <room>.npz --episodes 20 -- \
    --mirror --laps 3 --duration 36 --hand-over 0.15 --land-at -1.05 0.40 --keep 1.6 1.1 0.22 1.6
```

What follows `--` are the arguments of `fly_policy.py`. `loop_corners_treadmill.yaml` holds the author's stand: write your own. Without the
right heights of what stands under the gate, 2 of 6 flights succeeded instead of 7 of 8 (on the 37 g vehicle). `--land-at` with a first
number below 0 is the landing in front of the gate. Trained weights are not published.

## Not known

- Two real flights say nothing about the success rate. In the second it probably reckoned itself too far behind the gate and touched the right post. Why the vehicle spun on the way down is not known. Before it, on the Pi 5, two recorded flights played back in real time through the parts of the flight tool: the new filter takes 1 to 2 ms more per picture than
  the one that has flown. Nothing was sent to a vehicle.
- The corners come from drawn pictures. On real pictures the filter was tested by replaying flights, not in closed loop.
- The drag is from one flight, the velocity error too.
- Behind the stand the simulated vehicle's own height goes wrong more often than the real one's (3 of 10 real passes by 0.2 m).
- The delays are from one room and its Wi-Fi. A gap of more than 1 s just before the gate is the weakest point: nothing makes the vehicle
  wait in front of it.
- Late telemetry: 14 of 16, and 16 of 16 in other flights with the delays of real pictures. Too few to say more.
