# Flight log

English | [日本語](flight-log.ja.md)

Every flight of a learned policy on the real vehicle, with the failures and what we found out about their causes. Unless noted otherwise, the numbers are measurements from the flight records (`flights/<time>-policy.csv`, telemetry at 50 Hz) and the XIAO's video.

| Date | Method | Result |
|---|---|---|
| 2026-12-08 to 25 | Student policy, straight from images to sticks | 6 flights, 0 passes |
| 2026-12-26 | Position from the gate's corners | 3 of 7 passed |
| 2026-12-27 | The same, computed on a Raspberry Pi 5 alone | 8 of 10 passed. The last two without touching the gate and without a sudden climb |
| 2026-12-28 | Three laps through one gate | 11 flights. The tenth passed the gate three times in 15.6 s, then failed to land. The eleventh hit the gate after two passes |
| 2026-12-31 | Three laps on the gate's corners alone ([how](corner-laps.md)) | 2 flights. The first passed the gate three times and landed in front of it (it spun on the way down). The second passed once, touched the right post from behind and crashed |

The program or its settings changed between flights, so none of these numbers is a success rate.

## 2026-12-08: the first four attempts

Conditions:

- Policy: the student `student_room_dnl`, trained with the room by day and night as the background, 0.06 s of jitter in the video's delay and 0 to 15 % of missing frames.
- Gate: one cardboard gate ([dimensions](real-room.md)).
- Tool: `sim/scripts/fly_policy.py`. Take off, 4 s of position hold, sticks to the policy, back to position hold, land.
- Oldest frame allowed: `--max-frame-age 0.3` (0.15 s by default), because on the floor at the start the video paused for more than 150 ms several times in 10 s.

| Attempt | Start, from the gate's front face | Policy's time | Result |
|---|---|---|---|
| 1 | About 0.7 m (from the gate's size in the video) | 4.5 s | Went back 0.48 m and sank from 0.58 m to 0.27 m |
| 2 | | | 3.84 V at rest: the tool refused to take off (`--min-start-bat 4.0`) |
| 3 | 1.0 m | 4.5 s | About 0.5 m forward, in front of the opening when the time was up |
| 4 | 1.0 m | 6.0 s | Height between 0.41 and 0.81 m, 0.35 m forward, below the opening when the time was up |

All three flights ran through take-off, hold, policy and landing without an abort, and none passed the gate. In the first, the start was closer than in training (0.8 to 1.1 m), the top of the gate was out of the picture, and the policy backed off until it saw all of it.

### Why it did not hold its height

The policy's throttle averaged 0.71 and reached 0.87, never 1.0. The vehicle had thrust left, but the policy did not ask for enough. Compared by the throttle needed to hover (commanded thrust / 0.672 N), the real vehicle was much heavier, or weaker, than the simulated one:

| | Throttle in hover |
|---|---|
| Real vehicle, position hold (12 flights) | 0.66 to 0.74 (mean of each flight) |
| Simulated vehicle, nominal | 0.605 |
| 2000 randomised simulated vehicles | mean 0.576, 95th percentile 0.674, only 1.1 % at 0.70 or above |

With a simulated vehicle matched to the real one (40 g, thrust efficiency 0.82), the same student did far worse in the simulator:

| Vehicle | Nominal | Randomised |
|---|---|---|
| As simulated until then | 0.965 | 0.578 |
| Matched to the real throttle in hover | 0.375 (0.625 collisions) | 0.086 (0.863 collisions) |

In hover, the diagonal motor pairs of the real vehicle were also 0.05 to 0.24 apart in duty. We take this as the effort against a constant yaw torque. The pair that works harder reaches 100 % first, so there is less room to climb. The simulator had nothing like it.

### What we changed

- Nominal thrust efficiency 0.85 and battery 4.10 V; randomised efficiency 0.72 to 1.10, battery 3.85 to 4.30 V, internal resistance 0.07 to 0.15 Ω.
- A constant yaw torque of up to ±5e-4 N m, with the yaw rate loop's integrator already holding it at the start of an episode.
- The student's throttle, in and out, is now relative to the throttle in hover (`train_student.py --relative-throttle`). The teacher knows the mass and the thrust. The student can only guess them from images. In flight, `fly_policy.py` measures the throttle in hover during the last second of position hold.

Success rates in the changed simulator (256 episodes, with the measured link conditions):

| Student | Night, nominal | Night, randomised | Day, nominal | Day, randomised |
|---|---|---|---|---|
| `student_room_dnl` (flown on 12-08) | 0.492 | 0.398 | 0.434 | 0.395 |
| `student_room_heavy` (trained on for 80 iterations) | 0.531 | 0.312 | 0.598 | 0.383 |
| `student_room_rel` (relative throttle, 120 iterations) | 0.969 | 0.672 | 0.914 | 0.684 |

## 2026-12-08: flights 5 and 6 (`student_room_rel`)

| Attempt | Policy's time | Result |
|---|---|---|
| 5 | 6.0 s | Right in front of the opening, 0.21 m before the gate, and stayed there until the time was up |
| 6 | 60 s planned | Stopped by the height limit after 3.7 s (range 0.23 m). Landed normally |

- We measured the position in flight 5 by registering the XIAO's frames in a COLMAP model of the room (234 of 239 frames, median reprojection error 2.7 px).
- The vehicle's own estimate from optical flow read the distance 40 % short (0.54 m instead of 0.79 m). `--max-distance` uses that estimate, so the vehicle can go half as far again.
- In flight 6, 15 % of the frames the policy used were broken JPEGs, cut off or mixed from two frames. OpenCV returned them as images, and the policy answered with large sticks and sank. Flight 5 had 1 %, flights 3 and 4 none. The receiver now drops every frame libjpeg warns about (`stampfly_fpv/jpeg_strict.py`).

### Speed through the gate

Until 2026-12-08 `pass_speed` in `evaluate.py` measured the speed after stopping behind the gate, not the speed through it. Measured again (256 episodes, night background, measured link conditions):

| Policy | Nominal: success / time / speed | Randomised: success / time / speed |
|---|---|---|
| Teacher `teacher_heavy` | 1.000 / 1.88 s / 0.38 m/s | 0.785 / 2.29 s / 0.22 m/s |
| Teacher `teacher_pass` | 1.000 / 1.80 s / 0.49 m/s | 0.773 / 2.00 s / 0.42 m/s |
| Student `student_room_rel` | 0.969 / 2.23 s / 0.30 m/s | 0.668 / 2.82 s / 0.28 m/s |
| Student `student_room_pass` | 0.895 / 1.82 s / 0.50 m/s | 0.691 / 2.23 s / 0.42 m/s |

The two `_pass` policies were trained on with a reward for the speed through the gate (`reward.pass_speed` 10 per m/s, up to 0.4 m/s).

## 2026-12-25: flight 7 (`student_room_pass`)

It reached the lower right corner of the opening, hit the right post after 3.4 s and fell. The vehicle stopped its motors by itself.

- It had enough drive forward this time: 0.72 m by its own estimate, still 0.2 to 0.3 m/s just before the post.
- It drifted 0.42 m to the right. It moved right from 1.2 s on, and sticks to the left came only in the last 0.4 s, with the post right in front.
- The video ran at about 41 fps without a single broken frame. This failure was not caused by the video.

The same day we weighed the vehicle: 46.66 g with the 320 mAh battery and 46.83 g with the 300 mAh one. We had assumed 40 g and trained on 38 to 46 g, so the real vehicle was outside the range. With the measured mass the model matches a real hover (motor duty 0.785, measured 0.778). The difference between the diagonal motor pairs was 0.91 to 0.65, the other way round than on 2026-12-06. We do not know why it changes.

After this flight we gave up going straight from images to sticks.

## 2026-12-26: position from the corners, the first passes

The gate of milk cartons (opening 42.5 cm, `setup=milk_carton_gate`) on a round stool, starting 1.1 m in front of it, no external camera. **3 of 7 flights passed and landed on the other side.**

<img src="../images/real/first-pass.gif" width="480" alt="The first pass: the drone flies through the gate of milk cartons and rises behind it">

The first pass, at real speed.

| Flight | Result |
|---|---|
| 1 | In the middle of the opening the vehicle took the stool for the floor and ended stick mode. It hit the stool and fell |
| 2 | Ended in the middle for the same reason, but coasted through and landed |
| 3 | Passed without touching. Then it misjudged its height and rose to about 1 m |
| 4 | Passed under the policy's control up to 0.3 m behind the gate, and landed. Rose to about 1.1 m on the way |
| 5 | Lost its balance in position hold and fell before going to the gate |
| 6 | Lost the gate 1 m in front of it and landed |
| 7 | Judged itself 17 cm below the centre at 18 cm from the gate, stopped and landed |

- **Battery.** In the 8 flights that day, the 5 whose voltage dropped by 0.32 to 0.40 V from rest to hover flew well. The 3 with 0.49 to 0.52 V (flights 5 and 6 and a separate hover) fell or lost the gate. The voltage at rest does not tell them apart.
- **Yaw.** In position hold the difference between the diagonal motor pairs changes a lot every few seconds, and one pair can reach 100 %. We do not know the cause.
- **Speed.** 0.5 to 0.7 m/s just before the gate, because the reward for speed stopped growing at 0.4 m/s (`reward.pass_speed_cap`).

## 2026-12-27: on a Raspberry Pi 5 alone, passes without a touch

Everything ran on a Raspberry Pi 5: telemetry, corners, policy and commands. One image took about 29 ms to work through; with the way to the computer and the waiting it was about 90 ms old when used ([field.md](../field.md)). Same gate, on the stool.

| Time | Result |
|---|---|
| 08:34 | Passed and landed. Almost stopped just before the gate |
| 08:45 | Passed fast, then came down fast to the floor |
| 09:54 | Sank in front of the gate and landed on the stool |
| 12:44 | Passed, stopped 18 cm behind it, was drawn back by position hold and touched the frame. GUIDE from here on |
| 14:30 | Passed without touching. Rose to 1.1 m afterwards |
| 16:12 | Passed without touching. Rose during the pass |
| 18:52 | Turned left by more than a full circle before going to the gate, and landed |
| 18:58 | Passed. Rose by about 30 cm during the pass |
| 19:45 | Passed without touching. No sudden climb any more |
| 20:18 | Passed without touching, 2.4 s after take-off |

Some more flights landed before going to the gate because of the battery or the link, or did not take off.

**The climb over the stool.** The edge of the stool takes 0.1 to 0.2 s to pass through the range sensor's field of view. The range shrinks by 3 to 11 cm per sample, and the vehicle's estimator took that for a fall and added thrust. `firmware/app/floor_step.hpp` keeps a second height that relies mainly on the accelerometers. When the range disagrees with it, the floor has changed. An earlier version that only looked at the size of single changes never triggered on the real vehicle, because our simulated stool had sharp edges.

**Yaw.** The unexplained torque is still there, up to about 9e-4 N m by the motor commands (the limit is 1.2e-3 N m). It changes over seconds, and it also appears in flights whose battery hardly sagged.

## 2026-12-28: three laps through one gate

The gate stood on a treadmill, 25 cm from a wall on the left. Eleven flights for laps. The tenth flew through the gate three times.

### Flight 1

Broken off inside the opening. The vehicle went into position hold just above the gate and the stool, lost its balance about 0.8 s later and fell.

- The filter on the ground had the height wrong. In front of the stool the treadmill has a motor hood, 28 cm high, and the range sensor measured its top. Near the gate the filter allowed only three surfaces: the floor, the 13 cm belt and the stool's seat. It took the hood for the belt and the vehicle for 16 cm too low. In the video, the vehicle was well above the lower edge of the opening.
- The simulator had no hood either, so its 72 of 80 had not shown this. With a hood, the same failure appeared and only 3 of 40 flights did three laps.
- Two fixes. Surfaces found on the way count as well. And when a late image is processed together with older ranges, the height of the surface is taken from that time too. After this, 105 of 120 simulated flights did three laps.

### Flight 2

Passed the gate, then rose behind it and hit the wall on the left.

- Up to turning left behind the gate, it was within what the simulator shows.
- Then the range sensor read 14 cm and 6 cm right after 56 cm. The vehicle took that for a fall at 2.5 m/s and went to full thrust. After several edges in a row, the old `floor_step.hpp` was no longer sure of its height and believed the range as it was.
- At the same time the vehicle turned past 180 degrees and the policy asked to go left. In the simulator, 48 of 51 passes that turned that far still came out on the right, so the turn alone does not explain it. We think the motors at their limit added to it, but have not confirmed that.

We rewrote `floor_step.hpp`. The old version asked whether the range fits a floor it knows. The new one asks whether the vehicle can have moved like that since the last sample. In tests with random edges, gaps and stray readings, the climb rate was off by more than 1 m/s in 367 of 1200 runs before and in 2 of 1200 now. In the records of 13 real flights it wrongly reported a changed floor in 2 % of the samples.

### Flight 3

Touched the lower bar of the gate inside the opening and fell.

- The vehicle's new height estimate was right. When it passed 8 cm above the bar, the range and the bar's height gave 0.73 m, and the vehicle said 0.75 m.
- The filter on the ground was wrong. Near the stand it did not use the vehicle's climb rate, and it threw away ranges that fitted no surface it knew. So it did not notice that the vehicle was sinking and kept asking for full descent for about 0.8 s.
- Fix: the filter uses the climb rate everywhere (`estimator.steady_climb`) and knows the top of the lower bar. Replaying this flight, the largest error of the height fell from 55 cm to within 3 cm of the vehicle's own value. This was flown in flight 4.
- The policy also turned the wrong way. It had learned to turn about to the left, towards the wall 25 cm away, because that takes less turning. All three flights went wrong around that turn. `reward.wrong_turn` makes looking to that side cost something.

### Flight 4

Passed the gate cleanly, then flew on and touched the clothes hanging behind it. It came down to the floor.

- The new policy, trained with `reward.wrong_turn`, does not turn at all. It keeps looking ahead, slides to the right and flies backwards to the front. In this flight it did not get that far.
- 0.3 s behind the gate the range sensor read 4.5 and 3.1 cm. The stock firmware takes readings below 5 cm for standing on the floor and pins position and velocity to zero, also in flight. Such readings came in the same place in flight 2. We suspect the dark, shiny treadmill, but have not checked.
- Our own `floor_step.hpp` had a fault too: with such a reading it scaled the optical flow for a ground 6 cm away, and the velocity went to nothing.
- On the ground, a rule against braking inside the opening went on for a second, because the estimate stood still in it.
- All of this is fixed, and the pinning reproduced and cured on the real firmware in simulation (`SILS_STRAY` in `scripts/sils_stool.py`).

### Flight 5

Caught the right post inside the opening and fell. The faults of flight 4 did not come back.

- The estimate was about 10 cm ahead of the vehicle and 9 cm to the left of it (drawn over the recorded images). It believed it was through and began to slide to the right.
- In the last 40 cm the corners found in the images were off by tens of pixels. The filter, sure of itself to 1 cm, threw away what did not fit.
- Fix: until it is well clear of the opening a formula, not the policy, keeps the vehicle in the middle (`GatePhase.lane`). With the same error in the simulator, posts were touched in 5 of 40 flights before and in none after. But policies that expect to move aside early then come back too close behind the gate, so we are training new ones with this rule and this error (`action.lane`, `estimator.ahead`).

### Flight 6

Passed the gate, went round to the right for 1.5 s, sank to 0.41 m on the way and was landed by the check for "too low". It tipped over while landing.

- This was the first flight with `RoundPhase`: a policy for one pass (`state_guide1`, the one of 2026-12-27) flies through, and a formula flies the way back round the right side.
- The ground side held the vehicle for 13 cm too high and told it to sink. The vehicle's own height was right.
- Two faults in `gate_filter.py`. Behind the stool the range sensor gave nothing for 0.14 s; the filter then had nothing to compare the next range with and kept the wrong floor. And it took the fast descent that followed for a floor that rises step by step, so it went on sinking.
- Both are fixed. With the recording replayed, the filter's height now stays within 6 cm of the vehicle's own.
- In the simulator the fixed version flew three laps in 117 of 120 flights, 80 of them with the estimate error of flight 5. This has not been flown yet.

### Flight 7

Passed the gate cleanly, braked where it should, and was landed at once, 0.6 s behind the gate, by our own check for "too low".

- Before it, we flew the laps in the simulator with a model of the room made from photos. There the vehicle ran into a chair 0.77 m behind the gate in most of the failed runs, so it now brakes 0.12 m behind the gate instead of 0.35 m ([Your own room in the simulator](gate-state.md#your-own-room-in-the-simulator)). In the flight it slowed down short of the chair.
- For 0.3 s the range sensor read 37 to 57 mm, with the vehicle 0.82 m up. Such readings came in the same place in flights 2 and 4. The vehicle rejected them, as it has since the fix after flight 4. The flight tool did not: one range below 0.25 m was enough to land.
- The simulator already had these false readings, but not the flight tool's landing check, so it could not show this.
- Fix: a low range now lands the vehicle only if its own height is low too, or if the range stays low for 1 s. The check is one piece of code (`Limits` in `runner.py`) that the flight tool and `closed_loop_gate.py --limits` share.
- In the simulator, with the room and this check: the old rule landed all 20 flights at the same place as the real one. With the new rule 79 of 80 did three laps with the estimate error of flight 5, and 36 of 40 without it. This has not been flown yet.

### Flight 8

Passed the gate, stopped, began to move aside to the right and caught the right post from behind. The vehicle switched its motors off at the impact.

- We measured where it really was from its pictures, with the door frame and the hanging clothes as landmarks of the room model. The estimate was 24 to 31 cm ahead. It believed it had stopped 0.47 m behind the gate; it had been 0.20 m at most. Most of the error arose 0.5 m in front of the gate, over the treadmill's motor hood, where the vehicle almost stopped and its velocity did not say so.
- Fix 1: the range sensor sees the stool's edges, and the stool stands under the gate. `gate_filter.py` now takes its position from them. In the recordings of all eight flights the edge was found; in this one it moves the estimate from +0.31 m to -0.11 m (measured shortly before: about -0.17 m).
- That alone did not help much. Stopping behind the gate and then moving aside leaves room for errors of about 0.2 m between the post and the chair. With this flight's error 10 to 15 of 40 simulated flights did three laps, whatever numbers we tried.
- Fix 2: it does not stop any more. `TurnPhase` (`--turn RADIUS SPEED`) flies half a circle behind the gate, as racing pilots do in a "ladder": through one gate, round, and through the next in the same direction. The idea and the numbers to begin with came from an answer in a chat of drone builders. The bank for the speed is fed forward, the velocity is corrected, the position only a little. It needs 15 to 20 degrees of bank and leaves about 0.3 m on both sides.
- In the room model 79 of 80 simulated flights did three laps with this flight's error, and 233 of 240 over all conditions. With 0.8 instead of 1.0 m/s on the way back and new random numbers: 119 of 120. This has not been flown yet.

### Flight 9

The first full lap: through the gate, half a circle behind it without stopping, back beside it, and through it a second time. Then it flew straight on into the clothes behind the gate and fell. 12 s in all.

- The radio was the cause. From an order to the answer that it had arrived usually takes 0.02 s; here it took up to 0.32 s in the first half circle and 0.39 s in the second pass. The pictures show the vehicle in the opening at 10.5 s, but the range sensor's reading of the stool came at 10.96 s. The ground took it for a reading of now, believed the vehicle was still in front of the gate and did not turn.
- The first half circle was too wide for the same reason. It came back over the bed, about 1.3 m beside the gate instead of 0.7 m.
- Before take-off only 10 of 15 pings had been answered. The check repeated itself, got 13 and let it go. A few minutes later, in five minutes on the floor with the video running, no frame was later than 22 ms. We do not know what disturbed the radio.
- Fixes. Telemetry carries the vehicle's clock, so `sfa/link.py` now knows how late each frame is, and the filter uses it as of when it was sent. While it is late, the filter goes by the orders it has sent, and pictures wait for the telemetry of their time. No pass begins while telemetry is more than 80 ms late. The check before take-off asks for 14 of 15 pings.
- In the simulator with telemetry up to 0.38 s late now and then (`closed_loop_gate.py --late 5 0.38`): 13 of 40 flights did three laps when the ground did not know of the delay, 12 of 40 when it only put the readings at their right time, and 27 of 30 when it also went by its orders. This has not been flown yet.

### Flight 10

Through the gate three times, 15.6 s from the policy's start to the third pass, with nothing but its own camera and sensors. The pictures show the vehicle in the opening each time. Between the passes it came back beside the gate, at most 1.1 m from its middle.

- The radio was good: 0.02 s from an order to the answer, 0.15 s at most. All 15 pings before take-off were answered. So the fixes for late telemetry were hardly tested.
- **The landing failed.** Behind the gate, after the third pass, the flight tool held the vehicle in place for up to 3 s before it gave the order to land. It rose to the ceiling in 2.4 s, hit it and fell.
- Why it rose: below it were the treadmill's end and a chair, and the range sensor gave nothing or 5 cm most of the time. Before that it had read 0.9 to 1.1 m while the vehicle's own height said 0.65 m. The vehicle held a height it was no longer at.
- Fixes: after the last pass it flies home, half a circle and back to the front, and lands on the floor where it took off, without a hover. And it lands at once when it does not know its height: no believable range for 0.8 s, or a range 0.3 m longer than its own height, for no floor lies lower than the one it started from. Replayed, this would have landed the vehicle 1.7 s before it reached the ceiling. It does not act anywhere in flight 9.
- The simulated flights had ended with the third pass, so they could not show it. Now the way home is part of them.

### Flight 11

Through the gate twice, then into the gate on the way out of the second pass. The way home and the landing were not reached.

- Why: the filter knows where the vehicle is along its way by the stool the gate stands on, which the range sensor sees from above. It took the treadmill's motor hood, 0.4 m before the stool, for the stool, put the vehicle 0.4 m farther on than it was, and began the half circle in front of the gate.
- Why it took the hood for the stool: it judged "this range is to the stool's top" by the vehicle's own height, and that was 0.3 m wrong. On the way back the vehicle had flown over the slope of a quilt, and its height hold follows a floor that rises slowly.
- Fixes: the stool's top is now known by the range itself, against the range last measured over the flat floor in front, once per pass and only where the filter expects the stool. All 15 real passes of the day are found at the right time and nothing else is (a test replays the recordings). Over the stool the vehicle's own velocity is not believed.
- The camera pointed 20° down in this flight, 8° in flights 9 and 10: probably bent when the vehicle hit the ceiling. The mounting angles are estimated in flight, so this alone did not cause the failure.
- This fix went out without the full test run. Seven tests were failing when the vehicle took off.

### After the flights: the recordings, replayed

All eleven recordings were put through the filter again, with every picture the camera sent (the flight tool had looked at 29 of 41 a second).

- In three of them (flights 1, 7 and 10) the filter gave up 0.6 to 1.0 s into the first approach and knew nothing for seconds. Before its first pass it was set to start again when the pictures disagree with it for half a second. The flight tool lands when that happens, with the vehicle on its way to the gate at 0.9 m/s. In the flights themselves this did not happen. We think it depended on which pictures happened to be looked at, and have not checked that.
- Fix: from the moment the policy takes the sticks the filter goes on from what it has. So set, it is never without a position in any of the eleven recordings and finds all 15 passes. A test replays them.
- On the real firmware in the simulator the laps are the same with this: 41 of 60, after 43 of 60.

## 2026-12-29: four more flights, and what fifteen recordings say

### Flights 12 to 15

| Flight | Changed | Result |
|---|---|---|
| 12 | nothing; daylight, curtains open | One pass. The downward range was invalid in 36 % of the samples, 0.58 s in a row: the firmware landed by itself |
| 13 | curtains closed | Two passes, 28.6 s of policy, no contact: the longest flight so far. In front of the gate it hung for 5.5 and 12.6 s and gave up |
| 14 | height gain 5 to 2.5 | One pass, then 10 s in front swinging 0.14 m to either side, gave up |
| 15 | gentler hold in front, a hand-over that loosens with waiting, dashboard shown | One pass, then it rose to 1.65 m while its own estimate fell, and dropped |

Between 13 and 15 the count on the real firmware in the simulator rose from 41 to 51 of 60. The real flights did not get better. The count was not measuring what fails.

### The recordings against the simulator's assumptions

Measured on the fifteen recordings of 2026-12-28 and 29, with scripts that read only what the vehicle sent:

| Assumption | Real | Simulator |
|---|---|---|
| The room model (floor in front, treadmill hood 0.28 m, stool 0.58 m) | agrees: 4 cm median over 2,680 samples | |
| Height from the camera alone, gate in view, against the range over flat floor | 3.5 cm median, 90 % within 7 cm | |
| Height from the accelerometers alone, after 2 s over flat floor | 0.26 m too low (median of 31 windows) | 0.05 m |
| Scatter of the range from sample to sample at 1.2 to 1.6 m | 2.5 cm | 0.8 cm |
| Flights in which the vehicle was more than 0.2 m higher than the firmware thought | 4 of 15, up to 1.24 m | none of 60, up to 0.48 m |

- The room was right. The sensors were too clean.
- `sils_laps.py --accel-flight 0.11 --noise n2` gives the emulator the accelerometer offset and a range noise: then one flight of 30 ends as flight 15 did (1.43 m by the range, 0.82 m by the firmware). With the offset alone none does.
- The floor-step logic this repository adds to the firmware (`firmware/app/floor_step.hpp`) was only ever tried on clean sensors. Put through it on the bench, the telemetry of flight 15 gives the firmware's own estimate back to 5 cm. Why it went on taking a rising range for a changing floor is not yet shown.
- Height from camera and accelerometers without the range: 0.3 to 0.65 m off when the gate had been out of view for more than 2.5 s (three cases).

### What follows

The laps flown so far lose sight of the gate for two seconds and more, and keep their height by a range sensor that looks at furniture. Both go:

- The lap is to keep the nose on the gate. On a circle of 0.5 to 0.7 m at 1.0 to 1.5 m/s the gate is out of view for 0.35 to 0.73 s at most (kinematics only).
- The policy is to set thrust and tilt itself. Height and position come from the camera; the downward range only guards the floor.
- Carried by hand round the real gate for two minutes, the corner network found four or more corners in 84 % of 1,870 pictures, all eight in 70 %: from in front, at 60 degrees, and from behind. It fails edge-on, as rendered pictures had said (12 to 35 % within 15 degrees of edge-on, 95 to 100 % elsewhere).
- First policies trained this way do not fly yet: 29 % of three laps in the training environment. Of the hits on the gate, three in four are on the post it comes round, flown at sideways: the turn was 0.45 m wide, to fit beside a curtain.
- Not flown with on the real vehicle.

## 2026-12-31: the first flight on the corners alone (16)

Policy 21a on the Raspberry Pi 5 alone, without a map of the room. The arguments are those of [corner-laps.md](corner-laps.md) with `--hold 0.4 --find-timeout 6`. In the
simulator 23 of 24 flights with the same arguments made three laps and landed.

- It passed the gate 1.9, 9.6 and 15.2 s after the policy took over. The video and the range, down to 0.22 to 0.34 m over the stool, both show all three. By the filter's reckoning
  it was 1 to 4 cm beside and 1 to 6 cm above or below the centre.
- The laps took 7.7 and 5.6 s. The longest time without a corner was 2.5 s.
- It came down at (-0.91, 0.42) by its reckoning, told to at (-1.05, 0.40).
- From 24.7 s on, about 0.6 m up, it turned against its orders, at 2.5 rad/s and near the floor at almost 6. M1 and M3 were at their limit, M2 and M4 at about 60 %: nothing was left to
  hold the heading with. The difference grew within the second before. Why is not known. The battery was at 3.82 V. It stayed level within 3 degrees and kept its place.

### The second (17), same program and arguments

- It passed once, at 1.9 s, and touched the right post from behind at about 3.1 s, turning to the right. It spun, touched something again at about 4.5 s and sped up to about 2 m/s, where
  the vehicle's own limit ended stick mode. At about 5.7 s it fell to the floor and lay upside down.
- In the video the post is right in front of it just before. The filter had it 0.39 m behind the gate. The stool was below it for longer than on the first pass of the flight before (0.68 and
  0.38 s). Both say that the vehicle was nearer to the gate than it reckoned. By how much is not measured (from the size of the post, an estimate: 0.2 m or more).
- One picture just before the touch moved the place 0.52 m to the side. That does not fit a post right beside it.
- Of two flights one made three laps and landed.

### After both flights: checked with a video from outside and a map of the room

The vehicle's pictures were matched against a 3D map of the room (243 and 79 of them could be placed), and we watched a video taken from outside.

- In the first flight the filter was 0.4 to 0.9 m off to the side for about 2 s on the way back to the second pass. The vehicle's gyro stayed within about 10 degrees of the map's heading, but pictures
  with about four corners had turned the filter's heading by up to 47 degrees. Left almost entirely to the gyro in flight (`estimator.heading_sure`, off since the third flight), with the recording played back, the largest error during the laps
  goes from 0.70 to 1.19 m down to 0.40 m (`tests/test_gate_filter.py`).
- That does not explain the touch in the second flight. In the video the vehicle rises after the pass and stays behind the gate's upper right corner for about a second. Set beside the three passes of the
  first flight, height and range are the same until 0.2 s after the pass. Then the range changed from 0.30 to 0.39 m within 0.1 s, which it did not in the first flight. Whether that was a climb or something else
  below is not known. About 1.2 s after the pass it was higher than in the first flight. When and why it rose is not known.
- The spin during the first landing begins, as far as the video shows, without touching anything. No other recorded landing has it. The cause is not known.
- Correction: on the way back to its second pass the first flight touched the curtain (the video, and the author who watched). The second fell onto the luggage beyond the treadmill.

### Where the simulator and the real vehicle differ

The same numbers from the logs of both, with the version that flew.

- The camera looked 20 to 22 degrees down. The simulator has it from 11 down to 3 up. From in front, the upper four corners are out of the picture.
- With nothing but that angle changed in the simulator, 23 of 24 flights made three laps and landed at about 4 degrees down, 21 at 14 and 19 at 21. A trend, but too few flights to be sure of it.
- With the angle right, the filter's heading still moves by 6 degrees (median) against the gyro (real: 56 and 15) and its place jumps by 0.18 m (real: 0.5). The angle alone does not explain these flights.
- The corner network on 139 real pictures and on pictures drawn from the same places: of the corners in the picture it found about nine in ten on the real ones, in front and coming round, and nearly all on
  the drawn ones. It does not look like the main cause.

### Third flight (the 18th), the gate between treadmill and bed

The gate stood on a stool on a suitcase, its middle 0.95 m high, 0.40 m from its outer edge to the bed (`setups/loop_corners_case.yaml`). New since the second flight: the mixer, the fixes of the
[test plan](plan-results.md), and `--wait-for-pictures 0.3`. The heading is no longer left to the gyro (`estimator.heading_sure`, off): one wrong at the start stayed wrong for seconds.

- Through the gate at 1.9 s and 7.7 s. On the third lap, at 9.6 s, the vehicle took itself for 1.60 m high, its own limit, and ended stick mode. It landed on the floor behind the gate, undamaged.
- By the map of the room (332 pictures) it was about 1.0 m high then. After the second pass it had sunk to about 0.55 m, and its own estimate had stayed at 1.1 m: it took the shorter range for a higher floor.
- The recorded accelerometers and ranges, played back through the vehicle's own height logic (`firmware/app/floor_step.hpp`), go wrong in the same way. By the map its height was up to 0.66 m off in the
  first flight too, the one with three laps.
- While it sank, the flight tool's filter refused the right ranges for about 0.3 s as too far from what it thought.
- The simulator has errors of this kind: in 24 % of 168 flights the vehicle's own height was more than 0.25 m off at some time. In 260 flights with this placement the filter's height was more than 0.25 m off in 57 % of those that
  failed and in 21 % of the others. There most of them begin over the edge of the bed, which lies right under the turn, not behind the gate.
- Simulated beforehand with this version and the camera 0 to 5 degrees down: 39 of 48 made three laps, 36 landed as well. In the hover before the policy took over the camera looked about 6 degrees down by the map.
- Of three flights one made three laps and landed.

Changed after it, together, and not flown yet:

- Filter: near the edge of anything 0.4 m high or more, a range tells height and place together, the edge taken as a slope. On the recorded input of 96 simulated flights the height was more than 0.25 m off at some time in 14 % of the
  successful ones instead of 30 %. On the recordings of the three real flights it is not worse.
- Flight tool: "higher than it thinks" is judged against the filter's height, by which the policy flies. In 15 of 16 simulated flights ended for their height that one was right and only the vehicle's own was wrong.
- Vehicle: a range well below the ceiling keeps stick mode alive although its own height is over the limit, up to 2.4 m. The mistake about the floor itself is not mended: a replacement for that logic made the simulation much worse.
- Simulated, camera 3 to 9 degrees down, landed after three laps: 85 of 96 instead of 74, but on the seeds the change was worked out on, and with the vehicle's program changed too. On four seeds not used before, with the same vehicle
  program: 77 of 96 instead of 72 (15 flights only the new version landed, 10 only the old). No worse; that it is better is not shown.
- One of those 96 climbed to the ceiling after losing the corners over the bed, and so did one with the old version. In the new version's flight the vehicle's own height was too low then, not too high, so the old limit would not have ended it either.

### Fourth and fifth flight (the 19th and 20th, 2027-01-01), the same place

- Fourth: 3 s after the take-off, 0.45 m up, it took itself for 4.5 m behind the gate and landed. The filter had seen the gate for some seconds while the vehicle waited on the floor, reckoned on without it for 40 s and was not
  cleared at the take-off. Played back from the take-off on, the same pictures give a place 1.0 m in front. Now it forgets right before the take-off.
- Fifth: three laps. Through the gate at 2.2, 8.7 and 16.0 s, by the filter within 4 cm of its middle, then back round to the front, 1.0 m before the gate and 0.3 m right of its middle, and a soft landing there.
- The landing was the vehicle's, not the flight tool's: on the way back its own height went from 1.3 to 2.2 m while the range and the filter both said 1.0 to 1.1 m, and it ended stick mode when the range went over 1.1 m. With the limits
  before the change it would have ended 1.7 s earlier, 0.8 m in front of the gate and 0.4 m right, after the third pass.
- The places are the filter's. They have not been checked against the map of the room yet.

### Sixth flight (the 21st, 2027-01-01), nothing changed

- Three laps again, through the gate at 1.7, 7.2 and 12.3 s, by the filter within 4 cm of its middle, then round to the front and down by the flight tool itself, 0.96 m before the gate and 0.05 m right of its middle.
- The vehicle's own height was up to 0.46 m too high by the filter, at most 1.52 m, and did not end anything.
- On the corners alone six real flights: three with three laps and a landing in front of the gate, two of them with the version of today; one with two laps, one crash after the first pass, one landed before it began.

### Seventh flight (the 22nd, 2027-01-01): six laps

- The program of the sixth flight, `--laps 6`, `--duration 72`. Six laps: through the gate at 1.9, 10.2, 16.6, 23.6, 30.6 and 36.8 s, by the filter within 3 cm of its middle, then round to the front and down by the flight tool, 1.0 m
  before the gate and 0.2 m right of its middle.
- It still sinks over the bed: after the sixth pass to 0.65 m by the filter, with 0.20 m of air below it. In the fifth flight the same happened before the second pass, 0.28 m above what lay on the bed, and the video shows it there.
- The vehicle's own height was up to 0.65 m too high by the filter, at most 1.58 m: just below its old limit of 1.6 m.
- This day, on the corners alone: one flight landed before it began, then three in a row flew all their laps (3, 3, 6) and landed in front of the gate.
- Six laps in the simulator, without the clearing before the take-off: 33 of 48 made them and 32 landed as well. Camera 3 to 9 and 15 to 23 degrees down: 16 of 24 landed each. Of the 16 others 6 touched the bed, 4 something else in the room, 6 left the free space.

### Training to swing out less (2027-01-01)

- In the seventh flight the vehicle swung out to 0.9 to 1.4 m right of the gate's middle, over the bed, whose edge is at 0.685 m. A duvet lay there that the filter knows nothing of, and in the first lap it climbed to 1.7 m. The flown policy had
  been taught that way round: past a point 0.75 m beside the gate, with no cost for going farther out.
- New: `reward.swing`, a cost per metre beyond `reward.swing_from`. Trained on from the flown policy, then 48 flights of six laps each in the simulator (firmware in the loop, same seeds, flat bed without a duvet):

| | point beside the gate | swing (from) | time | landed | farthest right, median | over the bed, per lap | lap |
|---|---|---|---|---|---|---|---|
| flown policy | 0.75 m | 0 | 0.02 | 30 | 0.84 m | 2.0 s | 5.8 s |
| A | 0.50 m | 0.5 (0.60 m) | 0.02 | 17 | 0.61 m | 0.2 s | 9.5 s |
| B | 0.50 m | 1.5 (0.55 m) | 0.02 | - | - | - | - |
| C | 0.60 m | 0.2 (0.65 m) | 0.05 | 36 | 0.74 m | 0.7 s | 5.7 s |
| D | 0.50 m | 0.5 (0.60 m) | 0.10 | 40 | 0.68 m | 0.3 s | 5.9 s |
| E | 0.60 m | 0.3 (0.65 m) | 0.10 | 42 | 0.70 m | 0.5 s | 5.8 s |

- The cost alone is not enough: A lingers behind the gate, where the range sensor fails, and B stops flying laps at all. With time costing more as well, the way round is smaller at the same speed. A was flown on another computer than the
  rest; there the flown policy landed 32.

### Eighth to tenth flight (the 23rd to 25th, 2027-01-01), the duvet taken off the bed

- Eighth, policy E: landed 0.5 s after the take-off, before the policy flew. Low down the camera sees only the gate's lower bar; by that the filter was 0.31 m left of the middle, and 0.22 m is free there. By the picture it stood nearly in
  front of the middle. Now the free space counts only once the policy is to fly.
- Ninth, policy E: once through the gate, then against the right post from outside on the way back, 5.2 s after the start. Behind the gate the corner network put corners on the stool's legs and the suitcase, and the filter used nearly none
  of them for 2.5 s. Half a second before the end its place jumped 0.12 m to the right; we suspect its correction for the bed's edge. It took itself to be 0.6 m right of the middle, with the post right beside it in the picture. In the simulator
  the corners behind the gate are found far better than that, and a small way round leaves less room for such errors.
- Tenth, the policy of the seventh flight: six laps, through the gate at 1.9, 9.1, 14.5, 21.5, 28.3 and 34.7 s, by the filter within 6 cm of its middle across and 8 cm in height, and down in front of it. Its highest point was 1.23 m by the
  filter (1.70 m with the duvet). It swung out to 0.8 to 1.2 m.
- Between the ninth and the tenth a start was refused: for 25 s after the battery went in the camera's pictures did not arrive well. Later they did, at 41 a second.

### Eleventh and twelfth flight (the 26th and 27th, 2027-01-02): two gates side by side

- A second gate of the same milk cartons, on the same kind of stool, 0.80 m to the right of the first and 0.13 m lower. Out through the first, round to the right, back through the second. The gates look the same and the corner network does not
  tell them apart: the filter takes every corner for the gate it expects it on (`pair_filter.py`, setup `pair_corners_treadmill`).
- Before: 48 flights of three laps (six passes) on the firmware, with a scan of the room as the camera's picture: 43 made all six passes, 38 of them landed as well. Two flaws were mended by the seeds of these same flights, so it may be less.
- Eleventh: it hovered in front of the gates for 6 s and landed, with both gates in full view and all eight kinds of corners found. Low down, right after the take-off, the first corners in view were taken for the wrong ones, and put it
  behind the gates, where the filter looks at no picture. The recording played back with the pictures taken at slightly different times gave the same in 14 of 360 runs. Now, before the policy flies, a place more than 0.5 m from where it was
  put down makes the filter begin again: 0 of 360.
- Twelfth, policy `state_pair28b`, `--laps 6 --aside -0.025`: three laps, six passes, at 1.6, 4.3, 8.0, 11.2, 14.4 and 17.3 s, by the filter at most 3 cm beside the middle in five of them and 11 cm in the second, and at most 9 cm in height. Then
  down in front of the first gate.
- Two starts were refused that morning: once the vehicle answered only 10 to 14 of 15 pings for 25 s, once the camera's pictures did not arrive for 25 s after the battery went in. Both pass by themselves, we do not know why they
  happen.

### Thirteenth to sixteenth flight (the 28th to 31st, 2027-01-02), the same two gates

- Thirteenth, nothing changed: once through the first gate, then against the second's post from inside, 4.3 s after the start. In the turn the corner network found the second gate's corners badly, though to the eye they are plain in the
  pictures: the place was up to 0.28 m off across, and 8 cm and 12 deg off right before the gate (from corners read by hand).
- So the network was trained on, on 12,000 pictures of both gates in the scan of the room, from where the simulated flights had been, a third of them before other backgrounds. In the scan the second gate, a copy of the first, had carried the
  curtain's haze on the very post that was hit; it was taken off first. On held-out pictures on the way to the second gate the share of corners found rose from 48 to 94 %. And where three pictures in a row each give the same place, the filter
  now goes there: it had refused all eight corners for up to a second over a height that was 0.1 to 0.29 m wrong.
- Fourteenth: five passes, then it touched the clothes behind the gates and landed. The corners were right; the filter refused them for 1 s, because it was not to trust a gate seen from the side. That rule was made for the network before. The place was
  0.4 m behind. For the pair corners now count down to 14 deg from the gate's plane, and as 6 px off instead of 4.
- Fifteenth, the clothes behind the gates taken away: three laps, six passes, at 1.9, 4.5, 7.9, 10.4, 14.1 and 16.3 s, by the filter within 7 cm of the middle across and 5 cm in height, and down in front of the first gate.
- In the simulator, in the cleaned scan: 24 of 24 with the new network, 7 of 8 with the version of the fourteenth flight, 20 of 20 with that of the fifteenth. It says less than it seems: the network has learned from the same scan, and the fourteenth
  flight failed all the same. Playing back the real recordings told more.
- Sixteenth (the 31st), nothing changed: three laps again, at 1.8, 5.1, 9.0, 11.8, 14.1 and 16.8 s, within 6 cm across and 5 cm in height, and down in front of the first gate. For up to 2.3 s it had no corner to go by.
- On this day, of the five flights that began their laps, three made all six passes and landed, the last two in a row with the same version.

### Seventeenth to twenty-sixth flight (the 32nd to 41st, 2027-01-02): six laps, tried

A battery is "weak" when it falls by more than 360 mV in the hover. Why that matters: [what all flights say together](all-flights.md).

| No. | time | battery | laps asked for | what happened |
|---|---|---|---|---|
| 32 | 15:38 | weak | 3 | turned left in the hover before the gates, and landed |
| 33 | 15:40 | weak, used | 3 | needed 83 % of its power just to hover; the flight tool landed it |
| 34 | 15:41 | good | 3 | six passes. The vehicle took its height to be over the limit, and it ended in front of the gate. **The first laps with the dashboard running** |
| 35 | 16:06 | good | 6 | six passes, ended by the same mistake |
| 36 | 16:09 | weak | 6 | **eleven passes, the most so far.** Before the twelfth it sank at full throttle onto the second gate's lower bar |
| 37 | 18:34 | good | 6 | a new policy, `state_pair29c`. Four passes, then the flight tool took it to be too low and landed it |
| 38 | 18:38 | weak | 6 | turned left in the hover, and landed |
| 39 | 18:43 | weak | 6 | the same |
| 40 | 20:18 | good | 6 | the old policy `state_pair28b`, no waits in the hover. Four passes, then no corners used for 3.4 s; it went back as far as the desk, and the free-space rule landed it |
| 41 | 20:21 | weak | 6 | three passes. Before the second gate the pictures stopped twice, its height went wrong, and it sank onto the lower bar |

- Six laps were not reached. Three laps with the landing were flown three times that day.
- The 40th had been refused once and then stood switched on for 2 min before it flew.
