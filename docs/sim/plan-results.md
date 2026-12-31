# The simulator test plan: results

English | [日本語](plan-results.ja.md)

2026-12-31. The plan is [SIMULATION_PLAN.ja.md](../SIMULATION_PLAN.ja.md) (Japanese): 62 cases, 45 with a verdict and 17 that measure a limit.
**All 45 pass, on every layer the plan names for them.** Everything here is simulation or a test on the computer; none of it has been tried on the
vehicle.

## Where they are

| Cases | Where | Run |
|---|---|---|
| M01–05, 07, 08; V01–05, 08, 09; W06–08; D01–05, 07–10; X01–03, 05 | [test_plan_units.py](../../sim/tests/test_plan_units.py) | `cd sim; .venv/bin/python -m pytest tests/test_plan_units.py` |
| W01, D02 on our model; V02, V03, W01, W07, D04, L01, L02, L04, L08, X01 on the vehicle's firmware | [test_plan_vehicle.py](../../sim/tests/test_plan_vehicle.py), bench: [plan_bench.py](../../sim/scripts/plan_bench.py) | `sim/sils_app/build.sh` first, then as above |
| A01, 02, 04, 06 | [test_mixer_priority.py](../../host/tests/test_mixer_priority.py); the simulator's copy against it: [test_guide.py](../../sim/tests/test_guide.py) | `.venv/bin/python -m pytest host/tests` |
| L01–L10 | [test_link_core.cpp](../../firmware/app/test/test_link_core.cpp) | `make -C firmware/app/test test` |
| M06, 09; V06, 07, 10; W02–05, 09; D06, 11; A03, 05, 07; X04, 06 | [plan_explore.py](../../sim/scripts/plan_explore.py) | `python scripts/plan_explore.py --out <directory>` |

The bench shows the filter the gate's true corners through the measured lens, 30 a second, 50 ms old, with 1.5 px of noise. No picture is rendered
and the corner network does not run; its errors are put in on purpose. The policy is `state_orbit21a`, which is not published; without it the
cases that need one are skipped.

## What the cases found, and what was changed

| Case | Before | Now |
|---|---|---|
| M02 | the same picture under another number counted again | the time it was taken decides |
| V02, V03 | waiting for pictures it sank to the floor in 2 s, in every set-up whose filter is not `careful` | without pictures the height the vehicle measures counts in all of them |
| W01 | 6 of 10 single passes in still air met the frame, in the same set-ups: nobody told the filter the throttle | a policy that works the throttle always tells it; 10 of 10 |
| A02 | a motor was asked for less than nothing | yaw gives way, then the thrust rises |
| M06 (its faultless twin) | without pictures, right positions from the map were refused: 12 cm off | held against where the vehicle has come to by then: 1 to 2 cm |

The set-up of the two flights of 2026-12-31 is `careful` and told the throttle: V02, V03 and W01 were not what went wrong there.

**The new mixer has been on the vehicle since 2026-12-31, 17:18, and has not flown yet.** In the simulator it made no difference to the laps: 59 of 72 against 60 of 72
flights with three laps and a landing. In 17 real flights a motor stood at zero 0.4 % of the time.

## Where it begins to go wrong

Ten flights each, the same seeds with and without the fault. J: our model, S: the firmware.

| Case | Result |
|---|---|
| V10: no pictures for 1.3 s on the second lap, from 1 m before the gate | S: 0 of 10 without `--wait-for-pictures`, **10 of 10 with 0.3 s**. J: 5 and 10 |
| V10: ... from 0.35 m before it | 10 of 10 on both, but as little as 2 cm of room left (S) |
| X04: no pictures for 0.8 s from about 0.8 m before the gate | S: 4 of 10; **with the wait 5**: from there it can often not stop in time. J: 7 and 9 |
| X04: ... and a push of 0.5 m/s² for 0.4 s to the right | J: 2 of 10, with the wait 9. To the left: 10 and 10 |
| W02, W03: a push to the side from 0.8 m before the gate | J: 10 of 10 up to 0.8 m/s of push, at once or over 0.4 s; 7 cm of room left at the least |
| V06: every corner 8 px to the side, in 1 or 15 pictures | 10 of 10 on both; the place is off by up to 3 cm |
| V07: at the start the inner square is taken for the outer | 25 cm off in depth, 24 px of misfit; right again within 0.12 s |
| M06: three pictures from the map wrong by the same 30 cm | **the filter goes along, 35 to 39 cm**; it comes back with the next right ones |
| M09: map positions out of order | no difference |
| W04: the reported velocity drifts by 0.2 m/s, 2 s without corners | 26 cm off (0.4 m/s: 50 cm); gone 0.6 s after the corners are back |
| X06: the same on the second of three laps, and corners 8 px off | J: 10 of 10 |
| W05: the floor rises by 0.1 m/s for 3 s | **not noticed, by the vehicle nor by the filter: 30 cm too high in the end.** A step of 30 cm: the vehicle has it within 2 cm; the filter does not where its set-up says the floor is flat |
| W09: the treadmill 10 cm from where the set-up has it | J: 10 of 10, S: 9 of 10 |
| D06: down behind the gate, corners never seen, an estimate that stands still | orders go on for 15 s, until the phase's own time is over; in front of the gate 3 s |
| D11: the place jumps by 30 cm on the way down | the tilt it orders jumps by 6°, what it has added up by next to nothing |
| A03: more torque than the thrust allows | feasible torques are given whole, for up to 3.4 times the thrust asked for. Not feasible: 75 % of them instead of 57, for 5.9 times the thrust instead of 2.4 |
| A05: the same orders at 4.2, 3.8 and 3.4 V | at 3.8 V a motor is at its limit 0.8 % of the time (J), never (S). At 3.4 V it cannot hover, and on the firmware does not take off. The heights are not to be compared: nobody held them |
| A07: a limit 1 mN too low | roll and pitch lose that 1 mN each, and as much goes into yaw |

What the plan asks for and this does not have: on the firmware X04 was flown without the push, which that simulator cannot give.
