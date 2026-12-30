# Evaluation on the real firmware in simulation (SILS)

English | [日本語](sils.ja.md)

SILS is the ecosystem's `emu_vehicle`: the vehicle's firmware running on a simulated 37 g vehicle (seed 1). Everything here compares one simulation with another. None of it is a measurement on the real vehicle. There are two ways to compare:

- Open loop: the same sticks go into SILS and into our JAX environment (the first two sections), with the ecosystem's SILS as it is. Both start from the same hover after take-off in SILS (1.44 m high, 3.86 to 3.88 V).
- Closed loop: SILS with this repository's app (`firmware/app`) is stepped from Python, and the student flies it through the real messages (last section, `stampfly_fpv/sils_link.py`).

SILS is also where we test changes to the firmware before flashing them: `scripts/sils_guide.py` for GUIDE messages and `scripts/sils_stool.py` for flying over a stool and a treadmill.

## Step responses (`scripts/sils_steps.py`, `results/sils/`)

| Input (2 s) | Difference in attitude (RMS) | Largest tilt, SILS / JAX | Loss of height, SILS / JAX |
|---|---|---|---|
| roll +0.5 (target 14.2°) | 0.80° | 16.9° / 15.3° | 0.49 m / 0.34 m |
| pitch −0.5 | 0.85° | 17.1° / 15.3° | 0.49 m / 0.34 m |
| roll and pitch back and forth | 0.49° | 10.7° / 9.8° (roll) | 0.21 m / 0.12 m |
| yaw +0.5 (1 s) | − | heading 133.5° / 133.4° | − |
| throttle +0.06 | − | − | climbs 0.758 m / 0.780 m |

SILS tilts 1.5 to 1.8° further. Its logs show why: while tilted, the ESKF's attitude reads 1.3 to 1.8° less than the true one (for example 16.07° true, 14.23° estimated, 14.21° commanded). The firmware brings the estimate to the target, so the true tilt goes beyond it. Our environment gives the firmware the true attitude plus a constant bias, so it does not show this. More tilt also costs SILS more height.

## Replaying a policy's sticks (`scripts/sils_policy.py`, `results/sils/`)

We took the 50 Hz sticks of the teacher and the student from 8 JAX episodes with fixed seeds (one gate, nominal) and replayed them in SILS as a scenario. The gate is placed relative to the vehicle's position and heading at the start.

| Policy | JAX (closed loop) | SILS (open loop) | JAX (open loop, from the state in SILS) | Distance from the centre in SILS | End points, SILS and open-loop JAX apart by |
|---|---|---|---|---|---|
| Teacher | 8/8 | 8/8 | 8/8 | 0.011 to 0.102 m | 0.04 to 0.14 m |
| Student (120 iterations) | 7/8 | 7/8 | 7/8 | 0.033 to 0.172 m | 0.02 to 0.07 m |

It works in open loop because the episodes are short, 1 to 1.2 s, and the drift in that time is smaller than the room in the gate (0.6 m opening). On longer courses this comparison would not hold. Two of the student's episodes swapped results: they pass so close to the frame that a few centimetres decide. With 8 episodes, all we can say is that on a short flight through one gate the two simulators differ by no more than about 0.1 m.

## The student in closed loop (`scripts/sils_closed_loop.py`, `results/sils_closed_loop/`)

The vehicle's firmware and our app run on SILS from take-off through stick mode and the gate back to position hold, with the same messages as in a real flight (TAKEOFF, VEL, STICK, HOVER). The images are drawn from the true pose in SILS on the real image path and reach the student (`stampfly_fpv/deploy.py`, as in `fly_policy.py`) at 41 fps with 27 ms delay. The true positions decide about success by the environment's rules. SILS itself has no gate and no walls. One gate, nominal, 16 episodes with fixed seeds each.

| Student | SILS condition | Passed | Collision | Other | Distance from the centre [m] | Speed through the gate, mean / max [m/s] | Ended by the vehicle's guard | Distance flown behind the gate, mean / max [m] |
|---|---|---|---|---|---|---|---|---|
| Slower student | no sensor noise | 13 | 3 | 0 | 0.125 | 1.35 / 1.67 | 10 | 0.64 / 1.27 |
| Slower student | sensor noise n2 | 9 | 6 | 1 timeout | 0.15 | 1.54 / 1.92 | 11 | 0.74 / 1.05 |
| First student (120 iterations) | no sensor noise | 4 | 12 | 0 | 0.27 | 3.06 / 3.29 | 16 | 1.91 / 2.24 |
| First student (120 iterations) | sensor noise n2 | 0 | 14 | 2 missed | − | − | 16 | − |
| Both | thrust efficiency 0.86 | 0 | 0 | 16 did not take off | − | − | − | − |

"Passed" does not mean that the policy had control all the way. In stick mode the vehicle's app takes the sticks away when the estimated speed exceeds 2 m/s or the height leaves 0.2 to 1.6 m, and brakes in position hold. For those episodes we count whether the vehicle coasted through.

| Student, condition | Not ended by the guard | Ended by the guard |
|---|---|---|
| Slower student, no noise | 6, all passed | 10: 7 passed, 3 collisions |
| Slower student, n2 | 5, all passed | 11: 4 passed, 6 collisions, 1 timeout |
| First student, no noise | 0 | 16: 4 passed, 12 collisions |
| First student, n2 | 0 | 16: 14 collisions, 2 missed |

- Whenever the policy had control to the end, it passed. Every collision was an episode ended by the guard.
- In the 10 episodes of the slower student without noise the reason was speed: 2.01 to 2.13 m/s after 1.04 to 1.34 s, with an estimate within 0.1 m/s of the truth. This student speeds up to about 2 m/s before the gate and then slows down.
- After the pass and a HOVER command, the vehicle went on for up to 1.27 m (slower student) and 2.24 m (first student) before it was below 0.2 m/s. That took the slower student 2.5 s on average, 4.4 s at most.
- With the thrust efficiency reduced to 0.86, as a stand-in for a heavier vehicle, SILS could not take off. So heavy vehicles are not tested here. (Since 2026-12-31 `sils_laps.py` flies the author's 46.7 g vehicle: it needs the hover thrust the real one has learned, [corner-laps.md](corner-laps.md).)
- With 16 episodes the 95 % confidence interval is about ±0.2.

### Limit on forward sticks (`pitch_floor` in `stampfly_fpv/deploy.py`)

The computer watches the estimated horizontal speed in the telemetry and puts a lower limit on the student's pitch stick. Up to SOFT [m/s] it does nothing. From SOFT to HARD the limit rises in a straight line from −1 (full speed ahead) to BRAKE (nose up). Roll, yaw and throttle stay as they are, and the student's history gets the sticks that were really sent. `sils_closed_loop.py` and `fly_policy.py` share this function and use it by default (`--speed-limit SOFT HARD BRAKE`, off with `--no-speed-limit`). The two tables above are without it.

Slower student, no sensor noise, the same 16 episodes:

| Limit (SOFT, HARD, BRAKE) | Passed | Collision | Ended by the guard | Passed with control to the end | Distance from the centre [m] | Speed, mean / max [m/s] | Distance behind the gate, mean / max [m] |
|---|---|---|---|---|---|---|---|
| none | 13 | 3 | 10 | 6 | 0.125 | 1.35 / 1.67 | 0.64 / 1.27 |
| 1.3, 1.7, 0.3 | 15 | 1 | 4 | 12 | 0.131 | 1.23 / 1.77 | 0.67 / 1.53 |
| 1.1, 1.6, 0.5 (default) | 15 | 1 | 1 | 15 | 0.110 | 1.38 / 1.74 | 0.90 / 1.78 |

With sensor noise n2:

| Limit | Passed | Collision | Timeout | Ended by the guard | Passed with control to the end | Distance from the centre [m] | Speed, mean / max [m/s] | Distance behind the gate, mean / max [m] |
|---|---|---|---|---|---|---|---|---|
| none | 9 | 6 | 1 | 11 | 5 | 0.15 | 1.54 / 1.92 | 0.74 / 1.05 |
| 1.1, 1.6, 0.5 (default) | 11 | 4 | 1 | 4 | 11 | 0.103 | 1.36 / 1.66 | 0.81 / 1.27 |

- Even with the limit, the estimated speed reached up to 2.13 m/s.
- The vehicle now goes up to 1.78 m past the gate, because the policy keeps about 1.4 m/s where the guard used to brake. Leave about 2 m free behind the gate.
- We chose the values after trying only these two sets. The student never saw limited sticks in its training.
