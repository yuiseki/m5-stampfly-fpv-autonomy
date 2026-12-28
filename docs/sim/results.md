# Results of the first approach

English | [日本語](results.ja.md)

These are results in the simulator for the policies that go straight from images to sticks. On the real vehicle this approach did not pass the gate ([flight log](flight-log.md)). For the approach that does, see [gate-state.md](gate-state.md).

Fixed seeds, 256 episodes per condition unless noted (`scripts/evaluate.py`, `results/eval/eval.md`). The student's images come from the same stand-in path as in training (drawn at 64×48 with blur and noise). Results on the real image path (VGA 640×480 and JPEG q75) are in separate tables.

| Policy | Condition | Success | Collision | Missed gate | Flip | Timeout | Distance from the centre [m] | Time of the pass [s] | Stick magnitude | Stick change |
|---|---|---|---|---|---|---|---|---|---|---|
| Random | 1 gate, nominal | 0.00 | 1.00 | 0.00 | 0.00 | 0.00 | − | − | 0.270 | 0.380 |
| Random | 1 gate, randomised | 0.01 | 0.89 | 0.08 | 0.02 | 0.00 | 0.181 | 2.99 | 0.270 | 0.381 |
| Random | 3 gates, nominal | 0.00 | 1.00 | 0.00 | 0.00 | 0.00 | − | − | 0.269 | 0.379 |
| Random | 3 gates, randomised | 0.00 | 0.92 | 0.06 | 0.02 | 0.00 | 0.099 | − | 0.271 | 0.383 |
| Hand-written (privileged) | 1 gate, nominal | 1.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.047 | 2.23 | 0.155 | 0.038 |
| Hand-written (privileged) | 1 gate, randomised | 0.89 | 0.02 | 0.03 | 0.06 | 0.00 | 0.082 | 2.46 | 0.168 | 0.038 |
| Hand-written (privileged) | 3 gates, nominal | 1.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.055 | 6.02 | 0.135 | 0.030 |
| Hand-written (privileged) | 3 gates, randomised | 0.88 | 0.02 | 0.03 | 0.07 | 0.00 | 0.088 | 6.77 | 0.149 | 0.030 |
| Teacher (privileged) | 1 gate, nominal | 1.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.019 | 1.20 | 0.430 | 0.067 |
| Teacher (privileged) | 1 gate, randomised | 0.90 | 0.09 | 0.00 | 0.00 | 0.01 | 0.014 | 1.31 | 0.390 | 0.062 |
| Teacher (privileged) | 3 gates, nominal | 1.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.040 | 2.57 | 0.444 | 0.078 |
| Teacher (privileged) | 3 gates, randomised | 0.87 | 0.12 | 0.01 | 0.00 | 0.00 | 0.038 | 3.10 | 0.406 | 0.072 |
| Student (FPV, 120 iterations) | 1 gate, nominal | 0.98 | 0.02 | 0.00 | 0.00 | 0.00 | 0.121 | 1.30 | 0.416 | 0.111 |
| Student (FPV, 120 iterations) | 1 gate, randomised | 0.69 | 0.26 | 0.05 | 0.00 | 0.00 | 0.141 | 1.44 | 0.400 | 0.110 |
| Student (FPV, 120 iterations) | 3 gates, nominal | 0.32 | 0.41 | 0.27 | 0.00 | 0.00 | 0.106 | 2.55 | 0.431 | 0.107 |
| Student (FPV, 120 iterations) | 3 gates, randomised | 0.35 | 0.49 | 0.16 | 0.00 | 0.00 | 0.126 | 3.47 | 0.403 | 0.107 |

The student's success rate over the DAgger iterations, with the same seeds:

| Condition | 40 iterations | 80 iterations | 120 iterations |
|---|---|---|---|
| 1 gate, nominal | 0.86 | 0.98 | 0.98 |
| 1 gate, randomised | 0.55 | 0.71 | 0.69 |
| 3 gates, nominal | 0.22 | 0.35 | 0.32 |
| 3 gates, randomised | 0.16 | 0.27 | 0.35 |

With 256 episodes, the 95 % confidence interval of a success rate near 0.5 is about ±0.06.

The student on the real image path (three images during the exposure drawn at VGA 640×480 and averaged, blur, noise, JPEG q75, scaled to 64×48; `scripts/evaluate.py --true-pipeline`). It draws one episode at a time and is slow, so 16 episodes per condition:

| Condition | Success | Collision | Missed gate | Distance from the centre [m] | Success on the stand-in path (256 episodes) |
|---|---|---|---|---|---|
| 1 gate, nominal | 1.00 | 0.00 | 0.00 | 0.135 | 0.98 |
| 1 gate, randomised | 0.69 | 0.31 | 0.00 | 0.141 | 0.69 |
| 3 gates, nominal | 0.31 | 0.38 | 0.31 | 0.116 | 0.32 |
| 3 gates, randomised | 0.31 | 0.56 | 0.12 | 0.131 | 0.35 |

With 16 episodes the confidence interval is about ±0.2, and the random numbers differ from the other evaluation. All this shows is that a student trained on the stand-in path does not break down on images from the real path.

How to read this:

- With one gate and the nominal vehicle the student is almost as good as the teacher (0.98), but it passes 0.12 m from the centre, the teacher 0.02 m.
- With three gates it fails after 2.0 gates on average (nominal) and 1.8 (randomised). Our hypothesis: right after a gate the next one, up to 35° to the side, is at the edge of the picture or outside. The student remembers only 3 images, about 75 ms, and loses its height or direction before it finds the next gate. We have not checked this.
- 120 iterations are no better than 80 within the error, so more DAgger with the same network and observation will not help much. More memory, a higher resolution, or a teacher that keeps the gate in view might.

## A slower teacher and student (`checkpoints/teacher_slow`, `checkpoints/student_slow`)

The policies above go through the gate at 3.9 m/s on average, up to 4.3 m/s. That is too fast to stop indoors, and above the vehicle's limit of 2 m/s in stick mode. So we trained the teacher on for 30,000,000 steps with a penalty for speed (`reward.speed=0.5`, `reward.speed_limit=1.2`) and distilled a new student from it (35 iterations of DAgger, starting from the old student). Same seeds, 256 episodes (`results/eval_slow/eval.md`):

| Policy | Condition | Success | Collision | Missed gate | Distance from the centre [m] | Speed through the gate, mean / max [m/s] | Top speed [m/s] |
|---|---|---|---|---|---|---|---|
| Teacher (slower) | 1 gate, nominal | 1.00 | 0.00 | 0.00 | 0.007 | 1.31 / 1.36 | 1.58 |
| Teacher (slower) | 1 gate, randomised | 0.90 | 0.09 | 0.01 | 0.009 | 1.19 / 1.38 | 2.75 |
| Teacher (slower) | 3 gates, nominal | 1.00 | 0.00 | 0.00 | 0.020 | 1.31 / 1.35 | 2.05 |
| Teacher (slower) | 3 gates, randomised | 0.89 | 0.10 | 0.01 | 0.027 | 1.18 / 1.39 | 2.66 |
| Student (slower) | 1 gate, nominal | 0.99 | 0.01 | 0.00 | 0.071 | 1.32 / 2.04 | 2.32 |
| Student (slower) | 1 gate, randomised | 0.80 | 0.18 | 0.01 | 0.088 | 1.26 / 2.92 | 4.07 |
| Student (slower) | 3 gates, nominal | 0.97 | 0.03 | 0.00 | 0.075 | 1.54 / 2.07 | 2.77 |
| Student (slower) | 3 gates, randomised | 0.59 | 0.33 | 0.07 | 0.092 | 1.27 / 2.11 | 3.87 |

- The teacher is as successful as before at a third of the speed.
- The student is much better than before (3 gates, nominal: 0.32 to 0.97; 1 gate, randomised: 0.69 to 0.80). We think the gate stays in the picture longer when it flies slowly.
- The student's speed varies more than the teacher's. At most 2 to 2.9 m/s through the gate, so it sometimes hits the vehicle's limit of 2 m/s.
- The distillation was stopped by mistake after 35 of 40 iterations, with a training success rate still between 0.72 and 0.79.

On the real image path (`results/eval_slow/eval_true_pipeline.md`, 16 episodes per condition):

| Condition | Success | Collision | Missed gate | Distance from the centre [m] | Success on the stand-in path (256 episodes) |
|---|---|---|---|---|---|
| 1 gate, nominal | 1.00 | 0.00 | 0.00 | 0.085 | 0.99 |
| 1 gate, randomised | 0.75 | 0.25 | 0.00 | 0.109 | 0.80 |
| 3 gates, nominal | 1.00 | 0.00 | 0.00 | 0.080 | 0.97 |
| 3 gates, randomised | 0.81 | 0.19 | 0.00 | 0.091 | 0.59 |

`fly_policy.py` and the closed loop in SILS (`sils_closed_loop.py`) load this slower student by default. Choose another with `--student`.

## Circuit

(`checkpoints/teacher_circuit`, `checkpoints/student_circuit`)

12 gates in a ring, each turned by 30° from the last, in a room of 11×11×2.4 m, for 2 laps: 24 passes. The time limit is 3 s per gate. Fixed seeds, 64 episodes each. The oval is `course.circuit_oval=0.3`.

Before training on it (`results/eval_circuit_zeroshot/`; the slower teacher and student had only seen open courses of 1 to 3 gates):

| Policy | Condition | Success | Collision | Missed | Gates passed, mean (24 = finished) |
|---|---|---|---|---|---|
| Teacher `teacher_slow` | nominal | 1.00 | 0.00 | 0.00 | 24.0 |
| Teacher `teacher_slow` | randomised | 0.83 | 0.13 | 0.05 | 20.4 |
| Student `student_slow` | nominal | 0.00 | 0.69 | 0.31 | 4.3 |
| Student `student_slow` | randomised | 0.02 | 0.70 | 0.28 | 2.4 |

The teacher flies the circuit without having seen one. It only observes the current and the next gate, so a closed course probably looks the same to it as an open one. The student falls after a few gates.

After training on circuits with an oval of 0 to 0.3 and randomisation (`results/eval_circuit/`; teacher 30,000,000 steps from `teacher_slow`, student 120 iterations from `student_slow`):

| Policy | Condition | Success | Collision | Missed | Gates passed, mean | Time to finish [s] | Mean speed through the gates [m/s] | Top speed [m/s] |
|---|---|---|---|---|---|---|---|---|
| Teacher `teacher_circuit` | nominal | 1.00 | 0.00 | 0.00 | 24.0 | 36.8 | 1.12 | 1.72 |
| Teacher `teacher_circuit` | randomised | 0.94 | 0.03 | 0.03 | 22.5 | 40.0 | 1.05 | 2.23 |
| Teacher `teacher_circuit` | oval, randomised | 0.86 | 0.11 | 0.03 | 20.8 | 37.2 | 1.04 | 2.09 |
| Student `student_circuit` | nominal | 0.98 | 0.02 | 0.00 | 23.7 | 34.1 | 1.52 | 2.27 |
| Student `student_circuit` | randomised | 0.61 | 0.30 | 0.09 | 16.3 | 39.9 | 1.40 | 3.86 |
| Student `student_circuit` | oval, randomised | 0.44 | 0.41 | 0.16 | 13.4 | 39.8 | 1.31 | 3.34 |
| Hand-written policy (privileged) | nominal | 1.00 | 0.00 | 0.00 | 24.0 | 44.6 | 1.19 | 1.45 |
| Hand-written policy (privileged) | randomised | 0.64 | 0.31 | 0.02 | 15.9 | 51.8 | 1.05 | 2.03 |

- The student finished 63 of 64 episodes under nominal conditions. With randomisation it more often falls before the 24th gate. Per pass that is a success rate of about 0.98, and 0.97 on the oval.
- It is faster than the teacher (1.3 to 1.5 m/s through the gates, up to 2.3 to 3.9 m/s). The firmware takes the sticks away at an estimated 2 m/s ([sils.md](sils.md)), so this student cannot fly on the real vehicle as it is. It has not been tested in SILS either.
- On the real image path we have only checked the one episode in the video.
- We stopped after 120 iterations, with the training success rate swinging between 0.3 and 0.7 since iteration 80. We do not know whether it had stopped improving.

## Cardboard gate in a small room

(`checkpoints/teacher_short`, `student_short`, `student_clutter`)

`cardboard_table_short` ([environment](environment.md#course-rewards-and-end-of-an-episode)) has one gate with 1.2 m in front of it and behind it, and the vehicle has to stop within 1.5 s after the pass. `cardboard_table_short_clutter` adds boxes and coloured panels. Success rates, 256 episodes (16 on the real image path):

| Policy | Trained in | Evaluated in | nominal | randomised |
|---|---|---|---|---|
| Teacher `teacher_short` | small room | small room | 1.00 | 0.93 |
| Teacher `teacher_short` | small room | cluttered room | 1.00 | 0.92 |
| Student `student_short` | small room | small room | 0.99 | 0.67 |
| Student `student_short` (real image path) | small room | small room | 1.00 (16 episodes) | 0.63 (16 episodes) |
| Student `student_short` | small room | cluttered room | 0.17 | 0.11 |
| Student `student_clutter` | cluttered room | cluttered room | 0.33 | 0.28 |
| Student `student_clutter` (real image path) | cluttered room | cluttered room | 0.25 (16 episodes) | 0.06 (16 episodes) |

- A student trained in a room with empty walls fell from 0.99 to 0.17 when we just added boxes and panels. It probably cannot tell the gate from other things.
- A student trained on in the cluttered room (100 more iterations of DAgger) stopped improving at about 0.3. The teacher reaches 0.92 there, so what is missing is what the student makes of the images.
- On a recording made by walking past the real gate with the XIAO in the hand (`scripts/shadow_replay.py`), no student's output clearly followed the gate.

Training with a reconstruction of the real room as the background is described in [real-room.md](real-room.md).

## The teacher's crashes are vehicles without thrust to spare

With one gate and randomisation, all 22 of the teacher's collisions were falls to the floor before the gate, all with vehicles that need a motor duty of 0.84 or more to hover (heavy, weak, or on a low battery). The collision rate was 0 % below 0.8, 1.5 % below 0.85, 34 % above 0.85 and 81 % above 0.9. 22 % of the randomised vehicles are above 0.85, and 6.2 % above 0.9. Above 0.9 there is almost nothing left to climb or steer with, and the vehicle loses height as soon as it tilts. Video: `results/replays/teacher_1gate_randomised_collision.mp4` (44.3 g, thrust efficiency 0.951, 3.54 V, hover throttle 0.82).

## Plots and videos

- Learning curves: `results/plots/teacher_training.png`, `results/plots/student_training.png`
- Videos in `results/replays/`. Top row: the FPV image before and after degradation, with the policy's 64×48 input in the corner, and a view from above. Bottom row: the sticks (grey as sent, coloured as used by the firmware after the delay), the timeline of the delays, and the state of the episode.
  - `student_slow_3d.mp4`, `student_slow_3d_4gates.mp4`: the slower student seen from behind the vehicle (`scripts/replay_3d.py`). The first 6 episodes with 3 gates (all successful) and the first 4 with 4 gates (3 successful, 1 collision), nothing left out. The student was trained on at most 3 gates
  - `student_circuit_3d.mp4`: two laps of 12 gates by the circuit student (nominal, finished, about 30 s), on the real image path
  - `random_1gate_nominal.mp4`, `scripted_*.mp4`: random and hand-written policies
  - `teacher_*.mp4`: teacher
  - `student_*.mp4`: student on the real image path. `student_1gate_randomised_collision.mp4` is the first collision among the fixed seeds
