# The environment

English | [日本語](environment.ja.md)

## Coordinates and units

World coordinates are NED (origin on the floor in the middle of the room, z down), body coordinates are FRD, as in the firmware. The motors are in the firmware's order: M1 front right, M2 rear right, M3 rear left, M4 front left.

## Vehicle model (`stampfly_fpv/vehicle.py`)

| Part | What it does | Source |
|---|---|---|
| Sticks | Throttle in [0, 1]. Roll, pitch and yaw in [-1, 1] with a dead zone of 0.05, stretched outside it so that 1 is reached | `sf_command/command.cpp` |
| Angle command | Roll and pitch = stick × 30°. Positive pitch is nose up (backwards) | `pid_controller.cpp` |
| Yaw | Stick × 5 rad/s. With the stick centred and throttle > 0.25 it holds the heading at release (P 3, at most 2 rad/s) | `pid_controller.cpp`, `.hpp` |
| PID | Attitude (kp 5, Ti 2, Td 0.04, output 3 rad/s) → rates (torque). D on the measurement, Tustin's filtered derivative (eta 0.125), trapezoidal integral, conditional anti-windup | `pid.hpp`, `params.cpp` |
| Thrust | Throttle × 0.672 N | `pid_controller.cpp` |
| Mixer | B⁻¹ (arm 0.023 m, κ 4.1e-3 m) | `actuator.cpp` |
| Thrust to duty | ω = √(T / 1e-8), V = Am ω² + Bm ω + Cm, duty = V / Vbat, with the battery voltage read at 10 Hz | `actuator.cpp`, `config.hpp` |
| Motors | I = (V − Ke ω) / R_out(D), J dω/dt = Kt I − Cq ω² − Kt (I0a + I0b ω²), T = η Ct ω² | `plant.cpp`, `generated_params.hpp` |
| Yaw reaction torque | Cq ω² + J dω/dt | `plant.cpp` |
| Battery | Terminal voltage = open-circuit voltage − R_int (sum of motor currents + 0.1 A), R_int 0.1 Ω | `plant.hpp` |
| Rigid body | Thrust acts at each rotor, with its lever arm from the centre of mass. Semi-implicit Euler at 800 Hz | |

For guidance (`action.guide=true`), the climb-rate loop of the firmware's ALT_HOLD is modelled too.

The tests (`tests/test_vehicle.py`) check that:

- The PID matches a line-by-line port of the firmware's `PID::compute` to within a relative error of 2e-4.
- The hover throttle of the 37 g vehicle matches 0.508 from the SILS scenario `alt_flight.scn` to ±0.01 (0.506).
- The mixer produces the commanded torque, yaw has the right sign, and the motor lag is proportional to J.
- In closed loop the vehicle follows angle and yaw rate commands.

## With the XIAO on board (`configs/vehicle/stampfly_xiao.yaml`)

| Value | How we got it |
|---|---|
| Mass 46.7 g | Measured with a kitchen scale. Randomised from 40 to 50 g |
| Centre of mass 0.6 mm ahead, 0.1 mm left | Measured from the motor commands of 13 flights. Its height (1 mm above) is a guess. Randomised by ±1.5 mm |
| Thrust efficiency 0.94 | Inferred from the hover throttle at the measured mass |
| Inertia | Guess: the stock values plus a point mass of 3 g. Randomised by 0.8 to 1.3 on each axis |
| Camera at [25, 0, −12] mm | Guess. Its downward tilt is `camera.pitch_deg` in `configs/default.yaml`, randomised |

Measure your own vehicle and write a file like this one.

## Timing (`stampfly_fpv/env.py`, `tests/test_timing.py`)

All of these are explicit parameters with unit tests.

| Element | Default | How | Randomised |
|---|---|---|---|
| Policy step | 20 ms (50 Hz), 8 control ticks | One `step` runs the 400 Hz control 8 times | No |
| Control step | 2.5 ms (400 Hz), physics in 2 parts | Like the firmware's ControlTask | No |
| Control delay | 10 ms (not measured) | Ring buffer of sent sticks. At tick k the firmware uses what was sent at k minus the delay | 4 to 30 ms |
| Transport delay of the motors | 0 | Ring buffer of duties, as in SILS | 0 to 6 ms |
| Motor lag | From the SILS motor equations | Time constants of some tens of ms | J by 0.8 to 1.3 |
| Frame interval | 1/41 s | Frame k is taken at phase + k/41 | phase |
| Delay of the images | 27 ms + half-normal (σ 4 ms) | Frame k arrives that long after it was taken | 22 to 45 ms |
| Missing frames | 0.002 | A missing frame never arrives | 0 to 0.05 |
| Handing over | Newest | The policy sees the most recently taken of the frames that have arrived | |
| Exposure | 10 ms | Poses at the start of the exposure and at capture make the blur | 4 to 25 ms |

## Images (`stampfly_fpv/render.py`)

A ray caster in JAX draws a room with textures (floor with 0.5 m squares, walls in 4 colours with vertical bars, light panels on the ceiling) and a square gate. The camera uses the XIAO's calibration at VGA (640×480) (fx 367.6, cx 311.3, cy 247.7) with its radial distortion (k1 −0.088, k2 0.055).

There are two paths that degrade the image:

- For training (a stand-in): drawn at the policy's 64×48, the mean of the images at the start of the exposure and at capture (blur), brightness, contrast, noise, 8 bits. Fast enough to run inside vmap.
- For evaluation (the real path): three poses during the exposure drawn at VGA (640×480) and averaged, brightness, contrast, noise, encoded as JPEG quality 75 with OpenCV and decoded, then scaled down by area. Quality 75 corresponds to the XIAO's q8 (the quantisation tables of real frames are 50 % of the standard table). A synthetic JPEG has 22 to 26 kB, a real one 21 kB (median).

At 64×48 the two differ by about 0.011 on average on a scale from 0 to 1 (`tests/test_render.py` requires less than 0.03).

## Course, rewards and end of an episode

`setup=<name>` loads `configs/setups/<name>.yaml` first, and later `--override`s win over it.

- **Default course.** 1 to 4 gates one after the other in a room (6×5×2.4 m, or 9×7×2.4 m for several gates). The next gate is 1.8 to 2.6 m ahead and turned by up to 35°. The start is 1.8 to 2.8 m before the first gate, up to 0.4 m to the side, 0.6 to 1.1 m high, turned by up to 20°. Randomisation moves the gates by ±0.3 m, ±15° and ±0.15 m in height.
- **Circuit** (`course.circuit=true`). `course.num_gates` gates evenly in a ring, flown for `course.laps` laps (2 by default). The radius follows from `gate_spacing` and shrinks if the room is too small. Each gate faces from the one before it to the one after. The direction is random per episode. `course.circuit_oval` squeezes the ring into an oval. The limit of 4 gates does not apply.
- **Laps through one gate** (`course.loop=true`, `setup=loop_one_gate`). One gate, passed `course.laps` times. After a pass, the distance to the goal is the length of the way back round a point `loop_radius` (0.75 m) beside the gate (`Env.loop_dist`), on the side given by `loop_side`. Coming back on the other side, over the top or backwards through the opening is a failure. Without this rule policies always went round the wrong side, which the number of passes alone does not show. While the gate is further than `estimator.see_deg` from the camera's axis, the error of the position the policy sees keeps growing. With that error set to 0 a policy did 10 laps in 0.97 of the episodes, with it in 0.12, so the error of the position is what limits laps. `reward.wrong_turn` makes it cost something to look away from the side it goes round.
- **Course from a file** (`course.track=<path>`). Reads the track JSON of [FPVTracksideCore](https://github.com/uewepuep/FPVTracksideCore) (MIT), so a fixed layout can be written in FPVTrackside's format. Only gates that are not decoration are used, in the order of the file, as a ring. Flag, Dive, Up and Wall elements are skipped. Coordinates are converted from XNA (Y up) to NED. `course.track_scale` scales all distances.
- **Cardboard gate on a side table** (`setup=cardboard_table`). Opening 0.40 m, border 5 cm, on a C-shaped table of 0.30 m × 0.30 m, 0.52 m high. Table top and leg are drawn and can be hit (`course.gate_stand: table`). Colours are measured from the XIAO's images of the real things. Randomisation changes the brightness of each surface by ±25 %, its tint by ±6 % and the white balance by ±8 %. The version with the measured gate is `setup=cardboard_table_short_measured`.
- **Small room** (`setup=cardboard_table_short`). Only 1.2 m are free in front of and behind the gate, so the room is 2.4 × 3.0 m with the gate in the middle. The start is 0.8 to 1.1 m before the gate. After the last gate the episode goes on for 1.5 s (`course.stop_time`), and only counts as a success if the vehicle hits nothing in that time.
- **Any stand** (`setup=gate_on_stand`). The measured cardboard gate on a different stand in each episode, 40 to 60 cm high: half round stools of 28 to 40 cm, half tables of about 30 cm (`randomize.stand`).
- **Milk carton gate** (`setup=milk_carton_gate`, `milk_carton_gate_treadmill`, `loop_milk_carton_treadmill`). The gate we fly now, on a stool, on a stool on a treadmill, and for laps.
- **Cluttered room** (`setup=cardboard_table_short_clutter`). The small room with 8 random boxes on the floor (not in the 0.4 m wide way through the gate) and 3 coloured panels on the walls. `course.wall_images` puts pictures on the walls, from `sim/local_textures/` (ignored by Git).

How an episode ends:

- Success: all gates passed in order inside their opening. A pass means that the line between the positions of two steps crosses the gate's plane forwards, inside the opening.
- Collision: a sphere of 6 cm radius touches a wall, the floor, the ceiling, the gate or its stand.
- Missed gate: crossing the gate's plane forwards outside the opening (within 1.5 m), or going back through it.
- Flip: roll or pitch above 80°.
- Time out: 6 s per gate.

Default reward per step: progress 4 × (metres closer to the current gate) + pass 10 × (1 − distance from the centre / half the opening) − 10 for a collision, a missed gate or a flip + perception 0.05 × cos(angle between the camera's axis and the gate) − 0.01 |sticks − hover|² − 0.05 |change of the sticks|² − 0.002 |body rates|².

## Figures used in evaluations

Defined in `stampfly_fpv/evaluate.py`:

- Rates of success, collision, missed gate, flip and timeout
- gate_err: mean distance [m] between the crossing and the centre of the gates passed
- pass_time: time [s] of the last gate in successful episodes
- stick_mag: root mean square of (throttle − hover throttle, roll, pitch, yaw)
- stick_change: root mean square of the change of the sticks every 20 ms

Seeds are fixed for each condition, so every policy gets the same courses and the same vehicles. Nominal and randomised conditions are reported separately.
