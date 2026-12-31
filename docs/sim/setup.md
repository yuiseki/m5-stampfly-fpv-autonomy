# Simulator and training: setup and commands

English | [日本語](setup.ja.md)

Run everything here inside `sim/`.

```sh
cd sim
```

```sh
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python "jax[cpu]" flax optax numpy pyyaml opencv-python-headless \
    matplotlib pytest imageio imageio-ffmpeg pyserial
uv pip install --python .venv/bin/python -e .
```

`$LIM` in the commands below puts a limit on memory and CPU, since training and evaluation use a lot of both. We run them under systemd-run on Linux (the values are for a machine with 32 cores and 94 GB). If you do not need a limit, set `LIM=` to nothing.

To train the approach that flies now (corners, state estimate, state policy), go to [gate-state.md](gate-state.md#train-your-own). The commands on this page are for the first approach, a teacher and a student that goes from images to sticks, and for the simulated firmware (SILS).

## Teacher and student

```sh
LIM="systemd-run --user --scope -q -p MemoryMax=24G -p MemorySwapMax=0 -p CPUQuota=2400% --"
$LIM .venv/bin/python -m pytest -q                         # tests (serial; reuses .jax_cache from the second run)
$LIM .venv/bin/python scripts/run_tests.py                 # tests (parallel runner, about 1-2 minutes)
$LIM .venv/bin/python scripts/replay_baselines.py          # before training: videos of a random and a hand-written policy
$LIM .venv/bin/python scripts/train_teacher.py --steps 80e6 # teacher (about 45 min)
$LIM .venv/bin/python scripts/train_student.py --iters 40 --beta_iters 15   # student (40 iterations, about 85 min)
$LIM .venv/bin/python scripts/train_student.py --resume --iters 40 --beta_iters 15   # continued (twice, 120 iterations in all)
$LIM .venv/bin/python scripts/evaluate.py --episodes 256   # table with fixed seeds
$LIM .venv/bin/python scripts/evaluate.py --true-pipeline --episodes 16      # student on the real image path
$LIM .venv/bin/python scripts/replay_policy.py --policy teacher
$LIM .venv/bin/python scripts/replay_policy.py --policy student
$LIM .venv/bin/python scripts/plot_training.py
```

Circuit: many gates in a ring, flown for several laps.

```sh
CIRC="--override course.circuit=true --override course.num_gates=12 --override course.laps=2 --override course.room=[11.0,11.0,2.4] --override course.episode_time=3.0 --override course.circuit_oval=0.3"
SLOW="--override reward.speed=0.5 --override reward.speed_limit=1.2"
$LIM .venv/bin/python scripts/train_teacher.py --out checkpoints/teacher_circuit --init checkpoints/teacher_slow/teacher.pkl --steps 30000000 $SLOW $CIRC
$LIM .venv/bin/python scripts/train_student.py --teacher checkpoints/teacher_circuit/teacher.pkl --out checkpoints/student_circuit \
    --init checkpoints/student_slow/student.pkl --iters 40 --beta_iters 5 $SLOW $CIRC
$LIM .venv/bin/python scripts/train_student.py --teacher checkpoints/teacher_circuit/teacher.pkl --out checkpoints/student_circuit \
    --resume --iters 80 --beta_iters 5 $SLOW $CIRC
$LIM .venv/bin/python scripts/evaluate.py --teacher checkpoints/teacher_circuit/teacher.pkl --student checkpoints/student_circuit/student.pkl \
    --episodes 64 --conditions circuit12_nominal circuit12_randomised circuit12_oval_randomised --out results/eval_circuit
$LIM .venv/bin/python scripts/replay_3d.py --student checkpoints/student_circuit/student.pkl --circuit --gates 12 --laps 2 \
    --room "[11.0,11.0,2.4]" --override course.episode_time=3.0 --episodes 1 --seed 3 --out results/replays/student_circuit_3d.mp4
```

Cardboard gate in a small room, laid out like ours:

```sh
TAB="--override setup=cardboard_table --override course.num_gates=3 --override course.room=[9.0,7.0,2.4] --override course.random_num_gates=true"
SHORT="--override setup=cardboard_table_short --override course.num_gates=1 --override course.room=[2.4,3.0,2.4] --override course.random_num_gates=false"
$LIM .venv/bin/python scripts/train_teacher.py --out checkpoints/teacher_table --init checkpoints/teacher_slow/teacher.pkl --steps 30000000 $TAB $SLOW
$LIM .venv/bin/python scripts/train_teacher.py --out checkpoints/teacher_short --init checkpoints/teacher_table/teacher.pkl --steps 30000000 $SHORT
$LIM .venv/bin/python scripts/train_student.py --teacher checkpoints/teacher_short/teacher.pkl --out checkpoints/student_short \
    --init checkpoints/student_slow/student.pkl --iters 40 --beta_iters 10 $SHORT
$LIM .venv/bin/python scripts/train_student.py --teacher checkpoints/teacher_short/teacher.pkl --out checkpoints/student_short --resume --iters 80 --beta_iters 10 $SHORT
$LIM .venv/bin/python scripts/evaluate.py --teacher checkpoints/teacher_short/teacher.pkl --student checkpoints/student_short/student.pkl \
    --conditions short_nominal short_randomised --out results/eval_short
$LIM .venv/bin/python scripts/shadow_replay.py <XIAO recording> --student checkpoints/student_short/student.pkl --out-csv shadow.csv
```

The weights for this section are not published. The commands above produce them (`checkpoints/` has only the settings and the training logs).

For the cluttered room, change `setup=` in `$SHORT` to `cardboard_table_short_clutter` and train on from `student_short`: 40 iterations with `--beta_iters 5`, then 60 more with `--resume --iters 60`, 100 in all (`checkpoints/student_clutter`). With `--resume`, `--iters` is the number of iterations to add.

## With a GPU (optional)

Install the CUDA version of JAX into a second virtual environment and replace `.venv` with `.venv-gpu` in the commands. On one RTX 3060 (12 GB), 30,000,000 steps of the circuit teacher took about 16 minutes and one DAgger iteration of the student about 10 seconds (about 150 on the CPU).

```sh
uv venv --python 3.12 .venv-gpu
uv pip install --python .venv-gpu/bin/python "jax[cuda12]" flax optax numpy pyyaml opencv-python-headless scipy imageio imageio-ffmpeg pytest
uv pip install --python .venv-gpu/bin/python -e .
export CUDA_VISIBLE_DEVICES=0                  # use one GPU only
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.7      # share of the VRAM JAX takes at the start
```

## SILS: the real firmware in simulation

To compare with SILS, build it once from the submodule `ecosystem/` ([StampFly Ecosystem](https://github.com/M5Fly-kanazawa/stampfly_ecosystem), commit f0041b76). The "core only" configuration in its README (`-DSILS_BUILD_MUJOCO_SMOKE=OFF`) does not fetch MuJoCo, and `emu_vehicle` fails to build. Use `ON`.

```sh
cmake -S ../ecosystem/simulator/sils -B ../ecosystem/simulator/sils/build -G Ninja -DSILS_BUILD_MUJOCO_SMOKE=ON
cmake --build ../ecosystem/simulator/sils/build -j 16 --target emu_vehicle
$LIM .venv/bin/python scripts/sils_steps.py     # step responses to the sticks
$LIM .venv/bin/python scripts/sils_policy.py    # replay a policy's sticks in SILS
```

For the closed loop, in which a policy flies the vehicle's firmware with our app through the real messages, build SILS with the app. The result is `build/sils-app/emu_vehicle`. Without it, `tests/test_sils_link.py` is skipped.

```sh
sils_app/build.sh
$LIM .venv/bin/python scripts/sils_closed_loop.py --episodes 16                 # the student flies the SILS vehicle through the gate
$LIM .venv/bin/python scripts/sils_closed_loop.py --episodes 16 --noise n2 --tag noise
$LIM .venv/bin/python scripts/sils_closed_loop.py --episodes 16 --no-speed-limit --tag nominal   # without the limit on forward sticks
```

With the same build, `scripts/sils_stool.py` flies over a stool and over a treadmill, and `scripts/sils_guide.py` tests GUIDE messages.

The tool that runs a policy on the real vehicle is `scripts/fly_policy.py`. It gets its video from `host/tools/record.py --forward`. See [gate-state.md](gate-state.md#fly).

## Files

```
configs/default.yaml               timing, camera, course, rewards, ranges of the randomisation
configs/setups/                    measured gates and rooms (setup=<name>)
configs/vehicle/stampfly_37g.yaml  the ecosystem's stock vehicle (a source for every value)
configs/vehicle/stampfly_xiao.yaml with the XIAO (mass and centre of mass measured, inertia estimated)
stampfly_fpv/vehicle.py            motors, battery, rigid body, the firmware's STABILIZE path
stampfly_fpv/env.py                the environment (delays, camera frames, judging, rewards, randomisation)
stampfly_fpv/course.py             gates and courses
stampfly_fpv/render.py             ray caster and the two image paths
stampfly_fpv/gate_corners.py       network that finds the gate's corners
stampfly_fpv/gate_filter.py        Kalman filter: position relative to the gate
stampfly_fpv/gate_tracker.py       the two together, as used in flight
stampfly_fpv/policies.py           random and hand-written policies (with privileged information)
stampfly_fpv/ppo.py                PPO for teachers and state policies
stampfly_fpv/student.py            the student's observation and network
stampfly_fpv/evaluate.py           figures for the evaluation
stampfly_fpv/sils.py               SILS scenarios: running, reading logs, replaying in JAX
stampfly_fpv/sils_link.py          steps SILS with our app one message at a time (closed loop)
stampfly_fpv/deploy.py             policies on the computer (the same code for SILS and the real vehicle)
stampfly_fpv/runner.py             for real flights: receives video, and the phases in which a policy has control
sils_app/                          builds SILS with our app (firmware/app)
stampfly_fpv/viz.py                videos of episodes
scripts/                           scripts to run
checkpoints/                       policies of the first approach and training logs
results/                           tables, plots, videos and comparisons with SILS
tests/                             unit tests
```
