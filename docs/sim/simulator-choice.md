# Choice of simulator

English | [日本語](simulator-choice.ja.md)

[StampFly Ecosystem](https://github.com/M5Fly-kanazawa/stampfly_ecosystem) (MIT, commit f0041b76, 2026-11-27) comes with several simulators:

| Candidate | What it is | Good at | Why we do not train in it |
|---|---|---|---|
| SILS (`simulator/sils`) | A MuJoCo 3.9 vehicle running the unmodified vehicle firmware on a deterministic pseudo RTOS | Runs the firmware itself, with the ESKF, the state machine and the battery's voltage drop | One C++ process at about real time (14 s for a 15 s flight). It cannot be stepped from Python, and sticks only come from a scenario file or from standard input in real time. Not usable for parallel reinforcement learning |
| MuJoCo (MJX) | The vehicle model of SILS | Parallel on a GPU | The firmware is C++ and would have to be ported. Needs a GPU |
| Genesis | General physics and rendering | Parallel, with rendering | Has none of the firmware's behaviour (PID, mixer, thrust to duty, motors), so the same port is needed. Needs a GPU |
| VPython | A visual simulator for teaching | Easy to read | Runs one step after the other, slow |

So we split the roles:

- For training: our own environment in JAX (`sim/`). We ported the ecosystem's motor equations (`plant.cpp` of SILS) and the firmware's STABILIZE path (`pid.hpp`, `pid_controller.cpp`, `actuator.cpp`, `command.cpp`) function by function. With `vmap` and `jit` it runs at about 30,000 steps per second on 32 CPU cores, PPO updates included. The design follows crazyflow (MIT).
- As the reference: SILS. The same sticks go into SILS and JAX, and we compare the responses ([sils.md](sils.md)).

We learned from these four open source projects, without copying code:

- [crazyflow](https://github.com/learnsyslab/crazyflow) (MIT): vehicle and firmware in JAX, parallel through vmap.
- [gym-pybullet-drones](https://github.com/learnsyslab/gym-pybullet-drones) (MIT): how to divide up the environment, and rewards.
- [aerial_gym_simulator](https://github.com/ntnu-arl/aerial_gym_simulator) (BSD-3-Clause): parallel rendering, and tasks with gates.
- [flightmare](https://github.com/uzh-rpg/flightmare) (MIT): flying through gates from FPV images as a task.
