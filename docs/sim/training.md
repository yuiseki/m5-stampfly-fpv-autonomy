# Training the first approach: teacher and student

English | [日本語](training.ja.md)

This page is about the policy that goes straight from images to sticks. It did not pass the real gate ([flight log](flight-log.md)). To train the approach that did, see [gate-state.md](gate-state.md#train-your-own).

## Teacher (privileged information, PPO)

- Observation: position, velocity and attitude relative to the current gate without delay, body rates, the next gate, the last 4 sticks, and the randomised values of the vehicle (hover throttle, control delay, mass, thrust efficiency).
- Action: the mean of the sticks (Gaussian policy). The output a maps to throttle = (a0 + 1)/2 and roll, pitch, yaw = a1..a3.
- PPO: 1024 environments × 64 steps, 4 epochs, 8 minibatches, γ 0.99, λ 0.95, clip 0.2, learning rate 3e-4. All randomisation on, courses of 1 to 3 gates mixed. 80,000,000 steps, about 45 minutes on the CPU.

## Student (FPV, DAgger)

- Observation: the 3 newest colour images at 64×48, delayed and degraded, each with its age, and the last 4 sticks. This is only what the computer on the ground really has.
- Network: 4 convolutional and 3 fully connected layers, tanh at the output.
- Training: DAgger. Each iteration runs 256 environments × 64 steps. The teacher acts with probability β, otherwise the student (β falls from 1 to 0 over 15 iterations). Every state visited gets the teacher's action, computed from the true state, as its label, and the student regresses on a buffer of 150,000 samples. 40 iterations, then twice 40 more with `--resume`: 120 in all, about 4 hours on the CPU. The buffer starts empty each time. With fixed seeds, 80 and 120 iterations gave the same results within the error, so we stopped there.
- Why DAgger and not an asymmetric actor-critic: the teacher is already strong. Showing its actions on the states the student visits needs fewer samples than reinforcement learning from images, which is slow on a CPU.

## Training again for lower speed

With a positive `speed` reward (0 by default), the square of the speed above `speed_limit` [m/s] costs something. Change settings with `--override` and start from existing weights with `--init`.

```sh
.venv/bin/python scripts/train_teacher.py --out checkpoints/teacher_slow --init checkpoints/teacher/teacher.pkl \
    --steps 30000000 --override reward.speed=0.5 --override reward.speed_limit=1.2
.venv/bin/python scripts/train_student.py --teacher checkpoints/teacher_slow/teacher.pkl --out checkpoints/student_slow \
    --init checkpoints/student/student.pkl --iters 40 --beta_iters 5 \
    --override reward.speed=0.5 --override reward.speed_limit=1.2
.venv/bin/python scripts/evaluate.py --teacher checkpoints/teacher_slow/teacher.pkl \
    --student checkpoints/student_slow/student.pkl --out results/eval_slow
```

About 20 minutes for the teacher and 2.5 minutes per iteration of the student (CPU, 16 threads).

## Training again on a circuit

`course.circuit=true` puts the gates in a ring ([environment](environment.md#course-rewards-and-end-of-an-episode)). We started from the slower teacher and student and trained on with 12 gates, 2 laps and an oval of 0 to 0.3. The commands are in [setup.md](setup.md) and the results in [results.md](results.md#circuit). Episodes are long (35 to 40 s), so the success rate printed every 64 steps rests on only a few to about twenty finished episodes.
