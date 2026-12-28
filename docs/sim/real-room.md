# Using a real room as the simulator's background

English | [日本語](real-room.ja.md)

This belongs to the first approach, the student that goes from images to sticks. The approach that flies now only needs some photos of the room without the gate ([gate-state.md](gate-state.md#train-your-own)).

Students trained in synthetic rooms (plain walls, checkerboard or wooden floors) could not tell the gate from other things in images of a real room ([results](results.md#cardboard-gate-in-a-small-room)). So we reconstruct the room in 3D from photos and use its looks as the simulator's background. The simulator draws the gate and its stand itself, so you can prepare the background before the real gate exists.

Photos of a room, its reconstruction, the baked background and the policies trained on it are all copies of someone's private space. `sim/local_backgrounds/` and everything with `_room` in its name under `sim/checkpoints/` and `sim/results/` is ignored by Git.

## Steps

1. Take photos of the room (a few hundred with a phone, plus video from the vehicle's XIAO).
2. Work out where they were taken with COLMAP, and register the XIAO's frames in the same model.
3. Set the scale and the floor from something of known size (the gate's stand), and express the gate's position in the model's coordinates.
4. Train 3D Gaussian Splatting on the room (we use [Brush](https://github.com/ArthurBrussee/brush)) and remove the Gaussians inside a box around the gate and its stand.
5. Put a grid over the space where the vehicle flies, render the 6 faces of a cube at every point, and pack them into a background (`scripts/bake_background.py`).
6. Train the student again with that background (`course.background`, `randomize.background_prob`).

## 1. Photos

- Lock exposure and focus. Photos are sharper than frames cut from a video.
- You need photos from where the vehicle flies, looking where it looks. 3DGS falls apart away from the views it was trained on. In our room it was good within 0.3 m of a photo facing the same way (within 30°), and useless beyond 0.9 m. Also take photos looking to the far side of the gate, where the vehicle stops. We forgot them, and the background there is blurred.
- Windows mirror the room at night. The reflections are reconstructed as things behind the window.
- White walls have no texture, so few points there help to align the photos.
- Hold the vehicle with the XIAO in your hand, walk past the gate a few times, and record its video (`host/tools/record.py --passive`). Use it to check the background and to try the policy on real images.

## 2 and 3. COLMAP and coordinates

- Build a model from the phone's photos first. Ours: 271 photos from a Pixel 7 scaled to 2040×1536, SIFT, exhaustive matching, incremental mapper. All 271 were registered.
- Pick the sharp frames of the XIAO (high variance of the Laplacian) and add them as a second camera, with its intrinsics fixed (`camera` in `configs/default.yaml`). 335 of 342 were registered.
- We took the scale from the stand in two ways, the length of its top's edge and its height above the floor. They differed by 0.6 %. The floor is a plane fitted to the lowest points.
- Write the gate's position and direction in the format of `gate_pose.json`, described in the docstring of `bake_background.py` (`R`, `t`, `units_per_m`). The gate's coordinates are NED, with the origin in the centre of the opening and x through the gate.
- Once the real gate exists, register photos of it in the same model and measure it. We added 49 photos taken by day to the model of the night (all registered, mean reprojection error 1.6 to 5.7 px per image), marked 68 corners of the frame by hand in 9 of them, and fitted a box-shaped frame (about 10 px, or 5 to 8 mm at that distance).
- The measurements are in `setup=cardboard_table_short_measured`. The gate's centre was 2.7 cm and its direction 1.5° from where we had assumed them, and the frame was 4.7 cm deep, not 1 cm. The student's success rates hardly changed with the measured gate (0.99 / 0.77 to 1.00 / 0.75).
- The real frame leaned by 4.4°. The simulated one stands upright.

## 4. 3DGS and cutting out the gate

- We trained for 30,000 steps with Brush's CLI on the photos and the XIAO's frames together (about 27 minutes on an RTX 3060, about 1.7 million Gaussians).
- Include the XIAO's frames. With the phone's photos alone, the renders were further from the XIAO's images (PSNR 14.7 dB instead of 18.2 dB).
- For XIAO frames left out of the training, the renders reached about 29 dB with training frames nearby and about 18 dB when a whole stretch of the path was left out.
- Brush picks a GPU through Vulkan (wgpu). With several GPUs, Vulkan's numbers can differ from CUDA's. On our machine they were reversed. Choose with `DRI_PRIME=pci-<bus>` and `MESA_VK_DEVICE_SELECT_FORCE_DEFAULT_DEVICE=1`.
- Brush can panic and still exit with code 0. Check whether the PLY was written.
- Remove Gaussians whose centre lies in a box around the gate and its stand (ours: ±0.30 m from the stand's centre, from 2 cm above the floor to 1.15 m). Keep the floor.

## 5. Bake the background

```sh
.venv/bin/python scripts/bake_background.py views --pose gate_pose.json --origin -1.2 -0.3 -0.23 --shape 25 7 7 \
    --step 0.1 --size 96 --out bake/
# render each camera of bake/sparse/0 (COLMAP text format, PINHOLE, 90 deg field of view) from the cut 3DGS into bake/faces/
.venv/bin/python scripts/bake_background.py assemble --views bake/views.json --faces bake/faces \
    --out local_backgrounds/room.npz
```

- The grid runs from 1.2 m in front of the gate to 1.2 m behind it, ±0.3 m sideways and 0.4 to 1.0 m high, every 0.1 m. That is 7,350 faces, about 2 minutes with Brush. The file is about 176 MB.
- Brush has no mode that only renders. We made a dataset with every camera as an evaluation image, ran one step with learning rate 0, and had it save the evaluation images.
- When rendering, the simulator looks up the cube maps at the 8 grid points around the camera and interpolates the colours by direction. Backgrounds drawn from the position of XIAO frames matched the real images to a few pixels, less than one texel. The interpolation costs almost no quality. The resolution of the faces decides it: 19.1 dB at 96 px and 26.9 dB at 384 px against renders straight from the 3DGS. The policy sees 64×48 pixels, so we use 96 px.

## 6. Training

```sh
ROOM="--override course.background=local_backgrounds/room.npz --override randomize.background_prob=0.8"
$LIM .venv/bin/python scripts/train_student.py --teacher checkpoints/teacher_short/teacher.pkl \
    --out checkpoints/student_room --init checkpoints/student_short/student.pkl --iters 40 --beta_iters 5 $SHORT $ROOM
$LIM .venv/bin/python scripts/train_student.py --teacher checkpoints/teacher_short/teacher.pkl \
    --out checkpoints/student_room --resume --iters 40 --beta_iters 5 $SHORT $ROOM
$LIM .venv/bin/python scripts/evaluate.py --teacher checkpoints/teacher_short/teacher.pkl \
    --student checkpoints/student_room/student.pkl --conditions short_nominal short_randomised \
    --override course.background=local_backgrounds/room.npz --out results/eval_room
```

`$SHORT` is defined in [setup.md](setup.md). The teacher does not see the background, so it need not be trained again.

Success rates in our room, in the simulator (256 episodes, nominal / randomised):

| Student | With background | Without (synthetic room) |
|---|---|---|
| Trained in synthetic rooms only (`student_short`) | 0.07 / 0.02 | 0.99 / 0.67 |
| Trained with the background only | 0.99 / 0.82 | 0.04 / 0.04 |
| `background_prob=0.8` | 0.99 / 0.77 | 0.90 / 0.47 |
| `background_prob=0.5` | 0.98 / 0.70 | 0.99 / 0.62 |

- A student trained with the background only hardly passes without it. We think it flies by where it is relative to the background, not by the gate. In a real room the same could happen when light or furniture change.
- `randomize.background_prob` is the share of episodes that use the background. More of it helps with the background and hurts without.
- A second student with `background_prob=0.8` and another random seed reached 0.99 / 0.79 and 0.91 / 0.54, so we estimate about ±0.05 from the seed alone. Changing the gradient steps per DAgger iteration (`--grad_steps`, 250 by default) to 125 or 500 made no difference with the background, but without it the nominal rate varied widely: 0.77, 0.90 and 0.42 for 125, 250 and 500.
- For every student, 16 to 18 of the randomised failures are vehicles that fall to the floor because they are too heavy or too weak. The teacher loses the same ones.

### Day and night

A room with windows looks very different by day and by night. Besides the background made from photos taken at night, we trained a second 3DGS from 135 photos taken by day (123 registered) and 49 of the gate, and baked it on the same grid. The photos of the day could be registered in the model of the night, and `point_triangulator` added points without moving the photos (186,000 to 274,000). While Brush was training, we ran another COLMAP on the same GPU and Brush stopped without a word at step 13,200. Keep the GPU free.

With two backgrounds in `course.background`, every episode uses one of them. Success rates with the measured gate (`setup=cardboard_table_short_measured`, 256 episodes, nominal / randomised):

| Student | Day | Night | No background |
|---|---|---|---|
| Trained with the night only (`background_prob=0.8`) | 0.00 / 0.02 | 0.98 / 0.77 | |
| Trained on with both for 80 iterations (`background_prob=0.8`) | 0.99 / 0.73 | 0.99 / 0.79 | 0.82 / 0.41 |

The student that had only seen the night hardly ever passed by day. On the real image path (VGA 640×480, JPEG, scaled down), the student trained on both reached 1.00 / 0.66 by day and 1.00 / 0.72 by night in 32 episodes.

```sh
ROOM="--override course.background=[local_backgrounds/room_night.npz,local_backgrounds/room_day.npz] --override randomize.background_prob=0.8"
```

All these numbers are from the simulator. On the real vehicle, students trained like this did not pass the gate ([flight log](flight-log.md)).

### Comparing with real images

We picked sharp frames from the recording made by hand and registered them in the COLMAP model (483 of 685). Rendered from the same positions, gate and background appeared in the same place and size as in the real images. With `--Mapper.fix_existing_frames 1`, `mapper` registers new frames without moving the old photos.

`scripts/shadow_vs_pose.py` compares the output of `shadow_replay.py` with those positions. For bands of distance it counts whether the student steers to the side the gate is on. In our recording the gate was almost always on one side (at 0.5 to 1.5 m, only 4 of the 426 steps with the gate more than 3° off centre had it on the left), so a student that always steers one way looks good. The script also gives a rate balanced between left and right, but only if each side has at least 5 steps. Showing the student one still image at a time did not work either: even for simulated images its output had almost no correlation with the gate's direction. It flies on a sequence of images and its own past sticks, so we believe a recording made by hand cannot tell a good policy from a bad one.
