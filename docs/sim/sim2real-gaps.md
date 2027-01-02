# What the simulator still gets wrong

English | [日本語](sim2real-gaps.ja.md)

What has gone wrong on the real vehicle so far, with causes, is in the [flight log](flight-log.md). This page lists the differences we know of and what to do before you fly.

## Open differences

1. **What stands under the vehicle.** The simulator only knows the surfaces you put in. The motor hood of a treadmill that was missing there cost us a flight, and stray readings of the range sensor another. `closed_loop_gate.py --box` adds flat surfaces. Readings from nowhere are only simulated in the tests of `firmware/app/floor_step.hpp`, not in the training or in the test of the whole chain.
2. **Moments of inertia and the camera's position** are not measured. Mass (46.7 g) and centre of mass are ([hardware.md](../hardware.md#what-it-does-to-the-vehicle)). The camera's downward angle changes from flight to flight, 8 to 17° so far, and the [state estimate](gate-state.md) works it out in flight.
3. **Differences between the motors** are not randomised, apart from a constant yaw torque. In hover the diagonal pairs of our vehicle are often far apart, for example 0.88, 0.59, 0.88 and 0.66 duty, and this changes within seconds. We do not know why.
4. **Little thrust to spare.** Our vehicle needs about 80 % motor duty to hover, close to the hard end of the simulator, where the vehicles that crash need 0.84 or more ([results](results.md#the-teachers-crashes-are-vehicles-without-thrust-to-spare)).
5. **Errors of the attitude estimate.** In SILS the firmware's estimate reads 1.3 to 1.8° too little while tilted. The environment only adds a constant bias.
6. **Delay of the commands.** Assumed to be 10 ms and randomised. We measured the ping from the computer to the vehicle and back (4.0 to 5.2 ms median, 7.9 ms at the 95th percentile on a quiet channel), but not the time from a received command to the motors, nor the whole loop from a stick to its effect in the image.
7. **Looks.** Walls, floor and gate are synthetic textures. Automatic exposure, white balance, vignetting and the details of the JPEG compression are missing or rough.
8. **The firmware's trim learning**, which adjusts the attitude's trim in hover with the sticks centred, is not modelled.
9. **Air.** Ground effect, flow around the gate and the vehicle's drag have not been identified. The drag is a placeholder.
10. **The gate** is a rigid frame of four boxes. A real one is softer and not quite square. SILS has no walls, so there we only judge the floor and the frame.
11. **Laps**: the estimate's drift while the gate is out of view has the same form as the filter assumes, so results for laps are probably optimistic ([gate-state.md](gate-state.md#laps-through-one-gate)).

## Before you fly a policy

First go through the list in [pitfalls.md](../pitfalls.md#before-a-flight).

Measure:

- The mass with the battery in. A kitchen scale will do. Write it into `configs/vehicle/`.
- The centre of mass and the yaw torque, from the logs of a few hovers ([`balance.py`](gate-state.md#measure-the-balance-of-your-vehicle)).
- Your gate and its stand, everything flat under the way, and the free space around it (`configs/setups/`, `--keep`).
- The links where you want to fly: video without broken frames, and the round trip of the commands ([flying.md](../flying.md#the-radio-channel)).

Then:

- Hold the vehicle in your hand in front of the gate and watch the estimated position with `watch_gate.py`.
- Run the policy without sending anything: `fly_policy.py --shadow`. It receives video, computes, and writes `flights/<time>-shadow.csv`. The vehicle may stand on the floor or be moved by hand.
- Start with one gate at low speed, a soft gate, and nothing fragile nearby.
- Have a person watch who can stop it. Ctrl-C lands, a second Ctrl-C cuts the motors.
- Unplug the USB cable.
- Do not fly when hovering needs more than 0.8 duty. In the simulator crashes increase from there on, and above 0.9 almost every vehicle falls.
- Leave room behind the gate. The image-to-sticks student went on for up to 1.8 m in SILS after passing at about 1.4 m/s.

If a policy sees no gate, it is outside of what it has learned. The first student held the pitch stick at almost −1, full speed ahead, on images of a room without a gate (mean −0.99, measured in shadow mode).

## What counts as a pass

We do not take the policy's output or the vehicle's estimate as proof of a pass. For the flights so far, the recorded video decides. For a measurement, the XIAO's frames can be registered in a COLMAP model of the room, to see whether the vehicle crossed the gate's plane inside the opening ([real-room.md](real-room.md)). No external camera is needed.

One success does not finish anything. Once the software stops changing between flights, the number of flights will be fixed in advance and the share of passes reported.
