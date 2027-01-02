# m5-stampfly-fpv-autonomy

English | [日本語](README.ja.md)

<a href="https://www.youtube.com/watch?v=I2kXj1D0ipA"><img src="https://i.ytimg.com/vi/I2kXj1D0ipA/maxresdefault.jpg" width="640" alt="Watch the film: no pilot, just milk"></a>

The film (2:27), an affectionate parody of [Saqoosha's tAInyPilot film](https://www.youtube.com/watch?v=zEC9wYqgUk4), which is why this project exists.

Autonomous indoor FPV flight for a palm-sized drone. An [M5 StampFly](https://docs.m5stack.com/en/app/StampFly) (47 g with everything on it) carries a [XIAO ESP32-S3 Sense](https://www.seeedstudio.com/XIAO-ESP32S3-Sense-p-5639.html) camera and flies through a gate made of milk cartons, guided by nothing but its own video and sensors. No external cameras, no motion capture, no markers on the gate.

The flight policy is trained entirely in simulation and runs on a Raspberry Pi 5 or a laptop. Everything is here: firmware, radio link, simulator, training, and the flight tools.

| StampFly with the XIAO ESP32-S3 Sense | The first pass through the real gate, 2026-12-26 |
|---|---|
| <img src="docs/images/hardware/xiao-on-stampfly-oblique.png" width="360" alt="M5 StampFly with a XIAO ESP32-S3 Sense on top"> | <img src="docs/images/real/first-pass.gif" width="480" alt="A small drone hovers in a room, flies through a square gate of milk cartons on a stool, and rises behind it"> |

Nobody is steering. The drone finds the gate in its own video ([how it works](#how-it-works), [mounting and power](docs/hardware.md)). Real speed, cropped and steadied from a phone video.

## Where it stands (2026-12-28)

| Task | Real vehicle | Simulation |
|---|---|---|
| Take off, find the gate, fly through it once, land behind it | Works. 8 of the 10 flights on 2026-12-27 went through, all computed on a Raspberry Pi 5. The last two did not touch the gate and did not jump up behind it | 40 of 40 |
| Three laps through the same gate, round its side | Twice. In the tenth flight of 2026-12-28, three times through in 15.6 s, then the landing failed. On 2026-12-31, in the first flight on the corners alone, three times through and a landing in front of the gate | On the corners alone, on the real firmware in the simulator, landing included: 23 of 24. The way before: 119 of 120 in a model of the room, before that flight. On the real firmware in the simulator, landing at home included: 43 of 60 |
| Three laps through two identical gates side by side, out through one and back through the other | Three of the five flights that began their laps on 2027-01-02, the last two in a row with the same version: six passes in 16.3 to 17.3 s, then a landing in front of the first gate. Six laps were tried seven times the same day: the best made eleven passes, none all twelve | On the real firmware, with a scan of the room as the camera's picture, landing included: 20 of 20. The corner network has learned from the same scan |

The software changed between flights, so the real numbers are a record of what happened, not a success rate. Every flight, the failed ones included, is in the [flight log](docs/sim/flight-log.md) with what we found out about the cause.

The simulation counts are for the whole chain, from rendered images to sticks. The laps fail on the real vehicle for reasons the simulator did not contain. What we are working on now (2026-12-29): laps that keep the nose on the gate, with height and position from the camera alone; the downward range sensor and our floor-step logic turned out to be what failed ([flight log](docs/sim/flight-log.md)).

## How it works

```mermaid
flowchart TB
    CAM["Camera<br/>XIAO ESP32-S3 Sense"]
    subgraph computer["Raspberry Pi 5 or PC"]
        CORNERS["1 Find the corners<br/>(U-Net)"] --> STATE["2 Work out the position<br/>(Kalman filter)"] --> POLICY["3 Fly<br/>(policy, PPO)"]
    end
    BRIDGE["Bridge<br/>ESP32-S3"]
    SF["Vehicle<br/>StampFly"]
    CAM -- "Wi-Fi: VGA (640×480), 41 fps" --> CORNERS
    POLICY -- "USB: commands" --> BRIDGE
    BRIDGE -- "USB: attitude, flow, height" --> STATE
    BRIDGE -- "ESP-NOW: commands" --> SF
    SF -- "ESP-NOW: telemetry" --> BRIDGE
```

The video, VGA (640×480) at 41 fps, goes to the computer over Wi-Fi, and commands go back over ESP-NOW. On the computer, three small steps turn an image into a command:

1. **Find the corners.** A small U-Net, trained on rendered images only, finds the gate's 8 corners (22 to 25 ms per image on a Raspberry Pi 5).
2. **Work out where the vehicle is.** A Kalman filter combines the corners with the vehicle's attitude, optical flow and height. Nothing is learned here.
3. **Fly.** A small network, trained with PPO in a JAX simulator, sees only that estimated state and asks for tilt and heading. A formula sets the climb rate, and the vehicle's own firmware holds it.

<img src="docs/images/sim/gate-corners.gif" width="400" alt="View of the simulated vehicle's camera. The gate's corners are circled and the vehicle flies through the gate">

Steps 1 to 3 in the simulator, seen by the simulated camera. The circles are the corners the network found.

When a flight fails, the three steps show which part was wrong. An earlier version went straight from pixels to sticks: it never passed the real gate in 6 flights, and we could not tell whether it had misjudged the image or the flying. The structure follows [tAInyPilot](https://www.youtube.com/watch?v=Xip9WiQ0mCw). Details: [docs/sim/gate-state.md](docs/sim/gate-state.md).

## What you need

- M5 StampFly
- [Seeed Studio XIAO ESP32-S3 Sense](https://www.seeedstudio.com/XIAO-ESP32S3-Sense-p-5639.html), with a Grove to Dupont cable and insulating tape
- Any ESP32-S3 board with native USB, as the ESP-NOW bridge
- A computer to fly from: a Raspberry Pi 5, or a laptop or PC
- A 2.4 GHz Wi-Fi access point used by nothing else. A Raspberry Pi with a USB Wi-Fi adapter can be one ([docs/field.md](docs/field.md))
- A gate (below), and free floor in front of it and behind it
- For training, a GPU. We used one RTX 3060 (12 GB)

You can train and test in the simulator without owning a vehicle.

<a href="dashboard/README.md"><img src="dashboard/images/stampfly-in-hand.webp" width="480" alt="A StampFly turned by hand, its live view and telemetry on the small screen of a Raspberry Pi"></a>

The [dashboard](dashboard/README.md) shows the live view and the telemetry on a small screen of a Raspberry Pi. You can try it without a drone.

Only interested in the camera? The XIAO works on its own as a small digital FPV camera, VGA (640×480) at about 41 fps with about 27 ms of latency: [firmware/xiao](firmware/xiao/README.md).

### Building the gate

Ours is made of eight 1-liter milk cartons, on a round stool.

| From the front | From above |
|---|---|
| <img src="docs/images/gate/milk-carton-gate-front.jpg" width="430" alt="A square gate made of eight milk cartons on a round wooden stool, seen from the front"> | <img src="docs/images/gate/milk-carton-gate-above.jpg" width="430" alt="The same gate seen from above, with a ninth milk carton and a tape measure beside it"> |

1. Drink the 8 liters of milk that come in the milk cartons.
2. Open the milk cartons flat without cutting them, and fold each back into a square tube 7 cm wide and 24 cm long, with the gable straightened.
3. Join two tubes bottom to bottom into a bar of 48 cm. Make four bars.
4. Join the bars into a square, each end against the side of the next bar. The opening is 42.5 cm square.
5. Put it on a stool or a small table 40 to 60 cm high.

A second gate takes another 8 liters.

No colours or markers are needed. A plain cardboard frame of about the same size worked for the corner network too. Measure what you built and write the numbers into a file like [`milk_carton_gate.yaml`](sim/configs/setups/milk_carton_gate.yaml).

## Getting started

```sh
git clone --recursive https://github.com/yuiseki/m5-stampfly-fpv-autonomy.git
cd m5-stampfly-fpv-autonomy
cp local.env.example local.env                                       # the MACs of the three boards
cp firmware/xiao/main/secrets.h.example firmware/xiao/main/secrets.h # Wi-Fi for the XIAO
scripts/build.sh vehicle && scripts/flash.sh vehicle --erase         # ESP-IDF v5.5.2
scripts/build.sh bridge  && scripts/flash.sh bridge
scripts/build.sh xiao    && scripts/flash.sh xiao
```

Then:

1. [Hover it](docs/flying.md) with the host tools, and check the [video](docs/camera.md).
2. [Set up the simulator](docs/sim/setup.md).
3. [Train the corner network and the policy](docs/sim/gate-state.md#train-your-own) for your gate (about 20 and 95 minutes on our GPU).
4. Test the whole chain in simulation with `sim/scripts/closed_loop_gate.py`.
5. Hold the vehicle in your hand in front of the gate and check that the position is right, with `sim/scripts/watch_gate.py`.
6. [Fly](docs/sim/gate-state.md#fly) with `sim/scripts/fly_policy.py`.

We do not publish the weights of the corner network and the policy that flew. Weights, gate and room differ from person to person, and growing the brain of your own vehicle is the best part.

## Safety

- The take-off tools do nothing without `--i-have-approval`. Give it only when a person watching the vehicle has agreed to that one flight.
- Unplug the StampFly's USB cable before flying.
- When the computer goes silent for 0.3 s the vehicle hovers, and after 2 s it lands.
- Never give a policy the sticks where there is no gate in view. The early pixels-to-sticks policy asks for full speed ahead.
- Keep people and anything fragile away from the gate and the space behind it. This is experimental software, and it has flown into a wall.

## What we learned on the real vehicle

- Weigh your vehicle. We assumed 40 g and it was 46.7 g, so the first policy could not hold its height.
- Throw broken JPEGs away. OpenCV returns a truncated JPEG as an image without an error. In one flight 15 % of the frames were broken, and the policy answered them with large sticks. Treating libjpeg's warnings as failures solves it (`sim/stampfly_fpv/jpeg_strict.py`).
- The downward range sensor measures furniture. Over a stool the range drops by 45 cm, the vehicle takes that for a fall and climbs. Several of our crashes had to do with this ([`floor_step.hpp`](firmware/app/floor_step.hpp)).
- Do not share the 2.4 GHz band. With an access point of its own the video had no broken frames; on the home network 42 % were broken. Measure the round trip of the command link too: signal strength and packet counts looked fine on a channel where answers took up to 0.9 s.
- Put into the simulator what is in your room. The laps worked 72 times out of 80 until we added the motor hood of the treadmill the gate stood on; then it was 3 out of 40, with the same failure as the real flight.

## Documentation

| Document | What is in it |
|---|---|
| [docs/setup.md](docs/setup.md) | Parts, build, flash, tests |
| [docs/hardware.md](docs/hardware.md) | Mounting and powering the XIAO |
| [firmware/xiao](firmware/xiao/README.md) | The XIAO on its own as a digital FPV camera: build, settings, writing a receiver |
| [docs/camera.md](docs/camera.md) | The video link, what to do when there is no video, lens calibration |
| [dashboard/](dashboard/README.md) | Live view and telemetry on a small screen of a Raspberry Pi, with its bill of materials |
| [docs/flying.md](docs/flying.md) | Flying over ESP-NOW, the control modes, the safeguards, the settings we changed |
| [docs/field.md](docs/field.md) | Flying anywhere with a Raspberry Pi, flashing in the field, radio problems |
| [docs/pitfalls.md](docs/pitfalls.md) | **Read before every flight.** What only the real vehicle showed, and the checks that would have saved the flight |
| [docs/sim/gate-state.md](docs/sim/gate-state.md) | The method: corners, state estimate, policy. How to train it and fly it |
| [docs/sim/corner-laps.md](docs/sim/corner-laps.md) | Three to seven laps and a landing on the gate's corners alone, on the vehicle's firmware in the simulator. Flown three times: once three laps and a landing, once a crash after the first pass, once two laps |
| [docs/sim/plan-results.md](docs/sim/plan-results.md) | 62 cases with one fault at a time, on the computer and on the vehicle's firmware in the simulator: what they found, and where the flight begins to go wrong |
| [docs/sim/room-map.md](docs/sim/room-map.md) | Laps with the position from a map of the room (a 3D Gaussian splat): why the corners are not enough, what was measured, what is not done. Simulator only so far |
| [docs/sim/all-flights.md](docs/sim/all-flights.md) | **What all flights say together:** batteries, turning, height, time without pictures |
| [docs/sim/flight-log.md](docs/sim/flight-log.md) | Every real flight of a policy, with failures and causes |
| [docs/sim/setup.md](docs/sim/setup.md) | Simulator setup and commands |
| [docs/sim/environment.md](docs/sim/environment.md) | The environment: vehicle model, timing, camera, courses, rewards |
| [docs/sim/sim2real-gaps.md](docs/sim/sim2real-gaps.md) | What the simulator still gets wrong |

About the first approach, from pixels to sticks: [training](docs/sim/training.md), [results](docs/sim/results.md), [evaluation on the real firmware in simulation](docs/sim/sils.md), [using photos of a real room as the background](docs/sim/real-room.md), [choice of simulator](docs/sim/simulator-choice.md).

## Directories

| Directory | What is in it |
|---|---|
| `ecosystem/` | [StampFly Ecosystem](https://github.com/M5Fly-kanazawa/stampfly_ecosystem) (submodule, f0041b76, unmodified) |
| `firmware/app/` | Our app for the vehicle: ESP-NOW link, commands, failsafes, floor steps |
| `firmware/patches/` | Patches applied to a copy of the ecosystem when building |
| `firmware/bridge/` | ESP-NOW bridge |
| `firmware/xiao/` | XIAO camera |
| `protocol/` | Message definitions for ESP-NOW |
| `host/` | Python on the computer (`sfa`: commands and telemetry, `xcam`: video) and tools |
| `sim/` | Simulator, training, evaluation, flight tools for policies |
| `dashboard/` | Live view and telemetry on a small screen |
| `calib/` | Lens calibration of our XIAO |
| `viz/` | Attitude viewer for the browser |

## Contributing

Issues and pull requests are welcome in English or Japanese. If you fly this, we would like to hear how it went, crashes included.

## License

Apache-2.0 ([LICENSE](LICENSE)). Notices for the parts ported from StampFly Ecosystem (MIT), for Espressif's esp32-camera (Apache-2.0, modified) and for the viewer's 3D model (MIT) are in [NOTICE](NOTICE).
