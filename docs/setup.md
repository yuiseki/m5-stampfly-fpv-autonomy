# Setup, build and flash

English | [日本語](setup.ja.md)

## What you need

| Item | Used for |
|---|---|
| M5 StampFly | The vehicle. It gets the StampFly Ecosystem firmware plus the app in this repository |
| [Seeed Studio XIAO ESP32-S3 Sense](https://www.seeedstudio.com/XIAO-ESP32S3-Sense-p-5639.html) (OV3660 camera, pin headers soldered on) | FPV camera. Sits on the StampFly and sends video to the computer over Wi-Fi (UDP) |
| [Grove to Dupont female cable](https://docs.m5stack.com/en/accessory/cable/Grove_to_Dupont), insulating tape | Powers the XIAO with 5 V from the StampFly's Grove connector |
| An ESP32-S3 board with native USB (we use an M5Stamp-S3Bat, and an M5Stack AtomS3R until 2026-12-25) | The bridge. Plugs into the computer and talks to the StampFly over ESP-NOW |
| Computer (tested on Linux) | Building, flashing, commands, video, training |
| 2.4 GHz Wi-Fi access point | Carries the XIAO's video. Connect the computer by cable for less jitter |

See [hardware.md](hardware.md) for mounting the XIAO and wiring its power. The XIAO and its cable make the vehicle heavier than a stock StampFly.

## Software

```sh
git clone --recursive https://github.com/yuiseki/m5-stampfly-fpv-autonomy.git
cd m5-stampfly-fpv-autonomy
cp local.env.example local.env                                   # write the MACs of the three boards
cp firmware/xiao/main/secrets.h.example firmware/xiao/main/secrets.h   # SSID and password of the XIAO's Wi-Fi
```

`local.env` and `secrets.h` are ignored by Git. Do not commit them.

Put ESP-IDF v5.5.2 in `~/esp/esp-idf-v5.5.2`, or set `IDF_PATH` if it is elsewhere. This is the version StampFly Ecosystem releases are built with. Newer versions turn warnings in the upstream sources into errors.

Python on the computer:

```sh
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r host/requirements.txt
```

## Build

```sh
scripts/build.sh vehicle   # StampFly: a patched copy of the ecosystem + firmware/app -> build/vehicle
scripts/build.sh bridge    # bridge -> build/bridge
scripts/build.sh xiao      # XIAO -> build/xiao
```

The submodule is never modified. `vehicle` copies the ecosystem's vehicle firmware to `build/eco` and applies three patches there before building:

| Patch in `firmware/patches/` | What it does |
|---|---|
| `bmi270-acc16g.patch` | Accelerometer range from ±8 g to ±16 g. With the XIAO on board, motor vibration shifted the mean of the vertical acceleration at ±8 g, and the vehicle slowly sank while hovering |
| `mixer-priority.patch` | When a motor reaches its limit, heading gives way first, then thrust. Roll and pitch are kept |
| `floor-step.patch` | A sudden change of the downward range (a stool, a treadmill) is a change of the floor, not a fall |

(The `sils-*.patch` files are for the simulated firmware only.)

## Flash

```sh
scripts/flash.sh vehicle --erase   # --erase the first time only: with another firmware's NVS left over it does not boot
scripts/flash.sh vehicle
scripts/flash.sh bridge
scripts/flash.sh xiao
```

The target is named by its MAC (the USB serial number) from `local.env`, and flashing stops if that MAC is also given for another board. On systems other than Linux, give the port directly with `PORT=<serial port>`.

Flashing without `--erase` keeps the parameters saved on the vehicle.

Always unplug the USB cable from the StampFly before flying.

## Tests

```sh
.venv/bin/python -m pytest -q host/tests dashboard/tests   # computer side: messages, commands, flight scenarios, video, floor steps
make -C firmware/app/test test                  # logic of the vehicle's app, on the computer
make -C protocol/test test                      # layout of the messages
```

For simulation and training, see [sim/setup.md](sim/setup.md).

## What we measured after building

These are from our own boards, as a reference for yours.

| What | Result |
|---|---|
| XIAO firmware, on the ground, USB power (2026-12-06) | 333 frames in 8 s (41.5 fps), none missing. Latency 25.5 ms median, 35.0 ms at the 95th percentile |
| Vehicle firmware through the bridge, USB power, no battery (2026-12-06) | 501 telemetry frames in 10 s (50.1 Hz), none missing. 100 of 100 pings answered, 5.2 ms median, 14.9 ms at the 95th percentile |
| `fly_hover.py --hold 10`, target height 0.5 m, 3 flights on one battery (2026-12-06) | Range to the floor 0.46 to 0.66 m in the first. Standard deviation 0.05, 0.049 and 0.036 m |
| M5Stamp-S3Bat as the bridge, vehicle on the floor on battery (2026-12-25) | 200 of 200 pings answered, 3.8 ms median, 7.5 ms at the 95th percentile, 24.6 ms at most. 3,000 telemetry frames in 60 s, none missing |
