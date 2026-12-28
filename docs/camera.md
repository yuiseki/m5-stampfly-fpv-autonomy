# FPV video from the XIAO

English | [日本語](camera.ja.md)

This page is about the camera on the StampFly. To use the XIAO on its own, and for all settings, see [firmware/xiao](../firmware/xiao/README.md).

```mermaid
flowchart LR
    X["XIAO<br/>OV3660, VGA (640×480) JPEG"] -- "Wi-Fi 2.4 GHz, UDP 5104" --> R["Computer<br/>host/tools/record.py"]
    R -- "--forward" --> P["Policy or viewer"]
```

The XIAO sends a JPEG over UDP in 8 KB pieces while the sensor is still reading it out (mode UDPS). It does not wait for the frame to be complete, which keeps the latency short. Nothing is sent twice. The computer drops incomplete frames and hands on only the newest one.

## What we measured

| Item | Value |
|---|---|
| Resolution | **VGA (640×480)**, JPEG (quality setting 8), about 41 fps |
| Latency, from the start of the sensor's readout to a complete frame on the computer | 26.9 to 27.7 ms median, 37 to 39 ms at the 95th percentile |
| Missing frames | 0 to 2 per recording in 26 recordings of flights (11 in one) |
| From power-on to the first frame | 5.0 s |

The XIAO was on a home access point and the computer on a cable. If the computer is on Wi-Fi too, its background scans can interrupt the video.

## Once: save the destination on the XIAO

Taking out the StampFly's battery turns the XIAO off as well. So save the destination and the settings on it, and it starts streaming by itself whenever it gets power.

```sh
.venv/bin/python host/tools/xc.py <XIAO's IP> "set fs=640x480 q=8 xclk=20 pll=30,1,2,0,0,10 agg=8192 dst=<computer's IP> port=5104 mode=udps"
.venv/bin/python host/tools/xc.py <XIAO's IP> save      # stays in NVS. To delete it: unsave
```

You find the XIAO's IP in its serial log at boot (`host/tools/serial_log.py`) or in the broadcast it sends every second (UDP 5009).

## Ask the XIAO about its camera

When no video arrives, read the XIAO's own report first. You do not need a serial cable.

```sh
.venv/bin/python host/tools/xc.py <XIAO's IP> diag
```

```
ok fw=0.7.0 reset=1 temp_c=54.5 sock_renewals=0 cam=up stage=ok err=ESP_OK attempts=2 ok=2 fail=0 stalls=0 sda=1 scl=1 ... ack=0x3c pid=0x3660 ... why="up"
```

| Field | Meaning |
|---|---|
| `cam` | `up` (running), `idle` (paused, nobody is receiving), `down` (could not start, trying again) |
| `stage` | Where the last start stopped. `sccb_bus`: a control line is held low. `sccb_no_ack`: no address answers. `sensor_id`: something answers, but it is not a supported sensor. `sensor_reset`: the ID was read but writing registers failed. `config`, `ok` |
| `sda` `scl` | Level of the camera's control lines (SCCB) just before the start. Healthy idle lines are 1 and 1 |
| `bus_recoveries` | How often SDA was held low and the XIAO tried to free it with 9 pulses on SCL |
| `ack` `pid` | The address that answered and the sensor's ID (0x3c and 0x3660 for the OV3660) |
| `attempts` `ok` `fail` `stalls` | Starts since boot, how they went, and how often a running camera stopped and was started again |
| `temp_c` | The chip's built-in thermometer |
| `sock_renewals` | How often the XIAO opened a new socket because the receiver reported no progress |
| `why` | The likely reason in one line |

The same information is in the broadcast (JSON on UDP 5009). When no frame arrives for 5 seconds, `record.py` shows the reason from it. For `sda=0 scl=0`, see [hardware.md](hardware.md#if-the-camera-does-not-start).

The firmware recovers by itself where it can:

- When the camera does not start, it tries again every second. There is no reset or power line to the camera on the XIAO ESP32-S3 Sense, so it checks the control lines first and tries to free SDA if it is held.
- When video stops for 1 second (UDPS; 8 seconds in the other modes), it starts the camera again.
- The receiver (`record.py`) reports the number of the last frame it got every second. When the XIAO is sending and that number does not move, it opens a new socket. We twice saw a XIAO that sent 41 frames a second of which none arrived. We do not know why, but a new socket fixed it both times.
- When it hears nothing from a receiver for 10 seconds, it stops the camera and puts Wi-Fi into power saving (`cam=idle`). Video starts again about 1 second after a receiver appears. Streaming with nobody listening heated our chip to 91 °C; paused, it stays around 54 °C (both on USB power, indoors, no airflow).

You can try this on the real board by injecting faults: `xc.py <IP> "camtest init_fails"`, `"camtest sda_low"`, `"camtest none"`.

## Receive and watch

```sh
.venv/bin/python host/tools/record.py rec/ --passive               # receive only: frames and their times go into rec/
.venv/bin/python host/tools/record.py rec/ --passive --forward 127.0.0.1:5611   # also hand each frame to another process
.venv/bin/python host/tools/viewer.py --dev <XIAO's IP>           # show it in a window (needs pygame)
```

- `record.py` aligns the XIAO's clock with the computer's by pings, and writes the capture time of every frame in the computer's time.
- Only one process can open the stream's port. Use `--forward` to give the video to another one, such as a policy.

## Power

With the XIAO's USB plugged into a computer while it sat on the StampFly, the camera was not found in 3 of 3 tries. On the StampFly's battery or its USB-C it was found in 3 of 4. Power the XIAO from the StampFly when you use the camera.

## Lens calibration

`calib/xiao_intrinsics.json` (VGA 640×480): fx 367.6, fy 367.5, cx 311.3, cy 247.7, k1 −0.088, k2 0.055, horizontal field of view 82.1°. From 29 images, with a reprojection error of 0.230 px. The simulated camera uses these values.

To calibrate your own, show the checkerboard of `host/tools/checkerboard.py` (9 × 6 inner corners) on a screen, move the XIAO by hand while recording with `record.py --passive`, and run `host/tools/calibrate.py <recording> calib/xiao_intrinsics.json`. If your screen's pixels are not square, give the ratio with `--aspect`.

## Control messages

The XIAO takes one-line text commands on UDP 5000 (`info`, `get`, `set k=v ...`, `defaults`, `save`, `ping`, `reboot` and others). There is no authentication and no encryption, so use it only on a network you trust. Frames have a header of 44 bytes (`firmware/xiao/main/xcam.h` and `host/xcam/proto.py`).
