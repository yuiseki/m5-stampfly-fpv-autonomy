# Dashboard: live FPV and telemetry on a small screen

English | [日本語](README.ja.md)

The camera's view and the state of the drone, live on a small display of a Raspberry Pi. Python draws straight to the screen, without a desktop or a browser, 30 times a second.

<img src="images/stampfly-in-hand.webp" width="720" alt="A StampFly is turned by hand in front of a Raspberry Pi. The small screen shows the live view of its camera, a horizon line that follows, and the telemetry">

The StampFly in the hand sends its video, VGA (640×480) at 41 fps, over Wi-Fi and its telemetry, 50 times a second, over ESP-NOW. The bridge board at the upper left plugs into the Raspberry Pi 5 with the display.

## What it shows

![The dashboard: the camera's view with a horizon line at the upper left, state, battery, height and links on the right, motors and two charts below](images/screenshot.png)

(The numbers in this picture are the record of a real flight. The view is a video from the simulator. It runs at 12 fps, so the dashboard warns in red.)

| Part | What you see |
|---|---|
| Camera | The live view with a horizon line from the drone's own attitude. If the line and the picture do not move together, something is wrong with one of them |
| State | Flying or not, the flight mode, battery, height, speed, attitude |
| Battery | Green, orange below 3.75 V (too weak to start a flight), red below 3.4 V (land now). On USB power it says USB |
| Links | Telemetry and video per second and the signal strength, red when too low. When a link is lost for a second, it says so instead of showing old values |
| Motors | All four as seen from above, nose up. Orange above 92 %, red at the limit |
| Charts | The last 30 seconds of height and of yaw effort (the difference between the diagonal motor pairs). A pair near its limit has no strength left to keep the drone steady |

After 5 minutes without news, a word bounces round the screen. A touch, telemetry or video ends that.

It only watches. The drone gets nothing from it but the signal that keeps the link alive.

## Try it without a drone

This works on any computer with Python. It invents a flight, plays a video from the simulator, and writes a picture after 5 seconds:

```sh
git clone https://github.com/yuiseki/m5-stampfly-fpv-autonomy.git
cd m5-stampfly-fpv-autonomy
python3 -m venv .venv
.venv/bin/pip install -r host/requirements.txt
.venv/bin/python -m dashboard --demo --png shot.png --seconds 5
```

On a Raspberry Pi with a display, leave out `--png` and `--seconds` and it appears on the screen. Ctrl-C ends it.

```sh
.venv/bin/python -m dashboard --demo
```

## With the drone

```mermaid
flowchart LR
    subgraph drone["Drone"]
        X["XIAO ESP32-S3 Sense"]
        S["StampFly"]
    end
    B["Bridge<br/>ESP32-S3"]
    subgraph pi["Raspberry Pi"]
        R["relay.py"] -- "UDP 5611" --> D["dashboard"]
        D --> F["/dev/fb0"]
    end
    X -- "Wi-Fi: VGA (640×480), 41 fps" --> R
    S -- "ESP-NOW: telemetry, 50/s" --> B -- "USB" --> D
```

You need the drone and the bridge from [docs/setup.md](../docs/setup.md), and the Raspberry Pi as an access point from [docs/field.md](../docs/field.md#preparation). Then:

```sh
scripts/field_pi.sh watch               # access point and video
scripts/field_pi.sh dashboard           # on the screen (dashboard off to stop)
```

You can turn the drone on and off and plug the bridge in and out at any time.

Without that script, run these two. The first receives the video and hands it on:

```sh
.venv/bin/python host/tools/relay.py 127.0.0.1:5611
.venv/bin/python -m dashboard
```

Only one program at a time can use the bridge. Before you fly from the same Raspberry Pi, stop the dashboard or show it beside the flight tool (`scripts/field_pi.sh dashboard beside`, [docs/field.md](../docs/field.md)): the flight tool then has the bridge and passes the telemetry on. We have not flown with it shown yet.

Only have the [camera](../firmware/xiao/README.md)? The dashboard shows its video too, with "NO TELEMETRY" beside it.

## Bill of materials

This is the deck in the video. It runs on batteries, so the whole set-up fits in one hand.

| Part | Notes |
|---|---|
| Raspberry Pi 5, 4 GB or 8 GB | Ours has 4 GB. That is enough for the dashboard and for [flying a policy](../docs/field.md) |
| [OSOYOO 3.5 inch HDMI touch screen, 480×320, resistive](https://osoyoo.store/ja-jp/products/osoyoo-hdmi-3-5-inch-for-raspberry-pi-2-3-4-5) | Sits on the GPIO header and comes with the HDMI adapter. [Manufacturer's guide](https://osoyoo.com/2024/02/01/how-to-use-osoyoo-3-5hdmi-resistive-touchscreen-with-bookworm%ef%bc%86trixieversion-2025-10-01-and-earlier/) (for the desktop; without one, see below) |
| [Geekworm X1200 UPS HAT for the Raspberry Pi 5](https://geekworm.com/products/x1200) | 5.1 V, 5 A. Mounts under the Raspberry Pi and leaves the header free for the display. [Wiki](https://wiki.geekworm.com/X1200) |
| 2 × 18650 cells | Not included with the X1200. Use unprotected flat-top cells and read the [safety notes](https://wiki.geekworm.com/X1200) first |
| microSD card | With Raspberry Pi OS |
| USB Wi-Fi adapter that can be an access point | For the camera's own network. Ours has a Realtek RTL8821AU chip. The built-in Wi-Fi stays free for your home network |
| Bridge: an ESP32-S3 board with native USB | We use an M5Stamp-S3Bat. See [docs/setup.md](../docs/setup.md) |

The drone is listed in the [main README](../README.md#what-you-need). To look at the dashboard on a desk you need neither the UPS nor the cells: any power supply for the Raspberry Pi 5 will do.

## Setting up the display

The panel has 480×320 pixels. The Raspberry Pi sends 720×480 over HDMI, and the display scales that down. The dashboard always draws 720×480.

You need no desktop and no driver from the manufacturer. This is all our Raspberry Pi has (Raspberry Pi OS based on Debian 13):

1. In `/boot/firmware/config.txt`, for the touch panel:

   ```
   dtparam=spi=on
   dtoverlay=ads7846,cs=1,penirq=25,penirq_pull=2,speed=50000,keep_vref_on=0,swapxy=0,pmax=255,xohms=150,xmin=200,xmax=3900,ymin=200,ymax=3900
   ```

2. At the end of the one line in `/boot/firmware/cmdline.txt`, for the resolution:

   ```
   video=HDMI-A-1:720x480@60
   ```

3. Your user has to be in the groups `video` (screen), `tty` (hides the text cursor), `input` (touch) and `dialout` (bridge). Then restart.

   ```sh
   sudo usermod -aG video,tty,input,dialout $USER
   ```

Other displays work too if they show up as `/dev/fb0` with 16 or 32 bits per pixel. The picture is scaled to fit, so a ratio of 3:2 looks best.

- Run the dashboard from the text console or over SSH. A running desktop draws on the same screen.
- At 30 pictures a second it takes about half of one core of a Raspberry Pi 5.

## Options

| Option | Meaning |
|---|---|
| `--demo` | An invented flight and a video from the simulator, no hardware needed |
| `--replay FILE` | A recorded flight (`flights/*.csv`) in place of the drone |
| `--view FILE` | A video file in place of the camera |
| `--png FILE --seconds N` | Write one picture after N seconds, no screen needed |
| `--port`, `--frames` | The bridge's serial port, and where the video arrives. Both have working defaults |
| `--telem` | Leave the bridge alone and show the telemetry a flight tool passes on (`fly_policy.py --telem-to`) |
| `--fps` | Pictures per second (30) |
| `--fb` | The framebuffer (`/dev/fb0`) |
| `--saver N` | Seconds without news until the screen saver (300), 0 for never |
| `--logo FILE` | A PNG with transparency for the screen saver, instead of the word |

## Files

| File | What is in it |
|---|---|
| `__main__.py` | Options and the drawing loop |
| `model.py` | What is known right now, shared between the receiving threads and the drawing loop |
| `inputs.py` | The bridge, the video, the touchscreen, replay and demo |
| `draw.py`, `layout.py` | The picture, its sizes and colours. **Start here to change how it looks** |
| `screen.py` | The Linux framebuffer |
| `screensaver.py` | The bouncing word |
| `tests/` | `.venv/bin/python -m pytest dashboard/tests` |

To show the same data for another drone, write a function in `inputs.py` that calls `model.on_telem()` with the fields that `demo()` sets, and `model.on_jpeg()` with each image.
