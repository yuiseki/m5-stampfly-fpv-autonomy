# XIAO ESP32-S3 Sense as a digital FPV camera

English | [日本語](README.ja.md)

This firmware turns a [Seeed Studio XIAO ESP32-S3 Sense](https://www.seeedstudio.com/XIAO-ESP32S3-Sense-p-5639.html) into a small Wi-Fi camera with low latency: **VGA (640×480) at about 41 fps, with a complete frame on the computer about 27 ms after the sensor starts to read it out.** No other camera hardware is needed.

We built it for a [47 g drone that flies through a gate by itself](../../README.md), but it works on its own. You need the board, an access point and a computer. You do not need a drone or the rest of this repository.

```mermaid
flowchart LR
    X["XIAO ESP32-S3 Sense<br/>this firmware"] -- "UDP 5104<br/>JPEG in pieces" --> C["Computer<br/>examples/view.py"]
    C -- "UDP 5000<br/>settings, 'rx' every second" --> X
```

## Performance

All of this was measured at VGA (640×480), on our board with an OV3660 sensor. The XIAO was on an ordinary home access point and the computer on a cable.

| Item | Value |
|---|---|
| **Resolution** | **VGA (640×480)**, colour, JPEG (quality setting 8) |
| Frame rate at VGA (640×480) | About 41 fps |
| Latency at VGA (640×480), start of the sensor's readout to complete JPEG on the computer | 26.9 to 27.7 ms median, 37 to 39 ms at the 95th percentile |
| Missing frames | 0 to 2 per recording in 26 recordings of flights (11 in one) |
| Size of a VGA (640×480) frame | About 21 kB, so about 7 Mbit/s |
| Power-on to first frame | 5.0 s |

What we have not measured: other resolutions, the latency from light to screen, which adds exposure, decoding and your display, and the range. For us the access point was always in the same room.

- **The access point decides a lot.** On a busy home network, 42 % of the frames were broken. On an access point used by nothing else, none were. A Raspberry Pi with a USB Wi-Fi adapter can be one ([how](../../docs/field.md#preparation)).
- **It gets hot.** Our chip reached 91 °C streaming on USB power without airflow. Give it some air or a heat sink.
- **There is no security.** Video and commands are neither encrypted nor authenticated. Use it only on a network you trust.
- **Lost frames are lost.** Nothing is sent twice. For FPV the next frame is worth more than the last one.
- **Other sensors.** We have only used the OV3660. The drivers for the OV2640 and OV5640 are compiled in, but we have not tried them. The `pll=` setting below is for the OV3660, so leave it out on others.

## Why it is fast

- **Send while reading out.** Usually the driver waits for the whole JPEG, which costs a full frame time. The mode `udps` sends the first pieces while the sensor is still reading the frame out. The camera driver needed a small hook for that ([changes to esp32-camera](components/esp32-camera/VENDORED.md)).
- **A faster sensor clock.** `pll=30,1,2,0,0,10` overrides the OV3660's clock settings in the driver.
- **No queues.** If the network is late, old frames are dropped, not saved up.
- **No Wi-Fi power saving** while somebody is watching.

## Try it

You need:

- [XIAO ESP32-S3 Sense](https://www.seeedstudio.com/XIAO-ESP32S3-Sense-p-5639.html) with its Wi-Fi antenna connected
- A 2.4 GHz access point, and a computer on the same network, best by cable
- [ESP-IDF v5.5](https://docs.espressif.com/projects/esp-idf/en/v5.5.2/esp32s3/get-started/index.html) (we use v5.5.2)

1. Get the code and write down your Wi-Fi. `secrets.h` is ignored by Git.

   ```sh
   git clone https://github.com/yuiseki/m5-stampfly-fpv-autonomy.git
   cd m5-stampfly-fpv-autonomy/firmware/xiao
   cp main/secrets.h.example main/secrets.h      # set XCAM_WIFI_SSID and XCAM_WIFI_PASS (WPA2)
   ```

2. Set your country. `main/main.c` has `esp_wifi_set_country_code("JP", false)`, which allows channels 1 to 13. Change `JP` to where you are.

3. Build and flash over USB, and watch the log for the address (`XCAM_IP`). Leave the log with Ctrl-].

   ```sh
   . ~/esp/esp-idf-v5.5.2/export.sh
   idf.py build
   idf.py -p /dev/ttyACM0 flash monitor
   ```

4. Watch. [`examples/view.py`](examples/view.py) is a single file, so you can copy it anywhere.

   ```sh
   pip install opencv-python
   python examples/view.py                       # finds the XIAO by itself
   python examples/view.py 192.168.1.23          # or give its address
   ```

If the picture is upside down, send `set vflip=0`. The firmware flips the image by default because the camera sits upside down on our drone. Commands are single UDP packets with text:

```sh
echo -n "set vflip=0" | nc -u -w1 192.168.1.23 5000
```

## Start streaming at power-on

Save the settings on the board, and it streams to a fixed address as soon as it has power. This is how we fly.

```sh
python3 ../../host/tools/xc.py <XIAO's address> "set fs=640x480 q=8 xclk=20 pll=30,1,2,0,0,10 agg=8192 dst=<computer's address> port=5104 mode=udps"
python3 ../../host/tools/xc.py <XIAO's address> save        # unsave to undo
```

`xc.py` sends a command and prints the answer (`pip install numpy` for it). Give the computer a fixed address.

You can also set a second network, `XCAM_OWN_AP_SSID` and `XCAM_OWN_AP_PASS` in `secrets.h`. The XIAO looks for that one first and then sends the video to the access point itself, whatever `dst` says. With a Raspberry Pi as the access point you can take the camera anywhere without changing a setting.

## Settings

`set` takes any number of these, separated by spaces. `get` shows them all.

| Setting | Meaning |
|---|---|
| `mode` | `udps` for the lowest latency, `stop`. Others below |
| `dst`, `port` | Where the video goes. `dst=ctrl` is whoever sent the last command |
| `fs` | Size: `320x240`, `640x360`, `640x480`, `800x600`, `1280x720` and more. We have only measured VGA (`640x480`). Larger is slower |
| `q` | JPEG quality from 0 to 63, lower is better and larger |
| `vflip`, `hmirror` | Flip or mirror the image (0 or 1) |
| `aec`, `aec_value`, `agc`, `gain` | Automatic exposure and gain on or off (1 or 0), and fixed values |
| `txpwr` | Transmit power in dBm, 2 to 21. Lower it if another radio sits right beside the XIAO |
| `agg` | `udps`: collect this many bytes before sending. 0 sends every 1 KB |
| `fps_limit` | Upper limit of the frame rate, 0 for none. Not used by `udps` |

Other commands: `info`, `diag` (why is there no picture?), `save`, `unsave`, `defaults`, `reboot`.

## Writing your own receiver

[`examples/view.py`](examples/view.py) shows everything in about 100 lines. In short:

1. Send `set ... dst=ctrl port=5104 mode=udps` to UDP port 5000.
2. Every packet on port 5104 has a header of 44 bytes, little endian (`xc_hdr_t` in [`main/xcam.h`](main/xcam.h)), and then a piece of the JPEG. Put it at `chunk_off`. Only the last piece carries `chunk_cnt` and `frame_size`. The frame is complete when you have that many pieces.
3. Send `rx <number of the last complete frame>` to port 5000 once a second. **When the XIAO hears nothing for 10 seconds it turns the camera off to stay cool**, and starts again about a second after the next word. If it keeps sending and your number does not move, it opens a new socket, which twice cured a stream that had silently stopped arriving.

`t_vsync_us` in the header is the XIAO's clock at the start of the readout. To measure latency, compare the clocks with `ping <any number>`: the answer has the XIAO's times of receiving and answering in microseconds.

The XIAO also broadcasts its state as JSON on UDP port 5009 every second: address, camera, frame counters, temperature, signal strength.

## Other ways to send

`udps` is the one we use. The others were for comparison, and are there if you need them:

| `mode` | What it is |
|---|---|
| `http` | MJPEG on port 80, for a browser: `http://<XIAO's address>/` |
| `rtp` | RTP/JPEG (RFC 2435) |
| `tcp` | The same header, then the JPEG, on TCP port 5002 |
| `udpc`, `udp1` | The complete frame, in pieces or in one datagram |

They all rest after 10 seconds of silence on port 5000, and a browser does not send anything there. Keep the camera awake with, for example:

```sh
while true; do echo -n "get" | nc -u -w1 <XIAO's address> 5000 >/dev/null; sleep 4; done
```

## When there is no picture

- Ask it: `echo -n "diag" | nc -u -w1 <XIAO's address> 5000`. The fields are explained in [docs/camera.md](../../docs/camera.md#ask-the-xiao-about-its-camera).
- `sda=0 scl=0`: a control line of the camera is held low. On our board the base board and the camera board had been pressed together and made a short. Polyimide tape between them solved it.
- No answer at all: check the serial log. The access point has to offer WPA2 on 2.4 GHz.
- An answer but no video: a firewall on the computer may block UDP port 5104.
- It stops after a while: something has to send `rx` or any other command at least every 10 seconds.
- It restarts when something else draws current: the supply sags. The log and `diag` show reset reason 9 (brownout).

## On a drone

How we mount it on an M5 StampFly and power it from there: [docs/hardware.md](../../docs/hardware.md). Recording with capture times, handing frames to another program, and the lens calibration: [docs/camera.md](../../docs/camera.md).

## License

Apache-2.0. [`components/esp32-camera`](components/esp32-camera) is Espressif's driver (Apache-2.0) with the changes listed in [VENDORED.md](components/esp32-camera/VENDORED.md). The idea of sending while reading out comes from [hx-esp32-cam-fpv](https://github.com/RomanLut/hx-esp32-cam-fpv) (MIT), a complete FPV system with its own radio link that is worth a look if you need range.
