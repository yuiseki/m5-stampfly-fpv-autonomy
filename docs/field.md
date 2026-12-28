# Flying anywhere with a Raspberry Pi

English | [日本語](field.ja.md)

A Raspberry Pi provides an access point for the XIAO alone and receives the video. You do not share the home router's 2.4 GHz with other devices, and you can move to another place without changing the XIAO's settings.

The policy can run in two places:

Policy on the Raspberry Pi 5:

```mermaid
flowchart LR
    X1["XIAO"] -- "2.4 GHz" --> P1["Raspberry Pi 5<br/>record.py, fly_policy.py"] -- "USB" --> B1["Bridge"] -- "ESP-NOW" --> S1["StampFly"]
```

Policy on a laptop:

```mermaid
flowchart LR
    X2["XIAO"] -- "2.4 GHz" --> P2["Raspberry Pi<br/>record.py"] -- "LAN or 5 GHz" --> L2["Laptop<br/>fly_policy.py"] -- "USB" --> B2["Bridge"] -- "ESP-NOW" --> S2["StampFly"]
```

We flew with a laptop on 2026-12-26 and with the Raspberry Pi 5 alone since 2026-12-27 ([flight log](sim/flight-log.md)). On the Pi 5 one image takes about 29 ms from arrival to command.

Our set-up is a Raspberry Pi 5 (built-in Wi-Fi for the home network, a USB Wi-Fi adapter as the access point), an M5Stamp-S3Bat as the bridge, and for the second variant a MacBook (Apple M4 Max). Away from home the Wi-Fi between the Pi and the laptop was slow (334 ms on average), so we connected them with a LAN cable (0.6 ms).

## Preparation

1. Write `XCAM_OWN_AP_SSID` and `XCAM_OWN_AP_PASS` into `firmware/xiao/main/secrets.h`, then build and flash the XIAO (fw 0.8.0 or later). At boot the XIAO looks for its own access point first and falls back to `XCAM_WIFI_SSID`. On its own access point it sends the video to the access point itself, whatever `dst` is saved.
2. On the Raspberry Pi, create an access point with that name and password in NetworkManager.
   ```sh
   sudo nmcli con add type wifi ifname wlan1 con-name stampfly-ap autoconnect no ssid <name> mode ap \
     802-11-wireless.band bg 802-11-wireless.channel 6 ipv4.method shared ipv4.addresses 10.42.1.1/24 \
     ipv6.method disabled wifi-sec.key-mgmt wpa-psk wifi-sec.proto rsn wifi-sec.psk <password>
   ```
3. Clone this repository on the Raspberry Pi and create `.venv` (host/requirements.txt). On the computer that runs the policy, also create `sim/.venv` ([sim/setup.md](sim/setup.md)).

## On the day

With everything on the Raspberry Pi:

1. Run `scripts/field_pi.sh up 127.0.0.1`. It starts the access point, records, and forwards the video to the policy.
2. Put the battery into the vehicle.
3. Run `fly_policy.py` ([how to fly](sim/gate-state.md#fly)).
4. When you are done, run `scripts/field_pi.sh down`.

With a laptop:

1. On a MacBook, run `sudo ifconfig awdl0 down` first. It keeps the Wi-Fi from visiting other channels for AirDrop. On ours the longest round trip to the router fell from 87 ms to 6 ms. A reboot undoes it.
2. On the Raspberry Pi, run `scripts/field_pi.sh up <laptop's address>`, then put the battery into the vehicle.
3. On the laptop, use `fly_policy.py --frames 0.0.0.0:5611 --frames-clock arrival ...`. The offset between the two clocks is taken from the frames that arrived fastest.
4. When you are done, run `scripts/field_pi.sh down` on the Raspberry Pi.

Recordings stay on the Raspberry Pi in `~/stampfly_recordings/`.

## Measured with a laptop (2026-12-25, vehicle on the floor, streaming)

| Item | Value |
|---|---|
| Video | 41 fps. In 25 s no broken frames, 3 missing, longest gap 169 ms |
| Extra delay from the Raspberry Pi to the laptop | 1 to 2 ms median, 5 to 58 ms at the 95th percentile (5 GHz Wi-Fi, different every time) |
| ESP-NOW round trip | 7 to 12 ms median, 17 to 35 ms at the 95th percentile (3.5 ms and 7 to 13 ms without video) |
| After the access point was gone for 3, 20 and 40 s | Connected again 4 to 6 s after it came back |

When an access point it was connected to disappears, the XIAO keeps calling it for 60 seconds and then tries its other network too.

## Watch it on the Raspberry Pi's screen

With the bridge plugged into the Raspberry Pi, its screen can show the video and the telemetry. No desktop is needed: it draws straight to the framebuffer (`/dev/fb0`). Our screen is 720×480.

```sh
scripts/field_pi.sh watch               # access point and video, no recording
scripts/field_pi.sh dashboard           # show it (dashboard off to stop)
```

You can turn the vehicle on and off at any time. To record as well, use `up 127.0.0.1` instead of `watch`.

The video gets a horizon line from the vehicle's attitude. On the right are state, battery, height and link rates, and below them the four motors and the last 30 seconds of height and yaw force (the difference between the diagonal motor pairs). It only watches, and sends nothing but the signal that keeps the connection. It uses the bridge, so stop it before you fly from the same Raspberry Pi. At 30 updates a second it takes about half of one core on a Raspberry Pi 5.

After 5 minutes without telemetry and video a bouncing logo appears as a screen saver. A touch, telemetry or video ends it. Change the time with `dashboard.py --saver <seconds>` (0 turns it off). The logo is a PNG with an alpha channel, `~/images/dvd-logo.png` or the one given with `--logo`. There is none in this repository, and without one the word "StampFly" bounces.

If services that use Bluetooth or Wi-Fi get in the way, list them in `FIELD_PAUSE` in `local.env`. `up` stops them and `down` starts them again.

## Keep USB 3.0 drives away from the bridge

On our Raspberry Pi 5, an SSD on USB 3.0 stopped the ESP-NOW bridge in the same Pi from sending. We asked for 147 transmissions in 3 seconds and counted how many went out (2026-12-27, vehicle on the floor some way off, SSD not mounted).

| SSD connected with | Sent (switched back and forth, twice each) |
|---|---|
| USB 3.0 | 3, 0, 1, 2 |
| USB 2.0 | 187, 187, 183, 182 |

Reception and the XIAO's video look normal, so the telemetry rate does not reveal it. On some days it does not happen, and we do not know why. Unplug the SSD, or turn the USB 3 port off, and it reconnects as USB 2. With the port in `FIELD_USB3_OFF` in `local.env`, `field_pi.sh up` and `watch` turn it off and `down` turns it on again (nothing happens while the drive is mounted).

## Lower the XIAO's transmit power

The XIAO streams right next to the StampFly, and at full power it disturbs the StampFly's ESP-NOW. We changed only the power, twice each way (2026-12-26, vehicle on the floor).

| XIAO's power | Telemetry from the vehicle | Longest gap | Video |
|---|---|---|---|
| 20 dBm (default) | 31 and 32 per s | 203 and 149 ms | 41 fps |
| 8 dBm | 50 and 50 per s | 94 and 71 ms | 41 fps |

```sh
.venv/bin/python host/tools/xc.py <XIAO's address> set txpwr=8
.venv/bin/python host/tools/xc.py <XIAO's address> save        # keep it after power-off
```

The access point's channel makes a difference too, depending on the place. In one room hardly any video arrived from the vehicle on the floor on channel 6, and 41 fps on channel 5. We do not know why. To change it: `nmcli con mod stampfly-ap 802-11-wireless.channel 5`. For the channel of the command link, see [flying.md](flying.md#the-radio-channel).

## Flashing in the field

Building needs ESP-IDF, but flashing only needs esptool. Send the builds over, plug the XIAO, the StampFly or the bridge into the Raspberry Pi, and flash it there. The target is chosen by MAC, so it will not write to the wrong board.

```sh
scripts/build.sh xiao && scripts/send_builds.sh <ssh host> xiao        # on the computer with ESP-IDF
ESPTOOL=<path to esptool> scripts/flash.sh xiao                        # on the Raspberry Pi (vehicle and bridge likewise)
```

On a MacBook, give the port: `PORT=/dev/cu.usbmodem… scripts/flash.sh bridge`.
