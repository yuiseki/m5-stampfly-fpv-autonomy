# Mounting and powering the XIAO

English | [日本語](hardware.ja.md)

The XIAO ESP32-S3 Sense runs on 5 V from the StampFly's Grove connector. No signal wires are connected. The XIAO and the StampFly do not talk to each other: the XIAO sends its video straight to the computer over Wi-Fi.

## What you need

- [XIAO ESP32-S3 Sense](https://www.seeedstudio.com/XIAO-ESP32S3-Sense-p-5639.html) with pin headers soldered on
- [Grove to Dupont female cable](https://docs.m5stack.com/en/accessory/cable/Grove_to_Dupont)
- Polyimide tape or other insulating tape

## Wiring

Connect the Dupont side of the cable to the XIAO like this:

| Wire | Goes to |
|---|---|
| Red | 5V on the XIAO ESP32-S3 Sense |
| Black | GND on the XIAO ESP32-S3 Sense |
| Yellow | Nothing |
| White | Nothing |

Leave yellow and white unconnected, and insulate their ends.

Plug the Grove side into the StampFly's black Grove connector, and tidy the cable up with insulating tape.

**Put polyimide tape between the XIAO's base board and the Sense camera board.** We taped the XIAO to the vehicle, the pressure pushed the two boards together, and something in between made a short. The camera then failed to start, or stopped during a flight (see below).

## Photos

![From the camera side](images/hardware/xiao-on-stampfly-camera-side.png)

![At an angle](images/hardware/xiao-on-stampfly-oblique.png)

![From the cable side](images/hardware/xiao-on-stampfly-cable-side.png)

## Notes on power

- Taking out the StampFly's battery also turns the XIAO off. It boots again every time, so save the video destination on the XIAO ([camera.md](camera.md)).
- When the battery runs low, the XIAO can reset in flight (brownout). On our vehicle a battery that showed 4.09 V at rest stayed above 3.71 V in flight and the XIAO kept running. Three flights started from 3.84 to 3.98 V, sagged to 3.50 to 3.57 V, and the XIAO reset at take-off or landing in all three. In the last one the vehicle also sank to 0.26 m. The take-off tools refuse to start below 4.0 V at rest (`--min-start-bat`).
- After a reset the video comes back in about 5 seconds, because the settings are saved. `record.py` notices a reset and says so.
- The camera sits upside down on the XIAO, so the firmware flips the image (`vflip` in `firmware/xiao/main/main.c`).

## If the camera does not start

Ask the XIAO itself first: `xc.py <XIAO's IP> diag` ([camera.md](camera.md#ask-the-xiao-about-its-camera)). Before every flight, check with `record.py` that video arrives.

If it answers `stage=sccb_bus sda=0 scl=0`, both control lines of the camera are held low. **Suspect a short between the two boards first.** What we saw:

- On 2026-12-06 the camera did not come up in 3 of 4 starts on battery. The XIAO and its Wi-Fi worked. Retrying in firmware or rebooting did not help, since the XIAO ESP32-S3 Sense has no reset line to the camera. Plugging the battery in again did.
- On 2026-12-08 the camera stopped twice while running, 25 to 80 seconds after the start.
- Both ended when we insulated the two boards from each other with polyimide tape. After that the camera ran for 3 minutes on battery (15,000 frames, 3 lost, no stops) and started at once every time.

## What it does to the vehicle

The XIAO and its cable add weight and move the centre of mass. Measure yours:

- Our vehicle weighs 46.7 g ready to fly, with the 320 mAh battery (kitchen scale).
- Its centre of mass is 0.4 to 1.0 mm ahead of the centre, worked out from the motor commands of 13 flights ([how to measure it](sim/gate-state.md#measure-the-balance-of-your-vehicle)).
- The moments of inertia have not been measured.

With the upstream settings the height was unstable, so we changed the accelerometer's range and the height loop ([flying.md](flying.md#settings-we-changed-for-the-vehicle-with-the-xiao)).
