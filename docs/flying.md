# Flying over ESP-NOW

English | [日本語](flying.ja.md)

```mermaid
flowchart LR
    PC["Computer<br/>host/sfa"] <-- "USB serial" --> B["Bridge<br/>firmware/bridge"] <-- "ESP-NOW" --> SF["StampFly<br/>Ecosystem + firmware/app"]
```

Through the bridge the computer receives the StampFly's telemetry (50 Hz) and sends commands. There are four kinds:

| Command | What the computer decides | What the vehicle does by itself |
|---|---|---|
| ACTION | Take off, land, hover, emergency stop | Everything else |
| VEL | Velocity forward, right and up [m/s], yaw rate | Attitude, height, and velocity from optical flow |
| GUIDE | Tilt, yaw and climb rate | Holds the climb rate and the attitude (ALT_HOLD). The policies that fly through the gate use this |
| STICK | Angle-mode sticks: throttle, roll, pitch, yaw, as from a transmitter | Attitude only. The computer has to keep height and position |

## Safety rules

- Fly only when the pilot has checked and approved that one flight. The take-off tools do nothing without `--i-have-approval`.
- Unplug the StampFly's USB cable before flying.
- When no message arrives for 0.3 s the vehicle hovers where it is, and after 2 s it lands. The motors stop only on an emergency command, a crash or a flip, because stopping them in the air drops the vehicle.
- With velocity commands the ceiling is 1.2 m. There, climb commands become 0.
- With sticks or guidance the vehicle goes back to position hold by itself when its estimated height is above 1.6 m (up to 5 m not as long as the downward range has been under 1.3 m within the last second), or below 0.2 m for 1.5 s, when its estimated horizontal speed exceeds 2 m/s, or when no such message arrives for 0.1 s.
- `fly_hover.py` lands when the range to the floor leaves its limits, when the estimated position moves too far, or when the battery gets low. Ctrl-C lands, a second Ctrl-C is an emergency stop.

These safeguards rely on the vehicle's own estimate. They did not help when that estimate was wrong ([flight log](sim/flight-log.md#flight-2)).

## Look at the state

```sh
B=/dev/serial/by-id/usb-Espressif_USB_JTAG_serial_debug_unit_<bridge's MAC>-if00
.venv/bin/python host/tools/sfa.py --port $B status    # the bridge, and one line of telemetry
.venv/bin/python host/tools/sfa.py --port $B watch     # telemetry at 5 Hz
.venv/bin/python host/tools/sfa.py --port $B ping -n 200
.venv/bin/python host/tools/sfa.py --port $B loss -s 60
.venv/bin/python host/tools/sfa.py --port $B benchlink --props-off --duty 30 60 -s 20   # radio with the motors running. Take the propellers off
```

The bridge searches channels 1 to 13 and stays on the one where it hears the vehicle best. The vehicle, too, stays with the first bridge that talks to it. This takes over ESP-NOW reception, so the original transmitter cannot be used at the same time.

## Fly

```sh
.venv/bin/python host/tools/fly_hover.py --port $B --dry-run                     # checks and countdown only
.venv/bin/python host/tools/fly_hover.py --port $B --hold 10 --i-have-approval   # take off, hover for 10 s, land
.venv/bin/python host/tools/fly_hover.py --port $B --scenario uturn --distance 0.5 --i-have-approval
.venv/bin/python host/tools/fly_hover.py --port $B --scenario path --plan plan.json --i-have-approval
```

- `uturn`: goes forward by `--distance`, turns 180° clockwise and comes back.
- `path`: flies the legs of a JSON file such as `{"legs": [{"go": 0.9}, {"turn": 88}, {"down": 0.2}], "end_hold": 3}` in order.
- `guide`: holds position and height with GUIDE messages. Try this before you let a policy fly.
- `stick`: holds position with STICK messages for `--stick-s` seconds.
- All telemetry goes into `flights/<time>-hover.csv` (ignored by Git).

From your own program, use `Link` in `host/sfa/link.py`. It repeats whatever you set with `set_velocity()` or `set_sticks()` at 50 Hz, and sends a PING at 10 Hz when there is nothing else to send. If your process dies, the vehicle hovers and lands as described above.

To fly a learned policy, see [sim/gate-state.md](sim/gate-state.md#fly).

## Stick mode

```sh
.venv/bin/python host/tools/fly_hover.py --port $B --scenario stick --stick-s 2 --i-have-approval
.venv/bin/python host/tools/fly_hover.py --port $B --scenario stick --stick-s 3.5 --stick-move 0.3 --i-have-approval   # after 1 s, move the target 0.3 m forward
.venv/bin/python host/tools/fly_hover.py --port $B --scenario stick --stick-s 6 --stick-move 0.3 --stick-return 2.5 --i-have-approval   # and 2.5 s later back again
```

The vehicle takes off and hovers in position hold. Then for `--stick-s` seconds the computer holds it in place with sticks (`StickHold` in `host/sfa/sticks.py`, working on the position and velocity in the telemetry), and after a hover command it lands. It is the smallest example of stick mode.

- On a STICK message while FLYING, the vehicle switches the stock controller to STABILIZE and puts the sticks where a transmitter's would go (`sf::command_setpoint`). For the first 60 ms the sticks have no effect yet.
- Directions are those of the stock firmware. Throttle is 0 to 1 and is thrust itself (1 = 0.672 N). Roll +1 tilts 30° to the right. Pitch +1 is 30° nose up, so it flies backwards. Yaw +1 turns clockwise at 5 rad/s. Roll, pitch and yaw have a dead zone of 0.05.
- It returns to position hold when no STICK arrives for 0.1 s, on a hover, land, emergency or velocity message, or at the height and speed limits above. After such a limit it ignores sticks until it gets a hover command (0x80 in the telemetry's flags).
- Back in position hold it does not stop at once. In the simulated firmware (SILS), vehicles that passed the gate at 1.1 to 1.7 m/s went on for another 0.3 to 1.8 m, and at about 3 m/s for 1.6 to 2.2 m ([results](sim/sils.md)). The limit of 2 m/s is there to keep that distance within a room.

On our vehicle with a full battery, 2 seconds of sticks kept the range to the floor between 0.50 and 0.58 m (standard deviation 0.026 m), moved the estimated position by less than 0.07 m and tilted less than 2°. The hover throttle was 0.667.

## Settings we changed for the vehicle with the XIAO

Change parameters over USB on the vehicle's console with `host/tools/param_cli.py`.

| Setting | Value | Why |
|---|---|---|
| Accelerometer range | ±16 g (default of `scripts/build.sh vehicle`) | At ±8 g vibration shifted the mean vertical acceleration and the vehicle sank while hovering |
| `altitude.vel.kp` | 0.24 (upstream 0.12) | The height's standard deviation fell from 0.11 m to 0.02 m |
| `eskf.gate.tof_innov` | 0.7 (upstream 0.5) | Helps the estimated height to return to the floor after a 0.44 m stand. With 0.2 it did not, and the vehicle rose to about 1 m |

```sh
.venv/bin/python host/tools/param_cli.py <vehicle's serial port> "" "param set altitude.vel.kp 0.24" "param save"
```

## The radio channel

One room we flew in had a strong Wi-Fi network (−50 dBm) on channel 1, whose router reported 42 to 93 % utilisation. We left everything in place and changed only the channel, 1, 13, 1, 13, for 100 seconds each (2026-12-27, `host/tools/link_probe.py`, 50 pings a second, vehicle on USB power).

| Channel | Answered | Telemetry | Longest gap | Way back: median / 95 % / longest |
|---|---|---|---|---|
| 1 | 86.9 % | 43.9 per s | 265 ms | 33 / 485 / 885 ms |
| 13 | 100 % | 50.0 per s | 41 ms | 3 / 9 / 24 ms |
| 1 | 98.6 % | 49.6 per s | 148 ms | 16 / 170 / 490 ms |
| 13 | 100 % | 50.0 per s | 43 ms | 5 / 10 / 22 ms |

The radio reported no failed transmissions in any run, and the signal strength was the same (−33 to −35 dBm). Only the round-trip time shows the problem. Where you want to fly, look for a free channel with `sudo iw dev <Wi-Fi> scan` (`channel utilisation`), and put the vehicle and the bridge on it. Check first that your country allows the channel: 12 to 14 are restricted in some.

```sh
.venv/bin/python host/tools/param_cli.py <vehicle's serial port> "" "param set wifi.channel 13" "param save"     # vehicle, after a restart
SFA_CHANNEL=13 scripts/build.sh bridge && scripts/flash.sh bridge                                                 # bridge
.venv/bin/python host/tools/link_probe.py --port <bridge's serial port> --seconds 60                              # check
```

## Known limits

- Optical flow underestimates the distance flown forward. In our U-turn the vehicle estimated 0.5 m and had flown up to 0.84 m, measured from outside.
- The vehicle's yaw is not an absolute heading, because the upstream estimator does not use the magnetometer.

## Messages

Every message starts with 4 bytes, `'S' 'A' version type`, and ends with a CRC-16/CCITT-FALSE. The definitions are in `protocol/sfa_link.h`, and the tests of the vehicle, the bridge and the computer all use that header.

From the computer to the vehicle there are VEL, STICK, GUIDE, ACTION, PING, TEXT (a text command) and BENCH (a motor test on the ground). Telemetry is 164 bytes: estimated position, velocity, attitude, rates, acceleration, range, motor outputs, battery, state, the number and age of the last command, signal strength, internals of the controllers, and summaries of the raw flow and acceleration.

The bridge checks the length of every type. If you add a type or change the telemetry, flash both the vehicle and the bridge.
