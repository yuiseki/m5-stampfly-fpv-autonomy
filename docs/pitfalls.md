# Pitfalls that only the real vehicle showed

English | [日本語](pitfalls.ja.md)

Read this before every flight, and before you change anything that flies. Each entry cost us a flight or more. A charged battery gives about one try, and every try wears battery, propellers and gate. What a recording or a test on the desk can tell must not be asked of a flight.

The [flight log](sim/flight-log.md) tells what happened when. [sim2real-gaps.md](sim/sim2real-gaps.md) lists what the simulator gets wrong.

## Before a flight

1. **Test the path that will fly.** The flight tool has separate paths for policies with sticks and with guidance, for one gate and for two. A change, and above all a removal, counts only when it is in the path of today's command line. Read the path from take-off to landing once with today's options in hand.
2. **Check that the simulator runs what you built.** `sim/sils_app/build.sh` has to run after every change under `firmware/`. Compare the time stamp of `build/sils-app/emu_vehicle` with your change. Set `SILS_EXE` for a build elsewhere.
3. **Play back the real recordings.** Feed the last flights, the failed ones first, through the changed code: corners, filter, limits. This found more than any number of simulated flights. Repeat it with the pictures taken at slightly different times: one fault came up in 14 of 360 such runs and ended the first real flight.
4. **Ask of every rule that ends a flight: what if the vehicle's own height is a metre wrong, and the range is missing for 0.4 s?** Both happen in ordinary laps. `sim/scripts/replay_limits.py --worse` asks it of every real flight you have logged. Its first run found three more such rules.
5. **Change one thing per flight**, and say before the flight which one.
6. **No laps on a weak battery.** Its voltage before take-off does not tell, its fall in the hover does. Of 26 flights, 8 of 12 on batteries that fell by over 360 mV ended in a crash or a spin, 0 of 14 on the others ([all flights compared](sim/all-flights.md)). Mark the batteries. **Fly with a full battery.** The vehicle with the camera hovers at 80 to 84 % motor duty. A battery that has hovered once is not enough for laps.
7. **Load everything first**, then put the battery in. The links may take 10 to 30 s to settle, and the flight tool watches them.
8. **Battery first, then the place.** The pilot puts the battery in with the vehicle in the hand, and then sets it down at the take-off mark, facing the gate. Never ask for it the other way round: a vehicle without a battery has no business at the mark, and plugging one in there moves it.
9. **Only then ask for the approval.** All of the above comes first, the links too: the tool checks links and battery from the moment the battery is in. The pilot puts the battery in, sets the vehicle down, steps away and gives the approval: one message, no questions in between. The tool then takes off at once, or refuses at once. Whoever has said "take off" is standing by a vehicle that may start at any moment. One that starts half a minute later is more dangerous than one that does not start: a word that comes while the links are bad is refused and not kept.

## What went wrong, and why

### Heights

| What we saw | Cause | Now |
|---|---|---|
| The sticks were taken away in the middle of a lap, 1.1 m up | The vehicle thought it was 1.7 m up, and one reading of the range was missing | `link_core`: a range below 1.3 m in the last second counts more than the vehicle's own height |
| The same again at "2.4 m", 0.85 m up | The exception ended at 2.4 m. Behind a gate the range had failed for 0.6 s, and the vehicle's height went up by 0.9 m within 1 s and never came back | The exception goes up to 5 m |
| The flight tool landed it, 1.04 m up, as "too low" | The vehicle thought it was on the floor, and one stray range of 7 cm came in | `Limits`: not too low while the corners of the last 1.5 s say otherwise, and less than 8 cm is no range |
| All eight corners found, and refused for 1 s | The filter was sure of a height that was 0.1 to 0.29 m wrong | Three pictures in a row that agree on a place win over it |

The vehicle's own height is the least reliable number on board when there are stools, beds and treadmills below. Nothing may end a flight on its word alone, neither upwards nor downwards.

### Position from the gate's corners

| What we saw | Cause | Now |
|---|---|---|
| It hovered before two gates in full view and did not go | Low down the first corners in view were taken for the other gate's. That put it behind the gate, where it looked at no picture | Before the policy flies, a place more than 0.5 m from the start makes the filter begin again |
| It hit the post it was turning round | The corner network had never seen two gates at once, and the scan it was tested in showed a haze on that very post | Trained on both gates in the scan, with the haze removed |
| It flew on into the clothes | A rule from the time of an older network refused corners seen from the side | The rule was loosened. **When a part gets better, look again at every rule that was made to guard against its faults** |

### Thrust and turning

| What we saw | Cause | Now |
|---|---|---|
| It sank at full throttle and hit the lower bar on the twelfth pass | One diagonal pair of motors runs at its limit against a torque that turns the vehicle. At full throttle the lift is only 10 to 11 m/s², hardly more than its weight | The simulator has this torque (`--yaw-torque`) and training can have the same weak vehicle. Not solved on the vehicle |
| It spun to the left in the hover before the gate and was landed, 3 of 14 times | We do not know what turns it. It began 0.3 to 1.4 s after it had reached its height | Do not hover there: it goes to the gate as soon as it is at its height |
| The waits in that hover had been removed a week before | They had been removed from the path for guidance only. The policy of the day flies with sticks | Removed from both. See rule 1 |

### Radio and camera

| What we saw | Cause | Now |
|---|---|---|
| The start was refused: hardly any pictures, or 10 to 14 of 15 pings answered | It happens in the first 10 to 30 s after the battery goes in and passes by itself. We do not know why | The tool watches it, and refuses the take-off if it is still bad when the approval comes. Do not look for a fault in where things stand |
| In the evening the pictures are as bright as at noon, but less sharp | Automatic exposure, up to one frame (24 ms) | Switch all lights on, and compare brightness and grain with a flight that worked |

## How we fooled ourselves

- **A simulated flight is easier than a real one.** The version that flew into the clothes had landed 7 of 8 simulated flights, and the one before it, which hit the post, 38 of 48. A corner network that learned from a scan looks perfect in that scan.
- **"Simulated with the new firmware" was not true.** The simulator had not been built again.
- **A count can be wrong.** At a crash the heading jumps, and our count took that for a pass: 12 instead of 11. Count only while the state is `FLYING`, and look at the video.
- **We blamed the place first.** "Nothing has changed since yesterday" was right, and the fault was in our code. Look at your own last changes before you ask the pilot to move anything.

## Asking something of the pilot

What the pilot had to say more than once. Each of these wasted a battery, time or trust.

- **The battery is running down.** While it is connected, no looking things up, no analysis, no writing. If the pilot wants to fly again on the next battery, the analysis waits.
- **After landing, the first answer says three things:** whether the battery may come out, its voltage, and what happened. Analysis comes after that.
- **Say first whether USB is needed.** Whether the firmware changes decides what the pilot has to do.
- **Do not ask for what a person cannot do:** count seconds, hold still, move the vehicle at a given speed. Waiting is the software's work.
- **Do not ask what you can find out.** USB connections, voltage, how busy the radio channel is and where the vehicle stands are in a command or in a recording.
- **What cannot change is a premise.** The camera board, its cable and antenna, the floor, the furniture, the gate's material and colour. "Take it off" and "use another" are not answers.
- **Do not suspect broken parts or their placing first.** Propellers, motors, heat, the air conditioner, interference and places were blamed again and again, and it was mostly our own code or settings. A vehicle that flew through the gate is not broken. If you do suspect one, show a measured value first.
- **Not one patch per failure.** Each patch broke something else, until a vehicle that had flown two laps could not fly one. Put the failure next to a good flight, check against all recordings, then change once.

## After a failed flight

1. Say at once what happened and that the battery can come out. Analyse afterwards.
2. Keep the recording: telemetry, pictures, the view from outside.
3. Put it beside all earlier flights with `sim/scripts/flight_table.py`. Looking at one flight alone, you do not notice what keeps happening.
4. Find the moment where estimate and pictures part, or where a rule ended the flight. Say what is measured and what is guessed.
5. Make the recording into a test that fails, then mend it.
6. Look for the same mistake in the other direction and in the other paths. The height rule failed upwards, then higher up, then downwards: three flights for one thought.
7. Add it to this page, in both languages.
