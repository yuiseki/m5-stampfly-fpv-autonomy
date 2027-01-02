# What all flights say together

English | [日本語](all-flights.ja.md)

On the night of 2027-01-02 every flight record we have went through the same calculations. This showed what the analysis of one flight at a time never had. `sim/scripts/flight_table.py` makes the table again. **Run it after every flight and compare with the past, before you analyse that one flight.**

It covers the 26 flights with the corners-only method, 2026-12-31 to 2027-01-02. The program and the policy changed on the way. This is no controlled experiment: it shows what goes together, not that one thing alone is the cause.

## 1. There are two kinds of battery, and nearly all crashes happened with one of them

At rest both show 4.25 to 4.30 V. Their fall when the vehicle hovers comes in two groups, with no flight between 349 and 368 mV.

| | falls by 287 to 349 mV | falls by 368 to 424 mV |
|---|---|---|
| flights | 14 | 12 |
| hit the gate, spun, or sank onto it | 0 | **8** |
| touched clothes | 1 | 0 |
| flew all laps asked for and landed | 6 | 2 |
| lift at full throttle (gravity is 9.8) | 10.8 to 12.4 m/s², mostly 11.5 or more | 10.8 to 11.9 m/s², mostly 11.0 or less |

- At full throttle a good battery leaves about 2 m/s² to climb with, a weak one about 1. On a weak battery the vehicle does not come up again once it has sunk.
- All three spins in the hover before the gate were on weak batteries. Two similar ones, on 12-26 and 12-27, had falls of 502 and 433 mV.
- Weak batteries also flew three laps and landed twice, and 11 passes once. Weak does not always mean a crash.
- The line at 360 mV was drawn after seeing the results. The next flights have to confirm it.
- The log of 12-26 already said that the voltage before take-off does not tell and the fall does. Nobody looked at it again.

`fly_policy.py` now prints `battery: down 404 mV from rest: THE WEAK KIND` after the hover. **Mark the batteries.** Use the good ones for many laps and the weak ones for hovering and short tests.

## 2. Turning right costs lift

Even in straight flight this vehicle runs motors 1 and 3 faster, against something that turns it left. Turning right needs still more of them. When that pair is at its limit the other has to slow down, and lift is lost.

| | laps of one gate | laps of two gates |
|---|---|---|
| mean turning | about 0 (it comes back facing the gate) | 42 to 67 deg/s to the right |
| difference of the motor pairs (halved, limit 1000) | -34 to 73 | 55 to 159 |
| time with any motor at its limit | 13 to 42 % | 29 to 66 % |

**The next course turns left.** There is torque to spare on that side, so it should be easier. This is a calculation; it has not been flown.

## 3. It is only ever too low

Of 59 passes of the two gates, about 6 were more than 8 cm below the centre and none more than 8 cm above it. On weak batteries the mean pass was 2.5 cm low.

`--above 0.04` aims 4 cm higher. It has not flown on the real vehicle. The comparison in simulation (the same 12 flights each time, six laps = 12 passes, motors and turning strength varied):

| aimed above the centre | all 12 passes and landed | passes, of 144 | touched a gate's frame | touched a gate's stand |
|---|---|---|---|---|
| 0 cm | 1 of 12 | 71 | 7 | 0 |
| 4 cm | 5 of 12 | 94 | 0 | 2 |
| 7 cm | 4 of 12 | 88 | 0 | 2 |

Aiming higher helped, and 7 cm was no better than 4 cm. With 4 cm, four more flights finished and none that had finished was lost. Twelve flights are few: four out of four can still be chance (1 in 8, two-sided). More than half still fail with 4 cm, so this is not the whole answer. One of the twelve never got to the first gate, at any height.

## 4. About one second without pictures is all it can stand

How long no corners were used, and how far off the place was at the next fix (134 times):

| time without | error, median | 90 % below |
|---|---|---|
| 0.3 to 1.0 s | 0.10 m | 0.2 m |
| 1.0 to 2.5 s | 0.18 m | 0.35 m |
| over 2.5 s (5 times) | 0.52 m | 0.60 m |

- For 20 to 50 % of a lap it flies on a place older than 0.3 s.
- In about half of that time no corners are in view. **In a good part of the rest four or more corners were found and the filter did not use them.** On 2027-01-02 20:18 the four corners of one post were in view for nearly 1 s, and it used them only when a fifth appeared. By then it was 0.6 m off.
- This is what to mend next. The gyro knows the attitude, so four corners are enough for a place. `PairFilter._believe` asks for six today.

## 5. The video stops

In 11 of 18 recordings no whole picture arrived for 0.15 to 0.6 s at some point of the laps. The signal strength (-45 to -50 dBm) does not explain it. It happened 7 times in a successful flight of six laps, so it does not bring the vehicle down alone. In the crash of 20:21 it happened twice in a row before the second gate, the height went wrong, and the vehicle sank on a weak battery. **There is not one cause. Things add up where there is no margin.**

## 6. From battery-in to take-off

The camera board runs on the vehicle's battery, so its clock is the time since the battery went in.

- From 20 to 30 s after battery-in, one start in four gets fewer than 30 pictures per second. After 40 s it is about one in ten.
- The battery drains meanwhile. A good one that waited about 2 min was 0.02 to 0.06 V lower 10 s into the flight. That is less than the difference between the two kinds (about 0.1 V), but it is wasted.
- About 40 s is the best moment to take off.

## The order for the next flights

1. Hover once on each battery, measure its fall, and mark it.
2. Build a course that turns left.
3. Fly today's policy on good batteries. That is the baseline.
4. Change one thing at a time: first `--above 0.04`, then a position from four corners.
