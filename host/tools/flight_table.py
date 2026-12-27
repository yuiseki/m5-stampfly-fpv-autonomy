#!/usr/bin/env python3
"""Every flight in one table, the same figures for each: is what this flight shows unusual at all?

  python host/tools/flight_table.py flights/*.csv [--last 5]

One flight that went wrong always shows something that looks like a cause. Before anything is called one, and before anyone is asked
to look at a propeller, compare it with the flights that went well. A figure is marked with * when it lies well outside the range of the
other flights. Works on the logs of fly_policy.py and fly_hover.py (whose angles are in degrees).

  hold      [s] from FLYING to the policy          duty   [%] motors in hover, median
  sag       [V] battery at rest minus in flight     yaw    [%] what the motors spend on holding the heading: (M1+M3-M2-M4)/4,
  turn      [deg] heading, largest change before           the mean and the largest mean over one second; + pushes it to the right
            the policy                              sat    [%] of the time with a motor at its limit
  dz        [m] highest minus lowest in the two     fall   [m/s] fastest fall the vehicle believed in before the landing
            seconds after the policy                lag    [ms] age of the newest command, 95 % and longest
"""
import argparse
import csv
import math
import statistics as st
from pathlib import Path

COLS = ("hold", "duty", "sag", "yaw", "yawmax", "turn", "sat", "dz", "fall", "lag95", "lagmax")


def num(x, k):
    try:
        return float(x[k])
    except (KeyError, TypeError, ValueError):
        return math.nan


def quantile(v, q):
    v = sorted(v)
    return v[min(len(v) - 1, int(q * len(v)))]


def figures(rows):
    """dict of COLS (nan where the log does not say), or None if it never flew."""
    fly = [x for x in rows if x.get("state") == "FLYING"]
    if len(fly) < 20:
        return None
    clock = "wall" if fly[0].get("wall") else "t"
    t0 = num(fly[0], clock)
    pol = next((num(x, clock) for x in rows if x.get("phase") == "policy"), None)
    before = [x for x in fly if pol is None or num(x, clock) < pol]
    scale = math.pi / 180 if max(abs(num(x, "roll")) for x in fly) > 1.6 else 1.0
    out = dict.fromkeys(COLS, math.nan)
    out["hold"] = math.nan if pol is None else pol - t0
    motors = [(num(x, clock), [num(x, f"m{i}") for i in (1, 2, 3, 4)]) for x in before]
    motors = [(t, m) for t, m in motors if all(v == v and v > 0 for v in m)]
    if motors:
        out["duty"] = st.median(sum(m) / 40 for _, m in motors)
        yaw = [(t, (m[0] + m[2] - m[1] - m[3]) / 40) for t, m in motors]
        out["yaw"] = st.fmean(y for _, y in yaw)
        means = [st.fmean([y for s, y in yaw if t <= s < t + 1]) for t, _ in yaw[::5] if t <= yaw[-1][0] - 1] or [out["yaw"]]
        out["yawmax"] = max(means, key=abs)
        out["sat"] = 100 * st.fmean(max(m) >= 995 for _, m in motors)
    volts = [num(x, "battery_mv") / 1000 for x in rows if num(x, "battery_mv") > 0]
    if volts:
        out["sag"] = volts[0] - st.median(num(x, "battery_mv") / 1000 for x in before)
    turned, last = 0.0, None
    most = 0.0
    for x in before:
        y = num(x, "yaw") * scale
        if y != y:
            continue
        turned += 0.0 if last is None else math.remainder(y - last, 2 * math.pi)
        last, most = y, max(most, abs(turned))
    out["turn"] = math.degrees(most)
    if pol is not None:
        end = max(num(x, clock) for x in rows if x.get("phase") == "policy")
        z = [-num(x, "z") for x in rows if end <= num(x, clock) < end + 2 and x["state"] == "FLYING"]
        out["dz"] = max(z) - min(z) if z else math.nan
    out["fall"] = max((num(x, "vz") for x in fly if num(x, "vz") == num(x, "vz")), default=math.nan)
    lag = [1e3 * v for x in fly if (v := num(x, "cmd_lag")) == v]
    if lag:
        out["lag95"], out["lagmax"] = quantile(lag, 0.95), max(lag)
    return out


def unusual(value, others):
    others = [v for v in others if v == v]
    if value != value or len(others) < 4:
        return False
    more = 0.25 * (max(others) - min(others)) + 0.02 * abs(st.median(others))      # some flight is always the largest
    return not min(others) - more <= value <= max(others) + more


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("logs", nargs="+")
    ap.add_argument("--last", type=int, help="print only the last so many (the comparison is with all)")
    a = ap.parse_args()
    table = []
    for p in sorted(a.logs, key=lambda p: Path(p).name):
        f = figures(list(csv.DictReader(open(p, newline=""))))
        if f:
            table.append((Path(p).stem, f))
    print(f"{'flight':24s}" + "".join(f"{c:>9s}" for c in COLS))
    for i, (name, f) in enumerate(table):
        if a.last and i < len(table) - a.last:
            continue
        cells = []
        for c in COLS:
            star = "*" if unusual(f[c], [g[c] for j, (_, g) in enumerate(table) if j != i]) else " "
            cells.append(f"{'-' if f[c] != f[c] else format(f[c], '.2f' if c in ('sag', 'dz', 'fall') else '.1f'):>8s}{star}")
        print(f"{name:24s}" + "".join(cells))


if __name__ == "__main__":
    main()
