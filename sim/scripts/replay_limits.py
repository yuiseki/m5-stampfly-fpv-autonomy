#!/usr/bin/env python3
"""Would a rule have ended this flight? Plays the flight tool's logs (flights/*-policy.csv) through the rules that end the policy's part: the
flight tool's (runner.Limits) and the vehicle's (firmware/app/link_core.cpp, copied here). Run it over the last real flights after every
change of a rule, and before a flight (docs/pitfalls.md):

  python scripts/replay_limits.py --setup pair_corners_treadmill --keep 1.6 1.05 0.22 1.40 ../flights/*-policy.csv

--worse: the same with the vehicle's own height a metre too high and too low, and with the range missing for 0.4 s every 2 s."""
import argparse
import csv
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from stampfly_fpv import config                                             # noqa: E402
from stampfly_fpv.pair_filter import make_filter                            # noqa: E402
from stampfly_fpv.runner import Limits                                      # noqa: E402


class VehicleRules:
    """handle_stick() of firmware/app/link_core.cpp: what takes the sticks away. Keep the two the same."""
    FLOOR, LOW_S, CEILING, DOUBT, HEARD_S, FAR, SPEED = 0.2, 1.5, 1.6, 0.3, 1.0, 5.0, 2.0

    def __init__(self):
        self.low_since = self.lower_at = None

    def __call__(self, now, own, tof, speed):
        ranged = tof > 0.1
        low = own < self.FLOOR and not (ranged and tof > self.FLOOR)
        self.low_since = (now if self.low_since is None else self.low_since) if low else None
        if ranged:
            self.lower_at = now if tof < self.CEILING - self.DOUBT else None
        lower = self.lower_at is not None and now - self.lower_at < self.HEARD_S
        if low and now - self.low_since >= self.LOW_S:
            return f"vehicle: low, {own:.2f} m by its own height"
        if own > self.CEILING and not (lower and own <= self.FAR):
            return f"vehicle: high, {own:.2f} m by its own height, range {tof:.2f} m"
        return f"vehicle: fast, {speed:.1f} m/s" if speed > self.SPEED else None


def ends(rows, cfg, keep=None, off=0.0, gap=0.0):
    """[(s from the policy's start, why)] of the rules that would have ended it: the first time each, at most one a second."""
    f = make_filter(cfg)
    f.go_on, est = True, [None]
    tool, vehicle, out = Limits(SimpleNamespace(filter=f, state=lambda t=None: est[0]), keep), VehicleRules(), []
    g = lambda r, k: float(r[k])                                            # noqa: E731
    t0, last, yaw, fixed = g(rows[0], "t"), -9.0, None, 0.0
    for r in rows:
        t = g(r, "t") - t0
        if yaw is not None and abs(math.remainder(g(r, "est_yaw") - yaw, 2 * math.pi)) > 2 and hasattr(f, "next_gate"):
            f.next_gate()
        yaw = g(r, "est_yaw")
        fixed = t if float(r["corners"] or 0) >= 2 else fixed
        est[0] = SimpleNamespace(p=np.array([g(r, "est_u"), g(r, "est_v"), g(r, "est_w")]), age=t - fixed)
        tof, own = g(r, "tof_mm"), -g(r, "z") + off
        if gap and t > 1.0 and t % 2.0 < gap:
            tof = 0.0
        telem = SimpleNamespace(tof_bottom_mm=tof, pos=(0.0, 0.0, -own), att=(g(r, "roll"), g(r, "pitch"), 0.0))
        for why in (tool(t, telem), vehicle(t, own, tof / 1000, math.hypot(g(r, "vx"), g(r, "vy")))):
            if why and t - last > 1.0:
                last = t
                out.append((t, why))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("logs", nargs="+")
    ap.add_argument("--setup", default="loop_corners_treadmill")
    ap.add_argument("--keep", type=float, nargs=4)
    ap.add_argument("--worse", action="store_true")
    a = ap.parse_args()
    cfg = config.load(overrides=[f"setup={a.setup}"])
    cases = [("as flown", 0.0, 0.0)] + ([("own height +1 m, gaps", 1.0, 0.4), ("own height -1 m, gaps", -1.0, 0.4)] if a.worse else [])
    for p in a.logs:
        rows = [r for r in csv.DictReader(open(p)) if r.get("est_u") and r["state"] == "FLYING"]
        if len(rows) < 50:
            continue
        for name, off, gap in cases:
            e = ends(rows, cfg, a.keep, off, gap)
            s = float(rows[-1]["t"]) - float(rows[0]["t"])
            print(f"{Path(p).name} {s:5.1f} s  {name}: " + ("; ".join(f"{t:.1f} s {w}" for t, w in e[:3]) if e else "nothing ends it"))


if __name__ == "__main__":
    main()
