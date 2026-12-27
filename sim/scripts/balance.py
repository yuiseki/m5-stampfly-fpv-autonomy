"""Where the vehicle's centre of mass is and what torque turns it, from the motor commands of flights already made.

In a steady hover the front motors work harder when the centre of mass is ahead of the motors' middle, and one diagonal
pair harder than the other when something turns the vehicle. For every log of fly_policy.py or fly_hover.py this prints both, and
at the end what to write into the vehicle's file (`com_offset`) and into `randomize` (`com_xy`, `yaw_torque_bias`).
A policy trained for a centre of mass 5 mm out has learned to fly a vehicle that does not exist.

  python scripts/balance.py flights/*.csv
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from stampfly_fpv import config  # noqa: E402

STEADY = ("hold", "climb", "hover", "after")          # position hold, not the policy


def thrust(curve, duty, volts):
    """[N] of a motor, as the firmware computes it."""
    a, b, c = curve["am"], curve["bm"], curve["cm"] - duty * volts
    w = (-b + np.sqrt(np.maximum(b * b - 4 * a * c, 0))) / (2 * a)
    return curve["ct_gauge"] * w * w


def balance(rows, v):
    """rows of one flight's log -> (ahead [m], right [m], yaw torque from outside [N m]), or None if it hovered too little."""
    num = lambda r, k: float(r.get(k) or "nan")                                                 # noqa: E731
    rows = [r for r in rows if r.get("state") == "FLYING" and num(r, "m1") > 0 and r.get("phase") in STEADY][25:]
    if len(rows) < 50:
        return None
    m = np.array([[num(r, f"m{i}") / 1000 for i in (1, 2, 3, 4)] for r in rows])                # FR, RR, RL, FL
    t = thrust(v["firmware_curve"], m, np.array([num(r, "battery_mv") / 1000 for r in rows])[:, None])
    q, k = t.sum(1), v["firmware_curve"]["kappa"]
    return (v["arm"] * np.mean((t[:, 0] + t[:, 3] - t[:, 1] - t[:, 2]) / q), v["arm"] * np.mean((t[:, 0] + t[:, 1] - t[:, 2] - t[:, 3]) / q),
            -k * np.mean(t[:, 0] + t[:, 2] - t[:, 1] - t[:, 3]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("logs", nargs="+")
    a = ap.parse_args()
    v, out = config.load()["vehicle"], []
    for p in sorted(a.logs):
        b = balance(list(csv.DictReader(open(p))), v)
        if b:
            out.append(b)
            print(f"{Path(p).name:32s} centre of mass {1e3 * b[0]:+.1f} mm ahead, {1e3 * b[1]:+.1f} mm right; turned by {1e4 * b[2]:+.1f}e-4 N m")
    if not out:
        print("no flight with a second of steady hover")
        return 1
    x = np.array(out)
    mid, off = np.median(x, 0), np.abs(x - np.median(x, 0)).max(0)
    print(f"\n{len(x)} flights. com_offset: [{mid[0]:.4f}, {mid[1]:.4f}, ...]; randomize.com_xy at least {off[:2].max():.4f}; "
          f"randomize.yaw_torque_bias at least {np.abs(x[:, 2]).max():.1e}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
