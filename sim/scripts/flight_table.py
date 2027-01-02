#!/usr/bin/env python3
"""The same measurements over every recorded flight, one line each. One flight says what happened; only many side by side say why
(2027-01-02: that one kind of battery was behind eight of nine crashes had been in the logs for days, docs/sim/all-flights.md).

  python scripts/flight_table.py ../flights/*-policy.csv

  sag     [mV] from the battery at rest to the hover: above WEAK it is a weak battery, whatever it shows at rest
  lift    [m/s2] what the accelerometer feels while the throttle stick is full (gravity is 9.8)
  pairs   [0..1000] motors 1 and 3 minus 2 and 4, halved: in the hover, and while the policy flies
  full    share of the time in which at least one motor is at its limit
  turning [deg/s] on average, right is positive
  blind   share of the time without a position from the camera for over 0.3 s, and the longest time without
  low     [m] the farthest below the opening's centre at a pass"""
import csv
import sys
from pathlib import Path

import numpy as np

WEAK = 360.0                     # [mV] of 26 flights of 2026-12-31 to 2027-01-02 none lay between 349 and 368
COLUMNS = "tof_mm z yaw battery_mv stick_thr m1 m2 m3 m4 est_u est_v est_w frame_age az_avg".split()


def read(path):
    rows = list(csv.DictReader(open(path)))

    def number(r, k):
        try:
            return float(r.get(k) or "nan")
        except ValueError:
            return np.nan
    d = {k: np.array([number(r, k) for r in rows]) for k in ("t", *COLUMNS)}
    return d | {k: np.array([r.get(k) or "" for r in rows]) for k in ("state", "phase")}


def mean(x):
    x = x[np.isfinite(x)]
    return float(x.mean()) if len(x) else float("nan")


def sag(d):
    """[mV] the battery's fall from rest to the hover, 1.5 to 4.5 s after the take-off."""
    t = d["t"] - d["t"][np.isin(d["state"], ("TAKEOFF", "FLYING"))][0]
    rest = d["battery_mv"][(t < 0) & (t > -3.0)]
    return (float(np.nanmax(rest)) if np.isfinite(rest).any() else float("nan")) - mean(d["battery_mv"][(t > 1.5) & (t < 4.5)])


def measure(d):
    """None when it did not fly."""
    if np.isin(d["state"], ("TAKEOFF", "FLYING")).sum() < 40:
        return None
    out = dict(sag=sag(d))
    fly = d["state"] == "FLYING"
    p, hover = fly & (d["phase"] == "policy"), fly & (d["phase"] != "policy") & (d["phase"] != "land")
    pairs = (d["m1"] + d["m3"] - d["m2"] - d["m4"]) / 2
    out |= dict(hover_pairs=mean(pairs[hover]), seconds=0.0)
    if p.sum() < 50:
        return out
    full = np.convolve(p & (d["stick_thr"] > 0.97), np.ones(6), "full")[:len(p)] > 5.5          # for 0.1 s already: the motors have followed
    yaw, t, u, v = np.unwrap(d["yaw"][p]), d["t"][p], d["est_u"][p], d["est_v"][p]
    motors, age = np.array([d[f"m{i}"][p] for i in (1, 2, 3, 4)]), d["frame_age"][p]
    new = np.flatnonzero((np.abs(np.diff(v)) > 0.4) & (np.abs(u[:-1]) < 0.45))                   # (two gates: the filter goes over to the next)
    return out | dict(seconds=t[-1] - t[0], lift=-mean(d["az_avg"][full]), pairs=mean(pairs[p]), full=float((motors.max(0) >= 995).mean()),
                      turning=float(np.degrees(yaw[-1] - yaw[0]) / (t[-1] - t[0])), blind=float((age > 0.3).mean()), longest=float(np.nanmax(age)),
                      low=float(d["est_w"][p][new].max()) if len(new) else float("nan"))


def main(paths):
    print(f"{'flight':16}{'sag':>6}{'':6}{'policy':>7}{'lift':>7}{'pairs':>12}{'full':>6}{'turning':>9}{'blind':>13}{'low':>7}")
    for path in sorted(paths):
        m = measure(read(path))
        if m is None:
            continue
        line = f"{Path(path).name[:15]:16}{m['sag']:6.0f}{' weak' if m['sag'] > WEAK else '':6}{m['seconds']:5.1f} s"
        if m["seconds"]:
            line += (f"{m['lift']:7.1f}{m['hover_pairs']:6.0f}{m['pairs']:6.0f}{100 * m['full']:5.0f}%{m['turning']:9.0f}{100 * m['blind']:6.0f}%"
                     f"{m['longest']:5.1f} s{m['low']:+7.2f}")
        print(line)


if __name__ == "__main__":
    main(sys.argv[1:])
