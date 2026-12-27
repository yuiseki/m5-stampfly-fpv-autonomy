#!/usr/bin/env python3
"""Where the time goes on the way host -> bridge -> vehicle -> bridge -> host. Sends PINGs at the rate of a flight's sticks and splits
each round trip into the way there, the vehicle's own time and the way back, with the vehicle's clock fitted to the host's.

    .venv/bin/python host/tools/link_probe.py --port <bridge> --seconds 120 [--out probe.csv]

Only PINGs are sent, with --flight also level guidance, which the vehicle ignores on the ground. The split of the fastest round trips is assumed even, so an equal delay on every single frame of one
way would not show; delays that come and go do.
"""
import argparse
import csv
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from sfa import proto  # noqa: E402
from sfa.link import Link  # noqa: E402


def split(rows):
    """rows: (t1 host send, rx vehicle, tx vehicle, t4 host receive) [us]. Returns up, inside, down [ms]: the vehicle's clock is a
    line through the fastest round trips of each 5 s."""
    r = np.asarray(rows, float)
    rtt = (r[:, 3] - r[:, 0]) - (r[:, 2] - r[:, 1])
    off = ((r[:, 1] - r[:, 0]) + (r[:, 2] - r[:, 3])) / 2
    best = [i[np.argmin(rtt[i])] for i in (np.flatnonzero((r[:, 0] - r[0, 0]) // 5e6 == k) for k in range(int((r[-1, 0] - r[0, 0]) // 5e6) + 1)) if len(i)]
    t = r[:, 0] - r[0, 0]
    good = [i for i in best if rtt[i] < np.median(rtt[best]) * 1.5] if len(best) > 2 else best
    line = np.polyfit(t[good], off[good], 1) if len(good) > 2 else np.array([0.0, np.median(off[good])])
    o = np.polyval(line, t)
    return (r[:, 1] - r[:, 0] - o) / 1e3, (r[:, 2] - r[:, 1]) / 1e3, (r[:, 3] - r[:, 2] + o) / 1e3


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--port", required=True)
    ap.add_argument("--seconds", type=float, default=120.0)
    ap.add_argument("--rate", type=float, default=50.0)
    ap.add_argument("--flight", action="store_true", help="as in flight: level guidance at 50/s (ignored on the ground) and 10 PINGs a second")
    ap.add_argument("--out")
    a = ap.parse_args()
    tel, sent = [], {}
    with Link.open(a.port, on_telem=lambda t: tel.append((time.monotonic(), t.rssi))) as link:
        t0 = time.monotonic()
        while not tel and time.monotonic() - t0 < 10:
            time.sleep(0.05)
        if not tel:
            print("no telemetry")
            return 1
        time.sleep(1.5)
        tel.clear()
        b0, t0, n = link.bridge, time.monotonic(), 0
        if a.flight:
            a.rate = 10.0
            link.set_guide(0.0, 0.0, 0.0, 0.0)
        while time.monotonic() - t0 < a.seconds:
            seq = link._next_seq()
            sent[seq] = time.monotonic_ns() // 1000
            link._write(proto.ping(seq, sent[seq] & 0xFFFFFFFF))
            n += 1
            time.sleep(max(0.0, t0 + n / a.rate - time.monotonic()))
        link.stop_stream()
        time.sleep(1.0)
        b1, pongs = link.bridge, dict(link._pongs)
    rows = [(t1, *(lambda f, t4: (f.dev_rx_us, f.dev_tx_us, t4))(*pongs[s])) for s, t1 in sent.items() if s in pongs]
    T = np.array([t for t, _ in tel])
    per = np.histogram(T, np.arange(t0, t0 + a.seconds + 0.01, 1.0))[0]
    print(f"channel {b1.channel}: {n} pings, {100 * len(rows) / n:.1f} % answered; radio ok {b1.tx_ok - b0.tx_ok}, fail {b1.tx_fail - b0.tx_fail}; "
          f"telemetry {per.mean():.1f}/s, {100 * np.mean(per < 42):.0f} % of the seconds below 42, longest gap {1e3 * np.diff(T).max():.0f} ms, rssi there {np.median([x for _, x in tel]):.0f}")
    if len(rows) > 10:
        parts = split(rows)
        for name, v in zip(("way there", "in the vehicle", "way back"), parts):
            print(f"  {name:15s} median {np.median(v):6.1f}  95 % {np.percentile(v, 95):6.1f}  longest {v.max():6.1f} ms")
        if a.out:
            with open(a.out, "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["t_s", "up_ms", "inside_ms", "down_ms"])
                w.writerows([[f"{(r[0] / 1e6 - t0):.3f}", *(f"{p[i]:.2f}" for p in parts)] for i, r in enumerate(rows)])
    return 0


if __name__ == "__main__":
    sys.exit(main())
