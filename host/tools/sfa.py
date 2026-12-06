#!/usr/bin/env python3
"""Look at and command the StampFly through the bridge.

    .venv/bin/python host/tools/sfa.py --port <bridge by-id> status        # bridge + one telemetry line
    .venv/bin/python host/tools/sfa.py --port <bridge by-id> watch         # telemetry at 5 Hz until Ctrl-C
    .venv/bin/python host/tools/sfa.py --port <bridge by-id> ping -n 200   # round trip over ESP-NOW
    .venv/bin/python host/tools/sfa.py --port <bridge by-id> loss -s 60    # telemetry loss from sequence gaps
    .venv/bin/python host/tools/sfa.py --port <bridge by-id> benchlink --props-off --duty 30 60 -s 20
                                         # link quality with the motors spinning (bench test, props off, on the ground)
    .venv/bin/python host/tools/sfa.py --port <bridge by-id> land | emergency
    .venv/bin/python host/tools/sfa.py --port <bridge by-id> takeoff --i-have-approval

Takeoff needs the flag on purpose: a flight is started only with the owner's approval.
"""
import argparse
import math
import os
import statistics
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from sfa import proto  # noqa: E402
from sfa.link import Link  # noqa: E402


def line(t):
    if t is None:
        return "no telemetry yet"
    deg = [math.degrees(a) for a in t.att]
    return (f"{t.state_name:12s} {t.mode_name:9s} bat {t.battery_mv / 1000:.2f}V {t.battery_pct:3d}%  "
            f"pos {t.pos[0]:+.2f} {t.pos[1]:+.2f} {t.pos[2]:+.2f}  alt(tof) {t.tof_bottom_mm / 1000:.2f}  "
            f"att {deg[0]:+5.1f} {deg[1]:+5.1f} {deg[2]:+6.1f}  cmd#{t.last_cmd_seq} {t.cmd_age_ms}ms  "
            f"flags {t.flags:02x} rssi {t.rssi}")


def loss(port, seconds):
    """Count telemetry sequence gaps (uint16, wraps) and arrival intervals over `seconds`."""
    arr = []  # (host time, seq)
    warmup = 1.0  # the bridge's own USB buffer still holds old frames after the host-side flush
    t_start = time.monotonic() + warmup
    with Link.open(port, on_telem=lambda f: time.monotonic() >= t_start and arr.append((time.monotonic(), f.seq))):
        time.sleep(seconds + warmup)
    if len(arr) < 2:
        print("no telemetry")
        return 1
    expected = 1 + sum((b[1] - a[1]) % 65536 for a, b in zip(arr, arr[1:]))
    gaps = [b[0] - a[0] for a, b in zip(arr, arr[1:])]
    q = statistics.quantiles(gaps, n=100)
    span = arr[-1][0] - arr[0][0]
    print(f"{len(arr)}/{expected} frames in {span:.1f} s ({len(arr) / span:.1f} Hz)  lost {expected - len(arr)} "
          f"({100 * (expected - len(arr)) / expected:.2f} %)  interval p50 {statistics.median(gaps) * 1000:.1f} "
          f"p99 {q[98] * 1000:.1f} max {max(gaps) * 1000:.1f} ms")
    return 0


def benchlink(port, duties, seconds):
    """Telemetry loss and RTT with the motors off, then at each bench duty (all four motors, vehicle on the ground)."""
    rec = []  # (host time, seq, motor mean 0..1000, battery mV)
    on = lambda f: rec.append((time.monotonic(), f.seq, sum(f.motor) / 4, f.battery_mv))  # noqa: E731
    rows = []
    with Link.open(port, on_telem=on) as link:
        t0 = time.monotonic()
        while link.telem is None and time.monotonic() - t0 < 3.0:
            time.sleep(0.05)
        t = link.telem
        if t is None or t.armed or t.state_name != "IDLE_GROUND":
            print("refused: need telemetry from a disarmed vehicle in IDLE_GROUND, got", line(t))
            return 2
        try:
            for duty in [0] + list(duties):
                if duty:
                    r = link.bench(proto.BENCH_ALL, duty, seconds + 3)
                    if r != "ok":
                        print(f"duty {duty}%: bench refused ({r})")
                        return 1
                time.sleep(1.5)  # spin-up
                w0, rtts, sent = time.monotonic(), [], 0
                while time.monotonic() - w0 < seconds:
                    sent += 1
                    p = link.ping(timeout=0.3)
                    if p:
                        rtts.append(p[0] / 1000)
                    time.sleep(0.05)
                w1 = time.monotonic()
                if duty:
                    link.bench(0, 0, 0)
                win = [x for x in rec if w0 <= x[0] < w1]
                rows.append((duty, win, rtts, sent))
                if duty:
                    time.sleep(2.0)
        finally:
            link.bench(0, 0, 0)
    print(f"{'duty':>5} {'telem':>11} {'lost':>6} {'int p99':>8} {'int max':>8} {'rtt p50':>8} {'p95':>6} {'max':>6} "
          f"{'pings':>8} {'motor':>6} {'bat min':>8}")
    for duty, win, rtts, sent in rows:
        if len(win) < 2:
            print(f"{duty:4d}% no telemetry")
            continue
        exp = 1 + sum((b[1] - a[1]) % 65536 for a, b in zip(win, win[1:]))
        gaps = [b[0] - a[0] for a, b in zip(win, win[1:])]
        q = statistics.quantiles(gaps, n=100)
        rq = statistics.quantiles(rtts, n=20) if len(rtts) >= 20 else [float("nan")] * 19
        print(f"{duty:4d}% {len(win):5d}/{exp:<5d} {100 * (exp - len(win)) / exp:5.2f}% {q[98] * 1000:7.1f}ms "
              f"{max(gaps) * 1000:7.1f}ms {statistics.median(rtts) if rtts else float('nan'):7.2f}ms "
              f"{rq[18]:5.2f} {max(rtts) if rtts else float('nan'):6.2f} {len(rtts):4d}/{sent:<4d} "
              f"{statistics.median(x[2] for x in win) / 10:5.1f}% {min(x[3] for x in win) / 1000:7.2f}V")
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", required=True, help="bridge serial device (by-id path)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("status")
    sub.add_parser("watch")
    p = sub.add_parser("ping")
    p.add_argument("-n", type=int, default=100)
    p = sub.add_parser("benchlink")
    p.add_argument("--props-off", action="store_true", help="required: confirms the propellers are removed")
    p.add_argument("--duty", type=int, nargs="+", default=[30, 60])
    p.add_argument("-s", type=float, default=20.0, help="seconds per phase")
    p = sub.add_parser("loss")
    p.add_argument("-s", type=float, default=60.0, help="seconds to listen")
    sub.add_parser("land")
    sub.add_parser("emergency")
    p = sub.add_parser("takeoff")
    p.add_argument("--i-have-approval", action="store_true")
    a = ap.parse_args()

    if a.cmd == "loss":
        return loss(a.port, a.s)
    if a.cmd == "benchlink":
        if not a.props_off:
            print("refused: remove the propellers and pass --props-off")
            return 2
        return benchlink(a.port, a.duty, a.s)
    with Link.open(a.port) as link:
        t0 = time.monotonic()
        while link.bridge is None and time.monotonic() - t0 < 2.0:
            time.sleep(0.05)
        if a.cmd == "status":
            time.sleep(1.0)
            b = link.bridge
            print("bridge:", "no status (wrong port or bridge firmware?)" if b is None else
                  f"channel {b.channel} vehicle {b.peer} tx ok/fail {b.tx_ok}/{b.tx_fail} "
                  f"rx {b.rx_frames} bad {b.rx_bad}")
            print("vehicle:", line(link.telem))
        elif a.cmd == "watch":
            try:
                while True:
                    print(line(link.telem), flush=True)
                    time.sleep(0.2)
            except KeyboardInterrupt:
                pass
        elif a.cmd == "ping":
            rtts = []
            for _ in range(a.n):
                r = link.ping()
                if r:
                    rtts.append(r[0] / 1000)
                time.sleep(0.02)
            if not rtts:
                print("no pong")
                return 1
            q = statistics.quantiles(rtts, n=20) if len(rtts) >= 20 else [float("nan")] * 19
            print(f"{len(rtts)}/{a.n} answered  rtt p50 {statistics.median(rtts):.2f} ms  p95 {q[18]:.2f} ms  "
                  f"max {max(rtts):.2f} ms  (host -> bridge -> air -> vehicle -> air -> bridge -> host)")
        elif a.cmd == "land":
            print("land:", link.land())
        elif a.cmd == "emergency":
            print("emergency:", link.emergency())
        elif a.cmd == "takeoff":
            if not a.i_have_approval:
                print("refused: pass --i-have-approval only after the owner approved this flight")
                return 2
            print("takeoff:", link.takeoff())
            time.sleep(0.5)  # this tool does not fly: after takeoff it keeps nothing streaming, so it lands
    return 0


if __name__ == "__main__":
    sys.exit(main())
