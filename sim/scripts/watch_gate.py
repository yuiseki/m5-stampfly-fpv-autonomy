"""Show the vehicle's position relative to the gate live. Nothing is sent to the vehicle but heartbeats: hold it in the
hand or leave it on the floor.

  python host/tools/record.py rec/ --passive --forward 127.0.0.1:5611       (or scripts/field_pi.sh up 127.0.0.1)
  python sim/scripts/watch_gate.py --port <bridge> --net sim/checkpoints/corners/corners.pkl
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / "sim"), str(REPO / "host")]
from sfa.link import Link  # noqa: E402
from stampfly_fpv import config  # noqa: E402
from stampfly_fpv.gate_tracker import IMAGE, GateTracker, corner_finder  # noqa: E402
from stampfly_fpv.runner import ForwardedFrames  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", required=True)
    ap.add_argument("--net", required=True)
    ap.add_argument("--frames", default="127.0.0.1:5611")
    ap.add_argument("--frames-clock", choices=("sender", "arrival"), default="sender")
    ap.add_argument("--seconds", type=float, default=30.0)
    ap.add_argument("--print-every", type=float, default=1.0)
    ap.add_argument("--log", help="write the telemetry and the estimate at 50 Hz to this .csv")
    ap.add_argument("--override", action="append", default=["setup=cardboard_table_short_measured"])
    a = ap.parse_args()
    cfg = config.load(overrides=a.override)
    find = corner_finder(a.net, cfg["camera"])
    frames = ForwardedFrames(a.frames, IMAGE, cfg["timing"]["camera_latency"], clock=a.frames_clock)
    tr = GateTracker(cfg, find, frames)
    seen, n0, r0, t_last = 0, 0, 0, time.time()
    took = []
    log = open(a.log, "w") if a.log else None
    if log:
        log.write("wall,state,tof_mm,roll,pitch,yaw,vx,vy,vz,z,u,v,w,yaw_gate,mount_pitch,mount_roll,used,age\n")

    def on_telem(m):
        now = time.time()
        tr.telemetry(m, now)
        if log:
            s = tr.state(now)
            e = ["nan"] * 8 if s is None else [f"{x:.4f}" for x in (*s.p, s.yaw, *tr.filter.mount, tr.filter.used, s.age)]
            log.write(",".join([f"{now:.4f}", m.state_name, str(m.tof_bottom_mm)] + [f"{x:.4f}" for x in (*m.att, *m.vel, m.pos[2])] + e) + "\n")

    with Link.open(a.port, on_telem=on_telem) as link:
        tr.start()
        t0 = time.time()
        while time.time() - t0 < a.seconds:
            time.sleep(a.print_every)
            now = time.time()
            s, dt = tr.state(), now - t_last
            ms = 1e3 * np.array(tr.took or [np.nan])
            took += list(ms[-(tr.n - n0):]) if tr.n > n0 else []
            line = f"{(frames.received - r0) / dt:4.1f} frames/s in, {(tr.n - n0) / dt:4.1f} looked at, {np.median(ms):3.0f} ms each | "
            n0, r0, t_last = tr.n, frames.received, now
            c = 0 if tr.corners is None else int((tr.corners[1] > tr.conf).sum())
            if s is None:
                line += f"no position yet ({c} corners)"
            else:
                seen += 1
                line += (f"{-100 * s.p[0]:4.0f} cm in front, {100 * abs(s.p[1]):3.0f} cm {'right' if s.p[1] > 0 else 'left '}, "
                         f"{100 * abs(s.p[2]):3.0f} cm {'below' if s.p[2] > 0 else 'above'} the centre, heading {np.degrees(s.yaw):+4.0f} deg, "
                         f"{tr.filter.used} of {c} corners, +-{100 * s.std[:3].max():.0f} cm")
            print(line, flush=True)
        t = link.telem
    tr.close()
    frames.close()
    print(f"{tr.n} frames looked at in {time.time() - t0:.0f} s, broken {frames.bad}, {np.nanmedian(took):.0f} ms each (95 %: "
          f"{np.nanpercentile(took, 95):.0f} ms)" + ("" if t is None else f", battery {t.battery_mv / 1000:.2f} V"))


if __name__ == "__main__":
    main()
