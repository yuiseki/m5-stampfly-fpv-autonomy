"""Run the corner network and the gate filter over a recorded flight, as they would have run in the air.

Needs a flight log of fly_policy.py, the recording of record.py made during it, and optionally the photogrammetry
poses of that flight's frames (the frames file of eval_corners.py, with "wall" in each line) to score against.

  python scripts/replay_filter.py --log flights/<t>-policy.csv --rec <recording>/xiao --net checkpoints/corners/corners.pkl
         [--frames frames.jsonl --set <name>] [--out-csv est.csv]
"""
import argparse
import csv
import json
import pickle
import sys
from pathlib import Path

import cv2
import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from stampfly_fpv import config, gate_corners as GC, jpeg_strict  # noqa: E402
from stampfly_fpv.gate_filter import GateFilter, body_rot, camera_rot  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", required=True)
    ap.add_argument("--rec", required=True)
    ap.add_argument("--net", required=True)
    ap.add_argument("--frames")
    ap.add_argument("--set")
    ap.add_argument("--conf", type=float, default=0.4)
    ap.add_argument("--camera-latency", type=float, default=0.040, help="[s] arrival minus capture, relative to telemetry")
    ap.add_argument("--out-csv")
    ap.add_argument("--map-positions", help="JSON lines {wall, p}: the camera's position in the gate frame from pictures "
                    "matched against a map of the room, wall = when the picture arrived")
    ap.add_argument("--map-late", type=float, default=0.2, help="[s] the matching takes")
    ap.add_argument("--no-corners", action="store_true", help="after the start, as if the gate's corners were never found")
    ap.add_argument("--override", action="append", default=["setup=cardboard_table_short_measured"])
    a = ap.parse_args()
    cfg = config.load(overrides=a.override)
    cam = cfg["camera"]
    ck = pickle.load(open(a.net, "rb"))
    net = GC.CornerNet(width=ck["width"])
    find = jax.jit(lambda x: GC.decode(jax.nn.sigmoid(net.apply(ck["params"], x)), cam))
    num = lambda r, *k: np.array([float(r[q]) for q in k])                       # noqa: E731
    tel = [r for r in csv.DictReader(open(a.log)) if r["phase"] in ("hold", "policy")]
    t0, t1 = float(tel[0]["wall"]), float(tel[-1]["wall"])
    pol = next((float(r["wall"]) for r in tel if r["phase"] == "policy"), t1)
    off = json.load(open(a.rec + ".meta.json"))["mono_to_wall_ns_start"]
    mj, ev = open(a.rec + ".mjpeg", "rb"), []
    for line in open(a.rec + ".raw.tsv"):
        q = line.rstrip("\n").split("\t")
        if len(q) == 8 and q[0].isdigit():
            w = (off + int(q[7])) / 1e9
            if t0 < w < t1:
                ev.append((w, 1, q))
    ev += [(float(r["wall"]), 0, r) for r in tel]
    if a.map_positions:
        ev += [(q["wall"] + a.map_late, 2, q) for q in map(json.loads, open(a.map_positions)) if t0 < q["wall"] < t1]
    truth = []
    if a.frames:
        truth = [f for f in map(json.loads, open(a.frames)) if f["set"] == a.set and t0 < f.get("wall", 0) < t1]
    f, rows, bad, n, used = GateFilter(cfg), [], 0, 0, []
    for w, kind, d in sorted(ev, key=lambda e: e[:2]):
        if kind == 0:
            f.telemetry(w, num(d, "roll", "pitch", "yaw"), num(d, "vx", "vy", "vz"), -float(d["z"]),
                        tof=float(d["tof_mm"]) / 1000.0)
            continue
        if kind == 2:
            f.position(d["wall"] - a.camera_latency, d["p"])
            continue
        mj.seek(int(d[0]))
        bgr = jpeg_strict.decode_bgr(mj.read(int(d[1])))
        n += 1
        if bgr is None:
            bad += 1
            continue
        x = cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), (320, 240), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
        uv, conf = (np.asarray(v) for v in find(jnp.asarray(x)))
        tc = w - a.camera_latency
        f.frame(tc, uv, (conf > a.conf) & (not (a.no_corners and f.ready and w > pol)))
        if f.ready:
            used.append(f.used)
            s = f.state(tc)
            att = f._at(tc)[1]
            c = s.p + body_rot(att[0], att[1], s.yaw) @ f.off
            rows.append([w - pol, *s.p, *s.v, np.degrees(s.yaw), *np.degrees(f.mount), f.x[9], f.used, s.age, *c, *s.std[:3], w])
    if not rows:
        print("the filter never started")
        return
    A = np.array(rows)
    print(f"{n} frames, {bad} broken, running from {A[0, 0]:+.1f} s; corners used per frame: "
          + " ".join(f"{k}:{np.mean(np.array(used) == k):.0%}" for k in range(9)))
    print(f"height of the floor under the vehicle at the end {f.floor:+.2f} m" + ("" if f.stepped < 0 else f", last step at {f.stepped - pol:+.1f} s"))
    print(f"camera mount pitch {A[-1, 8]:.1f} roll {A[-1, 9]:.1f} deg, flow scale {A[-1, 10]:.2f}")
    if truth:
        tw = np.array([q["wall"] for q in truth])
        tp = np.array([q["p"] for q in truth])
        i = np.array([np.argmin(np.abs(A[:, -1] - w)) for w in tw])
        ok = np.abs(A[i, -1] - tw) < 0.005
        e = (A[i, 13:16] - tp)[ok] * 100
        d = -tp[ok, 0]
        for name, m in (("all", d > -9), ("beyond 0.6 m", d > 0.6), ("0.3 to 0.6 m", (d > 0.3) & (d <= 0.6)), ("under 0.3 m", d <= 0.3)):
            if m.any():
                r = np.linalg.norm(e[m], axis=1)
                print(f"{name:13s} n {m.sum():3d}  error cm: median {np.median(r):.1f} p90 {np.percentile(r, 90):.1f} max {r.max():.1f}"
                      f"   bias u/v/w {' '.join(f'{x:+.1f}' for x in e[m].mean(0))}   std {' '.join(f'{x:.1f}' for x in e[m].std(0))}")
    if a.out_csv:
        with open(a.out_csv, "w", newline="") as g:
            c = csv.writer(g)
            c.writerow("t_policy,u,v,w,vu,vv,vw,yaw_deg,mount_pitch_deg,mount_roll_deg,flow_scale,used,age,cam_u,cam_v,cam_w,sd_u,sd_v,sd_w,wall".split(","))
            c.writerows([[f"{x:.5f}" for x in r] for r in rows])


if __name__ == "__main__":
    main()
