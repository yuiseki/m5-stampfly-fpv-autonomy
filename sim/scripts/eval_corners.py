"""Score a corner network on real camera frames whose poses are known.

The frames file has one JSON object per line: image (path), p (3) and R (3x3) of the camera in the gate frame
(gate_corners.py), set (a name to group by). The poses come from registering the frames in a photogrammetry model of
the room, so nothing is annotated by hand, and the network must not have been trained on them. For every set:

  recall   corners in view found within --near px          err   median error of those [px, VGA]
  false    detections with no corner within 2 x --near px, per image
  fix      images that give a position (gate_corners.robust_pose with the roll, pitch and first heading of the known
           pose disturbed by --attitude-noise deg, as the vehicle's own would be)
  pos      error of that position [cm]: median / 90th / 99th percentile, and lateral, vertical and along the gate

  python scripts/eval_corners.py --net checkpoints/corners/corners.pkl --frames frames.jsonl [--sheet out.jpg]
"""
import argparse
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


def small_rot(v):
    return cv2.Rodrigues(np.asarray(v, float))[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--net", required=True)
    ap.add_argument("--frames", required=True)
    ap.add_argument("--conf", type=float, default=0.4)
    ap.add_argument("--near", type=float, default=8.0)
    ap.add_argument("--attitude-noise", type=float, default=1.5)
    ap.add_argument("--sheet")
    ap.add_argument("--out-json")
    ap.add_argument("--override", action="append", default=["setup=cardboard_table_short_measured"])
    a = ap.parse_args()
    cfg = config.load(overrides=a.override)
    cam, P = cfg["camera"], GC.corner_points(cfg["course"])
    ck = pickle.load(open(a.net, "rb"))
    net = GC.CornerNet(width=ck["width"])
    find = jax.jit(lambda x: GC.decode(jax.nn.sigmoid(net.apply(ck["params"], x)), cam))
    rng, sets, tiles = np.random.default_rng(0), {}, {}
    for line in open(a.frames):
        f = json.loads(line)
        p, R = np.array(f["p"]), np.array(f["R"])
        if p[0] > -0.12:
            continue                                     # at or behind the gate: its front face is not in view
        truth, z = GC.project(P, p, R, cam)
        vis = (z > 0) & (truth[:, 0] > 0) & (truth[:, 0] < 639) & (truth[:, 1] > 0) & (truth[:, 1] < 479)
        bgr = jpeg_strict.decode_bgr(Path(f["image"]).read_bytes())
        if bgr is None:
            continue                                     # a broken frame: the flight tool drops it too
        x = cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), (320, 240), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
        uv, conf = (np.asarray(v) for v in find(jnp.asarray(x)))
        hit = conf > a.conf
        e = np.linalg.norm(uv - truth, axis=1)
        good = hit & vis & (e < a.near)
        n = np.radians(a.attitude_noise) * rng.normal(size=2)
        Rn = small_rot([0, n[0], 0]) @ small_rot([n[1], 0, 0]) @ R
        y0 = np.radians(5) * rng.normal()
        r = GC.robust_pose(uv, hit, P, lambda y: small_rot([0, 0, y]) @ Rn, cam, yaw0=y0)
        rec = dict(vis=vis.sum(), good=good.sum(), false=(hit & ~(vis & (e < 2 * a.near))).sum(), err=e[good].tolist(),
                   dp=None if r is None else (r[0] - p).tolist(), n=int(vis.sum()), d=-p[0])
        sets.setdefault(f["set"], []).append(rec)
        t = tiles.setdefault(f["set"], [])
        t.append((bgr, truth, uv, hit, r is None, None if r is None else np.linalg.norm(r[0] - p)))
    res = {}
    print(f"{'set':16s} images recall false/img  err   fix   fix(>=4 in view)  pos cm 50/90/99      u / v / w median")
    for k, v in sets.items():
        seen = [r for r in v if r["n"] >= 4]
        D = np.array([r["dp"] for r in v if r["dp"] is not None]).reshape(-1, 3) * 100
        E = np.linalg.norm(D, axis=1) if len(D) else np.array([np.nan])
        q = dict(images=len(v), recall=float(sum(r["good"] for r in v) / max(1, sum(r["vis"] for r in v))),
                 false=float(np.mean([r["false"] for r in v])), err=float(np.median(sum([r["err"] for r in v], []) or [np.nan])),
                 fix=len(D) / len(v), fix4=float(np.mean([r["dp"] is not None for r in seen])) if seen else float("nan"),
                 pos=np.percentile(E, [50, 90, 99]).tolist(), axis=np.median(np.abs(D), 0).tolist() if len(D) else [])
        res[k] = q
        print(f"{k:16s} {q['images']:5d}  {q['recall']:.3f}  {q['false']:.2f}    {q['err']:.1f}  {q['fix']:.2f}  {q['fix4']:.2f}"
              f"            " + " / ".join(f"{x:.1f}" for x in q["pos"]) + "      " + " / ".join(f"{x:.1f}" for x in q["axis"]))
    if a.out_json:
        Path(a.out_json).write_text(json.dumps(res, indent=1))
    if a.sheet:
        rows = []
        for k, t in tiles.items():
            row = []
            for i in np.linspace(0, len(t) - 1, 6).astype(int):
                g, truth, uv, hit, none, d = t[i]
                g = g.copy()
                for q in truth:
                    if 0 < q[0] < 640 and 0 < q[1] < 480:
                        cv2.circle(g, tuple(int(c) for c in q), 9, (0, 255, 0), 2)
                for q, h in zip(uv, hit):
                    if h:
                        cv2.drawMarker(g, tuple(int(c) for c in q), (0, 0, 255), cv2.MARKER_CROSS, 16, 2)
                cv2.putText(g, "no fix" if none else f"{100 * d:.1f} cm", (8, 28), 0, 0.9, (0, 255, 255), 2)
                row.append(cv2.resize(g, (320, 240)))
            rows.append(np.hstack(row))
        cv2.imwrite(a.sheet, np.vstack(rows))


if __name__ == "__main__":
    main()
