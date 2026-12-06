#!/usr/bin/env python3
"""Calibrate the XIAO's lens from a recording of a checkerboard (checkerboard.py on a screen, record.py --passive):

    calibrate.py <recording dir> <out.json> [--step 4] [--inner 9x6] [--per-cell 2]

Every --step-th frame of <rec>/xiao.mjpeg is searched for the board (cv2.findChessboardCornersSB). The views are
ordered sharpest first (variance of the Laplacian inside the board), spread over the frame (xcam/lens.pick_views),
fitted, and views worse than 3 x the median error dropped before the final fit. Writes the intrinsics and the
frames used to <out.json>.
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from xcam.lens import fit, pick_views  # noqa: E402
from xcam.record import read_raw  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rec", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--step", type=int, default=4)
    ap.add_argument("--inner", default="9x6")
    ap.add_argument("--per-cell", type=int, default=2)
    ap.add_argument("--aspect", type=float, default=1.0,
                    help="a square's width / height on the screen (room TV, 16:9 panel at 4096x2160: (16/4096)/(9/2160) = 0.938)")
    a = ap.parse_args()
    inner = tuple(int(v) for v in a.inner.split("x"))
    raw = read_raw(a.rec / "xiao.raw.tsv")
    blob = open(a.rec / "xiao.mjpeg", "rb")
    found, size = [], None
    for i in range(0, len(raw), a.step):
        r = raw[i]
        blob.seek(r["offset"])
        img = cv2.imdecode(np.frombuffer(blob.read(r["size"]), np.uint8), cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        size = (img.shape[1], img.shape[0])
        ok, c = cv2.findChessboardCornersSB(img, inner, flags=cv2.CALIB_CB_NORMALIZE_IMAGE)
        if not ok:
            continue
        c = c.reshape(-1, 2)
        x0, y0 = np.maximum(c.min(0).astype(int), 0); x1, y1 = c.max(0).astype(int)
        sharp = float(cv2.Laplacian(img[y0:y1 + 1, x0:x1 + 1], cv2.CV_64F).var())
        found.append((sharp, i, c))
    print(f"searched {len(range(0, len(raw), a.step))} frames, board in {len(found)}")
    found.sort(key=lambda f: -f[0])
    views = [f[2] for f in found]
    picked = pick_views(views, size, per_cell=a.per_cell, cols=inner[0])
    use = [found[k] for k in picked]
    r = fit([u[2] for u in use], size, inner, a.aspect)
    med = float(np.median(r["per_view_px"]))
    keep = [u for u, e in zip(use, r["per_view_px"]) if e <= 3 * med]
    if len(keep) < len(use):
        print(f"dropped {len(use) - len(keep)} views over {3 * med:.2f} px")
        r = fit([u[2] for u in keep], size, inner, a.aspect)
    r["frames"] = [u[1] for u in keep]
    r["recording"] = str(a.rec)
    r["model"] = "opencv k1 k2 p1 p2 (k3 fixed 0)"
    a.out.write_text(json.dumps(r, indent=1) + "\n")
    print(f"{r['n_views']} views: fx {r['fx']:.1f} fy {r['fy']:.1f} cx {r['cx']:.1f} cy {r['cy']:.1f} "
          f"dist {np.round(r['dist'], 4).tolist()} rms {r['rms_px']:.3f} px (worst view {max(r['per_view_px']):.3f}) "
          f"HFOV {r['hfov_deg']:.1f} deg")


if __name__ == "__main__":
    main()
