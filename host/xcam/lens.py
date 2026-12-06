"""Lens calibration of the XIAO from checkerboard views (tools/calibrate.py).

board_points(): the board's corners in board units (one square = 1; the scale does not matter for the intrinsics).
pick_views(): spread the views over the frame: bins by the board's centre (4 x 3), size (3) and tilt (2), keeps the
  first per_cell views of each bin (the caller orders them, e.g. sharpest first).
fit(): OpenCV's standard model (k1, k2, p1, p2, k3) with k3 fixed at 0, and the per-view error.
"""
import cv2
import numpy as np


def board_points(inner, aspect=1.0):
    """aspect: a square's width / height as shown (a screen whose pixels are not square stretches the board)."""
    cols, rows = inner
    g = np.zeros((cols * rows, 3), np.float32)
    g[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2)
    g[:, 0] *= aspect
    return g


def pick_views(views, size, per_cell=2, cols=9):
    w, h = size
    cells, picked = {}, []
    for i, v in enumerate(views):
        c = v.mean(0)
        span = (v.max(0) - v.min(0)) / np.array([w, h])
        # tilt: ratio of the board's two diagonals in the image (1 = seen square on); corners run cols per row
        d1 = np.linalg.norm(v[-1] - v[0]); d2 = np.linalg.norm(v[-cols] - v[cols - 1])
        tilt = abs(np.log(max(d1, 1e-6) / max(d2, 1e-6))) > 0.12
        key = (min(int(c[0] / w * 4), 3), min(int(c[1] / h * 3), 2), min(int(span.max() * 3), 2), tilt)
        if cells.get(key, 0) < per_cell:
            cells[key] = cells.get(key, 0) + 1
            picked.append(i)
    return picked


def fit(views, size, inner, aspect=1.0):
    obj = board_points(inner, aspect)
    objs = [obj] * len(views)
    imgs = [np.asarray(v, np.float32).reshape(-1, 1, 2) for v in views]
    rms, K, dist, rv, tv = cv2.calibrateCamera(objs, imgs, size, None, None, flags=cv2.CALIB_FIX_K3)
    per = []
    for o, im, r, t in zip(objs, imgs, rv, tv):
        p, _ = cv2.projectPoints(o, r, t, K, dist)
        per.append(float(np.sqrt(np.mean(np.sum((p - im) ** 2, axis=2)))))
    return {"fx": float(K[0, 0]), "fy": float(K[1, 1]), "cx": float(K[0, 2]), "cy": float(K[1, 2]),
            "dist": [float(x) for x in dist.ravel()[:5]], "rms_px": float(rms), "per_view_px": per,
            "hfov_deg": float(2 * np.degrees(np.arctan(size[0] / 2 / K[0, 0]))), "size": list(size), "n_views": len(views), "board_aspect": aspect}
