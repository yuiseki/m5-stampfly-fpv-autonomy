"""Lens calibration from checkerboard views (xcam/lens.py): python3 -m pytest host/tests -q"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from xcam.lens import board_points, fit, pick_views  # noqa: E402

K = np.array([[400.0, 0, 322], [0, 401.0, 236], [0, 0, 1]])
DIST = np.array([-0.12, 0.03, 0, 0, 0])


def synthetic_views(n=25, seed=1, aspect=1.0):
    import cv2
    rng = np.random.default_rng(seed)
    obj = board_points((9, 6), aspect)
    views = []
    while len(views) < n:
        rvec = rng.normal(0, 0.35, 3)
        tvec = np.array([rng.uniform(-8, 0), rng.uniform(-5, 0), rng.uniform(7, 14)])  # board origin is a corner
        img, _ = cv2.projectPoints(obj, rvec, tvec, K, DIST)
        img = img.reshape(-1, 2)
        if img.min() > 5 and img[:, 0].max() < 635 and img[:, 1].max() < 475:
            views.append(img + rng.normal(0, 0.1, img.shape))
    return views


def test_fit_recovers_focal_length_and_distortion():
    r = fit(synthetic_views(), (640, 480), (9, 6))
    assert abs(r["fx"] - 400) < 2 and abs(r["fy"] - 401) < 2
    assert abs(r["dist"][0] + 0.12) < 0.02
    assert r["rms_px"] < 0.3


def test_pick_views_spreads_over_the_frame():
    views = synthetic_views(60)
    picked = pick_views(views, (640, 480), per_cell=1)
    xcell = lambda v: int(v.mean(0)[0] / 640 * 4)
    assert len(picked) < len(views)
    assert {xcell(views[i]) for i in picked} == {xcell(v) for v in views}  # every column of the frame still covered


def test_a_stretched_board_shows_up_as_unequal_focal_lengths_unless_given():
    # the room TV shows 4096 x 2160 on a 1.210 x 0.680 m panel: a square is 0.938 times as wide as it is tall
    views = synthetic_views(aspect=0.938)
    wrong = fit(views, (640, 480), (9, 6))
    right = fit(views, (640, 480), (9, 6), aspect=0.938)
    assert wrong["fx"] / wrong["fy"] < 0.96
    assert abs(right["fx"] - 400) < 2 and abs(right["fy"] - 401) < 2
