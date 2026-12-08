"""scripts/shadow_vs_pose.py: the gate's bearing from camera poses, and whether the sticks follow it."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

spec = importlib.util.spec_from_file_location("svp", Path(__file__).parents[1] / "scripts" / "shadow_vs_pose.py")
svp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(svp)

# a camera looking along world +y (z up): x right = +x, y down = -z, z forward = +y
R_LOOK_Y = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])


def test_bearing_signs():
    cam = np.array([[0.0, -1.0, 0.77]] * 3)
    R = np.array([R_LOOK_Y] * 3)
    for gate, a, e in (((0.2, 0.0, 0.77), 1, 0), ((-0.2, 0.0, 0.77), -1, 0), ((0.0, 0.0, 1.0), 0, 1)):
        az, el, d = svp.bearings(cam[:1], R[:1], np.array(gate))
        assert np.sign(round(float(az[0]), 6)) == a and np.sign(round(float(el[0]), 6)) == e
    az, el, d = svp.bearings(cam[:1], R[:1], np.array([0.0, 0.0, 0.77]))
    assert float(d[0]) == pytest.approx(1.0)


def _case(stick_from_az, n=200, seed=0):
    rng = np.random.default_rng(seed)
    gate = np.array([0.0, 0.0, 0.77])
    poses, rows = {}, []
    for i in range(n):
        cam = np.array([rng.uniform(-0.3, 0.3), rng.uniform(-1.2, -0.6), rng.uniform(0.5, 1.0)])
        yaw = rng.uniform(-0.3, 0.3)                       # turn the camera about z
        c, s = np.cos(yaw), np.sin(yaw)
        R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ R_LOOK_Y
        poses[i] = (cam, R)
        az, el, _ = svp.bearings(cam[None], R[None], gate)
        st = stick_from_az(float(az[0]), float(el[0]), rng)
        rows.append({"frame": str(i), "stick_thr": st[0], "stick_roll": st[1], "stick_pitch": "0", "stick_yaw": st[2]})
    return svp.compare(rows, poses, gate)


def test_a_student_that_steers_to_the_gate_scores_high():
    res = _case(lambda az, el, rng: (0.5 + el, az, az))
    b = res["bands"][2]                                    # 0.9..1.5 m
    assert res["steps"] == 200 and b["steps"] > 20
    assert b["corr_az_yaw"] > 0.99 and b["corr_az_roll"] > 0.99 and b["corr_el_thr"] > 0.99
    assert b["agree_yaw"] == 1.0 and b["agree_roll"] == 1.0


def test_a_student_that_ignores_the_gate_scores_about_zero():
    res = _case(lambda az, el, rng: tuple(rng.uniform(-1, 1, 3)), n=2000)
    b = res["bands"][2]
    assert abs(b["corr_az_yaw"]) < 0.15 and abs(b["agree_yaw"] - 0.5) < 0.1


def test_frames_without_a_pose_are_left_out():
    res = svp.compare([{"frame": "7", "stick_thr": 0, "stick_roll": 0, "stick_pitch": 0, "stick_yaw": 0}], {}, np.zeros(3))
    assert res["steps"] == 0


def test_one_sided_bearings_do_not_inflate_the_agreement():
    """Gate always on the right and a student that always yaws right: the plain agreement is 1, but the balanced one
    (mean over the two sides) is not above 0.5, since there is nothing on the left to agree with."""
    rows, poses = [], {}
    rng = np.random.default_rng(3)
    for i in range(300):
        cam = np.array([rng.uniform(-0.6, -0.3), rng.uniform(-1.2, -0.6), 0.77])
        poses[i] = (cam, R_LOOK_Y)
        rows.append({"frame": str(i), "stick_thr": 0.5, "stick_roll": 0.2, "stick_pitch": 0, "stick_yaw": 0.2})
    b = svp.compare(rows, poses, np.array([0.0, 0.0, 0.77]))["bands"][2]
    assert b["agree_yaw"] == 1.0 and b["n_left"] == 0 and b["n_right"] > 20
    assert b["agree_yaw_balanced"] is None or b["agree_yaw_balanced"] <= 0.5
