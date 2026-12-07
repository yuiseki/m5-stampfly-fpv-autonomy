"""course.track: a course read from an FPVTrackside track (DB/JSON/Track.cs of FPVTracksideCore, MIT): the Gate
elements in file order, flown as a closed loop; Flag, Dive, Up and Wall elements and decorative ones are skipped."""
import json

import jax
import numpy as np
import pytest

from stampfly_fpv import config, course as C
from stampfly_fpv.env import Env


def _el(t, x, y, z, rot=0.0, scale=1.0, **kw):
    return {"ElementType": t, "X": x, "Y": y, "Z": z, "Rotation": rot, "Scale": scale, "Tilt": 0, "Roll": 0,
            "Visible": True, "Decorative": False, **kw}


@pytest.fixture
def track(tmp_path):
    # a triangle of gates, Y up (XNA); with track_scale 0.5 the gates sit 1 m apart around the origin
    els = [_el(1, 0.0, 0.0, -1.0, rot=90.0), _el(2, 5.0, 0.0, 5.0), _el(1, 1.0, 0.0, 1.0, rot=-45.0),
           _el(1, -1.0, 0.0, 1.0, rot=45.0), _el(5, 0.0, 0.0, 3.0), _el(1, 9.0, 0.0, 9.0, Decorative=True)]
    p = tmp_path / "t.json"
    p.write_text(json.dumps([{"Name": "tri", "TrackElements": els}]))
    return p


def test_load_track_maps_axes_and_skips_non_gates(track):
    pos, yaw = C.load_track(track, scale=0.5)
    assert pos.shape == (3, 3)
    # XNA (X, Y up, Z) -> NED (X, Z, -Y); the gate centre is the element's flight point (0, 1, 0) * Scale up
    assert np.allclose(pos[0], [0.0, -0.5, -0.5])
    assert np.allclose(pos[1], [0.5, 0.5, -0.5])
    assert np.allclose(pos[2], [-0.5, 0.5, -0.5])


def test_gates_face_the_way_the_loop_is_flown(track):
    pos, yaw = C.load_track(track, scale=0.5)
    n = len(pos)
    for i in range(n):
        normal = np.array([np.cos(yaw[i]), np.sin(yaw[i])])
        travel = pos[(i + 1) % n, :2] - pos[(i - 1) % n, :2]
        assert normal @ travel > 0
    # the normal is the element's local Z turned by Rotation about up: gate 0 (90 deg) faces along X (or against it)
    assert abs(abs(np.cos(yaw[0])) - 1.0) < 1e-6


def test_env_flies_the_track(track):
    cfg = config.load(overrides=[f"course.track={track}", "course.track_scale=0.5", "course.room=[4.0,4.0,2.4]"])
    env = Env(cfg)
    assert env.circuit and env.cfg["course"]["num_gates"] == 3
    s = env.reset(jax.random.PRNGKey(0))
    pos, _ = C.load_track(track, scale=0.5)
    assert np.allclose(np.asarray(s.course.pos[:3]), pos, atol=1e-6)
    assert int(s.course.num) == 3
    g0 = np.asarray(s.course.pos[0])
    R = np.asarray(C.gate_rot(s.course.yaw[0]))
    assert (R.T @ (np.asarray(s.course.start_pos) - g0))[0] < -0.3        # the start is in front of gate 0
    s2, *_ = jax.jit(env.step)(s, env.sticks_to_action(s.prev_action))
    assert np.isfinite(np.asarray(s2.body.pos)).all()
