"""Gate corners: where they fall in the image, decoding them from heatmaps, and the position they give."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from stampfly_fpv import config, course as C, gate_corners as GC, render as Rn
from stampfly_fpv.env import Env

CFG = config.load(overrides=["setup=cardboard_table_short_measured"])
CAM = CFG["camera"]


def _rot(yaw, pitch, roll):
    """Camera (x right, y down, z forward) -> gate frame (u through the gate, v right, w down)."""
    cy, sy, cp, sp, cr, sr = (f(a) for a in (yaw, pitch, roll) for f in (np.cos, np.sin))
    fwd = np.array([cy * cp, sy * cp, -sp])
    right0 = np.array([-sy, cy, 0.0])
    down0 = np.cross(fwd, right0)
    right = cr * right0 + sr * down0
    return np.stack([right, np.cross(fwd, right), fwd], 1)


def test_corners_are_the_front_faces_inner_then_outer():
    P = GC.corner_points(CFG["course"])
    h, o, d = 0.205, 0.205 + 0.053, 0.024
    assert P.shape == (8, 3) and np.allclose(P[:, 0], -d)
    assert np.allclose(P[0, 1:], [-h, -h]) and np.allclose(P[2, 1:], [h, h])       # top left, bottom right
    assert np.allclose(P[4, 1:], [-o, -o]) and np.allclose(P[7, 1:], [-o, o])


def test_projection_agrees_with_the_renderer():
    """The rendered image changes from gate to not-gate across the projected inner corner."""
    env = Env(CFG)
    s = env.reset(jax.random.PRNGKey(0))
    dom = s.domain.replace(cam_pos=s.domain.vp.com, cam_pitch=jnp.zeros(()), cam_roll=jnp.zeros(()))
    Rg = np.asarray(C.gate_rot(s.course.yaw[0]))
    p, R = np.array([-0.8, 0.06, 0.05]), _rot(0.05, -0.04, 0.06)
    uv, z = GC.project(GC.corner_points(CFG["course"]), p, R, CAM)
    assert (z > 0).all()
    Rw = Rg @ R
    q = GC.rot_to_quat(np.stack([Rw[:, 2], Rw[:, 0], Rw[:, 1]], 1))
    c = uv[:4].mean(0)
    pts = []
    for i in range(4):
        out = (uv[i] - c) / np.linalg.norm(uv[i] - c)
        pts.append(np.round(uv[i] + 4 * out).astype(int))
        pts.append(np.round(uv[i] - 16 * out).astype(int))
    pts = np.asarray(pts)
    xy = Rn.pixel_rays(CAM, 640, 480)[pts[:, 1] * 640 + pts[:, 0]]
    _, depth = Rn.render_rays(xy, jnp.asarray(np.asarray(s.course.pos[0]) + Rg @ p, jnp.float32),
                              jnp.asarray(q, jnp.float32), dom, s.course, env.boxes, env.room)
    depth = np.asarray(depth)
    for i in range(4):
        assert depth[2 * i] < 1.2 < depth[2 * i + 1] + 0.05       # frame outside the corner; room inside,
        #                                                     past the bars' inner sides (0.048 m deep)


def test_heatmap_round_trip_is_subpixel():
    uv = np.array([[100.3, 50.7], [500.2, 60.1], [480.9, 400.4], [110.0, 390.6], [-20.0, 30.0], [630.0, 470.0],
                   [320.0, 240.0], [320.0, 500.0]])
    hm = GC.make_heatmaps(jnp.asarray(uv), (120, 160), CAM)
    out, conf = GC.decode(hm)
    vis = np.array([1, 1, 1, 1, 0, 1, 1, 0], bool)
    assert (np.asarray(conf)[vis] > 0.8).all() and (np.asarray(conf)[~vis] < 0.2).all()
    assert np.abs(np.asarray(out)[vis] - uv[vis]).max() < 0.3


def test_position_from_corners_with_the_attitude_known():
    P = GC.corner_points(CFG["course"])
    p, R = np.array([-0.6, 0.09, -0.07]), _rot(0.1, -0.12, 0.08)
    uv, _ = GC.project(P, p, R, CAM)
    use = np.array([1, 1, 0, 0, 0, 1, 0, 0], bool)                       # three corners are enough
    est, res = GC.position_from_corners(uv, use, P, R, CAM)
    assert np.allclose(est, p, atol=1e-4) and res < 1e-2


def test_position_and_heading_from_corners_with_roll_and_pitch_known():
    P = GC.corner_points(CFG["course"])
    p, yaw = np.array([-0.5, -0.12, 0.05]), 0.17
    uv, _ = GC.project(P, p, _rot(yaw, -0.1, 0.05), CAM)
    use = np.ones(8, bool)
    est, y, res = GC.pose_from_corners(uv, use, P, lambda a: _rot(a, -0.1, 0.05), CAM, yaw0=0.0)
    assert np.allclose(est, p, atol=1e-3) and y == pytest.approx(yaw, abs=1e-3) and res < 0.05


def test_one_wrong_corner_is_left_out():
    P = GC.corner_points(CFG["course"])
    p = np.array([-0.7, 0.05, 0.0])
    rot = lambda a: _rot(a, -0.05, 0.0)                                  # noqa: E731
    uv, _ = GC.project(P, p, rot(0.05), CAM)
    uv = uv + np.random.default_rng(0).normal(0, 0.7, uv.shape)
    uv[1] += [40, -25]
    est, y, use, res = GC.robust_pose(uv, np.ones(8, bool), P, rot, CAM, yaw0=0.0)
    assert not use[1] and use.sum() >= 6 and np.linalg.norm(est - p) < 0.03


def test_too_few_corners_give_no_pose():
    P = GC.corner_points(CFG["course"])
    use = np.zeros(8, bool)
    use[:2] = True
    assert GC.robust_pose(np.zeros((8, 2)), use, P, lambda a: _rot(a, 0, 0), CAM, yaw0=0.0) is None


def test_one_image_gives_the_same_as_in_a_batch():
    """GroupNorm takes the first axis for the batch: without one it would normalise over other axes."""
    net = GC.CornerNet(width=16)
    x = jax.random.uniform(jax.random.PRNGKey(1), (2, 240, 320, 3))
    p = jax.jit(net.init)(jax.random.PRNGKey(0), x)
    apply = jax.jit(net.apply)
    both, one = apply(p, x), apply(p, x[0])
    assert one.shape == (120, 160, 8) and np.allclose(both[0], one, atol=1e-3)


def test_print_stays_on_the_frame():
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from train_corners import print_on_frame
    pts = jnp.array([[-0.035, 0.0, 0.24], [-0.035, 0.24, 0.1], [-0.035, 0.0, 0.0], [0.6, 0.0, 0.24], [-0.035, 0.0, 0.31], [-0.2, 0.24, 0.1]])
    plain = jnp.array([0.5, 0.4, 0.3])
    for i in range(5):
        out = print_on_frame(jax.random.PRNGKey(i), jnp.tile(plain, (6, 1)), pts, plain, 0.205, 0.275, 0.035)
        assert (np.abs(np.asarray(out - plain)).max(1) > 1e-6).tolist() == [True, True, False, False, False, False]


def test_a_lap_is_seen_from_the_side_too():
    """The pictures of a lap were missing: from 0.5 m in front of the gate the network had learned 0.35 m to the side at most."""
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from train_corners import sample_loop_pose
    p, R = jax.jit(jax.vmap(lambda k: sample_loop_pose(k, 0.86)))(jax.random.split(jax.random.PRNGKey(0), 2000))
    p, R = np.asarray(p), np.asarray(R)
    side = np.degrees(np.arctan2(np.abs(p[:, 1]), -p[:, 0]))
    assert (p[:, 0] < 0).all() and (side > 60).mean() > 0.15 and (side < 20).mean() > 0.15
    to = -p / np.linalg.norm(p, axis=1, keepdims=True)
    off = np.degrees(np.arccos(np.clip(np.einsum("ni,ni->n", R[:, :, 2], to), -1, 1)))
    assert np.median(off) < 30 and off.max() > 40                      # towards the gate, often with only a part of it in view
