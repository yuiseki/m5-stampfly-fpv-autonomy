"""A baked background (stampfly_fpv/background.py): cube maps on a grid of points in the first gate's frame (NED,
origin at the opening's centre, x through the gate), looked up by ray direction and blended between the nearest grid
points; the sim's own gate and table are drawn over it where they are nearer."""
import numpy as np
import jax
import jax.numpy as jnp
import pytest

from stampfly_fpv import background as B, config, course as C, render as Rn, vehicle as V
from stampfly_fpv.env import Env

FACE_RGB = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0],
                     [1.0, 1.0, 0.0], [0.0, 1.0, 1.0], [1.0, 0.0, 1.0]], np.float32)


def _flat_bg(depth=5.0, size=8, origin=(-1.0, -1.0, -1.5), shape=(3, 3, 3), step=0.5, scale_node=None):
    """Every grid point sees the same cube map: one colour per face, constant depth."""
    S = size
    col = np.broadcast_to(FACE_RGB[:, None, None], (6, S, S, 3))
    col = np.broadcast_to(col, (*shape, 6, S, S, 3)).copy()
    if scale_node is not None:                       # (i, j, k) -> brightness of that node
        for idx, s in scale_node.items():
            col[idx] *= s
    dep = np.full((*shape, 6, S, S), depth, np.float32)
    return B.Background.from_arrays(col, dep, origin=origin, step=step)


@pytest.mark.parametrize("face", range(6))
def test_direction_to_face_round_trip(face):
    rng = np.random.default_rng(face)
    for _ in range(20):
        u, v = rng.uniform(-0.95, 0.95, 2)
        d = B.face_dir(face, u, v)
        f, uu, vv = B.dir_to_face(jnp.asarray(d)[None])
        assert int(f[0]) == face
        assert float(uu[0]) == pytest.approx(u, abs=1e-5) and float(vv[0]) == pytest.approx(v, abs=1e-5)


def test_axis_directions_pick_the_documented_faces():
    # faces in order +x, -x, +y, -y, +z, -z (world NED axes)
    dirs = np.eye(3).repeat(2, 0) * np.array([1, -1] * 3)[:, None]
    f, _, _ = B.dir_to_face(jnp.asarray(dirs))
    assert list(np.asarray(f)) == [0, 1, 2, 3, 4, 5]


def test_lookup_returns_the_face_colour_and_depth():
    bg = _flat_bg()
    dirs = jnp.asarray(np.eye(3).repeat(2, 0) * np.array([1, -1] * 3)[:, None], jnp.float32)
    o = jnp.zeros((6, 3)) + jnp.array([-0.5, -0.5, -1.0])
    col, dep = B.lookup(bg, o, dirs)
    assert np.allclose(np.asarray(col), FACE_RGB, atol=1e-2)
    assert np.allclose(np.asarray(dep), 5.0, atol=1e-3)


def test_lookup_blends_between_grid_points():
    # node (0,0,0) is black, the others full brightness; halfway along x between node 0 and node 1 at y,z of node 0
    bg = _flat_bg(scale_node={(0, 0, 0): 0.0})
    d = jnp.array([[1.0, 0.0, 0.0]])
    at = lambda p: float(B.lookup(bg, jnp.asarray([p], jnp.float32), d)[0][0, 0])     # noqa: E731
    assert at([-1.0, -1.0, -1.5]) == pytest.approx(0.0, abs=1e-2)
    assert at([-0.75, -1.0, -1.5]) == pytest.approx(0.5, abs=2e-2)
    assert at([-0.5, -1.0, -1.5]) == pytest.approx(1.0, abs=1e-2)
    assert at([-5.0, -1.0, -1.5]) == pytest.approx(0.0, abs=1e-2)           # clamped to the grid


def test_save_and_load(tmp_path):
    bg = _flat_bg()
    p = tmp_path / "bg.npz"
    B.save(p, bg, meta={"room_to_gate": [[1, 0, 0, 0]]})
    bg2, meta = B.load(p)
    assert np.allclose(np.asarray(bg2.rgb, np.float32), np.asarray(bg.rgb, np.float32))
    assert np.allclose(bg2.origin, bg.origin) and float(bg2.step) == pytest.approx(float(bg.step))
    assert meta["room_to_gate"] == [[1, 0, 0, 0]]


def _look(env, eye, target):
    s = env.reset(jax.random.PRNGKey(0))
    d = target - eye
    d = d / np.linalg.norm(d)
    quat = V.euler_to_quat(0.0, np.arcsin(-d[2]), np.arctan2(d[1], d[0]))
    dom = s.domain.replace(cam_pos=s.domain.vp.com, cam_pitch=jnp.zeros(()), cam_roll=jnp.zeros(()),
                           fov_scale=jnp.ones(()))
    return s, dom, jnp.asarray(eye, jnp.float32), quat


def test_render_rays_uses_the_background_and_draws_the_gate_over_it():
    env = Env(config.load(overrides=["setup=cardboard_table_short"]))
    s, dom, _, _ = _look(env, np.zeros(3), np.ones(3))
    crs = s.course
    gp, R = np.asarray(crs.pos[0]), np.asarray(C.gate_rot(crs.yaw[0]))
    eye = gp - 0.9 * R[:, 0]
    cc = env.cfg["course"]
    bar = gp + R @ np.array([0.0, 0.0, -(cc["gate_inner"] / 2 + cc["gate_border"] / 2)])
    bg = _flat_bg(depth=5.0, origin=(-1.5, -1.5, -1.5), step=1.5)
    for target, want_bg in ((bar, False), (gp, True)):
        _, dom, o, quat = _look(env, eye, target)
        col, depth = Rn.render_rays(jnp.zeros((1, 2)), o, quat, dom, crs, env.boxes, env.room, bg=bg)
        col0, _ = Rn.render_rays(jnp.zeros((1, 2)), o, quat, dom, crs, env.boxes, env.room)
        if want_bg:     # through the opening: the background (the face the ray points into, times white balance)
            dw = (target - eye) / np.linalg.norm(target - eye)
            f, _, _ = B.dir_to_face(jnp.asarray(R.T @ dw)[None])     # the background is in the gate's frame
            assert np.allclose(np.asarray(col[0]), np.clip(FACE_RGB[int(f[0])] * np.asarray(dom.wb), 0, 1), atol=2e-2)
            assert float(depth[0]) == pytest.approx(5.0, abs=1e-2)
        else:           # the gate's bar is nearer than the background: drawn as without one
            assert np.allclose(np.asarray(col[0]), np.asarray(col0[0]), atol=1e-5)


def test_background_nearer_than_the_gate_hides_it():
    env = Env(config.load(overrides=["setup=cardboard_table_short"]))
    s, *_ = _look(env, np.zeros(3), np.ones(3))
    crs = s.course
    gp, R = np.asarray(crs.pos[0]), np.asarray(C.gate_rot(crs.yaw[0]))
    eye = gp - 0.9 * R[:, 0]
    cc = env.cfg["course"]
    bar = gp + R @ np.array([0.0, 0.0, -(cc["gate_inner"] / 2 + cc["gate_border"] / 2)])
    bg = _flat_bg(depth=0.3, origin=(-1.5, -1.5, -1.5), step=1.5)
    _, dom, o, quat = _look(env, eye, bar)
    _, depth = Rn.render_rays(jnp.zeros((1, 2)), o, quat, dom, crs, env.boxes, env.room, bg=bg)
    assert float(depth[0]) == pytest.approx(0.3, abs=1e-2)


def test_env_loads_the_background_and_the_student_sees_it(tmp_path):
    from stampfly_fpv.student import ObsBuilder as Renderer
    p = tmp_path / "bg.npz"
    B.save(p, _flat_bg(depth=50.0, origin=(-1.5, -1.5, -1.5), step=1.5))
    plain = Env(config.load(overrides=["setup=cardboard_table_short"]))
    env = Env(config.load(overrides=["setup=cardboard_table_short", f"course.background={p}"]))
    assert plain.background is None and env.background is not None
    s = env.reset(jax.random.PRNGKey(0))
    fi = {"back": jnp.asarray(0), "back_exposure": jnp.asarray(0)}
    img = np.asarray(Renderer(env).render_surrogate(s, fi, jax.random.PRNGKey(1)))
    img0 = np.asarray(Renderer(plain).render_surrogate(s, fi, jax.random.PRNGKey(1)))
    assert np.abs(img - img0).mean() > 0.05


def test_background_prob_switches_the_background_per_episode(tmp_path):
    from stampfly_fpv.student import ObsBuilder
    p = tmp_path / "bg.npz"
    B.save(p, _flat_bg(depth=50.0, origin=(-1.5, -1.5, -1.5), step=1.5))
    cfg = config.load(overrides=["setup=cardboard_table_short", f"course.background={p}",
                                 "randomize.background_prob=0.5"])
    env = Env(cfg, randomize=True)
    assert float(env.nominal_domain().use_bg) == 1.0
    doms = jax.jit(jax.vmap(env.sample_domain))(jax.random.split(jax.random.PRNGKey(5), 256))
    frac = float(np.asarray(doms.use_bg).mean())
    assert 0.35 < frac < 0.65
    # an episode without the background renders as if there were none
    plain = Env(config.load(overrides=["setup=cardboard_table_short"]), randomize=True)
    s = env.reset(jax.random.PRNGKey(0))
    s = s.replace(domain=s.domain.replace(use_bg=jnp.asarray(0.0)))
    fi = {"back": jnp.asarray(0), "back_exposure": jnp.asarray(0)}
    a = np.asarray(ObsBuilder(env).render_surrogate(s, fi, jax.random.PRNGKey(1)))
    b = np.asarray(ObsBuilder(plain).render_surrogate(s, fi, jax.random.PRNGKey(1)))
    assert np.allclose(a, b, atol=1e-5)
    # the other domain values do not change with background_prob
    env0 = Env(config.load(overrides=["setup=cardboard_table_short", f"course.background={p}"]), randomize=True)
    d0, d1 = env0.sample_domain(jax.random.PRNGKey(7)), env.sample_domain(jax.random.PRNGKey(7))
    assert np.allclose(d0.gate_rgb, d1.gate_rgb) and np.allclose(d0.wb, d1.wb) and float(d0.vp.mass) == float(d1.vp.mass)


def test_several_backgrounds_one_per_episode(tmp_path):
    """course.background as a list (for example the same room by day and by night): each episode draws one, the
    nominal domain uses the first."""
    from stampfly_fpv.student import ObsBuilder
    paths = []
    for i, scale in enumerate((0.2, 1.0)):
        bg = _flat_bg(depth=50.0, origin=(-1.5, -1.5, -1.5), step=1.5)
        bg = bg._replace(rgb=(bg.rgb.astype(jnp.float32) * scale).astype(jnp.uint8))
        p = tmp_path / f"bg{i}.npz"
        B.save(p, bg)
        paths.append(str(p))
    ov = ["setup=cardboard_table_short", f"course.background=[{paths[0]},{paths[1]}]"]
    env = Env(config.load(overrides=ov), randomize=True)
    assert int(env.nominal_domain().bg_index) == 0
    idx = np.asarray(jax.jit(jax.vmap(env.sample_domain))(jax.random.split(jax.random.PRNGKey(2), 200)).bg_index)
    assert set(idx.tolist()) == {0, 1} and 0.3 < idx.mean() < 0.7
    s = env.reset(jax.random.PRNGKey(0))
    fi = {"back": jnp.asarray(0), "back_exposure": jnp.asarray(0)}
    imgs = []
    for k in (0, 1):
        sk = s.replace(domain=s.domain.replace(bg_index=jnp.asarray(k, jnp.int32), use_bg=jnp.asarray(1.0)))
        imgs.append(np.asarray(ObsBuilder(env).render_surrogate(sk, fi, jax.random.PRNGKey(1))))
    assert imgs[1].mean() > imgs[0].mean() + 0.1                         # the second (bright) background is used
    # one background (a string) still works as before
    env1 = Env(config.load(overrides=["setup=cardboard_table_short", f"course.background={paths[1]}"]))
    assert int(env1.nominal_domain().bg_index) == 0
