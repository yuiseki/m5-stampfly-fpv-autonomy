"""The gate on a stand of another shape and size in every episode (setup=gate_on_stand)."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from stampfly_fpv import config, course as C, render as Rn, vehicle as V
from stampfly_fpv.env import Env
from stampfly_fpv.gate_filter import GateFilter

ONE = ["setup=gate_on_stand"]


def with_table(**kw):
    return config.load(overrides=ONE + [f"course.table.{k}={v}" for k, v in kw.items()])


@pytest.fixture(scope="module")
def many():
    env = Env(config.load(overrides=ONE), randomize=True)
    return env, jax.jit(jax.vmap(env.reset))(jax.random.split(jax.random.PRNGKey(0), 512))


def test_stands_differ_and_carry_the_gate(many):
    env, s = many
    st = np.asarray(s.course.stand)
    rnd, front, back, side, height, opened = st.T
    r = env.rc["stand"]
    assert 0.4 < rnd.mean() < 0.6
    assert np.allclose(front[rnd > 0.5], back[rnd > 0.5]) and np.allclose(front[rnd > 0.5], side[rnd > 0.5])
    q = rnd < 0.5
    for v, k in ((front, "front"), (back, "back"), (side, "side")):
        assert r[k][0] - 1e-6 <= v[q].min() and v[q].max() <= r[k][1] + 1e-6 and np.ptp(v[q]) > 0.8 * np.ptp(r[k])
    assert height.min() >= 0.40 - 1e-6 and height.max() <= 0.60 + 1e-6 and np.ptp(height) > 0.17
    assert (opened[rnd > 0.5] == 0).all() and set(opened[q].astype(int)) == {0, 1, 2, 3, 4}
    gz = -np.asarray(s.course.pos[:, 0, 2])
    assert np.abs(gz - (height + 0.205 + 0.053)).max() <= env.cc["gate_height_jitter"] + 1e-6


def test_no_episode_starts_in_a_collision(many):
    env, s = many
    assert not np.asarray(jax.jit(jax.vmap(env._collides))(s.body.pos, s.course)).any()


def _collides(cfg, rel):
    env = Env(cfg)
    s = env.reset(jax.random.PRNGKey(0))
    p = s.course.pos[0] + C.gate_rot(s.course.yaw[0]) @ jnp.asarray(rel, jnp.float32)
    return bool(env._collides(p, s.course))


def test_a_round_top_has_no_corners():
    top = 0.258 + 0.015                     # gate frame: the middle of the top's thickness
    rel = [-0.2, 0.2, top]                  # on the diagonal, 0.283 m out
    assert not _collides(with_table(shape="round", front=0.2, back=0.2, side=0.2), rel)
    assert _collides(with_table(shape="square", front=0.2, back=0.2, side=0.2), rel)
    assert _collides(with_table(shape="round", front=0.2, back=0.2, side=0.2), [-0.23, 0.0, top])


def test_a_c_shaped_table_has_no_legs_on_its_open_side():
    leg = [-0.12, 0.12, 0.45]                # just beside the front right leg
    assert _collides(with_table(shape="square", front=0.15, back=0.15, side=0.15), leg)
    assert _collides(with_table(shape="square", front=0.15, back=0.15, side=0.15, open_side="left"), leg)
    assert not _collides(with_table(shape="square", front=0.15, back=0.15, side=0.15, open_side="right"), leg)


def test_a_deep_table_is_in_the_way_in_front_of_the_gate_only():
    cfg = with_table(shape="square", front=0.5, back=0.1, side=0.3)
    assert _collides(cfg, [-0.45, 0.0, 0.24])
    assert not _collides(cfg, [0.30, 0.0, 0.24])
    assert not _collides(cfg, [-0.45, 0.0, 0.0])


@pytest.mark.parametrize("shape,hits_corner", [("round", False), ("square", True)])
def test_the_picture_shows_the_same_stand(shape, hits_corner):
    env = Env(with_table(shape=shape, front=0.2, back=0.2, side=0.2, leg=0.0))
    s = env.reset(jax.random.PRNGKey(0))
    dom = s.domain.replace(cam_pos=s.domain.vp.com, cam_pitch=jnp.asarray(-np.pi / 2), cam_roll=jnp.zeros(()))
    gz = float(s.course.pos[0, 2])
    for rel, on in (([-0.18, 0.18], hits_corner), ([-0.12, 0.12], True), ([-0.3, 0.0], False)):
        eye = s.course.pos[0] + C.gate_rot(s.course.yaw[0]) @ jnp.array([*rel, 0.0])
        _, depth = Rn.render_rays(jnp.zeros((1, 2)), eye, V.euler_to_quat(0.0, 0.0, 0.0), dom, s.course, env.boxes, env.room)
        assert float(depth[0]) == pytest.approx(0.258 if on else -gz, abs=2e-3)


def test_the_side_of_a_round_top_is_drawn():
    env = Env(with_table(shape="round", front=0.2, back=0.2, side=0.2))
    s = env.reset(jax.random.PRNGKey(0))
    dom = s.domain.replace(cam_pos=s.domain.vp.com, cam_pitch=jnp.zeros(()), cam_roll=jnp.zeros(()))
    eye = s.course.pos[0] + C.gate_rot(s.course.yaw[0]) @ jnp.array([-1.0, 0.0, 0.258 + 0.015])
    _, depth = Rn.render_rays(jnp.zeros((1, 2)), eye, V.euler_to_quat(0.0, 0.0, s.course.yaw[0]), dom, s.course, env.boxes, env.room)
    assert float(depth[0]) == pytest.approx(0.8, abs=2e-3)


def test_the_filter_knows_how_far_the_table_reaches():
    f = GateFilter(with_table(shape="square", front=0.5, back=0.1, side=0.3))
    assert f.over_stand(-0.55) and f.over_stand(0.0) and f.over_stand(0.2)
    assert not f.over_stand(-0.7) and not f.over_stand(0.3)
    g = GateFilter(config.load(overrides=["setup=cardboard_table_short_measured"]))
    assert g.over_stand(-0.26) and g.over_stand(0.26) and not g.over_stand(-0.28) and not g.over_stand(0.28)
    assert not GateFilter(config.load()).over_stand(0.0)          # a post


def test_the_measured_side_table_is_as_it_was():
    env = Env(config.load(overrides=["setup=cardboard_table_short_measured"]), randomize=True)
    s = env.reset(jax.random.PRNGKey(3))
    assert s.course.stand is None and env.boxes.shape == (7, 2, 3)


def test_corners_behind_the_table_edge_are_not_labelled():
    import sys
    sys.path.insert(0, str(config.ROOT / "scripts"))
    from train_corners import above_the_stand, hidden_by_the_stand
    from stampfly_fpv import gate_corners as GC
    cfg = with_table(shape="square", front=0.5, back=0.1, side=0.6)
    P, stand = jnp.asarray(GC.corner_points(cfg["course"]), jnp.float32), C.stand_dims(cfg["course"])
    high = hidden_by_the_stand(jnp.array([-1.1, 0.0, 0.0]), P, stand, 0.258, 0.03)
    low = np.asarray(hidden_by_the_stand(jnp.array([-1.1, 0.0, 0.40]), P, stand, 0.258, 0.03))
    assert not np.asarray(high).any()
    lowest = np.asarray(P[:, 2]) > 0.25
    assert low[lowest].all() and not low[np.asarray(P[:, 2]) < 0].any()
    assert float(above_the_stand(jnp.array([-0.3, 0.0, 0.5]), stand, 0.258)[2]) == pytest.approx(0.218)
    assert float(above_the_stand(jnp.array([-0.9, 0.0, 0.5]), stand, 0.258)[2]) == pytest.approx(0.5)
