"""Episode logic: hover, gate pass, miss, collision, rewards, randomisation."""
import numpy as np
import jax
import jax.numpy as jnp
import pytest

from stampfly_fpv import config, course as C
from stampfly_fpv.env import Env


@pytest.fixture(scope="module")
def env():
    return Env(config.load())


def test_hover_action_keeps_flying(env):
    s = env.reset(jax.random.PRNGKey(1))
    a = env.sticks_to_action(s.prev_action)
    step = jax.jit(env.step)
    z0 = float(s.body.pos[2])
    for _ in range(50):
        s, r, d, _ = step(s, a)
    assert not bool(d)
    assert abs(float(s.body.pos[2]) - z0) < 0.2


@pytest.mark.parametrize("v,w,expect", [(0.0, 0.0, "pass"), (0.2, -0.1, "pass"), (0.5, 0.0, "collide_or_miss")])
def test_gate_pass_and_miss(env, v, w, expect):
    s = env.reset(jax.random.PRNGKey(2))
    crs = s.course
    Rg = C.gate_rot(crs.yaw[0])
    p0 = crs.pos[0] + Rg @ jnp.array([-0.08, v, w])
    vel = Rg @ jnp.array([8.0, 0.0, 0.0])          # 16 cm per 20 ms: crosses the plane in one step
    s = s.replace(body=s.body.replace(pos=p0, vel=vel))
    s1, r, d, info = env.step(s, env.sticks_to_action(s.prev_action))
    if expect == "pass":
        assert bool(info["passed"]) and int(s1.outcome) == 1
        assert float(s1.gate_err[0]) == pytest.approx(np.hypot(v, w), abs=0.03)
        assert float(r) > 10 * (1 - np.hypot(v, w) / 0.3) - 1.0
    else:
        assert int(s1.outcome) in (2, 3) and float(r) < 0


def test_flying_beside_the_gate_is_a_miss(env):
    s = env.reset(jax.random.PRNGKey(3))
    crs = s.course
    Rg = C.gate_rot(crs.yaw[0])
    p0 = crs.pos[0] + Rg @ jnp.array([-0.08, 0.9, 0.0])
    s = s.replace(body=s.body.replace(pos=p0, vel=Rg @ jnp.array([8.0, 0.0, 0.0])))
    s1, *_ = env.step(s, env.sticks_to_action(s.prev_action))
    assert int(s1.outcome) == 3


def test_floor_is_a_collision(env):
    s = env.reset(jax.random.PRNGKey(4))
    s = s.replace(body=s.body.replace(pos=s.body.pos.at[2].set(-0.05)))
    s1, *_ = env.step(s, env.sticks_to_action(s.prev_action))
    assert int(s1.outcome) == 2


def test_state_frozen_after_done(env):
    s = env.reset(jax.random.PRNGKey(4))
    s = s.replace(body=s.body.replace(pos=s.body.pos.at[2].set(-0.05)))
    s1, *_ = env.step(s, env.sticks_to_action(s.prev_action))
    s2, r2, d2, _ = env.step(s1, jnp.ones(4))
    assert bool(d2) and float(r2) == 0.0
    np.testing.assert_allclose(np.asarray(s2.body.pos), np.asarray(s1.body.pos))


def test_progress_reward_sign(env):
    s = env.reset(jax.random.PRNGKey(5))
    Rg = C.gate_rot(s.course.yaw[0])
    s = s.replace(body=s.body.replace(pos=s.course.pos[0] + Rg @ jnp.array([-1.5, 0, 0]),
                                      vel=Rg @ jnp.array([2.0, 0, 0])))
    s = s.replace(prev_dist=jnp.linalg.norm(s.course.pos[0] - s.body.pos))
    _, r, _, _ = env.step(s, env.sticks_to_action(s.prev_action))
    assert float(r) > 0.1


def test_speed_above_the_limit_costs_reward():
    """reward.speed is off by default; with it on, flying faster than reward.speed_limit costs reward."""
    def reward(overrides, speed):
        e = Env(config.load(overrides=overrides))
        s = e.reset(jax.random.PRNGKey(5))
        Rg = C.gate_rot(s.course.yaw[0])
        s = s.replace(body=s.body.replace(pos=s.course.pos[0] + Rg @ jnp.array([-1.5, 0, 0]),
                                          vel=Rg @ jnp.array([speed, 0, 0])))
        s = s.replace(prev_dist=jnp.linalg.norm(s.course.pos[0] - s.body.pos))
        return float(e.step(s, e.sticks_to_action(s.prev_action))[1])
    on = ["reward.speed=1.0", "reward.speed_limit=1.0"]
    assert reward(on, 3.0) < reward([], 3.0) - 1.0        # about (3 - 1)^2 per step
    assert abs(reward(on, 0.8) - reward([], 0.8)) < 1e-4  # nothing below the limit


def test_randomized_domains_differ_and_stay_in_range():
    cfg = config.load()
    env = Env(cfg, randomize=True)
    doms = jax.vmap(env.sample_domain)(jax.random.split(jax.random.PRNGKey(0), 256))
    m = np.asarray(doms.vp.mass)
    assert m.min() >= cfg["randomize"]["mass"][0] and m.max() <= cfg["randomize"]["mass"][1]
    assert m.std() > 1e-3
    ht = np.asarray(doms.hover_thr)
    assert 0.35 < ht.min() and ht.max() < 0.95
    d = np.asarray(doms.control_delay_ticks)
    assert d.min() >= 1 and d.max() <= 12


def test_courses_inside_room():
    cfg = config.load(overrides=["course.num_gates=3"])
    keys = jax.random.split(jax.random.PRNGKey(0), 64)
    crs = jax.vmap(lambda k: C.sample(k, cfg["course"], True, cfg["randomize"]))(keys)
    half = np.asarray(cfg["course"]["room"][:2]) / 2
    assert np.all(np.abs(np.asarray(crs.pos[:, :3, :2])) <= half - 0.5)
    assert np.all(np.abs(np.asarray(crs.start_pos[:, :2])) <= half - 0.5)


def test_privileged_obs_shape(env):
    s = env.reset(jax.random.PRNGKey(0))
    assert env.privileged_obs(s).shape == (env.priv_dim(),)


def test_reset_is_trimmed_for_the_com_offset():
    cfg = config.load(overrides=["vehicle.com_offset=[0.006,-0.004,0.0]"])
    env = Env(cfg)
    s = env.reset(jax.random.PRNGKey(0))
    a = env.sticks_to_action(s.prev_action)
    for _ in range(25):
        s, *_ = env.step(s, a)
    from stampfly_fpv import vehicle as V
    eul = np.degrees(np.asarray(V.quat_to_euler(s.body.quat)))
    assert np.abs(eul[:2]).max() < 2.0
