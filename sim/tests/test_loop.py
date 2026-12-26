"""One gate flown round and round (course.loop): through it, round its side, back in front, and through again."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from stampfly_fpv import config, course as C, vehicle as V
from stampfly_fpv.env import Env


@pytest.fixture(scope="module")
def env():
    return Env(config.load(overrides=["setup=loop_one_gate", "course.laps=3"]), randomize=False)


def put(env, s, rel, vel=(0.0, 0.0, 0.0), yaw=0.0):
    """The vehicle at rel in the gate frame, its heading relative to the gate."""
    Rg = C.gate_rot(s.course.yaw[0])
    p = s.course.pos[0] + Rg @ jnp.asarray(rel, jnp.float32)
    return s.replace(body=s.body.replace(pos=p, vel=Rg @ jnp.asarray(vel, jnp.float32),
                                         quat=V.euler_to_quat(0.0, 0.0, s.course.yaw[0] + yaw)),
                     prev_dist=env.loop_dist(jnp.asarray(rel, jnp.float32), rel[0] >= 0))


def hover(env, s):
    return env.sticks_to_action(jnp.array([s.domain.hover_thr, 0.0, 0.0, 0.0]))


def test_the_way_round_gets_shorter_all_along(env):
    R = env.loop_radius
    way = [(0.05, 0, 0), (0.4, 0.2 * R, 0), (0.4, 0.8 * R, 0), (0.01, R, 0), (-0.01, R, 0), (-0.4, 0.8 * R, 0), (-0.4, 0, 0), (-0.05, 0, 0)]
    d = [float(env.loop_dist(jnp.array(p), p[0] >= 0)) for p in way]
    assert d[0] == pytest.approx(2 * R, abs=0.02) and d[-1] == pytest.approx(0.05, abs=1e-3)
    assert d[3] == pytest.approx(d[4], abs=0.03) and d[2] < d[0] and all(a > b - 1e-6 for a, b in zip(d[2:], d[3:]))


def test_a_pass_goes_on_to_the_next_lap_without_a_penalty(env):
    s = put(env, env.reset(jax.random.PRNGKey(0)), (-0.005, 0, 0), (0.8, 0, 0))
    s, r, done, info = env.step(s, hover(env, s))
    assert bool(info["passed"]) and int(s.gate) == 1 and not bool(done) and float(r) > 5
    assert float(s.prev_dist) == pytest.approx(2 * env.loop_radius, abs=0.05)


def test_back_round_the_side_is_no_miss_but_back_through_is(env):
    s0 = env.reset(jax.random.PRNGKey(0)).replace(gate=jnp.asarray(1))
    s, _, done, _ = env.step(put(env, s0, (0.005, env.loop_radius, 0), (-0.8, 0, 0)), hover(env, s0))
    assert not bool(done) and int(s.gate) == 1
    s, _, done, _ = env.step(put(env, s0, (0.005, 0, 0), (-0.8, 0, 0)), hover(env, s0))
    assert bool(done) and int(s.outcome) == 3


def test_the_last_pass_ends_it(env):
    s = put(env, env.reset(jax.random.PRNGKey(0)).replace(gate=jnp.asarray(2)), (-0.005, 0, 0), (0.8, 0, 0))
    for _ in range(40):
        s, _, done, _ = env.step(s, hover(env, s))
        if bool(done):
            break
    assert int(s.gate) == 3 and int(s.outcome) == 1


def test_the_estimate_drifts_only_while_the_gate_is_out_of_view():
    env = Env(config.load(overrides=["setup=loop_one_gate"]), randomize=True)
    s = env.reset(jax.random.PRNGKey(1))

    def drift(rel, yaw):
        q = put(env, s, rel, yaw=yaw)
        q = q.replace(est=jnp.zeros(10).at[6].set(0.1))
        return float(env.next_estimate_error(q)[3] - 0.1 * env.n_ctrl * env.ctrl_dt)
    assert drift((-1.0, 0.7, 0.0), np.pi) == pytest.approx(0.0, abs=1e-6)       # looking away: velocity error adds up
    assert abs(drift((-1.0, 0.0, 0.0), 0.0)) > 1e-5                             # in view: held by the corners


def test_there_is_room_to_go_round(env):
    for i in range(20):
        c = env.reset(jax.random.PRNGKey(i)).course
        assert float(jnp.abs(c.pos[0][1])) + env.loop_radius + env.radius < float(env.room[1]) / 2
