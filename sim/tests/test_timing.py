"""The explicit timing elements: action period, control delay, motor transport delay, camera latency, frame
interval, frame drops and the pose used for rendering."""
import numpy as np
import jax
import jax.numpy as jnp
import pytest

from stampfly_fpv import config
from stampfly_fpv.env import Env


@pytest.fixture(scope="module")
def env():
    return Env(config.load())


def _reset(env, **dom):
    s = env.reset(jax.random.PRNGKey(0))
    return s.replace(domain=s.domain.replace(**{k: jnp.asarray(v) for k, v in dom.items()}))


def test_action_period_is_eight_ticks(env):
    assert env.n_ctrl == 8 and env.ctrl_dt == pytest.approx(0.0025)
    s = _reset(env)
    s2, *_ = env.step(s, env.sticks_to_action(s.prev_action))
    assert int(s2.tick) == 8


@pytest.mark.parametrize("delay", [0, 4, 12])
def test_control_delay_ticks(env, delay):
    s = _reset(env, control_delay_ticks=delay)
    old = np.asarray(s.prev_action)
    a = jnp.array([0.3, 0.5, -0.5, 0.2])
    new = np.asarray(env.action_to_sticks(a))
    s1, _, _, info = env.step(s, a)
    s2, _, _, info2 = env.step(s1, a)
    used = np.concatenate([np.asarray(info["sticks_used"]), np.asarray(info2["sticks_used"])])
    for i in range(16):
        np.testing.assert_allclose(used[i], old if i < delay else new, atol=1e-6)


def test_default_control_delay_is_config(env):
    assert int(env.nominal_domain().control_delay_ticks) == 4      # 10 ms


@pytest.mark.parametrize("delay", [0, 2])
def test_motor_transport_delay(env, delay):
    s = _reset(env, control_delay_ticks=0, motor_delay_ticks=delay)
    w0 = np.asarray(s.body.rotor)
    sticks = jnp.array([0.9, 0.0, 0.0, 0.0])
    changed = []
    for _ in range(4):
        s, _ = env._tick(s, sticks)
        changed.append(bool(np.abs(np.asarray(s.body.rotor) - w0).max() > 20.0))
    assert changed.index(True) == delay


def _brute_latest(t, phase, fps, lat):
    k = int(np.floor((t - lat - phase) * fps + 1e-9))
    return k, phase + k / fps


@pytest.mark.parametrize("t_ticks", [40, 41, 57, 200, 401])
def test_camera_latency_and_interval(env, t_ticks):
    s = _reset(env, cam_jitter=0.0, frame_drop=0.0, cam_latency=0.027, cam_phase=0.0)
    s = s.replace(tick=jnp.asarray(t_ticks))
    fi = env.frame_info(s)
    t = t_ticks * env.ctrl_dt
    k, cap = _brute_latest(t, 0.0, 41.0, 0.027)
    assert int(fi["k"]) == k
    assert float(fi["capture"]) == pytest.approx(cap, abs=1e-5)
    assert float(fi["age"]) >= 0.027 - 1e-6
    assert float(fi["age"]) < 0.027 + 1 / 41 + 1e-6


def test_no_frame_before_first_arrival(env):
    s = _reset(env, cam_jitter=0.0, frame_drop=0.0, cam_latency=0.027, cam_phase=0.0)
    fi = env.frame_info(s.replace(tick=jnp.asarray(10)))          # 25 ms < 27 ms
    assert not bool(fi["have"]) and int(fi["k"]) == -1


def test_frame_drop_all_and_some(env):
    s = _reset(env, cam_jitter=0.0, frame_drop=1.0)
    assert not bool(env.frame_info(s.replace(tick=jnp.asarray(400)))["have"])
    s = _reset(env, cam_jitter=0.0, frame_drop=0.3, cam_latency=0.027)
    ticks = jnp.arange(100, 4100, 8)
    ks = np.asarray(jax.jit(jax.vmap(lambda t: env.frame_info(s.replace(tick=t))["k"]))(ticks))
    seen = len(set(ks.tolist()))
    total = int((4100 * env.ctrl_dt - 0.027) * 41) - int((100 * env.ctrl_dt - 0.027) * 41)
    assert 0.6 * total < seen < 0.8 * total


def test_every_frame_reaches_a_50hz_policy_without_drops(env):
    s = _reset(env, cam_jitter=0.004, frame_drop=0.0, cam_latency=0.027)
    ticks = jnp.arange(0, 4000, 8)                                  # 10 s of policy steps
    ks = np.asarray(jax.jit(jax.vmap(lambda t: env.frame_info(s.replace(tick=t))["k"]))(ticks))
    ks = ks[ks >= 0]
    assert np.all(np.diff(ks) >= 0)                                 # never goes back in time
    assert len(set(ks.tolist())) >= 0.97 * (ks.max() - ks.min() + 1)  # jitter may hide a frame now and then


def test_render_pose_is_the_capture_pose(env):
    s = _reset(env, cam_jitter=0.0, frame_drop=0.0, cam_latency=0.027, control_delay_ticks=0)
    poses = [np.asarray(s.body.pos)]
    a = jnp.array([0.4, 0.6, 0.0, 0.0])
    for _ in range(10):
        for _ in range(env.n_ctrl):
            s, _ = env._tick(s, env.action_to_sticks(a))
            poses.append(np.asarray(s.body.pos))
    fi = env.frame_info(s)
    pos, _ = env.pose_back(s, fi["back"])
    np.testing.assert_allclose(np.asarray(pos), poses[int(s.tick) - int(fi["back"])], atol=1e-6)
    assert int(fi["back"]) == round(float(fi["age"]) / env.ctrl_dt)
