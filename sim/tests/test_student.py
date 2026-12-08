"""The student's throttle relative to the hover throttle: the same conversion in training, evaluation and deploy."""
import pickle

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from stampfly_fpv import config
from stampfly_fpv.deploy import StudentPilot
from stampfly_fpv.env import Env
from stampfly_fpv.student import ObsBuilder, StudentNet, to_absolute, to_relative


def test_relative_throttle_is_twice_the_offset_from_hover():
    a = jnp.array([0.4, 0.1, -0.2, 0.3])                 # throttle stick 0.7
    r = to_relative(a, 0.7)
    assert np.allclose(r, [0.0, 0.1, -0.2, 0.3], atol=1e-6)
    assert np.allclose(to_relative(a, 0.6), [0.2, 0.1, -0.2, 0.3], atol=1e-6)
    assert np.allclose(to_absolute(r, 0.7), a, atol=1e-6)


def test_conversion_broadcasts_over_a_batch():
    a = jnp.zeros((3, 4))
    h = jnp.array([0.5, 0.6, 0.7])
    r = to_relative(a, h)
    assert np.allclose(r[:, 0], [0.0, -0.2, -0.4], atol=1e-6)
    assert np.allclose(to_absolute(r, h), a, atol=1e-6)


@pytest.fixture(scope="module")
def env_and_state():
    env = Env(config.load(), randomize=True)
    return env, env.reset(jax.random.PRNGKey(3))


def test_relative_obs_starts_at_zero_throttle(env_and_state):
    env, s = env_and_state
    h = float(s.domain.hover_thr)
    acts_abs = np.asarray(ObsBuilder(env).obs(ObsBuilder(env).init(s), s)["acts"]).reshape(-1, 4)
    ob = ObsBuilder(env, relative=True)
    acts_rel = np.asarray(ob.obs(ob.init(s), s)["acts"]).reshape(-1, 4)
    assert np.allclose(acts_abs[:, 0], 2 * h - 1, atol=1e-6)
    assert np.allclose(acts_rel[:, 0], 0.0, atol=1e-6)
    assert np.allclose(acts_rel[:, 1:], acts_abs[:, 1:])


def _zero_student(tmp_path, relative):
    cfg = config.load()
    cam = cfg["camera"]
    F, w, h = cam["history"], cam["policy_width"], cam["policy_height"]
    H = cfg["action"]["history"]
    p = StudentNet().init(jax.random.PRNGKey(0), jnp.zeros((F, h, w, 3)), jnp.ones(F), jnp.zeros(4 * H))
    p = jax.tree_util.tree_map_with_path(
        lambda k, x: jnp.zeros_like(x) if "Dense_3" in jax.tree_util.keystr(k) else x, p)   # output layer -> tanh(0)
    path = tmp_path / f"zero_{relative}.pkl"
    d = dict(params=jax.device_get(p))
    if relative:
        d["throttle_relative"] = True
    pickle.dump(d, open(path, "wb"))
    return str(path)


def test_pilot_adds_the_measured_hover_throttle(tmp_path):
    pilot = StudentPilot(_zero_student(tmp_path, True))
    pilot.reset(0.72)
    assert np.allclose(pilot._acts().reshape(-1, 4)[:, 0], 0.0, atol=1e-6)
    pilot.on_frame(np.zeros((pilot.size[1], pilot.size[0], 3), np.float32), 0.0)
    s = pilot.act(0.02)
    assert s[0] == pytest.approx(0.72, abs=1e-5)
    assert np.allclose(pilot.act_hist[0], s)                     # the history keeps the sticks sent


def test_pilot_without_the_flag_stays_absolute(tmp_path):
    pilot = StudentPilot(_zero_student(tmp_path, False))
    pilot.reset(0.72)
    assert np.allclose(pilot._acts().reshape(-1, 4)[:, 0], 0.44, atol=1e-6)
    pilot.on_frame(np.zeros((pilot.size[1], pilot.size[0], 3), np.float32), 0.0)
    assert pilot.act(0.02)[0] == pytest.approx(0.5, abs=1e-5)
