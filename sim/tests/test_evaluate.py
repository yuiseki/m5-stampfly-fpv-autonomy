"""The vectorised evaluation's metrics."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from stampfly_fpv import config, course as C, evaluate as E
from stampfly_fpv.env import Env


def test_pass_speed_is_the_speed_at_the_gate_not_after_stopping():
    """The teacher flies through the gate and then brakes for the stop time: the pass speed is taken in the step
    the gate is passed, not at the end of the episode (after the stop time the vehicle is nearly still)."""
    import os
    import pickle
    from stampfly_fpv import ppo
    ck = "checkpoints/teacher_heavy/teacher.pkl"
    if not os.path.exists(ck):
        pytest.skip("no teacher checkpoint")
    env = Env(config.load(overrides=["setup=cardboard_table_short_measured"]))
    d = pickle.load(open(ck, "rb"))
    act = ppo.policy_fn(ppo.ActorCritic(), d["params"], d["norm"])

    def policy(c, s, k):
        return c, act(env.privileged_obs(s))

    res, raw = E.evaluate_vectorised(env, policy, 8, 0)
    ok = raw["outcome"] == 1
    assert ok.sum() >= 4
    assert res["pass_speed_mean"] > 0.2
    end = np.asarray(raw["end_speed"])[ok]
    assert res["pass_speed_mean"] > end.mean() + 0.1
