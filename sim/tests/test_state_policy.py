"""What the state policy sees: the gate filter's kind of errors, and nothing the real vehicle would not know."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from stampfly_fpv import config, course as C, vehicle as V
from stampfly_fpv.env import Env


@pytest.fixture(scope="module")
def env():
    return Env(config.load(overrides=["setup=cardboard_table_short_measured"]), randomize=True)


def test_without_errors_it_sees_the_true_relative_state(env):
    s = env.reset(jax.random.PRNGKey(0))
    s = s.replace(est=jnp.zeros_like(s.est), domain=s.domain.replace(vp=s.domain.vp.replace(att_bias=jnp.zeros(2))))
    o, p = np.asarray(env.state_obs(s)), np.asarray(env.privileged_obs(s))
    assert o.shape == p.shape == (env.priv_dim(),)
    assert np.allclose(o[:12], p[:12], atol=1e-5)


def test_mass_thrust_and_hover_throttle_do_not_show(env):
    s = env.reset(jax.random.PRNGKey(1))
    a = env.state_obs(s)
    d = s.domain
    dh = 0.07                                       # another vehicle that hovers at another throttle, doing the same
    t = s.replace(domain=d.replace(hover_thr=d.hover_thr + dh, control_delay_ticks=d.control_delay_ticks + 3,
                                   vp=d.vp.replace(mass=d.vp.mass * 1.1, eta=d.vp.eta * 0.9)),
                  act_hist=s.act_hist.at[:, 0].add(dh))
    assert np.allclose(np.asarray(a), np.asarray(env.state_obs(t)), atol=1e-5)


def test_the_policys_throttle_is_an_offset_from_the_hover_throttle(env):
    s = env.reset(jax.random.PRNGKey(2))
    z = env.state_action(jnp.array([2 * Env.STATE_HOVER - 1, 0.1, -0.2, 0.0]), s)
    assert float(env.action_to_sticks(z)[0]) == pytest.approx(float(s.domain.hover_thr), abs=1e-6)
    assert np.allclose(np.asarray(z)[1:], [0.1, -0.2, 0.0])


def test_the_errors_have_the_configured_size_and_grow_at_the_gate(env):
    ec = env.cfg["estimator"]
    n = 256
    s = jax.jit(jax.vmap(env.reset))(jax.random.split(jax.random.PRNGKey(3), n))
    e0 = np.asarray(s.est)
    assert np.abs(e0[:, :3]).max() <= ec["bias"] + 1e-6 and e0[:, 3:6].std() == pytest.approx(ec["wander"], rel=0.2)

    salts = jnp.arange(n)

    @jax.jit
    def run_at(s, x):
        Rg = jax.vmap(C.gate_rot)(s.course.yaw[:, 0])
        pos = s.course.pos[:, 0] + jnp.einsum("nij,j->ni", Rg, jnp.array([x, 0.0, 0.0]))

        def body(st, _):
            est = jax.vmap(env.next_estimate_error)(st.replace(body=st.body.replace(pos=pos)), salts)
            return st.replace(est=est, tick=st.tick + 8), None
        return jax.lax.scan(body, s, None, length=50)[0].est

    far, near = np.asarray(run_at(s, -0.9)), np.asarray(run_at(s, -0.15))
    size = lambda e: np.sqrt(((e[:, :3] + e[:, 3:6]) ** 2).mean())        # noqa: E731
    assert size(far) < 1.3 * size(e0) and size(near) > 1.3 * size(far)


def test_yaw_error_turns_the_whole_picture(env):
    """A wrong heading rotates the attitude the policy sees; roll and pitch stay the vehicle's own."""
    s = env.reset(jax.random.PRNGKey(4))
    s = s.replace(est=jnp.zeros_like(s.est))
    t = s.replace(est=s.est.at[9].set(0.1))
    a, b = np.asarray(env.state_obs(s))[6:12].reshape(3, 2), np.asarray(env.state_obs(t))[6:12].reshape(3, 2)
    R = np.asarray(C.gate_rot(0.1))
    assert np.allclose(b, R @ a, atol=1e-5)


def test_one_training_step_runs_with_a_blind_actor_and_a_seeing_critic(env):
    from stampfly_fpv import ppo
    cfg = dict(num_envs=8, num_steps=4, epochs=1, minibatches=2, gamma=0.99, lam=0.95, clip=0.2, lr=3e-4, ent=0.0, vf=0.5,
               max_grad_norm=0.5, updates_per_call=1)
    _, init, train = ppo.make_train(env, cfg, state_policy=True)
    r, st = train(init(jax.random.PRNGKey(0)))
    assert np.isfinite(float(st["reward"][0])) and float(r.norm_c.count) > 30
    fly = ppo.state_policy_fn(env, dict(params=r.ts.params, norm=r.norm))
    a = fly(env.reset(jax.random.PRNGKey(5)))
    assert a.shape == (4,) and np.abs(np.asarray(a)).max() <= 1.0


def test_after_the_gate_the_goal_lies_behind_it():
    def drift_reward(beyond, v):
        e = Env(config.load(overrides=["setup=cardboard_table_short_measured", f"course.stop_beyond={beyond}", "reward.stop=0.0"]))
        s = e.reset(jax.random.PRNGKey(5))
        Rg = C.gate_rot(s.course.yaw[0])
        s = s.replace(body=s.body.replace(pos=s.course.pos[0] + Rg @ jnp.array([-0.002, 0, 0]), vel=Rg @ jnp.array([0.4, 0, 0])))
        h = e.sticks_to_action(s.prev_action)
        s, _, _, info = e.step(s, h)
        assert bool(info["passed"])
        s = s.replace(body=s.body.replace(pos=s.course.pos[0] + Rg @ jnp.array([0.1, 0, 0]), vel=Rg @ jnp.array([v, 0, 0])))
        _, dist = s, jnp.linalg.norm(s.course.pos[0] + Rg @ jnp.array([beyond, 0, 0]) - s.body.pos)
        return float(e.step(s.replace(prev_dist=dist), h)[1])
    assert drift_reward(0.0, -0.3) > drift_reward(0.0, 0.3)            # what it was: back into the opening
    assert drift_reward(0.45, 0.3) > drift_reward(0.45, -0.3) + 0.02


def test_the_job_ends_behind_the_gate():
    e = Env(config.load(overrides=["setup=cardboard_table_short_measured", "course.hand_over=0.3", "course.stop_beyond=0.6"]))
    s = e.reset(jax.random.PRNGKey(5))
    Rg = C.gate_rot(s.course.yaw[0])
    s = s.replace(body=s.body.replace(pos=s.course.pos[0] + Rg @ jnp.array([-0.03, 0, 0]), vel=Rg @ jnp.array([0.8, 0, 0])))
    h, step, seen = e.sticks_to_action(s.prev_action), jax.jit(e.step), []
    for _ in range(40):
        s, _, done, _ = step(s, h)
        seen.append(float((Rg.T @ (s.body.pos - s.course.pos[0]))[0]))
        if bool(done):
            break
    assert int(s.outcome) == 1 and 0.3 <= seen[-1] < 0.33 and seen[0] < 0.05


def test_vehicles_that_can_hardly_hover_are_drawn_again():
    e = Env(config.load(overrides=["setup=cardboard_table_short_measured", "randomize.max_hover_duty=0.87"]), randomize=True)
    s = jax.jit(jax.vmap(e.reset))(jax.random.split(jax.random.PRNGKey(6), 256))
    duty = np.asarray(jax.jit(jax.vmap(lambda p: V.hover_duty(p, V.hover_voltage(p))))(s.domain.vp))
    assert duty.max() <= 0.87 + 1e-3 and duty.min() < 0.70
