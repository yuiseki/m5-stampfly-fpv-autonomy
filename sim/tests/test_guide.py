"""Guidance: the first stick is a climb rate that the simulated firmware holds (ALT_HOLD); and pushes in training."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from stampfly_fpv import config
from stampfly_fpv.env import Env

G = ["setup=milk_carton_gate", "action.guide=true"]


def fly(env, sticks, seconds=1.0, seed=0, s=None):
    s = env.reset(jax.random.PRNGKey(seed)) if s is None else s
    step, out = jax.jit(env.step), []
    for _ in range(int(seconds / 0.02)):
        s, *_ = step(s, env.sticks_to_action(jnp.asarray(sticks, jnp.float32)))
        out.append((-float(s.body.pos[2]), -float(s.body.vel[2])))
    return np.array(out), s


@pytest.fixture(scope="module")
def env():
    return Env(config.load(overrides=G))


@pytest.mark.parametrize("stick, climb", [(0.5, 0.0), (0.75, 0.25), (0.25, -0.25)])
def test_it_holds_the_climb_rate(env, stick, climb):
    h, _ = fly(env, [stick, 0.0, 0.0, 0.0])
    assert h[-10:, 1].mean() == pytest.approx(climb, abs=0.05)


def test_after_a_push_down_it_recovers_by_itself(env):
    s = env.reset(jax.random.PRNGKey(0))
    s = s.replace(body=s.body.replace(vel=s.body.vel.at[2].set(0.5)))
    h, _ = fly(env, [0.5, 0.0, 0.0, 0.0], s=s)
    assert abs(h[-10:, 1].mean()) < 0.05 and h[0, 0] - h[:, 0].min() < 0.15


def test_the_neutral_stick_is_level_flight_for_the_policy_too(env):
    s = env.reset(jax.random.PRNGKey(0))
    assert float(s.prev_action[0]) == 0.5
    a = env.state_action(jnp.array([2 * env.STATE_HOVER - 1, 0.0, 0.0, 0.0]), s)
    assert float(env.action_to_sticks(a)[0]) == pytest.approx(0.5, abs=1e-6)


def test_pushes_only_when_asked_for_and_randomised():
    kw = ["randomize.push_rate=50.0"]
    a = fly(Env(config.load(overrides=G), randomize=True), [0.5, 0, 0, 0], 0.1)[0]
    b = fly(Env(config.load(overrides=G + kw), randomize=True), [0.5, 0, 0, 0], 0.1)[0]
    c = fly(Env(config.load(overrides=G + kw)), [0.5, 0, 0, 0], 0.1)[0]
    assert np.abs(np.diff(a[:, 1])).max() < 0.05 < np.abs(np.diff(b[:, 1])).max() and np.abs(np.diff(c[:, 1])).max() < 0.05


def test_a_guiding_policy_sends_climb_rates_and_no_thrust(tmp_path):
    import pickle

    from stampfly_fpv import ppo
    from stampfly_fpv.deploy import StatePilot, climb_rate
    from stampfly_fpv.gate_filter import State
    from stampfly_fpv.runner import GatePhase
    from test_runner import FlightLink, fly_policy
    n = Env(config.load(overrides=G)).priv_dim()
    p = jax.device_get(ppo.ActorCritic().init(jax.random.PRNGKey(3), jnp.zeros(n)))
    norm = ppo.ObsNorm(np.zeros(n), np.ones(n), np.asarray(1.0))
    pickle.dump(dict(params=p, norm=norm, state_policy=True, guide=True), open(tmp_path / "p.pkl", "wb"))
    pilot, link, sent = StatePilot(str(tmp_path / "p.pkl"), 0.73), FlightLink(), []
    link.set_guide = lambda *s: sent.append(s)
    link.telem.state_name, link.telem.gyro = "FLYING", [0.0, 0.0, 0.0]

    class Seen:
        n = 0
        class filter:
            used = 8

        def state(self, now=None):
            return State(np.array([-0.9, 0.0, 0.0]), np.zeros(3), 0.0, np.full(10, 0.01), 0.02)
    phase = GatePhase(pilot, Seen(), 0.72, 0.5, 0.2)
    assert pilot.act_hist[0][0] == 0.5                          # whatever the hover throttle is
    fly_policy.run_phase(phase, link, fly_policy.Log(tmp_path / "g.csv"), lambda t: None, lambda: False)
    assert len(sent) >= 4 and link.sticks == [] and all(abs(s[0]) <= 0.5 for s in sent)
    assert climb_rate(0.5) == 0 and climb_rate(1.0) == 0.5 and climb_rate(-3) == -0.5


def test_at_the_motors_limit_roll_and_pitch_are_kept():
    from stampfly_fpv import vehicle as V
    p = V.params_from_config(config.load()["vehicle"])
    mix = jnp.linalg.inv(jnp.stack([V.mixer(p, *x) for x in ((1.0, jnp.zeros(3)), *((0.0, jnp.eye(3)[i]) for i in range(3)))], 1))
    v, tau = 3.6, jnp.array([2e-3, -1e-3, 6e-4])
    top = float(V.duty_to_thrust(p, v))
    assert float(V.thrust_to_duty(p, top, v)) == pytest.approx(1.0, abs=1e-4)
    free = V.mixer_priority(p, 0.2, tau, v)
    assert np.allclose(free, V.mixer(p, 0.2, tau), atol=1e-6)                         # nothing changes away from the limit
    m = V.mixer_priority(p, 0.98 * 4 * top, tau, v)
    got = np.asarray(mix @ m)
    assert float(m.max()) <= top * 1.0001 and np.allclose(got[1:3], tau[:2], rtol=1e-3)     # roll, pitch whole
    assert 0.49 * 6e-4 < got[3] < 6e-4 and got[0] < 0.98 * 4 * top


def test_the_mixer_here_is_the_vehicles():
    """firmware/app/mixer_priority.hpp, compiled, against vehicle.mixer_priority, over all of their range (A02, A06 of docs/SIMULATION_PLAN.ja.md)."""
    import ctypes
    import subprocess
    import tempfile
    from pathlib import Path
    from stampfly_fpv import vehicle as V
    head = Path(__file__).resolve().parents[2] / "firmware" / "app" / "mixer_priority.hpp"
    F = ctypes.c_float * 4
    with tempfile.TemporaryDirectory() as d:
        (Path(d) / "w.cpp").write_text(f'#include "{head}"\nextern "C" void mix(float t, const float* rp, const float* y, float top, float* o) {{ sfa::mixer_priority(t, rp, y, top, o); }}\n')
        subprocess.run(["c++", "-std=c++17", "-shared", "-fPIC", "-o", f"{d}/w.so", f"{d}/w.cpp"], check=True)
        lib = ctypes.CDLL(f"{d}/w.so")
    lib.mix.argtypes = [ctypes.c_float, F, F, ctypes.c_float, F]
    p, rng = V.params_from_config(config.load()["vehicle"]), np.random.default_rng(1)
    here = jax.jit(lambda thrust, tau, v: (V.mixer_priority(p, thrust, tau, v), V.mixer(p, 0.0, tau.at[2].set(0.0)), V.mixer(p, 0.0, tau * jnp.array([0.0, 0.0, 1.0])),
                                           V.duty_to_thrust(p, v)))
    for _ in range(300):
        tau = rng.uniform(-1, 1, 3) * [V.MAX_RP_TORQUE, V.MAX_RP_TORQUE, V.MAX_YAW_TORQUE]
        thrust = rng.uniform(0, 0.67)
        m, rp, yaw, top = (np.asarray(x) for x in here(thrust, jnp.array(tau), rng.uniform(3.4, 4.2)))
        o = F()
        lib.mix(thrust, F(*rp), F(*yaw), float(top), o)
        assert np.allclose(np.array(o), m, atol=2e-6)
