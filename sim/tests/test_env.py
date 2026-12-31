"""Episode logic: hover, gate pass, miss, collision, rewards, randomisation."""
import numpy as np
import jax
import jax.numpy as jnp
import pytest

from stampfly_fpv import config, course as C, vehicle as V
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


def test_speed_above_the_limit_costs_reward(env):
    """reward.speed is off by default; with it on, flying faster than reward.speed_limit costs reward."""
    e_on = Env(config.load(overrides=["reward.speed=1.0", "reward.speed_limit=1.0"]))

    def reward(e, speed):
        s = e.reset(jax.random.PRNGKey(5))
        Rg = C.gate_rot(s.course.yaw[0])
        s = s.replace(body=s.body.replace(pos=s.course.pos[0] + Rg @ jnp.array([-1.5, 0, 0]),
                                          vel=Rg @ jnp.array([speed, 0, 0])))
        s = s.replace(prev_dist=jnp.linalg.norm(s.course.pos[0] - s.body.pos))
        return float(e.step(s, e.sticks_to_action(s.prev_action))[1])
    assert reward(e_on, 3.0) < reward(env, 3.0) - 1.0        # about (3 - 1)^2 per step
    assert abs(reward(e_on, 0.8) - reward(env, 0.8)) < 1e-4  # nothing below the limit


def test_time_before_the_gate_costs_reward():
    """reward.time is off by default; with it on, every step before the last gate costs that much, so lingering
    in front of the gate is no longer free."""
    e_on = Env(config.load(overrides=["setup=cardboard_table_short", "reward.time=0.03"]))
    e_off = Env(config.load(overrides=["setup=cardboard_table_short"]))

    def reward(e, x, speed):
        s = e.reset(jax.random.PRNGKey(5))
        Rg = C.gate_rot(s.course.yaw[0])
        s = s.replace(body=s.body.replace(pos=s.course.pos[0] + Rg @ jnp.array([x, 0, 0]),
                                          vel=Rg @ jnp.array([speed, 0, 0])))
        s = s.replace(prev_dist=jnp.linalg.norm(s.course.pos[0] - s.body.pos))
        s1, r, _, info = e.step(s, e.sticks_to_action(s.prev_action))
        return float(r), bool(info["passed"]), s1
    r_on, _, _ = reward(e_on, -0.6, 0.0)
    r_off, _, _ = reward(e_off, -0.6, 0.0)
    assert r_on == pytest.approx(r_off - 0.03, abs=1e-5)
    # after the gate (the stop phase) there is no time cost
    _, passed, s1 = reward(e_on, -0.004, 0.5)
    assert passed
    r_after_on = float(e_on.step(s1, e_on.sticks_to_action(s1.prev_action))[1])
    _, _, s1_off = reward(e_off, -0.004, 0.5)
    r_after_off = float(e_off.step(s1_off, e_off.sticks_to_action(s1_off.prev_action))[1])
    assert r_after_on == pytest.approx(r_after_off, abs=1e-5)


def test_passing_with_speed_earns_reward_up_to_a_cap():
    """reward.pass_speed (per m/s along the gate normal, capped at reward.pass_speed_cap) is off by default; with
    it on, creeping through the gate earns less than passing at a walking pace."""
    e_on = Env(config.load(overrides=["setup=cardboard_table_short", "reward.pass_speed=10.0", "reward.pass_speed_cap=0.4"]))
    e_off = Env(config.load(overrides=["setup=cardboard_table_short"]))

    def pass_reward(e, speed):
        s = e.reset(jax.random.PRNGKey(5))
        Rg = C.gate_rot(s.course.yaw[0])
        x = -0.5 * speed * e.cfg["timing"]["action_period"]      # crosses the gate plane within this step
        s = s.replace(body=s.body.replace(pos=s.course.pos[0] + Rg @ jnp.array([x, 0, 0]),
                                          vel=Rg @ jnp.array([speed, 0, 0])))
        s = s.replace(prev_dist=jnp.linalg.norm(s.course.pos[0] - s.body.pos))
        _, r, _, info = e.step(s, e.sticks_to_action(s.prev_action))
        assert bool(info["passed"])
        return float(r)
    for v in (0.1, 0.3, 0.6):
        bonus = pass_reward(e_on, v) - pass_reward(e_off, v)
        assert bonus == pytest.approx(10.0 * min(v, 0.4), abs=0.15)


def test_randomized_domains_differ_and_stay_in_range():
    cfg = config.load()
    env = Env(cfg, randomize=True)
    doms = jax.jit(jax.vmap(env.sample_domain))(jax.random.split(jax.random.PRNGKey(0), 256))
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
    crs = jax.jit(jax.vmap(lambda k: C.sample(k, cfg["course"], True, cfg["randomize"])))(keys)
    half = np.asarray(cfg["course"]["room"][:2]) / 2
    assert np.all(np.abs(np.asarray(crs.pos[:, :3, :2])) <= half - 0.5)
    assert np.all(np.abs(np.asarray(crs.start_pos[:, :2])) <= half - 0.5)


def test_privileged_obs_shape(env):
    s = env.reset(jax.random.PRNGKey(0))
    assert env.privileged_obs(s).shape == (env.priv_dim(),)


def test_reset_is_trimmed_for_the_com_offset():
    # on a lighter vehicle: at the measured 46.7 g one motor saturates trimming 7 mm
    cfg = config.load(overrides=["vehicle.com_offset=[0.006,-0.004,0.0]", "vehicle.motor.thrust_efficiency=0.976", "vehicle.mass=0.040"])
    env = Env(cfg)
    s = env.reset(jax.random.PRNGKey(0))
    a = env.sticks_to_action(s.prev_action)
    for _ in range(25):
        s, *_ = env.step(s, a)
    from stampfly_fpv import vehicle as V
    eul = np.degrees(np.asarray(V.quat_to_euler(s.body.quat)))
    assert np.abs(eul[:2]).max() < 2.0


def test_reset_is_trimmed_for_the_yaw_bias():
    cfg = config.load(overrides=["vehicle.yaw_torque_bias=-4e-4", "vehicle.mass=0.040"])
    env = Env(cfg)
    s = env.reset(jax.random.PRNGKey(0))
    y0 = float(V.quat_to_euler(s.body.quat)[2])
    a = env.sticks_to_action(s.prev_action)
    for _ in range(25):
        s, *_ = env.step(s, a)
    assert abs(np.degrees(float(V.quat_to_euler(s.body.quat)[2]) - y0)) < 1.0


# ------------------------------------------------------------------------------------------ circuit
CIRCUIT = ["course.circuit=true", "course.num_gates=12", "course.laps=2", "course.room=[11.0,11.0,2.4]"]


def test_open_course_sampling_is_unchanged_by_the_circuit_mode():
    cfg = config.load(overrides=["course.num_gates=3", "course.room=[9.0,7.0,2.4]"])
    c = C.sample(jax.random.PRNGKey(5), cfg["course"], True, cfg["randomize"])
    assert c.pos.shape == (4, 3)
    assert np.allclose(np.asarray(c.pos[:3]), [[-0.65532, 1.31437, -0.83961], [1.99411, 0.54936, -0.98632],
                                               [3.24109, -1.31437, -0.83072]], atol=1e-4)
    assert np.allclose(np.asarray(c.yaw[:3]), [0.08432, -0.42415, -0.75498], atol=1e-4)
    assert float(c.start_yaw) == pytest.approx(0.43265, abs=1e-4)


@pytest.mark.parametrize("randomize", [False, True])
def test_circuit_is_a_closed_loop_of_gates_inside_the_room(randomize):
    cfg = config.load(overrides=CIRCUIT)
    cc = cfg["course"]
    for seed in range(16):
        c = C.sample(jax.random.PRNGKey(seed), cc, randomize, cfg["randomize"])
        pos, yaw, n = np.asarray(c.pos), np.asarray(c.yaw), int(c.num)
        assert n == 12 and pos.shape == (12, 3)
        assert np.all(np.abs(pos[:, :2]) <= np.asarray(cc["room"][:2]) / 2 - 0.5)
        turns = []
        for i in range(n):
            j = (i + 1) % n
            d = pos[j, :2] - pos[i, :2]
            assert 1.2 <= np.linalg.norm(d) <= 3.2                      # spacing (config 1.8..2.6, plus jitter)
            # the next gate is ahead of this one: half the 30 deg turn, plus the jitter (yaw 15 deg, 0.3 m) if any
            bearing = np.arctan2(d[1], d[0])
            assert abs(np.angle(np.exp(1j * (bearing - yaw[i])))) < np.radians(48 if randomize else 16)
            turns.append(np.angle(np.exp(1j * (yaw[j] - yaw[i]))))
        assert abs(abs(sum(turns)) - 2 * np.pi) < 1e-3                  # once around, in one direction
        # the start is before gate 0, facing it, clear of the gate behind
        s = np.asarray(c.start_pos)
        to0 = pos[0, :2] - s[:2]
        assert 0.8 <= np.linalg.norm(to0) <= 2.9
        assert np.linalg.norm(pos[n - 1, :2] - s[:2]) > 0.5
        assert abs(np.angle(np.exp(1j * (np.arctan2(to0[1], to0[0]) - float(c.start_yaw))))) < np.radians(21)


def test_circuits_run_in_both_directions():
    cfg = config.load(overrides=CIRCUIT)
    signs = set()
    for seed in range(16):
        c = C.sample(jax.random.PRNGKey(seed), cfg["course"], False, cfg["randomize"])
        signs.add(np.sign(np.angle(np.exp(1j * float(c.yaw[1] - c.yaw[0])))))
    assert signs == {-1.0, 1.0}


def _through(env, s, g):
    """Put the vehicle just before gate g, moving through its centre, and step once."""
    crs = s.course
    Rg = C.gate_rot(crs.yaw[g])
    s = s.replace(body=s.body.replace(pos=crs.pos[g] + Rg @ jnp.array([-0.08, 0.0, 0.0]),
                                      vel=Rg @ jnp.array([8.0, 0.0, 0.0])))
    return env.step(s, env.sticks_to_action(s.prev_action))


def test_circuit_wraps_to_the_first_gate_and_succeeds_after_the_laps():
    env = Env(config.load(overrides=["course.circuit=true", "course.num_gates=6", "course.laps=2",
                                     "course.room=[8.0,8.0,2.4]", "course.gate_turn_deg=60"]))
    assert env.max_steps == int(round(6.0 * 6 * 2 / 0.02))
    s = env.reset(jax.random.PRNGKey(0))
    step = jax.jit(lambda s, g: _through(env, s, g))
    for k in range(12):
        assert int(env.gate_index(s)) == k % 6
        s, r, d, info = step(s, k % 6)
        assert bool(info["passed"]) and int(s.gate) == k + 1
        assert bool(d) == (k == 11)
    assert int(s.outcome) == 1


def test_circuit_teacher_observation_looks_from_the_last_gate_to_the_first():
    env = Env(config.load(overrides=CIRCUIT))
    s = env.reset(jax.random.PRNGKey(1))
    crs = s.course
    o_last = env.privileged_obs(s.replace(gate=jnp.asarray(11)))
    nxt = C.gate_rot(crs.yaw[11]).T @ (crs.pos[0] - crs.pos[11])
    assert np.allclose(np.asarray(o_last[15:18]), np.asarray(nxt) * 0.5, atol=1e-5)
    assert float(o_last[20]) == 0.0                                     # not the last pass of the episode
    assert float(env.privileged_obs(s.replace(gate=jnp.asarray(23)))[20]) == 1.0
