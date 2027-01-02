"""Two gates side by side, flown out through one and back through the other (course.pair)."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from stampfly_fpv import config, course as C, vehicle as V
from stampfly_fpv.env import Env

PAIR = ["setup=pair_corners", "course.laps=3"]


@pytest.fixture(scope="module")
def env():
    return Env(config.load(overrides=PAIR), randomize=False)


@pytest.fixture(scope="module")
def rough():
    return Env(config.load(overrides=PAIR), randomize=True)


def put(env, s, g, rel, vel=(0.0, 0.0, 0.0), yaw=0.0):
    """The vehicle at rel in the frame of gate g, its heading relative to the gate."""
    Rg = C.gate_rot(s.course.yaw[g])
    return s.replace(body=s.body.replace(pos=s.course.pos[g] + Rg @ jnp.asarray(rel, jnp.float32), vel=Rg @ jnp.asarray(vel, jnp.float32),
                                         quat=V.euler_to_quat(0.0, 0.0, s.course.yaw[g] + yaw)))


def hover(env, s):
    return env.sticks_to_action(jnp.array([s.domain.hover_thr, 0.0, 0.0, 0.0]))


def test_the_second_gate_stands_beside_the_first_lower_and_is_flown_the_other_way(env):
    c = env.reset(jax.random.PRNGKey(0)).course
    p = env.cc["pair"]
    assert int(c.num) == 2
    d = np.asarray(C.gate_rot(c.yaw[0]).T @ (c.pos[1] - c.pos[0]))
    assert d == pytest.approx([0.0, p["side"] * p["apart"], p["drop"]], abs=1e-5)          # w is down
    assert abs(float(V.wrap(c.yaw[1] - c.yaw[0]))) == pytest.approx(np.pi, abs=1e-5)


def test_the_start_is_in_front_of_the_first_gate(rough):
    for k in range(8):
        s = rough.reset(jax.random.PRNGKey(k))
        rel = C.gate_rot(s.course.yaw[0]).T @ (s.course.start_pos - s.course.pos[0])
        assert -1.6 < float(rel[0]) < -0.6 and abs(float(rel[1])) < 0.4


def test_through_the_first_the_second_is_next_and_then_the_first_again(env):
    s = env.reset(jax.random.PRNGKey(0))
    for n in range(3):
        s, r, done, info = env.step(put(env, s, n % 2, (-0.005, 0, 0), (0.8, 0, 0)), hover(env, s))
        assert bool(info["passed"]) and int(s.gate) == n + 1 and not bool(done)
        assert int(env.gate_index(s)) == (n + 1) % 2


def test_what_the_policy_sees_right_after_a_pass_is_the_next_gate_beside_it_and_its_back_to_it(env):
    s = env.reset(jax.random.PRNGKey(0))
    s, *_ = env.step(put(env, s, 0, (-0.005, 0, 0), (0.8, 0, 0)), hover(env, s))
    o = np.asarray(env.state_obs(s))
    p = env.cc["pair"]
    assert o[0] < 0 and o[1] == pytest.approx(p["side"] * p["apart"], abs=0.05)   # the side a loop round one gate comes back by
    assert o[6] == pytest.approx(-1.0, abs=0.05)                                            # body x points away from the way through


def test_both_legs_look_alike_to_the_policy_but_for_the_height_above_the_floor(env):
    s = env.reset(jax.random.PRNGKey(0))
    a, b = (np.asarray(env.state_obs(put(env, s.replace(gate=jnp.asarray(g)), g, (-0.6, 0.1, 0.0), (0.5, 0, 0)))) for g in (0, 1))
    differ = np.flatnonzero(np.abs(a - b) > 1e-4)
    assert list(differ) == [18 + 3]                                                          # gate_z + rel z


def test_the_post_of_the_other_gate_is_hit_too(env):
    s = env.reset(jax.random.PRNGKey(0))
    p = env.cc["pair"]
    rel = (0.0, p["side"] * (p["apart"] - 0.25), p["drop"])                                   # seen from the first gate: the second's nearer post
    s, _, done, _ = env.step(put(env, s, 0, rel), hover(env, s))
    assert bool(done) and int(s.outcome) == 2


def test_the_corners_of_either_gate_place_the_vehicle(env):
    s = env.reset(jax.random.PRNGKey(0)).replace(gate=jnp.asarray(1))
    # in front of the first gate looking at it, while the second is the one to fly to
    assert not bool(env._out_of_view(put(env, s, 0, (-0.9, 0, 0))))
    assert bool(env._out_of_view(put(env, s, 0, (-0.9, 0, 0), yaw=np.pi)))


def test_the_error_of_the_place_stays_the_same_in_the_room_when_the_gate_changes(rough):
    """What the filter is wrong by does not turn round because another gate is next."""
    s = rough.reset(jax.random.PRNGKey(3))
    s = put(rough, s, 0, (-0.005, 0, 0), (0.8, 0, 0)).replace(est=jnp.array([0.02, 0.05, 0.01, 0.03, -0.06, 0.02, 0.1, -0.2, 0.05, 0.02]))
    n, _, _, info = rough.step(s, hover(rough, s))
    assert bool(info["passed"])
    assert np.asarray(n.est[:2]) == pytest.approx([-0.02, -0.05], abs=1e-6) and float(n.est[2]) == pytest.approx(0.01, abs=1e-6)
    assert float(n.est[7]) > 0.05                                                            # was -0.2 across: a step of noise cannot undo it


def test_what_stands_round_the_first_gate_is_hit(env):
    s = env.reset(jax.random.PRNGKey(0))
    k = env.cc["keep"]
    _, _, done, _ = env.step(put(env, s, 0, (k[1] + 0.02, 0, 0)), hover(env, s))
    assert bool(done)


def test_the_training_script_leaves_the_pair_as_it_is():
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import train_teacher as T
    assert config.load(overrides=T.train_overrides(["setup=pair_corners"]))["course"]["num_gates"] == 2
    assert T.train_overrides(["setup=loop_one_gate"]) == ["setup=loop_one_gate"]
    assert T.train_overrides([])[:len(T.TRAIN_OVERRIDES)] == T.TRAIN_OVERRIDES


def test_the_way_to_the_next_gate_gets_shorter_all_along_the_half_circle(env):
    """Measured straight through the posts, every step out and round would cost: a policy learned to hover instead (2027-01-01)."""
    a, side = env.cc["pair"]["apart"], env.cc["pair"]["side"]
    way = [(0.0, a), (-0.15, a), (-0.35, 0.9 * a), (-0.6, 0.5 * a), (-0.5, 0.15 * a), (-0.3, 0.0), (-0.05, 0.0)]
    d = [float(env.pair_dist(jnp.array([u, side * v, 0.0]))) for u, v in way]
    assert all(x > y + 0.02 for x, y in zip(d, d[1:])) and d[-1] == pytest.approx(0.05, abs=1e-3)


def test_going_out_after_a_pass_is_paid_and_sliding_towards_the_posts_is_not(env):
    s = env.reset(jax.random.PRNGKey(0))
    s, _, _, info = env.step(put(env, s, 0, (-0.005, 0, 0), (0.8, 0, 0)), hover(env, s))
    assert bool(info["passed"])
    rel = C.gate_rot(s.course.yaw[1]).T @ (s.body.pos - s.course.pos[1])
    assert float(s.prev_dist) == pytest.approx(float(env.pair_dist(rel)), abs=1e-4)
    away = s.replace(body=s.body.replace(vel=C.gate_rot(s.course.yaw[0]) @ jnp.array([0.5, 0.0, 0.0])))       # (above 0.6 m/s speed costs)
    _, out, _, _ = env.step(away, hover(env, s))
    still = s.replace(body=s.body.replace(vel=jnp.zeros(3)))
    _, stay, _, _ = env.step(still, hover(env, s))
    assert float(out) > float(stay)


def test_turning_deep_behind_or_before_the_gates_costs(env):
    """What hangs behind the gates was touched in 6 of 24 whole flights in the simulator: half circles 0.8 m deep, 1.0 one time in ten."""
    far = Env(config.load(overrides=PAIR + ["reward.reach=0.5", "reward.reach_from=0.6"]), randomize=False)
    for g, u in ((0, 0.8), (0, -0.8), (1, -0.8)):
        s = put(env, env.reset(jax.random.PRNGKey(0)).replace(gate=jnp.asarray(1)), g, (u, 0.4 * (1 if g else -1), 0.0))
        _, plain, _, _ = env.step(s, hover(env, s))
        _, dear, _, _ = far.step(s, hover(env, s))
        assert float(plain - dear) == pytest.approx(0.5 * 0.2, abs=0.01)
    s = put(env, env.reset(jax.random.PRNGKey(0)).replace(gate=jnp.asarray(1)), 0, (0.5, -0.4, 0.0))
    assert float(env.step(s, hover(env, s))[1]) == pytest.approx(float(far.step(s, hover(env, s))[1]), abs=1e-6)


def test_sinking_fast_costs_and_climbing_does_not():
    """reward.sink: the vehicle has hardly more lift than its weight; what sinks at 0.5 m/s it cannot catch before the lower bar
    (2027-01-02 16:09)."""
    def r_at(sink, vz):
        e = Env(config.load(overrides=PAIR + [f"reward.sink={sink}", "reward.sink_from=0.25", "randomize.push_rate=0.0"]), randomize=False)
        s = e.reset(jax.random.PRNGKey(0))
        s = s.replace(body=s.body.replace(vel=jnp.array([0.0, 0.0, vz])))
        return float(e.step(s, jnp.zeros(4))[1])
    cost = {vz: r_at(0.0, vz) - r_at(2.0, vz) for vz in (-0.6, 0.1, 0.45, 0.65)}
    assert cost[-0.6] == pytest.approx(0.0, abs=1e-5) and cost[0.1] == pytest.approx(0.0, abs=1e-2)
    assert 0.0 < cost[0.45] < cost[0.65]
