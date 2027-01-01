"""One gate flown round and round (course.loop): through it, round its side, back in front, and through again."""
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from stampfly_fpv import config, course as C, vehicle as V
from stampfly_fpv.env import Env
from stampfly_fpv.gate_filter import N, GateFilter, State
from stampfly_fpv.runner import GatePhase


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
    d = [float(env.loop_dist(jnp.array((p[0], p[1] * env.loop_side, p[2])), p[0] >= 0)) for p in way]
    assert d[0] == pytest.approx(2 * R, abs=0.02) and d[-1] == pytest.approx(0.05, abs=1e-3)
    assert d[3] == pytest.approx(d[4], abs=0.03) and d[2] < d[0] and all(a > b - 1e-6 for a, b in zip(d[2:], d[3:]))


def test_a_pass_goes_on_to_the_next_lap_without_a_penalty(env):
    s = put(env, env.reset(jax.random.PRNGKey(0)), (-0.005, 0, 0), (0.8, 0, 0))
    s, r, done, info = env.step(s, hover(env, s))
    assert bool(info["passed"]) and int(s.gate) == 1 and not bool(done) and float(r) > 5
    assert float(s.prev_dist) == pytest.approx(2 * env.loop_radius, abs=0.05)


@pytest.mark.parametrize("rel, ends", [((0.005, 1.0, 0.0), False),       # round the asked side
                                       ((0.005, -1.0, 0.0), True),       # round the other side
                                       ((0.005, 0.0, 0.0), True),        # back through the opening
                                       ((0.005, 0.0, -0.5), True)])      # back over the top
def test_the_way_back_leads_round_the_asked_side_only(env, rel, ends):
    s0 = env.reset(jax.random.PRNGKey(0)).replace(gate=jnp.asarray(1))
    rel = (rel[0], rel[1] * env.loop_radius * env.loop_side, rel[2])
    s, _, done, _ = env.step(put(env, s0, rel, (-0.8, 0, 0)), hover(env, s0))
    assert bool(done) == ends and int(s.gate) == 1 and int(s.outcome) == (3 if ends else 0)


def test_the_wrong_side_earns_nothing_for_being_in_front_again(env):
    s0 = env.reset(jax.random.PRNGKey(0)).replace(gate=jnp.asarray(1))
    _, r, done, _ = env.step(put(env, s0, (0.005, -env.loop_radius * env.loop_side, 0.0), (-0.8, 0, 0)), hover(env, s0))
    assert bool(done) and float(r) < -env.rw["crash"] + 0.5


def test_the_last_pass_ends_it(env):
    """At the pass itself: the policy sees the same on every lap and cannot fly the end of the last one differently."""
    s = put(env, env.reset(jax.random.PRNGKey(0)).replace(gate=jnp.asarray(2)), (-0.005, 0, 0), (0.8, 0, 0))
    s, _, done, _ = env.step(s, hover(env, s))
    assert bool(done) and int(s.gate) == 3 and int(s.outcome) == 1


def test_the_estimate_drifts_only_while_the_gate_is_out_of_view():
    env = Env(config.load(overrides=["setup=loop_one_gate"]), randomize=True)
    s = env.reset(jax.random.PRNGKey(1))

    def drift(rel, yaw):
        q = put(env, s, rel, yaw=yaw)
        q = q.replace(est=jnp.zeros(10).at[6].set(0.1))
        return float(env.next_estimate_error(q)[3] - 0.1 * env.n_ctrl * env.ctrl_dt)
    assert drift((-1.0, 0.7, 0.0), np.pi) == pytest.approx(0.0, abs=1e-6)       # looking away: velocity error adds up
    assert abs(drift((-1.0, 0.0, 0.0), 0.0)) > 1e-5                             # in view: held by the corners


@pytest.mark.parametrize("edge,held", [(0.0, True), (70.0, False)])
def test_nearly_edge_on_the_gate_gives_no_position(edge, held):
    env = Env(config.load(overrides=["setup=loop_one_gate", f"estimator.edge_deg={edge}"]), randomize=True)
    q = put(env, env.reset(jax.random.PRNGKey(1)), (-0.32, 1.2, 0.0), yaw=-np.pi / 2 + 0.26)      # 75 deg off the axis, looking at it
    q = q.replace(est=jnp.zeros(10).at[6].set(0.1))
    away = float(env.next_estimate_error(q)[3] - 0.1 * env.n_ctrl * env.ctrl_dt)
    assert (abs(away) > 1e-6) == held

def test_there_is_room_to_go_round(env):
    for i in range(20):
        c = env.reset(jax.random.PRNGKey(i)).course
        assert float(jnp.abs(c.pos[0][1])) + env.loop_radius + env.radius < float(env.room[1]) / 2


class Way:
    """A tracker whose estimate follows the given states, one per step."""
    half, n = 0.205, 0

    def __init__(self, states):
        self.s, self.filter = list(states), SimpleNamespace(used=0)

    def state(self, now=None):
        return self.s.pop(0) if len(self.s) > 1 else self.s[0]


def est(u, v=0.0, fwd=0.5, age=0.0):
    return State(np.array([u, v, 0.0]), np.array([fwd, 0.0, 0.0]), 0.0, np.full(10, 0.02), age)


def phase(states, laps):
    pilot = SimpleNamespace(reset=lambda h: None, act=lambda *a: (0.5, 0, 0, 0))
    ph = GatePhase(pilot, Way(states), 0.6, 60.0, 0.205, laps=laps)
    m = SimpleNamespace(state_name="FLYING", stick_inhibit=False, att=[0, 0, 0], gyro=[0, 0, 0])
    for i in range(len(states)):
        kind, out, _ = ph.step(0.02 * i, m)
        if kind == "end":
            return i, out
    return len(states), None


ROUND = [est(-0.1), est(0.1), est(0.35, age=0.8), est(0.1, 0.75, -0.5, 2.0), est(-0.1, 0.75, -0.5, 3.0), est(-0.6, 0.2, 0.2)]


def test_the_flight_phase_goes_on_for_the_laps_asked():
    assert phase(ROUND, 1) == (2, "through the gate")
    assert phase(ROUND + [est(-0.1), est(0.1), est(0.35)], 2) == (8, "through the gate 2 times")


def test_the_flight_phase_ends_when_the_loop_goes_wrong():
    assert "off the centre" in phase(ROUND + [est(-0.1, 0.19)], 2)[1]
    assert "past the gate" in phase(ROUND + [est(-0.3, 0.4), est(0.05, 0.4)], 2)[1]
    assert "no corner" in phase(ROUND[:4] + [est(-0.5, 0.75, -0.5, 6.0)], 2)[1]
    assert "no corner" in phase([est(-0.5, age=1.5)], 2)[1]                       # before the first pass as ever


def test_beside_the_stand_the_height_counts_and_behind_the_gate_corners_do_not():
    cfg = config.load(overrides=["setup=loop_one_gate"])
    f = GateFilter(cfg)
    assert f.over_stand(0.0) and f.over_stand(0.0, v=0.2) and not f.over_stand(0.0, v=0.75)
    for i in range(3):
        f.telemetry(0.02 * i, [0, 0, 0], [0, 0, 0], 0.7)
    f.x, f.C, f.t, f.last_fix = np.zeros(N), np.eye(N) * 0.01, 0.0, -1.0
    f.x[0], f.x[9] = 0.6, 0.8
    f.frame(0.04, np.full((8, 2), 300.0), np.ones(8, bool))                       # eight corners in one place are none
    assert f.used == 0 and f.last_fix == -1.0


def test_behind_the_gate_a_loop_may_brake():
    """The way back begins with the nose up. Held to the single pass's rule, never to brake behind the gate, 6 of 40 flights made
    three laps and most drifted off; with the rule in the opening alone, 28 of 40."""
    def pitch(s):
        pilot = SimpleNamespace(reset=lambda h: None, act=lambda *a: np.array([0.5, 0.0, 0.8, 0.0]), act_hist=np.zeros((4, 4)))
        m = SimpleNamespace(state_name="FLYING", stick_inhibit=False, att=[0, 0, 0], gyro=[0, 0, 0])
        kind, out, _ = GatePhase(pilot, Way([s]), 0.6, 60.0, 0.205, laps=3).step(0.0, m)
        assert kind == "sticks"
        return out[2]
    assert pitch(est(0.4)) == 0.8 and pitch(est(0.1, 0.75, -0.5)) == 0.8      # turning round, and on the way back
    assert pitch(est(-0.1)) == 0.0 and pitch(est(0.1)) == 0.0                 # in the opening


def test_a_mirrored_policy_flies_the_mirror_image():
    from stampfly_fpv.deploy import StatePilot
    rng = np.random.default_rng(0)

    def make(mirror):
        q = StatePilot.__new__(StatePilot)
        r = np.random.default_rng(1)
        q.layers = [(r.normal(0, 0.3, s), r.normal(0, 0.1, s[1])) for s in ((44, 16), (16, 16), (16, 4))]
        q.mean, q.std, q.guide, q.gate_z, q.H, q.mirror, q.height_gains, q.lift = 0.0, 1.0, True, -0.76, 4, mirror, (5.0, 0.5), 0.0
        q.reset(0.5)
        return q
    a, b = make(False), make(True)
    n = a.observe(np.zeros(3), np.zeros(3), np.eye(3), np.zeros(3)).size
    for q in (a, b):
        r = np.random.default_rng(1)
        q.layers[0] = (r.normal(0, 0.3, (n, 16)), q.layers[0][1])
    m = np.array([1.0, -1.0, 1.0])
    from stampfly_fpv.gate_filter import body_rot
    for _ in range(6):
        p, v, w = rng.normal(0, 0.3, 3), rng.normal(0, 0.3, 3), rng.normal(0, 0.5, 3)
        roll, pitch, yaw = rng.normal(0, 0.3, 3)
        x = a.act(p, v, body_rot(roll, pitch, yaw), w)
        y = b.act(p * m, v * m, body_rot(-roll, pitch, -yaw), w * np.array([-1.0, 1.0, -1.0]))
        assert np.allclose(y, x * np.array([1.0, -1.0, 1.0, -1.0]))


def test_the_way_back_is_higher_only_away_from_the_gate():
    seen = []
    pilot = SimpleNamespace(reset=lambda h: None, lift=0.0)
    pilot.act = lambda *_: seen.append(pilot.lift) or np.array([0.5, 0.0, 0.0, 0.0])
    pilot.act_hist = np.zeros((4, 4))
    ph = GatePhase(pilot, Way(ROUND), 0.6, 60.0, 0.205, laps=2, back_lift=0.15)
    m = SimpleNamespace(state_name="FLYING", stick_inhibit=False, att=[0, 0, 0], gyro=[0, 0, 0])
    for i in range(len(ROUND)):
        ph.step(0.02 * i, m)
    assert seen == [0.0, 0.0, 0.15, 0.15, 0.15, 0.0]


def test_what_stands_round_the_loop_ends_it():
    c = config.load(overrides=["setup=loop_one_gate", "course.keep=[1.3,1.0,1.0,0.25]"])
    e = Env(c)
    s = e.reset(jax.random.PRNGKey(0))
    crs, r = s.course, e.radius
    from stampfly_fpv import course as C
    at = lambda u, v: bool(e._collides(crs.pos[0] + C.gate_rot(crs.yaw[0]) @ jnp.array([u, v, 0.0]), crs))      # noqa: E731
    assert not at(0.5, 0.24 - r) and at(0.5, 0.26 - r) and not at(0.5, -0.99 + r) and at(0.5, -1.01 + r)
    assert at(1.01 - r, -0.4) and at(-1.31 + r, -0.4) and not at(-1.2 + r, -0.4)


def test_the_height_law_of_the_flight_holds_the_height_in_training():
    e = Env(config.load(overrides=["setup=loop_one_gate", "action.guide=true", "action.height_law=[5,0.5]"]))
    s = e.reset(jax.random.PRNGKey(1))
    z = float(s.course.pos[0][2])
    s = s.replace(body=s.body.replace(pos=s.body.pos.at[2].set(z + 0.15)))
    step = jax.jit(e.step)
    for _ in range(50):
        s, *_ = step(s, jnp.array([-1.0, 0.0, 0.0, 0.0]))          # whatever the policy says about it
    assert abs(float(s.body.pos[2]) - z) < 0.05


def test_a_correction_beside_the_gate_on_the_way_back_is_no_crossing():
    """Four of five simulated flights that did not make three laps were landed for it."""
    pilot = SimpleNamespace(reset=lambda h: None, act=lambda *a: np.array([0.5, 0.0, 0.0, 0.0]), act_hist=np.zeros((4, 4)))
    m = SimpleNamespace(state_name="FLYING", stick_inhibit=False, att=[0, 0, 0], gyro=[0, 0, 0])
    way = [est(-0.5), est(-0.2), est(0.05), est(0.6, 0.4, -0.5), est(0.02, 0.7, -0.5), est(-0.01, 0.7, -0.5), est(0.02, 0.7, -0.5),
           est(-0.6, 0.5, -0.3), est(-0.2), est(0.05)]
    ph = GatePhase(pilot, Way(way), 0.6, 60.0, 0.205, laps=3)
    kinds = [ph.step(0.1 * i, m)[0] for i in range(len(way))]
    assert set(kinds) == {"sticks"} and ph.passes == 2
    ph = GatePhase(pilot, Way([est(-0.5), est(-0.2, 0.1), est(0.02, 0.7)]), 0.6, 60.0, 0.205, laps=3)       # past it on the outside
    assert [ph.step(0.1 * i, m)[0] for i in range(3)][-1] == "end"


def test_turning_to_the_other_side_behind_the_gate_costs(env):
    side = env.loop_side
    at = lambda u, v, deg: float(env.wrong_turn(jnp.array([u, side * v, 0.0]), side * np.radians(deg)))    # noqa: E731
    assert at(0.2, 0.0, -90) == 1.0 and at(-0.1, 0.0, -60) == 1.0          # to the wall
    assert at(0.2, 0.0, 90) == 0.0 and at(0.5, 0.3, 170) == 0.0            # to the side it goes round, and about
    assert at(-0.2, 0.0, -10) == 0.0                                       # a little, to aim at the gate
    assert at(0.0, 0.7, -90) == 0.0 and at(-0.8, 0.4, -60) == 0.0          # from beside it and from in front the gate lies there


class Still:
    """A tracker whose estimate stands still just behind the gate, and a pilot who brakes."""
    def __init__(self, u):
        self.n, self.filter, self.u = 0, SimpleNamespace(used=0, go_on=False), u

    def state(self, now):
        return State(np.array([self.u, 0.0, 0.0]), np.array([0.5, 0.0, 0.0]), 0.0, np.zeros(12), 0.1)


def test_the_ban_on_braking_in_the_opening_ends_although_the_estimate_stands_still():
    pilot = SimpleNamespace(reset=lambda h: None, act=lambda *a: np.array([0.5, 0.0, 1.0, 0.0]), act_hist=np.zeros((4, 4)))
    phase = GatePhase(pilot, Still(-0.1), 0.5, 18.0, 0.2125, laps=3, send=False)
    telem = SimpleNamespace(att=(0.0, 0.0, 0.0), gyro=(0.0, 0.0, 0.0))
    phase.step(0.0, telem)
    phase.tracker.u = 0.18
    brake = [phase.step(0.02 * i, telem)[1][2] for i in range(1, 100)]
    assert brake[0] == 0.0 and brake[40] == 0.0 and brake[60] == 1.0 and brake[-1] == 1.0


def test_in_the_opening_the_roll_keeps_the_middle_whatever_the_policy_wants():
    pilot = SimpleNamespace(reset=lambda h: None, act=lambda *a: np.array([0.5, 1.0, 0.0, 0.0]), act_hist=np.zeros((4, 4)), mirror=True)
    phase = GatePhase(pilot, Still(-0.1), 0.5, 18.0, 0.2125, laps=3, send=False)
    telem = SimpleNamespace(att=(0.0, 0.0, 0.0), gyro=(0.0, 0.0, 0.0))
    see = lambda u, v: State(np.array([u, v, 0.0]), np.array([0.5, 0.0, 0.0]), 0.0, np.zeros(12), 0.1)         # noqa: E731
    for u, v, want in ((-0.6, 0.0, 1.0), (-0.1, 0.0, 0.0), (0.2, 0.08, -0.11), (0.2, -0.08, 0.11), (0.35, 0.0, 1.0)):
        phase.tracker.state = lambda now, s=see(u, v): s
        assert phase.step(0.1, telem)[1][1] == pytest.approx(want, abs=0.01), u
        if u == 0.2:
            assert pilot.act_hist[0][1] == pytest.approx(-want, abs=0.01)              # the policy's history is mirrored


def test_the_simulated_lane_is_the_one_flown():
    from stampfly_fpv.runner import lane_roll
    env = Env(config.load(overrides=["setup=loop_one_gate", "action.lane=[-0.35,0.30]"]), randomize=False)
    s0 = env.reset(jax.random.PRNGKey(0))
    a = env.sticks_to_action(jnp.array([s0.domain.hover_thr, 1.0, 0.0, 0.0]))
    roll = lambda rel, vel: float(env.step(put(env, s0, rel, vel), a)[0].act_hist[0][1])                 # noqa: E731
    assert roll((-0.1, 0.05, 0.0), (0.5, 0.1, 0.0)) == pytest.approx(lane_roll(0.05, 0.1), abs=1e-3)
    assert roll((-0.6, 0.05, 0.0), (0.5, 0.1, 0.0)) == 1.0 and roll((0.2, 0.0, 0.0), (-0.3, 0.0, 0.0)) == 1.0


def test_the_estimate_gets_ahead_in_the_last_stretch_before_the_gate():
    env = Env(config.load(overrides=["setup=loop_one_gate", "estimator.ahead=[0.1,0.1,0.0]", "estimator.velocity=0.0", "estimator.wander=0.0",
                                         "estimator.coast_from=0.35", "estimator.coast_velocity=0.0"]), randomize=True)
    s = put(env, env.reset(jax.random.PRNGKey(1)), (-0.25, 0.0, 0.0), (0.5, 0.0, 0.0))
    s = s.replace(est=jnp.zeros(10))
    for _ in range(25):
        s = s.replace(est=env.next_estimate_error(s))
    assert float(s.est[3]) == pytest.approx(0.1, abs=0.005) and abs(float(s.est[4])) < 1e-6


def test_the_policy_is_told_for_how_long_the_gate_has_been_out_of_view():
    """estimator.tell_blind: a policy that knows its position is stale can aim for the middle, or look first."""
    env = Env(config.load(overrides=["setup=loop_one_gate", "estimator.tell_blind=true"]), randomize=True)
    s = env.reset(jax.random.PRNGKey(1))
    assert float(s.blind) == 0.0
    dt = env.n_ctrl * env.ctrl_dt
    away = put(env, s, (-1.0, 0.7, 0.0), yaw=np.pi)
    b1 = env.next_blind(away)
    b2 = env.next_blind(away.replace(blind=b1))
    assert float(b1) == pytest.approx(dt) and float(b2) == pytest.approx(2 * dt)
    assert float(env.state_obs(away.replace(blind=jnp.asarray(0.6)))[-2]) == pytest.approx(0.3)
    assert float(env.state_obs(away.replace(blind=jnp.asarray(9.0)))[-2]) == pytest.approx(1.0)      # capped at 2 s
    seen = put(env, s.replace(blind=jnp.asarray(0.6)), (-1.0, 0.0, 0.0), yaw=0.0)
    assert float(env.next_blind(seen)) == 0.0
    s2, *_ = env.step(away, hover(env, away))
    assert float(s2.blind) > 0.0


def test_without_tell_blind_the_observation_is_as_before():
    env = Env(config.load(overrides=["setup=loop_one_gate"]), randomize=True)
    s = env.reset(jax.random.PRNGKey(1)).replace(blind=jnp.asarray(0.6))
    assert float(env.state_obs(s)[-2]) == 0.0


def test_in_view_can_be_counted_corner_by_corner():
    """estimator.min_corners: the gate gives a position while that many of its eight corners are inside the picture
    of the real camera, wherever the vehicle is: near, far, behind or beside."""
    env = Env(config.load(overrides=["setup=loop_one_gate", "estimator.min_corners=4", "estimator.edge_deg=75"]), randomize=True)
    s = env.reset(jax.random.PRNGKey(1))
    s = s.replace(domain=s.domain.replace(cam_pitch=jnp.asarray(0.0), cam_roll=jnp.asarray(0.0)))
    out = lambda rel, yaw: bool(env._out_of_view(put(env, s, rel, yaw=yaw)))
    n = lambda rel, yaw: int(env.corners_in_view(put(env, s, rel, yaw=yaw)))
    assert n((-1.0, 0.0, 0.0), 0.0) == 8 and not out((-1.0, 0.0, 0.0), 0.0)            # in front, looking at it
    assert n((-1.0, 0.0, 0.0), np.pi) == 0 and out((-1.0, 0.0, 0.0), np.pi)            # looking away
    assert not out((-1.0, 0.0, 0.0), np.radians(30))                                    # 30 deg off: still all in the picture
    assert out((-1.0, 0.0, 0.0), np.radians(60))                                        # 60 deg off: outside 41 deg half-width
    assert n((-0.15, 0.0, 0.0), 0.0) == 0                                               # in the opening's mouth: none left
    assert 4 <= n((-0.45, 0.0, 0.0), 0.0) <= 8
    assert not out((1.0, 0.0, 0.0), np.pi)                                              # from behind, looking back at it
    assert out((0.0, 1.0, 0.0), -np.pi / 2)                                             # edge-on
    assert not out((-0.7, 0.7, 0.0), -np.pi / 4)                                        # 45 deg from the side, looking at it


def test_a_map_of_the_room_gives_a_position_where_the_gate_does_not():
    """estimator.background: pictures matched against a map of the room place the vehicle whatever it looks at, except
    in stretches of background_gap seconds that fail with probability background_miss."""
    base = ["setup=loop_one_gate", "estimator.min_corners=4", "estimator.background=true", "estimator.background_gap=0.3"]
    s0 = None
    for miss, want in ((0.0, 0.0), (1.0, 1.0), (0.3, 0.3)):
        env = Env(config.load(overrides=base + [f"estimator.background_miss={miss}"]), randomize=True)
        s0 = env.reset(jax.random.PRNGKey(1))
        away = put(env, s0, (-1.0, 0.7, 0.0), yaw=np.pi)                    # the gate behind its back
        n = int(0.3 / (env.n_ctrl * env.ctrl_dt))
        out = [bool(env._out_of_view(away.replace(tick=jnp.asarray(k * n)))) for k in range(200)]
        assert np.mean(out) == pytest.approx(want, abs=0.1)
        same = [bool(env._out_of_view(away.replace(tick=jnp.asarray(5 * n + j)))) for j in range(n)]
        assert len(set(same)) == 1                                          # a failure lasts its whole stretch
    seen = put(env, s0, (-1.0, 0.0, 0.0), yaw=0.0)
    assert not any(bool(env._out_of_view(seen.replace(tick=jnp.asarray(k * 15)))) for k in range(50))


def test_the_policy_can_be_told_how_much_throttle_it_takes_to_hover():
    """estimator.tell_hover: a vehicle that hovers near full throttle has no thrust to spare for hard turns; the
    flight tool measures the hover throttle before the policy starts, so the policy may know it."""
    env = Env(config.load(overrides=["setup=loop_one_gate", "estimator.tell_hover=true"]), randomize=True)
    s = env.reset(jax.random.PRNGKey(1))
    for h in (0.55, 0.70):
        q = s.replace(domain=s.domain.replace(hover_thr=jnp.asarray(h)))
        assert float(env.state_obs(q)[-4]) == pytest.approx(h - 0.55)
    off = Env(config.load(overrides=["setup=loop_one_gate"]), randomize=True)
    assert float(off.state_obs(off.reset(jax.random.PRNGKey(1)))[-4]) == pytest.approx(Env.STATE_HOVER - 0.55)


def test_coming_at_the_gate_from_the_side_costs_and_from_straight_ahead_does_not():
    """reward.cone: close in front of the gate (within cone_len, less than cone_wide off its axis) each step costs by how
    far off the axis the vehicle is for its distance; a path that slides in along the frame has no room for an error."""
    def r_at(cone, rel):
        env = Env(config.load(overrides=["setup=loop_one_gate", f"reward.cone={cone}"]), randomize=False)
        s0 = env.reset(jax.random.PRNGKey(0))
        return float(env.step(put(env, s0, rel), hover(env, s0))[1])
    for rel, costs in (((-0.5, 0.0, 0.0), False), ((-0.3, 0.04, 0.0), False), ((-0.1, 0.4, 0.0), True),
                       ((-0.1, 0.0, 0.3), True), ((-0.1, 0.75, 0.0), False), ((-0.9, 0.45, 0.0), False),
                       ((0.3, 0.4, 0.0), False)):
        d = r_at(0.0, rel) - r_at(0.2, rel)
        assert (d > 0.1) == costs and d > -1e-4, (rel, d)
    assert r_at(0.0, (-0.1, 0.4, 0.0)) - r_at(0.2, (-0.1, 0.4, 0.0)) == pytest.approx(0.2, abs=0.02)   # at most cone


def test_swinging_out_wide_costs_by_how_far_and_a_tight_way_round_does_not():
    """reward.swing: each step on the side it goes round costs by how far out it is beyond swing_from. What stands there is a bed."""
    def r_at(swing, rel):
        env = Env(config.load(overrides=["setup=loop_one_gate", f"reward.swing={swing}", "reward.swing_from=0.6"]), randomize=False)
        s0 = env.reset(jax.random.PRNGKey(0))
        rel = (rel[0], rel[1] * env.loop_side, rel[2])
        return float(env.step(put(env, s0, rel), hover(env, s0))[1])
    cost = lambda *rel: r_at(0.0, rel) - r_at(1.0, rel)                     # noqa: E731
    assert cost(-0.3, 1.0, 0.0) == pytest.approx(0.4, abs=0.02) and cost(0.4, 0.8, 0.0) == pytest.approx(0.2, abs=0.02)
    assert cost(-0.3, 0.5, 0.0) == pytest.approx(0.0, abs=1e-4) and cost(-0.8, 0.0, 0.0) == pytest.approx(0.0, abs=1e-4)


def test_accelerations_no_model_explains_are_as_large_as_asked():
    """randomize.rough: what another project saw on its real flights besides its model, as something to try a policy with."""
    base = ["setup=loop_one_gate"]
    calm, rough = (Env(config.load(overrides=base + o), randomize=True) for o in ([], ["randomize.rough=true"]))
    s = calm.reset(jax.random.PRNGKey(3))
    n = 400
    ks = jnp.arange(n) * 41                                       # ticks far enough apart to be drawn anew
    a = jax.jit(jax.vmap(lambda k: jnp.concatenate(rough._rough(s.replace(tick=k)))))(ks)
    assert np.std(np.asarray(a[:, 0:2]), axis=0) == pytest.approx([20.0, 20.0], rel=0.15) and float(jnp.std(a[:, 2])) == pytest.approx(2.0, rel=0.15)
    assert float(jnp.std(a[:, 5])) == pytest.approx(0.8, rel=0.15) and 0.2 < float(jnp.mean(a[:, 5])) < 0.6       # and some lift missing
    assert np.abs(np.asarray(a[:, 3:5])).max() == 0.0
    stick = jnp.array([float(calm.neutral(s.domain)) * 2 - 1, 0.0, 0.0, 0.0])
    c, r = calm._tick(s, stick)[0], rough._tick(s, stick)[0]
    assert float(jnp.abs(c.body.omega - r.body.omega).max()) > 1e-4
