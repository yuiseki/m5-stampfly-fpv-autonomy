"""The state policy in the flight tool: the same numbers as in training, and what ends its phase."""
import pickle
import time
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from stampfly_fpv import config, course as C, ppo, vehicle as V
from stampfly_fpv.deploy import StatePilot
from stampfly_fpv.env import Env
from stampfly_fpv.gate_filter import State
from stampfly_fpv.runner import GatePhase, gate_ready
from test_runner import FlightLink, LiveFrames, fly_policy

SETUP = "cardboard_table_short_measured"


@pytest.fixture(scope="module")
def env():
    return Env(config.load(overrides=[f"setup={SETUP}"]), randomize=True)


@pytest.fixture(scope="module")
def checkpoint(env, tmp_path_factory):
    p = ppo.ActorCritic().init(jax.random.PRNGKey(3), jnp.zeros(env.priv_dim()))
    p["params"]["Dense_2"]["kernel"] = p["params"]["Dense_2"]["kernel"] * 30          # so that it does something
    n = ppo.ObsNorm(jnp.full(env.priv_dim(), 0.1), jnp.full(env.priv_dim(), 0.5), jnp.asarray(1.0))
    f = tmp_path_factory.mktemp("ck") / "p.pkl"
    pickle.dump(dict(params=jax.device_get(p), norm=jax.device_get(n), state_policy=True), open(f, "wb"))
    return str(f)


def test_it_gives_the_sticks_the_policy_gives_in_training(env, checkpoint):
    fly = ppo.state_policy_fn(env, pickle.load(open(checkpoint, "rb")))
    for i in range(3):
        s = env.reset(jax.random.PRNGKey(i))
        s = s.replace(est=jnp.zeros_like(s.est), domain=s.domain.replace(vp=s.domain.vp.replace(att_bias=jnp.zeros(2))))
        for _ in range(i * 5):
            s, *_ = env.step(s, fly(s))
        s = s.replace(est=jnp.zeros_like(s.est))
        want = np.asarray(env.action_to_sticks(fly(s)))
        pl = StatePilot(checkpoint, -float(s.course.pos[0][2]))
        pl.reset(float(s.domain.hover_thr))
        pl.act_hist = np.asarray(s.act_hist)
        Rg = np.asarray(C.gate_rot(s.course.yaw[0]))
        got = pl.act(Rg.T @ np.asarray(s.body.pos - s.course.pos[0]), Rg.T @ np.asarray(s.body.vel),
                     Rg.T @ np.asarray(V.quat_to_rot(s.body.quat)), np.asarray(s.body.omega))
        assert np.allclose(got, want, atol=2e-3) and np.allclose(pl.act_hist[0], got)


def test_a_teacher_is_refused(checkpoint, tmp_path):
    d = pickle.load(open(checkpoint, "rb"))
    pickle.dump(dict(d, state_policy=False), open(tmp_path / "t.pkl", "wb"))
    with pytest.raises(ValueError, match="not a state policy"):
        StatePilot(str(tmp_path / "t.pkl"), 0.78)


def state(u, v=0.0, w=0.0, age=0.02, sd=0.02):
    return State(np.array([u, v, w]), np.array([0.3, 0.0, 0.0]), 0.0, np.full(10, sd), age)


class Tracker:
    """Flies through the gate at 1.5 m/s of test time as soon as it is asked."""
    half, n = 0.205, 0
    filter = SimpleNamespace(used=8, over_stand=lambda u, more=0.0, v=0.0: abs(u) < 0.27 + more, order=lambda t, *a, lift=None: Tracker.lifts.append(lift))
    lifts = []

    def __init__(self, s=None):
        self.s, self.t0 = s, None

    def state(self, now=None):
        if self.s is not None:
            return self.s
        self.t0 = self.t0 or time.time()
        return state(min(-0.9 + 1.0 * max(0.0, time.time() - self.t0 - 1.5), 0.5))


TELEM = SimpleNamespace(state_name="FLYING", stick_inhibit=False, att=[0, 0, 0], gyro=[0, 0, 0])


@pytest.mark.parametrize("s, why", [(state(0.31), "through the gate"), (state(-0.6, age=1.5), "no corner"),
                                    (state(0.1, age=2.1), "no corner"), (state(-0.15, v=0.18), "off the centre"), (None, "lost the gate")])
def test_what_ends_the_phase(checkpoint, s, why):
    tr = Tracker(s)
    if s is None:
        tr.state = lambda now=None: None
    kind, reason, _ = GatePhase(StatePilot(checkpoint, 0.78), tr, 0.7, 5.0, 0.205).step(0.0, TELEM)
    assert kind == "end" and why in reason


def test_off_the_centre_farther_away_is_the_policys_business(checkpoint):
    kind, sticks, info = GatePhase(StatePilot(checkpoint, 0.78), Tracker(state(-0.6, v=0.3)), 0.7, 5.0, 0.205).step(0.0, TELEM)
    assert kind == "sticks" and len(sticks) == 4 and info["est"].p[1] == 0.3


def test_it_flies_on_blind_through_the_opening(checkpoint):
    kind, *_ = GatePhase(StatePilot(checkpoint, 0.78), Tracker(state(0.1, age=1.5)), 0.7, 5.0, 0.205).step(0.0, TELEM)
    assert kind == "sticks"


def test_ready_only_when_sure_and_in_front():
    assert gate_ready(state(-0.9), 0.205)
    for s in (None, state(-0.9, sd=0.08), state(-0.9, age=0.5), state(-0.3), state(-0.9, v=0.8)):
        assert not gate_ready(s, 0.205)


def test_a_flight_through_the_gate_over_the_table(checkpoint, tmp_path):
    """The ToF reads 0.24 m over the table, below --min-alt: that must not end the phase in the opening."""
    link, log, tr = FlightLink(battery_mv=4200), fly_policy.Log(tmp_path / "g.csv"), Tracker()
    link.telem.gyro = [0.0, 0.0, 0.0]
    orig = link.set_sticks

    def set_sticks(*s):
        orig(*s)
        link.telem.tof_bottom_mm = 240 if abs(tr.state().p[0]) < 0.15 else 780
    link.set_sticks = set_sticks
    a = fly_policy.parse_args(["--port", "x", "--hold", "1.1", "--duration", "5", "--gate-policy", checkpoint])
    assert fly_policy.fly(a, link, StatePilot(checkpoint, 0.78), LiveFrames(), log, [0], tr) == 0
    log.close()
    rows = list(__import__("csv").DictReader(open(tmp_path / "g.csv")))
    pol = [r for r in rows if r["phase"] == "policy"]
    assert link.calls == ["takeoff", "hover", "land"] and float(pol[-1]["est_u"]) > 0.2
    assert len(tr.lifts) >= len(pol) - 1 and None not in tr.lifts                # the filter was told every throttle


def test_it_lands_when_it_cannot_find_the_gate(checkpoint, tmp_path, capsys):
    link, log, tr = FlightLink(battery_mv=4200), fly_policy.Log(tmp_path / "n.csv"), Tracker(state(-0.9, sd=0.3))
    a = fly_policy.parse_args(["--port", "x", "--hold", "1.1", "--find-timeout", "0.3", "--gate-policy", checkpoint])
    assert fly_policy.fly(a, link, StatePilot(checkpoint, 0.78), LiveFrames(), log, [0], tr) == 0
    log.close()
    assert link.calls == ["takeoff", "land"] and link.sticks == [] and "not found" in capsys.readouterr().out


def test_the_height_law_never_answers_the_wrong_way():
    from stampfly_fpv.deploy import height_throttle
    thr = [[height_throttle(0.72, w, vw, 1.0, 10.0, 6.0) for vw in np.linspace(-1, 1, 21)] for w in np.linspace(-0.4, 0.4, 17)]
    assert (np.diff(thr, axis=0) >= 0).all() and (np.diff(thr, axis=1) >= 0).all()          # lower or sinking faster: never less
    assert height_throttle(0.72, 0.0, 0.0, 1.0, 10.0, 6.0) == pytest.approx(0.72)
    assert height_throttle(0.72, 0.0, 0.0, 0.9, 10.0, 6.0) == pytest.approx(0.80)


def test_the_height_law_replaces_only_the_throttle(checkpoint):
    a, b = StatePilot(checkpoint, 0.78), StatePilot(checkpoint, 0.78, height_gains=(10.0, 6.0))
    for q in (a, b):
        q.reset(0.7)
    x = np.array([-0.5, 0.05, 0.1]), np.array([0.6, 0.0, 0.4]), np.eye(3), np.zeros(3)
    s, t = a.act(*x), b.act(*x)
    assert np.allclose(s[1:], t[1:]) and t[0] > 0.8 and b.act_hist[0][0] == t[0]


@pytest.mark.parametrize("mirror", [False, True])
def test_it_can_be_told_to_pass_beside_the_centre(checkpoint, mirror):
    """2027-01-02: of ten touches of a gate in simulated laps round two, seven were on the post of the side it turns to."""
    a, b = StatePilot(checkpoint, 0.78, mirror=mirror), StatePilot(checkpoint, 0.78, mirror=mirror)
    b.aside = -0.03
    for q in (a, b):
        q.reset(0.7)
    rest = np.array([0.6, 0.1, 0.0]), np.eye(3), np.zeros(3)
    on, left = np.array([-0.3, 0.0, 0.1]), np.array([-0.3, -0.03, 0.1])
    assert np.allclose(b.act(left, *rest), a.act(on, *rest))          # 3 cm to the left is the middle to it, whichever way round it is flown
    for q in (a, b):
        q.reset(0.7)
    assert not np.allclose(b.act(on, *rest), a.act(on, *rest))
    assert on[1] == 0.0                                                # and the caller's place stays as it is
    for q in (a, b):
        q.reset(0.7)
    far = np.array([-1.0, 0.0, 0.1])                                   # only at the gate: on the way back it came 3 cm nearer to a curtain
    assert np.allclose(b.act(far, *rest), a.act(far, *rest))


def test_the_climb_law_never_answers_the_wrong_way_either():
    from stampfly_fpv.deploy import climb_rate, height_stick
    c = [[climb_rate(height_stick(w, vw, 5.0, 0.5)) for vw in np.linspace(-1, 1, 21)] for w in np.linspace(-0.4, 0.4, 17)]
    assert (np.diff(c, axis=0) >= 0).all() and (np.diff(c, axis=1) >= 0).all() and np.abs(c).max() <= 0.5
    assert climb_rate(height_stick(0.05, 0.0, 5.0, 0.5)) == pytest.approx(0.25)          # 5 cm below: up at 0.25 m/s


def test_no_braking_in_the_opening(checkpoint):
    """It crossed the gate's plane at 1 m/s with the nose up, stopped 18 cm behind it and drifted back into the frame."""
    class Up:
        guide, act_hist = False, np.zeros((4, 4))

        def reset(self, h):
            pass

        def act(self, *a):
            self.act_hist = np.tile([0.7, 0.1, 0.8, 0.0], (4, 1))
            return np.array([0.7, 0.1, 0.8, 0.0])

    def pitch(u, v):
        s = state(u)._replace(v=np.array([v, 0.0, 0.0]))
        p = Up()
        kind, sticks, _ = GatePhase(p, Tracker(s), 0.7, 5.0, 0.205).step(0.0, TELEM)
        assert kind == "sticks" and p.act_hist[0][2] == sticks[2] and sticks[1] == 0.1
        return sticks[2]
    assert pitch(-0.6, 1.0) == 0.8                       # on the way there it may
    assert pitch(-0.3, 1.0) == 0.0 and pitch(0.1, 1.0) == 0.0
    assert pitch(0.1, 1.3) == 0.8                        # but not run away


def test_it_leaves_the_gate_along_its_normal_before_it_stops():
    from stampfly_fpv.runner import LeavePhase
    t = SimpleNamespace(state_name="FLYING", stick_inhibit=False, pos=[1.0, 2.0, -0.3], vel=[1.0, 0.0, 0.0], att=[0.0, 0.0, 0.5], gyro=[0, 0, 0])
    here = state(0.3, w=0.05)._replace(yaw=0.5)                      # turned 29 deg to the right of the gate's normal
    leave = LeavePhase(SimpleNamespace(guide=True), Tracker(here))
    kind, (up, roll, pitch, yaw), _ = leave.step(0.0, t)
    assert kind == "sticks" and up > 0.5 and pitch > 0                # 5 cm too low: up; faster than 0.6 m/s: brakes gently
    t.vel = [0.2, 0.0, 0.0]
    _, (_, roll, pitch, _), _ = leave.step(0.1, t)
    assert pitch < 0 and roll < 0                                     # on, and with the nose to the right that is also to its left
    t.pos, t.vel = [1.51, 2.0, -0.3], [0.6, 0.0, 0.0]
    assert leave.step(0.6, t)[1][2] > 0                               # far enough: now it stops
    t.vel = [0.1, 0.0, 0.0]
    kind, why, _ = leave.step(1.0, t)
    assert kind == "end" and why.startswith("clear of the gate")


def test_a_policy_told_its_hover_throttle_and_how_long_it_is_blind_is_told_so_in_flight(checkpoint, tmp_path):
    """estimator.tell_hover and tell_blind: a checkpoint remembers them, and the flight tool fills the same two places."""
    env = Env(config.load(overrides=["setup=loop_one_gate", "estimator.tell_hover=true", "estimator.tell_blind=true"]), randomize=True)
    d = dict(pickle.load(open(checkpoint, "rb")), tell=dict(hover=True, blind=True))
    pickle.dump(d, open(tmp_path / "t.pkl", "wb"))
    fly = ppo.state_policy_fn(env, d)
    s = env.reset(jax.random.PRNGKey(4))
    s = s.replace(est=jnp.zeros_like(s.est), blind=jnp.asarray(0.36), domain=s.domain.replace(vp=s.domain.vp.replace(att_bias=jnp.zeros(2))))
    want = np.asarray(env.action_to_sticks(fly(s)))
    pl = StatePilot(str(tmp_path / "t.pkl"), -float(s.course.pos[0][2]))
    pl.reset(float(s.domain.hover_thr))
    pl.act_hist, pl.blind = np.asarray(s.act_hist), 0.36
    Rg = np.asarray(C.gate_rot(s.course.yaw[0]))
    args = (Rg.T @ np.asarray(s.body.pos - s.course.pos[0]), Rg.T @ np.asarray(s.body.vel),
            Rg.T @ np.asarray(V.quat_to_rot(s.body.quat)), np.asarray(s.body.omega))
    assert np.allclose(pl.observe(*args), np.asarray(env.state_obs(s)), atol=1e-4)
    assert np.allclose(pl.act(*args), want, atol=2e-3)


def test_after_the_last_pass_the_policy_flies_on_until_it_is_beside_the_gate(checkpoint):
    """Taken from it 0.15 m behind the gate, already banked into its turn, the vehicle was carried back into the post: 4 of 96 simulated flights.
    The turn is what the policy can do."""
    tr = Tracker(state(-0.5))
    phase = GatePhase(StatePilot(checkpoint, 0.78), tr, 0.7, 60.0, 0.205, hand_over=0.15, laps=2, no_brake=None, lane=None, beside=0.45)
    ends = []
    way = [(-0.5, 0.0), (0.05, 0.0), (0.2, 0.2), (0.1, 0.6), (-0.5, 0.4), (-0.4, 0.0), (0.05, 0.0), (0.2, 0.2), (0.15, 0.40), (0.1, 0.50)]
    for i, (u, v) in enumerate(way):
        tr.s = state(u, v=v)
        ends.append(phase.step(0.1 * i, TELEM)[0] == "end")
    assert ends == [False] * 9 + [True] and phase.passes == 2


def test_with_corners_alone_the_policy_flies_on_until_it_sees_the_gate_again(checkpoint):
    """Behind the gate there is nothing to see: put down there after 8 s without a corner it was 0.3 m off (5 of 16 simulated flights)."""
    tr = Tracker(state(-0.5))
    phase = GatePhase(StatePilot(checkpoint, 0.78), tr, 0.7, 60.0, 0.205, hand_over=0.15, laps=1 + 1, no_brake=None, lane=None, seen=True)
    ends, way = [], [(-0.5, 0.0, 0.02), (0.05, 0.0, 0.3), (0.2, 0.3, 0.6), (-0.6, 0.4, 0.03), (-0.4, 0.0, 0.02), (0.05, 0.0, 0.3), (0.2, 0.2, 0.6),
                     (0.1, 0.7, 1.2), (-0.5, 0.6, 1.6), (-0.7, 0.4, 0.05), (-0.7, 0.3, 0.04)]
    for i, (u, v, age) in enumerate(way):
        tr.s = state(u, v=v, age=age)
        ends.append(phase.step(0.1 * i, TELEM)[0] == "end")
    assert ends == [False] * 10 + [True] and phase.passes == 2


def lap_phase(checkpoint, tr, laps=2):
    return GatePhase(StatePilot(checkpoint, 0.78), tr, 0.7, 60.0, 0.205, hand_over=0.15, laps=laps, no_brake=None, lane=None, seen=True)


def once_round(phase, tr, t):
    """Through the gate and back in front of it, blind: the time then."""
    for u, v, age in [(-0.5, 0.0, 0.1), (0.05, 0.0, 0.3), (0.2, 0.5, 0.6), (-0.3, 0.6, 1.5)]:
        tr.s = state(u, v=v, age=age)
        assert phase.step(t, TELEM)[0] != "end"
        t += 0.4
    return t


@pytest.mark.parametrize("late", [0.09, 0.14, 0.25])
def test_after_the_laps_pictures_that_come_late_show_the_gate_too(checkpoint, late):
    """The rule asked for a picture younger than 0.12 s. With pictures 0.12 s and more under way, 4 of 24 simulated flights flew on for up to
    four more laps with the gate in full view, until they touched something."""
    tr = Tracker(state(-0.5))
    phase = lap_phase(checkpoint, tr)
    t = once_round(phase, tr, once_round(phase, tr, 0.0))
    ends = []
    for i in range(6):                                                         # a new picture on every second step
        tr.s = state(-0.7, v=0.3, age=late + 0.02 * (i % 2))
        ends.append(phase.step(t + 0.02 * i, TELEM)[0] == "end")
    assert ends[:3] == [False, False, True]                                    # the second picture


def test_one_picture_after_the_laps_is_not_enough_however_often_it_is_used(checkpoint):
    tr = Tracker(state(-0.5))
    phase = lap_phase(checkpoint, tr)
    t = once_round(phase, tr, once_round(phase, tr, 0.0))
    for i in range(8):
        tr.s = state(-0.7, v=0.3, age=0.05 + 0.02 * i)
        assert phase.step(t + 0.02 * i, TELEM)[0] == "sticks"


def test_without_a_picture_of_the_gate_it_flies_one_more_lap_and_no_more(checkpoint):
    tr = Tracker(state(-0.5))
    phase = lap_phase(checkpoint, tr)
    t = once_round(phase, tr, once_round(phase, tr, 0.0))
    tr.s = state(-0.6, v=0.3, age=1.8)
    assert phase.step(t, TELEM)[0] == "sticks"                                 # not seen: round once more
    t = once_round(phase, tr, t + 0.1)
    tr.s = state(-0.6, v=0.3, age=1.8)
    kind, why, _ = phase.step(t, TELEM)
    assert kind == "end" and why == "through the gate 3 times" and phase.passes == 3


def coming(u, taken, now, vu=0.6, v=0.1):
    """On the way to the gate; the last picture was taken at `taken` and showed it."""
    return State(np.array([u, v, 0.0]), np.array([vu, 0.0, 0.0]), 0.0, np.full(10, 0.02), now - taken)


def gap_phase(checkpoint, wait=0.25, mirror=False):
    tr = Tracker(state(-1.0))
    tr.filter = SimpleNamespace(used=8, t=0.0, careful=True)
    return tr, GatePhase(StatePilot(checkpoint, 0.78, mirror=mirror), tr, 0.7, 60.0, 0.205, hand_over=0.15, laps=3, no_brake=None, lane=None, seen=True, wait=wait)


def step_at(tr, phase, now, u, taken, **kw):
    tr.filter.t, tr.s = taken, coming(u, taken, now, **kw)
    return phase.step(now, TELEM)


def test_pictures_held_up_well_in_front_of_the_gate_are_waited_for(checkpoint):
    """1.5 s without a picture just before the gate, flown on blind: 9 cm to the side and into the frame."""
    tr, phase = gap_phase(checkpoint)
    step_at(tr, phase, 1.0, -0.90, 0.9)
    assert phase.waiting is None
    kind, sticks, _ = step_at(tr, phase, 1.2, -0.80, 0.9)
    assert kind == "sticks" and phase.waiting is not None and phase.waits == 1
    assert sticks[2] > 0.1                                                     # nose up: it brakes
    assert -0.80 < phase.waiting[0] < -0.55                                    # to where it can stop
    assert np.allclose(phase.pilot.act_hist[0], sticks)                        # what was sent, for when the policy has them again
    assert step_at(tr, phase, 2.6, -0.62, 0.9, vu=0.0)[0] == "sticks"          # 1.7 s: it goes on waiting, before the first pass too
    step_at(tr, phase, 2.62, -0.62, 2.55, vu=0.0)
    assert phase.waiting is None and phase.waits == 1                          # there is one


def test_too_near_to_stop_it_flies_through(checkpoint):
    tr, phase = gap_phase(checkpoint)
    step_at(tr, phase, 1.0, -0.50, 0.9)
    step_at(tr, phase, 1.2, -0.42, 0.9, vu=0.7)
    assert phase.waiting is None


def test_out_of_view_of_the_gate_there_is_nothing_to_wait_for(checkpoint):
    """Behind the gate, or coming round with pictures that did not show it, a wait would only make the blind time longer."""
    tr, phase = gap_phase(checkpoint)
    tr.filter.t, tr.s = 0.9, coming(-0.9, 0.0, 1.2)                            # corners last seen 0.9 s before the last picture
    phase.step(1.2, TELEM)
    assert phase.waiting is None
    step_at(tr, phase, 1.3, 0.3, 0.9)
    assert phase.waiting is None


def test_it_does_not_wait_for_ever_nor_unasked(checkpoint):
    tr, phase = gap_phase(checkpoint)
    step_at(tr, phase, 1.2, -0.80, 0.9)
    kind, why, _ = step_at(tr, phase, 4.2, -0.65, 0.9, vu=0.0)
    assert kind == "end" and "no picture" in why
    tr, phase = gap_phase(checkpoint, wait=None)
    step_at(tr, phase, 1.2, -0.80, 0.9)
    assert phase.waiting is None


def test_the_mirrored_policys_history_has_the_wait_mirrored(checkpoint):
    tr, phase = gap_phase(checkpoint, mirror=True)
    sticks = step_at(tr, phase, 1.2, -0.80, 0.9, v=0.3)[1]
    assert np.allclose(phase.pilot.act_hist[0], np.array(sticks) * [1, -1, 1, -1])


def test_it_can_be_told_to_fly_above_the_centre(checkpoint):
    """2027-01-02: of some 60 passes none was more than 7 cm high, several were 8 to 14 cm low, and two flights ended on the lower bar."""
    a, b = StatePilot(checkpoint, 0.78), StatePilot(checkpoint, 0.78)
    b.above = 0.04
    for q in (a, b):
        q.reset(0.7)
    rest = np.array([0.6, 0.1, 0.0]), np.eye(3), np.zeros(3)
    up, on = np.array([-0.8, 0.0, -0.04]), np.array([-0.8, 0.0, 0.0])
    assert np.allclose(b.act(up, *rest), a.act(on, *rest))            # 4 cm above is the middle to it
    assert up[2] == -0.04
