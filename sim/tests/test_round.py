"""Laps by a policy that was trained for one pass: the way back is a formula (runner.BackPhase, RoundPhase)."""
from types import SimpleNamespace

import numpy as np
import pytest

from stampfly_fpv.gate_filter import State
from stampfly_fpv.runner import BackPhase, RoundPhase


class World:
    """A vehicle that tilts at once, seen by a tracker without error. In the gate frame, heading included."""
    def __init__(self, p, yaw=0.0, see=lambda p, yaw: True):
        self.p, self.v, self.yaw, self.t, self.see, self.seen = np.array([*p, 0.0]), np.zeros(3), yaw, 0.0, see, 0.0
        self.n, self.filter, self.path = 0, SimpleNamespace(used=8, go_on=False, attitude=lambda t: (0.0, 0.0, self.yaw)), []

    def state(self, now):
        self.seen = now if self.see(self.p, self.yaw) else self.seen
        return State(self.p.copy(), self.v.copy(), self.yaw, np.full(12, 0.01), now - self.seen)

    def telem(self):
        return SimpleNamespace(state_name="FLYING", stick_inhibit=False, pos=(self.p[0], self.p[1], -0.86), vel=tuple(self.v),
                               att=(0.0, 0.0, self.yaw), gyro=(0.0, 0.0, 0.0))

    def fly(self, sticks):
        up, right, pitch, turn = sticks
        a, b = 9.81 * np.tan(np.radians(30) * -pitch), 9.81 * np.tan(np.radians(30) * right)
        self.v[:2] += 0.02 * np.array([np.cos(self.yaw) * a - np.sin(self.yaw) * b, np.sin(self.yaw) * a + np.cos(self.yaw) * b])
        self.p += 0.02 * self.v
        self.yaw += 0.02 * 5.0 * turn
        self.t += 0.02
        self.path.append((*self.p[:2], self.yaw))


@pytest.mark.parametrize("side", [1, -1])
def test_the_way_back_keeps_clear_of_the_gate_and_ends_in_front_of_it(side):
    w = World((0.35, 0.03))
    back = BackPhase(SimpleNamespace(guide=True), w, side)
    for _ in range(900):
        kind, out, _ = back.step(w.t, w.telem())
        if kind == "end":
            break
        w.fly(out)
    assert out == "in front again" and w.t < 10
    u, v, yaw = np.array(w.path).T
    beside = abs(u) < 0.2
    assert (side * v[beside] > 0.55).all() and v[beside].size                    # round the asked side, 27 cm and more from the frame
    assert (side * v).min() > -0.15                                              # and never to the other side, where the wall is
    assert (side * yaw).min() > -1.1 and (side * yaw).max() < 0.1                 # it only ever turns towards the gate, by a glance
    assert -1.3 < u[-1] < -0.7 and abs(v[-1]) < 0.15 and abs(yaw[-1]) < 0.2


def test_it_does_not_hand_over_without_seeing_the_gate():
    w = World((0.35, 0.0), see=lambda p, yaw: p[0] > 0)
    back = BackPhase(SimpleNamespace(guide=True), w, 1, timeout=9.0)
    for _ in range(900):
        kind, out, _ = back.step(w.t, w.telem())
        if kind == "end":
            break
        w.fly(out)
    assert out == "did not find the gate again"


def test_it_does_not_come_in_from_the_side_before_it_has_seen_the_gate():
    w = World((0.35, 0.0), see=lambda p, yaw: p[0] > 0 or p[0] < -1.0)               # in view later than hoped
    back = BackPhase(SimpleNamespace(guide=True), w, 1)
    for _ in range(900):
        kind, out, _ = back.step(w.t, w.telem())
        if kind == "end":
            break
        w.fly(out)
    u, v, _ = np.array(w.path).T
    assert out == "in front again" and v[np.argmax(u < -1.0)] > 0.8


def straight(p, v, R, omega):
    """A policy for one pass: forwards."""
    return np.array([0.5, float(np.clip(-3 * p[1] - 2 * v[1], -1, 1)) * 0.5, -0.8 if v[0] < 0.6 else 0.3, 0.0])


def test_three_passes_and_then_the_flight_tool_goes_on():
    w = World((-1.0, 0.0))
    pilot = SimpleNamespace(guide=True, reset=lambda h: None, act=straight, act_hist=np.zeros((4, 4)))
    ph = RoundPhase(pilot, w, 0.75, 60.0, 0.2125, laps=3)
    for _ in range(3000):
        kind, out, _ = ph.step(w.t, w.telem())
        if kind == "end":
            break
        w.fly(out)
    assert out == "through the gate 3 times" and w.filter.go_on
    u, v = np.array(w.path).T[:2]
    assert ((u[:-1] < 0) & (u[1:] >= 0) & (abs(v[1:]) < 0.1)).sum() == 3


def test_a_pass_broken_off_in_front_is_tried_again_but_not_for_ever():
    w = World((-1.0, 0.0))
    pilot = SimpleNamespace(guide=True, reset=lambda h: None, act=straight, act_hist=np.zeros((4, 4)))
    ph = RoundPhase(pilot, w, 0.75, 60.0, 0.2125, laps=3, retries=1)
    w.p[:] = -0.1, 0.19, 0.0
    kind, out, _ = ph.step(0.0, w.telem())
    assert kind == "sticks" and out[2] > 0 and isinstance(ph.part, BackPhase) and ph.part.at == 3          # nose up: away from the gate
    ph.part = ph._gate()
    kind, out, _ = ph.step(0.02, w.telem())
    assert kind == "end" and "off the centre" in out


def test_the_flight_tool_flies_the_way_back_round_the_side_asked():
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import fly_policy as fly
    base = ["--port", "x", "--gate-policy", "p", "--laps", "3"]
    tracker = SimpleNamespace(n=0, half=0.2125)
    pilot = SimpleNamespace(guide=True, reset=lambda h: None)
    ph = fly.gate_phase(fly.parse_args([*base, "--round", "left", "--way", "0.6", "0.8", "1.0", "0.4", "0.6", "--leave", "0.2"]), pilot, tracker, 0.7)
    assert isinstance(ph, RoundPhase) and ph.side == -1 and ph.laps == 3 and ph.leave == 0.2
    assert BackPhase(pilot, tracker, ph.side, **ph.back).way[2] == pytest.approx([-1.0, -0.8])
    assert not isinstance(fly.gate_phase(fly.parse_args(base), pilot, tracker, 0.7), RoundPhase)


def test_the_less_it_flies_on_behind_the_gate_the_sooner_it_turns():
    far = []
    for leave in (0.35, 0.15):
        w = World((-1.0, 0.0))
        pilot = SimpleNamespace(guide=True, reset=lambda h: None, act=straight, act_hist=np.zeros((4, 4)))
        ph = RoundPhase(pilot, w, 0.75, 60.0, 0.2125, laps=2, leave=leave, back=dict(behind=leave + 0.15))
        while (r := ph.step(w.t, w.telem()))[0] != "end":
            w.fly(r[1])
        assert ph.passes == 2
        u, v = np.array(w.path).T[:2]
        far.append(u.max())
        assert u[np.argmax((v > 0.10) & (u > 0.0))] > 0.2                       # but it is clear of the frame before it moves sideways
    assert far[1] < far[0] - 0.15


def test_it_comes_onto_the_axis_slowly():
    w = World((0.35, 0.0))
    back = BackPhase(SimpleNamespace(guide=True), w, 1, speed=1.0)
    while (r := back.step(w.t, w.telem()))[0] != "end":
        w.fly(r[1])
        if back.at == 3 and w.p[1] < 0.5:
            assert abs(w.v[1]) < 0.65


def test_on_the_way_out_it_does_not_stop():
    from stampfly_fpv.runner import LeavePhase
    ends = []
    for stop in (True, False):
        w = World((0.12, 0.0))
        w.v[0] = 0.5
        leave = LeavePhase(SimpleNamespace(guide=True), w, stop=stop)
        while (r := leave.step(w.t, w.telem()))[0] != "end":
            w.fly(r[1])
        ends.append((r[1], w.t, w.p[0], w.v[0]))
    assert all(e[0].startswith("clear of the gate") and e[2] > 0.45 for e in ends)
    assert ends[1][1] < ends[0][1] - 0.1 and ends[1][3] > 0.4


@pytest.mark.parametrize("pull", [0.25, -0.25])
def test_a_vehicle_that_pulls_to_one_side_is_handed_over_too(pull):
    w = World((0.35, 0.0))
    back = BackPhase(SimpleNamespace(guide=True), w, 1)
    for _ in range(900):
        kind, out, _ = back.step(w.t, w.telem())
        if kind == "end":
            break
        w.fly(out)
        w.yaw += 0.02 * pull                       # [rad/s] that its yaw loop leaves standing
        w.v[1] -= 0.02 * 2.0 * pull                # and a tilt it does not know of: it hangs 7 cm to the side, and looks at the gate from there
    assert out == "in front again" and w.t < 7 and abs(w.yaw) < 0.2


def test_a_moment_outside_the_free_space_is_no_reason_to_land():
    import fly_policy as fly
    out = fly.Keep(1.7, 1.2, 0.6, 1.6)
    assert out(0.0, -0.2, 1.8) is None and out(0.3, -0.2, 1.7) is None and out(0.32, -0.2, 1.3) is None
    assert out(1.0, -0.2, 1.7) is None and "out of the free space" in out(1.41, -0.2, 1.7)
    assert "out of the free space" in fly.Keep(1.7, 1.2, 0.6, 1.6)(0.0, 0.0, -1.3)


def heights(tof, z):
    return SimpleNamespace(tof_bottom_mm=tof, pos=(0.0, 0.0, -z))


def test_a_false_range_behind_the_gate_does_not_land_it():
    from stampfly_fpv.runner import Limits
    low = Limits()
    row = [250, 0, 49, 49, 37, 57, 46, 0, 45, 45, 0, 45, 42, 45, 45, 665]                     # 2026-12-28 17:21, 0.82 m up
    assert all(low(0.02 * i, heights(t, 0.82)) is None for i, t in enumerate(row))


def test_really_too_low_it_lands():
    from stampfly_fpv.runner import Limits
    assert "too low" in Limits()(0.0, heights(224, 0.41))                                       # flight 6: its own height came down as well
    low = Limits()
    said = [low(0.02 * i, heights(0 if i % 3 else 120, 0.82)) for i in range(60)]                # or the range stays low, whatever it believes
    assert said[0] is None and "too low" in said[51] and all(w is None for w in said[:50])
    assert "too high" in Limits()(0.0, heights(1600, 1.6))


def test_the_position_is_asked_for_by_the_trackers_own_clock():
    from stampfly_fpv.runner import Limits
    asked = []
    def state(t=None):
        asked.append(t)
        return SimpleNamespace(p=np.array([-2.5, 0.0, 0.0]))
    tracker = SimpleNamespace(state=state, filter=SimpleNamespace(over_stand=lambda *_: False))
    assert "out of the free space" in Limits(tracker, (1.7, 1.2, 0.6, 1.6))(12.0, heights(850, 0.85)) and asked == [None]


@pytest.mark.parametrize("side", [1, -1])
@pytest.mark.parametrize("fast", [0.6, 0.9, 1.15])
@pytest.mark.parametrize("aside", [-0.2, 0.0, 0.2])
def test_half_a_circle_behind_the_gate_clears_the_post_and_the_chair(side, fast, aside):
    """The post ends 0.035 m behind the gate's middle, 0.21 to 0.29 m beside it; the chair with the bag begins at 0.77 m."""
    from stampfly_fpv.runner import TurnPhase
    w = World((0.05, 0.0))
    w.v[:2] = fast, aside
    turn = TurnPhase(SimpleNamespace(guide=True), w, side, radius=0.35, speed=0.8)
    while (r := turn.step(w.t, w.telem()))[0] != "end":
        w.fly(r[1])
    u, v = np.array(w.path).T[:2]
    v = side * v
    assert r[1] == "half way round" and w.t < 2.0
    assert u.max() < 0.60
    beside = (v > 0.15) & (v < 0.36)
    assert u[beside].min() > 0.16                               # the vehicle's half width, the post, and some
    assert 0.55 < v[-1] < 0.85 and w.v[0] < -0.5                # on its way back, beside the gate


def test_laps_with_the_half_circle():
    w = World((-1.0, 0.0))
    pilot = SimpleNamespace(guide=True, reset=lambda h: None, act=straight, act_hist=np.zeros((4, 4)))
    ph = RoundPhase(pilot, w, 0.75, 60.0, 0.2125, laps=3, turn=(0.35, 0.8), back=dict(beside=0.8))
    for _ in range(3000):
        kind, out, _ = ph.step(w.t, w.telem())
        if kind == "end":
            break
        w.fly(out)
    assert out == "3 laps, in front again" and w.t < 30 and abs(w.p[0] + 1.05) < 0.25 and abs(w.p[1]) < 0.15        # and home
    u, v = np.array(w.path).T[:2]
    assert v[abs(u) < 0.15][abs(v[abs(u) < 0.15]) > 0.12].min() > 0.45                  # beside the gate: well clear of its frame


def test_it_is_not_through_before_the_stools_edge():
    from stampfly_fpv.runner import GatePhase
    w = World((0.07, 0.0))
    w.filter.edges, w.filter.edge_t = (0.16, 0.16, 0.16), -5.0                  # of the lap before
    pilot = SimpleNamespace(guide=True, reset=lambda h: None, act=straight, act_hist=np.zeros((4, 4)))
    ph = GatePhase(pilot, w, 0.75, 8.0, 0.2125, 0.02, edge_until=0.45)
    assert ph.step(w.t, w.telem())[0] == "sticks"
    w.filter.edge_t = 0.01
    assert ph.step(0.02, w.telem())[1] == "through the gate"
    w.filter.edge_t, w.p[0] = -5.0, 0.46                                         # an edge it missed does not hold it for ever
    assert ph.step(0.04, w.telem())[1] == "through the gate"


def test_no_pass_begins_while_the_telemetry_is_late():
    from stampfly_fpv.runner import GatePhase
    w = World((-1.05, 0.0))
    late = lambda s: SimpleNamespace(**vars(w.telem()), late=s)                                    # noqa: E731
    back = BackPhase(SimpleNamespace(guide=True), w, 1)
    back.at = 3
    for i in range(50):
        assert back.step(0.02 * i, late(0.3))[0] == "sticks"
    assert [back.step(1.0 + 0.02 * i, late(0.01))[1] for i in range(12)][-1] == "in front again"
    pilot = SimpleNamespace(guide=True, reset=lambda h: None, act=straight, act_hist=np.zeros((4, 4)))
    ph = RoundPhase(pilot, w, 0.75, 60.0, 0.2125, laps=3, turn=(0.35, 0.8))
    assert ph.step(0.0, late(0.01))[0] == "sticks" and isinstance(ph.part, GatePhase)
    assert ph.step(0.02, late(0.3))[0] == "sticks" and isinstance(ph.part, BackPhase) and ph.part.at == 3 and ph.retries == 2
    ph.part = ph._gate()
    w.p[0] = -0.3                                                                                   # too near to wait: on
    assert ph.step(0.04, late(0.3))[0] == "sticks" and isinstance(ph.part, GatePhase)


def test_it_lands_when_it_does_not_know_its_height():
    from stampfly_fpv.runner import Limits
    up = Limits(max_alt=9.0)
    said = [up(0.02 * i, heights(1050, 0.65)) for i in range(20)]                               # the first three laps, 0.9 s behind the gate
    assert said[10] is None and "higher than it thinks" in said[16]
    silent = Limits()
    said = [silent(0.02 * i, heights([0, 50, 0, 76][i % 4], 0.66)) for i in range(50)]
    assert all(w is None for w in said[:39]) and "no range" in said[41]
    fine = Limits()                                                                             # taking off, and a short silence over the stool
    assert all(fine(0.02 * i, heights(t, z)) is None for i, (t, z) in enumerate([(0, 0.0)] * 60 + [(300, 0.3), (700, 0.7)] + [(0, 0.8)] * 20 + [(820, 0.8)]))
