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
        self.sent, self.tilt, self.lag, self.dead, self.high, self.sinks = [], np.zeros(2), 0.0, 0.0, 0.86, False
        self.n, self.filter, self.path = 0, SimpleNamespace(used=8, go_on=False, attitude=lambda t: (0.0, 0.0, self.yaw)), []

    def state(self, now):
        self.seen = now if self.see(self.p, self.yaw) else self.seen
        return State(self.p.copy(), self.v.copy(), self.yaw, np.full(12, 0.01), now - self.seen)

    def telem(self):
        return SimpleNamespace(state_name="FLYING", stick_inhibit=False, pos=(self.p[0], self.p[1], -self.high), vel=tuple(self.v),
                               att=(0.0, 0.0, self.yaw), gyro=(0.0, 0.0, 0.0), tof_bottom_mm=1000 * self.high)

    def fly(self, sticks):
        """lag [s]: its tilt follows the sticks with this time constant, after `dead` s (0, 0: at once)."""
        self.sent.append(sticks)
        _, right, pitch, turn = self.sent[-1 - int(round(self.dead / 0.02))] if len(self.sent) > self.dead / 0.02 else (0.5, 0.0, 0.0, 0.0)
        f = 1.0 if not self.lag else 1.0 - np.exp(-0.02 / self.lag)
        self.tilt += f * (np.radians(30) * np.array([-pitch, right]) - self.tilt)
        a, b = 9.81 * np.tan(self.tilt)
        self.v[:2] += 0.02 * np.array([np.cos(self.yaw) * a - np.sin(self.yaw) * b, np.sin(self.yaw) * a + np.cos(self.yaw) * b])
        self.p += 0.02 * self.v
        self.yaw += 0.02 * 5.0 * turn
        self.high += 0.02 * (sticks[0] * 2.0 - 1.0) * 0.5 if self.sinks else 0.0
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
    assert -1.3 < u[-1] < -0.7 and 0.05 < side * v[-1] < 0.25 and abs(yaw[-1]) < 0.2    # on the side it came from: away from the wall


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
    # (5.2 s with the stiffer approach that swung in flights 13 and 14; pulled like this it now takes up to 7.4 s)
    assert out == "in front again" and w.t < 8 and abs(w.yaw) < 0.2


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
@pytest.mark.parametrize("lag", [(0.0, 0.0), (0.07, 0.04), (0.10, 0.06)])
def test_half_a_circle_behind_the_gate_clears_the_post_and_the_chair(side, fast, aside, lag):
    """The post ends 0.035 m behind the gate's middle, 0.21 to 0.29 m beside it; the chair with the bag begins at 0.77 m. A vehicle that
    follows its orders late must not come out of it faster or wider: on the real firmware in the simulator the first version went in at
    0.9 m/s and came out at 1.6."""
    from stampfly_fpv.runner import TurnPhase
    w = World((0.05, 0.0))
    w.v[:2] = fast, aside
    w.lag, w.dead = lag
    turn = TurnPhase(SimpleNamespace(guide=True), w, side, radius=0.35, speed=0.8)
    top = 0.0
    while (r := turn.step(w.t, w.telem()))[0] != "end":
        w.fly(r[1])
        top = max(top, float(np.hypot(*w.v[:2])))
    u, v = np.array(w.path).T[:2]
    v = side * v
    assert r[1] == "half way round" and w.t < 2.8
    assert u.max() < 0.62 and top < max(float(np.hypot(fast, aside)), 0.8) + 0.22         # the first version: + 0.7
    beside = (v > 0.15) & (v < 0.36)
    assert u[beside].min() > 0.16                               # the vehicle's half width, the post, and some
    assert 0.5 < v[-1] < 0.9 and w.v[0] < -0.2                  # on its way back, beside the gate


def test_laps_with_the_half_circle():
    w = World((-1.0, 0.0))
    pilot = SimpleNamespace(guide=True, reset=lambda h: None, act=straight, act_hist=np.zeros((4, 4)))
    ph = RoundPhase(pilot, w, 0.75, 60.0, 0.2125, laps=3, turn=(0.35, 0.8), back=dict(beside=0.8))
    for _ in range(3000):
        kind, out, _ = ph.step(w.t, w.telem())
        if kind == "end":
            break
        w.sinks = type(ph.part).__name__ == "DescendPhase"            # the policy's first stick is no climb rate in this toy world
        w.fly(out)
    assert out == "3 laps, down at home" and w.t < 34 and abs(w.p[0] + 1.05) < 0.15 and abs(w.p[1] - 0.05) < 0.12 and w.high < 0.19    # home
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
    w = World((-1.05, 0.15))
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


def test_it_does_not_climb_where_it_cannot_know_its_height():
    from stampfly_fpv.runner import climb
    low = State(np.array([0.4, 0.5, 0.2]), np.zeros(3), 0.0, np.full(12, 0.01), 0.05)             # 0.2 m below the gate's middle
    flat = SimpleNamespace(filter=SimpleNamespace(_on_flat_floor=lambda: True))
    behind = SimpleNamespace(filter=SimpleNamespace(_on_flat_floor=lambda: False))
    assert climb(low, behind, (5.0, 0.5)) > 0.9                                    # corners just now: it knows
    assert climb(low._replace(age=1.0), behind, (5.0, 0.5)) == 0.5 and climb(low._replace(age=1.0), flat, (5.0, 0.5)) > 0.9
    high = low._replace(p=np.array([0.4, 0.5, -0.3]), age=1.0)                      # 0.3 m above it, as it thinks: nor down
    assert climb(high, behind, (5.0, 0.5)) == 0.5
    ranged = lambda down: SimpleNamespace(filter=SimpleNamespace(_on_flat_floor=lambda: False, hgate=0.86, tel=[(0, 0, 0, 0, 0, 0, down, 0)]))
    blind = low._replace(age=1.0)
    assert climb(blind, ranged(0.95), (5.0, 0.5)) == 0.5 and climb(blind, ranged(None), (5.0, 0.5)) == 0.5      # nothing says it is high
    assert 0.25 <= climb(blind, ranged(1.25), (5.0, 0.5)) < 0.3                    # 1.25 m of range under it: it is high, whatever it thinks


def test_down_at_home_it_holds_its_place_until_just_above_the_floor():
    from stampfly_fpv.runner import DescendPhase
    w = World((-1.0, 0.12))
    w.sinks, w.v[:2] = True, (0.1, -0.2)
    down = DescendPhase(SimpleNamespace(guide=True), w, (-1.05, 0.05))
    while (r := down.step(w.t, w.telem()))[0] != "end":
        w.fly(r[1])
    assert r[1] == "down at home" and 0.12 < w.high < 0.19 and np.hypot(w.p[0] + 1.05, w.p[1] - 0.05) < 0.06 and w.t < 3.0


def test_a_vehicle_pushed_sideways_on_the_way_back_does_not_swing_past_the_axis():
    """A vehicle pushed to one side all the way back (a level that is off, a draught) still stops on the axis, not beyond it: a
    curtain hangs 0.135 m beyond."""
    w = World((0.35, 0.0))
    back, least = BackPhase(SimpleNamespace(guide=True), w, 1), 1.0
    w.lag, w.dead = 0.12, 0.06                                # as the firmware answers
    for _ in range(900):
        kind, out, _ = back.step(w.t, w.telem())
        if kind == "end":
            break
        w.fly(out)
        w.v[1] -= 0.02 * 0.9 * np.exp(-w.t / 6.0)              # [m/s2] to the left, fading slowly
        least = min(least, w.p[1]) if back.at == 3 else least         # coming onto the axis
    assert out == "in front again" and least > -0.03, least


@pytest.mark.parametrize("lag,dead", [(0.12, 0.06), (0.2, 0.1), (0.2, 0.2), (0.25, 0.25)])
def test_in_front_of_the_gate_it_comes_to_rest_however_late_the_vehicle_answers(lag, dead):
    """Flights 13 and 14: in front again it swung 0.14 m to either side for 10 s and more, and was never still enough to go on. The
    vehicle answered later that morning than the night before (a weaker battery)."""
    w = World((-1.05, 0.45))
    w.lag, w.dead, w.v[1] = lag, dead, -0.5                    # coming onto the axis from the side
    back = BackPhase(SimpleNamespace(guide=True), w, 1)
    back.at = 3
    for _ in range(500):
        kind, out, _ = back.step(w.t, w.telem())
        if kind == "end":
            break
        w.fly(out)
    assert out == "in front again" and w.t < 2.0 and np.array(w.path)[:, 1].min() > 0.0, (w.t, np.array(w.path)[:, 1].min())


def test_in_front_of_the_gate_it_does_not_wait_for_ever_to_be_quite_still():
    """Flights 13 and 14 waited 10 s and more in front of the gate for a stillness that hardly comes, and drifted to the curtain.
    Strict at first, as flown; what it asks for loosens between 2 and 4 s."""
    at = State(np.array([-1.05, 0.15 + 0.12, 0.0]), np.array([0.2, 0.2, 0.0]), 0.0, np.full(12, 0.01), 0.05)   # 0.12 m off, 0.28 m/s
    tracker = SimpleNamespace(state=lambda now: at, n=0, filter=SimpleNamespace(used=8, _on_flat_floor=lambda: True))
    tel = SimpleNamespace(state_name="FLYING", stick_inhibit=False, late=0.0)
    back = BackPhase(SimpleNamespace(guide=True), tracker, 1)
    back.at, ended = 3, None
    for i in range(300):
        if back.step(0.02 * i, tel)[0] == "end":
            ended = 0.02 * i
            break
    assert ended is not None and 3.0 < ended < 4.5, ended
    wild = at._replace(v=np.array([0.3, 0.3, 0.0]))                       # 0.42 m/s: never
    back = BackPhase(SimpleNamespace(guide=True), SimpleNamespace(state=lambda now: wild, n=0, filter=tracker.filter), 1, timeout=8.0)
    back.at = 3
    assert [back.step(0.02 * i, tel)[1] for i in range(420)][-1] == "did not find the gate again"


def test_a_speed_that_reads_high_over_the_stool_does_not_tighten_the_half_circle():
    """Over the stool the filter's speed was 0.1 to 0.3 m/s high (the firmware in the simulator). The half circle took it at its word,
    pushed inwards for that speed and braked: the true circle was half as wide, and came back into the post from behind."""
    from stampfly_fpv.runner import TurnPhase
    w = World((0.05, 0.0))
    w.v[:2] = 0.85, 0.0
    w.lag, w.dead = 0.10, 0.06
    true = w.state

    def reads_high(now):
        s = true(now)
        more = 0.3 * max(0.0, 1.0 - w.t / 0.5)                  # for half a second
        return s._replace(v=s.v + np.r_[more * s.v[:2] / max(np.hypot(*s.v[:2]), 1e-6), 0.0])
    w.state = reads_high
    turn = TurnPhase(SimpleNamespace(guide=True), w, 1, radius=0.35, speed=0.8)
    while (r := turn.step(w.t, w.telem()))[0] != "end":
        w.fly(r[1])
    u, v = np.array(w.path).T[:2]
    beside = (v > 0.15) & (v < 0.36)
    assert r[1] == "half way round" and u[beside].min() > 0.3 and u.max() < 0.66, (u[beside].min(), u.max())


def test_from_the_moment_the_policy_flies_the_filter_goes_on_rather_than_start_again():
    """Three of the eleven real flights of 2026-12-28, replayed with every picture: the filter gave up 0.6 to 1.0 s into the first
    approach and knew nothing for seconds. The flight tool lands then. Coasting on through the gate is better."""
    from stampfly_fpv.runner import GatePhase
    w = World((-1.05, 0.05))
    pilot = SimpleNamespace(guide=True, reset=lambda h: None, act=straight, act_hist=np.zeros((4, 4)))
    ph = GatePhase(pilot, w, 0.75, 8.0, 0.2125)
    assert not w.filter.go_on
    assert ph.step(0.0, w.telem())[0] == "sticks" and w.filter.go_on
