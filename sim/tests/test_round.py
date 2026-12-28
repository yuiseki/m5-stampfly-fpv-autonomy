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
        self.n, self.filter, self.path = 0, SimpleNamespace(used=8, go_on=False), []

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
    assert abs(yaw[u > 0]).max() < 0.05                                          # looking ahead behind the gate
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
    ph = fly.gate_phase(fly.parse_args([*base, "--round", "left", "--way", "0.6", "0.8", "1.0", "0.4"]), pilot, tracker, 0.7)
    assert isinstance(ph, RoundPhase) and ph.side == -1 and ph.laps == 3
    assert BackPhase(pilot, tracker, ph.side, **ph.back).way[2] == pytest.approx([-1.0, -0.8])
    assert not isinstance(fly.gate_phase(fly.parse_args(base), pilot, tracker, 0.7), RoundPhase)
