"""stampfly_fpv/landing.py on a point that tilts as told (0.06 s behind) and is a little heavier than it thinks."""
from types import SimpleNamespace

import numpy as np
import pytest

from stampfly_fpv.landing import LandPhase


def land(p, v, yaw=0.0, home=(0.45, 0.60), heavier=1.03, tilt=(0.02, -0.02), noise=0.0, hgate=0.86, late=0.0, follows=0.06):
    rng = np.random.default_rng(0)
    p, v, a, now, way = np.array(p, float), np.array(v, float), np.zeros(2), 0.0, []
    tr = SimpleNamespace(n=0, filter=SimpleNamespace(used=0))
    past = [(p.copy(), v.copy())]

    def state(now):
        q, w = past[max(len(past) - 1 - int(round(late / 0.02)), 0)]
        return SimpleNamespace(p=q + rng.normal(0, noise, 3), v=w + rng.normal(0, noise, 3), yaw=yaw, age=0.1)
    tr.state = state
    phase = LandPhase(tr, 0.8, home, hgate)
    while True:
        kind, out, _ = phase.step(now, None)
        if kind == "end":
            return out, p, v, np.array(way), now
        a += (np.radians(30.0) * np.array(out[1:3]) - a) * (1 - np.exp(-0.02 / follows))
        r, q = a + tilt
        T = 9.81 * out[0] / 0.8 / heavier
        fwd, right = -T * np.sin(q), T * np.sin(r)
        v += 0.02 * np.array([np.cos(yaw) * fwd - np.sin(yaw) * right, np.sin(yaw) * fwd + np.cos(yaw) * right, 9.81 - T * np.cos(r) * np.cos(q)])
        p += 0.02 * v
        way.append(p.copy())
        past.append((p.copy(), v.copy()))
        now += 0.02


@pytest.mark.parametrize("yaw", [0.0, 1.5, -2.5])
@pytest.mark.parametrize("noise", [0.0, 0.03])
def test_after_the_last_pass_it_comes_down_beside_the_gate(yaw, noise):
    why, p, v, way, t = land([0.12, 0.0, 0.0], [1.0, 0.2, 0.0], yaw, noise=noise)
    assert why == "down at home" and t < 9.0
    assert np.hypot(*(p[:2] - [0.45, 0.60])) < 0.15 and np.hypot(*v[:2]) < 0.3 and 0.05 < v[2] < 0.5
    assert way[:, 0].max() < 0.95                                                     # what stands behind the gate begins at 1.1 m


def test_on_its_way_it_keeps_clear_of_the_gates_post():
    _, _, _, way, _ = land([0.12, 0.05, 0.0], [0.6, 0.3, 0.0])
    high = way[way[:, 2] < 0.29]
    near = (np.abs(high[:, 0]) < 0.035 + 0.06) & (np.abs(high[:, 1]) > 0.2125 - 0.06) & (np.abs(high[:, 1]) < 0.285 + 0.06)
    assert not near.any()


def still(v, hz, seconds, home=(-2.0, 0.6)):
    s = SimpleNamespace(p=np.array([-0.8, 0.6, 0.0]), v=np.array(v, float), yaw=0.0, age=0.0)
    f = LandPhase(SimpleNamespace(n=0, state=lambda now: s, filter=SimpleNamespace(used=8)), 0.6, home, 0.8)
    for i in range(int(hz * seconds) + 1):
        f.step(i / hz, None)
    return f


def test_what_it_adds_up_is_time_not_calls():
    assert still([0, 0, -0.1], 25, 1.0).sum[2] == pytest.approx(still([0, 0, -0.1], 100, 1.0).sum[2], rel=0.05)


def test_it_does_not_add_up_what_it_cannot_do():
    """At its largest tilt already: more in the integral does nothing but carry it past its goal (Lean: clamped_unwind)."""
    assert abs(still([0.6, 0, 0], 50, 2.0).sum[0]) < 0.1


def test_it_does_not_swing_over_the_place_with_what_it_knows_a_little_late():
    """Three of 144 simulated flights came down swinging by 0.15 m, 2 s to and fro, and touched down at 0.45 to 0.68 m/s: tilt and
    estimate follow late, which this file had left out."""
    for late, follows in ((0.10, 0.10), (0.16, 0.12)):
        why, p, v, way, t = land([0.12, 0.0, 0.0], [1.0, 0.2, 0.0], late=late, follows=follows)
        side = way[:, 1] - 0.60
        assert why == "down at home" and t < 11.0
        assert side.max() < 0.08 and np.hypot(*v[:2]) < 0.12 and way[:, 0].max() < 1.0, (late, side.max(), v[:2], way[:, 0].max())


@pytest.mark.parametrize("tilt", [(0.06, 0.05), (-0.06, 0.05), (0.06, -0.06)])
def test_a_tilt_it_does_not_know_of_does_not_keep_it_from_the_place(tilt):
    """With the gentler gains 33 of 92 simulated flights hung 0.18 m short of the place, held off by a few degrees, until the time was over."""
    for late, follows in ((0.10, 0.10), (0.16, 0.12)):
        why, p, v, way, t = land([0.12, 0.0, 0.0], [1.0, 0.2, 0.0], late=late, follows=follows, tilt=tilt)
        assert why == "down at home" and t < 10.0, (late, why, t, p)
        assert np.hypot(*(p[:2] - [0.45, 0.60])) < 0.15 and np.hypot(*v[:2]) < 0.2


@pytest.mark.parametrize("tilt", [(0.05, 0.06), (-0.05, 0.06), (0.05, -0.06), (-0.05, -0.06)])
@pytest.mark.parametrize("side", [-0.3, 0.0, 0.45])
def test_right_behind_the_gate_a_tilt_carries_it_neither_into_the_post_nor_the_other_way(tilt, side):
    """Two of 48 simulated flights hung 0.1 to 0.25 m behind the gate, waiting to be clear of it, and drifted into its post and into the
    curtain on its other side, 0.22 m from the middle."""
    for late, follows in ((0.10, 0.10), (0.16, 0.12)):
        why, p, v, way, _ = land([0.12, 0.0, 0.0], [0.7, side, 0.0], late=late, follows=follows, tilt=tilt)
        high = way[way[:, 2] < 0.29]
        near = (high[:, 0] < 0.035 + 0.06) & (np.abs(high[:, 1]) > 0.2125 - 0.06)
        assert why == "down at home" and not near.any(), (late, why)
        assert way[:, 1].min() > -0.16, (late, way[:, 1].min())


def test_carried_off_on_the_way_down_it_waits_until_it_is_over_the_place_again():
    """Three of 96 simulated flights came down 0.3 m beside the place, on the end of a treadmill."""
    seen = []
    s = SimpleNamespace(p=np.array([0.45, 0.60, 0.0]), v=np.zeros(3), yaw=0.0, age=0.0)
    f = LandPhase(SimpleNamespace(n=0, state=lambda now: s, filter=SimpleNamespace(used=0)), 0.8, (0.45, 0.60), 0.86)
    for i, v in enumerate([0.60] * 5 + [0.35] * 5 + [0.58] * 5):
        s.p = np.array([0.45, v, 0.2 if i else 0.0])
        kind, out, _ = f.step(0.02 * i, None)
        seen.append(f.down is not None)
    assert seen == [True] * 5 + [False] * 5 + [True] * 5


@pytest.mark.parametrize("v0", [(-0.9, 0.4), (-0.5, 0.6), (-1.0, 0.0), (0.0, 0.7)])
def test_from_beside_the_gate_to_a_place_in_front_of_it(v0):
    """So a lap goes on by itself: the policy's turn leads there. The rule for coming out from behind the gate drew it into the gate."""
    for late, follows in ((0.10, 0.10), (0.16, 0.12)):
        for tilt in ((0.05, 0.06), (-0.05, 0.06), (0.05, -0.06), (-0.05, -0.06)):
            why, p, v, way, t = land([0.08, 0.47, 0.0], [*v0, 0.0], home=(-0.35, 0.62), late=late, follows=follows, tilt=tilt)
            high = way[way[:, 2] < 0.29]
            assert why == "down at home" and t < 12.0 and np.hypot(*v[:2]) < 0.2, (late, tilt, why, t)
            assert not ((np.abs(high[:, 0]) < 0.095) & (high[:, 1] < 0.345)).any(), (late, tilt)


def test_what_the_filter_knows_of_its_tilt_is_leaned_against_at_once():
    s = SimpleNamespace(p=np.array([-0.45, 0.60, 0.0]), v=np.zeros(3), yaw=np.pi / 2, age=0.0, pull=(0.0, 0.4))
    f = LandPhase(SimpleNamespace(n=0, state=lambda now: s, filter=SimpleNamespace(used=0)), 0.8, (-0.45, 0.60), 0.86)
    _, (thr, roll, pitch, yaw), _ = f.step(0.0, None)
    assert np.degrees(pitch * np.radians(30.0)) == pytest.approx(np.degrees(np.arctan(0.4 / 9.81)), abs=0.05) and abs(roll) < 1e-6     # carried ahead: nose up


def test_the_last_bit_is_measured_not_reckoned():
    """By the map's height it was still 0.22 m up when it touched the floor: four of 96 simulated flights."""
    s = SimpleNamespace(p=np.array([-0.45, 0.60, 0.0]), v=np.zeros(3), yaw=0.0, age=0.0)
    f = LandPhase(SimpleNamespace(n=0, state=lambda now: s, filter=SimpleNamespace(used=0)), 0.8, (-0.45, 0.60), 0.86)
    at = lambda mm: SimpleNamespace(tof_bottom_mm=mm)                                        # noqa: E731
    assert f.step(0.0, at(860))[0] == "sticks"
    s.p = np.array([-0.45, 0.60, 0.86 - 0.22])
    assert f.step(0.1, at(0))[0] == "sticks"                                                 # no reading: by the map
    assert f.step(0.2, at(600))[0] == "sticks"                                               # one that cannot be
    assert f.step(0.3, at(140))[:2] == ("end", "down at home")


def test_with_corners_alone_it_looks_at_the_gate_on_its_way_down():
    s = SimpleNamespace(p=np.array([-0.9, 0.5, 0.0]), v=np.zeros(3), yaw=0.0, age=0.05)
    f = LandPhase(SimpleNamespace(n=0, state=lambda now: s, filter=SimpleNamespace(used=8)), 0.8, (-1.05, 0.40), 0.86, look=True)
    want = np.arctan2(-0.5, 0.9)                                   # the gate's middle is ahead and to the left
    _, out, _ = f.step(0.0, None)
    assert out[3] < -0.2
    s.yaw = want
    assert abs(f.step(0.02, None)[1][3]) < 1e-6
    s.yaw = want - 0.3
    assert f.step(0.04, None)[1][3] > 0.1
    g = LandPhase(SimpleNamespace(n=0, state=lambda now: s, filter=SimpleNamespace(used=8)), 0.8, (-1.05, 0.40), 0.86)
    assert g.step(0.0, None)[1][3] == 0.0


def over_the_place(high=0.80, **k):
    s = SimpleNamespace(p=np.array([-1.05, 0.40, 0.86 - high]), v=np.zeros(3), yaw=0.0, age=0.05)
    return s, LandPhase(SimpleNamespace(n=0, state=lambda now: s, filter=SimpleNamespace(used=8)), 0.8, (-1.05, 0.40), 0.86, **k)


def flying(mm=0, state="FLYING", inhibit=False):
    return SimpleNamespace(tof_bottom_mm=mm, state_name=state, stick_inhibit=inhibit)


def test_sticks_the_vehicle_refuses_are_not_sent_on():
    """It went on ordering a descent that the vehicle, holding its place after a limit, did not hear (review of 2026-12-31)."""
    for telem, why in ((flying(800, inhibit=True), "stick mode ended by the vehicle"), (flying(800, "IDLE_GROUND"), "left FLYING")):
        _, f = over_the_place()
        assert f.step(0.0, flying(800))[0] == "sticks"
        kind, out, _ = f.step(0.02, telem)
        assert kind == "end" and out.startswith(why)


def test_with_corners_alone_it_does_not_come_down_for_long_without_seeing_any():
    """Of 1405 simulated landings four went 3 s without a corner; one of them came down where it should."""
    s, f = over_the_place(look=True)
    s.age = 6.0                                                    # it began by its reckoning: from here on it has 3 s to see the gate
    assert f.step(0.0, flying(800))[0] == "sticks" and f.step(2.9, flying(800))[0] == "sticks"
    kind, out, _ = f.step(3.1, flying(800))
    assert kind == "end" and out.startswith("no corner for")
    s, f = over_the_place(look=True)
    f.step(0.0, flying(800))
    s.age = 0.5                                                    # seen again meanwhile
    assert f.step(5.0, flying(800))[0] == "sticks"
    s, f = over_the_place()                                        # behind the gate it sees none all the way down
    f.step(0.0, flying(800))
    s.age = 6.0
    assert f.step(6.0, flying(800))[0] == "sticks"


def test_a_floor_much_farther_down_than_reckoned_is_not_called_down():
    s, f = over_the_place(0.30)
    assert f.step(0.0, flying(300))[0] == "sticks"
    s.p = np.array([-1.05, 0.40, 0.86 - 0.14])
    kind, out, _ = f.step(0.02, flying(400))
    assert kind == "end" and out != "down at home" and "0.40 m" in out
    s, f = over_the_place(0.30)
    f.step(0.0, flying(300))
    s.p = np.array([-1.05, 0.40, 0.86 - 0.14])
    assert f.step(0.02, flying(0))[:2] == ("end", "down at home")            # no reading says nothing


def test_the_throttle_it_adds_up_for_is_the_one_it_sends():
    """Tilted, the throttle is larger by 1 / (cos cos): at its limit, with the sum still growing (review of 2026-12-31)."""
    s, f = over_the_place()
    s.v, f.hover = np.array([0.45, 0.45, 0.0]), 0.90
    f.down = -1.0
    s.v[2] = 0.45                                                  # sinks faster than it should: more throttle, tilted against its drift
    full = False
    for i in range(200):
        before = f.sum[2]
        _, out, _ = f.step(0.02 * i, flying(800))
        full |= i > 1 and out[0] >= 1.0
        assert out[0] < 1.0 or f.sum[2] >= before - 1e-9, i
    assert full
