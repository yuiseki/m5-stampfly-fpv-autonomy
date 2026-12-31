"""The cases of docs/SIMULATION_PLAN.ja.md that need a vehicle: J on our own model, S on its real firmware (scripts/plan_bench.py)."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import plan_bench as B  # noqa: E402
from stampfly_fpv.runner import Limits  # noqa: E402
from stampfly_fpv.sils_link import proto  # noqa: E402

needs_policy = pytest.mark.skipif(not B.POLICY.exists(), reason="the trained policy is not published")
needs_firmware = pytest.mark.skipif(not (ROOT.parent / "build" / "sils-app" / "emu_vehicle").exists(), reason="sim/sils_app/build.sh")


# ---------------------------------------------------------------------------------------------- J
@needs_policy
@pytest.mark.parametrize("seed", range(10))
def test_W01_J_one_pass_in_still_air(seed):
    b = B.Model(seed=seed)
    why = b.fly(b.gate_phase())
    print(why, b.passes, b.margin())
    assert why == "through the gate" and len(b.passes) == 1 and not b.touched and b.margin() > 0


@pytest.mark.parametrize("side", [-1, 1])
def test_D02_J_carried_off_it_goes_back_and_then_comes_down(side):
    b = B.Model(at=(-0.8, 0.6 * side, 0.0), pitch=-20.0, yaw=np.arctan2(-0.6 * side, 0.8))
    f, seen = b.land_phase((-0.8, 0.6 * side)), []
    pushed = [None]

    def each(kind, out):
        p, _, _ = b.truth()
        if pushed[0] is None and b.world.hgate - p[2] < 0.5:
            pushed[0] = b.now
            b.s = b.s.replace(body=b.s.body.replace(pos=b.s.body.pos + (b.Rg @ np.array([0.0, 0.19 * side, 0.0])).astype(np.float32)))
            b.f.x[:2] += [0.0, 0.19 * side]                      # it knows where it is: the push is not what is tested
        e = b.tr.state(b.now)
        seen.append((b.now, f.down is not None, float(np.hypot(*(np.array(f.home) - e.p[:2]))), p[2]))
    why = b.fly(f, 25.0, each=each)
    after = [x for x in seen if pushed[0] is not None and x[0] > pushed[0] + 0.05]
    away = [x for x in after if x[2] > 0.18]
    print(why, pushed, len(away), b.truth()[0])
    assert away and not any(down for _, down, *_ in away)                      # off it is not coming down
    again = next(i for i, x in enumerate(after) if not x[1])
    back = next(x for x in after[again:] if x[1])
    assert back[2] < 0.12 and why == "down at home" and np.hypot(*(b.truth()[0][:2] - f.home)) < 0.18


# ---------------------------------------------------------------------------------------------- S
@needs_firmware
@needs_policy
@pytest.mark.parametrize("seed", range(10))
def test_W01_S_one_pass_in_still_air(seed):
    with B.Firmware(seed=seed) as b:
        why = b.fly(b.gate_phase())
        print(b.start, why, b.passes, b.margin())
        assert why == "through the gate" and len(b.passes) == 1 and not b.touched and b.margin() > 0


@needs_firmware
@needs_policy
def test_V02_V03_S_without_pictures_it_stops_and_after_three_seconds_the_phase_ends():
    with B.Firmware() as b:
        f, t0, place = b.gate_phase(wait=0.3), b.now, []
        b.lost = lambda t: t > t0
        why = b.fly(f, each=lambda kind, out: place.append((b.now, None if f.waiting is None else tuple(f.waiting), *b.truth()[0])))
        waits = [x for x in place if x[1]]
        print(b.start, why, waits[0], waits[-1])
        assert why.startswith("no picture for") and f.waits == 1 and len({x[1] for x in waits}) == 1
        assert waits[0][0] - t0 < 0.42 and b.now - t0 < 3.1
        end = b.truth()[0]
        assert end[0] < -B.RADIUS - 0.10 and not b.passes and not b.touched       # it did not fly on into the gate
        n = len(b.sent)
        b.lost = lambda t: False                                                # they come again: nobody flies on them any more
        b.act(proto.ACT_HOVER)
        for _ in range(50):
            b.step(None)
        assert len(b.sent) == n and b.mode == "POS_HOLD" and b.state == "FLYING"


@needs_firmware
def test_W07_S_where_the_sensor_reads_nothing_the_tool_ends_the_flight():
    with B.Firmware(nothing=(-3.0, -1.35, -2.0, 2.0)) as b:
        li, why, t_in = Limits(b.tr), None, None
        for _ in range(500):
            p, _, _ = b.truth()
            t_in = b.now if t_in is None and p[0] < -1.35 else t_in
            why = li(b.now, b.telem)
            if why:
                break
            b.order = proto.vel(b.v.seq(), -0.25, 0.0, 0.0, 0.0)
            b.step("vel")
        print(why, t_in, b.now, -b.telem.pos[2], b.telem.tof_bottom_mm)
        assert why and why.startswith("no range") and 0.75 < b.now - t_in < 1.1 and -b.telem.pos[2] > 0.5


@needs_firmware
def test_D04_S_when_the_vehicle_lands_by_itself_the_tool_lets_go():
    with B.Firmware(at=(-1.05, 0.3, 0.0), pitch=-20.0, yaw=np.arctan2(-0.3, 1.05)) as b:
        f, given = b.land_phase((-1.05, 0.3)), [None]

        def each(kind, out):
            if f.down is not None and given[0] is None and b.now - f.down > 0.6:
                given[0] = b.now
                b.act(proto.ACT_LAND)
        why = b.fly(f, 20.0, each=each)
        n = len(b.sent)
        print(why, given, b.now, b.state)
        assert given[0] and why == "left FLYING (LANDING)" and b.now - given[0] < 0.3
        for _ in range(400):
            b.step(None)
        assert len(b.sent) == n and b.state == "IDLE_GROUND"


def hold(b, w=0.0):
    """The sticks that keep it where it began, w [m] below the gate's middle, by the true state."""
    p, v, R = b.truth()
    up = b.hover * (1 + (np.clip(2.5 * (p[2] - w), -0.3, 0.3) * 4 + 4 * v[2]) / 9.81)
    a = 2.0 * (b.start[:2] - p[:2]) - 2.5 * v[:2]
    yaw = np.arctan2(R[1, 0], R[0, 0])
    fwd, right = np.cos(yaw) * a[0] + np.sin(yaw) * a[1], -np.sin(yaw) * a[0] + np.cos(yaw) * a[1]
    return float(np.clip(up, 0.2, 1.0)), *(float(np.clip(x / 9.81, -0.3, 0.3) / np.radians(30)) for x in (right, -fwd)), 0.0


def on_sticks(b, seconds=0.6, **k):
    for _ in range(int(seconds / 0.02)):
        b.step(hold(b, **k))
    assert b.mode == "STABILIZE" and b.state == "FLYING"


ACTIVE, INHIBIT = 0x40, 0x80


@needs_firmware
def test_L01_S_sticks_99_ms_apart_go_on():
    with B.Firmware() as b:
        on_sticks(b)
        for _ in range(10):
            s = hold(b)
            b.v.step([proto.stick(b.v.seq(), *s)], 20)
            modes = []
            for ms in (20, 20, 20, 19):
                b.v.step((), ms)
                modes.append(b.v.truth["mode"])
            assert set(modes) == {"STABILIZE"}, modes
        assert b.state == "FLYING"


@needs_firmware
def test_L02_L04_S_silence_holds_then_lands():
    with B.Firmware() as b:
        on_sticks(b)
        p0, seen = b.truth()[0], []
        for i in range(300):
            b.v.step((), 10)
            seen.append((10 * (i + 1), b.mode, b.state))
        held = next(ms for ms, mode, _ in seen if mode == "POS_HOLD")
        left = next(ms for ms, _, st in seen if st != "FLYING")
        print(held, left, b.truth()[0] - p0)
        assert 100 <= held + 20 and held <= 200                                 # (the last stick was up to 20 ms old when the silence began)
        assert 1980 <= left <= 2150 and seen[-1][2] == "LANDING"


@needs_firmware
def test_L08_S_too_low_for_long_ends_the_sticks_until_a_hover():
    with B.Firmware() as b:
        on_sticks(b)
        w, low, out = 0.0, None, None
        for _ in range(900):
            w = min(w + 0.004, b.world.hgate - 0.14)
            b.step(hold(b, w))
            own = -b.telem.pos[2]
            low = b.now if low is None and own < 0.2 else low if own < 0.2 else None
            if b.telem.flags & INHIBIT:
                out = b.now
                break
        print(low, out, own)
        assert out and low and 1.4 < out - low < 1.75
        for _ in range(150):                                                    # back up, by velocity orders
            b.order = proto.vel(b.v.seq(), 0.0, 0.0, 0.3, 0.0)
            b.step("vel")
        assert -b.telem.pos[2] > 0.4
        for _ in range(25):
            b.step(hold(b))
        assert b.telem.flags & INHIBIT and b.mode != "STABILIZE"
        b.act(proto.ACT_HOVER)
        for _ in range(25):
            b.step(hold(b))
        assert not b.telem.flags & INHIBIT and b.mode == "STABILIZE"


@needs_firmware
@needs_policy
def test_X01_S_the_link_cut_while_it_waits_for_pictures():
    with B.Firmware() as b:
        f, t0 = b.gate_phase(wait=0.3), b.now
        b.lost = lambda t: t > t0
        while f.waiting is None:
            kind, out, _ = f.step(b.now, b.telem)
            assert kind == "sticks"
            b.step(out)
        for _ in range(10):
            b.step(f.step(b.now, b.telem)[1])
        seen = []
        for i in range(250):
            b.step("cut")
            seen.append((20 * (i + 1), b.mode, b.state))
        held, left = next(ms for ms, m, _ in seen if m == "POS_HOLD"), next(ms for ms, _, s in seen if s != "FLYING")
        print(held, left, b.truth()[0])
        assert held <= 200 and 1980 <= left <= 2160 and not b.touched and b.truth()[0][0] < -0.2
