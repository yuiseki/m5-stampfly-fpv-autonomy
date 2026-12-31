"""The mixer of the vehicle at the motors' limit (firmware/app/mixer_priority.hpp), compiled for this computer."""
import ctypes
import subprocess
from pathlib import Path

import numpy as np
import pytest

HEADER = Path(__file__).resolve().parents[2] / "firmware" / "app" / "mixer_priority.hpp"
WRAP = '#include "%s"\nextern "C" void mix(float t, const float* rp, const float* y, float top, float* o) { sfa::mixer_priority(t, rp, y, top, o); }\n'


@pytest.fixture(scope="module")
def mix(tmp_path_factory):
    d = tmp_path_factory.mktemp("c")
    (d / "w.cpp").write_text(WRAP % HEADER)
    subprocess.run(["c++", "-std=c++17", "-Wall", "-Wextra", "-Werror", "-shared", "-fPIC", "-o", str(d / "w.so"), str(d / "w.cpp")], check=True)
    lib, F = ctypes.CDLL(str(d / "w.so")), ctypes.c_float * 4
    lib.mix.argtypes = [ctypes.c_float, F, F, ctypes.c_float, F]

    def f(thrust, rp, yaw, top):
        o = F()
        lib.mix(thrust, F(*rp), F(*yaw), top, o)
        return np.array(o)
    return f


RP, YAW = np.array([-0.01, -0.03, 0.03, 0.01]), np.array([0.02, -0.02, 0.02, -0.02])


def test_away_from_the_limit_nothing_changes(mix):
    assert np.allclose(mix(0.4, RP, YAW, 0.17), 0.1 + RP + YAW, atol=1e-6)


def test_yaw_gives_way_first(mix):
    o = mix(0.4, RP, YAW, 0.14)                    # motor 3 would need 0.15
    assert np.allclose(o, 0.1 + RP + 0.5 * YAW, atol=1e-6) and o.max() == pytest.approx(0.14)


def test_then_the_thrust_and_roll_and_pitch_stay_whole(mix):
    o = mix(0.6, RP, YAW, 0.16)
    assert o.max() == pytest.approx(0.16) and o.sum() < 0.6 and np.allclose(o - o.mean(), RP + 0.5 * YAW, atol=1e-6)


# The cases of docs/SIMULATION_PLAN.ja.md, by their numbers. A thrust per motor that keeps every motor within its limits exists if the
# smallest part and the largest are no farther apart than `top`.
def test_A01_level(mix):
    assert np.allclose(mix(0.4, np.zeros(4), np.zeros(4), 0.17), 0.1, atol=1e-6)


def test_A02_no_motor_is_asked_to_push_down(mix):
    """Cut off at nothing instead, roll and pitch got 57 % of their torque and the thrust was 2.4 times as large (audit in Lean, 2026-12-30)."""
    rp = np.array([0.0, -0.06, 0.0, 0.06])
    o = mix(0.2, rp, np.zeros(4), 0.17)
    assert o.min() > -1e-7 and o.max() <= 0.17 and np.allclose(o - o.mean(), rp, atol=1e-6)
    assert o.sum() == pytest.approx(0.24)                                             # the price: a little more thrust than asked


def test_A04_yaw_first(mix):
    rp, yaw = np.array([0.01, -0.03, 0.03, -0.01]), np.array([0.02, -0.02, 0.02, -0.02])
    o = mix(0.4, rp, yaw, 0.14)
    assert np.allclose(o, 0.1 + rp + 0.5 * yaw, atol=1e-6) and o.sum() == pytest.approx(0.4) and o.max() == pytest.approx(0.14)


def test_A06_where_one_thrust_alone_will_do(mix):
    o = mix(0.32, np.array([0.0, -0.08, 0.0, 0.08]), np.zeros(4), 0.16)
    assert o.min() == pytest.approx(0.0, abs=1e-7) and o.max() == pytest.approx(0.16)


def test_near_nothing_too_yaw_gives_way_first(mix):
    o = mix(0.16, RP, YAW, 0.17)                   # motor 2 would need -0.01
    assert o.min() == pytest.approx(0.0, abs=1e-7) and o.sum() == pytest.approx(0.16) and np.allclose(o - o.mean(), RP + 0.5 * YAW, atol=1e-6)
    o = mix(0.08, RP, YAW, 0.17)
    assert o.min() == pytest.approx(0.0, abs=1e-7) and o.sum() == pytest.approx(0.16)


def test_within_the_limits_whenever_that_is_possible(mix):
    rng, tight = np.random.default_rng(0), 0
    for _ in range(3000):
        r, p, y, thrust, top = *rng.uniform(-0.06, 0.06, 2), rng.uniform(-0.04, 0.04), rng.uniform(0, 0.67), rng.uniform(0.12, 0.2)
        rp, yaw = np.array([-r + p, -r - p, r - p, r + p]), y * np.array([1, -1, 1, -1])
        o = mix(thrust, rp, yaw, top)
        kept = rp + 0.5 * yaw
        if np.ptp(kept) <= top:
            tight += 1
            assert o.min() > -1e-6 and o.max() < top + 1e-6
            got = o - o.mean()                                                        # roll and pitch whole
            assert got @ [-1, -1, 1, 1] == pytest.approx(rp @ [-1, -1, 1, 1], abs=1e-6) and got @ [1, -1, -1, 1] == pytest.approx(rp @ [1, -1, -1, 1], abs=1e-6)
    assert tight > 2000
