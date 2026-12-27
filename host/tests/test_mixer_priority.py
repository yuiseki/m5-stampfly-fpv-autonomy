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
