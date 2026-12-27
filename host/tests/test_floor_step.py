"""The vehicle's reading of a floor that changes its height under it (firmware/app/floor_step.hpp), compiled for this computer."""
import ctypes
import subprocess
from pathlib import Path

import numpy as np
import pytest

HEADER = Path(__file__).resolve().parents[2] / "firmware" / "app" / "floor_step.hpp"
WRAP = """#include "%s"
static sfa::FloorStep f;
extern "C" { void reset() { f.reset(); } float update(float r, float h, unsigned t) { return f.update(r, h, t); } float floor_now() { return f.floor(); } }
"""


@pytest.fixture(scope="module")
def lib(tmp_path_factory):
    d = tmp_path_factory.mktemp("c")
    (d / "w.cpp").write_text(WRAP % HEADER)
    subprocess.run(["c++", "-std=c++17", "-Wall", "-Wextra", "-Werror", "-shared", "-fPIC", "-o", str(d / "w.so"), str(d / "w.cpp")], check=True)
    x = ctypes.CDLL(str(d / "w.so"))
    x.update.argtypes, x.update.restype, x.floor_now.restype = [ctypes.c_float, ctypes.c_float, ctypes.c_uint], ctypes.c_float, ctypes.c_float
    x.reset()
    return x


@pytest.fixture
def follow(lib):
    """A simple estimator (the accelerometers' climb rate, corrected by the height it is given) over the true height and floor."""
    lib.reset()

    def run(height, floor, seconds, noise=0.004, bias=0.02, hz=30, est=None):
        rng, dt, n = np.random.default_rng(1), 0.001, int(seconds * 1000)
        h, v, out = height(0.0) if est is None else est, 0.0, []
        for i in range(n):
            t = i * dt
            true_v = (height(t + dt) - height(t)) / dt
            v_ref = true_v + bias * 0.25                         # what is left of an accelerometer error in the climb rate
            h += (v_ref + v) * dt
            if i % (1000 // hz) == 0:
                got = lib.update(float(max(0.0, height(t) - floor(t) + rng.normal(0, noise))), float(h), int(t * 1e6) + 1000)
                if got >= 0:
                    v += 1.5 * (got - h)                          # as the upstream filter: a residual moves the climb rate too
                    v *= 0.85
                    h += 0.35 * (got - h)
            out.append((t, h - height(t), v, lib.floor_now()))
        return np.array(out)
    return run


def test_over_a_stool_and_off_it_again_it_neither_falls_nor_climbs(follow):
    edge = lambda t: float(np.interp(t, [2.0, 2.12, 2.55, 2.75], [0, 0.44, 0.44, 0]))      # noqa: E731
    o = follow(lambda t: 0.70, edge, 4.0)
    assert np.abs(o[1500:, 1]).max() < 0.10 and np.abs(o[1500:, 2]).max() < 0.25             # it thought 2 m/s before
    assert o[2450, 3] == pytest.approx(0.44, abs=0.05) and o[-1, 3] == 0.0


def test_a_real_climb_and_descent_are_followed(follow):
    o = follow(lambda t: 0.70 + 0.25 * np.sin(2.0 * t), lambda t: 0.0, 5.0)                  # up to 0.5 m/s
    assert (o[:, 3] == 0).all() and np.abs(o[1000:, 1]).max() < 0.06


def test_during_the_take_off_it_keeps_out(follow):
    """The estimate is wrong for a second after the start: that is not a floor."""
    o = follow(lambda t: min(0.05 + 0.4 * t, 0.6), lambda t: 0.0, 4.0, est=0.4)
    assert (o[:, 3] == 0).all() and abs(o[-1, 1]) < 0.03


def test_staying_over_the_table_is_fine(follow):
    o = follow(lambda t: 0.80, lambda t: 0.44 if t > 2.0 else 0.0, 8.0)
    assert np.abs(o[1500:, 1]).max() < 0.06 and o[-1, 3] == pytest.approx(0.44, abs=0.06)
