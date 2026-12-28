"""The vehicle's reading of a floor that changes its height under it (firmware/app/floor_step.hpp), compiled for this computer."""
import csv
import ctypes
import subprocess
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
HEADER = HERE.parents[1] / "firmware" / "app" / "floor_step.hpp"
WRAP = """#include "%s"
static sfa::FloorStep f;
extern "C" { void reset() { f.reset(); } void predict(float dv, float dt) { f.predict(dv, dt); }
float update(float r, float h, float v, unsigned t) { return f.update(r, h, v, t); }
float floor_now() { return f.floor(); } float height() { return f.height(); } float climb() { return f.climb(); } int coasting() { return f.coasting(); } float below(float h) { return f.below(h); } }
"""
F = ctypes.c_float


@pytest.fixture(scope="module")
def lib(tmp_path_factory):
    d = tmp_path_factory.mktemp("c")
    (d / "w.cpp").write_text(WRAP % HEADER)
    subprocess.run(["c++", "-std=c++17", "-Wall", "-Wextra", "-Werror", "-shared", "-fPIC", "-o", str(d / "w.so"), str(d / "w.cpp")], check=True)
    x = ctypes.CDLL(str(d / "w.so"))
    x.predict.argtypes, x.predict.restype = [F, F], None
    x.update.argtypes, x.update.restype = [F, F, F, ctypes.c_uint], F
    x.floor_now.restype = x.height.restype = x.climb.restype = F
    return x


@pytest.fixture
def follow(lib):
    """An estimator that, like the vehicle's, trusts the range far more than the accelerometers, over the true height and floor."""
    lib.reset()

    def run(height, floor, seconds, noise=0.004, bias=0.2, hz=30, est=None, use=True):
        rng, dt, n = np.random.default_rng(1), 0.0025, int(seconds * 400)
        up = lambda t: (height(t + dt) - height(t)) / dt                                    # noqa: E731
        h, v, out = height(0.0) if est is None else est, 0.0, []
        for i in range(n):
            t = i * dt
            dv = up(t) - up(t - dt) + (bias + rng.normal(0, 1.0)) * dt
            v += dv
            h += v * dt
            lib.predict(dv, dt)
            if i % (400 // hz) == 0:
                r = float(max(0.0, height(t) - floor(t) + rng.normal(0, noise)))
                got = lib.update(r, float(h), float(v), int(t * 1e6) + 1000)
                got = got if use else r
                if got >= 0:
                    e = got - h
                    h += 0.7 * e
                    v += 6.0 * e
                else:
                    h, v = lib.height(), lib.climb()
            out.append((t, h - height(t), v - up(t), lib.floor_now()))
        return np.array(out)
    return run


def edges(*at):
    return lambda t: float(np.interp(t, at, [0, 0.44, 0.44, 0]))


def test_over_a_stool_and_off_it_again_it_neither_falls_nor_climbs(follow):
    """The edge takes 0.2 s to pass through the sensor's spot: no sample is far from the one before."""
    o = follow(lambda t: 0.70, edges(2.0, 2.2, 2.45, 2.65), 4.0)
    assert np.abs(o[600:, 1]).max() < 0.10 and np.abs(o[600:, 2]).max() < 0.5
    assert o[-1, 3] == 0.0 and abs(o[-1, 1]) < 0.03


def test_without_it_the_estimate_falls(follow):
    o = follow(lambda t: 0.70, edges(2.0, 2.2, 2.45, 2.65), 4.0, use=False)
    assert np.abs(o[600:, 1]).max() > 0.35 and np.abs(o[600:, 2]).max() > 1.2


def test_a_real_climb_and_descent_are_followed(follow):
    o = follow(lambda t: 0.70 + 0.25 * np.sin(2.0 * t), lambda t: 0.0, 5.0)                  # up to 0.5 m/s
    assert (o[:, 3] == 0).all() and np.abs(o[400:, 1]).max() < 0.06


def test_during_the_take_off_it_keeps_out(follow):
    """The estimate is wrong for a second after the start: that is not a floor."""
    o = follow(lambda t: min(0.05 + 0.4 * t, 0.6), lambda t: 0.0, 4.0, est=0.4)
    assert (o[:, 3] == 0).all() and abs(o[-1, 1]) < 0.03


def test_staying_over_the_table_is_fine(follow):
    o = follow(lambda t: 0.80, lambda t: float(np.interp(t, [2.0, 2.2], [0, 0.44])), 8.0)
    assert np.abs(o[600:, 1]).max() < 0.10 and o[-1, 3] == pytest.approx(0.44, abs=0.08)


def test_a_real_pass_over_the_stool(lib):
    """The flight of 2026-12-27 18:58, 50 rows a second (at t = 3 the policy hands over behind the gate). The vehicle believed it fell
    at 1.8 m/s and climbed by 30 cm. Its accelerometers knew better."""
    lib.reset()
    rows = [{k: float(v) for k, v in r.items()} for r in csv.DictReader(open(HERE / "data" / "stool_pass.csv"))]
    own, last = [], rows[0]["t"]
    for r in rows:
        dt, last = min(r["t"] - last, 0.1), r["t"]
        for _ in range(8):
            lib.predict(r["climb_acc"] * dt / 8, dt / 8)
        if r["new"]:
            lib.update(r["range"], r["height"], r["climb"], int(r["t"] * 1e6) + 1000)
        own.append((r["t"], lib.height(), lib.climb(), r["climb"], lib.coasting(), lib.floor_now()))
    o = np.array(own)
    before, edge = o[(o[:, 0] > 1) & (o[:, 0] < 2.6)], o[(o[:, 0] > 2.6) & (o[:, 0] < 3.2)]
    assert before[:, 4].mean() < 0.15 and np.abs(before[:, 5]).max() < 0.10 and edge[:, 4].any()
    seen = edge[edge[:, 4] > 0]
    assert edge[:, 3].min() < -1.5 and seen[:, 2].min() > -0.3


def lap(strays):
    """What lay under the vehicle on 2026-12-28, 3 s after the start: a motor hood, the floor, a stool, a belt; then two readings of
    0.14 and 0.06 m from nowhere."""
    way = [(0, 0), (2.0, 0), (2.15, .28), (2.55, .28), (2.6, 0), (2.75, 0), (2.95, .58), (3.35, .58), (3.45, .28), (9, .28)]
    t_, f_ = zip(*way)

    def floor(t):
        if strays and 3.62 < t < 3.66:
            return 0.86 - 0.138
        if strays and 3.66 <= t < 3.70:
            return 0.86 - 0.059
        return float(np.interp(t, t_, f_))
    return floor


@pytest.mark.parametrize("strays", [False, True])
@pytest.mark.parametrize("bias", [-0.2, 0.2])
@pytest.mark.parametrize("shift", [0.0, 0.01, 0.02])
def test_many_edges_in_a_row_and_stray_readings_are_no_fall(follow, strays, bias, shift):
    """It thought it fell at 2.5 m/s, gave full thrust and met the wall near the ceiling."""
    floor = lap(strays)
    o = follow(lambda t: 0.86, lambda t: floor(t + shift), 6.0, bias=bias)
    o = o[600:]
    assert np.abs(o[:, 2]).max() < 0.8 and np.abs(o[:, 1]).max() < 0.35, (o[:, 2].min(), o[:, 2].max(), np.abs(o[:, 1]).max())
    assert abs(o[-1, 2]) < 0.1


@pytest.mark.parametrize("n", [1, 2, 4])
@pytest.mark.parametrize("wrong", [0.06, 0.14, 1.6])
def test_a_few_stray_readings_at_any_time_do_nothing(lib, follow, n, wrong):
    for at in np.arange(1.5, 4.5, 0.25):
        lib.reset()
        floor = lap(False)
        o = follow(lambda t: 0.86, lambda t: 0.86 - wrong if at < t < at + n / 30 else floor(t), 6.0)[600:]
        assert np.abs(o[:, 2]).max() < 0.8 and np.abs(o[:, 1]).max() < 0.35, (at, o[:, 2].min(), o[:, 2].max(), np.abs(o[:, 1]).max())


def test_the_optical_flow_does_not_believe_that_the_ground_came_within_centimetres(lib):
    """Readings of 3 to 6 cm in flight (2026-12-28): the flow taken over 6 cm instead of 0.8 m is a vehicle that has stopped."""
    lib.reset()
    lib.below.restype, lib.below.argtypes = F, [F]
    t = 0
    for i in range(60):                                           # 0.8 m over the floor, then over a stool
        t += 33000
        for _ in range(13):
            lib.predict(0.0, 0.0025)
        lib.update(0.80 if i < 40 else 0.30, 0.80, 0.0, t)
    assert lib.below(0.80) == pytest.approx(0.30, abs=0.03)        # the stool is what the flow sees
    for r in (0.045, 0.031, 0.056, 0.060, 0.051):
        t += 33000
        for _ in range(13):
            lib.predict(0.0, 0.0025)
        lib.update(r, 0.80, 0.0, t)
        assert lib.below(0.80) == pytest.approx(0.30, abs=0.03), r
