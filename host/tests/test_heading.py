"""Heading hold while streaming VEL (host/sfa/heading.py)."""
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from sfa.heading import hold_rate  # noqa: E402


def deg(d):
    return math.radians(d)


def test_on_target_no_rate():
    assert hold_rate(deg(10), deg(10)) == 0.0


def test_turned_clockwise_turns_back_counter_clockwise():
    # telemetry yaw and the VEL yaw rate are both clockwise positive (NED)
    r = hold_rate(deg(14), deg(5), k=1.5)
    assert r < 0 and abs(r - (-1.5 * deg(9))) < 1e-9


def test_turned_counter_clockwise_turns_back_clockwise():
    assert hold_rate(deg(-4), deg(5), k=1.5) > 0


def test_takes_the_short_way_across_plus_minus_180():
    # from +179 deg the target -179 deg (= +181) is 2 deg clockwise, not 358 deg counter-clockwise
    r = hold_rate(deg(179), deg(-179), k=1.0)
    assert r > 0 and abs(r - deg(2)) < 1e-9


def test_rate_is_limited():
    assert hold_rate(deg(90), 0.0, k=1.5, max_rate=0.5) == -0.5
    assert hold_rate(deg(-90), 0.0, k=1.5, max_rate=0.5) == 0.5


def test_nonfinite_yaw_gives_zero():
    assert hold_rate(float("nan"), 0.0) == 0.0
