import math
import os
import sys
from types import SimpleNamespace

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from sfa.sticks import StickHold, hover_throttle, settled_hover_throttle, undo_deadband  # noqa: E402


def telem(pos=(0, 0, -0.5), vel=(0, 0, 0), att=(0, 0, 0), thrust_n=0.336):
    return SimpleNamespace(pos=list(pos), vel=list(vel), att=list(att), thrust_n=thrust_n)


def firmware_deadband(x):
    return 0.0 if abs(x) < 0.05 else math.copysign((abs(x) - 0.05) / 0.95, x)


def test_hover_throttle_is_the_thrust_over_full_thrust():
    assert abs(hover_throttle(telem(thrust_n=0.336)) - 0.5) < 1e-9


def test_undo_deadband_is_the_inverse_of_the_firmware_deadband():
    for x in (-1.0, -0.4, -0.01, 0.0, 0.02, 0.3, 1.0):
        assert abs(firmware_deadband(undo_deadband(x)) - x) < 1e-9
    assert undo_deadband(3.0) == 1.0


def test_at_the_target_the_sticks_are_hover_and_neutral():
    h = StickHold(0.5)
    assert h.step(telem()) == (0.5, 0.0, 0.0, 0.0)
    assert h.step(telem()) == (0.5, 0.0, 0.0, 0.0)


def test_moving_forward_pitches_the_nose_up_and_right_rolls_left():
    h = StickHold(0.5)
    h.step(telem())
    thr, roll, pitch, yaw = h.step(telem(vel=(0.3, 0, 0)))
    assert pitch > 0.05 and roll == 0.0
    thr, roll, pitch, yaw = h.step(telem(vel=(0, 0.3, 0)))
    assert roll < -0.05 and pitch == 0.0


def test_body_frame_follows_the_heading():
    h = StickHold(0.5)
    h.step(telem(att=(0, 0, math.pi / 2)))                   # nose along +y (east)
    thr, roll, pitch, yaw = h.step(telem(vel=(0, 0.3, 0), att=(0, 0, math.pi / 2)))   # moving along the nose
    assert pitch > 0.05 and abs(roll) < 1e-6


def test_displaced_vehicle_is_pulled_back():
    h = StickHold(0.5)
    h.step(telem())
    thr, roll, pitch, yaw = h.step(telem(pos=(-0.2, 0.1, -0.5)))   # behind and right of the target
    assert pitch < -0.05 and roll < -0.05


def test_too_low_or_sinking_adds_throttle_within_the_limit():
    h = StickHold(0.5)
    h.step(telem())
    assert h.step(telem(pos=(0, 0, -0.4)))[0] > 0.505       # 0.1 m low
    assert h.step(telem(vel=(0, 0, 0.2)))[0] > 0.505        # sinking
    assert h.step(telem(pos=(0, 0, -0.7)))[0] < 0.495       # 0.2 m high
    assert h.step(telem(pos=(0, 0, 3.0)))[0] == 0.6         # clamped at hover + 0.10
    assert h.step(telem(pos=(0, 0, -9.0)))[0] == 0.35       # and at hover - 0.15


def test_a_lasting_height_error_keeps_adding_throttle():
    h = StickHold(0.5)
    h.step(telem())
    first = h.step(telem(pos=(0, 0, -0.45)))[0]
    for _ in range(50):
        last = h.step(telem(pos=(0, 0, -0.45)))[0]
    assert last > first + 0.003


def test_tilt_is_limited():
    h = StickHold(0.5, max_tilt_deg=10.0)
    h.step(telem())
    thr, roll, pitch, yaw = h.step(telem(vel=(5.0, 0, 0)))
    assert abs(firmware_deadband(pitch) - 10.0 / 30.0) < 1e-6


def test_the_yaw_stick_stays_centred():
    h = StickHold(0.5)
    h.step(telem(att=(0, 0, 1.0)))
    assert h.step(telem(att=(0, 0, 1.3)))[3] == 0.0          # STABILIZE holds the heading with a centred stick


def test_move_shifts_the_target_along_the_heading():
    h = StickHold(0.5)
    h.step(telem(pos=(1.0, 2.0, -0.5), att=(0, 0, math.pi / 2)))
    h.move(0.3, math.pi / 2)                                   # heading +y: forward is +y
    assert abs(h.target[0] - 1.0) < 1e-9 and abs(h.target[1] - 2.3) < 1e-9 and h.target[2] == -0.5
    thr, roll, pitch, yaw = h.step(telem(pos=(1.0, 2.0, -0.5), att=(0, 0, math.pi / 2)))
    assert pitch < -0.05 and roll == 0.0                        # nose down: towards the target ahead


def test_settled_hover_throttle_ignores_the_takeoff_and_a_climb_that_starts():
    # 2 s of sinking after the takeoff, then 3 s at 2 % more thrust than hover, which speeds the climb up
    s = [(i * 0.02, 0.60, 0.0) for i in range(100)] + [(2 + i * 0.02, 0.70 * 1.02, i * 0.02 * 0.02 * 9.81) for i in range(151)]
    assert abs(settled_hover_throttle(s) - 0.70) < 0.002


def test_settled_hover_throttle_of_a_short_hold_is_the_mean():
    assert abs(settled_hover_throttle([(0.0, 0.6, 0.0), (0.02, 0.8, 0.3)]) - 0.7) < 1e-9
