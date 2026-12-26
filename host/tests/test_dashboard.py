"""The dashboard's picture and its state, without a screen or hardware."""
import importlib.util
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

spec = importlib.util.spec_from_file_location("dashboard", Path(__file__).resolve().parents[1] / "tools" / "dashboard.py")
D = importlib.util.module_from_spec(spec)
spec.loader.exec_module(D)


def telem(**kw):
    return SimpleNamespace(**dict(dict(state_name="FLYING", mode_name="POS_HOLD", armed=True, rssi=-50, battery_mv=3940, tof_bottom_mm=730,
                                       motor=(900, 700, 880, 720), vel=[0.1, 0.0, 0.0], att=[0.0, 0.0, 0.0]), **kw))


@pytest.fixture
def model():
    m = D.Model(clock=lambda: m.now)
    m.now = 100.0
    return m


def test_rates_and_what_counts_as_gone(model):
    for i in range(100):
        model.now = 100 + 0.02 * i
        model.on_telem(telem())
    s = model.snapshot()
    assert s.telem_rate == pytest.approx(50, abs=1) and s.telem is not None and s.jpeg is None and s.fps == 0
    assert s.history[-1][1:] == (0.73, 360)
    model.now += 1.5
    assert model.snapshot().telem is None


def test_the_history_covers_the_charts_span_only(model):
    for i in range(100):
        model.now = 100.0 + i
        model.on_telem(telem())
    assert model.snapshot().history[0][0] >= model.now - D.SPAN


@pytest.mark.parametrize("t", [None, telem(), telem(att=[math.pi, 1.5, -3.0], motor=(1000, 0, 1000, 0), tof_bottom_mm=9000, battery_mv=0),
                               telem(state_name="ARMED_GROUND")])
@pytest.mark.parametrize("video", [False, True])
def test_every_state_can_be_drawn(model, t, video):
    if t:
        model.on_telem(t)
        model.now += 0.02
        model.on_telem(t)
    im = D.draw(model.snapshot(), np.full((480, 640, 3), 200, np.uint8) if video else None)
    assert im.shape == (D.H, D.W, 3) and im.dtype == np.uint8 and im[D.VH:, :240].max() > 100
    assert (im[20:60, 20:60].mean() > 150) == video


def test_the_horizon_tilts_and_moves_like_the_view(model):
    def horizon(att):
        model.on_telem(telem(att=att))
        im = D.draw(model.snapshot(), np.zeros((480, 640, 3), np.uint8))[:D.VH, :D.VW]
        ys, xs = np.nonzero((im == D.GOOD).all(2))
        return [ys[abs(xs - (D.VW / 2 + d)) < 8].mean() for d in (-100, 100)]
    left, right = horizon([0.0, 0.2, 0.0])
    assert left == pytest.approx(right, abs=1) and left > D.VH / 2          # nose up: the horizon lies lower in the view
    left, right = horizon([0.2, 0.0, 0.0])
    assert right < left                                                     # right side down: the horizon rises to the right


def test_battery_colours_follow_the_flight_limits():
    assert [D.battery_color(v) for v in (3.3, 3.6, 3.9)] == [D.BAD, D.WARN, D.GOOD]


def test_usb_power_is_not_shown_as_an_empty_battery(model):
    model.on_telem(telem(battery_mv=1680))
    im = D.draw(model.snapshot(), None)
    assert not (im[70:120, D.VW:] == D.BAD).all(2).any()
