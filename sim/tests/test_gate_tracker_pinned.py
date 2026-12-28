"""The firmware pins its estimate to zero when it takes a stray range of a few centimetres for the floor (2026-12-28)."""
from types import SimpleNamespace

from stampfly_fpv import config
from stampfly_fpv.gate_tracker import GateTracker


def test_an_estimate_pinned_to_zero_in_flight_is_no_news():
    tr = GateTracker(config.load(overrides=["setup=milk_carton_gate"]), None, None, clock=lambda: 0.0)
    m = lambda **k: SimpleNamespace(**dict(dict(state_name="FLYING", pos=(1.0, 0.1, -0.8), vel=(0.5, 0.0, 0.1), att=(0.0, 0.0, 0.0),    # noqa: E731
                                                tof_bottom_mm=340), **k))
    tr.telemetry(m(), 0.00)
    tr.telemetry(m(pos=(0.0, 0.0, 0.0), vel=(0.0, 0.0, 0.0), tof_bottom_mm=31), 0.02)
    assert len(tr.filter.tel) == 1
    tr.telemetry(m(state_name="IDLE_GROUND", pos=(0.0, 0.0, 0.0), vel=(0.0, 0.0, 0.0)), 0.04)          # on the ground zero is true
    assert len(tr.filter.tel) == 2
