"""Summary of a hover flight log (host/sfa/flight.py)."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from sfa.flight import Row, summarize  # noqa: E402


def row(t, state, tof=0, x=0.0, y=0.0, bat=4100):
    return Row(t=t, state=state, tof_mm=tof, pos=(x, y, -tof / 1000), battery_mv=bat, flags=0, motor=(0, 0, 0, 0))


def test_summary_of_a_clean_hover():
    rows = [row(0.0, "IDLE_GROUND"), row(1.0, "ARMED_GROUND"), row(1.5, "TAKEOFF", 100),
            row(3.0, "FLYING", 480, 0.0, 0.0), row(4.0, "FLYING", 500, 0.05, 0.0), row(5.0, "FLYING", 520, 0.05, 0.12),
            row(6.0, "LANDING", 400), row(8.0, "IDLE_GROUND", 30)]
    s = summarize(rows, t_takeoff_cmd=0.5, t_land_cmd=6.0)
    assert s["reached_flying"] and abs(s["to_flying_s"] - 2.5) < 1e-9
    assert s["hold_tof_m"] == (0.48, 0.50, 0.52)  # min, median, max while FLYING
    assert abs(s["hold_drift_m"] - 0.13) < 1e-9   # max horizontal distance from the first FLYING position
    assert s["landed"] and abs(s["land_s"] - 2.0) < 1e-9
    assert s["states"] == ["IDLE_GROUND", "ARMED_GROUND", "TAKEOFF", "FLYING", "LANDING", "IDLE_GROUND"]


def test_summary_when_takeoff_never_started():
    rows = [row(0.0, "IDLE_GROUND"), row(5.0, "IDLE_GROUND")]
    s = summarize(rows, t_takeoff_cmd=0.5, t_land_cmd=None)
    assert not s["reached_flying"] and s["to_flying_s"] is None and s["hold_tof_m"] is None
    assert s["states"] == ["IDLE_GROUND"]
