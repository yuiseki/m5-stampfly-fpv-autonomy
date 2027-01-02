"""The measurements that are the same for every recorded flight (scripts/flight_table.py)."""
import importlib.util
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location("flight_table", Path(__file__).resolve().parents[1] / "scripts" / "flight_table.py")
table = importlib.util.module_from_spec(spec)
spec.loader.exec_module(table)


def flight(sag=300.0):
    """3 s on the floor, 5 s of hover, 10 s of policy at 50 Hz: two passes, one of them 0.1 m low."""
    t = np.arange(0, 18, 0.02)
    air, policy = t >= 3, t >= 8
    d = {k: np.zeros(len(t)) for k in table.COLUMNS}
    d |= dict(t=t, state=np.where(air, "FLYING", "IDLE_GROUND"), phase=np.where(policy, "policy", "climb"))
    d["battery_mv"] = np.where(air, 4280 - sag, 4280)
    d["m1"] = d["m3"] = np.where(policy, 900.0, 820.0)
    d["m2"] = d["m4"] = np.where(policy, 700.0, 780.0)
    d["stick_thr"] = np.where((t > 10) & (t < 11), 1.0, 0.75)
    d["az_avg"] = np.where((t > 10.05) & (t < 11), -11.5, -9.8)
    d["yaw"] = np.where(policy, np.angle(np.exp(1j * (t - 8))), 0.0)             # 57 deg/s to the right, wrapped
    d["est_v"] = np.where((t > 12) & (t < 15), 0.8, 0.0)
    d["est_w"] = np.where(t < 14, 0.0, 0.1)
    d["frame_age"] = np.where((t > 16) & (t < 17), t - 16, 0.05)
    return d


def test_it_measures_a_flight():
    m = table.measure(flight())
    assert abs(m["sag"] - 300) < 1 and abs(m["lift"] - 11.5) < 0.05 and abs(m["pairs"] - 200) < 1 and abs(m["hover_pairs"] - 40) < 1
    assert abs(m["turning"] - 57.3) < 0.5 and m["full"] == 0 and abs(m["blind"] - 0.07) < 0.01 and 0.9 < m["longest"] <= 1 and m["low"] == 0.1


def test_a_vehicle_that_stayed_down_has_no_line():
    d = flight()
    d["state"][:] = "IDLE_GROUND"
    assert table.measure(d) is None
