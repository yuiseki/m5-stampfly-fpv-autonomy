"""Flight log rows and the summary of a takeoff / hover / land test (pure: tested in host/tests/test_flight.py)."""
import math
import statistics
from dataclasses import dataclass


@dataclass
class Row:
    t: float          # host monotonic time [s]
    state: str
    tof_mm: int       # downward ToF, 0 = invalid
    pos: tuple        # estimated position NED [m]
    battery_mv: int
    flags: int
    motor: tuple      # duty x1000


def summarize(rows, t_takeoff_cmd, t_land_cmd):
    states = []
    for r in rows:
        if not states or states[-1] != r.state:
            states.append(r.state)
    flying = [r for r in rows if r.state == "FLYING"]
    s = dict(states=states, reached_flying=bool(flying), to_flying_s=None, hold_tof_m=None, hold_drift_m=None,
             landed=False, land_s=None)
    if flying:
        s["to_flying_s"] = flying[0].t - t_takeoff_cmd
        tof = [r.tof_mm / 1000 for r in flying if r.tof_mm > 0]
        if tof:
            s["hold_tof_m"] = (min(tof), statistics.median(tof), max(tof))
        x0, y0 = flying[0].pos[0], flying[0].pos[1]
        s["hold_drift_m"] = max(math.hypot(r.pos[0] - x0, r.pos[1] - y0) for r in flying)
    if t_land_cmd is not None:
        after = [r for r in rows if r.t >= t_land_cmd and r.state == "IDLE_GROUND"]
        if after:
            s["landed"] = True
            s["land_s"] = after[0].t - t_land_cmd
    return s
