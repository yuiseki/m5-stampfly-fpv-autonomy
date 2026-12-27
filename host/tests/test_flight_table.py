import csv
import math
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def flight(path, yaw_push=0.0, turn=0.0):
    keys = "t,wall,phase,state,z,vz,roll,yaw,battery_mv,m1,m2,m3,m4,cmd_lag".split(",")
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(keys)
        for i in range(400):
            t = i / 50
            state, phase = ("TAKEOFF", "takeoff") if t < 1 else ("FLYING", "hold" if t < 4 else "policy" if t < 6 else "after")
            w.writerow([t, 100 + t, phase, state, -0.7, 0.0, 0.0, turn * max(0, t - 1) / 3, 4200 if i == 0 else 3850,
                        800 + yaw_push, 800 - yaw_push, 800 + yaw_push, 800 - yaw_push, 0.01])


def test_the_odd_flight_is_marked_and_the_others_are_not(tmp_path):
    for i in range(5):
        flight(tmp_path / f"2026-{i}.csv", yaw_push=20 + i)
    flight(tmp_path / "2026-9.csv", yaw_push=150, turn=math.pi)
    out = subprocess.run([sys.executable, str(ROOT / "host/tools/flight_table.py"), *map(str, sorted(tmp_path.glob("*.csv")))],
                         check=True, capture_output=True, text=True).stdout.splitlines()
    odd, usual = out[-1].split(), out[3].split()
    assert odd[4] == "15.0*" and odd[6].startswith("17") and odd[6].endswith("*")
    assert usual[1] == "3.0" and usual[2] == "80.0" and usual[3] == "0.35" and "*" not in out[3]
