"""Over a stool, on the vehicle's real firmware in the simulator (SILS): guidance flies it level and forward, and the floor under it
jumps up by the stool's height and down again. How far does it climb, and how fast does it think it is falling?

  python scripts/sils_stool.py [--exe <emu_vehicle>]
"""
import argparse
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from stampfly_fpv.sils_link import SilsVehicle, proto  # noqa: E402


# a treadmill on 2026-12-28: its motor hood, a gap, the stool with the gate, the belt, and two readings from nowhere
TREADMILL = [(0.4, 0.75, 0.28), (0.85, 1.17, 0.58), (1.1, 2.0, 0.28), (1.42, 1.45, 0.60), (1.47, 1.50, 0.66)]
# another flight that day: 3 to 6 cm, several in a row, which the stock firmware took for standing on the floor
TOO_NEAR = [(0.8, 0.95, 0.03), (1.3, 1.4, 0.045)]


def fly(speed, height, seed, exe=None, frm=0.7, length=0.32, seconds=5.0, floors=None, strays=()):
    """Returns (time, distance, true height change, true climb, its climb estimate, its speed error) every 20 ms from the start."""
    with tempfile.NamedTemporaryFile("w", suffix=".txt") as f:
        f.write("altitude.vel.kp 0.24\neskf.gate.tof_innov 0.7\n")
        f.flush()
        env = {"SILS_EMU_PARAMS_FILE": f.name, "SILS_STOOL": " ".join(f"{x}" for q in floors or [(frm, frm + length, height)] for x in q),
               "SILS_STRAY": " ".join(f"{x}" for q in strays for x in q)}
        end = max(q[1] for q in floors or [(frm, frm + length, height)])
        with SilsVehicle(exe=exe, noise="n1", seed=seed, env=env) as v:
            if not v.takeoff():
                return None
            for _ in range(100):                                    # up to 0.72 m, as before the gate
                v.step([proto.guide(v.seq(), float(np.clip(3 * (0.72 + v.truth["pos"][2]), -0.5, 0.5)), 0.0, 0.0, 0.0)], 20)
            z0, out = v.truth["pos"][2], []
            for i in range(int(seconds / 0.02)):
                s = float(np.hypot(*v.truth["vel"][:2]))
                go = np.hypot(*v.truth["pos"][:2]) < end + 0.8
                pitch = float(np.clip(-0.6 * ((speed if go else 0.0) - s), -0.5, 0.5))
                v.step([proto.guide(v.seq(), 0.0, 0.0, pitch, 0.0) if go or s > 0.2 else proto.action(v.seq(), proto.ACT_HOVER) if i % 25 == 0 else proto.ping(v.seq(), 0)], 20)
                out.append((0.02 * i, np.hypot(*v.truth["pos"][:2]), z0 - v.truth["pos"][2], -v.truth["vel"][2], -v.telem.vel[2],
                            np.hypot(*v.telem.vel[:2]) - np.hypot(*v.truth["vel"][:2])))
            return np.array(out), v.truth["state"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe")
    a = ap.parse_args()
    for height in (0.0, 0.2, 0.44, "treadmill", "readings of 3 cm"):
        for speed in (0.5, 1.0):
            named = isinstance(height, str)
            r = [fly(speed, 0.0 if named else height, s, a.exe, floors=TREADMILL if height == "treadmill" else None,
                     strays=TOO_NEAR if height == "readings of 3 cm" else (), seconds=7.0 if named else 5.0) for s in (1, 2, 3)]
            o = [x[0] for x in r]
            print(f"{height if isinstance(height, str) else f'stool {height:.2f} m'}, {speed:.1f} m/s: up to {100 * max(x[:, 2].max() for x in o):+3.0f} cm, down to {100 * min(x[:, 2].min() for x in o):+3.0f} cm; "
                  f"its climb rate wrong by up to {max(np.abs(x[:, 4] - x[:, 3]).max() for x in o):.2f} m/s, its speed by {max(np.abs(x[:, 5]).max() for x in o):.2f}; "
                  f"{'/'.join(x[1] for x in r)}", flush=True)


if __name__ == "__main__":
    main()
