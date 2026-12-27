"""The vehicle's real firmware in the simulator (SILS) under guidance: what it does with orders that are wrong, late or missing,
with a weak battery, and at the motors' limit. Orders come as the flight tool sends them.

  python scripts/sils_guide.py [--exe <emu_vehicle>] [--kp 0.25]
"""
import argparse
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from stampfly_fpv.deploy import climb_rate, height_stick  # noqa: E402
from stampfly_fpv.sils_link import SilsVehicle, proto  # noqa: E402


def tilt(q):
    return float(np.degrees(np.arccos(np.clip(1 - 2 * (q[1] ** 2 + q[2] ** 2), -1, 1))))


def fly(case, a, eff, seed):
    with tempfile.NamedTemporaryFile("w", suffix=".txt") as f:
        f.write(f"altitude.vel.kp {a.kp}\n")
        f.flush()
        with SilsVehicle(exe=a.exe, noise="n1", seed=seed, env={"SILS_EMU_PARAMS_FILE": f.name, "SILS_EMU_THRUST_EFF": str(eff)}) as v:
            if not v.takeoff():
                return None
            goal, out, k = -v.truth["pos"][2], [], 0

            def go(seconds, **wrong):
                nonlocal k
                for _ in range(int(round(seconds / 0.02))):
                    w, vw = v.truth["pos"][2] + goal, v.truth["vel"][2]
                    c = wrong.get("climb", climb_rate(height_stick(w, vw, 5.0, 0.5)))
                    r, p = wrong.get("roll", 0.0), wrong.get("pitch", 0.0)
                    v.step([] if wrong.get("silent") else [proto.guide(v.seq(), c, r, p, 0.0)], 20)
                    out.append((-v.truth["pos"][2] - goal, tilt(v.truth["quat"])))
                    k += 1
            go(1.0)
            out.clear()
            case(go)
            go(2.0)
            h = np.array(out)
            return 100 * h[:, 0].min(), 100 * h[:, 0].max(), h[:, 1].max(), 100 * abs(h[-10:, 0]).mean(), v.truth["state"]


CASES = {"level flight": lambda go: go(1.0), "full descent for 0.4 s": lambda go: go(0.4, climb=-0.5), "silent for 0.4 s": lambda go: go(0.4, silent=True),
         "24 deg forward for 0.4 s": lambda go: go(0.4, pitch=-0.8),
         "forward, then back, then right": lambda go: (go(0.3, pitch=-0.8), go(0.3, pitch=0.8), go(0.3, roll=0.8)),
         "climb and full tilt together": lambda go: go(0.5, climb=0.5, pitch=-1.0, roll=1.0)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe")
    ap.add_argument("--kp", type=float, default=0.25)
    ap.add_argument("--eff", type=float, nargs="*", default=[1.0, 0.92])
    ap.add_argument("--seeds", type=int, default=2)
    a = ap.parse_args()
    for eff in a.eff:
        for name, case in CASES.items():
            r = [fly(case, a, eff, s) for s in range(1, a.seeds + 1)]
            if None in r:
                print(f"thrust {eff:.2f}  {name}: did not take off")
                continue
            print(f"thrust {eff:.2f}  {name:32s} lowest {min(x[0] for x in r):+4.0f} cm, highest {max(x[1] for x in r):+4.0f} cm, "
                  f"tilt up to {max(x[2] for x in r):3.0f} deg, off by {max(x[3] for x in r):3.0f} cm after 2 s, {'/'.join(x[4] for x in r)}", flush=True)


if __name__ == "__main__":
    main()
