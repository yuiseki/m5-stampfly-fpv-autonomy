"""Where the vehicle stops behind the gate, on its real firmware in the simulator: it is brought to the speed it has in the
opening, then runner.LeavePhase (or, for comparison, position hold at once) takes over 0.05 to 0.3 m behind the gate, where the
flight tool believes it is 0.3 m behind.

  python scripts/sils_leave.py
"""
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from stampfly_fpv.deploy import climb_rate  # noqa: E402
from stampfly_fpv.runner import LeavePhase  # noqa: E402
from stampfly_fpv.sils_link import SilsVehicle, proto  # noqa: E402


def fly(speed, leave, flow, seed):
    with tempfile.NamedTemporaryFile("w", suffix=".txt") as f:
        f.write("altitude.vel.kp 0.24\n")
        f.flush()
        with SilsVehicle(noise="n1", seed=seed, env={"SILS_EMU_PARAMS_FILE": f.name}) as v:
            if not v.takeoff():
                return None
            for _ in range(200):                                # lean forward until it is as fast as in the opening
                v.step([proto.guide(v.seq(), 0.0, 0.0, -0.6, 0.0)], 20)
                if np.hypot(*v.truth["vel"][:2]) > speed:
                    break
            p0, z0, way = v.truth["pos"].copy(), v.truth["pos"][2], v.truth["vel"][:2] / np.hypot(*v.truth["vel"][:2])
            yaw = v.telem.att[2] - np.arctan2(v.telem.vel[1], v.telem.vel[0])          # the gate's normal is the way it flies

            class Tracker:
                n = 0

                def state(self, now=None):
                    return SimpleNamespace(p=np.array([0.3, 0.0, v.truth["pos"][2] - z0]), v=np.array([0.0, 0.0, v.truth["vel"][2]]), yaw=yaw)
            phase, why, t = LeavePhase(SimpleNamespace(guide=True), Tracker()), "position hold at once", 0.0
            while leave:
                m = v.telem                                      # as a sensor that reads distances and speeds short would have it
                short = SimpleNamespace(state_name=m.state_name, stick_inhibit=m.stick_inhibit, att=m.att, pos=[flow * x for x in m.pos], vel=[flow * x for x in m.vel])
                kind, out, _ = phase.step(t, short)
                if kind == "end":
                    why = out
                    break
                v.step([proto.guide(v.seq(), climb_rate(out[0]), *out[1:])], 20)
                t += 0.02
            v.step([proto.action(v.seq(), proto.ACT_HOVER)], 20)
            x = []
            for _ in range(200):
                v.step([proto.ping(v.seq(), 0)], 20)
                x.append(v.truth["pos"] - p0)
            x = np.array(x)[:, :2] @ np.array([way, [-way[1], way[0]]]).T
            return x[:, 0].max(), x[-1, 0], np.abs(x[:, 1]).max(), why


def main():
    for leave, speed, flow in ((False, 0.8, 1.0), (False, 1.2, 1.0), (True, 0.5, 1.0), (True, 0.8, 0.7), (True, 1.2, 0.7), (True, 0.8, 1.0), (True, 1.2, 1.0)):
        r = [fly(speed, leave, flow, s) for s in (1, 2, 3)]
        print(f"{'leave, then hold' if leave else 'hold at once':17s} {speed:.1f} m/s, flow reads {flow:.1f}: farthest "
              f"{min(x[0] for x in r):.2f}..{max(x[0] for x in r):.2f} m on, rests at {min(x[1] for x in r):.2f}..{max(x[1] for x in r):.2f} m, "
              f"aside up to {max(x[2] for x in r):.2f} m  ({r[0][3]})", flush=True)


if __name__ == "__main__":
    main()
