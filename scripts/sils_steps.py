"""Step 5a: stick step responses, SILS (MuJoCo + unmodified firmware, 37 g) vs the JAX model (37 g), from the
same SILS state and with the same sticks.

  STAMPFLY_ECOSYSTEM=<ecosystem root> python scripts/sils_steps.py --out results/sils
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from stampfly_fpv import config, sils as S, vehicle as V  # noqa: E402

HOVER = (3088 - 2048) / 2048          # SILS open-loop hover (alt_flight.scn)
TESTS = {   # name: list of (sticks [thr, roll, pitch, yaw], seconds)
    "roll_+0.5": [([HOVER, 0.5, 0, 0], 1.0), ([HOVER, 0, 0, 0], 1.0)],
    "pitch_-0.5": [([HOVER, 0, -0.5, 0], 1.0), ([HOVER, 0, 0, 0], 1.0)],
    "yaw_+0.5": [([HOVER, 0, 0, 0.5], 1.0), ([HOVER, 0, 0, 0], 1.0)],
    "throttle_+0.06": [([HOVER + 0.06, 0, 0, 0], 1.0), ([HOVER, 0, 0, 0], 1.0)],
    "roll_pitch_doublet": [([HOVER, 0.4, -0.3, 0], 0.4), ([HOVER, -0.4, 0.3, 0], 0.4), ([HOVER, 0, 0, 0], 1.2)],
}


def seq(test):
    return np.concatenate([np.tile(np.array(s, float), (int(round(d * 50)), 1)) for s, d in test])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/sils")
    ap.add_argument("--work", default="runs/sils")
    args = ap.parse_args()
    out, work = Path(args.out), Path(args.work)
    out.mkdir(parents=True, exist_ok=True)
    vp = V.params_from_config(config.load_yaml("vehicle/stampfly_37g.yaml"))
    summary = {}
    fig, axes = plt.subplots(len(TESTS), 4, figsize=(16, 3 * len(TESTS)))
    for row, (name, test) in enumerate(TESTS.items()):
        sticks = seq(test)
        scn = work / f"{name}.scn"
        work.mkdir(parents=True, exist_ok=True)
        t0 = S.write_scn(scn, S.PREROLL, sticks)
        dur = len(sticks) * 0.02
        fl = S.run(scn, work / name, t0 + dur + 0.6)
        tr = S.truth(fl)
        st0 = S.sample(tr, t0)
        tb, vb, _ = S.battery(fl)
        v0 = float(vb[np.argmin(np.abs(tb - t0))])
        jx = S.jax_replay(vp, st0, sticks, v0)
        m = (tr["t"] >= t0) & (tr["t"] <= t0 + dur)
        ts = tr["t"][m] - t0
        es = np.degrees(S.quat_euler(tr["quat"][m]))
        ej = np.degrees(S.quat_euler(jx["quat"]))
        ej[:, 2] = np.degrees(np.unwrap(np.radians(ej[:, 2])))        # unwrap before resampling
        ps, pj = tr["pos"][m] - st0["pos"], jx["pos"] - st0["pos"]
        ej_s = np.stack([np.interp(ts, jx["t"], ej[:, k]) for k in range(3)], 1)
        pj_s = np.stack([np.interp(ts, jx["t"], pj[:, k]) for k in range(3)], 1)
        yaw_unwrap = lambda e: np.degrees(np.unwrap(np.radians(e)))  # noqa: E731
        es[:, 2], ej_s[:, 2] = yaw_unwrap(es[:, 2]), yaw_unwrap(ej_s[:, 2])
        res = dict(
            v_terminal=v0,
            att_rms_diff_deg=float(np.sqrt(np.mean((es[:, :2] - ej_s[:, :2]) ** 2))),
            yaw_end_sils_deg=float(es[-1, 2] - es[0, 2]), yaw_end_jax_deg=float(ej_s[-1, 2] - ej_s[0, 2]),
            roll_max_sils=float(np.abs(es[:, 0]).max()), roll_max_jax=float(np.abs(ej_s[:, 0]).max()),
            pitch_max_sils=float(np.abs(es[:, 1]).max()), pitch_max_jax=float(np.abs(ej_s[:, 1]).max()),
            pos_end_sils=ps[-1].round(3).tolist(), pos_end_jax=pj_s[-1].round(3).tolist(),
            pos_end_diff_m=float(np.linalg.norm(ps[-1] - pj_s[-1])),
            dz_sils=float(ps[-1, 2]), dz_jax=float(pj_s[-1, 2]))
        summary[name] = res
        print(name, json.dumps(res), flush=True)
        for k, lab in enumerate(["roll [deg]", "pitch [deg]", "yaw change [deg]"]):
            ax = axes[row, k]
            off = (es[0, 2], ej_s[0, 2]) if k == 2 else (0, 0)
            ax.plot(ts, es[:, k] - off[0], label="SILS (firmware + MuJoCo)", color="#1f77b4")
            ax.plot(ts, ej_s[:, k] - off[1], label="JAX model", color="#ff7f0e", ls="--")
            ax.set_title(f"{name}: {lab}", fontsize=9)
            ax.grid(alpha=0.3)
        ax = axes[row, 3]
        for k, c in zip(range(3), ["#2ca02c", "#d62728", "#9467bd"]):
            ax.plot(ts, ps[:, k], color=c, label=f"SILS {'NED'[k]}")
            ax.plot(ts, pj_s[:, k], color=c, ls="--", label=f"JAX {'NED'[k]}")
        ax.set_title(f"{name}: displacement [m]", fontsize=9)
        ax.grid(alpha=0.3)
        if row == 0:
            axes[0, 0].legend(fontsize=7)
            ax.legend(fontsize=6, ncol=2)
    for ax in axes[-1]:
        ax.set_xlabel("t from step [s]")
    fig.tight_layout()
    fig.savefig(out / "sils_step_responses.png", dpi=110)
    (out / "sils_step_responses.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
