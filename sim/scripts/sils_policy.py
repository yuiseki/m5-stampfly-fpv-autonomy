"""Step 5b: replay policies' stick sequences in SILS (open loop) and check whether the gate is still passed.

For each fixed-seed single-gate episode the policy flies in the JAX environment with the stock 37 g vehicle
(SILS's model, nominal domain). Its 50 Hz sticks are written as a SILS scenario after a take-off pre-roll. The
gate is moved into the SILS frame relative to the vehicle's pose at the start of the replay. The SILS truth
trajectory is then checked for a pass (same plane-crossing rule, the gate frame and floor as obstacles; SILS
has no walls). The JAX model is also replayed open loop from the SILS start state to separate model error from
closed-loop effects.

  STAMPFLY_ECOSYSTEM=<ecosystem root> python scripts/sils_policy.py --teacher checkpoints/teacher/teacher.pkl \
      --student checkpoints/student/student.pkl --episodes 8
"""
import argparse
import json
import pickle
from pathlib import Path

import jax
import jax.numpy as jnp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from stampfly_fpv import config, course as C, ppo, sils as S, vehicle as V  # noqa: E402
from stampfly_fpv.env import Env, OUTCOMES  # noqa: E402
from stampfly_fpv.student import ObsBuilder, StudentNet  # noqa: E402


def make_policies(env, teacher_path, student_path):
    pols = {}
    if teacher_path:
        d = pickle.load(open(teacher_path, "rb"))
        act = ppo.policy_fn(ppo.ActorCritic(), d["params"], d["norm"])
        pols["teacher"] = (lambda s: jnp.zeros(()), lambda c, s, k: (c, act(env.privileged_obs(s))))
    if student_path:
        p = pickle.load(open(student_path, "rb"))["params"]
        ob, net = ObsBuilder(env), StudentNet()

        def st(c, s, k):
            c, o = ob.step(c, s, k)
            return c, net.apply(p, o["frames"], o["ages"], o["acts"])
        pols["student"] = (ob.init, st)
    return pols


def run_episode(env, pol, key):
    init, step = pol
    s = env.reset(key)
    c = init(s)

    def f(x, k):
        s, c = x
        c, a = step(c, s, k)
        s2, r, d, info = env.step(s, a)
        return (s2, c), (env.action_to_sticks(a), s2.body.pos, s.done)
    (s_end, _), (sticks, pos, was_done) = jax.lax.scan(f, (s, c), jax.random.split(key, env.max_steps))
    n = int(np.sum(~np.asarray(was_done)))
    return s, s_end, np.asarray(sticks)[:n], np.asarray(pos)[:n]


def rz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def check_pass(pos, gate_p, gate_yaw, boxes, half, radius):
    """First forward crossing of the gate plane along a trajectory (N, 3). Returns (result, err, i)."""
    R = C.gate_rot(gate_yaw)
    R = np.asarray(R)
    loc = (pos - gate_p) @ R
    bx = np.asarray(C.boxes_for(boxes, gate_p[2]))
    for i in range(1, len(loc)):
        q = np.clip(loc[i][None], bx[:, 0], bx[:, 1])
        if np.any(np.linalg.norm(loc[i][None] - q, axis=1) < radius) or pos[i, 2] > -radius:
            return "collision", np.nan, i
        if loc[i - 1, 0] < 0 <= loc[i, 0]:
            f = -loc[i - 1, 0] / (loc[i, 0] - loc[i - 1, 0])
            pc = loc[i - 1] + f * (loc[i] - loc[i - 1])
            if abs(pc[1]) < half and abs(pc[2]) < half:
                return "pass", float(np.hypot(pc[1], pc[2])), i
            return "missed_gate", float(np.hypot(pc[1], pc[2])), i
    return "no_crossing", np.nan, len(loc) - 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", default="checkpoints/teacher/teacher.pkl")
    ap.add_argument("--student", default="checkpoints/student/student.pkl")
    ap.add_argument("--episodes", type=int, default=8)
    ap.add_argument("--seed", type=int, default=5000)
    ap.add_argument("--out", default="results/sils")
    ap.add_argument("--work", default="runs/sils_policy")
    args = ap.parse_args()
    out, work = Path(args.out), Path(args.work)
    out.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    cfg = config.load(overrides=["vehicle=vehicle/stampfly_37g.yaml", "course.num_gates=1"])
    env = Env(cfg, randomize=False)
    vp = env.vp0
    pols = make_policies(env, args.teacher if Path(args.teacher).exists() else None,
                         args.student if Path(args.student).exists() else None)
    rows = []
    keys = jax.random.split(jax.random.PRNGKey(args.seed), args.episodes)
    ncol = 4
    nrow_p = int(np.ceil(args.episodes / ncol))
    fig, axes = plt.subplots(len(pols) * nrow_p, ncol, figsize=(4.2 * ncol, 3.2 * len(pols) * nrow_p), squeeze=False)
    for pi, (name, pol) in enumerate(pols.items()):
        for e in range(args.episodes):
            s0, s_end, sticks, pos_jax = run_episode(env, pol, keys[e])
            crs = jax.tree.map(np.asarray, s0.course)
            yaw_e = float(V.quat_to_euler(s0.body.quat)[2])
            p_e = np.asarray(s0.body.pos)
            scn = work / f"{name}_{e}.scn"
            t0 = S.write_scn(scn, S.PREROLL, sticks)
            fl = S.run(scn, work / f"{name}_{e}", t0 + len(sticks) * 0.02 + 0.6)
            tr = S.truth(fl)
            st0 = S.sample(tr, t0)
            tb, vb, _ = S.battery(fl)
            v0 = float(vb[np.argmin(np.abs(tb - t0))])
            yaw_s = float(S.quat_euler(st0["quat"])[2])
            M = rz(yaw_s - yaw_e)
            gate_p = st0["pos"] + M @ (crs.pos[0] - p_e)
            gate_yaw = float(crs.yaw[0]) + yaw_s - yaw_e
            m = (tr["t"] >= t0) & (tr["t"] <= t0 + len(sticks) * 0.02)
            res_s = check_pass(tr["pos"][m], gate_p, gate_yaw, env.boxes, env.half, env.radius)
            jx = S.jax_replay(vp, st0, sticks, v0, control_delay_ticks=0)
            res_j = check_pass(jx["pos"], gate_p, gate_yaw, env.boxes, env.half, env.radius)
            # the JAX episode itself, in the SILS frame
            pos_e_in_s = st0["pos"] + (pos_jax - p_e) @ M.T
            ps = tr["pos"][m]
            n = min(len(ps), len(jx["pos"]))
            div = np.linalg.norm(ps[np.linspace(0, len(ps) - 1, 10).astype(int)] -
                                 jx["pos"][np.linspace(0, len(jx["pos"]) - 1, 10).astype(int)], axis=1)
            row = dict(policy=name, episode=e, jax_episode=OUTCOMES[int(s_end.outcome)],
                       jax_gate_err=float(s_end.gate_err[0]), sils=res_s[0], sils_gate_err=res_s[1],
                       jax_openloop_from_sils_state=res_j[0], jax_openloop_gate_err=res_j[1],
                       sils_vs_jax_openloop_end_divergence_m=float(div[-1]), steps=len(sticks), v_terminal=v0)
            rows.append(row)
            print(json.dumps(row), flush=True)
            ax = axes[pi * nrow_p + e // ncol, e % ncol]
            R = np.asarray(C.gate_rot(gate_yaw))
            v = R[:, 1] * (env.half + 0.06)
            ax.plot([gate_p[1] - v[1], gate_p[1] + v[1]], [gate_p[0] - v[0], gate_p[0] + v[0]], color="#ff7f0e", lw=3)
            ax.plot(ps[:, 1], ps[:, 0], label="SILS", color="#1f77b4")
            ax.plot(jx["pos"][:, 1], jx["pos"][:, 0], "--", label="JAX open loop", color="#2ca02c")
            ax.plot(pos_e_in_s[:, 1], pos_e_in_s[:, 0], ":", label="JAX episode (closed loop)", color="#d62728")
            ax.set_title(f"{name} {e}: JAX {row['jax_episode']}, SILS {res_s[0]}", fontsize=8)
            ax.set_xlabel("E [m]", fontsize=7)
            ax.set_ylabel("N [m]", fontsize=7)
            ax.set_aspect("equal")
            ax.tick_params(labelsize=6)
            if e == 0 and pi == 0:
                ax.legend(fontsize=6)
    fig.suptitle("top view (E right, N up) in the SILS frame: open-loop replay of the policy's sticks", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "sils_policy_replay.png", dpi=110)
    (out / "sils_policy_replay.json").write_text(json.dumps(rows, indent=1))
    for name in pols:
        r = [x for x in rows if x["policy"] == name]
        print(name, "JAX closed loop pass", sum(x["jax_episode"] == "success" for x in r), "/", len(r),
              "| SILS open loop pass", sum(x["sils"] == "pass" for x in r),
              "| JAX open loop from SILS state pass", sum(x["jax_openloop_from_sils_state"] == "pass" for x in r))


if __name__ == "__main__":
    main()
