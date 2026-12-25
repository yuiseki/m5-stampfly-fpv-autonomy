"""Fixed-seed evaluation of the policies, nominal and randomised conditions reported separately.

  python scripts/evaluate.py --episodes 256 --out results/eval            # vectorised (surrogate images)
  python scripts/evaluate.py --true-pipeline --episodes 16 --out results/eval   # student through VGA/JPEG q75

Conditions: {1 gate, 3 gates} x {nominal, randomised}. Seeds are fixed per condition (same courses and domains
for every policy).
"""
import argparse
import json
import pickle
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from stampfly_fpv import config, evaluate as E, policies as P, ppo, viz
from stampfly_fpv.env import Env
from stampfly_fpv.student import ObsBuilder, StudentNet, to_absolute

CIRCUIT12 = ["course.circuit=true", "course.num_gates=12", "course.laps=2", "course.room=[11.0,11.0,2.4]",
             "course.episode_time=3.0"]
CONDITIONS = {
    "1gate_nominal": (["course.num_gates=1"], False, 101),
    "1gate_randomised": (["course.num_gates=1"], True, 102),
    "3gates_nominal": (["course.num_gates=3", "course.room=[9.0,7.0,2.4]"], False, 103),
    "3gates_randomised": (["course.num_gates=3", "course.room=[9.0,7.0,2.4]"], True, 104),
    # 12 gates in a closed loop (30 deg between gates), 2 laps = 24 passes; 3 s per gate before the timeout
    "circuit12_nominal": (CIRCUIT12, False, 105),
    "circuit12_randomised": (CIRCUIT12, True, 106),
    # the cardboard gate (0.40 m inside) on a side table, configs/setups/cardboard_table.yaml
    "table_1gate_nominal": (["setup=cardboard_table", "course.num_gates=1"], False, 111),
    "table_1gate_randomised": (["setup=cardboard_table", "course.num_gates=1"], True, 112),
    "table_3gates_randomised": (["setup=cardboard_table", "course.num_gates=3", "course.room=[9.0,7.0,2.4]"], True, 113),
    # the same in a room with 1.2 m in front of the gate and behind it: stop before the back wall (1.5 s after)
    "short_nominal": (["setup=cardboard_table_short"], False, 121),
    "short_randomised": (["setup=cardboard_table_short"], True, 122),
    "clutter_nominal": (["setup=cardboard_table_short_clutter"], False, 131),
    "clutter_randomised": (["setup=cardboard_table_short_clutter"], True, 132),
    "circuit12_oval_randomised": (CIRCUIT12 + ["course.circuit_oval=0.3"], True, 107),   # ovals: uneven turns and spacing
}


def policies(env, teacher, student):
    out = {"random": (None, lambda c, s, k: (c, P.random_policy(env, s, k))),
           "scripted_privileged": (None, lambda c, s, k: (c, P.scripted_policy(env, s)))}
    if teacher and Path(teacher).exists():
        d = pickle.load(open(teacher, "rb"))
        if d.get("state_policy"):
            fly = ppo.state_policy_fn(env, d)
            out["state_policy"] = (None, lambda c, s, k: (c, fly(s)))
        else:
            act = ppo.policy_fn(ppo.ActorCritic(), d["params"], d["norm"])
            out["teacher_privileged"] = (None, lambda c, s, k: (c, act(env.privileged_obs(s))))
    if student and Path(student).exists():
        ck = pickle.load(open(student, "rb"))
        p, rel = ck["params"], bool(ck.get("throttle_relative", False))
        ob, net = ObsBuilder(env, relative=rel), StudentNet()

        def st(c, s, k):
            c, o = ob.step(c, s, k)
            a = net.apply(p, o["frames"], o["ages"], o["acts"])
            return c, (to_absolute(a, s.domain.hover_thr) if rel else a)
        out["student_fpv"] = (ob.init, st)
    return out


def student_true_pipeline(env, student_path):
    """A policy for viz.record_episode that feeds the student the true-pipeline image of the held frame."""
    ck = pickle.load(open(student_path, "rb"))
    p, rel = ck["params"], bool(ck.get("throttle_relative", False))
    ob, net = ObsBuilder(env, relative=rel), StudentNet()
    apply = jax.jit(lambda o: net.apply(p, o["frames"], o["ages"], o["acts"]))
    state = {}

    def pol(e, s, key, img, fi):
        if "c" not in state or int(s.tick) == 0:
            state["c"] = ob.init(s)
        c = state["c"]
        new = bool(fi["have"]) and int(fi["k"]) != int(c.last_k)
        if new:
            c = ob.push(c, jnp.asarray(img), jnp.asarray(fi["capture"]), jnp.asarray(fi["k"]), jnp.asarray(True))
        state["c"] = c
        a = apply(ob.obs(c, s))
        return to_absolute(a, s.domain.hover_thr) if rel else a
    return pol


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", default="checkpoints/teacher/teacher.pkl")
    ap.add_argument("--student", default="checkpoints/student/student.pkl")
    ap.add_argument("--episodes", type=int, default=256)
    ap.add_argument("--out", default="results/eval")
    ap.add_argument("--true-pipeline", action="store_true")
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--conditions", nargs="*", default=None, help="subset of: " + " ".join(CONDITIONS))
    ap.add_argument("--override", action="append", default=[],
                    help="config override added after every condition's own (repeatable), e.g. course.background=...")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    allres = {}
    for cname, (ov, rnd, seed) in CONDITIONS.items():
        if args.conditions and cname not in args.conditions:
            continue
        env = Env(config.load(overrides=ov + args.override), randomize=rnd)
        if args.true_pipeline:
            pol = student_true_pipeline(env, args.student)
            eps = []
            for k in jax.random.split(jax.random.PRNGKey(seed), args.episodes):
                recs, meta = viz.record_episode(env, pol, k)
                for r in recs:                      # keep only what the metrics need, not the VGA frames
                    for f in ("clean", "degraded", "policy_in"):
                        r.pop(f, None)
                eps.append((recs, meta))
            res = E.metrics_from_records(eps)
            allres.setdefault("student_fpv_true_pipeline", {})[cname] = res
            print(cname, "student_fpv_true_pipeline", json.dumps(res), flush=True)
            continue
        for pname, (init, step) in policies(env, args.teacher, args.student).items():
            if args.only and pname not in args.only:
                continue
            res, _ = E.evaluate_vectorised(env, step, args.episodes, seed, init)
            allres.setdefault(pname, {})[cname] = res
            print(cname, pname, json.dumps(res), flush=True)
    name = "eval_true_pipeline" if args.true_pipeline else "eval"
    (out / f"{name}.json").write_text(json.dumps(allres, indent=1))
    keys = ["success_rate", "collision_rate", "missed_gate_rate", "flip_rate", "timeout_rate", "gate_err_mean",
            "pass_time_mean", "stick_mag", "stick_change"]
    if not args.true_pipeline:
        keys += ["pass_speed_mean", "pass_speed_max", "max_speed_max"]
    lines = [f"| policy | condition | episodes | " + " | ".join(keys) + " |",
             "|" + "---|" * (len(keys) + 3)]
    for pname, conds in allres.items():
        for cname, r in conds.items():
            vals = " | ".join(f"{r[k]:.3f}" for k in keys)
            lines.append(f"| {pname} | {cname} | {r['episodes']} | {vals} |")
    (out / f"{name}.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
