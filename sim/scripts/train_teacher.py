"""Step 3: train the privileged teacher with PPO on randomised domains and 1-3 gate courses.

  python scripts/train_teacher.py --steps 60e6 --out checkpoints/teacher
  python scripts/train_teacher.py --steps 30e6 --out checkpoints/teacher_slow --init checkpoints/teacher/teacher.pkl \
      --override reward.speed=1.0 --override reward.speed_limit=1.5      # continue with a speed limit
"""
import argparse
import csv
import json
import pickle
import time
from pathlib import Path

import jax
import numpy as np

from stampfly_fpv import config, ppo
from stampfly_fpv.env import Env

PPO = dict(num_envs=1024, num_steps=64, epochs=4, minibatches=8, gamma=0.99, lam=0.95, clip=0.2, lr=3e-4,
           ent=0.0, vf=0.5, max_grad_norm=0.5, updates_per_call=10)
TRAIN_OVERRIDES = ["course.num_gates=3", "course.room=[9.0,7.0,2.4]", "course.random_num_gates=true"]


def train_overrides(asked):
    """Courses of 1 to 3 gates in a big room, unless the setup is a loop round one gate, or round a pair, in a room of its own."""
    cc = config.load(overrides=asked)["course"]
    return list(asked) if cc.get("loop") or cc.get("pair") else TRAIN_OVERRIDES + list(asked)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=float, default=60e6)
    ap.add_argument("--out", default="checkpoints/teacher")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--nominal", action="store_true", help="train without domain randomisation")
    ap.add_argument("--override", action="append", default=[], help="config override key.sub=value (repeatable)")
    ap.add_argument("--init", help="start from this teacher.pkl (parameters and observation normaliser)")
    ap.add_argument("--init-std", type=float, help="with --init: start again with this much exploration (action std)")
    ap.add_argument("--state-policy", action="store_true",
                    help="train a policy that can fly: it sees the estimator's position, not the true one, and none of the"
                         " vehicle's hidden parameters (Env.state_obs). --init takes a teacher or another state policy")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    overrides = train_overrides(args.override)
    cfg = config.load(overrides=overrides)
    env = Env(cfg, randomize=not args.nominal)
    net, init, train = ppo.make_train(env, PPO, state_policy=args.state_policy)
    r = init(jax.random.PRNGKey(args.seed))
    if args.init:
        d = pickle.load(open(args.init, "rb"))
        if args.init_std:
            d["params"] = jax.tree.map(lambda x: x, d["params"])
            d["params"]["params"]["log_std"] = np.full_like(d["params"]["params"]["log_std"], np.log(args.init_std))
        r = r.replace(ts=r.ts.replace(params=d["params"]), norm=d["norm"], norm_c=d.get("norm_c", d["norm"]))
    per_call = PPO["num_envs"] * PPO["num_steps"] * PPO["updates_per_call"]
    calls = int(np.ceil(args.steps / per_call))
    (out / "config.json").write_text(json.dumps(dict(ppo=PPO, overrides=overrides, init=args.init, randomize=not args.nominal,
                                                     seed=args.seed, state_policy=args.state_policy, steps=calls * per_call), indent=1))
    f = open(out / "train_log.csv", "w", newline="")
    w = None
    t0 = time.time()
    for c in range(calls):
        r, st = train(r)
        st = {k: np.asarray(v) for k, v in st.items()}
        ep = st["episodes"].sum()
        row = dict(env_steps=(c + 1) * per_call, wall_s=round(time.time() - t0, 1),
                   reward=float(st["reward"].mean()), episodes=int(ep),
                   success=float(st["success"].sum() / max(ep, 1)), collision=float(st["collision"].sum() / max(ep, 1)),
                   missed=float(st["missed"].sum() / max(ep, 1)), flip=float(st["flip"].sum() / max(ep, 1)),
                   timeout=float(st["timeout"].sum() / max(ep, 1)), gates_per_ep=float(st["gates"].sum() / max(ep, 1)),
                   value_loss=float(st["vl"].mean()), action_std=float(st["std"][-1]))
        if w is None:
            w = csv.DictWriter(f, fieldnames=list(row))
            w.writeheader()
        w.writerow(row)
        f.flush()
        print(" ".join(f"{k}={v:.3g}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()), flush=True)
        if (c + 1) % 10 == 0 or c == calls - 1:
            with open(out / "teacher.pkl", "wb") as fp:
                pickle.dump(dict(params=jax.device_get(r.ts.params), norm=jax.device_get(r.norm),
                                 norm_c=jax.device_get(r.norm_c), guide=env.guide, state_policy=args.state_policy,
                                 tell=dict(hover=bool(cfg.get("estimator", {}).get("tell_hover")),
                                           blind=bool(cfg.get("estimator", {}).get("tell_blind")))), fp)
    print("== done ==", flush=True)


if __name__ == "__main__":
    main()
