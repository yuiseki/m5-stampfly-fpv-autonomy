"""Step 4: distil the privileged teacher into the FPV student by DAgger.

Each iteration rolls out N randomised environments for T policy steps. The executed action is the teacher's
with probability beta (decaying to 0), else the student's; every visited state is labelled with the teacher's
action on the true state. The student (CNN on 3 delayed, degraded frames + their ages + 4 previous sticks)
regresses the labels from an aggregated buffer.

  python scripts/train_student.py --teacher checkpoints/teacher/teacher.pkl --out checkpoints/student
"""
import argparse
import csv
import json
import pickle
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax.training.train_state import TrainState

from stampfly_fpv import config, ppo
from stampfly_fpv.env import Env
from stampfly_fpv.student import ObsBuilder, StudentNet, to_absolute, to_relative

TRAIN_OVERRIDES = ["course.num_gates=3", "course.room=[9.0,7.0,2.4]", "course.random_num_gates=true"]


def load_teacher(path):
    d = pickle.load(open(path, "rb"))
    net = ppo.ActorCritic()
    return ppo.policy_fn(net, d["params"], d["norm"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", default="checkpoints/teacher/teacher.pkl")
    ap.add_argument("--out", default="checkpoints/student")
    ap.add_argument("--iters", type=int, default=60)
    ap.add_argument("--num_envs", type=int, default=256)
    ap.add_argument("--steps", type=int, default=64)
    ap.add_argument("--buffer", type=int, default=150_000)
    ap.add_argument("--grad_steps", type=int, default=250)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--beta_iters", type=int, default=20, help="iterations over which beta decays 1 -> 0")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", action="store_true",
                    help="continue from <out>/student.pkl and append to its train_log.csv (the buffer starts empty)")
    ap.add_argument("--override", action="append", default=[], help="config override key.sub=value (repeatable)")
    ap.add_argument("--init", help="start from this student.pkl instead of random weights")
    ap.add_argument("--relative-throttle", action="store_true",
                    help="the student sees and outputs the throttle relative to the hover throttle (student.to_relative);"
                         " on the real vehicle the hover throttle measured in position hold takes its place")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    start = 0
    if args.resume:
        with open(out / "train_log.csv") as f:
            start = sum(1 for _ in f) - 1
    cfg_path = out / ("config.json" if not args.resume else f"config_resume_{start}.json")
    cfg_path.write_text(json.dumps(dict(vars(args), overrides=TRAIN_OVERRIDES + args.override), indent=1))
    cfg = config.load(overrides=TRAIN_OVERRIDES + args.override)
    env = Env(cfg, randomize=True)
    relative = args.relative_throttle
    if args.resume:
        relative = bool(pickle.load(open(out / "student.pkl", "rb")).get("throttle_relative", False))
    ob = ObsBuilder(env, relative=relative)
    teacher = load_teacher(args.teacher)
    net = StudentNet()
    key = jax.random.PRNGKey(args.seed)
    key, kn, kr = jax.random.split(key, 3)
    s0 = env.reset(kr)
    c0 = ob.init(s0)
    o0 = ob.obs(c0, s0)
    params = net.init(kn, o0["frames"], o0["ages"], o0["acts"])
    if args.init:
        params = pickle.load(open(args.init, "rb"))["params"]
    if args.resume:
        params = pickle.load(open(out / "student.pkl", "rb"))["params"]
        key = jax.random.fold_in(key, start)
    ts = TrainState.create(apply_fn=net.apply, params=params, tx=optax.adam(3e-4))
    N, T = args.num_envs, args.steps

    reset_v = jax.vmap(env.reset)
    init_c = jax.vmap(ob.init)

    @jax.jit
    def rollout(params, es, cs, key, beta):
        def step(carry, _):
            es, cs, key = carry
            key, kimg, kb, kr = jax.random.split(key, 4)
            cs, obs = jax.vmap(ob.step)(cs, es, jax.random.split(kimg, N))
            a_t = jax.vmap(teacher)(jax.vmap(env.privileged_obs)(es))
            a_s = net.apply(params, obs["frames"], obs["ages"], obs["acts"])
            if relative:                        # labels and the student's output in the relative form
                hov = es.domain.hover_thr
                a_t = to_relative(a_t, hov)
                a_s_abs = to_absolute(a_s, hov)
                a_t_abs = to_absolute(a_t, hov)
            else:
                a_s_abs, a_t_abs = a_s, a_t
            use_t = jax.random.uniform(kb, (N,)) < beta
            a = jnp.where(use_t[:, None], a_t_abs, a_s_abs)
            es2, r, done, info = jax.vmap(env.step)(es, a)
            fresh = reset_v(jax.random.split(kr, N))
            sel = lambda x, y: jnp.where(done.reshape((-1,) + (1,) * (x.ndim - 1)), y, x)  # noqa: E731
            es3 = jax.tree.map(sel, es2, fresh)
            cs3 = jax.tree.map(sel, cs, init_c(fresh))
            rec = dict(frames=jnp.round(obs["frames"] * 255).astype(jnp.uint8), ages=obs["ages"], acts=obs["acts"],
                       label=a_t, done=done, outcome=info["outcome"], passed=info["passed"],
                       err=jnp.sum((a_s - a_t) ** 2, -1))
            return (es3, cs3, key), rec
        (es, cs, key), recs = jax.lax.scan(step, (es, cs, key), None, length=T)
        return es, cs, recs

    @jax.jit
    def train_step(ts, frames, ages, acts, label):
        def loss_fn(p):
            a = net.apply(p, frames.astype(jnp.float32) / 255.0, ages, acts)
            w = jnp.array([2.0, 1.0, 1.0, 0.5])            # throttle errors matter most for staying airborne
            return jnp.mean(jnp.sum(w * (a - label) ** 2, -1))
        l, g = jax.value_and_grad(loss_fn)(ts.params)
        return ts.apply_gradients(grads=g), l

    key, kr = jax.random.split(key)
    es = reset_v(jax.random.split(kr, N))
    cs = init_c(es)
    F, h, w = ob.F, ob.h, ob.w
    buf = dict(frames=np.zeros((args.buffer, F, h, w, 3), np.uint8), ages=np.zeros((args.buffer, F), np.float32),
               acts=np.zeros((args.buffer, 16), np.float32), label=np.zeros((args.buffer, 4), np.float32))
    n_buf, head = 0, 0
    rng = np.random.default_rng(args.seed)
    log = open(out / "train_log.csv", "a" if args.resume else "w", newline="")
    wr = None
    header_written = args.resume
    t0 = time.time()
    for it in range(start, start + args.iters):
        beta = max(0.0, 1.0 - it / args.beta_iters)
        key, kk = jax.random.split(key)
        es, cs, recs = rollout(ts.params, es, cs, kk, beta)
        recs = jax.device_get(recs)
        m = N * T
        for k in buf:
            x = recs[k].reshape((m,) + recs[k].shape[2:])
            idx = (head + np.arange(m)) % args.buffer
            buf[k][idx] = x
        head = (head + m) % args.buffer
        n_buf = min(n_buf + m, args.buffer)
        losses = []
        for _ in range(args.grad_steps):
            j = rng.integers(0, n_buf, args.batch)
            ts, l = train_step(ts, buf["frames"][j], buf["ages"][j], buf["acts"][j], buf["label"][j])
            losses.append(float(l))
        d, oc = recs["done"], recs["outcome"]
        ep = max(int(d.sum()), 1)
        row = dict(iter=it, beta=round(beta, 3), samples=(it + 1) * m, buffer=n_buf, wall_s=round(time.time() - t0, 1),
                   loss=float(np.mean(losses)), action_err=float(recs["err"].mean()), episodes=int(d.sum()),
                   success=float(((oc == 1) & d).sum() / ep), collision=float(((oc == 2) & d).sum() / ep),
                   missed=float(((oc == 3) & d).sum() / ep), flip=float(((oc == 4) & d).sum() / ep),
                   timeout=float(((oc == 5) & d).sum() / ep), gates_per_ep=float(recs["passed"].sum() / ep))
        if wr is None:
            wr = csv.DictWriter(log, fieldnames=list(row))
            if not header_written:
                wr.writeheader()
        wr.writerow(row)
        log.flush()
        print(" ".join(f"{k}={v:.3g}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()), flush=True)
        with open(out / "student.pkl", "wb") as fp:
            pickle.dump(dict(params=jax.device_get(ts.params), throttle_relative=relative), fp)
    print("== done ==", flush=True)


if __name__ == "__main__":
    main()
