"""PPO for the privileged teacher (JAX, CPU-parallel over vmapped environments; purejaxrl-style)."""
import time
from functools import partial

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import struct
from flax.training.train_state import TrainState


class ActorCritic(nn.Module):
    act_dim: int = 4
    hidden: int = 256

    @nn.compact
    def __call__(self, x, c=None):
        """x: what the actor sees; c: what the critic sees (default: the same)."""
        h = x
        for _ in range(2):
            h = nn.tanh(nn.Dense(self.hidden, kernel_init=nn.initializers.orthogonal(np.sqrt(2)))(h))
        mu = nn.Dense(self.act_dim, kernel_init=nn.initializers.orthogonal(0.01))(h)
        log_std = self.param("log_std", nn.initializers.constant(-0.7), (self.act_dim,))
        v = x if c is None else c
        for _ in range(2):
            v = nn.tanh(nn.Dense(self.hidden, kernel_init=nn.initializers.orthogonal(np.sqrt(2)))(v))
        v = nn.Dense(1, kernel_init=nn.initializers.orthogonal(1.0))(v)[..., 0]
        return mu, log_std, v


@struct.dataclass
class ObsNorm:
    mean: jnp.ndarray
    var: jnp.ndarray
    count: jnp.ndarray

    @staticmethod
    def create(dim):
        return ObsNorm(jnp.zeros(dim), jnp.ones(dim), jnp.asarray(1e-4))

    def update(self, x):
        x = x.reshape(-1, x.shape[-1])
        bm, bv, bc = x.mean(0), x.var(0), x.shape[0]
        d = bm - self.mean
        tot = self.count + bc
        mean = self.mean + d * bc / tot
        m2 = self.var * self.count + bv * bc + d ** 2 * self.count * bc / tot
        return ObsNorm(mean, m2 / tot, tot)

    def __call__(self, x):
        return jnp.clip((x - self.mean) / jnp.sqrt(self.var + 1e-8), -10, 10)


def gauss_logp(a, mu, log_std):
    return jnp.sum(-0.5 * ((a - mu) / jnp.exp(log_std)) ** 2 - log_std - 0.5 * jnp.log(2 * jnp.pi), -1)


@struct.dataclass
class Runner:
    ts: TrainState
    norm: ObsNorm            # of the actor's observation
    env_state: object
    key: jnp.ndarray
    norm_c: ObsNorm = None   # of the critic's (state policy)


def make_train(env, cfg, state_policy=False):
    """state_policy: the actor sees only what the estimator gives in flight (env.state_obs, its throttle relative to
    the hover throttle) while the critic, which is not needed after training, keeps the privileged observation.
    cfg: dict with num_envs, num_steps, epochs, minibatches, gamma, lam, clip, lr, ent, vf, max_grad_norm."""
    N, T = cfg["num_envs"], cfg["num_steps"]
    net = ActorCritic()
    priv_fn = jax.vmap(env.privileged_obs)
    obs_fn = jax.vmap(env.state_obs) if state_policy else priv_fn
    to_env = jax.vmap(env.state_action) if state_policy else (lambda a, es: a)
    reset_v = jax.vmap(env.reset)
    step_v = jax.vmap(env.step)

    def init(key):
        k1, k2, k3 = jax.random.split(key, 3)
        params = net.init(k1, jnp.zeros(env.priv_dim()))
        tx = optax.chain(optax.clip_by_global_norm(cfg["max_grad_norm"]), optax.adam(cfg["lr"], eps=1e-5))
        ts = TrainState.create(apply_fn=net.apply, params=params, tx=tx)
        es = reset_v(jax.random.split(k2, N))
        norm = ObsNorm.create(env.priv_dim()).update(obs_fn(es))
        return Runner(ts, norm, es, k3, ObsNorm.create(env.priv_dim()).update(priv_fn(es)))

    def rollout(r):
        def step(c, _):
            es, key = c
            key, ka, kr = jax.random.split(key, 3)
            obs, priv = obs_fn(es), priv_fn(es)
            mu, ls, v = net.apply(r.ts.params, r.norm(obs), r.norm_c(priv))
            a = mu + jnp.exp(ls) * jax.random.normal(ka, mu.shape)
            logp = gauss_logp(a, mu, ls)
            es2, rew, done, info = step_v(es, to_env(a, es))
            fresh = reset_v(jax.random.split(kr, N))
            es3 = jax.tree.map(lambda x, y: jnp.where(done.reshape((-1,) + (1,) * (x.ndim - 1)), y, x), es2, fresh)
            tr = dict(obs=obs, priv=priv, a=a, logp=logp, v=v, r=rew, done=done, outcome=info["outcome"],
                      passed=info["passed"])
            return (es3, key), tr
        (es, key), traj = jax.lax.scan(step, (r.env_state, r.key), None, length=T)
        _, _, last_v = net.apply(r.ts.params, r.norm(obs_fn(es)), r.norm_c(priv_fn(es)))
        return es, key, traj, last_v

    def gae(traj, last_v):
        def f(c, x):
            adv, nv = c
            delta = x["r"] + cfg["gamma"] * nv * (1 - x["done"]) - x["v"]
            adv = delta + cfg["gamma"] * cfg["lam"] * (1 - x["done"]) * adv
            return (adv, x["v"]), adv
        _, adv = jax.lax.scan(f, (jnp.zeros_like(last_v), last_v), traj, reverse=True)
        return adv, adv + traj["v"]

    def update(r, _):
        es, key, traj, last_v = rollout(r)
        adv, ret = gae(traj, last_v)
        norm = r.norm.update(traj["obs"])
        norm_c = r.norm_c.update(traj["priv"])
        batch = dict(obs=r.norm(traj["obs"]), priv=r.norm_c(traj["priv"]), a=traj["a"], logp=traj["logp"], adv=adv, ret=ret, v=traj["v"])
        batch = jax.tree.map(lambda x: x.reshape((N * T,) + x.shape[2:]), batch)

        def loss_fn(params, mb):
            mu, ls, v = net.apply(params, mb["obs"], mb["priv"])
            logp = gauss_logp(mb["a"], mu, ls)
            ratio = jnp.exp(logp - mb["logp"])
            a = (mb["adv"] - mb["adv"].mean()) / (mb["adv"].std() + 1e-8)
            pl = -jnp.minimum(ratio * a, jnp.clip(ratio, 1 - cfg["clip"], 1 + cfg["clip"]) * a).mean()
            vc = mb["v"] + jnp.clip(v - mb["v"], -cfg["clip"], cfg["clip"])
            vl = 0.5 * jnp.maximum((v - mb["ret"]) ** 2, (vc - mb["ret"]) ** 2).mean()
            ent = jnp.sum(ls + 0.5 * jnp.log(2 * jnp.pi * jnp.e))
            return pl + cfg["vf"] * vl - cfg["ent"] * ent, (pl, vl, ent)

        def epoch(c, _):
            ts, key = c
            key, kp = jax.random.split(key)
            perm = jax.random.permutation(kp, N * T)
            mbs = jax.tree.map(lambda x: x[perm].reshape((cfg["minibatches"], -1) + x.shape[1:]), batch)

            def mb_step(ts, mb):
                (l, aux), g = jax.value_and_grad(loss_fn, has_aux=True)(ts.params, mb)
                return ts.apply_gradients(grads=g), (l,) + aux
            ts, losses = jax.lax.scan(mb_step, ts, mbs)
            return (ts, key), losses
        (ts, key), losses = jax.lax.scan(epoch, (r.ts, key), None, length=cfg["epochs"])
        d = traj["done"]
        oc = traj["outcome"]
        stats = dict(reward=traj["r"].mean(), episodes=d.sum(), success=((oc == 1) & d).sum(),
                     collision=((oc == 2) & d).sum(), missed=((oc == 3) & d).sum(), flip=((oc == 4) & d).sum(),
                     timeout=((oc == 5) & d).sum(), gates=traj["passed"].sum(), pl=losses[1].mean(),
                     vl=losses[2].mean(), ent=losses[3].mean(), std=jnp.exp(ts.params["params"]["log_std"]).mean())
        return Runner(ts, norm, es, key, norm_c), stats

    return net, init, jax.jit(lambda r: jax.lax.scan(update, r, None, length=cfg["updates_per_call"]))


def policy_fn(net, params, norm):
    """Deterministic teacher: privileged obs -> action (mean)."""
    def act(obs):
        mu, _, _ = net.apply(params, norm(obs))
        return jnp.clip(mu, -1, 1)
    return act


def state_policy_fn(env, d):
    """The actor of a state-policy checkpoint d: env state -> action for env.step (deterministic)."""
    act = policy_fn(ActorCritic(), d["params"], d["norm"])
    return lambda s: jnp.clip(env.state_action(act(env.state_obs(s)), s), -1, 1)
