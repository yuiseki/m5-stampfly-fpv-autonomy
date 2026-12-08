"""Fixed-seed evaluation. Metrics per episode, then aggregated:
  success      all gates passed in order before the time limit
  collision    the 6 cm sphere touched a wall, the floor, the ceiling, a gate frame or its post
  missed_gate  crossed the plane of the current gate outside its opening (or backwards through it)
  flip         |roll| or |pitch| > 80 deg
  timeout      episode_time x gates elapsed
  gate_err     distance of the crossing point from the gate centre [m], over passed gates
  pass_time    time to pass the last gate [s], successful episodes
  stick_mag    RMS over the episode of (throttle - hover throttle, roll, pitch, yaw) sticks
  stick_change RMS of the change of the sticks between successive 20 ms packets
  pass_speed   speed in the step the last gate is passed [m/s], successful episodes (vectorised evaluation only).
               Before 2026-12-08 this was the speed at the end of the episode (after the stop time), mislabelled.
  max_speed    the highest speed in the episode [m/s] (vectorised evaluation only)
"""
import jax
import jax.numpy as jnp
import numpy as np

from .env import OUTCOMES


def _metrics_from(outcomes, gate_err, pass_time, mag, chg, steps, gates, pass_speed=None, max_speed=None):
    n = len(outcomes)
    res = {f"{o}_rate": float(np.mean(outcomes == i)) for i, o in enumerate(OUTCOMES) if i > 0}
    ge = gate_err[np.isfinite(gate_err)]
    res.update(episodes=n, gates_passed_mean=float(np.mean(gates)),
               gate_err_mean=float(ge.mean()) if ge.size else float("nan"),
               gate_err_p90=float(np.percentile(ge, 90)) if ge.size else float("nan"),
               pass_time_mean=float(np.nanmean(pass_time)) if np.isfinite(pass_time).any() else float("nan"),
               stick_mag=float(np.sqrt(np.sum(mag) / max(np.sum(steps), 1))),
               stick_change=float(np.sqrt(np.sum(chg) / max(np.sum(steps), 1))))
    if pass_speed is not None:
        ok = outcomes == 1
        res.update(pass_speed_mean=float(pass_speed[ok].mean()) if ok.any() else float("nan"),
                   pass_speed_max=float(pass_speed[ok].max()) if ok.any() else float("nan"),
                   max_speed_mean=float(max_speed.mean()), max_speed_max=float(max_speed.max()))
    return res


def evaluate_vectorised(env, policy, n, seed, carry_init=None):
    """policy(carry, s, key) -> (carry, action), vmapped over n environments; carry_init(s) -> carry."""
    keys = jax.random.split(jax.random.PRNGKey(seed), n)
    carry_init = carry_init or (lambda s: jnp.zeros(()))

    @jax.jit
    def run(keys):
        s = jax.vmap(env.reset)(keys)
        c = jax.vmap(carry_init)(s)

        def step(x, k):
            s, c, mag, chg, steps, vmax, vpass = x
            c2, a = jax.vmap(policy)(c, s, jax.random.split(k, n))
            s2, r, d, info = jax.vmap(env.step)(s, a)
            active = ~s.done
            st = jax.vmap(env.action_to_sticks)(a)
            dev = st - jnp.stack([s.domain.hover_thr, jnp.zeros(n), jnp.zeros(n), jnp.zeros(n)], 1)
            dl = st - s.prev_action
            mag = mag + active * jnp.mean(dev ** 2, -1)
            chg = chg + active * jnp.mean(dl ** 2, -1)
            speed = jnp.linalg.norm(s2.body.vel, axis=-1)
            vmax = jnp.maximum(vmax, speed)                                     # the state freezes when done
            vpass = jnp.where(info["passed"] & active, speed, vpass)            # the step a gate is passed
            return (s2, c2, mag, chg, steps + active, vmax, vpass), None
        z = jnp.zeros(n)
        (s, c, mag, chg, steps, vmax, vpass), _ = jax.lax.scan(step, (s, c, z, z, z, z, z),
                                                        jax.random.split(keys[0], env.max_steps))
        return (s.outcome, s.gate_err, s.pass_time, mag, chg, steps, s.gate, vpass, vmax,
                jnp.linalg.norm(s.body.vel, axis=-1))
    o, ge, pt, mag, chg, steps, gates, vpass, vmax, vend = [np.asarray(x) for x in run(keys)]
    return _metrics_from(o, ge, pt, mag, chg, steps, gates, vpass, vmax), dict(
        outcome=o, gate_err=ge, pass_time=pt, pass_speed=vpass, max_speed=vmax, end_speed=vend)


def metrics_from_records(episodes):
    """episodes: list of (recs, meta) from viz.record_episode."""
    o, ge, pt, mag, chg, steps, gates = [], [], [], [], [], [], []
    for recs, meta in episodes:
        o.append(OUTCOMES.index(meta["outcome"]))
        ge.append(meta["gate_err"])
        pt.append(meta["pass_time"])
        st = np.array([r["sticks"] for r in recs])
        hover = float(meta["domain"].hover_thr)
        dev = st - np.array([hover, 0, 0, 0])
        prev = np.vstack([[hover, 0, 0, 0], st[:-1]])
        mag.append(np.sum(np.mean(dev ** 2, -1)))
        chg.append(np.sum(np.mean((st - prev) ** 2, -1)))
        steps.append(len(recs))
        gates.append(recs[-1]["gate"])
    return _metrics_from(np.array(o), np.concatenate(ge), np.array(pt), np.array(mag), np.array(chg),
                         np.array(steps), np.array(gates))
