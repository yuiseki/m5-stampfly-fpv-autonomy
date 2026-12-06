"""Policies that need no training: a random one and a handwritten privileged pilot (a baseline and a sanity
check of the environment; it reads the true state, so it is not a deployable policy)."""
import jax
import jax.numpy as jnp

from . import course as C
from . import vehicle as V


def _stick(x):
    """Inverse of the firmware deadband for a desired post-deadband value in [-1, 1]."""
    x = jnp.clip(x, -1.0, 1.0)
    return jnp.where(jnp.abs(x) < 1e-3, 0.0, jnp.sign(x) * (V.DEADBAND + (1 - V.DEADBAND) * jnp.abs(x)))


def random_policy(env, s, key, std=0.3):
    """Hover sticks plus Gaussian noise (std in action units): what an untrained stochastic policy does."""
    return jnp.clip(env.sticks_to_action(jnp.array([s.domain.hover_thr, 0, 0, 0])) +
                    std * jax.random.normal(key, (4,)), -1, 1)


def scripted_policy(env, s, key=None, speed=1.2):
    crs = s.course
    g = jnp.minimum(s.gate, crs.num - 1)
    gp, gy = crs.pos[g], crs.yaw[g]
    Rg = C.gate_rot(gy)
    n = Rg[:, 0]
    rel = Rg.T @ (s.body.pos - gp)
    # aim at a point on the gate axis ahead of the vehicle (pulls onto the axis, then through the centre)
    look = jnp.clip(-rel[0] * 0.5, 0.3, 1.0)
    aim = gp + n * (rel[0] + look)
    aim = jnp.where(rel[0] > -0.3, gp + n * 0.8, aim)
    e = V.quat_to_euler(s.body.quat)
    yaw = e[2]
    head = jnp.arctan2(aim[1] - s.body.pos[1], aim[0] - s.body.pos[0])
    yaw_rate = jnp.clip(2.5 * V.wrap(head - yaw), -2.0, 2.0)
    c, si = jnp.cos(yaw), jnp.sin(yaw)
    vf = c * s.body.vel[0] + si * s.body.vel[1]
    vr = -si * s.body.vel[0] + c * s.body.vel[1]
    d = aim - s.body.pos
    er = -si * d[0] + c * d[1]
    vr_des = jnp.clip(1.5 * er, -0.8, 0.8)
    pitch = jnp.clip(-0.30 * (speed - vf), -0.35, 0.35)     # nose down (negative) to go forwards
    roll = jnp.clip(0.30 * (vr_des - vr), -0.35, 0.35)
    ez = s.body.pos[2] - gp[2]                                # > 0: below the gate
    a_up = 4.0 * ez + 2.5 * s.body.vel[2]
    thr = s.domain.hover_thr * (1 + a_up / V.G) / (jnp.cos(e[0]) * jnp.cos(e[1]))
    sticks = jnp.array([jnp.clip(thr, 0.0, 1.0), _stick(roll / V.MAX_ANGLE), _stick(pitch / V.MAX_ANGLE),
                        _stick(yaw_rate / V.MAX_YAW_RATE)])
    return env.sticks_to_action(sticks)
