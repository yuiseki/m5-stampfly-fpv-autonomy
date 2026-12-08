"""Student: acts from what the ground PC actually has, the delayed and degraded FPV frames (history of 3, with
their ages) and its own previous sticks. Trained by DAgger from the privileged teacher.

The observation builder is vmappable: it keeps a frame stack in a carry. A new frame enters when frame_info()
reports a newer frame index; it is rendered at the capture pose (and at the exposure start for blur) and
degraded with the training surrogate (render.surrogate). Evaluation can swap in the true pipeline (VGA, JPEG q75)
through StudentRunner in scripts/evaluate.py.
"""
import flax.linen as nn
import jax
import jax.numpy as jnp
from flax import struct

from . import render as Rn


def to_relative(a, hover):
    """An action (throttle stick t as 2t - 1, roll, pitch, yaw) -> the same with the throttle as 2 (t - hover).
    hover broadcasts over leading axes. A relative student sees and outputs this form, so the throttle that
    holds the vehicle up (which varies by 0.2 between domains) is given to it instead of guessed from images."""
    hover = jnp.asarray(hover)[..., None]
    return a.at[..., 0].add(1.0 - 2.0 * hover[..., 0])


def to_absolute(a, hover):
    """Inverse of to_relative()."""
    hover = jnp.asarray(hover)[..., None]
    return a.at[..., 0].add(2.0 * hover[..., 0] - 1.0)


@struct.dataclass
class Carry:
    frames: jnp.ndarray      # (F, h, w, 3) float in [0, 1], newest first
    capture: jnp.ndarray     # (F,) capture times
    last_k: jnp.ndarray


class ObsBuilder:
    def __init__(self, env, ss=2, relative=False):
        cam = env.cfg["camera"]
        self.env = env
        self.relative = relative                # throttle in acts relative to the domain's hover throttle
        self.F = cam["history"]
        self.w, self.h = cam["policy_width"], cam["policy_height"]
        self.ss = ss
        self.xy = Rn.pixel_rays(cam, self.w, self.h, ss)

    def render_surrogate(self, s, fi, key):
        env = self.env
        p1, q1 = env.pose_back(s, fi["back"])
        p0, q0 = env.pose_back(s, fi["back_exposure"])
        a = Rn.render_image(self.xy, self.w, self.h, self.ss, p1, q1, s.domain, s.course, env.boxes, env.room,
                            images=env.wall_images, bg=env.background)
        b = Rn.render_image(self.xy, self.w, self.h, self.ss, p0, q0, s.domain, s.course, env.boxes, env.room,
                            images=env.wall_images, bg=env.background)
        return Rn.surrogate(a, b, s.domain, key)

    def init(self, s):
        return Carry(jnp.zeros((self.F, self.h, self.w, 3)), jnp.full((self.F,), -1.0), jnp.asarray(-1))

    def push(self, c, img, cap, k, new):
        frames = jnp.where(new, jnp.concatenate([img[None], c.frames[:-1]]), c.frames)
        capture = jnp.where(new, jnp.concatenate([cap[None], c.capture[:-1]]), c.capture)
        # the first frame fills the whole stack (no history yet)
        first = new & (c.last_k < 0)
        frames = jnp.where(first, jnp.tile(img[None], (self.F, 1, 1, 1)), frames)
        capture = jnp.where(first, jnp.full((self.F,), cap), capture)
        return Carry(frames, capture, jnp.where(new, k, c.last_k))

    def step(self, c, s, key, image_fn=None):
        """Update the carry with the frame available now; returns (carry, obs dict)."""
        fi = self.env.frame_info(s)
        new = fi["have"] & (fi["k"] != c.last_k)
        img = self.render_surrogate(s, fi, key) if image_fn is None else image_fn(s, fi)
        c = self.push(c, img, fi["capture"], fi["k"], new)
        return c, self.obs(c, s)

    def obs(self, c, s):
        t = s.tick * self.env.ctrl_dt
        ages = jnp.where(c.capture < 0, 1.0, t - c.capture)
        acts = self.env.sticks_to_action(s.act_hist.T).T
        if self.relative:
            acts = to_relative(acts, s.domain.hover_thr)
        return dict(frames=c.frames, ages=ages, acts=acts.reshape(-1))


class StudentNet(nn.Module):
    @nn.compact
    def __call__(self, frames, ages, acts):
        # frames: (..., F, h, w, 3) -> channels-last stack (..., h, w, 3F)
        x = jnp.moveaxis(frames, -4, -2)
        x = x.reshape(x.shape[:-2] + (-1,)) - 0.5
        for ch, k, st in ((32, 5, 2), (64, 3, 2), (64, 3, 2), (64, 3, 1)):
            x = nn.relu(nn.Conv(ch, (k, k), (st, st), padding="SAME")(x))
        x = x.reshape(x.shape[:-3] + (-1,))
        x = nn.relu(nn.Dense(256)(x))
        z = jnp.concatenate([x, ages * 10.0, acts], -1)
        z = nn.relu(nn.Dense(256)(z))
        z = nn.relu(nn.Dense(128)(z))
        return jnp.tanh(nn.Dense(4)(z))
