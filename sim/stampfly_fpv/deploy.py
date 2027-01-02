"""The student as it runs on the ground PC: FPV frames in, Angle-mode sticks out. No simulator state.

This is the one piece shared by the closed loop on SILS (scripts/sils_closed_loop.py) and the real vehicle
(host/tools/fly_policy.py). It keeps what the training observation holds (student.py ObsBuilder.obs): the last
`camera.history` frames at policy resolution with their capture times, and the last `action.history` sticks.

    pilot = StudentPilot("checkpoints/student/student.pkl")
    pilot.reset(hover_throttle)              # sticks history starts at the hover sticks, as in training
    pilot.on_frame(policy_image(bgr), t_capture)     # every frame that arrives, newest capture wins
    sticks = pilot.act(t_now)                # throttle [0, 1], roll, pitch, yaw [-1, 1], as the firmware reads them
"""
import pickle

import cv2
import jax
import numpy as np

from . import config as config_mod
from .student import StudentNet


def policy_image(bgr, size):
    """A decoded camera frame (uint8 BGR, any resolution with the VGA aspect) -> the policy input: RGB float in
    [0, 1] at size (width, height), area-averaged as in render.true_pipeline."""
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return cv2.resize(rgb, tuple(size), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0


# (soft, hard, brake) for pitch_floor(). On SILS (16 episodes, speed-limited student) the vehicle's 2 m/s guard ended
# stick mode in 10 episodes without a limit, in 4 with (1.3, 1.7, 0.3) and in 1 with these (docs/sim/sils.md).
SPEED_LIMIT = (1.1, 1.6, 0.5)


def pitch_floor(est_speed, soft, hard, brake):
    """The lowest pitch stick the pilot may send at this estimated ground speed [m/s]. Pitch -1 is full forward.
    Below `soft` the policy is free (-1); from `soft` to `hard` the floor rises linearly to `brake` (a nose-up
    stick), so the vehicle is slowed before its own speed guard (2 m/s) ends stick mode. Assumes the vehicle flies
    nose first, as the student does towards a gate."""
    g = min(max((est_speed - soft) / (hard - soft), 0.0), 1.0)
    return -1.0 + g * (1.0 + brake)


class StudentPilot:
    def __init__(self, checkpoint, cfg=None):
        cfg = cfg or config_mod.load()
        cam = cfg["camera"]
        self.size = (int(cam["policy_width"]), int(cam["policy_height"]))
        self.F = int(cam["history"])
        self.H = int(cfg["action"]["history"])
        ck = pickle.load(open(checkpoint, "rb"))
        params = ck["params"]
        self.relative = bool(ck.get("throttle_relative", False))   # see student.to_relative
        net = StudentNet()
        self._apply = jax.jit(lambda fr, ag, ac: net.apply(params, fr, ag, ac))
        self.reset(0.5)
        self._apply(self.frames, np.ones(self.F, np.float32), self._acts())  # compile now, not at the first act()

    def reset(self, hover_throttle):
        self.hover = float(hover_throttle)
        w, h = self.size
        self.frames = np.zeros((self.F, h, w, 3), np.float32)   # newest first
        self.capture = np.full(self.F, -1.0)
        self.have = False
        self.act_hist = np.tile(np.array([hover_throttle, 0.0, 0.0, 0.0], np.float32), (self.H, 1))  # newest first

    def on_frame(self, img, t_capture):
        """img: policy_image() of an arrived frame. Frames captured before the newest one held are dropped."""
        if self.have and t_capture <= self.capture[0]:
            return False
        if not self.have:                       # the first frame fills the whole stack (no history yet)
            self.frames[:] = img
            self.capture[:] = t_capture
            self.have = True
        else:
            self.frames = np.concatenate([img[None], self.frames[:-1]])
            self.capture = np.concatenate([[t_capture], self.capture[:-1]])
        return True

    def _acts(self):
        a = self.act_hist.copy()
        a[:, 0] = a[:, 0] * 2.0 - 1.0           # env.sticks_to_action
        if self.relative:
            a[:, 0] -= 2.0 * self.hover - 1.0   # student.to_relative
        return a.reshape(-1)

    def ages(self, t_now):
        return np.where(self.capture < 0, 1.0, t_now - self.capture).astype(np.float32)

    def act(self, t_now, pitch_floor=None):
        """pitch_floor: see pitch_floor(). The stick history keeps what was sent, not what the net asked for."""
        a = np.asarray(self._apply(self.frames, self.ages(t_now), self._acts()), np.float32).copy()
        if self.relative:
            a[0] += 2.0 * self.hover - 1.0      # student.to_absolute
        a = np.clip(a, -1.0, 1.0)
        sticks = np.array([(a[0] + 1.0) * 0.5, a[1], a[2], a[3]], np.float32)   # env.action_to_sticks
        if pitch_floor is not None:
            sticks[2] = max(sticks[2], pitch_floor)
        self.act_hist = np.concatenate([sticks[None], self.act_hist[:-1]])
        return sticks


def height_throttle(hover, w, vw, up, kz, kvz, limit=5.0):
    """The throttle that brings the vehicle to the height of the opening's centre: w [m] below it, sinking with vw [m/s], up
    the cosine of its tilt. A policy is only right where it has been: 4 cm below the centre and sinking at 0.5 m/s the
    learned ones asked for less throttle the lower they were (flights of 2026-12-27)."""
    a = np.clip(kz * w + kvz * vw, -limit, limit)
    return float(np.clip(hover * (1.0 + a / 9.81) / max(up, 0.7), 0.0, 1.0))


def height_stick(w, vw, kz, kvz):
    """The climb-rate stick (0..1, 0.5 = level) that brings the vehicle to the height of the opening's centre: w [m] below
    it, sinking with vw [m/s]. The vehicle's own loop holds the rate."""
    return float(np.clip(0.5 + (kz * w + kvz * vw) / (2 * 0.5), 0.0, 1.0))


def climb_rate(stick):
    """[m/s] of a guiding policy's first stick (vehicle.climb_step)."""
    return (min(1.0, max(0.0, float(stick))) * 2.0 - 1.0) * 0.5


class StatePilot:
    """A state policy (train_teacher.py --state-policy) on the ground computer: the estimated state in, sticks out.
    The network is two small layers, so it runs in numpy."""

    tell, blind = {}, 0.0        # what else the policy was told in training; [s] since the last position from the camera
    aside = 0.0                  # [m] pass this much to the right of the opening's centre, seen in the way of flight
    above = 0.0                  # [m] fly this much above the opening's centre: a heavy vehicle that has sunk does not come up again

    def __init__(self, checkpoint, gate_height, history=4, height_gains=None, mirror=False):
        """height_gains (kz, kvz): the first stick comes from height_throttle() [1/s2, 1/s], or for a guiding policy from
        height_stick() [1/s, 1], instead of from the policy."""
        self.height_gains = height_gains
        self.mirror = mirror                     # fly it left for right: a loop learned round the left side goes round the right
        self.lift = 0.0                          # [m] with height_gains: this much above the opening's centre
        d = pickle.load(open(checkpoint, "rb"))
        if not d.get("state_policy"):
            raise ValueError(f"{checkpoint} is not a state policy: it was trained on what only the simulator knows")
        p = d["params"]["params"]
        self.layers = [(np.asarray(p[f"Dense_{i}"]["kernel"]), np.asarray(p[f"Dense_{i}"]["bias"])) for i in range(3)]
        self.mean, self.std = np.asarray(d["norm"].mean), np.sqrt(np.asarray(d["norm"].var) + 1e-8)
        self.guide = bool(d.get("guide"))        # its first stick is a climb rate (GUIDE frames), 0.5 = level
        self.tell = dict(d.get("tell") or {})    # what else it was told in training: hover (its hover throttle), blind
        self.blind = 0.0                         # [s] since the last position from the camera (the caller keeps it)
        self.gate_z, self.H = -gate_height, history
        self.reset(0.5)

    def reset(self, hover_throttle):
        from .env import Env
        hover_throttle = 0.5 if self.guide else hover_throttle
        self.hover = float(hover_throttle)
        self.shift = float(hover_throttle) - Env.STATE_HOVER          # the policy's throttle is around STATE_HOVER
        self.act_hist = np.tile([float(hover_throttle), 0.0, 0.0, 0.0], (self.H, 1))

    def observe(self, p, v, R, omega):
        """p, v (3,) and R (body -> gate) in the gate frame, omega (3,) body rates [rad/s]: as Env.assemble_state_obs."""
        a = self.act_hist.copy()
        a[:, 0] = (a[:, 0] - self.shift) * 2.0 - 1.0
        known = [self.hover - 0.55 if self.tell.get("hover") else 0.05, 0.15,
                 min(self.blind, 2.0) * 0.5 if self.tell.get("blind") else 0.0, -0.1]
        return np.concatenate([p, v, R[:, :2].reshape(-1), np.asarray(omega) * 0.2, [0.0, 0.0, 0.0, 0.0, 1.0, 1.0],
                               [self.gate_z + p[2]], a.reshape(-1), known])

    def act(self, p, v, R, omega):
        """The stick history is the policy's own, that is mirrored with it."""
        if self.aside:
            p = np.asarray(p) - [0.0, self.aside * np.clip((0.7 - abs(p[0])) / 0.3, 0.0, 1.0), 0.0]     # all of it from 0.4 m on
        if self.above:
            p = np.asarray(p) + [0.0, 0.0, self.above]
        if self.mirror:
            m = np.array([1.0, -1.0, 1.0])
            p, v, R, omega = np.asarray(p) * m, np.asarray(v) * m, np.asarray(R) * np.outer(m, m), np.asarray(omega) * -m
        x = np.clip((self.observe(p, v, R, omega) - self.mean) / self.std, -10, 10)
        for i, (k, b) in enumerate(self.layers):
            x = x @ k + b
            if i < 2:
                x = np.tanh(x)
        a = np.clip(x, -1.0, 1.0)
        s = np.array([np.clip((a[0] + 1.0) * 0.5 + self.shift, 0.0, 1.0), a[1], a[2], a[3]])
        if self.height_gains:
            s[0] = height_stick(p[2] + self.lift, v[2], *self.height_gains) if self.guide else \
                height_throttle(self.hover, p[2] + self.lift, v[2], R[2, 2], *self.height_gains)
        self.act_hist = np.concatenate([s[None], self.act_hist[:-1]])
        return s * np.array([1.0, -1.0, 1.0, -1.0]) if self.mirror else s
