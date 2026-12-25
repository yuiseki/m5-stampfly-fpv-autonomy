"""Position and velocity of the vehicle relative to the gate: a Kalman filter on the gate's corners and the
vehicle's own telemetry. Nothing here is learned.

State (10): position of the vehicle's centre and velocity in the gate frame (gate_corners.py: u through the gate, v
right, w down), the heading of the take-off frame relative to the gate, the camera's mounting pitch and roll, and the
scale of the vehicle's optical-flow velocity.

The last three are states because they were found to move: registered flight frames put the camera 16 deg below the
body axis on 2026-12-08 and 8 deg on 2026-12-25, and the flow velocity was about 0.7 of the real one.

Prediction uses the measured attitude (a tilted hovering vehicle accelerates by g tan(tilt)), so the filter coasts
when the corners are out of view, which they are close to the gate. A frame is applied at its capture time: the
filter lives at the newest frame's time, and state(t) carries it forward to t through the buffered telemetry.
"""
from collections import deque
from typing import NamedTuple

import numpy as np

from . import gate_corners as GC

G = 9.80665
PU, PV, PW, VU, VV, VW, PSI, MP, MR, K = range(10)


def body_rot(roll, pitch, yaw):
    """Body FRD -> level frame (NED-like, w down)."""
    cr, sr, cp, sp, cy, sy = np.cos(roll), np.sin(roll), np.cos(pitch), np.sin(pitch), np.cos(yaw), np.sin(yaw)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


_AXES = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])     # camera (right, down, forward) -> FRD


def camera_rot(pitch, roll):
    """Camera (x right, y down, z forward) -> body FRD for a camera mounted at these angles (pitch < 0: down)."""
    return body_rot(roll, pitch, 0.0) @ _AXES


class State(NamedTuple):
    p: np.ndarray        # (3,) vehicle centre in the gate frame [m]
    v: np.ndarray        # (3,) [m/s]
    yaw: float           # heading relative to the gate's normal [rad]
    std: np.ndarray      # (10,) of the filter's states
    age: float           # [s] since the last frame that corrected the position


class GateFilter:
    def __init__(self, cfg, gate_height=None, pixel_std=4.0, gate_sigma=4.0):
        cc = cfg["course"]
        self.cam, self.P = cfg["camera"], GC.corner_points(cc)
        self.off = np.asarray(cfg["vehicle"]["camera"]["position"], float)
        t = cc.get("table") or {}
        self.hgate = gate_height if gate_height is not None else (
            t["height"] + cc["gate_inner"] / 2 + cc["gate_border"] if cc.get("gate_stand") == "table" else cc["gate_height"])
        self.pixel_std, self.gate_sigma = pixel_std, gate_sigma
        self.use_velocity = True         # False while the vehicle does not estimate it (in the hand, on the floor)
        self.mount0 = np.array([np.radians(self.cam.get("pitch_deg", 0.0)), 0.0])
        self.reset()

    def reset(self):
        self.x = self.C = self.t = None
        self.restarts = 0
        self.tel = deque(maxlen=200)
        self.starts = []
        self.last_fix = -np.inf
        self.used = 0                # corners used in the last frame
        self.agree = deque(maxlen=20)    # share of the detected corners the filter could use, frame by frame

    @property
    def ready(self):
        return self.x is not None

    @property
    def mount(self):
        return tuple(self.x[[MP, MR]])

    # ---------------------------------------------------------------------------------- inputs
    def telemetry(self, t, att, vel, height):
        """att: roll, pitch, yaw [rad]; vel (3,): velocity in the take-off frame, z down [m/s] (the scale of its
        horizontal part, from optical flow, is estimated); height above the floor [m]. t: when the values were true,
        on the same clock as the frames."""
        self.tel.append((t, np.asarray(att, float), np.asarray(vel, float), float(height)))

    def frame(self, t, uv, use):
        """Corners of the image captured at t: pixels (8, 2) and which of them were detected."""
        use = np.asarray(use, bool)
        self.used = 0
        if len(self.tel) < 2:
            return
        if self.x is None:
            self._start(t, uv, use)
            return
        if t <= self.t:
            return
        self.x, self.C = self._advance(self.x, self.C, self.t, t, correct=True)
        self.t = t
        self._corners(t, uv, use)
        # it can settle on a wrong pose that explains a few of the corners: when most are refused for half a second,
        # forget everything and start again (ready is then False until it has). Not close to the gate: few corners are
        # in view there, and coasting on is better than having no position at all
        if use.sum() >= 4 and self.x[PU] < -0.5:
            self.agree.append(self.used / use.sum())
            if len(self.agree) == self.agree.maxlen and np.mean(self.agree) < 0.4:
                self.restarts += 1
                tel, n = self.tel, self.restarts
                self.reset()
                self.tel, self.restarts = tel, n

    def state(self, t):
        x, C = self._advance(self.x, self.C, self.t, max(t, self.t), correct=False)
        return State(x[:3], x[3:6], float(x[PSI] + self._at(t)[1][2]), np.sqrt(np.diag(C)), t - self.last_fix)

    # ---------------------------------------------------------------------------------- filter
    def _at(self, t):
        """Telemetry interpolated at t (held at the ends)."""
        T = self.tel
        if t >= T[-1][0]:
            return T[-1]
        for i in range(len(T) - 1, 0, -1):
            a, b = T[i - 1], T[i]
            if a[0] <= t:
                f = (t - a[0]) / max(b[0] - a[0], 1e-9)
                d = (b[1] - a[1] + np.pi) % (2 * np.pi) - np.pi
                return t, a[1] + f * d, a[2] + f * (b[2] - a[2]), a[3] + f * (b[3] - a[3])
        return T[0]

    def _advance(self, x, C, t0, t1, correct):
        """Predict from t0 to t1 in steps of at most 20 ms, with the velocity and height corrections if asked."""
        x, C = x.copy(), C.copy()
        n = max(1, int(np.ceil((t1 - t0) / 0.02))) if t1 > t0 else 0
        for i in range(n):
            dt = (t1 - t0) / n
            _, att, vel, h = self._at(t0 + (i + 0.5) * dt)
            R = body_rot(att[0], att[1], att[2] + x[PSI])
            down = max(R[2, 2], 0.3)
            a = -G / down * R[:2, 2]                                    # level flight: the thrust carries the weight
            F = np.eye(10)
            F[PU, VU] = F[PV, VV] = F[PW, VW] = dt
            F[VU, PSI], F[VV, PSI] = -a[1] * dt, a[0] * dt
            x[:3] += x[3:6] * dt
            x[3:5] += a * dt
            q = np.zeros(10)
            q[VU] = q[VV] = 0.6 ** 2 * dt
            q[VW] = 1.0 ** 2 * dt
            q[PSI], q[MP], q[MR], q[K] = 0.004 ** 2 * dt, 0.002 ** 2 * dt, 0.002 ** 2 * dt, 0.05 ** 2 * dt
            C = F @ C @ F.T + np.diag(q)
            if correct:
                c, s = np.cos(x[PSI]), np.sin(x[PSI])
                vt = np.array([c * x[VU] + s * x[VV], -s * x[VU] + c * x[VV]])
                H = np.zeros((4, 10))
                H[0, [VU, VV, PSI, K]] = x[K] * c, x[K] * s, x[K] * vt[1], vt[0]
                H[1, [VU, VV, PSI, K]] = -x[K] * s, x[K] * c, -x[K] * vt[0], vt[1]
                H[2, PW], H[3, VW] = -1.0, 1.0
                r = np.r_[vel[:2] - x[K] * vt, h - (self.hgate - x[PW]), vel[2] - x[VW]]
                # rows come at 50 Hz and their errors last longer than one row, hence the wide noise
                for j, sd in enumerate((0.15, 0.15, 0.08, 0.2)):
                    if j != 2 and not self.use_velocity:
                        continue
                    x, C = self._scalar(x, C, H[j], r[j], sd)
        return x, C

    def _scalar(self, x, C, h, r, sd):
        S = h @ C @ h + sd ** 2
        if r * r > self.gate_sigma ** 2 * S:
            return x, C
        k = C @ h / S
        C = C - np.outer(k, h @ C)
        return x + k * r, 0.5 * (C + C.T)

    def _predict_uv(self, x, att):
        Rb = body_rot(att[0], att[1], att[2] + x[PSI])
        return GC.project(self.P, x[:3] + Rb @ self.off, Rb @ camera_rot(x[MP], x[MR]), self.cam)

    def _corners(self, t, uv, use):
        """Correct with the corners that lie where the filter expects them, linearising twice (iterated EKF)."""
        att = self._at(t)[1]
        x = self.x
        for _ in range(2):
            z, depth = self._predict_uv(x, att)
            J = np.zeros((8, 2, 10))
            for j in (PU, PV, PW, PSI, MP, MR):
                d = x.copy()
                d[j] += 1e-5
                J[:, :, j] = (self._predict_uv(d, att)[0] - z) / 1e-5
            r = uv - z + J @ (x - self.x)                                # residual against the prior
            ok = use & (depth > 0.03) & np.isfinite(r).all(1)
            for i in np.flatnonzero(ok):
                S = J[i] @ self.C @ J[i].T + np.eye(2) * self.pixel_std ** 2
                ok[i] = r[i] @ np.linalg.solve(S, r[i]) < self.gate_sigma ** 2
            if ok.sum() < 2:                                             # one corner alone can be anything
                return
            H, res = J[ok].reshape(-1, 10), r[ok].reshape(-1)
            Kg = np.linalg.solve(H @ self.C @ H.T + np.eye(len(res)) * self.pixel_std ** 2, H @ self.C).T
            x = self.x + Kg @ res
        L = np.eye(10) - Kg @ H
        self.x, self.C = x, L @ self.C @ L.T + self.pixel_std ** 2 * Kg @ Kg.T
        self.used, self.last_fix = int(ok.sum()), t

    def _start(self, t, uv, use):
        """Start when several frames in a row give agreeing positions from four or more corners."""
        _, att, _, h = self._at(t)
        rot = lambda y: body_rot(att[0], att[1], y) @ camera_rot(*self.mount0)      # noqa: E731
        r = GC.robust_pose(uv, use, self.P, rot, self.cam, yaw0=0.0, tol=10.0, min_corners=4)
        if r is None or not (-4.0 < r[0][0] < -0.2) or abs(r[1]) > 1.0:
            self.starts = []
            return
        p, y, _, _ = r
        p = p - body_rot(att[0], att[1], y) @ self.off
        self.starts.append(np.r_[p, y - att[2]])
        s = np.array(self.starts[-8:])
        if len(s) < 8 or np.ptp(s[:, :3], 0).max() > 0.35:
            return
        m = np.median(s, 0)
        x = np.zeros(10)
        x[:3], x[PSI], x[[MP, MR]], x[K] = m[:3], m[3], self.mount0, 0.8
        x[PW] = self.hgate - h                                           # the mounting pitch is not known yet
        sd = np.array([0.1, 0.12, 0.1, 0.3, 0.3, 0.3, 0.12, np.radians(10), np.radians(2), 0.25])
        self.x, self.C, self.t, self.last_fix = x, np.diag(sd ** 2), t, t
