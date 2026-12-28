"""Position and velocity of the vehicle relative to the gate: a Kalman filter on the gate's corners and the
vehicle's own telemetry. Nothing here is learned.

State (12): position of the vehicle's centre and velocity in the gate frame (gate_corners.py: u through the gate, v
right, w down), the heading of the take-off frame relative to the gate, the camera's mounting pitch and roll, the
scale of the vehicle's optical-flow velocity, and that velocity's slow error (2).

The last three are states because they were found to move: registered flight frames put the camera 16 deg below the
body axis on 2026-12-08 and 8 deg on 2026-12-25, and the flow velocity was about 0.7 of the real one.

Prediction uses the measured attitude (a tilted hovering vehicle accelerates by g tan(tilt)), so the filter coasts
when the corners are out of view, which they are close to the gate. A frame is applied at its capture time: the
filter lives at the newest frame's time, and state(t) carries it forward to t through the buffered telemetry.
"""
from collections import deque
from typing import NamedTuple

import cv2
import numpy as np

from . import gate_corners as GC

G = 9.80665
PU, PV, PW, VU, VV, VW, PSI, MP, MR, K, BX, BY = range(12)
N = 12


def body_rot(roll, pitch, yaw):
    """Body FRD -> level frame (NED-like, w down)."""
    cr, sr, cp, sp, cy, sy = np.cos(roll), np.sin(roll), np.cos(pitch), np.sin(pitch), np.cos(yaw), np.sin(yaw)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def _wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


_AXES = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])     # camera (right, down, forward) -> FRD


def camera_rot(pitch, roll):
    """Camera (x right, y down, z forward) -> body FRD for a camera mounted at these angles (pitch < 0: down)."""
    return body_rot(roll, pitch, 0.0) @ _AXES


class State(NamedTuple):
    p: np.ndarray        # (3,) vehicle centre in the gate frame [m]
    v: np.ndarray        # (3,) [m/s]
    yaw: float           # heading relative to the gate's normal [rad]
    std: np.ndarray      # (12,) of the filter's states
    age: float           # [s] since the last frame that corrected the position


STEP = 0.07                  # [m] a range to the floor that changes by this much within STEP_WINDOW s: the floor changed
STEP_WINDOW, STEP_OVER, CLIMB_WRONG = 0.10, 0.08, 0.6     # [s] ... the change takes, the vehicle's climb rate is wrong for
SAME = 0.20                  # [m] near the gate's stand: a range that fits neither the floor nor its top this well is an edge
SAME_STEADY = 0.08           # [m] ... for a vehicle whose climb rate can be believed over edges
KNOWN = 0.08                 # [m] ... and a step that ends this near to a height known there ends on it
EDGE = 8.0                   # [px] nearer than this to the picture's edge a corner is as often a bar that the edge cuts off
NEW, NEW_TIME = 3.0, 0.3     # so many times the usual pixel error for so long [s] after such a spell: the first image may be wrong
REFUSED = 5                   # after so many images of which it could use next to nothing it doubts itself
AGAIN, AGAIN_N, AGAIN_SHARE, SHARE = 0.4, 3, 0.6, 0.35      # after this long [s] without a corner believe only an image of which so many, and this share, fit
EDGE_ON = 0.22                # and none at all while the gate is seen this much from the side (distance to its plane over distance beside it):
                             # three corners "found" there after 3 s without any put the vehicle 0.8 m wrong
MARGIN = 40.0                # [px] a corner expected farther than this outside the 640x480 picture is not looked for
BLIND, DRIFT = 0.6, 0.15     # after so many seconds without a corner the position is worse by this much [m/sqrt(s)]: 0.7 m in the 8.4 s
                             # of a real flight that turned right round with the gate out of sight (2026-12-27 18:52)
FLOW_SD, FLOW_TAU = 0.10, 3.0  # [m/s], [s] the slow error of the flow velocity: seen while the gate is in view, it is taken off after
MOUNT, MOUNT_SD = np.radians([-12.0, 0.0]), np.radians([6.0, 3.0])     # the camera's pitch and roll in the body, as six flights had them:
                             # -8 to -18 deg and -4 to +2 deg
ON_TOP, OFF_TOP = 0.075, 0.05   # [m], [s] the range says "over the stand's top" from this far above the middle between it and what lies in front, and
                             # its end after so long without: over the stool the real one gave nothing for one reading now and then
EDGE_SD, EDGE_DOUBT = 0.04, 0.30     # [m] how well such an edge tells where the vehicle is, and how wrong the filter may be there, whatever it thinks:
                             # in the last 0.4 m, where hardly a corner fits, it got 0.24 m ahead of the vehicle (flight 8 of 2026-12-28)
BEHIND, WAIT = 0.03, 0.6     # [s] telemetry older than this is late: until it comes the vehicle is where its orders take it. A picture waits for the
                             # telemetry of its time, but no longer than WAIT
OBEYS, TILTS = 0.03, 0.07    # [s] an order takes this long to work, and the attitude follows it with this time constant
REAR_FROM = 0.35       # [m] behind the gate its corners can be in view again


class GateFilter:
    def __init__(self, cfg, gate_height=None, pixel_std=4.0, gate_sigma=4.0, rear=True):
        cc = cfg["course"]
        self.cam, self.P = cfg["camera"], GC.corner_points(cc)
        # from behind the gate looks as from in front, so the network names its corners as seen from there; which side the vehicle is on
        # only the filter knows
        self.P_rear = self.P * np.array([-1.0, -1.0, 1.0])
        self.rear = rear
        self.off = np.asarray(cfg["vehicle"]["camera"]["position"], float)
        t = cc.get("table") or {}
        self.hgate = gate_height if gate_height is not None else (
            t["height"] + cc["gate_inner"] / 2 + cc["gate_border"] if cc.get("gate_stand") == "table" else cc["gate_height"])
        self.pixel_std, self.gate_sigma = pixel_std, gate_sigma
        # over a table that carries the gate the vehicle's downward sensor measures the table, and its height and
        # climb rate go wrong with it: within this distance of the gate's plane [m] the climb rate is not used, and the
        # range is either to the floor or to the table's top, whichever agrees with the height so far
        self.stand, self.top = None, float(t.get("height", 0.0))
        # what may lie under the vehicle near the gate: the floor, the stand's top, and what the stand itself stands on (a treadmill)
        self.known = (0.0, self.top) + ((float(t["stands_on"]),) if t.get("stands_on") else ())
        if cc.get("gate_stand") == "table":
            self.stand = tuple(t[k] + 0.12 if "shape" in t else t["top"] / 2 + 0.12 for k in ("front", "back", "side"))
        # its opening's lower edge, over which it flies too: 7 cm above the stool
        self.known += (self.hgate - cc["gate_inner"] / 2,) if self.stand is not None else ()
        # the vehicle tells a floor that changes from a movement of its own (firmware/app/floor_step.hpp from 2026-12-28 on): its climb
        # rate holds everywhere, so a range has to fit what the filter knows much better before it counts
        self.steady_climb = bool((cfg.get("estimator") or {}).get("steady_climb", False))
        self.same = SAME_STEADY if self.steady_climb else SAME
        self.edges = (t["front"], t["back"], t["side"]) if self.stand is not None and "shape" in t and self.steady_climb else None
        self.go_on = False               # when lost: False: know nothing until it has started again; True (laps, already past the gate once):
                                         # keep the position, but hold it for so uncertain that the next images decide
        self.use_velocity = True         # False while the vehicle does not estimate it (in the hand, on the floor)
        self.reset()

    def over_stand(self, u, more=0.0, v=0.0):
        """Is the vehicle, u [m] behind the gate's plane and v to its right, over the gate's stand (or within `more`)?"""
        return self.stand is not None and -self.stand[0] - more < u < self.stand[1] + more and abs(v) < self.stand[2] + more

    def reset(self):
        self.x = self.C = self.t = None
        self.restarts = self.moved = self.doubts = 0
        self.tel = deque(maxlen=200)
        self.ranges = deque(maxlen=20)   # (t, range to the floor straight down, height, climbed) of the last telemetry rows
        self.climbed = 0.0           # [m] since the start by its climb rate, where that is believed over edges
        self.floor = 0.0             # [m] height of what is under the vehicle above the floor it started from
        self.beyond = None           # which side of the stand it left last: 1 behind, -1 in front, None: neither yet, or long ago
        self.edge_t = -np.inf        # when an edge last told the position
        self.top_since = self.top_last = None    # over the stand's top by the range: from when to when
        self.stepped = -np.inf       # when the floor last changed its height
        self.waiting = []                # pictures newer than the newest telemetry
        self.orders = deque(maxlen=150)  # (t, roll, pitch [rad], yaw rate [rad/s]) as sent
        self.starts = []
        self.elsewhere = 0           # images in a row that disagree with the filter
        self.last_fix = self.found_again = -np.inf
        self.refused = 0             # images in a row with four corners or more of which it could use less than half
        self.used = 0                # corners used in the last frame
        self.agree = deque(maxlen=20)    # share of the detected corners the filter could use, frame by frame

    @property
    def ready(self):
        return self.x is not None

    @property
    def mount(self):
        return tuple(self.x[[MP, MR]])

    # ---------------------------------------------------------------------------------- inputs
    def telemetry(self, t, att, vel, height, tof=None):
        """att: roll, pitch, yaw [rad]; vel (3,): velocity in the take-off frame, z down [m/s] (the scale of its
        horizontal part, from optical flow, is estimated); height above the floor [m]. t: when the values were true,
        on the same clock as the frames. tof: the downward sensor's range [m]. With it the height is the range and what
        lies under the vehicle: a sudden change of the range is a step of the floor (a treadmill, a mattress), which the
        vehicle's own height and climb rate take for a movement."""
        trust_h, trust_climb, down = True, True, None
        own_height = height
        if tof is not None:
            down = float(tof) * np.cos(att[0]) * np.cos(att[1])
            if self.steady_climb and self.tel:                        # its own movement is no step of the floor
                self.climbed -= float(vel[2]) * min(t - self.tel[-1][0], 0.1)
            before = [q for q in self.ranges if t - STEP_WINDOW - 1e-6 <= q[0]]
            if tof <= 0.0:
                trust_h = False                                       # no reading
            elif t < self.stepped + STEP_OVER:
                trust_h = False                                       # crossing the edge
            else:
                # its own height as the filter has it: the last ranges before an edge may be of the edge
                own = None if self.x is None or not self.steady_climb or not self.ranges else self.hgate - self.state(t).p[2]
                # no range for a while, and now one that does not fit: the floor changed meanwhile
                gap = own is not None and not before and abs(down + self.floor - own) > STEP
                if self.ranges and (self.ranges[-1][0] < self.stepped or gap):    # across it: the height has not jumped
                    # never below the floor it started from: off the stool in two steps once made a floor 43 cm deep, and the
                    # vehicle, too low by that much as it thought, climbed to 1.1 m behind the gate
                    was = self.ranges[-1][2] if own is None else own
                    self.floor = max(was - down, 0.0)
                    if self.x is not None and self.over_stand(self.x[PU], 0.15, self.x[PV]):       # known heights here
                        self.floor = min((*self.known, self.floor), key=lambda f: abs(f - self.floor) + KNOWN * (f not in self.known))
                    before = []
                if before and abs(down - before[0][1] - (self.climbed - before[0][3])) > STEP and self.x is not None:
                    self.stepped, trust_h = t, False
                    while len(self.ranges) > 1 and self.ranges[-1][0] > before[0][0]:         # rows of the edge itself
                        self.ranges.pop()
                else:
                    self.ranges.append((t, down, down + self.floor, self.climbed))
            height = down + self.floor
            trust_climb = self.steady_climb or t > self.stepped + CLIMB_WRONG
        self.tel.append((t, np.asarray(att, float), np.asarray(vel, float), float(height), trust_h, trust_climb,
                         down if tof is not None and tof > 0.0 else None, self.floor))
        while self.waiting and (self.waiting[0][0] <= t + BEHIND):
            self._frame(*self.waiting.pop(0))
        if tof is not None and self.edges and self.x is not None:
            self._edge(t, float(own_height) - down if tof > 0.0 else None)

    def _edge(self, t, under):
        """The stand's edges pass below: the vehicle is there, whatever the filter thinks. `under`: height of what lies below, by the vehicle's own
        height, or None without a range. Its top is far above anything else on the way through the gate."""
        if self.x[PU] < -0.6:
            self.beyond = None                                               # round, and in front of it again
        on = under is not None and self.top - 0.25 + ON_TOP < under < self.top + 0.12
        if on:
            if self.top_since is None:
                self.top_since = t
                self._at_edge(t, t, entering=True)
            self.top_last = t
        elif self.top_since is not None and t - self.top_last > OFF_TOP:
            if self.top_last - self.top_since > 0.1:
                self._at_edge(t, self.top_last, entering=False)
            self.top_since = None

    def _at_edge(self, now, t, entering):
        now = max(now, self.t)                                               # pictures newer than this range have been used already
        s = self.state(now)
        front, back, side = self.edges
        way = 1 if s.v[0] > 0 else -1
        if abs(s.v[0]) < 0.1 or abs(s.p[1]) > side + 0.1 or not -front - 0.35 < s.p[0] < back + 0.45:
            return
        if entering and (self.beyond == way or now - self.edge_t < 0.3):     # just off it that way: a false range, not the stand
            return
        self.beyond, self.edge_t = None if entering else way, now
        round_ = np.sqrt(max(1.0 - (s.p[1] / side) ** 2, 0.25))              # a round one is shorter beside its middle
        edge = -front if entering == (s.v[0] > 0) else back
        H = np.zeros(N)
        H[PU], H[VU] = 1.0, max(now - self.t, 0.0)
        r = edge * round_ + s.v[0] * (now - t) - s.p[0]
        self.C[PU, PU] += EDGE_DOUBT ** 2
        self.x, self.C = self._scalar(self.x, self.C, H, r, EDGE_SD)

    def order(self, t, roll, pitch, yaw_rate):
        """What the vehicle was told at t: attitude [rad] and yaw rate [rad/s]."""
        self.orders.append((t, roll, pitch, yaw_rate))

    def frame(self, t, uv, use):
        """Corners of the image captured at t: pixels (8, 2) and which of them were detected."""
        self.waiting.append((t, uv, use))
        while self.waiting and (not self.tel or not self.orders or self.waiting[0][0] <= self.tel[-1][0] + BEHIND
                                or self.waiting[0][0] < t - WAIT):
            self._frame(*self.waiting.pop(0))

    def _frame(self, t, uv, use):
        uv = np.asarray(uv, float)
        use = np.asarray(use, bool) & (uv > EDGE).all(1) & (uv < np.array([639.0, 479.0]) - EDGE).all(1)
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
        if self.x[PU] > 0 and not (self.rear and self.x[PU] > REAR_FROM):    # in the opening there is nothing to see
            return
        self._corners(t, uv, use)
        if self.used >= 4 and np.isfinite(self.stepped):       # the height of a step is only roughly known: the corners tell
            self.floor += 0.05 * (self.hgate - self.x[PW] - self.ranges[-1][1] - self.floor) if self.tel[-1][4] else 0.0
        self._check(t, uv, use)

    def attitude(self, t):
        """Roll, pitch, yaw at t, as measured or, while the telemetry is late, as ordered."""
        return self._at(t)[1]

    def state(self, t):
        x, C = self._advance(self.x, self.C, self.t, max(t, self.t), correct=False)
        return State(x[:3], x[3:6], float(x[PSI] + self._at(t)[1][2]), np.sqrt(np.diag(C)), t - self.last_fix)

    # ---------------------------------------------------------------------------------- filter
    def _at(self, t):
        """Telemetry interpolated at t (held at the ends)."""
        T = self.tel
        if t > T[-1][0] + BEHIND and self.orders:                       # not heard of yet: as ordered since the last that was
            t0, att, *rest = T[-1]
            r, p, y = att
            at = t0
            while at < t - 1e-6:
                dt = min(0.02, t - at)
                o = next((q for q in reversed(self.orders) if q[0] + OBEYS <= at + dt + 1e-9), None)
                if o is not None:
                    f = 1.0 - np.exp(-dt / TILTS)
                    r, p, y = r + f * (o[1] - r), p + f * (o[2] - p), y + dt * o[3]
                at += dt
            return (t, np.array([r, p, y]), *rest)
        if t >= T[-1][0]:
            return T[-1]
        for i in range(len(T) - 1, 0, -1):
            a, b = T[i - 1], T[i]
            if a[0] <= t:
                f = (t - a[0]) / max(b[0] - a[0], 1e-9)
                d = (b[1] - a[1] + np.pi) % (2 * np.pi) - np.pi
                return t, a[1] + f * d, a[2] + f * (b[2] - a[2]), a[3] + f * (b[3] - a[3]), a[4] and b[4], a[5] and b[5], b[6], b[7]
        return T[0]

    def _advance(self, x, C, t0, t1, correct):
        """Predict from t0 to t1 in steps of at most 20 ms, with the velocity and height corrections if asked."""
        x, C = x.copy(), C.copy()
        n = max(1, int(np.ceil((t1 - t0) / 0.02))) if t1 > t0 else 0
        for i in range(n):
            dt = (t1 - t0) / n
            _, att, vel, h, trust_h, trust_climb, down_range, floor = self._at(t0 + (i + 0.5) * dt)
            R = body_rot(att[0], att[1], att[2] + x[PSI])
            down = max(R[2, 2], 0.3)
            a = -G / down * R[:2, 2]                                    # level flight: the thrust carries the weight
            F = np.eye(N)
            F[PU, VU] = F[PV, VV] = F[PW, VW] = dt
            F[VU, PSI], F[VV, PSI] = -a[1] * dt, a[0] * dt
            x[:3] += x[3:6] * dt
            x[3:5] += a * dt
            q = np.zeros(N)
            q[VU] = q[VV] = 0.6 ** 2 * dt
            q[VW] = 1.0 ** 2 * dt
            if t0 + i * dt > self.last_fix + BLIND:              # the errors of the optical flow do not average out
                q[PU] = q[PV] = DRIFT ** 2 * dt
            q[PSI], q[MP], q[MR], q[K] = 0.004 ** 2 * dt, 0.002 ** 2 * dt, 0.002 ** 2 * dt, 0.05 ** 2 * dt
            keep = np.exp(-dt / FLOW_TAU)
            F[BX, BX] = F[BY, BY] = keep
            x[[BX, BY]] *= keep
            q[BX] = q[BY] = FLOW_SD ** 2 * (1 - keep ** 2)
            C = F @ C @ F.T + np.diag(q)
            if correct and not (self.orders and t0 + (i + 0.5) * dt > self.tel[-1][0] + BEHIND):         # nothing was measured then
                c, s = np.cos(x[PSI]), np.sin(x[PSI])
                vt = np.array([c * x[VU] + s * x[VV], -s * x[VU] + c * x[VV]])
                H = np.zeros((4, N))
                H[0, [VU, VV, PSI, K]] = x[K] * c, x[K] * s, x[K] * vt[1], vt[0]
                H[1, [VU, VV, PSI, K]] = -x[K] * s, x[K] * c, -x[K] * vt[0], vt[1]
                H[0, BX] = H[1, BY] = 1.0
                H[2, PW], H[3, VW] = -1.0, 1.0
                near = self.over_stand(x[PU], v=x[PV])
                if near and down_range is not None:
                    own = self.hgate - x[PW]
                    # floor: what it found on the way, as it was then, is none of these (a treadmill's motor hood, 15 cm higher than its belt)
                    h = min((down_range + f for f in (*self.known, floor)), key=lambda z: abs(z - own))
                    trust_h = trust_h and abs(h - own) < self.same                # trust_h: not on the edge itself
                r = np.r_[vel[:2] - x[K] * vt - x[[BX, BY]], h - (self.hgate - x[PW]), vel[2] - x[VW]]
                # rows come at 50 Hz and their errors last longer than one row, hence the wide noise
                for j, sd in enumerate((0.15, 0.15, 0.08, 0.2)):
                    if j != 2 and not self.use_velocity or near and (j == 3 and not self.steady_climb or j == 2 and down_range is None):
                        continue
                    if j == 2 and not trust_h or j == 3 and not trust_climb:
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
        return GC.project(self.P if x[PU] <= 0 else self.P_rear, x[:3] + Rb @ self.off, Rb @ camera_rot(x[MP], x[MR]), self.cam)

    def _corners(self, t, uv, use):
        """Correct with the corners that lie where the filter expects them, linearising twice (iterated EKF)."""
        att = self._at(t)[1]
        x = self.x
        if t - self.last_fix > AGAIN:
            self.found_again = t
        px = self.pixel_std * (NEW if t < self.found_again + NEW_TIME else 1.0)
        for _ in range(2):
            z, depth = self._predict_uv(x, att)
            J = np.zeros((8, 2, N))
            for j in (PU, PV, PW, PSI, MP, MR):
                d = x.copy()
                d[j] += 1e-5
                J[:, :, j] = (self._predict_uv(d, att)[0] - z) / 1e-5
            r = uv - z + J @ (x - self.x)                                # residual against the prior
            # only corners that should be in the picture: near the gate they are not, and what is found then lies behind it
            seen = ((z > -MARGIN) & (z < np.array([640.0, 480.0]) + MARGIN)).all(1)
            ok = use & seen & (depth > 0.03) & np.isfinite(r).all(1)
            for i in np.flatnonzero(ok):
                S = J[i] @ self.C @ J[i].T + np.eye(2) * px ** 2
                ok[i] = r[i] @ np.linalg.solve(S, r[i]) < self.gate_sigma ** 2
            if t - self.last_fix > AGAIN and abs(self.x[PU]) < EDGE_ON * abs(self.x[PV]):
                return
            if ok.sum() < 2:                                             # one corner alone can be anything
                return
            # two of the four things it takes for corners fit by chance, and after a second without any the position jumped by 0.4 m
            if t - self.last_fix > AGAIN and (ok.sum() < AGAIN_N or ok.sum() < AGAIN_SHARE * use.sum()) or ok.sum() < SHARE * use.sum():
                return
            H, res = J[ok].reshape(-1, N), r[ok].reshape(-1)
            Kg = np.linalg.solve(H @ self.C @ H.T + np.eye(len(res)) * px ** 2, H @ self.C).T
            x = self.x + Kg @ res
        L = np.eye(N) - Kg @ H
        self.x, self.C = x, L @ self.C @ L.T + px ** 2 * Kg @ Kg.T
        self.used, self.last_fix = int(ok.sum()), t

    def _alone(self, t, uv, use, min_corners=5):
        """Position, heading offset and mounting angles from one image alone, whatever the heading. The pose of the flat gate
        (two candidates, IPPE) is only where the search begins: left free, a few pixels of error tilt it by 20 deg, and good
        images of the author's flights were thrown away for a camera that seemed to look 35 deg down. The vehicle knows its
        roll and pitch, and the camera's mounting angles lie in a known range (MOUNT, MOUNT_SD), so the position, the heading and
        the two angles are fitted with that. Corners that do not fit are dropped one by one; their number comes last. None if
        fewer than min_corners agree."""
        att = self._at(t)[1]
        idx = np.flatnonzero(use & (uv[:, 0] > 2) & (uv[:, 0] < 637) & (uv[:, 1] > 2) & (uv[:, 1] < 477))
        flat = np.c_[self.P[:, 1], -self.P[:, 2], np.zeros(8)]              # the front face: right, up
        F = np.array([[0.0, 0.0, -1.0], [1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])   # its axes in the gate frame
        uv = np.asarray(uv, float)
        n = GC._rays(uv, self.cam)[:, :2]
        prior, w = np.r_[0.0, 0.0, 0.0, 0.0, MOUNT], np.r_[0.0, 0.0, 0.0, 0.0, 1 / MOUNT_SD]

        tilt, sd = body_rot(att[0], att[1], 0.0), self.pixel_std
        off = tilt @ self.off

        def misfit(q, P, uv):
            """In standard deviations, for each of the rows of q (M, 6): the corners (2 each), then the mounting angles."""
            cy, sy, cp, sp, cr, sr = (g(q[:, k]) for k in (3, 4, 5) for g in (np.cos, np.sin))
            d = P[None] - q[:, None, :3]                                                     # gate frame, from the vehicle
            x = cy[:, None] * d[..., 0] + sy[:, None] * d[..., 1]                            # turned by the heading
            y = -sy[:, None] * d[..., 0] + cy[:, None] * d[..., 1]
            b = (np.stack([x, y, d[..., 2]], -1) - off) @ tilt                               # body FRD, from the camera
            z0 = np.zeros_like(cp)
            Rm = np.stack([np.stack([cp, sp * sr, sp * cr], -1), np.stack([z0, cr, -sr], -1), np.stack([-sp, cp * sr, cp * cr], -1)], 1)
            c = (b @ Rm) @ _AXES
            z = np.maximum(c[..., 2], 1e-3)
            u, v = GC.distort(c[..., 0] / z, c[..., 1] / z, self.cam)
            e = np.where((c[..., 2] > 1e-3)[..., None], np.stack([u, v], -1), -1e4) - uv
            return np.concatenate([np.clip(e, -400.0, 400.0).reshape(len(q), -1) / sd, ((q - prior) * w)[:, 4:]], 1)

        def fit(q, idx):
            P, seen = self.P[idx], uv[idx]
            e, damp = misfit(q[None], P, seen)[0], 1e-3
            for _ in range(8):
                J = (misfit(q + 1e-5 * np.eye(6), P, seen) - e).T / 1e-5
                H = J.T @ J
                step = -np.linalg.solve(H + damp * np.diag(np.diag(H) + 1e-6), J.T @ e)
                e1 = misfit((q + step)[None], P, seen)[0]
                if e1 @ e1 < e @ e:
                    done = e @ e - e1 @ e1 < 1e-2
                    q, e, damp = q + step, e1, damp * 0.2
                    if done:
                        break
                else:
                    damp *= 10.0
                    if damp > 1e3:
                        break
            return e @ e, q, e

        q = None
        while len(idx) >= min_corners:
            begin = [np.r_[-0.9, 0.0, 0.0, 0.0, MOUNT] if q is None else q]          # without a corner: on from where the last fit ended
            for r, tr in () if q is not None and len(idx) % 2 else zip(*cv2.solvePnPGeneric(flat[idx].reshape(-1, 1, 3).copy(), n[idx].reshape(-1, 1, 2).copy(), np.eye(3),
                                                  np.zeros(4), flags=cv2.SOLVEPNP_IPPE)[1:3]):
                C = cv2.Rodrigues(r)[0]
                p, B = F @ (-C.T @ tr).ravel() + np.array([self.P[0, 0], 0.0, 0.0]), F @ C.T @ _AXES.T
                if np.isfinite(p).all() and -4.0 < p[0] < -0.1:
                    begin.append(np.r_[p, np.arctan2(B[1, 0], B[0, 0]), MOUNT])
            cost, q, e = min((fit(b, idx) for b in begin), key=lambda c: c[0])
            px = np.linalg.norm(e[:-2].reshape(-1, 2), axis=1) * self.pixel_std
            fits = np.sqrt((px ** 2).mean()) < 6.0 and np.abs(e[-2:]).max() < 3.0
            if fits and (px.max() < 3 * self.pixel_std or len(idx) == min_corners):
                if q[0] > -0.15 - self.off[0]:
                    return None
                return q[:3], q[3] - att[2], q[4], q[5], len(idx)
            idx = np.delete(idx, np.argmax(px))
        return None

    def _start(self, t, uv, use):
        """Start when the last images that give a pose agree. Four corners will do here (low in front of the gate its top
        is out of view): the vehicle's roll and pitch and the agreement between images stand in for the fifth."""
        r = self._alone(t, uv, use, min_corners=4)
        if r is None:
            return
        self._start_from(t, r)

    def _start_from(self, t, r):
        """Start from the last six single-image poses, r the newest, if they agree."""
        self.starts.append((t, np.r_[r[0], r[1], r[2], r[3]], r[4]))
        self.starts = [q for q in self.starts[-6:] if q[0] > t - 1.0]
        if len(self.starts) < 6:
            return
        s = np.array([q[1] for q in self.starts])
        s[:, 3] = s[0, 3] + _wrap(s[:, 3] - s[0, 3])
        if np.ptp(s[:, :3], 0).max() > 0.35 or np.ptp(s[:, 3]) > np.radians(25):
            return
        m = np.median(s, 0)
        x = np.zeros(N)
        x[:3], x[PSI], x[MP], x[MR], x[K] = m[:3], m[3], m[4], m[5], 0.8
        sd = np.array([0.1, 0.1, 0.1, 0.3, 0.3, 0.3, np.radians(6), np.radians(3), np.radians(2), 0.25, FLOW_SD, FLOW_SD])
        if min(q[2] for q in self.starts) < 5:                      # sideways and heading are hard to tell apart then
            sd[[PU, PV, PSI]] = 0.2, 0.4, np.radians(25)
        self.x, self.C, self.t, self.last_fix = x, np.diag(sd ** 2), t, t
        self.starts = []

    def _doubt(self):
        self.C = self.C + np.diag(np.array([0.3, 0.3, 0.05, 0.2, 0.2, 0.0, np.radians(5), np.radians(1), np.radians(1), 0.1, 0.0, 0.0]) ** 2)

    def _check(self, t, uv, use):
        """Is it lost? Compared with what the image alone says: ten images in a row that put the vehicle elsewhere, or,
        far from the gate, most corners refused for half a second. Then it forgets everything and starts again (ready is
        False until it has). Near the gate few corners are in view, and coasting on beats having no position."""
        r = self._alone(t, uv, use) if self.used < 0.7 * use.sum() else None      # one that explains the image needs no second opinion
        if self.used >= 0.7 * use.sum() and self.used >= 4:
            self.elsewhere, self.starts = 0, []
        if r is not None and self.x[PU] > 0:                   # half a turn round the vertical through the gate's centre
            r = (r[0] * np.array([-1.0, -1.0, 1.0]), _wrap(r[1] + np.pi), *r[2:])
        if r is not None:
            far = np.linalg.norm(r[0] - self.x[:3]) > 0.3 or abs(_wrap(r[1] - self.x[PSI])) > np.radians(25)
            # one image alone has a mirror twin: it does not count against a filter that explains most of the corners
            self.elsewhere = self.elsewhere + 1 if far and self.used < 0.7 * use.sum() else 0
            if self.elsewhere and t - self.last_fix > 1.0:         # it had not seen the gate for a while and drifted: over to where the
                self._start_from(t, r)                             # images put it, without a moment of knowing nothing in between
                if self.last_fix == t:
                    self.elsewhere, self.moved = 0, self.moved + 1
                    self.agree.clear()
                    return
            elif not self.elsewhere:
                self.starts = []
        self.refused = self.refused + 1 if use.sum() >= 4 and self.used < 0.5 * use.sum() else 0
        if self.go_on and self.refused >= REFUSED:
            self.refused, self.doubts = 0, self.doubts + 1
            self._doubt()
            return
        # looking elsewhere, as in every lap, what the network takes for corners is something else: nothing to disagree with
        z, depth = self._predict_uv(self.x, self._at(t)[1])
        there = ((z > 0) & (z < np.array([640.0, 480.0]))).all(1) & (depth > 0.1)
        if there.sum() < 4:
            self.agree.clear()                   # half a second of disagreement counts from when it came back into view
        if use.sum() >= 4 and there.sum() >= 4 and self.x[PU] < -0.5:
            self.agree.append(self.used / use.sum())
        if self.elsewhere >= 10 or (len(self.agree) == self.agree.maxlen and np.mean(self.agree) < 0.4):
            if self.go_on:
                self.elsewhere, self.doubts = 0, self.doubts + 1
                self.agree.clear()
                self._doubt()
                return
            tel, n, m = self.tel, self.restarts + 1, self.moved
            self.reset()
            self.tel, self.restarts, self.moved = tel, n, m
