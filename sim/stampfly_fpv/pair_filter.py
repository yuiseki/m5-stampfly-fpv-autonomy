"""The gate filter for two gates side by side, out through the first and back through the second (course.pair).

The network that finds the corners knows eight kinds of them, not whose they are, and the gates look the same: with both in the picture
it gives some of one and some of the other. Whose a corner is follows from where the vehicle is: the filter expects sixteen corners, and
takes each one found for the nearer of its kind. The gates are 0.8 m apart, so that goes wrong when it is 0.4 m off, not before.

The state stays what it is for one gate: the place as seen from the gate that is flown to next. next_gate(), once it is through, turns the
frame about to the other one. Turned by 180 deg the pair looks the same but for the heights, so what flies on it need not know."""
import math

import numpy as np

from .gate_filter import AX, AY, BX, BY, FLOW_SD, K, LOCK_AFTER, MOUNT, MOUNT_SD, MP, MR, N, PSI, PU, PULL_SD, PV, PW, VU, VV, GateFilter, _wrap


def make_filter(cfg, **kw):
    return (PairFilter if cfg["course"].get("pair") else GateFilter)(cfg, **kw)


class PairFilter(GateFilter):
    SAME_KIND = 30.0        # [px] two corners of one kind expected nearer to each other than this: which it is cannot be told
    STRAYED = 8             # so many pictures in a row
    BEFORE, OUTSIDE = 0.10, 200.0      # [m] a corner is at least so far before the camera; [px] expected farther outside the picture it is not in it

    def __init__(self, cfg, **kw):
        self.pair = p = cfg["course"]["pair"]
        self.at, self.other, self.whose = 0, np.array([0.0, p["side"] * p["apart"], p["drop"]]), np.zeros(8, bool)
        self.P = self.P_rear = None
        self.faced, self.alike = None, []          # alike: where single pictures put it, from where it is
        self.strayed, self.put_down = 0, tuple(cfg["course"].get("put_down", (-1.05, 0.0)))
        # on three real flights played back, with a network taught on both gates: its corners are 4 to 6 px off, and good at 14 deg from the plane too
        super().__init__(cfg, **{"pixel_std": 6.0, **kw})
        self.beside = 0.25
        self.hgate, self.top_height = self.hgate + p["drop"], self.top_height + p["drop"]        # the first is the higher one
        self.bar = (*self.bar[:2], self.bar[2] + p["drop"])

    # ---------------------------------------------------------------------------------- the two frames
    def _turned(self, p):
        """A place in one gate's frame as seen from the other."""
        d = np.asarray(p, float) - self.other
        return np.array([-d[0], -d[1], d[2]])

    def in_first(self, p):
        return np.asarray(p, float) if self.at == 0 else self._turned(p)

    def next_gate(self):
        """It is through: everything from here on as seen from the other gate."""
        down = float(self.other[2])
        D = np.ones(N)
        D[[PU, PV, VU, VV]] = -1.0
        if self.x is not None:
            x = self.x * D
            x[:3], x[PSI] = self._turned(self.x[:3]), _wrap(self.x[PSI] + math.pi)
            self.x, self.C = x, D[:, None] * self.C * D
        self.ahead, self.wanted, self.starts, self.elsewhere, self.jumps = None, [], [], 0, 0
        self.went.clear()
        self.boxes = [(-b, -a, self.other[1] - d, self.other[1] - c, h) for a, b, c, d, h in self.boxes]
        self.hgate, self.top_height = self.hgate - down, self.top_height - down
        self.bar = (*self.bar[:2], self.bar[2] - down)
        self.at, self.other = 1 - self.at, self.other * [1.0, 1.0, -1.0]          # (turned about, it stands on the same side)

    # ---------------------------------------------------------------------------------- what lies below
    def top_at(self, u, v):
        here = super().top_at(u, v)
        mine, bar = self.top_height, self.bar                                     # and the other's stand and lower bar, as if it were its own
        boxes, down = self.boxes, float(self.other[2])
        try:
            self.boxes, self.top_height, self.bar = (), mine - down, (*bar[:2], bar[2] - down)
            return max(here, super().top_at(u, v - self.other[1]))
        finally:
            self.boxes, self.top_height, self.bar = boxes, mine, bar

    def over_stand(self, u, more=0.0, v=0.0):
        return super().over_stand(u, more, v) or super().over_stand(u, more, v - self.other[1])

    def _on_flat_floor(self):
        return super()._on_flat_floor() and not self.known_at(self.x[PU], self.x[PV], 0.15)

    # ---------------------------------------------------------------------------------- whose corners
    def _points(self, x):
        P = self.P if x[PU] <= 0 else self.P_rear
        return P + self.whose[:, None] * self.other

    def _whose(self, uv, use, att):
        seen = []
        for other in (False, True):
            self.whose = np.full(8, other)
            z, depth, J = self._predict_uv_jac(self.x, att)
            there = (depth > self.BEFORE) & ((z > -self.OUTSIDE) & (z < np.array([640.0, 480.0]) + self.OUTSIDE)).all(1)
            # how likely, not how many standard deviations: beside the camera these are thousands of pixels, and nothing is far
            odd = np.full(8, np.inf)
            for i in np.flatnonzero(there & use):                                 # (one in the plane of the lens has no such matrix)
                S = J[i] @ self.C @ J[i].T
                s00, s01, s11 = S[0, 0] + self.pixel_std ** 2, S[0, 1], S[1, 1] + self.pixel_std ** 2
                det, (a, b) = s00 * s11 - s01 * s01, uv[i] - z[i]
                if np.isfinite(det) and det > 0.0 and np.isfinite(a + b):
                    odd[i] = (s11 * a * a - 2.0 * s01 * a * b + s00 * b * b) / det + math.log(det)
            seen.append((odd, z))
        (mine, a), (others, b) = seen
        self.whose = others < mine
        both = np.isfinite(mine) & np.isfinite(others) & (np.linalg.norm(a - b, axis=1) < self.SAME_KIND)
        use &= ~both

    def _edge_on(self, ratio):
        u, v = self.x[PU] - self.whose * self.other[0], self.x[PV] - self.whose * self.other[1]
        return np.abs(u) < ratio * np.abs(v)

    def _nearest(self, r):
        there = r[0] + self.other
        return (there, *r[1:]) if np.linalg.norm(there[:2] - self.x[:2]) < np.linalg.norm(r[0][:2] - self.x[:2]) else r

    PUT_SD, PUT_TURNED = (0.15, 0.15), math.radians(8)      # [m] behind and beside, [rad] how exactly it is put down
    PUT_DOWN, HIGH = 0.25, 0.08      # [m] how far beside the first gate's axis it is put down, and how well its own height is known

    def _start(self, t, uv, use):
        """Not from the pictures, which may show halves of both gates, but from where it is put down: before the first gate, looking at it.
        From there on every corner has its gate, as in flight."""
        _, att, _, height, *_ = self._at(t)
        x, sd = np.zeros(N), np.full(N, 0.3)
        if self.faced is None:
            self.faced = _wrap(-att[2])                                           # (the vehicle's own heading then, for a start in the air too)
        x[:3], x[PSI], x[K] = [*self.put_down, self.hgate - height], self.faced, 0.8
        x[[MP, MR]] = MOUNT
        sd[[PU, PV, PW, PSI]] = *self.PUT_SD, 0.08, self.PUT_TURNED
        sd[[MP, MR]], sd[K], sd[[BX, BY]], sd[[AX, AY]] = MOUNT_SD, 0.25, FLOW_SD, PULL_SD if self.careful else 0.0
        if self.mount_known is not None:
            x[[MP, MR]], sd[[MP, MR]], self.locked, self.sharp = self.mount_known, np.radians(0.3), True, LOCK_AFTER
        self.x, self.C, self.t = x, np.diag(sd ** 2), t                          # (no fix yet: its age says so)

    def _first(self, r):
        """It starts in front of the first gate, and knows its height: seen as from there or as from in front of the second, which is likelier?"""
        def unlikely(p):
            return (p[1] / self.PUT_DOWN) ** 2 + ((self.hgate - p[2] - self.tel[-1][3]) / self.HIGH) ** 2
        there = r[0] + self.other
        return (there, *r[1:]) if self.at == 0 and unlikely(there) < unlikely(r[0]) else r

    def _check(self, t, uv, use):
        self.whose = np.zeros(8, bool)                                            # what it asks there is about the gate ahead
        if self.x is not None and self.go_on and use.sum() >= self.PLAIN and self.used < 0.5 * use.sum() and self._believe(t, uv, use):
            return
        super()._check(t, uv, use)
        if self.x is None or self.go_on or self.at:
            return
        # before the policy flies it is in front of the first gate. Nearer to the second's axis it took that one for it
        aside = self.used >= 4 and abs(self.x[PV] + self.other[1]) < abs(self.x[PV])
        self.strayed = self.strayed + 1 if aside else 0
        if self.strayed >= self.STRAYED:
            self._again()

    PLAIN, ALIKE, ALIKE_TIME = 6, 3, 0.35           # corners that fit one place, in so many pictures, [s] within so long
    SPREAD, FARTHEST = (0.10, math.radians(10)), (0.6, 0.45, math.radians(25))      # [m], [rad] of those; aside, in height, in heading from where it is

    def _believe(self, t, uv, use):
        """All corners are there and it refuses them: then it is wrong, most often in its height, of which it is sure. Pictures in a row that
        each give the same place alone are right, and it goes over there (2027-01-02 11:28: up to 25 cm too low as it thought, for 1 s)."""
        r = self._alone(t, uv, use, min_corners=self.PLAIN)
        if r is None:
            return False
        p, psi = r[0], r[1]
        if self.x[PU] > 0:
            p, psi = p * np.array([-1.0, -1.0, 1.0]), psi + math.pi
        p = self._nearest((p, psi))[0]
        d = np.r_[p - self.x[:3], _wrap(psi - self.x[PSI])]
        if np.hypot(*d[:2]) > self.FARTHEST[0] or abs(d[2]) > self.FARTHEST[1] or abs(d[3]) > self.FARTHEST[2]:
            return False
        self.alike = [*(q for q in self.alike if q[0] > t - self.ALIKE_TIME), (t, d)][-self.ALIKE:]
        D = np.array([q[1] for q in self.alike])
        if len(D) < self.ALIKE or np.ptp(D[:, :3], 0).max() > self.SPREAD[0] or np.ptp(D[:, 3]) > self.SPREAD[1]:
            return False
        d, at = np.median(D, 0), [PU, PV, PW, PSI]
        x, C = self.x.copy(), self.C.copy()
        x[at] += d
        C[at, :] = C[:, at] = 0.0
        C[at, at] = np.array([0.05, 0.05, 0.04, math.radians(3)]) ** 2
        self.x, self.C, self.alike, self.ahead = x, C, [], None
        down = self.tel[-1][6]
        if down is not None:                        # what lies below is as high as this makes it, not as it had reckoned
            floor = self.hgate - x[PW] - down
            self.floor = floor if floor > 0.08 else 0.0
        self.used, self.last_fix, self.last_corners, self.refused, self.elsewhere = self.PLAIN, t, t, 0, 0
        self.moved += 1
        return True

    WANDERED, TURNED = 0.5, math.radians(25)        # [m], [rad] from how it was put down: farther it does not get before the policy flies

    def _frame(self, t, uv, use):
        """Low down the first corners in view may be the second gate's, and put it behind the gates, where it looks at no picture any more:
        there it stayed for 11 s with both gates in full view (2027-01-02 11:13). Before the policy flies it cannot be there."""
        super()._frame(t, uv, use)
        if self.x is None or self.go_on or self.at:
            return
        if np.abs(self.x[:2] - self.put_down).max() > self.WANDERED or abs(_wrap(self.x[PSI] - self.faced)) > self.TURNED:
            self._again()

    def _again(self):
        tel, n = self.tel, self.restarts + 1
        self.reset()
        self.tel, self.restarts, self.mount_known, self.strayed = tel, n, None, 0
