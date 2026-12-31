"""Down to the floor after the laps, for a policy that works the throttle itself: the ground does too, on the filter's position."""
import numpy as np

G = 9.81
THROTTLE = 0.25, 1.0       # least and most of it
BLIND = 3.0                # [s] with corners alone: longer without one on the way down, and it is the vehicle's own landing that does better


def sticks_for(acc, yaw, hover, turn=0.0):
    """The sticks that accelerate a vehicle by acc (3,) [m/s2] in the gate frame."""
    thr, tilt = lift_for(acc, yaw, hover)
    return float(np.clip(thr, *THROTTLE)), tilt[0] / np.radians(30.0), tilt[1] / np.radians(30.0), turn


def lift_for(acc, yaw, hover):
    """The throttle that takes, whether the vehicle has it or not, and roll and pitch [rad]."""
    fwd, right = np.cos(yaw) * acc[0] + np.sin(yaw) * acc[1], -np.sin(yaw) * acc[0] + np.cos(yaw) * acc[1]
    tilt = [float(np.clip(np.arctan2(x, G), -0.3, 0.3)) for x in (right, -fwd)]
    return hover * (1.0 - acc[2] / G) / (np.cos(tilt[0]) * np.cos(tilt[1])), tilt


def stop_at(p, v, lag=0.15, brake=3.0):
    """Where a vehicle at p that moves with v can stop: it brakes with `brake` [m/s2], `lag` [s] from now."""
    v = np.asarray(v, float)
    return np.asarray(p, float) + v * lag + v * np.hypot(*v) / (2 * brake)


def hold_sticks(s, place, hover):
    """The sticks that stop a vehicle at `place` (u, v), at the height of the gate's middle, looking at the gate."""
    p, v = np.asarray(s.p, float), np.asarray(s.v, float)
    want = 1.0 * (np.asarray(place) - p[:2])
    want *= min(1.0, 0.4 / max(np.hypot(*want), 1e-6))
    acc = np.r_[3.5 * (want - v[:2]) - getattr(s, "pull", (0.0, 0.0)), 5.0 * (np.clip(-1.5 * p[2], -0.3, 0.3) - v[2])]
    off = (np.arctan2(-p[1], -p[0]) - s.yaw + np.pi) % (2 * np.pi) - np.pi
    return sticks_for(acc, s.yaw, hover, float(np.clip(2.5 * off, -2.0, 2.0)) / 5.0)


class LandPhase:
    """From wherever the last pass left the vehicle to `home` (u, v) beside the gate at the height it has, then down over it to `low` m
    above the floor; the motors' stop is the caller's. The same protocol as GatePhase; "end" with "down at home", or before that with
    what keeps it from there: the vehicle then lands by itself where it is. The way there leads
    round the gate's post: behind the gate the vehicle first gets clear of it."""

    def __init__(self, tracker, hover, home, hgate, floor=0.0, rate=0.3, low=0.15, near=0.12, astray=0.18, slow=0.25, timeout=15.0, clear=0.20, look=False):
        self.tracker, self.hover, self.home, self.hgate = tracker, hover, np.asarray(home, float), hgate
        self.floor, self.rate, self.low, self.near, self.slow, self.timeout, self.clear, self.astray = floor, rate, low, near, slow, timeout, clear, astray
        self.look = look                                     # with corners alone: at the gate, all the way down
        self.send, self.t0, self.n0, self.down, self.sum, self.last = True, None, tracker.n, None, np.zeros(3), None

    @property
    def n_frames(self):
        return self.tracker.n - self.n0

    def step(self, now, telem):
        s = self.tracker.state(now)
        self.t0 = now if self.t0 is None else self.t0
        if s is None:
            return "end", "lost its position on the way down", {}
        info = dict(frame_id=self.tracker.n, frame_age=s.age, est=s, used=self.tracker.filter.used)
        p, v = np.asarray(s.p, float), np.asarray(s.v, float)
        if getattr(telem, "state_name", "FLYING") != "FLYING":
            return "end", f"left FLYING ({telem.state_name})", info
        if getattr(telem, "stick_inhibit", False):
            return "end", "stick mode ended by the vehicle (height or speed limit)", info
        blind = min(s.age, now - self.t0)                                             # before that it was the laps' to judge
        if self.look and blind > BLIND:
            return "end", f"no corner for {blind:.1f} s on the way down", info
        up = self.hgate - p[2] - self.floor
        seen = getattr(telem, "tof_bottom_mm", 0) / 1000.0                            # the last bit by the range to the floor itself: the map
        if self.down is not None and 0.02 < seen < 0.45 and abs(seen - up) < 0.20:    # is a few centimetres off, and the floor came sooner
            up = seen
        if self.down is None:
            self.level = p[2] if self.t0 == now else self.level
            off = self.home - p[:2]
            if np.hypot(*off) < self.near and np.hypot(*v[:2]) < self.slow:
                self.down = now
        if self.down is not None and up > self.low and np.hypot(*(self.home - p[:2])) > self.astray:
            self.down, self.level = None, p[2]                                       # carried off: back over the place first, at this height
        if self.down is not None and up <= self.low:
            if seen >= up + 0.20:
                return "end", f"{up:.2f} m up as it reckons, but the range is {seen:.2f} m", info
            return "end", "down at home", info
        if now - self.t0 >= self.timeout:
            return "end", "still on the way down", info
        # sideways gently: with 1.6, 4 and 1.0 it swung to and fro over the place as soon as tilt and estimate were 0.16 s late each. But the
        # sum strong enough for a tilt of 4 deg it does not know of: with 0.4 of at most 0.5 it hung 0.18 m short of the place
        aim = self.home.copy()
        if self.home[0] < 0:                                                          # in front: from beside the gate, away from its post first
            if self.down is None and abs(p[0]) < 0.25 and abs(p[1]) < 0.50:
                aim[1] += 0.15 * np.sign(self.home[1])
        elif self.down is None and p[0] < self.clear and abs(p[1]) < 0.35:         # beside its post, not into it
            aim = np.array([max(self.clear + 0.1, self.home[0]), np.clip(p[1], -0.1, 0.1)])
        fast = self.down is None and np.hypot(*(self.home - p[:2])) > 0.3             # out from behind the gate it must not dawdle
        want = (1.0 if fast else 0.8) * (aim - p[:2])
        want *= min(1.0, 0.6 / max(np.hypot(*want), 1e-6))
        err = np.r_[want - v[:2], (self.rate if self.down is not None else np.clip(1.5 * (self.level - p[2]), -0.3, 0.3)) - v[2]]
        dt, self.last = 0.0 if self.last is None else min(now - self.last, 0.1), now
        more = np.clip(self.sum + dt * err, [-1.0, -1.0, -0.5], [1.0, 1.0, 0.5])                                # a hover throttle a little wrong, a tilt it does not know of
        acc = np.r_[(3.5 if fast else 2.5) * err[:2], 5.0 * err[2]] + np.r_[1.2, 1.2, 3.0] * more - np.r_[getattr(s, "pull", (0.0, 0.0)), 0.0]
        able = np.r_[np.full(2, np.hypot(*acc[:2]) < G * np.tan(0.3)), THROTTLE[0] < lift_for(acc, s.yaw, self.hover)[0] < THROTTLE[1]]
        less = np.abs(more) < np.abs(self.sum)
        self.sum = np.where(able | less, more, self.sum)                              # not what it cannot do anyway
        turn = 0.0
        if self.look:
            err_yaw = (np.arctan2(-p[1], -p[0]) - s.yaw + np.pi) % (2 * np.pi) - np.pi
            turn = float(np.clip(2.5 * err_yaw, -2.0, 2.0)) / 5.0
        return "sticks", sticks_for(acc, s.yaw, self.hover, turn), info
