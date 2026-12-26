"""Host-side hover on Angle-mode sticks (pure: tested in host/tests/test_sticks.py and, on the real firmware in
SILS, in sim/tests/test_sils_link.py).

In stick mode (Link.set_sticks) the vehicle is in STABILIZE: the throttle is direct thrust and nothing on board
holds the height or the place. StickHold closes both loops on the telemetry, the way a pilot would on a
transmitter. It is the smallest complete user of stick mode (fly_hover.py --scenario stick) and what a policy
runner falls back to before and after the policy has the sticks.

Sticks as the firmware reads them (sf_command): throttle [0, 1] with thrust = throttle * 0.672 N; roll +1 = 30 deg
right side down (accelerates right); pitch +1 = 30 deg nose up (accelerates backwards); yaw +1 = 5 rad/s clockwise.
Roll, pitch and yaw have a 0.05 deadband, which undo_deadband() compensates.
"""
import math

FULL_THRUST_N = 0.672   # throttle 1.0 in STABILIZE (stock pid_controller.cpp)
DEADBAND = 0.05
G = 9.81
MAX_TILT = math.radians(30.0)


def hover_throttle(telem):
    """The throttle that gives the present thrust. Average it over about a second of settled position hold: the
    stock takeoff overshoots and is still sinking 2 s after FLYING, and one frame is noisy."""
    return telem.thrust_n / FULL_THRUST_N


def settled_hover_throttle(samples, window=3.0):
    """The hover throttle from (time [s], throttle, climb rate [m/s]) of position hold: the mean over the last window
    seconds, without the thrust that went into a change of the climb rate. On the author's vehicle the mean over one
    second varied by 3 %, this by 0.5 %; 3 % too little and a policy flew 15 cm too low (2026-12-26)."""
    last = [s for s in samples if s[0] >= samples[-1][0] - window]
    mean = sum(s[1] for s in last) / len(last)
    dt = last[-1][0] - last[0][0]
    return mean / (1.0 + (last[-1][2] - last[0][2]) / dt / G) if dt > 0.5 else mean


def undo_deadband(x):
    """The stick that the firmware's deadband turns into x (x in [-1, 1])."""
    x = max(-1.0, min(1.0, x))
    if abs(x) < 1e-3:
        return 0.0
    return math.copysign(DEADBAND + (1.0 - DEADBAND) * abs(x), x)


class StickHold:
    """Hold the position and height the vehicle has at the first step(). The yaw stick stays centred: the stock
    STABILIZE mode holds the heading by itself then.

    Position and velocity come from the vehicle's own estimate (optical flow + ToF), so this is as good as that
    estimate. Gains are accelerations: horizontal a = -kp * error - kv * velocity (limited to max_tilt), and the
    same vertically through the throttle around the hover throttle, plus an integral of the height error (the
    hover throttle read from the telemetry is a few percent off, and the battery sags). Call step() once per
    telemetry frame (dt, 50 Hz).
    """

    def __init__(self, hover_thr, kp=2.0, kv=2.4, kz=4.0, kvz=4.0, kiz=1.5, max_tilt_deg=10.0, max_thr_up=0.10,
                 max_thr_down=0.15, dt=0.02):
        self.hover_thr = float(hover_thr)
        self.kp, self.kv, self.kz, self.kvz, self.kiz, self.dt = kp, kv, kz, kvz, kiz, dt
        self.iz = 0.0           # integral of the height error [m s]: absorbs the error of hover_thr
        self.max_tilt = math.radians(max_tilt_deg)
        # the author's vehicle hovers at throttle 0.60..0.73 in the stock position hold and two of its motors
        # reach full duty near 0.79, so the host adds less than it takes away
        self.max_thr_up, self.max_thr_down = max_thr_up, max_thr_down
        self.target = None      # (x, y, z) in the telemetry's frame (NED)

    def move(self, forward_m, yaw):
        """Shift the target forward_m along the heading yaw [rad]; the hold then flies there (tilt-limited)."""
        tx, ty, tz = self.target
        self.target = (tx + forward_m * math.cos(yaw), ty + forward_m * math.sin(yaw), tz)

    def step(self, telem):
        """Sticks (throttle, roll, pitch, yaw) for this telemetry frame."""
        x, y, z = telem.pos
        vx, vy, vz = telem.vel
        yaw = telem.att[2]
        if self.target is None:
            self.target = (x, y, z)
        tx, ty, tz = self.target
        ax = -self.kp * (x - tx) - self.kv * vx      # wanted acceleration, NED
        ay = -self.kp * (y - ty) - self.kv * vy
        c, s = math.cos(yaw), math.sin(yaw)
        a_fwd, a_right = c * ax + s * ay, -s * ax + c * ay
        lim = self.max_tilt
        pitch = max(-lim, min(lim, -math.atan2(a_fwd, G)))     # nose down (negative) accelerates forward
        roll = max(-lim, min(lim, math.atan2(a_right, G)))
        self.iz = max(-0.5, min(0.5, self.iz + (z - tz) * self.dt))
        az_up = self.kz * (z - tz) + self.kvz * vz + self.kiz * self.iz    # NED: z and vz positive down
        tilt_comp = 1.0 / max(math.cos(telem.att[0]) * math.cos(telem.att[1]), 0.8)
        thr = self.hover_thr * (1.0 + az_up / G) * tilt_comp
        thr = max(self.hover_thr - self.max_thr_down, min(self.hover_thr + self.max_thr_up, thr))
        return (max(0.0, min(1.0, thr)), undo_deadband(roll / MAX_TILT), undo_deadband(pitch / MAX_TILT), 0.0)
