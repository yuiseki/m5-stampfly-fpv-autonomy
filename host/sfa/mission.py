"""Host-side missions built from VEL (pure: tested in host/tests/test_mission.py).

The vehicle closes attitude, altitude and velocity; the host closes position and heading on the vehicle's own
estimates (telemetry pos NED [m], att[2] yaw [rad], both clockwise / NED). Velocity guidance (mode 2) with vz = 0
does not hold the height (0.37-0.80 m on 2026-12-04), so the host also holds the height the mission started at.
One goto at a time: the body velocity
is proportional to the distance to the target point, clamped to vmax with the direction kept, and the yaw rate
proportional to the heading error, clamped. A goto is reached when both are within tolerance for a dwell time.
"""
import math
from dataclasses import dataclass, field

from .heading import wrap_pi


def body_from_ned(dn, de, yaw):
    """NED horizontal vector -> body (forward, right) for a vehicle at yaw (cw from north)."""
    c, s = math.cos(yaw), math.sin(yaw)
    return c * dn + s * de, -s * dn + c * de


@dataclass
class GotoGains:
    kp: float = 0.6            # [1/s] speed per metre of distance (1.0 overshot 0.14 m on 2026-12-04)
    vmax: float = 0.3          # [m/s] horizontal
    kyaw: float = 1.5          # [1/s]
    yaw_rate_max: float = 0.5  # [rad/s]
    kz: float = 1.0            # [1/s] climb speed per metre below the start height
    vz_max: float = 0.2        # [m/s] limit of the proportional part
    kz_i: float = 0.0          # [1/s^2] integral of the height error (Path); learns a vertical speed bias
    kz_down: float = 0.6       # [1/s] proportional gain in a down leg (Path): slower near the floor
    vz_down_max: float = 0.12  # [m/s] descent speed limit in a down leg (0.2 overshot 0.75 -> 0.10 m, 2026-12-05)
    vz_bias_max: float = 0.35  # [m/s] limit of the integral part
    zi_fade_m: float = 0.1     # [m] in a down leg the integral fades to 0 this far below the height (the bias it
                               # learned in level flight shrank near the floor: 0.15 m/s at 0.5 m, ~0 below 0.15 m,
                               # 2026-12-05 11:35, which took the craft to 0.09 m)


def goto_command(pos, yaw, target, target_yaw, g):
    """(vx forward, vy right, yaw_rate cw) toward target (n, e) and target_yaw."""
    f, r = body_from_ned(target[0] - pos[0], target[1] - pos[1], yaw)
    vx, vy = g.kp * f, g.kp * r
    sp = math.hypot(vx, vy)
    if sp > g.vmax:
        vx, vy = vx * g.vmax / sp, vy * g.vmax / sp
    yr = g.kyaw * wrap_pi(target_yaw - yaw)
    yr = max(-g.yaw_rate_max, min(g.yaw_rate_max, yr))
    return vx, vy, yr


@dataclass
class Cmd:
    kind: str                   # "vel" | "done" | "abort"
    phase: str
    v: tuple = (0.0, 0.0, 0.0, 0.0)
    reason: str = ""


@dataclass
class UTurn:
    """Out `distance` along the start heading, turn 180 deg clockwise on the spot, come back to the start."""
    distance: float = 0.5
    gains: GotoGains = field(default_factory=GotoGains)
    pos_tol: float = 0.05      # [m]
    yaw_tol: float = math.radians(5)
    dwell_s: float = 0.5
    phase_timeout_s: float = 20.0

    def __post_init__(self):
        self._legs = None
        self._i = 0
        self._t_phase = self._t_in = None
        self._turned = 0.0
        self._last_yaw = None

    def _plan(self, pos, yaw):
        n0, e0 = pos[0], pos[1]
        far = (n0 + self.distance * math.cos(yaw), e0 + self.distance * math.sin(yaw))
        # the turn targets are set as it goes (see step) so that it is always clockwise
        return [("out", far, yaw), ("turn", far, None), ("back", (n0, e0), wrap_pi(yaw + math.pi))]

    def step(self, now, t):
        pos, yaw = (t.pos[0], t.pos[1]), t.att[2]
        if self._legs is None:
            self._legs = self._plan(pos, yaw)
            self._yaw0 = yaw
            self._up0 = -t.pos[2]
            self._t_phase = now
        if self._i >= len(self._legs):
            return Cmd("done", "done")
        name, target, tyaw = self._legs[self._i]
        if now - self._t_phase > self.phase_timeout_s:
            return Cmd("abort", name, reason=f"{name} not reached in {self.phase_timeout_s:.0f} s")
        if name == "turn":
            # aim 90 deg ahead clockwise until 180 deg are done, so the shorter way is never counter-clockwise
            if self._last_yaw is not None:
                self._turned += wrap_pi(yaw - self._last_yaw)
            self._last_yaw = yaw
            left = math.pi - self._turned
            tyaw = yaw + min(left, math.radians(90)) if left > 0 else yaw + left
        vx, vy, yr = goto_command(pos, yaw, target, tyaw, self.gains)
        g = self.gains
        vz = max(-g.vz_max, min(g.vz_max, g.kz * (self._up0 + t.pos[2])))
        ok = math.hypot(target[0] - pos[0], target[1] - pos[1]) < self.pos_tol and abs(wrap_pi(tyaw - yaw)) < self.yaw_tol
        if name == "turn":
            ok = ok and abs(math.pi - self._turned) < self.yaw_tol
        if ok:
            if self._t_in is None:
                self._t_in = now
            elif now - self._t_in >= self.dwell_s:
                self._i += 1
                self._t_in, self._t_phase = None, now
                return self.step(now, t)
        else:
            self._t_in = None
        return Cmd("vel", name, (vx, vy, vz, yr))


def plan_legs(plan):
    """A flight plan (the parsed JSON file) -> legs for Path.

    {"legs": [{"go": 0.9}, {"turn": 88}, {"go": 0.6}, {"down": 0.2}], ...}: go is metres forward along the current
    heading, turn is degrees on the spot, positive clockwise (right), at most 180 either way, down is descending on
    the spot to that height [m] above the floor (0.1-1.0; the following legs hold it). Each leg has exactly one key
    and a number. Anything else raises ValueError, so a bad plan stops before takeoff."""
    legs = plan.get("legs") if isinstance(plan, dict) else None
    if not isinstance(legs, list) or not legs:
        raise ValueError("plan needs a non-empty list 'legs'")
    out = []
    for k, leg in enumerate(legs, 1):
        if not isinstance(leg, dict) or len(leg) != 1:
            raise ValueError(f"leg {k} must have exactly one of go / turn / down: {leg!r}")
        (kind, x), = leg.items()
        if kind not in ("go", "turn", "down") or isinstance(x, bool) or not isinstance(x, (int, float)):
            raise ValueError(f"leg {k}: {leg!r}")
        if kind == "go" and not x > 0:
            raise ValueError(f"leg {k}: go must be positive metres")
        if kind == "turn" and not 0 < abs(x) <= 180:
            raise ValueError(f"leg {k}: turn must be 0 < |deg| <= 180")
        if kind == "down" and not 0.1 <= x <= 1.0:
            raise ValueError(f"leg {k}: down must be 0.1-1.0 m above the floor")
        out.append((kind, math.radians(x) if kind == "turn" else float(x)))
    return out


@dataclass
class Path:
    """Legs from plan_legs, flown one after another from where the vehicle is when the mission starts.

    Every target is planned up front from the start position and heading (a go keeps the heading it starts on, a
    turn stays on its point), so errors do not pile up from leg to leg in the plan. Phases are named <kind><n>
    (go1, turn2, ...). A turn aims at most 90 deg ahead in its own direction until the whole angle is done, so it
    never takes the shorter way round the other side."""
    legs: list
    # kz_i: with the XIAO the vehicle's vertical speed estimate reads 0.08-0.27 m/s low, so "vz" from the host is
    # flown that much faster upwards; the integral learns it (2026-12-05)
    gains: GotoGains = field(default_factory=lambda: GotoGains(kz_i=0.5))
    pos_tol: float = 0.05      # [m]
    yaw_tol: float = math.radians(5)
    z_tol: float = 0.04        # [m] a down leg is reached within this of its height
    dwell_s: float = 0.5
    phase_timeout_s: float = 20.0

    def __post_init__(self):
        self._plan = None
        self._i = 0
        self._t_phase = self._t_in = None
        self._turned = 0.0
        self._last_yaw = None
        self._zi, self._t_last = 0.0, None

    def _make_plan(self, pos, yaw):
        n, e, h, out = pos[0], pos[1], yaw, []
        for k, (kind, x) in enumerate(self.legs, 1):
            if kind == "go":
                n, e = n + x * math.cos(h), e + x * math.sin(h)
                out.append((f"go{k}", (n, e), h, 0.0))
            elif kind == "down":
                out.append((f"down{k}", (n, e), h, x))
            else:
                h = wrap_pi(h + x)
                out.append((f"turn{k}", (n, e), h, x))
        return out

    def step(self, now, t):
        pos, yaw = (t.pos[0], t.pos[1]), t.att[2]
        if self._plan is None:
            self._plan = self._make_plan(pos, yaw)
            self._up0 = -t.pos[2]
            self._t_phase = now
        if self._i >= len(self._plan):
            return Cmd("done", "done")
        name, target, tyaw, angle = self._plan[self._i]
        if now - self._t_phase > self.phase_timeout_s:
            return Cmd("abort", name, reason=f"{name} not reached in {self.phase_timeout_s:.0f} s")
        turning, down = name.startswith("turn"), name.startswith("down")
        if down:
            self._up0 = angle      # descend to (then hold) this height
        if turning:
            if self._last_yaw is not None:
                self._turned += wrap_pi(yaw - self._last_yaw)
            self._last_yaw = yaw
            left = angle - self._turned
            step = math.copysign(min(abs(left), math.radians(90)), left)
            aim = yaw + step
        else:
            aim = tyaw
        vx, vy, yr = goto_command(pos, yaw, target, aim, self.gains)
        g = self.gains
        err = self._up0 + t.pos[2]                      # [m] below the height to hold (positive: climb)
        dt = 0.0 if self._t_last is None else min(now - self._t_last, 0.1)
        self._t_last = now
        kz, vlim = (g.kz_down, g.vz_down_max) if down else (g.kz, g.vz_max)
        if not down:                                    # learned level, kept through a descent (no windup)
            self._zi = max(-g.vz_bias_max, min(g.vz_bias_max, self._zi + g.kz_i * err * dt))
        zi = self._zi
        if down:                                        # full above the height, 0 at zi_fade_m below it
            zi *= max(0.0, min(1.0, 1.0 - err / g.zi_fade_m)) if err > 0 else 1.0
        vz = max(-vlim, min(vlim, kz * err)) + zi
        ok = math.hypot(target[0] - pos[0], target[1] - pos[1]) < self.pos_tol
        ok = ok and (abs(angle - self._turned) < self.yaw_tol if turning else abs(wrap_pi(tyaw - yaw)) < self.yaw_tol)
        if down:                                        # at or below: the caller lands from there
            ok = ok and -t.pos[2] - angle < self.z_tol
        if ok:
            if self._t_in is None:
                self._t_in = now
            elif now - self._t_in >= self.dwell_s:
                self._i += 1
                self._t_in, self._t_phase = None, now
                self._turned, self._last_yaw = 0.0, None
                return self.step(now, t)
        else:
            self._t_in = None
        return Cmd("vel", name, (vx, vy, vz, yr))
