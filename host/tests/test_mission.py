"""U-turn mission (host/sfa/mission.py) against a simple kinematic vehicle: no hardware."""
import math
import os
import sys
from types import SimpleNamespace

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from sfa.mission import GotoGains, UTurn, body_from_ned, goto_command  # noqa: E402


def test_body_from_ned_rotates_by_yaw_clockwise_positive():
    assert body_from_ned(1.0, 0.0, 0.0) == (1.0, 0.0)              # north, facing north: ahead
    f, r = body_from_ned(0.0, 1.0, math.radians(90))                  # east, facing east: ahead
    assert abs(f - 1.0) < 1e-9 and abs(r) < 1e-9
    f, r = body_from_ned(0.0, 1.0, 0.0)                               # east, facing north: to the right
    assert abs(f) < 1e-9 and abs(r - 1.0) < 1e-9


def test_goto_command_is_proportional_and_clamped():
    g = GotoGains(kp=1.0, vmax=0.3, kyaw=1.5, yaw_rate_max=0.5)
    vx, vy, yr = goto_command((0.0, 0.0), 0.0, (0.1, 0.0), 0.0, g)
    assert abs(vx - 0.1) < 1e-9 and vy == 0.0 and yr == 0.0
    vx, vy, yr = goto_command((0.0, 0.0), 0.0, (2.0, 2.0), 0.0, g)
    assert abs(math.hypot(vx, vy) - 0.3) < 1e-9                      # speed limit keeps the direction
    _, _, yr = goto_command((0.0, 0.0), 0.0, (0.0, 0.0), math.radians(170), g)
    assert yr == 0.5                                                  # clockwise, at the rate limit
    _, _, yr = goto_command((0.0, 0.0), 0.0, (0.0, 0.0), math.radians(-170), g)
    assert yr == -0.5


class Vehicle:
    """Body velocity commands with a first-order lag; yaw rate likewise. Telemetry-shaped state."""

    def __init__(self, yaw=0.0, tau=0.3, delay=0.0, z_drift=0.0, tau_z=0.0, drift_at=None):
        self.drift_at = drift_at              # height [m] -> climb bias [m/s]; overrides z_drift when given
        self.tau_z, self.vup = tau_z, 0.0     # vertical lag (0: the commanded vz is flown at once)
        self.n = self.e = 0.0
        self.vn = self.ve = 0.0
        self.yaw, self.yr, self.tau = yaw, 0.0, tau
        self.up, self.z_drift = 0.5, z_drift  # height [m]; climbs at z_drift [m/s] unless commanded otherwise
        self.q = [None] * int(round(delay / 0.02))

    def step(self, cmd, dt):
        self.q.append(cmd)
        cmd = self.q.pop(0)
        if cmd is not None:
            want = cmd[2] + (self.drift_at(self.up) if self.drift_at else self.z_drift)
            self.vup = want if self.tau_z == 0 else self.vup + (want - self.vup) * dt / self.tau_z
            self.up += self.vup * dt
        if cmd is None:  # stream stopped: the vehicle brakes and holds (mode 1)
            tvn = tve = tyr = 0.0
        else:
            vx, vy, _, yr = cmd
            c, s = math.cos(self.yaw), math.sin(self.yaw)
            tvn, tve, tyr = c * vx - s * vy, s * vx + c * vy, yr
        a = dt / self.tau
        self.vn += (tvn - self.vn) * a
        self.ve += (tve - self.ve) * a
        self.yr += (tyr - self.yr) * a
        self.n += self.vn * dt
        self.e += self.ve * dt
        self.yaw = math.atan2(math.sin(self.yaw + self.yr * dt), math.cos(self.yaw + self.yr * dt))

    def telem(self):
        return SimpleNamespace(pos=[self.n, self.e, -self.up], att=[0.0, 0.0, self.yaw])


def fly(mission, v, t_max=60.0, dt=0.02):
    t, trace = 0.0, []
    while t < t_max:
        c = mission.step(t, v.telem())
        trace.append((t, c.phase, v.n, v.e, v.yaw))
        if c.kind in ("done", "abort"):
            return c, trace
        v.step(c.v if c.kind == "vel" else None, dt)
        t += dt
    raise AssertionError("mission did not finish")


def test_uturn_goes_out_turns_clockwise_and_comes_back():
    v = Vehicle(yaw=math.radians(30))
    m = UTurn(distance=0.5)
    c, trace = fly(m, v)
    assert c.kind == "done"
    phases = [p for _, p, *_ in trace]
    assert phases.index("out") < phases.index("turn") < phases.index("back")
    # the far point is 0.5 m along the start heading
    far = [(n, e) for _, p, n, e, _ in trace if p == "turn"][0]
    assert abs(far[0] - 0.5 * math.cos(math.radians(30))) < 0.06
    assert abs(far[1] - 0.5 * math.sin(math.radians(30))) < 0.06
    # the turn is clockwise: yaw only increases (mod 2 pi) while turning, by about 180 deg in all
    turn = [y for _, p, _, _, y in trace if p == "turn"]
    steps = [math.atan2(math.sin(b - a), math.cos(b - a)) for a, b in zip(turn, turn[1:])]
    assert min(steps) > -1e-3 and abs(sum(steps) - math.pi) < math.radians(8)
    # back home, facing the other way
    assert math.hypot(v.n, v.e) < 0.05
    assert abs(math.atan2(math.sin(v.yaw - math.radians(210)), math.cos(v.yaw - math.radians(210)))) < math.radians(5)
    # never strays far from the line
    assert max(math.hypot(n, e) for _, _, n, e, _ in trace) < 0.62


def test_mission_starts_from_where_the_vehicle_is():
    v = Vehicle()
    v.n, v.e = 1.0, -2.0
    c, _ = fly(UTurn(distance=0.5), v)
    assert c.kind == "done" and math.hypot(v.n - 1.0, v.e + 2.0) < 0.05


def test_a_phase_that_never_converges_aborts():
    class Stuck(Vehicle):
        def step(self, cmd, dt):
            pass  # nothing moves (e.g. the vehicle ignores VEL)

    c, trace = fly(UTurn(distance=0.5, phase_timeout_s=5.0), Stuck())
    assert c.kind == "abort" and "out" in c.reason and trace[-1][0] < 6.0


def test_altitude_is_held_at_the_start_height_while_streaming():
    v = Vehicle(z_drift=0.1)  # mode 2 with vz = 0 does not hold height: model it as a steady climb
    c, trace = fly(UTurn(distance=0.5), v)
    assert c.kind == "done"
    assert abs(v.up - 0.5) < 0.12  # 0.1 m/s drift against kz 1/s leaves 0.1 m at most


def test_vertical_speed_is_limited():
    v = Vehicle()
    v.up = 2.0  # far above the start height after the plan is made
    m = UTurn(distance=0.5)
    m.step(0.0, Vehicle().telem())        # plan at 0.5 m
    c = m.step(0.02, v.telem())
    assert c.v[2] == -m.gains.vz_max


def test_little_overshoot_with_a_slow_delayed_vehicle():
    v = Vehicle(tau=0.5, delay=0.3)
    c, trace = fly(UTurn(distance=0.5), v, t_max=120)
    assert c.kind == "done"
    assert max(n for _, p, n, _, _ in trace if p in ("out", "turn")) < 0.53


# ---- Path: a list of legs (go forward / turn on the spot), for A -> B -> C flights ----
from sfa.mission import Path, plan_legs  # noqa: E402


def parse_path(spec):  # test shorthand: "0.9,r88" -> legs through the same checks as a plan file
    legs = []
    for tok in spec.split(","):
        legs.append({"turn": float(tok[1:]) * (1 if tok[0] == "r" else -1)} if tok[0] in "rl" else {"go": float(tok)})
    return plan_legs({"legs": legs})


def test_plan_legs_reads_metres_and_signed_turns():
    assert plan_legs({"legs": [{"go": 0.9}]}) == [("go", 0.9)]
    assert plan_legs({"legs": [{"go": 0.9}, {"turn": 88}, {"go": 0.6}]}) == \
        [("go", 0.9), ("turn", math.radians(88)), ("go", 0.6)]
    assert plan_legs({"legs": [{"turn": -45}]}) == [("turn", -math.radians(45))]  # negative = counter-clockwise
    for bad in ({}, {"legs": []}, {"legs": [{"fly": 1}]}, {"legs": [{"go": -0.5}]}, {"legs": [{"turn": 200}]},
                {"legs": [{"go": 0.5, "turn": 10}]}, {"legs": [{"go": "0.5"}]}, {"legs": [{"turn": 0}]}):
        try:
            plan_legs(bad)
        except ValueError:
            continue
        raise AssertionError(f"accepted {bad!r}")


def test_path_single_leg_goes_along_the_start_heading_and_keeps_it():
    v = Vehicle(yaw=math.radians(-40))
    c, trace = fly(Path(parse_path("0.9")), v)
    assert c.kind == "done"
    assert abs(v.n - 0.9 * math.cos(math.radians(-40))) < 0.06 and abs(v.e - 0.9 * math.sin(math.radians(-40))) < 0.06
    assert max(abs(math.atan2(math.sin(y + math.radians(40)), math.cos(y + math.radians(40)))) for *_, y in trace) < math.radians(6)


def test_path_go_turn_go_makes_the_corner_in_the_commanded_direction():
    v = Vehicle(yaw=0.0)
    c, trace = fly(Path(parse_path("0.9,r88,0.6")), v, t_max=120)
    assert c.kind == "done"
    phases = [p for _, p, *_ in trace]
    assert phases.index("go1") < phases.index("turn2") < phases.index("go3")
    turn = [y for _, p, _, _, y in trace if p == "turn2"]
    steps = [math.atan2(math.sin(b - a), math.cos(b - a)) for a, b in zip(turn, turn[1:])]
    assert min(steps) > -1e-3 and abs(sum(steps) - math.radians(88)) < math.radians(8)   # clockwise only
    # corner at (0.9, 0), then 0.6 m to the right of north: east
    cn, ce = 0.9 + 0.6 * math.cos(math.radians(88)), 0.6 * math.sin(math.radians(88))
    assert math.hypot(v.n - cn, v.e - ce) < 0.06


def test_path_left_turn_is_counter_clockwise():
    v = Vehicle(yaw=0.0)
    c, trace = fly(Path(parse_path("l90")), v)
    assert c.kind == "done"
    turn = [y for _, p, _, _, y in trace if p == "turn1"]
    steps = [math.atan2(math.sin(b - a), math.cos(b - a)) for a, b in zip(turn, turn[1:])]
    assert max(steps) < 1e-3 and abs(v.yaw + math.pi / 2) < math.radians(5)


def test_path_holds_the_start_height_and_aborts_a_stuck_leg():
    v = Vehicle(z_drift=0.1)
    c, _ = fly(Path(parse_path("0.5")), v)
    assert c.kind == "done" and abs(v.up - 0.5) < 0.12

    class Stuck(Vehicle):
        def step(self, cmd, dt):
            pass

    c, trace = fly(Path(parse_path("0.5"), phase_timeout_s=5.0), Stuck())
    assert c.kind == "abort" and "go1" in c.reason and trace[-1][0] < 6.0


def test_plan_down_leg_is_a_height_above_the_floor():
    assert plan_legs({"legs": [{"go": 0.9}, {"down": 0.2}]}) == [("go", 0.9), ("down", 0.2)]
    for bad in ({"legs": [{"down": 0}]}, {"legs": [{"down": 0.03}]}, {"legs": [{"down": 1.5}]}):
        try:
            plan_legs(bad)
        except ValueError:
            continue
        raise AssertionError(f"accepted {bad!r}")


def test_path_down_descends_on_the_spot_and_then_holds_the_new_height():
    v = Vehicle(yaw=math.radians(15))
    v.up = 1.0
    c, trace = fly(Path(plan_legs({"legs": [{"go": 0.5}, {"down": 0.2}]})), v, t_max=60)
    assert c.kind == "done"
    assert abs(v.up - 0.2) < 0.05
    end = (0.5 * math.cos(math.radians(15)), 0.5 * math.sin(math.radians(15)))
    assert math.hypot(v.n - end[0], v.e - end[1]) < 0.06          # stayed over the end point while descending
    downs = [(n, e) for _, p, n, e, _ in trace if p == "down2"]
    assert downs and max(math.hypot(n - end[0], e - end[1]) for n, e in downs) < 0.08


def test_path_down_is_slow():
    v = Vehicle()
    v.up = 1.0
    m = Path(plan_legs({"legs": [{"down": 0.2}]}))
    c = m.step(0.0, v.telem())
    assert c.v[2] == -m.gains.vz_down_max         # clamped: 0.8 m below would ask for more


def test_path_holds_height_against_a_vertical_speed_bias_like_the_xiao_flights():
    # with the XIAO on board the vehicle's vertical speed estimate reads 0.08-0.27 m/s too low (2026-12-04/05):
    # its own velocity loop then climbs about that fast while "holding" vz = 0. Model it as a steady climb.
    v = Vehicle(z_drift=0.27)
    v.up = 0.8
    c, trace = fly(Path(plan_legs({"legs": [{"go": 0.9}, {"down": 0.2}]})), v, t_max=60)
    assert c.kind == "done", c.reason
    assert abs(v.up - 0.2) < 0.05


def test_path_down_does_not_overshoot_into_the_floor():
    for bias in (0.0, 0.15, 0.27):
        v = Vehicle(z_drift=bias)
        v.up = 1.0
        m = Path(plan_legs({"legs": [{"go": 0.9}, {"down": 0.2}]}))
        t, low = 0.0, 9.0
        while True:
            c = m.step(t, v.telem())
            if c.kind != "vel":
                break
            v.step(c.v, 0.02)
            t += 0.02
            low = min(low, v.up)
        assert c.kind == "done" and low > 0.12, (bias, low)


def test_path_down_stops_near_its_height_with_a_slow_vehicle():
    # 2026-12-05 11:31: down 0.2 from 0.75 m went on to 0.10 m (the too-low guard landed it). Model the vertical
    # response as a 0.5 s lag with 0.2 s delay and the XIAO bias.
    for bias in (0.0, 0.2):
        v = Vehicle(z_drift=bias, tau_z=0.5, delay=0.2)
        v.up = 0.75
        m = Path(plan_legs({"legs": [{"go": 0.9}, {"down": 0.2}]}))
        t, low = 0.0, 9.0
        while True:
            c = m.step(t, v.telem())
            if c.kind != "vel":
                break
            v.step(c.v, 0.02)
            t += 0.02
            if c.phase == "down2":
                low = min(low, v.up)
        assert c.kind == "done" and low > 0.16, (bias, low)


def fly_down(v, legs, t_max=40.0):
    """Fly a plan; return (end command, lowest height in the down leg, seconds spent in it)."""
    m = Path(plan_legs({"legs": legs}))
    t, low, t_down = 0.0, 9.0, 0.0
    while t < t_max:
        c = m.step(t, v.telem())
        if c.kind != "vel":
            return c, low, t_down
        if c.phase.startswith("down"):
            low, t_down = min(low, v.up), t_down + 0.02
        v.step(c.v, 0.02)
        t += 0.02
    raise AssertionError("mission did not finish")


def fading_bias(h):
    # 2026-12-05 11:35: commanded minus real climb rate was about 0.15 m/s above 0.5 m and about 0 below 0.15 m
    return 0.15 * max(0.0, min(1.0, (h - 0.15) / 0.35))


def test_path_down_with_a_bias_that_fades_near_the_floor_stops_above_the_guard_and_ends_soon():
    # the integral learned in the level legs (-0.15) is wrong near the floor; at 11:35 it took the craft to 0.09 m
    # and the leg bobbed for 14 s
    for tau_z, delay in ((0.0, 0.0), (0.5, 0.2)):
        v = Vehicle(drift_at=fading_bias, tau_z=tau_z, delay=delay)
        v.up = 0.55
        c, low, t_down = fly_down(v, [{"go": 0.9}, {"down": 0.2}])
        assert c.kind == "done", c.reason
        assert low > 0.12 and t_down < 6.0, (tau_z, low, t_down)


def test_path_down_ends_once_at_or_below_its_height():
    # a vehicle that keeps sinking past the height: the leg still ends (the caller lands from there)
    v = Vehicle(z_drift=-0.2)   # crosses the +-0.04 band faster than the 0.5 s dwell
    v.up = 0.5
    m = Path(plan_legs({"legs": [{"down": 0.2}]}))
    m._zi = 0.0
    t = 0.0
    while t < 20:
        c = m.step(t, v.telem())
        if c.kind != "vel":
            break
        v.step(c.v, 0.02)
        t += 0.02
    assert c.kind == "done" and v.up > 0.1, (c, v.up)
