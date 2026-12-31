"""The cases of docs/SIMULATION_PLAN.ja.md that need no vehicle: each test carries the number of its case. M: positions from the map,
V: pictures and laps, W: the range to the floor, D: the landing, X: two faults at once."""
from types import SimpleNamespace

import numpy as np
import pytest

from stampfly_fpv import gate_corners as GC, room_positions as RP
from stampfly_fpv.gate_filter import N, State, body_rot, camera_rot
from stampfly_fpv.gate_tracker import GateTracker
from stampfly_fpv.landing import LandPhase
from stampfly_fpv.runner import GatePhase, Limits
from test_gate_filter import CFG, hovering
from test_gate_tracker import Frames
from test_runner import fly_policy

HOME, HOVER, BAD = (-0.8, 0.6), 0.8, (np.nan, np.inf, -np.inf)


# ------------------------------------------------------------------------------------------------ M: positions from the map
class Map:
    """The flight tool's receiver before a filter that hovers, sure of itself to sd [m]. Every picture is 0.1 s old when it is heard."""

    def __init__(self, at=(-0.40, 0.0, 0.0), sd=0.003, now=100.0):
        self.f, self.now = hovering(list(at), sd=sd), now
        self.t0 = now - 0.1                                      # the filter's time 0
        self.heard = []
        tracker = SimpleNamespace(position=lambda t, p: self.heard.append(t) or self.f.position(t - self.t0, p))
        self.room = RP.RoomPositions("127.0.0.1:0", SimpleNamespace(captured=lambda t: t), tracker, clock=lambda: self.now)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.room.close()

    def cam(self, off):
        return self.f.x[:3] + off + body_rot(0, 0, 0) @ self.f.off

    def say(self, p, number=7, taken=None, inliers=50):
        self.room.handle(RP.pack(self.t0 if taken is None else taken, number, p, inliers))

    def all(self):
        f = self.f
        return [f.x, f.C, np.array([f.t, f.last_fix, f.last_map, f.map_until, f.map_at[0], *f.map_at[1]]), np.array([t for t, _ in f.no_map]),
                np.array([r for _, r in f.no_map]), np.array(f.fixes, float)]


def same(a, b):
    return all(x.shape == y.shape and np.array_equal(x, y) for x, y in zip(a, b))


def test_M01_M02_one_picture_heard_three_times_is_one():
    wrong = np.array([-0.30, 0.0, 0.0])
    for numbers in ((7, 7, 7), (7, 8, 9)):                       # M02: another number, the same picture all the same
        with Map() as one, Map() as three:
            p = one.cam(wrong)
            one.say(p)
            for n in numbers:
                three.say(p, n)
            assert same(one.all(), three.all()) and three.room.again == 2
            assert abs(three.f.x[0] + 0.40) < 0.01


@pytest.mark.parametrize("axis", [0, 1, 2])
@pytest.mark.parametrize("bad", BAD)
def test_M03_what_is_no_number_changes_nothing(axis, bad):
    with Map(sd=0.02) as m:
        x, C = m.f.x.copy(), m.f.C.copy()
        p = m.cam(np.zeros(3))
        q = p.copy()
        q[axis] = bad
        m.say(q)
        assert np.array_equal(m.f.x, x) and np.array_equal(m.f.C, C) and not m.heard and m.room.bad == 1
        m.say(p, 8, m.t0 - 0.01)
        assert m.room.taken == 1 and np.isfinite(m.f.x).all() and np.isfinite(m.f.C).all() and m.f.ready


def test_M04_how_old_a_picture_may_be():
    with Map() as m:
        for d, taken in ((-2.001, False), (-2.0, False), (-1.999, True), (0.049, True), (0.05, True), (0.051, False)):
            before = len(m.heard)
            m.say(m.cam(np.zeros(3)), 1, m.now + d)
            assert (len(m.heard) > before) == taken, d


def test_M05_how_many_points_have_to_agree():
    with Map(sd=0.02) as m:
        for i, n in enumerate((29, 30, 31)):
            m.say(m.cam(np.zeros(3)), i, m.t0 - 0.01 * i, n)
        assert m.room.weak == 1 and len(m.heard) == 2


def test_M07_three_that_are_wrong_each_its_own_way_do_not_move_it():
    with Map() as m:
        for i in range(3):
            m.say(m.cam(0.30 * np.eye(3)[i]), i, m.t0 - 0.01 * (3 - i))
        assert len(m.heard) == 3 and np.abs(m.f.x[:3] - [-0.40, 0.0, 0.0]).max() < 0.02


def test_M08_a_late_position_does_not_draw_it_back():
    f = hovering([-0.60, 0.0, 0.0])
    f.x[0], f.x[3], f.t = -0.60 + 0.036, 0.3, 0.12
    f.position(0.0, np.array([-0.60, 0.0, 0.0]) + body_rot(0, 0, 0) @ f.off)
    assert f.fixes[-1][1] < 1e-12 and np.abs(f.x[:3] - [-0.564, 0.0, 0.0]).max() < 1e-9 and f.x[3] == pytest.approx(0.3)


# ------------------------------------------------------------------------------------------------ V: pictures and laps
class Scene:
    """A vehicle that stands in the air at `at`, its real tracker and filter, and a camera that sees the corners, 30 pictures a second,
    0.03 s old. hold(t): whether the picture taken at t is held up until release(); blind(t): whether it shows no corner."""

    def __init__(self, at=(-1.05, 0.0, 0.0), late=0.03):
        self.at, self.late, self.now, self.k, self.fr = np.array(at), late, 0.0, 0, Frames()
        self.hold = self.blind = lambda t: False
        self.held = []
        self.tr = GateTracker(CFG, lambda img: img, self.fr, clock=lambda: self.now)
        self.telem = SimpleNamespace(att=[0.0, 0.0, 0.0], vel=[0.0, 0.0, 0.001], gyro=[0.0, 0.0, 0.0], pos=[0.0, 0.0, -0.779], tof_bottom_mm=0,
                                     state_name="FLYING", stick_inhibit=False)
        Rb = body_rot(0, 0, 0)
        uv, z = GC.project(self.tr.filter.P, self.at + Rb @ self.tr.filter.off, Rb @ camera_rot(-0.09, 0.0), CFG["camera"])
        self.uv, self.conf = uv, ((z > 0.05) & (uv > 0).all(1) & (uv < [639, 479]).all(1)).astype(float)

    def picture(self, t):
        self.fr.new = (t, int(round(30 * t)), (self.uv, self.conf * (not self.blind(t))))
        self.tr.look()

    def step(self, dt=0.02):
        self.now += dt
        self.tr.telemetry(self.telem)
        while (self.k + 1) / 30 + self.late <= self.now:
            self.k += 1
            self.held.append(self.k / 30) if self.hold(self.k / 30) else self.picture(self.k / 30)

    def found(self):
        while self.now < 2.0:
            self.step()
        s = self.tr.state()
        assert s is not None and np.abs(s.p - self.at).max() < 0.02
        return self


class Pilot:
    """Always nose down: forward."""
    OUT, hover, mirror, blind, lift = (0.8, 0.0, -0.5, 0.0), 0.8, False, 0.0, 0.0

    def __init__(self):
        self.asked, self.act_hist = 0, np.zeros((4, 4))

    def reset(self, hover):
        self.hover = hover

    def act(self, *_):
        self.asked += 1
        return np.array(self.OUT)


def gate_phase(sc, **k):
    return GatePhase(Pilot(), sc.tr, HOVER, 15.0, CFG["course"]["gate_inner"] / 2, **k)


def test_V01_one_picture_left_out_is_no_reason_to_wait():
    sc = Scene().found()
    f, gone = gate_phase(sc, wait=0.3), sc.k + 3
    sc.hold = lambda t: abs(t - gone / 30) < 1e-6
    for _ in range(25):
        sc.step()
        assert f.step(sc.now, sc.telem)[:2] == ("sticks", Pilot.OUT)
    assert f.waits == 0 and sc.held and sc.tr.filter.t > gone / 30


def stopped(sc, f):
    """The pictures stop now; on until it waits."""
    last = sc.k / 30
    sc.hold = lambda t: t > last + 1e-6
    while f.waiting is None:
        sc.step()
        kind, out, _ = f.step(sc.now, sc.telem)
        gap = sc.now - sc.tr.filter.t
        assert kind == "sticks" and (f.waiting is None) == (gap < 0.3) and gap < 0.35
    return last


def test_V02_without_pictures_it_stops_and_the_policy_does_not_fly_on():
    sc = Scene().found()
    f = gate_phase(sc, wait=0.3)
    f.step(sc.now, sc.telem)
    stopped(sc, f)
    place, asked = f.waiting.copy(), f.pilot.asked
    for _ in range(50):
        sc.step()
        kind, out, _ = f.step(sc.now, sc.telem)
        assert kind == "sticks" and out != Pilot.OUT and abs(out[2]) < 0.1 and np.isfinite(out).all()
    assert np.array_equal(f.waiting, place) and f.pilot.asked == asked and np.abs(place - sc.at[:2]).max() < 0.05


def test_V03_without_pictures_for_three_seconds_it_ends_and_a_late_one_does_not_start_it_again():
    sc = Scene().found()
    f = gate_phase(sc, wait=0.3)
    f.step(sc.now, sc.telem)
    last, sent, late = stopped(sc, f), [], []
    link = SimpleNamespace(telem=sc.telem, set_sticks=lambda *s: sent.append(s))

    def sleep(_):
        sc.step()
        if sc.now > last + 2.5 and not late:                  # the first of those held up, 2.5 s old
            late.append(sc.held[0])
            sc.picture(sc.held[0])
            assert sc.tr.filter.t == sc.held[0]
    why, n = fly_policy.run_phase(f, link, SimpleNamespace(row=lambda *_: None), lambda t: None, lambda: False, clock=lambda: sc.now, sleep=sleep)
    assert why.startswith("no picture for") and 3.0 < sc.now - sc.tr.filter.t < 3.03 and n == len(sent)
    assert late and all(s != Pilot.OUT for s in sent)


def test_V04_old_pictures_do_not_end_the_wait_a_new_one_does():
    sc = Scene().found()
    f = gate_phase(sc, wait=0.3)
    f.step(sc.now, sc.telem)
    last = stopped(sc, f)
    while sc.now < last + 0.8:
        sc.step()
        f.step(sc.now, sc.telem)
    old = [t for t in sc.held if t < sc.now - 0.35]
    for t in old:
        sc.picture(t)
        f.step(sc.now, sc.telem)
        assert f.waiting is not None and sc.now - sc.tr.filter.t >= 0.3
    sc.picture(sc.held[-1])
    kind, out, _ = f.step(sc.now, sc.telem)
    assert f.waiting is None and out == Pilot.OUT


def test_V05_pictures_without_a_corner_end_it():
    sc = Scene((-1.0, 0.0, 0.0)).found()
    f, t0 = gate_phase(sc, wait=None, max_blind=0.5), sc.now
    sc.blind = lambda t: t > t0
    while True:
        sc.step()
        kind, out, info = f.step(sc.now, sc.telem)
        if kind == "end":
            break
        assert info["frame_age"] <= 0.5 and sc.now < t0 + 1.0
    assert out.startswith("no corner for") and info["frame_age"] > 0.5 and sc.now - sc.tr.filter.t < 0.1


def path(f, at, **k):
    """The phase along these places of the filter, 20 ms apart."""
    out = []
    for i, p in enumerate(at):
        f.tracker.s = State(np.array(p, float), np.array([0.5, 0.0, 0.0]), 0.0, np.full(N, 0.01), 0.02)
        out.append(f.step(10.0 + 0.02 * i, SimpleNamespace(state_name="FLYING", stick_inhibit=False, att=[0, 0, 0], gyro=[0, 0, 0])))
    return out


def laps(**k):
    tr = SimpleNamespace(n=0, s=None, filter=SimpleNamespace(used=8, go_on=False, t=0.0), half=0.205)
    tr.state = lambda now: tr.s
    return GatePhase(Pilot(), tr, HOVER, 15.0, 0.205, laps=3, **k)


def test_V08_to_and_fro_in_the_opening_is_one_pass():
    f = laps()
    out = path(f, [(u, 0, 0) for u in (-0.2, 0.02, -0.03, 0.02)])
    assert f.passes == 1 and all(kind == "sticks" for kind, *_ in out)


@pytest.mark.parametrize("axis", [1, 2])
@pytest.mark.parametrize("sign", [-1, 1])
def test_V09_a_pass_is_one_through_the_opening(axis, sign):
    for off, passed in ((0.204, True), (0.205, False), (0.206, False)):
        f, p = laps(), np.zeros(3)
        p[axis] = sign * off
        kind, why, _ = path(f, [(-0.3, 0, 0), p])[-1]
        assert (kind, f.passes) == (("sticks", 1) if passed else ("end", 0)), off
        assert passed or why.startswith("past the gate")


# ------------------------------------------------------------------------------------------------ W: the range to the floor
def ranges(tof, until=2.0, before=0.8):
    """What Limits says with the vehicle at 0.8 m by its own estimate and these ranges [m] from t = 0 on; and when."""
    li = Limits()
    for i in range(-50, int(until * 1000), 1):
        t = i / 1000
        why = li(t, SimpleNamespace(tof_bottom_mm=1000 * (tof(t) if t >= 0 else before), pos=[0, 0, -0.8], att=(0.0, 0.0, 0.0)))
        if why:
            return why, t
    return None, None


def test_W06_a_short_wrong_range_is_not_too_low():
    assert ranges(lambda t: 0.05 if t < 0.3 else 0.8) == (None, None)


def test_W07_no_range_for_long_ends_it():
    why, t = ranges(lambda t: 0.0)
    assert why.startswith("no range") and t == pytest.approx(0.8, abs=0.0021)
    assert ranges(lambda t: 0.0 if t < 0.798 else 0.8) == (None, None)


def test_W08_higher_than_it_thinks_ends_it():
    why, t = ranges(lambda t: 1.2)
    assert why.startswith("higher than it thinks") and t == pytest.approx(0.3, abs=0.0011)
    assert ranges(lambda t: 1.2 if t < 0.299 else 0.8) == (None, None)


# ------------------------------------------------------------------------------------------------ D: the landing
class Down:
    """LandPhase over its place, 0.8 m up, corners in view."""

    def __init__(self, up=0.8, look=True, off=(0.0, 0.0), v=(0.0, 0.0, 0.0)):
        self.s = SimpleNamespace(p=np.array([HOME[0] + off[0], HOME[1] + off[1], 0.779 - up]), v=np.array(v, float), yaw=0.0, age=0.02)
        self.f = LandPhase(SimpleNamespace(n=0, state=lambda now: self.s, filter=SimpleNamespace(used=8)), HOVER, HOME, 0.779, look=look)
        self.telem = SimpleNamespace(tof_bottom_mm=0, state_name="FLYING", stick_inhibit=False)

    def up(self, h):
        self.s.p = np.array([*self.s.p[:2], 0.779 - h])

    def step(self, t):
        kind, out, _ = self.f.step(t, self.telem)
        assert kind == "end" or np.isfinite(out).all()
        return kind, out


def test_D01_down_only_over_the_place_and_slow():
    for d, v, down in ((0.119, 0.249, True), (0.12, 0.0, False), (0.121, 0.0, False), (0.0, 0.25, False), (0.0, 0.251, False), (0.119, 0.0, True), (0.0, 0.249, True)):
        x = Down(v=(0.0, v, 0.0))
        x.f.home, x.s.p[:2] = np.zeros(2), (0.0, d)              # (0.12 exactly, not 0.12 less a rounding)
        x.step(0.0)
        assert (x.f.down is not None) == down, (d, v)


def test_D02_carried_off_it_goes_back_before_it_comes_down():
    x = Down()
    x.step(0.0)
    assert x.f.down is not None
    x.up(0.5)
    x.s.p[1] = HOME[1] + 0.19
    x.step(0.02)
    assert x.f.down is None and x.f.level == x.s.p[2]
    x.s.p[1] = HOME[1] + 0.13
    for i in range(20):
        x.step(0.04 + 0.02 * i)
        assert x.f.down is None and x.f.level == pytest.approx(0.779 - 0.5)
    x.s.p[1] = HOME[1] + 0.11
    x.step(0.5)
    assert x.f.down is not None


def test_D03_D04_X02_what_the_vehicle_says_ends_it_at_once():
    for up in (0.5, 0.14):                                       # X02: also when it has just come down
        for told, why in ((dict(stick_inhibit=True), "stick mode ended"), (dict(state_name="LANDING"), "left FLYING")):
            x = Down()
            assert x.step(0.0)[0] == "sticks" and x.f.down is not None
            x.up(up)
            x.telem.tof_bottom_mm = 1000 * up
            x.telem.__dict__.update(told)
            kind, out = x.step(0.02)
            assert kind == "end" and out.startswith(why)


def test_D05_without_corners_for_three_seconds_it_ends():
    x = Down()
    x.s.age = 5.0
    for t in (0.0, 1.0, 2.0, 2.999, 3.0):
        assert x.step(t)[0] == "sticks", t
    kind, out = x.step(3.001)
    assert kind == "end" and out.startswith("no corner for")


def test_D07_a_range_that_contradicts_the_height_is_not_home():
    x = Down()
    x.step(0.0)
    x.up(0.14)
    x.telem.tof_bottom_mm = 400
    kind, out = x.step(0.02)
    assert kind == "end" and out != "down at home" and "the range is 0.40 m" in out


def test_D08_the_last_bit_by_the_range():
    x = Down()
    x.step(0.0)
    x.up(0.17)
    x.telem.tof_bottom_mm = 140
    assert x.step(0.02) == ("end", "down at home")


@pytest.mark.parametrize("hz", [25, 50, 100])
def test_D09_what_it_adds_up_is_time(hz):
    x = Down(v=(0.0, 0.0, 0.2))                                  # 0.3 m/s down wanted
    for i in range(hz + 1):
        assert x.step(i / hz)[0] == "sticks"
    assert x.f.sum == pytest.approx([0.0, 0.0, 0.1], abs=1e-9)
    y = Down(v=(-0.1, -0.1, 0.3))
    for i in range(hz + 1):
        y.step(i / hz)
    assert y.f.sum == pytest.approx([0.1, 0.1, 0.0], abs=1e-9)


def test_D10_a_throttle_at_its_limit_because_of_the_tilt_adds_nothing():
    x = Down(v=(-9.81 * np.tan(0.29) / 2.5, 0.0, 0.3 + (0.98 / HOVER - 1) * 9.81 / 5.0))
    x.f.down = 0.0
    for i in range(10):
        kind, out = x.step(0.02 * i)
        assert out[0] == 1.0 and 0.2899 < abs(out[2]) * np.radians(30.0) < 0.3001
    assert x.f.sum[2] == 0.0


# ------------------------------------------------------------------------------------------------ X: two at once
def test_X01_with_the_link_cut_while_it_waits_nothing_more_is_sent():
    sc = Scene().found()
    f = gate_phase(sc, wait=0.3)
    f.step(sc.now, sc.telem)
    stopped(sc, f)
    cut, sent, tried = sc.now + 0.5, [], []

    def sticks(*s):
        tried.append(sc.now)
        if sc.now < cut:
            sent.append(sc.now)
    fly_policy.run_phase(f, SimpleNamespace(telem=sc.telem, set_sticks=sticks), SimpleNamespace(row=lambda *_: None), lambda t: None, lambda: False,
                         clock=lambda: sc.now, sleep=lambda _: sc.step())
    assert sent and max(sent) < cut < max(tried) < sc.now + 1e-9 and f.waiting is not None


class Landing(Scene):
    """Down over a place in front of the gate, with the real filter and the map's receiver."""

    def __init__(self, at=(-1.05, 0.2, 0.0)):
        super().__init__(at)
        self.found()
        self.f = LandPhase(self.tr, HOVER, at[:2], self.tr.filter.hgate, look=True)
        self.room = RP.RoomPositions("127.0.0.1:0", SimpleNamespace(captured=lambda t: t), self.tr, clock=lambda: self.now)

    def here(self, t, p=None):
        return RP.pack(t, 1, self.at + body_rot(0, 0, 0) @ self.tr.filter.off if p is None else p, 50)


def test_X03_the_same_position_again_and_again_does_not_keep_it_coming_down():
    ends = []
    for again in (False, True):
        sc = Landing()
        t0 = sc.now
        sc.blind = lambda t, gone=t0: t > gone
        while sc.now < t0 + 0.15:                              # (with corners of a moment ago the map tells where the gate is, not the vehicle)
            sc.step()
        t0 = sc.now
        said = sc.here(t0)
        sc.room.handle(said)
        assert sc.room.taken == 1 and sc.f.step(sc.now, sc.telem)[0] == "sticks" and sc.f.down is not None
        fix = sc.tr.filter.last_fix
        assert fix == pytest.approx(t0)
        while True:
            sc.step()
            if again and sc.now < t0 + 0.5:
                sc.room.handle(said)
            assert sc.tr.filter.last_fix == fix
            kind, out, _ = sc.f.step(sc.now, sc.telem)
            if kind == "end":
                break
        assert out.startswith("no corner for") and 3.0 < sc.now - t0 < 3.03
        ends.append(sc.now)
        sc.room.close()
    assert ends[0] == ends[1]


@pytest.mark.parametrize("bad", BAD)
def test_X05_a_position_that_is_no_number_among_good_corners_changes_no_order(bad):
    runs = []
    for order in ("corners alone", "map first", "corners first"):
        sc, out = Landing(), []
        real = sc.picture

        def picture(t, sc=sc, order=order, real=real):
            q = sc.at.copy()
            q[int(round(30 * t)) % 3] = bad
            if order == "map first":
                sc.room.handle(sc.here(t, q))
            real(t)
            if order == "corners first":
                sc.room.handle(sc.here(t, q))
        sc.picture = picture
        for _ in range(50):
            sc.step()
            kind, s, _ = sc.f.step(sc.now, sc.telem)
            assert kind == "sticks" and np.isfinite(s).all()
            out.append(s)
        assert sc.room.bad >= 25 or order == "corners alone"
        sc.room.close()
        runs.append(out)
    assert runs[0] == runs[1] == runs[2]


@pytest.mark.parametrize("careful", [False, True])
def test_V02_without_pictures_it_still_knows_its_height(careful):
    """On the firmware it sank to the floor while it waited, with a filter that is not `careful`: that went on at the climb rate of the last
    picture and saw nothing of what the vehicle measured."""
    sc = Scene().found()
    sc.tr.filter.careful = careful
    last = sc.k / 30
    sc.hold = lambda t: t > last + 1e-6
    for i in range(75):                                          # 1.5 s, sinking at 0.3 m/s
        sc.telem.vel, sc.telem.pos = [0.0, 0.0, 0.3], [0.0, 0.0, -0.779 + 0.006 * i]
        sc.step()
    s = sc.tr.state()
    assert s.p[2] == pytest.approx(0.44, abs=0.08) and s.v[2] == pytest.approx(0.3, abs=0.08)


def test_M08_a_position_newer_than_the_last_picture_is_held_against_where_it_has_come_to():
    """Without pictures for 0.8 s, flying at 0.5 m/s, right positions 10 times a second: they were refused, for the place of the last picture."""
    sc = Scene().found()
    last = sc.k / 30
    sc.hold, u, off = (lambda t: t > last + 1e-6), -1.05, body_rot(0, 0, 0) @ sc.tr.filter.off
    n = 0
    for i in range(40):
        sc.telem.vel, sc.telem.att = [0.5, 0.0, 0.0], [0.0, 0.0, 0.0]
        sc.step()
        u += 0.01
        if i % 5 == 4:
            n += bool(sc.tr.position(sc.now, np.array([u, 0.0, 0.0]) + off))
    s = sc.tr.state()
    assert n == 8 and abs(s.p[0] - u) < 0.05 and np.abs(s.p[1:]).max() < 0.03


def higher(tool, own=0.54, tof=1.06, careful=True, seconds=1.0):
    """What Limits says of a vehicle that takes itself for `own` m high over a range of `tof`, while the flight tool's filter says `tool`."""
    s = SimpleNamespace(p=np.array([-0.7, 0.4, 0.95 - tool])) if tool else None
    tr = SimpleNamespace(state=lambda *_: s, filter=SimpleNamespace(over_stand=lambda *_: False, hgate=0.95, careful=careful))
    li, tm = Limits(tr), SimpleNamespace(tof_bottom_mm=1000 * tof, pos=[0, 0, -own], att=(0.0, 0.0, 0.0))
    li(-0.02, SimpleNamespace(tof_bottom_mm=1000 * own, pos=[0, 0, -own], att=(0.0, 0.0, 0.0)))
    return next((why for i in range(int(seconds * 50)) if (why := li(0.02 * i, tm))), None)


def test_a_flight_is_not_ended_for_the_vehicles_wrong_height_while_the_filter_that_flies_it_has_it_right():
    """15 of 16 simulated flights that were ended for a height had the filter right within 0.1 m and only the vehicle's own estimate wrong
    (2026-12-31); so had the third real flight on the corners."""
    assert higher(1.06) is None and higher(0.95) is None
    assert higher(0.60).startswith("higher than it thinks")                       # neither knows
    assert higher(None).startswith("higher than it thinks")
    assert higher(1.06, careful=False).startswith("higher than it thinks")        # a guided flight is held at the vehicle's own height
    assert higher(1.55, own=1.0, tof=1.55).startswith("too high")                 # and the ceiling is the ceiling
