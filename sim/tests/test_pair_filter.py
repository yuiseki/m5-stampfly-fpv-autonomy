"""The gate filter with two gates side by side: the corner network gives one corner of each kind, of whichever gate."""
import itertools
import math
from types import SimpleNamespace

import numpy as np
import pytest

from stampfly_fpv import config, gate_corners as GC
from stampfly_fpv.gate_filter import PSI, GateFilter, body_rot, camera_rot
from stampfly_fpv.pair_filter import PairFilter, make_filter
from stampfly_fpv.runner import GatePhase, Limits

CFG = config.load(overrides=["setup=pair_corners", "course.pair.side=1", "course.put_down=[-1.05,0.15]", "randomize.stand=null"])      # as in the room: the second to the right
PAIR, CAM = CFG["course"]["pair"], CFG["camera"]
FRONT = GC.corner_points(CFG["course"])
REAR = FRONT * [-1.0, -1.0, 1.0]
SECOND = np.array([0.0, PAIR["apart"], PAIR["drop"]])
H1 = CFG["course"]["table"]["height"] + CFG["course"]["gate_inner"] / 2 + CFG["course"]["gate_border"] + PAIR["drop"]
LEG, TURN, OUT = 1.2, 2.2, 0.45         # [s] through a gate, round to the next; [m] how far beyond the gates it turns


def truth(t):
    """Out through the first, round to the right, back through the second, and round again: place (first gate's frame), heading."""
    lap = 2 * (LEG + TURN)
    n, t = int(t // lap), t % lap
    second = t >= LEG + TURN
    t = t - (LEG + TURN) * second
    r = PAIR["apart"] / 2
    if t < LEG:
        u, v, yaw = -OUT + 2 * OUT * t / LEG, 0.0, 0.0
    else:
        a = math.pi * (t - LEG) / TURN
        u, v = OUT + r * math.sin(a), r - r * math.cos(a)
        yaw = min(2 * a, math.pi)                                       # the nose comes round first, to have the next gate in view
    w = PAIR["drop"] * (0.5 - 0.5 * math.cos(math.pi * np.clip(v / PAIR["apart"], 0, 1)))
    if second:
        u, v, yaw = -u, PAIR["apart"] - v, yaw + math.pi
        w = PAIR["drop"] - w
    return np.array([u, v, w]), yaw + 2 * math.pi * n


class Laps:
    """Pictures and telemetry of that way. mix: how often a corner seen on both gates is the farther one's."""

    def __init__(self, seed=0, mix=0.3, wrong=0.05, noise=2.0):
        self.rng, self.mix, self.wrong, self.noise = np.random.default_rng(seed), mix, wrong, noise
        self.f = make_filter(CFG)
        self.f.use_velocity = True
        x = np.zeros(14)
        p, yaw = truth(0.0)
        x[:3], x[9] = p, 0.8
        x[7], x[8] = math.radians(-8), 0.0
        self.f.x, self.f.C, self.f.t = x, np.diag(np.full(14, 0.05) ** 2), 0.0
        self.f.last_fix, self.f.go_on, self.f.mount_known, self.f.locked = 0.0, True, (x[7], 0.0), True

    def telemetry(self, t):
        d = 0.01
        (p, yaw), (a, _), (b, _) = truth(t), truth(t - d), truth(t + d)
        v, acc = (b - a) / (2 * d), (b - 2 * p + a) / d ** 2
        push = np.clip(acc[:2] + 1.1 * v[:2], -4, 4)
        c, s = math.cos(yaw), math.sin(yaw)
        fwd, right = c * push[0] + s * push[1], -s * push[0] + c * push[1]
        self.att = np.array([math.atan2(right, 9.81), -math.atan2(fwd, 9.81), yaw])
        vel = np.r_[0.8 * v[:2], v[2]] + self.rng.normal(0, 0.04, 3)
        h = H1 - p[2]
        under = self.f.hgate - self.f.x[2] - h                         # (a floor without anything on it)
        self.f.telemetry(t, self.att, vel, h, tof=h)
        return under

    def corners(self, t):
        p, yaw = truth(t)
        R = body_rot(self.att[0], self.att[1], yaw)
        cam = p + R @ np.asarray(CFG["vehicle"]["camera"]["position"])
        seen = []
        for o in (np.zeros(3), SECOND):
            P = (FRONT if cam[0] < 0 else REAR) + o
            uv, z = GC.project(P, cam, R @ camera_rot(math.radians(-8), 0.0), CAM)
            ok = (z > 0.1) & (uv > 10).all(1) & (uv < [629, 469]).all(1)
            seen.append((uv, ok, np.linalg.norm(o - cam)))
        near, far = sorted(seen, key=lambda q: q[2])
        uv, use = near[0].copy(), near[1].copy()
        other = far[1] & (~near[1] | (self.rng.random(8) < self.mix))
        uv[other], use[other] = far[0][other], True
        uv = uv + self.rng.normal(0, self.noise, uv.shape)
        bad = self.rng.random(8) < self.wrong
        uv[bad] = self.rng.uniform([0, 0], [640, 480], (bad.sum(), 2))
        return uv, use | bad

    def run(self, laps, mixed=None):
        out, t, n, was = [], 0.0, 0, -1.0
        while t < laps * 2 * (LEG + TURN):
            t += 0.02
            self.telemetry(t)
            uv, use = self.corners(t)
            self.f.frame(t, uv, use)
            s = self.f.state(t)
            if was < -0.1 and s.p[0] >= 0:                                # as the flight tool does when it has passed
                self.f.next_gate()
                n, was = n + 1, 0.0
                s = self.f.state(t)
            was = s.p[0] if s.p[0] < was else was
            out.append(np.r_[t, self.f.in_first(s.p) - truth(t)[0], n])
        return np.array(out)


def test_the_setup_decides_which_filter_it_is():
    assert isinstance(make_filter(CFG), PairFilter)
    assert type(make_filter(config.load(overrides=["setup=loop_corners"]))) is GateFilter


def test_the_first_gate_is_the_higher_one_and_what_it_stands_on_counts():
    f = make_filter(CFG)
    assert f.hgate == pytest.approx(H1)
    assert f.top_at(0.1, 0.0) == pytest.approx(CFG["course"]["table"]["height"] + PAIR["drop"])
    assert f.top_at(0.1, PAIR["apart"]) == pytest.approx(CFG["course"]["table"]["height"])
    assert f.over_stand(0.0, 0.0, PAIR["apart"]) and not f.over_stand(0.0, -0.1, PAIR["apart"] / 2)


def test_going_on_to_the_next_gate_changes_the_frame_and_not_the_place():
    L = Laps()
    L.telemetry(0.02)
    f = L.f
    f.x[:6] = [0.02, 0.05, -0.03, 0.7, 0.1, 0.05]
    f.C[0, 1] = f.C[1, 0] = 0.0005
    f.C[0, 2] = f.C[2, 0] = 0.0004
    before, high, where = f.state(0.02), f.hgate - f.x[2], f.in_first(f.x[:3])
    f.next_gate()
    after = f.state(0.02)
    assert after.p[:2] == pytest.approx([-before.p[0], PAIR["apart"] - before.p[1]], abs=1e-9)
    assert after.v == pytest.approx([-before.v[0], -before.v[1], before.v[2]], abs=1e-9)
    assert abs(math.remainder(after.yaw - before.yaw, 2 * math.pi)) == pytest.approx(math.pi)
    assert f.hgate - f.x[2] == pytest.approx(high) and f.in_first(f.x[:3]) == pytest.approx(where)
    assert f.C[0, 1] == pytest.approx(0.0005) and f.C[0, 2] == pytest.approx(-0.0004)
    f.next_gate()
    assert f.state(0.02).p == pytest.approx(before.p) and f.hgate == pytest.approx(H1)


@pytest.mark.parametrize("seed", range(4))
def test_three_laps_with_the_corners_of_both_gates_mixed_up(seed):
    e = Laps(seed).run(3)
    off = np.linalg.norm(e[:, 1:3], axis=1)
    assert e[-1, 4] == 6                                                    # every pass counted once
    assert np.median(off) < 0.05 and off.max() < 0.30


def test_all_of_the_other_gates_corners_do_not_take_it_over_there():
    """Seven corners and more that fit one place are believed however far off it is: here they may be the other gate's."""
    L = Laps(mix=1.0, wrong=0.0)
    for k in range(60):
        t = 0.02 * (k + 1)
        L.telemetry(t)
        uv, use = L.corners(t)
        L.f.frame(t, uv, use)
    assert np.linalg.norm(L.f.in_first(L.f.state(t).p)[:2] - truth(t)[0][:2]) < 0.15


def test_the_free_space_is_measured_from_the_first_gate():
    f = make_filter(CFG)
    f.next_gate()
    state = SimpleNamespace(p=np.array([-0.5, 0.0, 0.0]))                      # before the second gate: 0.5 m behind the first, 0.8 to its right
    tr = SimpleNamespace(filter=f, state=lambda t=None: state)
    assert Limits(tr, (1.6, 1.1, 0.3, 1.0)).outside() is None
    assert Limits(tr, (1.6, 1.1, 0.3, 0.7)).outside() is not None


def phase_between_the_gates():
    class Filter(PairFilter):
        def state(self, t):
            return SimpleNamespace(p=self.p.copy(), v=np.array([0.8, 0, 0]), yaw=0.0, std=np.zeros(14), age=0.0, pull=(0, 0))
    f = Filter(CFG)
    f.p = np.array([-0.3, 0.0, 0.0])
    f.x, f.C, f.t = np.r_[f.p, np.zeros(11)], np.eye(14) * 1e-4, 0.0
    saw = []
    pilot = SimpleNamespace(reset=lambda h: None, mirror=True, hover=0.7, gate_z=-f.hgate, act_hist=np.zeros((4, 4)),
                            act=lambda p, v, R, g: saw.append((p.copy(), pilot.gate_z)) or (0.7, 0.0, 0.0, 0.0))

    def next_gate():
        PairFilter.next_gate(f)
        f.p = np.array([0.0, PAIR["apart"], 0.0])
    f.next_gate = next_gate
    tr = SimpleNamespace(filter=f, state=lambda t=None: f.state(t), n=5, next_gate=next_gate)
    g = GatePhase(pilot, tr, 0.7, 30.0, 0.2125, laps=4, lane=None, no_brake=None, seen=True)
    tel = SimpleNamespace(state_name="FLYING", stick_inhibit=False, att=(0, 0, 0), gyro=(0, 0, 0), late=0.0)
    return g, f, tel, saw


def test_the_phase_goes_on_to_the_next_gate_and_tells_the_policy_its_height():
    g, f, tel, saw = phase_between_the_gates()
    for now, u in ((0.0, -0.3), (0.02, -0.1), (0.04, 0.01)):
        f.p = np.array([u, 0.0, 0.0])
        kind, *_ = g.step(now, tel)
        assert kind == "sticks"
    assert g.passes == 1
    p, z = saw[-1]
    assert p[1] == pytest.approx(PAIR["apart"]) and z == pytest.approx(-(H1 - PAIR["drop"]))


@pytest.mark.parametrize("v, w", [(0.18, 0.0), (-0.30, 0.0), (0.0, -0.18)])
def test_of_a_pair_it_flies_on_though_it_takes_itself_for_too_far_aside_in_the_opening(v, w):
    """2027-01-02: of 35 simulated flights that failed, 7 were ended by "17 cm off the centre at the gate" and the like with the vehicle
    in the opening, and landing right there they came down on the gate's stand. Nothing is gained by coming down there."""
    g, f, tel, _ = phase_between_the_gates()
    for now, u in ((0.0, -0.3), (0.02, -0.1), (0.04, 0.01)):
        f.p = np.array([u, v, w])
        kind, why, _ = g.step(now, tel)
        assert kind == "sticks", why
    assert g.passes == 1


def test_of_a_pair_it_still_ends_when_it_went_by_outside():
    g, f, tel, _ = phase_between_the_gates()
    for now, u in ((0.0, -0.3), (0.02, -0.1), (0.04, 0.01)):
        f.p = np.array([u, -0.45, 0.0])
        kind, why, _ = g.step(now, tel)
    assert kind == "end" and "past the gate" in why and g.passes == 0


@pytest.mark.parametrize("aside", [0.0, 0.15, 0.3])
@pytest.mark.parametrize("seed", range(2))
def test_it_starts_in_front_of_the_first_gate_even_if_the_first_pictures_show_the_second(monkeypatch, aside, seed):
    """Before it knows its place nothing says whose the corners are, but where it was put down: 4 of the first 12 whole flights in the
    simulator began 0.8 m to the left of themselves, and landed at once (2027-01-01)."""
    import sys
    place = np.array([-1.05, aside, 0.05]), 0.25                                         # turned to the right: both are in the picture
    monkeypatch.setattr(sys.modules[__name__], "truth", lambda t: place)
    L = Laps(seed, mix=1.0, wrong=0.0, noise=1.0)
    L.f = make_filter(CFG)
    for k in range(80):
        L.att = np.array([0.0, 0.0, 0.0])
        t = 0.02 * (k + 1)
        L.f.telemetry(t, L.att, np.zeros(3), H1 - 0.05, tof=H1 - 0.05)
        p, yaw = place
        R = body_rot(0.0, 0.0, yaw)
        cam = p + R @ np.asarray(CFG["vehicle"]["camera"]["position"])
        uv, z = GC.project(FRONT + SECOND, cam, R @ camera_rot(math.radians(-8), 0.0), CAM)
        L.f.frame(t, uv + L.rng.normal(0, 1.0, uv.shape), (z > 0.1) & (uv > 10).all(1) & (uv < [629, 469]).all(1))
    assert L.f.ready
    assert np.linalg.norm(L.f.state(t).p[:2] - place[0][:2]) < 0.15 and L.f.hgate == pytest.approx(H1)


def test_a_gate_beside_the_camera_does_not_take_the_corners_of_the_one_in_view():
    """Coming round behind the first gate its corners are beside the camera, where a centimetre is a thousand pixels: measured in standard
    deviations nothing is far from them. Four of eight corners of the gate in full view went to them, the other four were then too few, and
    the vehicle flew on blind into what hung behind the gates (16 of 23 failed flights in the simulator, 2027-01-01)."""
    f = make_filter(CFG)
    f.next_gate()
    att = np.array([-0.08, 0.02, 0.0])
    mount = math.radians(-6)
    worst = 0
    for u, v, turned, sd, off in itertools.product((-0.45, -0.38, -0.30), (0.66, 0.71), (-58, -66), (0.12, 0.33), ([0.0, 0.0], [0.10, -0.08], [-0.10, 0.08])):
        place, yaw = np.array([u, v, -0.05]), math.radians(turned)                       # from the second gate, looking at it
        R = body_rot(att[0], att[1], yaw)
        cam = place + R @ np.asarray(CFG["vehicle"]["camera"]["position"])
        uv, z = GC.project(FRONT, cam, R @ camera_rot(mount, 0.0), CAM)
        use = (z > 0.1) & (uv > 10).all(1) & (uv < [629, 469]).all(1)
        x = np.zeros(14)
        x[:3], x[PSI], x[7], x[9] = place + [*off, 0.03], yaw + math.radians(2), mount, 0.8
        f.x, f.C = x, np.diag([sd, sd, 0.05, 0.3, 0.3, 0.2, math.radians(20 * sd), 0.005, 0.005, 0.1, 0.1, 0.1, 0.3, 0.3]) ** 2
        mine = use.copy()
        f._whose(uv, mine, att)
        worst = max(worst, int((f.whose & use).sum() + (use & ~mine).sum()))
    assert worst <= 1


def test_settled_before_the_second_gate_it_begins_again_as_long_as_the_policy_does_not_fly():
    """Low down with the camera far down the first pictures show halves of both gates. It began wrongly, then had all eight corners of the
    second gate fit the first for ten seconds: the camera's angle, not known yet, took up the difference in height."""
    place, yaw = np.array([-1.05, 0.25, 0.02]), 0.2
    for flies in (False, True):
        f = make_filter(CFG)
        x = np.zeros(14)
        x[:3], x[PSI], x[7], x[9] = place - SECOND * [1, 1, 0], yaw, math.radians(-15), 0.8
        f.x, f.C, f.t, f.last_fix, f.go_on = x, np.diag(np.full(14, 0.05) ** 2), 0.0, 0.0, flies
        rng = np.random.default_rng(0)
        for k in range(150):
            t = 0.02 * (k + 1)
            f.telemetry(t, np.zeros(3), np.zeros(3), H1 - place[2], tof=H1 - place[2])
            R = body_rot(0.0, 0.0, yaw)
            uv, z = GC.project(FRONT + SECOND, place + R @ np.asarray(CFG["vehicle"]["camera"]["position"]), R @ camera_rot(math.radians(-8), 0.0), CAM)
            f.frame(t, uv + rng.normal(0, 1.0, uv.shape), (z > 0.1) & (uv > 10).all(1) & (uv < [629, 469]).all(1))
        if not flies:
            assert f.ready and np.linalg.norm(f.state(t).p[:2] - place[:2]) < 0.15
        else:
            assert f.ready and f.restarts == 0                                            # in flight it never knows nothing


def test_nothing_it_can_see_from_anywhere_stops_it():
    """A corner exactly beside the camera made a matrix singular, and the program ended in flight (the simulator, 2027-01-01)."""
    rng = np.random.default_rng(0)
    f = make_filter(CFG)
    f.last_fix = f.t = 0.0
    with np.errstate(all="raise"):
        for k in range(3000):
            if k % 2:
                f.next_gate()
            x = np.zeros(14)
            x[:3], x[PSI], x[7], x[9] = rng.uniform([-1.6, -1.4, -0.5], [1.2, 1.4, 0.5]), rng.uniform(-4, 4), rng.uniform(-0.5, 0.0), 0.8
            f.x, f.C = x, np.diag(10.0 ** rng.uniform(-6, 1, 14)) ** 2
            use = rng.random(8) < 0.8
            f._whose(rng.uniform(0, [640, 480], (8, 2)), use, rng.normal(0, 0.2, 3))
            assert f.whose.dtype == bool
    # a corner about a millimetre before the lens: that ended it 80 times of 40000
    cam = np.asarray(CFG["vehicle"]["camera"]["position"])
    for k in range(6000):
        x, yaw, sd = np.zeros(14), rng.uniform(-3, 3), 10 ** rng.uniform(-2, 0.3)
        R = body_rot(0.0, 0.0, yaw)
        corner = FRONT[rng.integers(8)] + SECOND * rng.integers(2)
        x[:3] = corner - R[:, 0] * rng.uniform(0.9e-3, 1.1e-3) - R[:, 1] * rng.uniform(-1, 1) - [0, 0, rng.uniform(-0.3, 0.3)] - R @ cam
        x[PSI], x[9] = yaw, 0.8
        A = rng.normal(0, sd, (14, 14))
        f.x, f.C, f.t, f.last_fix, f.go_on = x, A @ A.T / 14, 1.0, 1.0 - rng.uniform(0, 2), bool(k % 2)
        f.tel.clear()
        f.tel.append((1.0, np.zeros(3), np.zeros(3), 0.8, True, True, 0.8, 0.0))
        f._corners(1.0, rng.uniform(0, 480, (8, 2)), np.ones(8, bool))                      # all that a picture goes through


@pytest.mark.parametrize("who", [[0, 0, 0, 0, 1, 1, 1, 1], [1, 1, 1, 1, 0, 0, 0, 0], [0, 1, 1, 0, 0, 1, 1, 0], [1, 0, 0, 1, 1, 0, 0, 1], [1] * 8, [0] * 8])
@pytest.mark.parametrize("aside, turned", [(0.05, -5), (0.17, 5), (0.33, 0)])
def test_it_begins_from_where_it_was_put_down_whatever_half_of_which_gate_the_network_likes(who, aside, turned):
    """Guessed from the pictures alone, corners of both gates gave a heading 32 deg wrong, and the policy took the second gate first
    (the scanned room in the simulator: 3 of 4 flights failed by their start, 2027-01-01)."""
    f, rng, yaw = make_filter(CFG), np.random.default_rng(1), math.radians(turned)
    for k in range(120):
        t, h = 0.02 * (k + 1), 0.45 + 0.4 * min(k / 60, 1)                                     # it climbs
        place = np.array([-1.04, aside, H1 - h])
        att = np.array([0.0, 0.0, yaw + 0.7])                                             # its own heading begins anywhere
        f.telemetry(t, att, np.array([0.0, 0.0, -0.33 if k < 60 else 0.0]), h, tof=h)
        R = body_rot(0.0, 0.0, yaw)
        cam = place + R @ np.asarray(CFG["vehicle"]["camera"]["position"])
        a, za = GC.project(FRONT, cam, R @ camera_rot(math.radians(-15), 0.0), CAM)
        b, zb = GC.project(FRONT + SECOND, cam, R @ camera_rot(math.radians(-15), 0.0), CAM)
        seen = [(z > 0.1) & (uv > 10).all(1) & (uv < [629, 469]).all(1) for uv, z in ((a, za), (b, zb))]
        who_ = np.where(seen[1] & (np.array(who, bool) | ~seen[0]), 1, 0).astype(bool)          # the other's, where only that is in the picture
        uv = np.where(who_[:, None], b, a) + rng.normal(0, 1.5, (8, 2))
        f.frame(t, uv, np.where(who_, seen[1], seen[0]))
    s = f.state(t)
    assert np.linalg.norm(s.p[:2] - place[:2]) < 0.10 and abs(math.remainder(s.yaw - yaw, 2 * math.pi)) < math.radians(5)
    assert s.age < 0.1 and s.std[:3].max() < 0.05


@pytest.mark.parametrize("wrong", [(0.18, 1.01, 31.0), (-0.95, 0.9, 5.0), (-1.05, 0.15, 40.0)])
def test_before_the_policy_flies_it_does_not_stay_where_it_cannot_be(wrong):
    """Low down the first corners in view were the second gate's: it took itself for behind the gates, where it looks at no picture, and
    for 11 s both gates in full view changed nothing (2027-01-02 11:13)."""
    f = make_filter(CFG)
    f.use_velocity = True
    place, h = np.array([-1.12, 0.10, 0.0]), H1
    cam = place + np.asarray(CFG["vehicle"]["camera"]["position"])
    uv, z = GC.project(FRONT, cam, camera_rot(math.radians(-14), 0.0), CAM)
    use = (uv > 10).all(1) & (uv < [629, 469]).all(1)
    assert use.sum() >= 7
    for i in range(1, 76):
        t = 0.02 * i
        f.telemetry(t, np.zeros(3), np.zeros(3), h, tof=h)
        if i == 10:
            f.x[:2], f.x[PSI] = wrong[:2], math.radians(wrong[2])
            f.C[:] = np.diag(np.full(len(f.x), 0.05) ** 2)
        f.frame(t, uv if i >= 10 else uv * 0, use & (i >= 10))
    s = f.state(1.5)
    assert s.p == pytest.approx(place, abs=0.06) and s.age < 0.1 and abs(s.yaw) < math.radians(4)


@pytest.mark.parametrize("wrong", [(0.0, 0.0, 0.25), (-0.05, 0.25, -0.15), (0.1, 0.0, -0.3)])
def test_pictures_that_agree_on_a_place_are_believed_more_than_a_height_it_is_sure_of(wrong):
    """On the real vehicle all eight corners were found for up to a second and refused: the height was 0.1 to 0.29 m wrong, and sure
    (2027-01-02 11:28)."""
    f = make_filter(CFG)
    f.use_velocity = True
    place, h = np.array([-0.75, 0.05, 0.02]), H1 - 0.02
    uv, _ = GC.project(FRONT, place + np.asarray(CFG["vehicle"]["camera"]["position"]), camera_rot(math.radians(-14), 0.0), CAM)
    use = (uv > 10).all(1) & (uv < [629, 469]).all(1)
    assert use.sum() >= 6
    for i in range(1, 91):
        t = 0.02 * i
        f.telemetry(t, np.zeros(3), np.zeros(3), h + 0.0 * i, tof=h if i < 50 else h + wrong[2])        # (as over something it does not know of)
        if i == 50:
            f.go_on = True
            f.x[:3] = place + wrong
            f.C[:] = np.diag(np.full(len(f.x), 0.02) ** 2)
        if i % 3 == 0:
            f.frame(t, uv + np.random.default_rng(i).normal(0, 1.0, uv.shape), use)
        if i == 74:
            s = f.state(t)
            assert s.p == pytest.approx(place, abs=0.08) and s.age < 0.15
    s = f.state(1.8)                                     # the range goes on saying otherwise: in between, much nearer to the pictures
    assert s.p[:2] == pytest.approx(place[:2], abs=0.05) and s.p[2] == pytest.approx(place[2], abs=0.10)


def test_corners_seen_well_from_the_side_count():
    """Round the post the gate is seen at 20 to 30 deg from its plane. Trained on both gates the network finds its corners there; refused, the
    place was 0.4 m behind and the vehicle flew into the clothes (2027-01-02 13:40)."""
    f = make_filter(CFG)
    f.use_velocity = True
    place, yaw = np.array([-0.24, -0.72, 0.0]), math.radians(62)
    cam_R = body_rot(0.0, 0.0, yaw) @ camera_rot(math.radians(-12), 0.0)
    uv, z = GC.project(FRONT, place + body_rot(0.0, 0.0, yaw) @ np.asarray(CFG["vehicle"]["camera"]["position"]), cam_R, CAM)
    use = (z > 0.1) & (uv > 10).all(1) & (uv < [629, 469]).all(1)
    assert use.sum() >= 6
    use[np.flatnonzero(use)[5:]] = False                      # (with six it would go over to what the pictures alone say)
    f.telemetry(0.0, np.array([0.0, 0.0, yaw]), np.zeros(3), H1, tof=H1)
    f.telemetry(0.02, np.array([0.0, 0.0, yaw]), np.zeros(3), H1, tof=H1)
    f.frame(0.02, uv, use)                                    # (starts where it was put down)
    f.x[:] = 0.0
    f.x[:3], f.x[PSI], f.x[9], f.x[7] = place + [-0.08, 0.06, 0.0], 0.0, 0.8, math.radians(-12)
    f.C[:] = np.diag(np.r_[np.full(3, 0.10), np.full(3, 0.1), math.radians(2), np.full(7, 0.02)] ** 2)
    f.go_on, f.last_fix, f.whose = True, -0.7, np.zeros(8, bool)
    for i in range(2, 30):
        t = 0.02 * i
        f.telemetry(t, np.array([0.0, 0.0, yaw]), np.zeros(3), H1, tof=H1)
        f.frame(t, uv + np.random.default_rng(i).normal(0, 2.0, uv.shape), use)
    s = f.state(0.58)
    assert s.age < 0.1 and s.p == pytest.approx(place, abs=0.05)


def test_a_stray_range_does_not_land_it_where_the_corners_say_it_is_high():
    """1.04 m up by the corners, 0.00 by its own height, which had come down on its own, and then one range of 7 cm: it was landed in the
    middle of a lap (2027-01-02 18:34)."""
    f = make_filter(CFG)
    f.go_on = True
    place = lambda h, age: SimpleNamespace(p=np.array([-0.56, 0.09, f.hgate - h]), age=age)     # noqa: E731
    telem = lambda own, tof=150: SimpleNamespace(tof_bottom_mm=tof, pos=(0.0, 0.0, -own), att=(0.0, 0.0, 0.0))     # noqa: E731
    for h, age, own, lands in ((1.04, 0.1, 0.0, False), (1.04, 1.2, 0.0, False), (1.04, 1.8, 0.0, True), (0.25, 0.1, 0.24, True), (0.25, 0.1, 0.0, True)):
        why = Limits(SimpleNamespace(filter=f, state=lambda t=None, s=place(h, age): s))(0.0, telem(own))
        assert (why is not None and "too low" in why) == lands, (h, age, own, why)
    low = Limits(SimpleNamespace(filter=f, state=lambda t=None: place(1.04, 1.8)))      # 3 to 7 cm is no range at all: it ends nothing at once
    assert low(0.0, telem(0.0, 57)) is None and low(0.5, telem(0.0, 69)) is None and "too low" in low(1.1, telem(0.0, 57))
