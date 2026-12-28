"""The estimator that turns corners and telemetry into the vehicle's position relative to the gate."""
import numpy as np
import pytest

from stampfly_fpv import config, gate_corners as GC
from stampfly_fpv.gate_filter import N, GateFilter, body_rot, camera_rot

CFG = config.load(overrides=["setup=cardboard_table_short_measured"])
CAM, P = CFG["camera"], GC.corner_points(CFG["course"])


class Flight:
    """A made-up approach: 1.05 m in front, swaying, then forward at 0.3 m/s; telemetry with a flow scale error, a
    camera mounted at an unknown angle, late frames."""

    def __init__(self, seed=0, mount=(-0.25, 0.03), psi=0.12, scale=0.68, noise=1.0, outliers=0.05, latency=0.03):
        self.rng = np.random.default_rng(seed)
        self.mount, self.psi, self.scale, self.noise, self.outliers, self.latency = mount, psi, scale, noise, outliers, latency

    def truth(self, t):
        f = max(0.0, t - 4.0)
        p = np.array([-1.05 + 0.3 * f, 0.06 * np.sin(1.3 * t), -0.05 + 0.06 * np.sin(0.9 * t)])
        v = np.array([0.3 * (t > 4), 0.078 * np.cos(1.3 * t), 0.054 * np.cos(0.9 * t)])
        ay = -0.1014 * np.sin(1.3 * t)
        return p, v, np.array([np.arctan(ay / 9.81), 0.0, 0.03 * np.sin(0.5 * t)])      # rpy (yaw from take-off)

    def telemetry(self, t):
        p, v, a = self.truth(t)
        c, s = np.cos(self.psi), np.sin(self.psi)                                       # gate -> take-off frame
        vt = np.array([c * v[0] + s * v[1], -s * v[0] + c * v[1], v[2]]) * [self.scale, self.scale, 1]
        r = self.rng
        return dict(t=t, att=a + r.normal(0, 0.004, 3), vel=vt + r.normal(0, 0.03, 3), height=0.779 - p[2] + r.normal(0, 0.01))

    def corners(self, t):
        p, _, a = self.truth(t)
        Rb = body_rot(a[0], a[1], a[2] + self.psi)
        cam = p + Rb @ np.array(CFG["vehicle"]["camera"]["position"])
        uv, z = GC.project(P, cam, Rb @ camera_rot(*self.mount), CAM)
        vis = (z > 0.02) & (uv[:, 0] > 0) & (uv[:, 0] < 639) & (uv[:, 1] > 0) & (uv[:, 1] < 479)
        uv = uv + self.rng.normal(0, self.noise, uv.shape)
        bad = self.rng.random(8) < self.outliers
        uv[bad] = self.rng.uniform([0, 0], [640, 480], (bad.sum(), 2))
        return uv, vis | bad

    def run(self, end, blind=None):
        f, err, t, k = GateFilter(CFG), [], 0.0, 0
        while t < end:
            f.telemetry(**self.telemetry(t))
            while (k + 1) / 41 + self.latency <= t:
                k += 1
                tc = k / 41
                uv, use = self.corners(tc)
                if blind and blind[0] < tc < blind[1]:
                    use[:] = False
                f.frame(tc, uv, use)
            if f.ready:
                s = f.state(t)
                p, v, a = self.truth(t)
                err.append(np.r_[t, s.p - p, s.v - v, s.yaw - (a[2] + self.psi), s.std[:3]])
            t += 0.02
        self.f = f
        return np.array(err)


def test_finds_the_position_the_mounting_angle_and_the_flow_scale():
    fl = Flight()
    e = fl.run(6.8)
    late = e[e[:, 0] > 2.5]
    assert np.sqrt((late[:, 1:4] ** 2).mean(0)).max() < 0.02
    assert np.sqrt((late[:, 4:7] ** 2).mean(0)).max() < 0.08
    assert np.abs(late[:, 7]).max() < np.radians(2.5)
    assert fl.f.mount == pytest.approx(fl.mount, abs=np.radians(1.0))


def test_coasts_without_corners_and_says_it_is_less_sure():
    e = Flight(seed=1).run(6.0, blind=(5.3, 6.1))
    before, end = e[(e[:, 0] > 5.0) & (e[:, 0] < 5.3)], e[-1]
    assert np.linalg.norm(end[1:4]) < 0.10
    assert end[8:10].max() > 1.5 * before[:, 8:10].max()


def test_does_not_start_on_wrong_corners():
    f = GateFilter(CFG)
    r = np.random.default_rng(0)
    for i in range(80):
        f.telemetry(t=i * 0.02, att=np.zeros(3), vel=np.zeros(3), height=0.8)
        f.frame(i * 0.02, r.uniform([0, 0], [640, 480], (8, 2)), np.ones(8, bool))
    assert not f.ready


def test_wrong_corners_do_not_move_it():
    a, b = Flight(seed=2, outliers=0.0).run(5.0), Flight(seed=2, outliers=0.25).run(5.0)
    assert np.sqrt((b[b[:, 0] > 2.5][:, 1:4] ** 2).mean()) < np.sqrt((a[a[:, 0] > 2.5][:, 1:4] ** 2).mean()) + 0.01


@pytest.mark.parametrize("seed", range(3, 15))
def test_starts_right_from_many_noisy_beginnings(seed):
    r = np.random.default_rng(100 + seed)
    fl = Flight(seed=seed, psi=r.uniform(-0.25, 0.25), mount=(np.radians(r.uniform(-17, -5)), np.radians(r.uniform(-2, 2))),
                noise=2.0, outliers=0.15)
    e = fl.run(5.0)
    late = e[e[:, 0] > 2.5]
    assert np.sqrt((late[:, 1:4] ** 2).mean(0)).max() < 0.03


@pytest.mark.parametrize("shift", [{1: 0.35, 6: -0.35}, {1: 0.4}, {0: -0.5, 1: -0.3}, {6: 0.6}])
def test_starts_again_when_it_is_wrong(shift):
    """Move a running filter away from the truth (its covariance unchanged): it must not stay there. The first shift
    is the hard one: to the side with the heading turned to match, the image hardly changes."""
    fl, f = Flight(seed=4), GateFilter(CFG)
    t, k = 0.0, 0
    moved = False
    while t < 5.5:
        f.telemetry(**fl.telemetry(t))
        while (k + 1) / 41 + 0.03 <= t:
            k += 1
            f.frame(k / 41, *fl.corners(k / 41))
        if t > 1.5 and not moved:
            for i, d in shift.items():
                f.x[i] += d
            moved = True
        t += 0.02
    assert f.ready and np.linalg.norm(f.state(t).p - fl.truth(t)[0]) < 0.05


@pytest.mark.parametrize("p, yaw, mount", [((-0.95, -0.55, 0.1), 0.5, (-0.2, 0.02)), ((-0.9, 0.6, -0.3), -0.55, (-0.28, 0.0)),
                                           ((-1.5, 0.0, 0.0), 0.0, (-0.1, -0.03)), ((-0.7, 0.1, -0.25), -0.1, (-0.17, 0.02))])
def test_one_image_gives_the_pose_from_any_side(p, yaw, mount):
    f, att, off = GateFilter(CFG), np.array([0.05, -0.08, 1.3]), np.array(CFG["vehicle"]["camera"]["position"])
    Rb = body_rot(att[0], att[1], yaw)
    uv, _ = GC.project(P, np.array(p) + Rb @ off, Rb @ camera_rot(*mount), CAM)
    use = (uv[:, 0] > 0) & (uv[:, 0] < 639) & (uv[:, 1] > 0) & (uv[:, 1] < 479)
    if use.sum() < 6:
        pytest.skip("not enough of the gate in view")
    uv = uv + np.random.default_rng(1).normal(0, 0.5, uv.shape)
    uv[np.flatnonzero(use)[1]] += [35, 20]                          # one wrong corner
    f.telemetry(0.0, att, np.zeros(3), 0.8)
    f.telemetry(0.02, att, np.zeros(3), 0.8)
    q = f._alone(0.01, uv, use)
    assert q is not None and np.linalg.norm(q[0] - p) < 0.08 * np.linalg.norm(p) and abs(q[1] + att[2] - yaw) < np.radians(4)
    assert np.allclose(q[2:4], mount, atol=np.radians(4))


def test_finds_the_gate_again_after_being_carried_away():
    """In the hand: the filter coasts to nonsense while the gate is out of view, then sees it again from elsewhere."""
    fl, f = Flight(seed=5), GateFilter(CFG)
    f.use_velocity = False
    t = 0.0
    for k in range(1, 205):
        t = k / 41
        m = fl.telemetry(t)
        away = 1.0 < t < 3.0
        if away:
            m["att"] = m["att"] + [0.3, 0.2, 2.0]                     # tilted and turned round while it is carried
        f.telemetry(**m)
        uv, use = fl.corners(t)
        f.frame(t, uv, use & (not away))
    assert f.ready and np.linalg.norm(f.state(t).p - fl.truth(t)[0]) < 0.05


def test_things_seen_through_the_opening_are_not_taken_for_corners():
    """In the last 20 cm the gate's corners are out of view; what the network then finds lies behind the gate."""
    fl = Flight(outliers=0.0)
    real = fl.corners

    def corners(t):
        uv, use = real(t)
        if fl.truth(t)[0][0] > -0.22:
            uv, use = np.tile([[250.0, 200.0]], (8, 1)) + fl.rng.normal(0, 60, (8, 2)), np.arange(8) < 3
        return uv, use
    fl.corners = corners
    e = fl.run(7.4)                                   # 3 cm in front of the gate's plane
    assert np.abs(e[-1, 1:4]).max() < 0.08 and np.abs(e[e[:, 0] > 6.5][:, 1:4]).max() < 0.10


def test_one_image_read_the_wrong_way_does_not_restart_a_filter_its_corners_agree_with(monkeypatch):
    """The pose of a flat gate from one image has a mirror twin, far from the gate hard to tell from the right one."""
    fl = Flight(outliers=0.0)
    alone = GateFilter._alone

    def twin(self, t, uv, use, min_corners=5):
        r = alone(self, t, uv, use, min_corners)
        return r if r is None or self.x is None else (r[0], r[1] + np.radians(40), *r[2:])
    monkeypatch.setattr(GateFilter, "_alone", twin)
    fl.run(3.0)
    assert fl.f.ready and fl.f.restarts == 0


@pytest.mark.parametrize("step", [0.10, 0.20])
def test_something_flat_on_the_floor_is_not_a_change_of_height(step):
    """Crossing a treadmill: the range to the floor jumps, and the vehicle's own height and climb rate follow it."""
    fl = Flight(outliers=0.0)
    plain, seen = fl.telemetry, []

    def telemetry(t):
        d = plain(t)
        under = step if -0.80 < fl.truth(t)[0][0] < -0.45 else 0.0
        d["tof"] = d["height"] - under
        was = seen[-1] if seen else d["tof"]
        seen.append(was + 0.1 * (d["tof"] - was))
        if abs(d["tof"] - was) > 0.05:
            d["vel"][2] = -(seen[-1] - was) / 0.02
        d["height"] = seen[-1]
        return d
    fl.telemetry = telemetry
    e = fl.run(6.9)
    late = e[e[:, 0] > 4.5]
    assert np.abs(late[:, 3]).max() < 0.05 and np.abs(late[:, 6]).max() < 0.20


def test_climbing_is_not_a_step():
    f = GateFilter(CFG)
    for i in range(60):
        f.telemetry(0.02 * i, [0.0, 0.0, 0.0], [0.0, 0.0, -0.5], 0.1 + 0.01 * i, tof=0.1 + 0.01 * i)
    assert f.floor == 0.0 and f.tel[-1][3] == pytest.approx(0.69)


@pytest.mark.parametrize("climb", [0.0, 0.20, -0.15])
def test_the_height_stays_right_over_the_stool_without_corners(climb):
    """The last 0.4 m in front of the gate and the way over its stool, as in the flights of 2026-12-26: no corners, a
    climb that begins there, readings between the floor and the stool's top on its edge."""
    cfg = config.load(overrides=["setup=milk_carton_gate"])
    f = GateFilter(cfg)
    top, rng = cfg["course"]["table"]["height"], np.random.default_rng(0)
    height = lambda t: 0.67 + climb * max(t - 0.3, 0.0)                              # noqa: E731
    f.x, f.t = np.zeros(N), 0.0
    f.x[:6] = -0.38, 0.0, f.hgate - height(0.0), 0.5, 0.0, 0.10                      # sinking, it thinks
    f.x[9] = 1.0
    f.C = np.diag([.03, .03, .03, .15, .15, .12, .02, .02, .02, .1, .1, .1]) ** 2
    own, worst = height(0.0), 0.0
    for i in range(-20, 75):
        t = 0.02 * i
        u = -0.38 + 0.5 * max(t, 0.0)
        under = top * np.clip((0.19 - abs(u)) / 0.04, 0.0, 1.0)                      # 4 cm of edge
        tof = height(t) - under + rng.normal(0, 0.004)
        was, own = own, own + 0.4 * (tof - own)
        f.telemetry(t, [0.0, 0.0, 0.0], [0.5, 0.0, -(own - was) / 0.02], own, tof=tof)
        if t > 0:
            f.x, f.C = f._advance(f.x, f.C, f.t, t, correct=True)
            f.t = t
            worst = max(worst, abs(f.hgate - f.x[2] - height(t)))
    assert f.x[0] > 0.28 and worst < 0.06


def test_one_wrong_corner_does_not_turn_the_view_into_an_impossible_one():
    """Seen on the real gate: one outer corner found 20 px off made the pose from the side, with a camera mounted askew, fit all
    eight best. The image was thrown away as impossible, every time, and the gate was never found."""
    f = GateFilter(config.load(overrides=["setup=milk_carton_gate"]))
    uv = np.array([[214, 187], [317, 180], [324, 280], [226, 288], [196, 171], [314, 162], [344, 294], [209, 307]], float)
    for t in (0.0, 0.02):
        f.telemetry(t, [0, 0, 0], [0, 0, 0], 0.7, tof=0.7)
    p, yaw, pitch, roll, n = f._alone(0.02, uv, np.ones(8, bool))
    assert n == 7 and np.allclose(p, [-1.57, 0.05, -0.18], atol=0.08)          # within what the ways to fit it differ by
    assert abs(yaw) < np.radians(7) and abs(roll) < np.radians(6)


def test_off_the_stool_in_two_steps_the_floor_is_not_a_pit():
    """The ranges of the flight of 2026-12-27: 0.24 m over the stool, 0.35, 0.46 on its edge, then 0.89 of the floor."""
    f = GateFilter(config.load(overrides=["setup=milk_carton_gate"]))
    f.x, f.C, f.t = np.zeros(N), np.diag([.05, .05, .05, .3, .3, .3, .03, .03, .03, .1, .1, .1]) ** 2, 0.0
    f.x[0], f.x[9] = -0.30, 1.0
    t = 0.0
    for tof, n in ((0.60, 20), (0.24, 10), (0.35, 5), (0.46, 5), (0.89, 40)):
        for _ in range(n):
            t += 0.02
            f.telemetry(t, [0.0, 0.0, 0.0], [0.4, 0.0, 0.0], tof, tof=tof)
            f.x, f.C = f._advance(f.x, f.C, f.t, t, correct=True)
            f.t = t
            assert f.floor >= 0.0
    assert f.floor == pytest.approx(0.0, abs=0.02) and f.tel[-1][3] == pytest.approx(0.89, abs=0.03)


def test_it_knows_what_the_stool_stands_on():
    """`on:` is a yes in YAML: the treadmill's 13 cm never arrived, and 17 of 30 laps ended 17 cm "too low"."""
    from stampfly_fpv import config
    from stampfly_fpv.gate_filter import GateFilter
    for setup in ("milk_carton_gate_treadmill", "loop_milk_carton_treadmill"):
        f = GateFilter(config.load(overrides=[f"setup={setup}"]))
        assert sorted(f.known) == pytest.approx([0.0, 0.13, 0.5775, 0.65]) and abs(f.hgate - 0.8625) < 1e-6


def test_a_slow_error_of_the_flow_velocity_is_seen_while_the_gate_is_and_taken_off_when_it_is_not():
    """0.12 m/s too much to the right for 4 s: half a second without a corner used to cost all of it."""
    cfg = config.load(overrides=["setup=milk_carton_gate"])
    f = GateFilter(cfg)
    p, P = np.array([-1.0, 0.0, 0.0]), GC.corner_points(cfg["course"])

    uv = GC.project(P, p + f.off, camera_rot(-0.2, 0.0), cfg["camera"])[0]
    for i in range(300):
        t = 0.02 * i
        f.telemetry(t, (0, 0, 0), (0.0, 0.12, 0.0), f.hgate - p[2])
        if i % 2 and t < 4.0:
            f.frame(t, uv, np.ones(8, bool))
    s = f.state(5.0)
    assert s.age > 0.9 and abs(s.p[1]) < 0.05, s.p


def test_in_doubt_on_a_lap_it_keeps_the_position_and_lets_the_images_decide():
    cfg = config.load(overrides=["setup=milk_carton_gate"])
    f = GateFilter(cfg)
    P = GC.corner_points(cfg["course"])
    see = lambda p: GC.project(P, p + f.off, camera_rot(-0.2, 0.0), cfg["camera"])[0]            # noqa: E731
    p = np.array([-1.0, 0.0, 0.0])
    for i in range(100):
        f.telemetry(0.02 * i, (0, 0, 0), (0, 0, 0), f.hgate)
        if i % 2:
            f.frame(0.02 * i, see(p), np.ones(8, bool))
    f.go_on, p = True, np.array([-1.3, 0.4, 0.0])               # it is elsewhere, all at once
    for i in range(100, 160):
        f.telemetry(0.02 * i, (0, 0, 0), (0, 0, 0), f.hgate)
        if i % 2:
            f.frame(0.02 * i, see(p), np.ones(8, bool))
        assert f.ready
    assert f.doubts and np.abs(f.state(3.2).p - p).max() < 0.05, f.state(3.2).p


def test_a_real_image_gives_a_pose_although_its_corners_are_a_few_pixels_off():
    """0.8 s into the author's best flight, all eight corners found. With the camera's angles left free the fit made it look 31 deg
    down with 7 px left over, and the image was thrown away; so were 2 of 3 good images."""
    cfg = config.load(overrides=["setup=milk_carton_gate"])
    f, rng, P = GateFilter(cfg), np.random.default_rng(1), GC.corner_points(cfg["course"])
    for t in (0.0, 0.02):
        f.telemetry(t, [0.02, -0.03, 0.4], [0, 0, 0], 0.8, tof=0.8)
    p, psi, m = np.array([-0.88, 0.07, -0.05]), -0.5, np.radians([-16.0, 1.5])
    R = body_rot(0.02, -0.03, 0.4 + psi)
    good, err = 0, []
    for _ in range(40):
        uv = GC.project(P, p + R @ f.off, R @ camera_rot(*m), cfg["camera"])[0] + rng.normal(0, 4.0, (8, 2))
        r = f._alone(0.02, uv, np.ones(8, bool))
        if r is not None:
            good += 1
            err.append(np.linalg.norm(r[0] - p))
    assert good >= 38 and np.median(err) < 0.08, (good, np.median(err))


def test_a_wrong_first_image_after_a_blind_spell_does_not_last():
    """After a second without the gate, one image with its corners in the wrong places put the estimate 0.4 m off, sure to 2 cm, and
    the filter refused seven good corners in every image for the next two seconds."""
    cfg = config.load(overrides=["setup=milk_carton_gate"])
    f, P = GateFilter(cfg), GC.corner_points(cfg["course"])
    see = lambda p: GC.project(P, p + f.off, camera_rot(-0.2, 0.0), cfg["camera"])[0]            # noqa: E731
    p, wrong = np.array([-1.0, 0.1, 0.0]), np.array([-1.15, 0.35, 0.0])
    for i in range(200):
        t = 0.02 * i
        f.telemetry(t, (0, 0, 0), (0, 0, 0), f.hgate)
        if i % 2 and (t < 1.0 or t > 2.5):
            f.go_on = t > 1.0
            f.frame(t, see(wrong if 2.5 < t < 2.56 else p), np.ones(8, bool))
        if i == 127:
            assert np.abs(f.state(t).p - p).max() > 0.1                    # it did believe it
        if i == 140:
            assert np.abs(f.state(t).p - p).max() < 0.05, f.state(t).p         # a quarter of a second later it is right again


@pytest.mark.parametrize("hood", [0.20, 0.28, 0.35])
@pytest.mark.parametrize("until", [-0.20, -0.32])
def test_something_nobody_told_it_of_lies_in_front_of_the_stool(hood, until):
    """The flight of 2026-12-28: the treadmill's motor hood, 28 cm high, in front of the stool. Near the gate the range could only be
    to the floor, the belt or the stool, so 0.59 m above the hood became 0.72 m above the belt: 15 cm too low, as it thought, and the
    first of three laps was broken off in the middle of the opening."""
    cfg = config.load(overrides=["setup=loop_milk_carton_treadmill"])
    f, rng = GateFilter(cfg), np.random.default_rng(1)
    f.x, f.t = np.zeros(N), 0.0
    f.x[:6] = -0.90, 0.0, f.hgate - 0.88, 0.5, 0.0, 0.0
    f.x[9] = 1.0
    f.C = np.diag([.03, .03, .03, .15, .15, .12, .02, .02, .02, .1, .1, .1]) ** 2
    worst = 0.0
    for i in range(-20, 125):
        t = 0.02 * i
        u = -0.90 + 0.5 * max(t, 0.0)
        under = 0.5775 if abs(u) < 0.16 else hood if -0.62 < u < until else 0.13 if -0.62 < u < 0.4 else 0.0
        f.telemetry(t, [0.0, 0.0, 0.0], [0.5, 0.0, 0.0], 0.88, tof=0.88 - under + rng.normal(0, 0.004))
        if t > 0:
            f.x, f.C = f._advance(f.x, f.C, f.t, t, correct=True)
            f.t = t
            worst = max(worst, abs(f.hgate - f.x[2] - 0.88))
    assert f.x[0] > 0.28 and worst < 0.06


def test_a_late_image_does_not_put_the_range_of_then_on_the_floor_of_now():
    """Images arrive 60 ms late and more, and the ranges since the last one are used with them: those measured over the motor hood when
    the vehicle was over the stool already. 2 of 80 laps in the simulator ended on this."""
    f = GateFilter(config.load(overrides=["setup=loop_milk_carton_treadmill"]))
    f.x, f.t = np.zeros(N), 0.0
    f.x[:6] = -0.70, 0.0, f.hgate - 0.88, 0.7, 0.0, 0.0
    f.x[9] = 1.0
    f.C = np.diag([.03, .03, .03, .15, .15, .12, .02, .02, .02, .1, .1, .1]) ** 2
    for i in range(1, 55):
        t = 0.02 * i
        u = -0.70 + 0.7 * t
        under = 0.5775 if u > -0.16 else 0.13 if u > -0.20 else 0.28 if u > -0.62 else 0.0
        f.telemetry(t, [0.0, 0.0, 0.0], [0.7, 0.0, 0.0], 0.88, tof=0.88 - under)
        if i > 10 and i % 10 == 0:                       # an image of 0.14 s ago
            f.x, f.C = f._advance(f.x, f.C, f.t, t - 0.14, correct=True)
            f.t = t - 0.14
        assert abs(f.hgate - f.x[2] - 0.88) < 0.04, t


@pytest.mark.parametrize("sink", [0.0, 0.35])
def test_sinking_onto_the_gates_lower_bar_is_seen(sink):
    """The flight of 2026-12-28 08:51: 8 cm above the bar the range fitted no height it knew, the vehicle's climb rate was not asked, and
    it went on being told to sink for 0.8 s."""
    f = GateFilter(config.load(overrides=["setup=loop_milk_carton_treadmill"]))
    height = lambda t: 0.93 - sink * np.clip(t - 0.3, 0.0, 0.55)                    # noqa: E731
    f.x, f.t = np.zeros(N), 0.0
    f.floor = 0.20                                                                 # it came over the edge of that before
    f.x[:6] = -0.30, 0.0, f.hgate - 0.93, 0.3, 0.0, 0.0
    f.x[9] = 1.0
    f.C = np.diag([.03, .03, .03, .15, .15, .12, .02, .02, .02, .1, .1, .1]) ** 2
    for i in range(-20, 100):
        t = 0.02 * i
        u = -0.30 + 0.3 * max(t, 0.0)
        under = 0.65 if abs(u) < 0.05 else 0.5775 if abs(u) < 0.16 else 0.20
        f.telemetry(t, [0.0, 0.0, 0.0], [0.3, 0.0, (height(t) - height(t + 0.02)) / 0.02], height(t), tof=height(t) - under)
        if t > 0:
            f.x, f.C = f._advance(f.x, f.C, f.t, t, correct=True)
            f.t = t
            assert abs(f.hgate - f.x[2] - height(t)) < 0.05, t


def blind(rows, u=0.55, vu=0.0, floor=0.0):
    """The lap filter without corners, behind the gate: rows of (true height, what lies under, climb rate [m/s], range or None: the true one) at 50 Hz.
    Yields its height."""
    f = GateFilter(config.load(overrides=["setup=loop_milk_carton_treadmill"]))
    f.x, f.t = np.zeros(N), 0.0
    f.x[:6] = u, 0.0, f.hgate - rows[0][0], vu, 0.0, -rows[0][2]
    f.x[9] = 1.0
    f.C = np.diag([.03, .03, .03, .15, .15, .12, .02, .02, .02, .1, .1, .1]) ** 2
    f.floor = floor
    for i, (h, under, climb, tof) in enumerate(rows):
        t = 0.02 * (i + 1)
        f.telemetry(t, [0.0, 0.0, 0.0], [vu, 0.0, -climb], h, tof=h - under if tof is None else tof)
        f.x, f.C = f._advance(f.x, f.C, f.t, t, correct=True)
        f.t = t
        yield f.hgate - f.x[2], f


@pytest.mark.parametrize("rate", [-0.55, 0.5])
def test_sinking_or_climbing_fast_is_not_a_floor_that_changes(rate):
    """Lap flight 6 (2026-12-28): sinking at 0.55 m/s the range changes by 6 to 8 cm in 0.1 s, a step of the floor for the filter each
    time: the floor rose with the vehicle's fall and it thought itself level, down to 0.4 m."""
    h = np.r_[np.full(20, 0.95), 0.95 + rate * 0.02 * np.arange(1, 41)] - (0.2 if rate > 0 else 0.0)
    climb = np.r_[np.zeros(20), np.full(40, rate)]
    rng = np.random.default_rng(0)
    for (own, f), true in zip(blind([(a, 0.0, c, a + rng.normal(0, 0.01)) for a, c in zip(h, climb)]), h):
        assert abs(own - true) < 0.06 and f.floor < 0.03


def test_the_floor_behind_the_stool_is_found_after_a_gap_in_the_ranges():
    """The same flight: from the stool the ranges went 0.27, 0.30, 0.33, nothing for 0.14 s, and 0.88 on the floor behind it. With no range
    in the last 0.1 s to compare with, that was no step: it kept the stool's height for the floor's."""
    ranges = [0.30] * 10 + [0.296, 0.328, 0.36] + [0.0] * 6 + [0.883] * 40
    for i, (own, f) in enumerate(blind([(0.88, 0.0, 0.0, r) for r in ranges], u=-0.05, vu=0.7, floor=0.5775)):
        assert abs(own - 0.88) < 0.05, i
    assert f.floor < 0.03


def over_the_stool(ahead, vu=0.5, high=0.82, false_ranges=True, v=0.0, back_at=None, hood=0.28, again=False, laps=1):
    """Flown over hood, stool and what lies behind it without a corner, by a filter that thinks it is `ahead` m farther than it is."""
    cfg = config.load(overrides=["setup=loop_milk_carton_treadmill"])
    f, u, out, vel = GateFilter(cfg), -0.45, [], vu
    x = np.zeros(N)
    x[[0, 1, 2, 3, 9]] = u + ahead, v, f.hgate - high, vu, 1.0
    for i in range(1, 6):
        f.telemetry(-0.02 * (6 - i), np.zeros(3), np.array([vu, 0.0, 0.0]), high, tof=high - hood)
    f.x, f.C, f.t, f.last_fix = x, np.diag(np.r_[[0.02] * 3, [0.05] * 3, [0.02] * 3, 0.05, 0.05, 0.05]) ** 2, 0.0, 0.0
    for i in range(1, 170 * laps):
        u += 0.02 * vel
        if back_at is not None and u > back_at:
            vel = -vu
        tof = high - (0.5775 if abs(u) < 0.16 else hood if u < -0.16 else 0.13)
        if false_ranges and 0.18 < u < 0.35:
            tof = 0.0 if i % 4 == 0 else 0.045                 # what the real sensor says behind the stool
        if again and 0.24 < u < 0.30:
            tof = high - 0.5775                                   # and as if the stool were there once more
        f.telemetry(0.02 * i, np.zeros(3), np.array([vel, 0.0, 0.0]), high, tof=tof)
        if i % 3 == 0:
            f.frame(0.02 * i - 0.03, np.zeros((8, 2)), np.zeros(8, bool))    # pictures without a corner
        out.append((u, f.state(0.02 * i).p[0] - u))
        if u > 0.5 or u < -0.5 and vel < 0:
            laps -= 1
            if not laps:
                break
            u = -1.05                                              # carried round: in front again, seen and put right there, and wrong once more
            f.x[:2], f.x[3] = (u + ahead, v), vu
    return np.array(out)


@pytest.mark.parametrize("ahead", [0.25, 0.10, 0.0, -0.10])
@pytest.mark.parametrize("false_ranges", [True, False])
def test_the_stools_edges_put_it_right(ahead, false_ranges):
    """Flight 8 (2026-12-28 18:10): 24 to 31 cm ahead of itself over the stool, as measured in its pictures. It began to move aside 0.2 m
    behind the gate instead of 0.45, and caught the right post from behind."""
    e = over_the_stool(ahead, false_ranges=false_ranges)
    assert abs(e[e[:, 0] < -0.2][-1, 1] - ahead) < 0.03                    # nothing to go by yet
    assert abs(e[e[:, 0] > -0.08][:, 1]).max() < 0.07                      # on it, and behind it


def test_back_onto_the_stool_from_behind_is_the_other_edge():
    e = over_the_stool(0.2, back_at=0.30)
    assert abs(e[e[:, 0] > -0.05][-1, 1]) < 0.08


def test_beside_the_stool_or_with_a_high_hood_there_is_no_edge():
    assert abs(over_the_stool(0.1, v=0.9)[-1, 1] - 0.1) < 0.03               # over the bed beside the gate, 0.6 m high too
    e = over_the_stool(0.1, hood=0.34)
    assert abs(e[e[:, 0] < -0.2][-1, 1] - 0.1) < 0.03


def test_the_same_height_once_more_behind_the_stool_is_not_its_front_edge():
    """Flights 2 and 8: just off it the range said for a moment that it was there again. Taken for the front edge that is 0.3 m wrong."""
    e = over_the_stool(0.2, again=True)
    assert abs(e[e[:, 0] > -0.08][:, 1]).max() < 0.12


def test_the_edge_counts_again_on_the_next_lap():
    e = over_the_stool(0.25, laps=2)
    second = e[np.argmin(np.diff(e[:, 0])) + 1:]
    assert abs(second[second[:, 0] < -0.2][-1, 1] - 0.25) < 0.05
    assert abs(second[second[:, 0] > -0.08][:, 1]).max() < 0.08


@pytest.mark.parametrize("u,moves", [(-0.12, False), (-0.7, True)])
def test_beside_the_gate_after_a_blind_spell_corners_are_not_believed(u, moves):
    cfg = config.load(overrides=["setup=loop_milk_carton_treadmill"])
    f, true = GateFilter(cfg), np.array([u, 1.0, 0.0])
    f.telemetry(0.0, np.zeros(3), np.zeros(3), f.hgate)
    f.x, f.t, f.last_fix = np.zeros(N), 0.0, -3.0
    f.x[:2], f.x[2], f.x[6], f.x[7], f.x[9] = (u, 1.2), 0.0, 0.0, -0.2, 1.0          # 0.2 m wrong; it looks towards the gate
    f.C = np.diag([.3, .3, .05, .1, .1, .1, .05, .03, .02, .1, .1, .1]) ** 2
    f.x[6] = -0.95 if moves else -0.6
    Rb = body_rot(0.0, 0.0, f.x[6])
    uv, z = GC.project(f.P, true + Rb @ f.off, Rb @ camera_rot(-0.2, 0.0), f.cam)
    vis = (z > 0.02) & (uv > 10).all(1) & (uv < [630, 470]).all(1)
    f.telemetry(0.02, np.zeros(3), np.zeros(3), f.hgate)
    f.telemetry(0.04, np.zeros(3), np.zeros(3), f.hgate)
    before = f.x[1]
    f.frame(0.03, uv, vis if vis.sum() >= 3 else np.ones(8, bool))
    assert (abs(f.x[1] - before) > 0.1) == moves


def late_flight(orders):
    """0.5 m/s forwards, then told to brake with 0.3 rad; the telemetry of the last 0.36 s has not come yet. Error of the position [m]."""
    cfg = config.load(overrides=["setup=loop_milk_carton_treadmill"])
    f, u, v, pitch, h = GateFilter(cfg), -0.9, 0.5, 0.0, 0.86
    f.telemetry(-0.02, np.zeros(3), np.array([v, 0.0, 0.0]), h)
    f.x, f.t, f.last_fix = np.zeros(N), 0.0, 0.0
    f.x[:4], f.x[9] = (u, 0.0, f.hgate - h, v), 1.0
    f.C = np.diag([.02, .02, .02, .05, .05, .05, .02, .02, .02, .05, .02, .02]) ** 2
    for i in range(1, 41):
        t = 0.02 * i
        told = 0.3 if t > 0.42 else 0.0
        if orders:
            f.order(t, 0.0, told, 0.0)
        pitch += (1 - np.exp(-0.02 / 0.07)) * ((0.3 if t > 0.45 else 0.0) - pitch)
        v -= 0.02 * 9.81 * np.tan(pitch)
        u += 0.02 * v
        if t <= 0.44:
            f.telemetry(t, np.array([0.0, pitch, 0.0]), np.array([v, 0.0, 0.0]), h)
        if i % 2 == 0:
            f.frame(t - 0.03, np.zeros((8, 2)), np.zeros(8, bool))
    return f.state(0.8).p[0] - u, f


def test_while_the_telemetry_is_late_it_goes_by_the_orders():
    err, f = late_flight(True)
    assert abs(err) < 0.05 and abs(late_flight(False)[0]) > 0.14                    # after 0.36 s of braking
    assert f.waiting and f.t <= 0.48                                              # pictures wait for the telemetry of their time
    f.telemetry(0.8, np.zeros(3), np.zeros(3), 0.86)
    assert not f.waiting
