"""The estimator that turns corners and telemetry into the vehicle's position relative to the gate."""
from pathlib import Path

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
    f.C = np.diag([.03, .03, .03, .15, .15, .12, .02, .02, .02, .1, .1, .1, 0.0, 0.0]) ** 2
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
    assert f.x[0] > 0.28 and worst < 0.08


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
    f.x, f.C, f.t = np.zeros(N), np.diag([.05, .05, .05, .3, .3, .3, .03, .03, .03, .1, .1, .1, 0.0, 0.0]) ** 2, 0.0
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
    f.C = np.diag([.03, .03, .03, .15, .15, .12, .02, .02, .02, .1, .1, .1, 0.0, 0.0]) ** 2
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
    assert f.x[0] > 0.28 and worst < 0.08


def test_a_late_image_does_not_put_the_range_of_then_on_the_floor_of_now():
    """Images arrive 60 ms late and more, and the ranges since the last one are used with them: those measured over the motor hood when
    the vehicle was over the stool already. 2 of 80 laps in the simulator ended on this."""
    f = GateFilter(config.load(overrides=["setup=loop_milk_carton_treadmill"]))
    f.x, f.t = np.zeros(N), 0.0
    f.x[:6] = -0.70, 0.0, f.hgate - 0.88, 0.7, 0.0, 0.0
    f.x[9] = 1.0
    f.C = np.diag([.03, .03, .03, .15, .15, .12, .02, .02, .02, .1, .1, .1, 0.0, 0.0]) ** 2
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
    f.C = np.diag([.03, .03, .03, .15, .15, .12, .02, .02, .02, .1, .1, .1, 0.0, 0.0]) ** 2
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
    f.C = np.diag([.03, .03, .03, .15, .15, .12, .02, .02, .02, .1, .1, .1, 0.0, 0.0]) ** 2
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


def over_the_stool(ahead, vu=0.5, high=0.82, false_ranges=True, v=0.0, hood=0.28, again=False, laps=1, own=0.0, wrong_from=-0.5):
    """From the floor in front over hood, gap, stool and what lies behind it, by a filter that from `wrong_from` on, without a corner, thinks it is
    `ahead` m farther than it is. The vehicle's own height is `own` m too high. Rows of (where it is, the filter's error)."""
    cfg = config.load(overrides=["setup=loop_milk_carton_treadmill"])
    f, u, out = GateFilter(cfg), -1.0, []
    x = np.zeros(N)
    x[[0, 1, 2, 3, 9]] = u, v, f.hgate - high, vu, 1.0
    f.telemetry(-0.02, np.zeros(3), np.array([vu, 0.0, 0.0]), high + own, tof=high)
    f.x, f.C, f.t, f.last_fix = x, np.diag(np.r_[[0.02] * 3, [0.05] * 3, [0.02] * 3, 0.05, 0.05, 0.05, 0.0, 0.0]) ** 2, 0.0, 0.0
    wrong = False
    for i in range(1, 400 * laps):
        u += 0.02 * vu
        under = 0.5775 if abs(u) < 0.16 else hood if -0.58 < u < -0.20 else 0.13 if -0.6 < u < 0.7 else 0.0
        tof = high - under
        if false_ranges and 0.18 < u < 0.35:
            tof = 0.0 if i % 4 == 0 else 0.045                 # what the real sensor says behind the stool
        if again and 0.24 < u < 0.30:
            tof = high - 0.5775                                   # and as if the stool were there once more
        if not wrong and u >= wrong_from:
            wrong, f.x[0] = True, f.x[0] + ahead
        f.telemetry(0.02 * i, np.zeros(3), np.array([vu, 0.0, 0.0]), high + own, tof=tof)
        if i % 3 == 0:
            f.frame(0.02 * i - 0.03, np.zeros((8, 2)), np.zeros(8, bool))    # pictures without a corner
        out.append((u, f.state(0.02 * i).p[0] - u))
        if u > 0.5:
            laps -= 1
            if not laps:
                break
            u, wrong = -1.05, False                                # carried round: in front again, seen and put right there
            f.x[:2], f.x[3] = (u, v), vu
    f.path = np.array(out)
    return f


@pytest.mark.parametrize("ahead", [0.3, 0.12, 0.0, -0.12, -0.25])
@pytest.mark.parametrize("false_ranges", [True, False])
def test_the_stools_top_puts_it_right(ahead, false_ranges):
    """Flight 8 (2026-12-28 18:10): 24 to 31 cm ahead of itself over the stool, as measured in its pictures. It began to move aside 0.2 m
    behind the gate instead of 0.45, and caught the right post from behind."""
    f = over_the_stool(ahead, false_ranges=false_ranges)
    e = f.path
    assert abs(e[(e[:, 0] > -0.4) & (e[:, 0] < -0.2)][-1, 1] - ahead) < 0.03        # nothing to go by yet
    assert abs(e[e[:, 0] > -0.12][:, 1]).max() < 0.08                              # on it, and behind it
    assert [w for w, *_ in f.events] == ["on", "off"]


@pytest.mark.parametrize("own", [0.3, -0.2, 0.0])
@pytest.mark.parametrize("high", [0.70, 0.82, 0.95])
def test_the_hood_is_not_the_stool_whatever_the_vehicle_thinks_its_height_is(own, high):
    """Flight 11 (2026-12-28 22:16): after a bed's edge the vehicle had itself 0.3 m too high. By that height the hood, 0.28 m, was as high as the
    stool: the filter put itself 0.4 m ahead, at the stool's edge, and the vehicle turned in front of the gate, into its post."""
    f = over_the_stool(0.0, high=high, own=own)
    assert [w for w, *_ in f.events] == ["on", "off"]
    on = f.events[0]
    assert abs(on[2]) < 0.08                                                        # and it was there


def test_beside_the_stool_there_is_no_top():
    f = over_the_stool(0.1, v=0.9)                                                  # over a bed beside the gate, 0.6 m high too
    assert not f.events


def test_a_second_stretch_of_such_ranges_behind_the_stool_is_nothing():
    """Flight 10: behind the stool the range said for a moment that it was there again. The filter took the end of that for its back edge,
    was 0.2 m back from where the vehicle was, and the half circle that followed went that much deeper."""
    f = over_the_stool(0.0, again=True)
    e = f.path
    assert [w for w, *_ in f.events] == ["on", "off"] and abs(e[e[:, 0] > 0.3][:, 1]).max() < 0.08


def test_the_top_counts_again_on_the_next_lap():
    f = over_the_stool(0.25, laps=2)
    assert [w for w, *_ in f.events] == ["on", "off"] * 2


def test_over_the_stool_the_vehicles_own_velocity_is_not_believed():
    """Flight 10, first pass: over the gate's lower bar, 12 cm below, the vehicle read 1.3 m/s at 0.6 m/s for 0.2 s."""
    cfg = config.load(overrides=["setup=loop_milk_carton_treadmill"])
    f, u = GateFilter(cfg), -1.0
    x = np.zeros(N)
    x[[0, 2, 3, 9]] = u, f.hgate - 0.82, 0.6, 1.0
    f.telemetry(-0.02, np.zeros(3), np.array([0.6, 0.0, 0.0]), 0.82, tof=0.82)
    f.x, f.C, f.t, f.last_fix = x, np.diag(np.r_[[0.02] * 3, [0.05] * 3, [0.02] * 3, 0.05, 0.05, 0.05, 0.0, 0.0]) ** 2, 0.0, 0.0
    for i in range(1, 130):
        u += 0.02 * 0.6
        over = abs(u) < 0.16
        f.telemetry(0.02 * i, np.zeros(3), np.array([1.3 if over else 0.25 if 0.16 <= u < 0.3 else 0.6, 0.0, 0.0]), 0.82,
                    tof=0.82 - (0.5775 if over else 0.28 if -0.58 < u < -0.2 else 0.13 if u < 0.7 else 0.0))
        if i % 3 == 0:
            f.frame(0.02 * i - 0.03, np.zeros((8, 2)), np.zeros(8, bool))
        if u > -0.1:
            assert abs(f.state(0.02 * i).p[0] - u) < 0.25, u               # 0.41 with that velocity believed



@pytest.mark.parametrize("u,moves", [(-0.12, False), (-0.7, True)])
def test_beside_the_gate_after_a_blind_spell_corners_are_not_believed(u, moves):
    cfg = config.load(overrides=["setup=loop_milk_carton_treadmill"])
    f, true = GateFilter(cfg), np.array([u, 1.0, 0.0])
    f.telemetry(0.0, np.zeros(3), np.zeros(3), f.hgate)
    f.x, f.t, f.last_fix = np.zeros(N), 0.0, -3.0
    f.x[:2], f.x[2], f.x[6], f.x[7], f.x[9] = (u, 1.2), 0.0, 0.0, -0.2, 1.0          # 0.2 m wrong; it looks towards the gate
    f.C = np.diag([.3, .3, .05, .1, .1, .1, .05, .03, .02, .1, .1, .1, 0.0, 0.0]) ** 2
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
    f.C = np.diag([.02, .02, .02, .05, .05, .05, .02, .02, .02, .05, .02, .02, 0.0, 0.0]) ** 2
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


# Eleven real flights of 2026-12-28 (flight-log.md): the telemetry as it came, and the corners the network found in every picture. No pictures.
REAL = np.load(__import__("pathlib").Path(__file__).parent / "data" / "laps_20261228.npz")
# when the range sensor was over the stool [s from the policy's start]
OVER_THE_STOOL = {"075541": [(1.90, 2.10)], "082124": [(2.00, 2.30)], "085134": [(3.30, 3.78)], "101341": [(1.94, 2.46)], "103954": [(2.10, 2.38)],
                  "123556": [(1.66, 1.90)], "170919": [(1.28, 1.86)], "180946": [(1.66, 2.10)], "210215": [(1.68, 1.92), (10.96, 11.02)],
                  "214608": [(1.66, 1.92), (8.72, 9.24), (15.56, 15.72)], "221630": [(1.53, 1.90), (11.98, 12.48)]}


def replay(flight):
    """A recorded flight through the filter as it is now, told to go on when the policy takes the sticks (t = 0) as the flight tool
    does. The filter, and the time of each of its looks at the stand's top."""
    tel, pic = REAL["tel_" + flight], REAL["pic_" + flight]
    f, k = GateFilter(config.load(overrides=["setup=loop_milk_carton_treadmill"])), 0
    f.lost_at = []
    for t, roll, pitch, yaw, vx, vy, vz, z, tof in tel.astype(float):
        while k < len(pic) and pic[k, 0] <= t:
            f.frame(float(pic[k, 0]) - 0.04, pic[k, 1:17].reshape(8, 2).astype(float), pic[k, 17:] > 0.4)
            k += 1
        f.go_on = f.go_on or t >= 0.0
        f.telemetry(t, np.array([roll, pitch, yaw]), np.array([vx, vy, vz]), -z, tof=tof / 1000)
        if t >= 0.0 and not f.ready:
            f.lost_at.append(t)
    return f


@pytest.mark.parametrize("flight", sorted(OVER_THE_STOOL))
def test_in_the_real_flights_the_stool_is_found_when_it_is_below_and_never_else(flight):
    f = replay(flight)
    on = [t for what, t, _ in f.events if what == "on"]
    assert len(on) == len(OVER_THE_STOOL[flight]), on
    for t, (a, b) in zip(on, OVER_THE_STOOL[flight]):
        assert a - 0.06 <= t <= b + 0.02
    # and it never knows nothing while the policy flies: with every picture looked at, three of these flights would have started again
    # 0.6 to 1.0 s into the first approach (the flight tool then lands, at 0.9 m/s towards the gate)
    assert not f.lost_at, f.lost_at[:3]


def lap_filter(**course):
    cfg = config.load(overrides=["setup=loop_milk_carton_treadmill"])
    cfg["course"].update(course)
    return GateFilter(cfg)


def test_it_knows_what_lies_where_under_it():
    f = lap_filter()
    assert f.known_at(-1.0, 0.0) == () and f.known_at(0.9, 0.0) == () and f.known_at(0.3, 0.5) == ()      # the floor, and nothing else near
    assert f.known_at(0.3, 0.0) == (0.13,) and f.known_at(0.56, 0.0) == (0.22,)     # well on the belt, and on its raised end
    assert set(f.known_at(0.45, 0.0)) == {0.13, 0.22} and 0.0 in f.known_at(0.3, 0.33)       # at the end's edge; at its side: the floor may be it
    assert {0.13, 0.27, 0.5775} <= set(f.known_at(-0.18, 0.0))                   # hood, belt and stool within reach of each other
    assert f.top_at(0.0, 0.0) == pytest.approx(0.65) and f.top_at(0.1, 0.0) == 0.5775           # the gate's lower bar on the stool


@pytest.mark.parametrize("told", [True, False])
def test_over_a_treadmills_end_the_height_is_right_if_it_is_told_of_it(told):
    """On the firmware in the simulator: behind the stool the range was to the treadmill's end, 0.22 m up. Taken for the floor's, the
    vehicle was 0.2 m too low as the filter thought, was sent up, and came back into the gate's upper bar."""
    f = lap_filter() if told else lap_filter(floor_boxes=[])
    x = np.zeros(N)
    x[[0, 2, 3, 9]] = 0.20, f.hgate - 0.86, 0.5, 1.0
    f.telemetry(-0.02, np.zeros(3), np.array([0.5, 0.0, 0.0]), 0.86, tof=0.86 - 0.13)
    f.x, f.C, f.t, f.last_fix, f.floor = x, np.diag(np.r_[[0.02] * 3, [0.05] * 3, [0.02] * 3, 0.05, 0.05, 0.05, 0.0, 0.0]) ** 2, 0.0, 0.0, 0.13
    worst, u, under = 0.0, 0.20, 0.13
    for i in range(1, 60):
        u += 0.02 * 0.5
        # its edge passes through the sensor's spot in 0.15 m: no step that anything could count
        was = under if i > 1 else 0.13
        under = 0.13 + 0.09 * float(np.clip((u - 0.34) / 0.15, 0, 1)) if u < 0.70 else 0.22 * float(np.clip((0.78 - u) / 0.08, 0, 1))
        # and the vehicle takes the floor that rises under it for its own sinking
        f.telemetry(0.02 * i, np.zeros(3), np.array([0.5, 0.0, (under - was) / 0.02]), 0.86 - (under - 0.13), tof=0.86 - under)
        f.x, f.C = f._advance(f.x, f.C, f.t, 0.02 * i, correct=True)
        f.t = 0.02 * i
        if 0.60 < u < 0.66:
            worst = max(worst, abs(f.hgate - f.x[2] - 0.86))
    assert (worst < 0.05) if told else (worst > 0.07)


def test_one_wild_picture_does_not_move_a_filter_that_sees_the_gate():
    """Flight 9 of 2026-12-28, replayed: two corners of one picture, 0.7 m before the gate, put the vehicle a metre aside."""
    fl, f = Flight(seed=4, outliers=0.0), GateFilter(CFG)
    t, k, wild = 0.0, 0, 0
    while t < 5.0:
        f.telemetry(**fl.telemetry(t))
        while (k + 1) / 41 + fl.latency <= t:
            k += 1
            uv, use = fl.corners(k / 41)
            if f.ready and 3.0 < k / 41 < 3.03:
                uv, wild = uv + np.array([70.0, 25.0]), wild + 1               # all of them, the same way: nothing in it to refuse
            f.frame(k / 41, uv, use)
        if 3.0 < t < 3.3:
            assert np.linalg.norm(f.state(t).p[:2] - fl.truth(t)[0][:2]) < 0.08, t
        t += 0.02
    assert wild == 1


def with_fixes(end, blind, rate=8.0, late=0.15, noise=0.02, wrong=None, seed=3, floor=0.0, fl=None, lift=False, offset=None, false=None):
    """Flight.run with the corners gone in `blind` and, there, the camera's position from somewhere else (pictures
    matched against a map of the room): `rate` a second, `late` s after they were true."""
    fl = fl or Flight(seed=seed)
    f, err, t, k, j = GateFilter(CFG), [], 0.0, 0, 0
    rng = np.random.default_rng(seed)
    while t < end:
        if lift:                                                   # what the vehicle is told, as it is told
            a = fl.truth(t + 0.02)[2]
            f.order(t, a[0], a[1], 0.0, lift=fl.lift(t + 0.02))
        tel = fl.telemetry(t)
        tel["height"] -= floor * (blind[0] < t < blind[1])          # something stands under it there
        f.telemetry(**tel)
        f.go_on = false is not None and t > blind[0]                # the policy flies by then: no beginning again
        while (k + 1) / 41 + fl.latency <= t:
            k += 1
            uv, use = fl.corners(k / 41)
            if blind[0] < k / 41 < blind[1]:
                use[:] = False
                if false is not None:                              # something there looks like corners, where they are not
                    uv, use = uv + false, np.ones(8, bool)
            f.frame(k / 41, uv, use)
        while rate and (j + 1) / rate + late <= t:
            j += 1
            tc = j / rate
            if blind[0] < tc < blind[1] or offset is not None or false is not None:          # with an offset: all the time, as in a flight
                p, _, a = fl.truth(tc)
                cam = p + body_rot(a[0], a[1], a[2] + fl.psi) @ np.array(CFG["vehicle"]["camera"]["position"])
                f.position(tc, cam + rng.normal(0, noise, 3) + (wrong if wrong is not None and j % 5 == 0 else 0.0)
                           + (0.0 if offset is None else offset))
        if f.ready:
            s = f.state(t)
            p, v, _ = fl.truth(t)
            err.append(np.r_[t, s.p - p, s.v - v, s.age])
        t += 0.02
    return np.array(err)


def test_positions_from_a_map_of_the_room_keep_it_right_where_the_gate_is_out_of_view():
    alone = with_fixes(8.0, (4.5, 9.0), rate=0)
    e = with_fixes(8.0, (4.5, 9.0))
    end = e[e[:, 0] > 6.0]
    assert np.abs(alone[-1, 1:4]).max() > 0.10                 # 3.5 s without anything: it has drifted
    assert np.sqrt((end[:, 1:4] ** 2).mean(0)).max() < 0.03    # as good as the positions it is given (2 cm)
    assert np.sqrt((end[:, 4:7] ** 2).mean(0)).max() < 0.08
    assert end[:, 7].max() < 0.5                               # and says how old its last position is


def test_a_wrong_position_from_the_map_does_not_move_it():
    e = with_fixes(8.0, (4.5, 9.0), wrong=np.array([0.5, -0.4, 0.2]))
    assert np.sqrt((e[e[:, 0] > 6.0][:, 1:4] ** 2).mean(0)).max() < 0.04      # 0.64 m off would show


def test_with_positions_from_the_map_the_height_is_the_cameras_not_the_range_to_whatever_lies_below():
    alone = with_fixes(8.0, (4.5, 9.0), rate=0, floor=0.25)
    e = with_fixes(8.0, (4.5, 9.0), floor=0.25)
    assert np.abs(alone[-1, 3]) > 0.15                          # the range alone: wrong by what lies below
    assert np.abs(e[e[:, 0] > 5.0][:, 3]).max() < 0.08


class Bobbing(Flight):
    """Flight, but from 4.5 s on the vehicle works its throttle: up and down by 9 cm with up to 4.4 m/s2."""

    def truth(self, t):
        p, v, a = super().truth(t)
        f = max(0.0, t - 4.5)
        return p + [0, 0, 0.09 * (1 - np.cos(7 * f))], v + [0, 0, 0.63 * np.sin(7 * f)], a

    def lift(self, t):
        """Thrust over weight."""
        return 1.0 - 4.41 * np.cos(7 * max(0.0, t - 4.5)) * (t > 4.5) / 9.80665


def test_what_the_throttle_does_to_the_height_is_not_waited_for():
    """Positions from the map come 0.15 s late: a vehicle that works its throttle has moved 5 cm by then. The throttle it
    was told says so at once."""
    late = with_fixes(8.0, (4.5, 9.0), fl=Bobbing(seed=3))
    e = with_fixes(8.0, (4.5, 9.0), fl=Bobbing(seed=3), lift=True)
    rms = lambda x: np.sqrt((x[x[:, 0] > 5.0][:, 3] ** 2).mean())      # noqa: E731
    assert rms(late) > 0.05 and rms(e) < 0.03


def test_a_gate_that_is_not_where_the_map_has_it_is_where_its_corners_are():
    """The gate was moved by 6 cm after the map was made: positions from the map are all 6 cm off. While the corners
    are in view the difference shows, and is taken off when they are not."""
    off = np.array([0.06, -0.06, 0.05])
    e = with_fixes(8.0, (5.7, 9.0), offset=off)                 # in view until it has come half a metre nearer, as in a lap
    end = e[e[:, 0] > 6.0]
    assert np.sqrt((end[:, 1:4] ** 2).mean(0)).max() < 0.03
    assert np.abs(end[:, 1:4].mean(0)).max() < 0.02


def test_what_looks_like_corners_does_not_move_it_while_the_map_says_where_it_is():
    """Beside the gate, looking along it, the network found corners where there were none, image after image. The filter
    doubted itself and went over to them: 88 cm wrong, with positions from the map arriving all the time (closed loop,
    lap 2 of a flight, 2026-12-30)."""
    e = with_fixes(8.0, (4.5, 9.0), false=np.array([150.0, -60.0]))
    off = np.abs(e[e[:, 0] > 4.5][:, 1:4])
    assert off[:, :2].max() < 0.05 and off[:, 2].max() < 0.10        # (the height: from late positions alone, without the throttle)


def hovering(at, sd=0.02):
    """A filter that is sure to hover at `at`, and what goes on there: telemetry and orders up to t = 0."""
    f = GateFilter(CFG)
    f.telemetry(-0.02, np.zeros(3), np.zeros(3), f.hgate - at[2])
    f.telemetry(0.0, np.zeros(3), np.zeros(3), f.hgate - at[2])
    f.x, f.C, f.t, f.last_fix = np.zeros(N), np.diag(np.full(N, sd)) ** 2, 0.0, 0.0
    f.x[:3], f.x[9] = at, 1.0
    return f


@pytest.mark.parametrize("known", [True, False])
def test_the_stands_edge_does_not_move_it_while_the_map_says_where_it_is(known):
    """0.4 m before the gate the range sensor saw what it took for the stand's edge: 28 and 34 cm forward at once, and into the post
    (closed loop in the measured room, 2026-12-30)."""
    f = hovering([-0.40, 0.0, 0.0])
    f.last_map = -0.3 if known else -np.inf
    f._put(0.0, 0.30, "on")
    assert (abs(f.x[0] + 0.40) < 0.01) == known


@pytest.mark.parametrize("known", [True, False])
def test_a_gate_seen_from_its_side_does_not_move_it_while_the_map_says_where_it_is(known):
    """Beside the gate its corners lie on two lines: two of them, a little wrong, moved the filter by 12 cm in every other lap."""
    at = np.array([-0.05, 0.62, 0.0])
    f = hovering(at, sd=0.08)
    f.x[6] = np.radians(-90)
    f.C[6:9, 6:9] = np.eye(3) * 0.01 ** 2                         # its heading and its camera's mount are known
    f.last_map = -0.1 if known else -np.inf
    uv, z = f._predict_uv(f.x, np.zeros(3))
    see = (z > 0.03) & (uv > 10).all(1) & (uv < [630, 470]).all(1)
    assert see.sum() >= 2
    f.t = -0.02
    f._corners(0.0, uv + np.array([50.0, 10.0]), see)
    assert (np.abs(f.x[:3] - at).max() < 0.02) == known


def test_a_filter_that_is_sure_and_wrong_comes_back_to_the_map():
    """It refused one position from the map after the other, because it was sure of itself, until it hit the post."""
    f, true = hovering([-0.40, 0.0, 0.0]), np.array([-0.70, 0.05, 0.0])
    for i in range(1, 60):
        t = 0.02 * i
        f.telemetry(t, np.zeros(3), np.zeros(3), f.hgate)
        f.frame(t - 0.02, np.zeros((8, 2)), np.zeros(8, bool))
        if i % 6 == 0:
            f.position(t - 0.12, true + body_rot(0, 0, 0) @ f.off)
        if t > 0.62:                                              # five positions
            assert np.abs(f.state(t).p[:2] - true[:2]).max() < 0.08, t


def test_a_late_position_is_held_against_where_it_was_then_though_it_has_turned_since():
    """0.2 s at 4 m/s2 are 8 cm beside the straight line of its velocity now: a right position moved a right filter."""
    f, v = hovering([-0.60, 0.0, 0.0], sd=0.05), 0.0
    p, was = np.array([-0.60, 0.0, 0.0]), []
    for i in range(1, 21):                                        # a filter that knows exactly what it does: 4 m/s2 to the right
        p, v = p + [0.0, 0.02 * (v + 0.04), 0.0], v + 0.08
        f.x[:3], f.x[4], f.t = p, v, 0.02 * i
        f.went.append((f.t - 0.02, f.t, np.array([0.0, 0.08, 0.0])))
        was.append(p.copy())
    f.position(0.2, was[9] + body_rot(0, 0, 0) @ f.off)
    assert np.abs(f.x[:3] - p).max() < 0.01


def test_three_positions_that_agree_with_each_other_and_not_with_it_are_right():
    """The rule of tAInyPilot: refused three times in a row, by the same difference: over to there."""
    f, wrong = hovering([-0.40, 0.0, 0.0], sd=0.003), np.array([-0.30, 0.05, 0.0])
    for i in range(3):
        f.C = np.diag(np.full(N, 0.003)) ** 2                    # however sure of itself it is
        f.position(-0.001 * i, f.x[:3] + (wrong if i < 2 else wrong + 0.02) + body_rot(0, 0, 0) @ f.off)
    assert np.abs(f.x[:3] - [-0.70, 0.05, 0.0]).max() < 0.04
    f = hovering([-0.40, 0.0, 0.0], sd=0.003)
    for i in range(3):                                            # three that do not agree: matched wrongly, each its own way
        f.C = np.diag(np.full(N, 0.003)) ** 2
        f.position(-0.001 * i, f.x[:3] + np.roll(wrong, i) + body_rot(0, 0, 0) @ f.off)
    assert np.abs(f.x[:3] - [-0.40, 0.0, 0.0]).max() < 0.02


def test_how_far_a_late_position_may_be_off_counts_that_position_and_speed_err_together():
    """After a second without positions the errors of place and speed go together: where it was 0.2 s ago is known better than the two
    apart would have it, and a wrong position is told sooner."""
    f = hovering([-0.60, 0.0, 0.0])
    A = np.eye(N)
    A[range(3), range(3, 6)] = 1.0                                 # a second with a speed wrong by 0.15 m/s
    f.C = A @ np.diag(np.r_[np.full(3, 0.03), np.full(3, 0.15), np.full(N - 6, 0.01)]) ** 2 @ A.T
    f.t, C, late = 0.2, f.C.copy(), 0.2
    r = np.array([0.30, 0.0, 0.0])
    f.position(0.0, f.x[:3] + r + body_rot(0, 0, 0) @ f.off, sd=0.03)
    H = np.zeros((3, N))
    H[range(3), range(3)], H[range(3), range(3, 6)] = 1.0, -late
    assert f.fixes[-1][1] == pytest.approx(r @ np.linalg.solve(H @ C @ H.T + 0.03 ** 2 * np.eye(3), r), rel=1e-3)


def test_a_gate_does_not_stand_a_quarter_of_a_metre_from_where_the_map_has_it():
    """From afar a frame says little about the heading, and with a heading wrong the place beside it is wrong: the filter began 0.3 m off,
    took the difference for the gate's having been moved, and at the gate, on the map's positions alone, went over there. So much is not a
    moved gate but a wrong start: the map is right."""
    at, true = np.array([-0.8, 0.0, 0.0]), np.array([-0.98, -0.26, 0.0])
    f = hovering(at, sd=0.05)
    f.used, f.last_corners = 8, 0.0
    for i in range(4):                                               # (each from a picture of its own)
        f.position(-0.001 * i, true + body_rot(0, 0, 0) @ f.off)
    assert np.abs(f.map_off).max() < 0.02 and np.abs(f.x[:2] - true[:2]).max() < 0.05
    f = hovering(at, sd=0.02)                                        # moved by a few centimetres: learned, as before
    f.used, f.last_corners, f.began = 8, 0.0, at[:2] - [0.5, 0.0]
    for i in range(12):
        f.position(-0.001 * i, at + [0.06, -0.05, 0.0] + body_rot(0, 0, 0) @ f.off)
    assert np.abs(f.map_off - [0.06, -0.05, 0.0]).max() < 0.02 and np.abs(f.x[:3] - at).max() < 0.01


def test_an_accepted_position_leaves_less_than_the_opening_has_room_for():
    """What is left after the first position taken again is up to sqrt(gamma R) (Lean: Kalman/Recovery, residual_le). With gamma = 48 that
    was 21 cm, and the opening has 15 on each side."""
    worst = 0.0
    for d in np.linspace(0.02, 0.60, 59):
        f = hovering([-0.40, 0.0, 0.0])
        for i in range(6):
            if f.position(-0.001 * i, np.array([-0.40, d, 0.0]) + body_rot(0, 0, 0) @ f.off):
                break
        worst = max(worst, abs(f.x[1] - d))
    assert worst < 0.10


def test_where_the_gate_stands_in_the_map_is_not_learned_standing_still():
    """A heading wrong by e puts the gate wrong by e times the distance, and the vehicle wrong by as much the other way: nothing looks
    wrong (Lean: MapOffset, error_opposite), unless the vehicle has moved (offset_determined_iff_of_views). In the hover before the start, 1.3 m away, it learned just that."""
    f = hovering([-1.3, 0.0, 0.0])
    f.used, f.last_corners = 8, 0.0
    for i in range(12):
        f.position(-0.001 * i, np.array([-1.3, 0.08, 0.0]) + body_rot(0, 0, 0) @ f.off)
    assert np.abs(f.map_off).max() < 0.001


def test_a_velocity_corrected_since_is_corrected_all_the_way_back():
    """Audit of 2026-12-30 (Lean: way_error_of_corrected): it believed in 1 m/s for 0.4 s, then the corners told it that it stood still. The
    way since a late position was still counted with 1 m/s, 39 cm, while the correction's gain stood for none."""
    f = hovering([-0.60, 0.0, 0.0], sd=0.1)
    f.x[3] = 1.0
    for i in range(1, 21):
        f.telemetry(0.02 * i, np.zeros(3), np.zeros(3), f.hgate)
        f.frame(0.02 * i - 0.02, np.zeros((8, 2)), np.zeros(8, bool))
    f.x[3:6] = 0.0
    assert np.abs(f._way_since(f.t - 0.3)).max() < 0.01


def test_two_observations_of_one_telemetry_row_do_not_count_the_same_twice():
    """Audit of 2026-12-30 (Lean: stale_counterexample): two velocities that go together, both read 0.4, came out as 0.25 and 0.35."""
    f = hovering([-0.60, 0.0, 0.0])
    f.x[3:6], f.C = 0.0, np.diag(np.full(N, 1e-12))
    f.C[3, 3] = f.C[4, 4] = 1.0
    f.C[3, 4] = f.C[4, 3] = 0.9
    f.tel.clear()
    for i in range(5):
        f.tel.append((0.02 * i, np.zeros(3), np.array([0.4, 0.4, 0.0]), f.hgate, True, True, None, 0.0))
    x, _ = f._advance(f.x, f.C, 0.0, 0.02, True)
    assert abs(x[3] - x[4]) < 0.01 and x[3] > 0.2


def test_four_corners_of_one_square_are_no_start():
    """Audit of 2026-12-30 (Lean: size_confusion): the frame's corners taken for the opening's fit without a residual, 0.3 m from where the
    vehicle is. Corners of both squares contradict each other then."""
    for both in (False, True):
        f, true = GateFilter(CFG), np.array([-1.5, 0.1, 0.05])
        for i in range(12):
            f.telemetry(0.02 * i, np.zeros(3), np.zeros(3), f.hgate - true[2])
            uv, _ = GC.project(f.P, true + f.off, camera_rot(-0.2, 0.0), f.cam)
            use = np.array([0, 1, 1, 0, 0, 1, 1, 0], bool) if both else np.arange(8) < 4
            if i:
                f.frame(0.02 * i - 0.02, uv, use)
        assert f.ready == both or both and f.starts                       # with two of each it may take longer, but it may


def test_four_corners_of_one_square_are_a_start_where_the_map_has_it_too():
    """The map knows which of the two squares it is: three of 48 simulated flights never began without."""
    for off, starts in ((0.0, True), (0.35, False)):
        f, true = GateFilter(CFG), np.array([-1.5, 0.1, 0.05])
        for i in range(14):
            f.telemetry(0.02 * i, np.zeros(3), np.zeros(3), f.hgate - true[2])
            uv, _ = GC.project(f.P, true + f.off, camera_rot(-0.2, 0.0), f.cam)
            f.position(0.02 * i, true + f.off + [off, 0.0, 0.0])
            if i:
                f.frame(0.02 * i - 0.02, uv, np.arange(8) < 4)
        assert f.ready == starts


def test_with_the_place_right_and_every_corner_refused_it_is_the_cameras_mount_that_is_wrong():
    """Three of 48 simulated flights never began: the first images had given a wrong height and a mounting pitch to go with it (Lean:
    height_error_of_unknown_pitch). The map put the height right, and all eight corners were refused for ever after."""
    true = np.array([-1.3, -0.09, -0.12])
    f = hovering(true, sd=0.03)
    f.x[7:9] = np.radians([-20.0, 0.0])                              # MP, MR: the camera looks 11 deg down, it thinks 20
    f.mount_known, f.locked, f.sharp = np.radians([-20.0, 0.0]), True, 99
    seen = []
    for i in range(1, 150):
        t = 0.02 * i
        f.telemetry(t, np.zeros(3), np.zeros(3), f.hgate - true[2])
        uv, _ = GC.project(f.P, true + f.off, camera_rot(np.radians(-11.0), 0.0), f.cam)
        f.frame(t - 0.02, uv, np.ones(8, bool))
        if i % 6 == 0:
            f.position(t - 0.12, true + f.off)
        seen.append(f.used)
    assert min(seen[-20:]) >= 6 and abs(np.degrees(f.x[7]) + 11.0) < 1.5
    assert np.abs(f.x[:3] - true).max() < 0.04


@pytest.mark.parametrize("true, yaw", [([-0.95, 0.0, 0.15], -8.0), ([-1.37, -0.11, 0.37], -11.0), ([-1.20, 0.15, 0.10], 18.0)])
def test_begun_with_a_wrong_heading_it_begins_again_from_where_the_map_has_it(true, yaw):
    """Two of 96 simulated flights never began: from five corners the first images had given a place 0.4 m off and a heading 17 deg off that go
    together (Lean: MapOffset, ambiguous_iff). The map put the place right; with the heading wrong no corner fitted ever after."""
    true, f = np.array(true), GateFilter(CFG)
    Rb, mount = body_rot(0.0, 0.0, np.radians(yaw)), np.radians([-11.0, -1.0])
    for i in range(1, 120):
        t = 0.02 * i
        f.telemetry(t, np.zeros(3), np.zeros(3), f.hgate - true[2])
        if i == 10:                                                      # what those images gave
            f.x, f.C, f.t, f.last_fix = np.zeros(N), np.diag(np.full(N, 0.02)) ** 2, t - 0.02, t - 0.02
            f.x[:3], f.x[6], f.x[7:9], f.x[9] = true + [0.05, 0.4, 0.0], np.radians(yaw - 17.0), mount, 0.8
        if i > 10:
            uv, z = GC.project(f.P, true + Rb @ f.off, Rb @ camera_rot(*mount), f.cam)
            use = (z > 0.03) & (uv > 0).all(1) & (uv < [639, 479]).all(1)
            assert use.sum() >= 4
            f.frame(t - 0.02, uv, use)
        if i % 6 == 0:
            f.position(t - 0.12, true + Rb @ f.off)
    assert f.ready and f.used >= 4
    assert np.abs(f.x[:3] - true).max() < 0.05 and abs(np.degrees(f.x[6]) - yaw) < 4.0


def test_a_velocity_that_errs_for_a_few_rows_is_not_believed_like_one_that_errs_anew_every_row():
    """On a real flight (2026-12-29 09:21) the vehicle's velocity was off by 0.15 m/s for 0.06 s at a time. Rows of 0.02 s counted as if they erred
    apart from each other took the filter's place along: 40 % of simulated flights instead of 96 %."""
    def spread():
        out = []
        for seed in range(6):
            g, f, x, p = np.random.default_rng(seed), hovering([-0.60, 0.0, 0.0]), np.zeros(2), np.array([-0.60, 0.0, 0.0])
            for i in range(1, 250):
                t = 0.02 * i
                x = x * np.exp(-1 / 3) + 0.15 * np.sqrt(1 - np.exp(-2 / 3)) * g.normal(0, 1, 2)
                f.order(t, 0.0, 0.0, 0.0, lift=1.0)
                f.telemetry(t, np.zeros(3), np.r_[x, 0.0], f.hgate)
                f.frame(t - 0.02, np.zeros((8, 2)), np.zeros(8, bool))
                if i % 6 == 0:
                    f.position(t - 0.2, p + f.off + g.normal(0, 0.02, 3))
                if t > 1.0:
                    out.append(np.r_[f.state(t).p[:2] - p[:2], f.state(t).v[:2]])
        return np.array(out).std(0)
    e = spread()
    assert e[:2].max() < 0.026 and e[2:].max() < 0.07, e              # they were 0.033 and 0.13


def test_what_carries_it_beside_its_tilt_is_learned_from_the_map_and_known_when_the_map_is_gone():
    """The vehicle takes itself for level with 1.5 deg of tilt: 0.26 m/s2, 13 cm in a second without a position, and as much again on the way
    down to the floor."""
    f, b, p, v, rng = hovering([-0.9, 0.0, 0.0]), np.radians(1.5), np.array([-0.9, 0.0, 0.0]), np.zeros(3), np.random.default_rng(1)
    errs = []
    for i in range(1, 350):
        t = 0.02 * i
        told = 0.10 * np.sin(1.5 * t)                                   # it goes to and fro
        v[1] += 0.02 * 9.81 * np.tan(told + b)
        v[1] -= 0.02 * 9.81 * np.tan(b)                                 # held in place by its pilot, who leans against it
        v[1] -= 0.02 * 1.1 * v[1]                                       # and by the air
        p = p + 0.02 * v
        f.order(t, told - b, 0.0, 0.0, lift=1.0)
        f.telemetry(t, np.array([told - b, 0.0, 0.0]), v + rng.normal(0, 0.15, 3) * [1, 1, 0], f.hgate)
        f.frame(t - 0.02, np.zeros((8, 2)), np.zeros(8, bool))
        if i % 6 == 0 and t < 6.0:
            f.position(t, p + body_rot(told, 0, 0) @ f.off + rng.normal(0, 0.02, 3))
        if t > 6.8:
            errs.append(abs(f.state(t).p[1] - p[1]))
    assert 0.3 < f.state(6.98).pull[1] / (9.81 * np.tan(b)) < 1.3       # the way there is slow: it trusts the vehicle's velocity as well
    assert np.mean(errs) < 0.08


@pytest.mark.parametrize("careful, most", [(True, 0.07), (False, None)])
def test_with_corners_alone_it_keeps_its_place_for_a_second_without_any(careful, most):
    """Corners for 4 s, then none for 1 s, with the velocity and the tilt as wrong as on a real flight."""
    off = []
    for seed in range(8):
        g, f, b, x = np.random.default_rng(seed), GateFilter(CFG), np.radians(1.2) * (-1) ** seed, np.zeros(2)
        f.careful = careful
        for i in range(1, 251):
            t = 0.02 * i
            p = np.array([-1.1, 0.10 * np.sin(1.5 * t), 0.0])
            v, a = np.array([0.0, 0.15 * np.cos(1.5 * t), 0.0]), -0.225 * np.sin(1.5 * t)
            roll = np.arctan((a + 1.1 * v[1]) / 9.81)                    # against the air as well
            x = x * np.exp(-1 / 3) + 0.15 * np.sqrt(1 - np.exp(-2 / 3)) * g.normal(0, 1, 2)
            f.order(t, roll - b, 0.0, 0.0, lift=1.0)
            f.telemetry(t, np.array([roll - b, 0.0, 0.0]), v + np.r_[x, 0.0] + g.normal(0, 0.03, 3), f.hgate)
            uv, _ = GC.project(f.P, p + body_rot(roll, 0, 0) @ f.off, body_rot(roll, 0, 0) @ camera_rot(-0.2, 0.0), f.cam)
            f.frame(t - 0.02, uv + g.normal(0, 1.5, uv.shape), np.ones(8, bool) if t < 4.0 else np.zeros(8, bool))
        off.append(abs(f.state(5.0).p[1] - p[1]))
    if careful:
        assert np.mean(off) < most, off
    test_with_corners_alone_it_keeps_its_place_for_a_second_without_any.__dict__.setdefault("seen", {})[careful] = np.mean(off)
    seen = test_with_corners_alone_it_keeps_its_place_for_a_second_without_any.seen
    if len(seen) == 2:
        assert seen[True] < 0.7 * seen[False], seen


@pytest.mark.parametrize("careful", [True, False])
def test_one_picture_beside_the_gate_does_not_move_a_careful_filter(careful):
    """After 3.4 s without corners it was 3 cm off. Then one picture from beside the gate with five false corners: 32 to 182 cm off, in four of 56
    simulated flights with corners alone."""
    at = np.array([-0.18, 0.88, -0.07])
    f = hovering(at, sd=0.10)
    f.careful, f.go_on, f.x[6], f.last_fix = careful, True, np.radians(-75), -3.4
    f.C[6:9, 6:9] = np.eye(3) * 0.02 ** 2
    before = f.x[:3].copy()
    uv, z = f._predict_uv(np.r_[at + [0.32, -0.11, 0.0], f.x[3:]], np.zeros(3))
    f.t = -0.02
    f._corners(0.0, uv, (z > 0.03) & (uv > 5).all(1) & (uv < [635, 475]).all(1))
    moved = np.abs(f.x[:2] - before[:2]).max()
    assert moved < 0.01 if careful else f.used == 0 or moved > 0.05


def test_after_long_without_corners_it_takes_three_pictures_to_move_a_careful_filter_far():
    at = np.array([-0.70, 0.30, 0.0])
    f = hovering(at, sd=0.15)
    f.careful, f.go_on, f.last_fix = True, True, -3.0
    f.x[6] = np.radians(-20)
    moved = []
    for i in range(4):
        uv, z = f._predict_uv(np.r_[at + [0.0, -0.30, 0.0], f.x[3:]], np.zeros(3))
        f._corners(0.02 * i, uv, (z > 0.03) & (uv > 5).all(1) & (uv < [635, 475]).all(1))
        moved.append(abs(f.x[1] - at[1]))
    assert max(moved[:2]) < 0.01 and moved[3] > 0.15


def test_pictures_from_beside_the_gate_do_not_turn_a_careful_filter_round():
    """Ten images in a row put it on the other side of the gate, 2 m away, and it went there; it had been 15 cm off after 3.2 s without corners."""
    f, at = hovering([0.15, 0.95, 0.0], sd=0.1), np.array([0.15, 0.95, 0.0])
    f.careful, f.go_on, f.last_fix = True, True, -3.2
    f._alone = lambda *a, **k: (np.array([-0.15, -1.0, 0.0]), 0.3, -0.2, 0.0, 6)
    uv = np.full((8, 2), 300.0) + np.arange(16).reshape(8, 2) * 9.0
    for i in range(14):
        f.t = f.last_fix = f.last_fix if i else -3.2
        f.used = 0
        f._check(0.02 * i, uv, np.ones(8, bool))
    assert np.abs(f.x[:2] - at[:2]).max() < 0.02


def test_corners_never_take_a_careful_filter_a_metre_away():
    """Behind the gate six false corners, picture after picture, took it 1.5 m away after 2.3 s in which it had stayed within 7 cm."""
    f, at = hovering([0.44, 0.76, 0.0], sd=0.2), np.array([0.44, 0.76, 0.0])
    f.careful, f.go_on, f.last_fix, f.rear = True, True, -2.3, False
    f.x[:3] = at = np.array([-0.90, 0.30, 0.0])
    f.x[6], f.gate_sigma = np.radians(-15), 50.0
    for i in range(6):
        uv, z = f._predict_uv(np.r_[at + [0.9, 0.6, 0.0], f.x[3:]], np.zeros(3))
        uv = np.where(np.isfinite(uv), uv, 300.0)
        f._corners(0.02 * i, uv, np.ones(8, bool))
    assert np.abs(f.x[:2] - at[:2]).max() < 0.02


@pytest.mark.parametrize("n, moves", [(3, False), (5, True)])
def test_behind_the_gate_or_after_a_while_a_careful_filter_wants_four_corners(n, moves):
    """Two false corners behind the gate, picture after picture, took it 0.35 m aside and into the post."""
    at = np.array([-0.95, 0.10, 0.0])
    f = hovering(at, sd=0.10)
    f.careful, f.go_on, f.last_fix, f.x[6] = True, True, -0.8, 0.0
    uv, z = f._predict_uv(np.r_[at + [0.0, -0.08, 0.0], f.x[3:]], np.zeros(3))
    use = np.zeros(8, bool)
    use[np.flatnonzero((z > 0.03) & (uv > 5).all(1) & (uv < [635, 475]).all(1))[:n]] = True
    assert use.sum() == n
    f._corners(0.02, uv, use)
    assert (np.abs(f.x[:3] - at).max() > 0.02) == moves


@pytest.mark.parametrize("v, careful, right", [(0.60, True, True), (0.60, False, False), (1.10, True, False)])
def test_beside_the_gate_where_nothing_lies_the_range_is_the_height(v, careful, right):
    """On the firmware in the simulator, and in three of ten passes of real flights: over the stool the vehicle's own height goes 0.2 to
    0.4 m wrong, and with it the height of the floor behind it. Beside the gate the floor is bare; 1 m beside it there may be a bed."""
    f = GateFilter(config.load(overrides=["setup=loop_corners_treadmill"]))
    f.careful = careful
    x = np.zeros(N)
    x[[0, 1, 2, 4, 9]] = 0.3, v, f.hgate - 0.86, 0.0, 1.0
    f.x, f.C = x, np.diag(np.r_[[0.05] * 3, [0.10] * 3, [0.02] * 3, 0.05, 0.05, 0.05, 0.0, 0.0]) ** 2
    f.t, f.last_fix, f.floor, f.stepped = 0.0, -1.0, 0.26, -0.5
    rng = np.random.default_rng(1)
    f.telemetry(-0.02, np.zeros(3), np.zeros(3), 0.86, tof=0.60)
    for i in range(1, 21):
        f.telemetry(0.02 * i, np.zeros(3), np.zeros(3), 0.86, tof=0.60 + rng.normal(0, 0.008))
        f.x, f.C = f._advance(f.x, f.C, f.t, 0.02 * i, correct=True)
        f.t = 0.02 * i
    assert abs(f.hgate - f.x[2] - (0.60 if right else 0.86)) < 0.05


@pytest.mark.parametrize("trouble", [True, False])
def test_just_behind_the_stool_a_range_that_grows_steadily_is_a_climb(trouble):
    """The firmware in the simulator, behind the stool, where the range is nothing or 6 cm by turns: it climbed at 0.5 m/s and said it was
    level. Over the treadmill's end the range could be to three heights, but it grew by 0.5 m/s whatever lay there."""
    f = GateFilter(config.load(overrides=["setup=loop_corners_treadmill"]))
    f.careful = True
    x = np.zeros(N)
    x[[0, 1, 2, 9]] = 0.45, 0.10, f.hgate - 0.86, 1.0
    f.x, f.C = x, np.diag(np.r_[[0.05] * 3, [0.10] * 3, [0.02] * 3, 0.05, 0.05, 0.05, 0.0, 0.0]) ** 2
    f.t, f.last_fix, f.floor = 0.0, -1.0, 0.13
    rng, h = np.random.default_rng(2), 0.86
    for i in range(-10, 26):
        t = 0.02 * i
        h += 0.02 * 0.5 * (i > 0)
        gone = trouble and i < 0
        f.telemetry(t, np.zeros(3), np.zeros(3), 0.86, tof=(0.06 if i % 2 else 0.0) if gone else h - 0.22 + rng.normal(0, 0.006))
        if i > 0:
            f.x, f.C = f._advance(f.x, f.C, f.t, t, correct=True)
            f.t = t
    climb = -f.x[5]
    assert 0.3 < climb < 0.6 if trouble else climb < 0.2             # without such trouble before it the vehicle's own rate is the better one


_PATH_CACHE = {}


def path(flight, careful):
    """The recorded flight's path by the filter: rows of t, place, corners used."""
    key = (flight, careful)
    if key in _PATH_CACHE:
        return _PATH_CACHE[key]
    tel, pic = REAL["tel_" + flight], REAL["pic_" + flight]
    f, k, out = GateFilter(config.load(overrides=["setup=loop_corners_treadmill"])), 0, []
    f.careful = careful
    for t, roll, pitch, yaw, vx, vy, vz, z, tof in tel.astype(float):
        while k < len(pic) and pic[k, 0] <= t:
            f.frame(float(pic[k, 0]) - 0.04, pic[k, 1:17].reshape(8, 2).astype(float), pic[k, 17:] > 0.4)
            k += 1
        f.go_on = f.go_on or t >= 0.0
        f.telemetry(t, np.array([roll, pitch, yaw]), np.array([vx, vy, vz]), -z, tof=tof / 1000)
        if f.ready:
            out.append(np.r_[t, f.state(t).p, f.used])
    _PATH_CACHE[key] = res = np.array(out)
    return res


@pytest.mark.parametrize("flight", sorted(OVER_THE_STOOL))
def test_on_the_real_flights_a_careful_filter_does_not_stay_away_from_a_gate_in_full_view(flight):
    """Tuned on the simulator alone it refused, for 10 s of one flight, seven and eight corners picture after picture that all said it was
    1.2 m wrong. The plain filter with seven corners in view is the reference."""
    a, b = path(flight, False), path(flight, True)
    k = np.searchsorted(b[:, 0], a[:, 0]).clip(0, len(b) - 1)
    full = (a[:, 4] >= 7) & (a[:, 0] > 0)
    off = np.linalg.norm(a[full, 1:3] - b[k][full, 1:3], axis=1)
    assert full.sum() < 20 or np.median(off) < 0.08 and np.percentile(off, 90) < 0.3, (full.sum(), np.percentile(off, [50, 90]))


@pytest.mark.parametrize("n, comes", [(8, True), (6, False)])
def test_seven_corners_that_go_on_agreeing_are_the_gate(n, comes):
    f, at = hovering([-0.35, 1.2, 0.0], sd=0.1), np.array([-0.95, 0.35, 0.0])
    f.careful, f.go_on, f.last_fix = True, True, -3.2
    f._alone = lambda *a, **k: (at, 0.1, -0.2, 0.0, n)
    uv = np.full((8, 2), 300.0) + np.arange(16).reshape(8, 2) * 9.0
    for i in range(14):
        f.used = 0
        f._check(0.02 * i, uv, np.ones(8, bool))
    assert (np.abs(f.x[:2] - at[:2]).max() < 0.05) == comes


def test_two_good_pictures_and_a_wild_one_do_not_turn_a_careful_filter():
    """0.97 s into flight 214608: the third picture in a row that wanted it elsewhere wanted it somewhere else than the two before, 0.37 m aside
    and turned by 50 deg, and was followed. It went through the gate thinking itself 0.3 m beside it."""
    a, b = path("214608", False), path("214608", True)
    k = np.searchsorted(b[:, 0], a[:, 0]).clip(0, len(b) - 1)
    m = (a[:, 0] > 0.3) & (a[:, 0] < 2.0)
    assert np.linalg.norm(a[m, 1:3] - b[k][m, 1:3], axis=1).max() < 0.22


def held_up(stop, then=None):
    """Corners for 4 s, then no picture at all until `stop`, while the vehicle climbs at 0.4 m/s although its throttle, as the filter knows
    it, says that it does not. then: when the pictures of that time come, all at once. Returns the filter and its error in height [m]
    at `stop`, and the largest since `then`."""
    f, off, kept, after = GateFilter(CFG), None, [], []
    f.careful = True
    g = np.random.default_rng(0)
    for i in range(1, round((then or stop) / 0.02) + 11):
        t = 0.02 * i
        up = 0.4 * max(0.0, t - 4.0)
        p = np.array([-1.1, 0.10 * np.sin(1.5 * t), -up])
        v, a = np.array([0.0, 0.15 * np.cos(1.5 * t), -0.4 * (t > 4.0)]), -0.225 * np.sin(1.5 * t)
        roll = np.arctan((a + 1.1 * v[1]) / 9.81)
        f.order(t, roll, 0.0, 0.0, lift=1.0)
        f.telemetry(t, np.array([roll, 0.0, 0.0]), v + g.normal(0, 0.03, 3), f.hgate + up, tof=(f.hgate + up) / np.cos(roll))
        uv, _ = GC.project(f.P, p + body_rot(roll, 0, 0) @ f.off, body_rot(roll, 0, 0) @ camera_rot(-0.2, 0.0), f.cam)
        kept.append((t - 0.02, uv + g.normal(0, 1.0, uv.shape), np.ones(8, bool)))
        if t < 4.0 or then is not None and t >= then:
            for q in kept:
                f.frame(*q)
            kept.clear()
        if i == round(stop / 0.02):
            off = abs(f.state(t).p[2] - p[2])
        if then is not None and t >= then:
            after.append(abs(f.state(t).p[2] - p[2]))
    return f, off, max(after, default=0.0)


def test_while_no_picture_comes_the_height_is_what_the_vehicle_measures():
    """Pictures held up for 1.3 s in the simulator with the delays of real flights: the vehicle climbed 0.6 m, its range and its own height
    said so all the time, and the filter went by the throttle alone until the next picture."""
    assert held_up(5.3)[1] < 0.10


def test_pictures_that_come_all_at_once_afterwards_are_used_as_of_when_they_were_taken():
    f, off, after = held_up(5.0, then=5.3)
    assert off < 0.10 and after < 0.10
    assert f.used == 8 and f.state(f.t).age < 0.05


# two flights on the corners alone. tel: t, roll, pitch, yaw, velocity, z, range [mm], sticks; pic: taken, came, corners, confidence;
# map: t, the camera's place and heading by a map of the room, that knows nothing of the filter
LAPS = np.load(Path(__file__).parent / "data" / "laps_20261231.npz")


def flown_again(flight, work, sure=0.0, wrong=0.0):
    """The recorded flight through the filter, one look at a time at the newest picture, `work` s long. Rows of t, place, heading."""
    tel, pic = LAPS["tel_" + flight].astype(float), LAPS["pic_" + flight].astype(float)
    f, k, free, out = GateFilter(config.load(overrides=["setup=loop_corners_treadmill", f"estimator.heading_sure={sure}"])), 0, -9.0, []
    f.careful = True
    for t, roll, pitch, yaw, vx, vy, vz, z, tof, *sticks in tel:
        while k < len(pic) and (begin := max(free, pic[k, 1])) + work <= t:
            k = max(int(np.searchsorted(pic[:, 1], begin, "right")), k + 1)
            free, c = begin + work, pic[k - 1]
            f.frame(c[0], c[2:18].reshape(8, 2), c[18:] > 0.4)
        if t >= 0 and wrong:                                       # [deg] put on its heading when the policy takes over
            f.x, wrong = f.x + np.radians(wrong) * np.eye(N)[6], 0.0
        f.go_on = f.go_on or t >= 0
        f.telemetry(t, np.array([roll, pitch, yaw]), np.array([vx, vy, vz]), -z, tof=tof / 1000)
        if np.isfinite(sticks[0]):
            f.order(t, *(np.radians(30) * np.array(sticks[1:3])), 5 * sticks[3], lift=sticks[0] / 0.777)
        if f.ready:
            s = f.state(t)
            out.append(np.r_[t, s.p, s.yaw])
    return np.array(out)


@pytest.mark.parametrize("work", [0.025, 0.031, 0.037])
def test_pictures_with_few_corners_do_not_turn_it_against_the_gyro(work):
    """2026-12-31, the flight that made three laps: coming round to the second it had itself 0.4 to 0.9 m too far to the right for two seconds.
    Four corners at a time had turned its heading by up to 40 deg; the vehicle's own had been right within 10 deg all along."""
    o, m = flown_again("112943", work, sure=0.5), LAPS["map_112943"].astype(float)
    m = m[(m[:, 0] > 0) & (m[:, 0] < 18)]
    off = np.hypot(*(np.interp(m[:, 0], o[:, 0], o[:, j]) - m[:, j] for j in (1, 2)))
    assert np.percentile(off, 90) < 0.30 and off.max() < 0.50, np.percentile(off, [50, 90, 100])


@pytest.mark.parametrize("wrong", [10.0, -10.0])
def test_a_heading_wrong_at_the_start_is_corrected_unless_it_is_left_to_the_gyro(wrong):
    """Why estimator.heading_sure is off: 10 deg wrong when the policy takes over, as before the crash of 2026-12-31, stay for seconds with it."""
    left = {}
    for sure in (0.0, 0.5):
        a, b = (flown_again("112943", 0.031, sure=sure, wrong=w) for w in (0.0, wrong))
        left[sure] = max(abs(np.degrees(np.interp(t, b[:, 0], np.unwrap(b[:, 4])) - np.interp(t, a[:, 0], np.unwrap(a[:, 4])))) for t in (1.5, 2.0, 3.0))
    assert left[0.0] < 4.0 < 5.5 < left[0.5], left


def test_the_same_position_heard_again_changes_nothing():
    """Three that say the same take the filter over to there, and one picture heard three times was three (review of 2026-12-31)."""
    f = hovering([-0.40, 0.0, 0.0], sd=0.003)
    at = f.x[:3] + [-0.30, 0.0, 0.0] + body_rot(0, 0, 0) @ f.off
    f.position(0.0, at)
    x, C = f.x.copy(), f.C.copy()
    for _ in range(5):
        assert not f.position(0.0, at)
    assert (f.x == x).all() and (f.C == C).all() and len(f.fixes) == 1
    f = hovering([-0.40, 0.0, 0.0])
    at = f.x[:3] + [0.03, 0.0, 0.0] + body_rot(0, 0, 0) @ f.off
    assert f.position(0.0, at)
    C = f.C.copy()
    f.position(0.0, at)
    assert (f.C == C).all()                                        # nor is it surer of itself


def test_what_is_no_number_does_not_get_in():
    """Every comparison with NaN is false: such a position was not refused as unlikely, but taken."""
    for bad in (np.nan, np.inf):
        f = hovering([-0.40, 0.0, 0.0])
        x = f.x.copy()
        assert not f.position(0.0, [bad, 0.0, 0.0]) and f.map_at is None and (f.x == x).all()
        rows = len(f.tel)
        f.telemetry(0.02, np.array([0.0, bad, 0.0]), np.zeros(3), f.hgate, tof=f.hgate)
        f.telemetry(0.04, np.zeros(3), np.array([bad, 0.0, 0.0]), f.hgate, tof=f.hgate)
        assert len(f.tel) == rows and np.isfinite(f.state(0.1).p).all()
    f.x[0] = np.nan
    assert not f.ready                                             # should it happen all the same: it knows nothing, and the phases end


BED = np.load(Path(__file__).parent / "data" / "laps_by_the_bed_sim.npz")


@pytest.mark.parametrize("flight, before, after", [("a", 0.128, 0.03), ("b", 0.068, 0.01)])
def test_over_the_edge_of_a_bed_its_height_stays(flight, before, after):
    """Three laps on the vehicle's firmware in the simulator, everything the filter was told, and the true height. The turn round the gate leads
    right along the edge of a bed 0.5 m high. Taken for one height or the other, whichever fitted better, that edge was behind most of the
    height errors above 0.2 m in 96 such flights; `before`: the share of the time spent more than 0.2 m off then."""
    f, at = GateFilter(config.load(overrides=["setup=loop_corners_case"])), [0, 0, 0]
    rows, truth, off = [BED[f"{k}_{flight}"].astype(float) for k in ("telemetry", "frame", "order")], BED["truth_" + flight].astype(float), []
    for k in BED["seq_" + flight]:
        r = rows[k][at[k]]
        at[k] += 1
        if k == 0:
            f.go_on, f.use_velocity = bool(r[9]), bool(r[10])
            f.telemetry(r[0], r[1:4], r[4:7], r[7], tof=r[8])
            h = np.interp(r[0], truth[:, 0], truth[:, 3])
            if f.ready and f.go_on and h > 0.2:
                off.append(f.hgate - f.state(r[0]).p[2] - h)
        elif k == 1:
            f.frame(r[0], r[1:17].reshape(8, 2), r[17:] > 0.5)
        else:
            f.order(*r[:4], lift=None if np.isnan(r[4]) else r[4])
    share = (np.abs(off) > 0.2).mean()
    print(f"{share:.3f} of the time, before {before}")
    assert len(off) > 500 and share < after
