"""The stick path on the real firmware: SILS (unmodified vehicle firmware + firmware/app) driven over link frames.

Skipped when build/sils-app/emu_vehicle is missing (sim/sils_app/build.sh builds it)."""
import numpy as np
import pytest

from stampfly_fpv.sils_link import AUTHORS_PARAMS, REPO, SilsVehicle, proto

pytestmark = pytest.mark.skipif(not (REPO / "build" / "sils-app" / "emu_vehicle").exists(),
                                reason="SILS app not built (sim/sils_app/build.sh)")
FULL_THRUST_N = 0.672


def sticks_for(v, seconds, pitch=0.0, throttle=None):
    thr = throttle if throttle is not None else float(v.telem.thrust_n) / FULL_THRUST_N
    for _ in range(int(round(seconds / 0.02))):
        v.step([proto.stick(v.seq(), thr, 0.0, pitch, 0.0)], 20)
    return thr


@pytest.fixture()
def flying():
    with SilsVehicle() as v:
        assert v.takeoff()
        yield v


def test_sticks_take_over_and_hover_gives_position_hold_back(flying):
    v = flying
    assert v.truth["mode"] == "POS_HOLD"
    p0 = v.truth["pos"].copy()
    thr = float(v.telem.thrust_n) / FULL_THRUST_N
    sticks_for(v, 0.2, throttle=thr)
    assert v.truth["mode"] == "STABILIZE" and v.telem.stick_active
    sticks_for(v, 1.0, pitch=0.2, throttle=thr)          # pitch stick forward: the nose goes down, the vehicle forward
    moved = v.truth["pos"] - p0
    assert np.hypot(moved[0], moved[1]) > 0.15
    v.step([proto.action(v.seq(), proto.ACT_HOVER)], 20)
    v.idle(5.0)                                          # position hold swings back to where it caught the vehicle
    assert v.truth["state"] == "FLYING" and v.truth["mode"] == "POS_HOLD" and not v.telem.stick_active
    assert np.linalg.norm(v.truth["vel"]) < 0.2
    assert 0.3 < -v.truth["pos"][2] < 1.3


def test_silence_in_stick_mode_ends_in_position_hold_then_landing(flying):
    v = flying
    sticks_for(v, 0.4)
    assert v.truth["mode"] == "STABILIZE"
    for _ in range(10):                                  # 1 s without any frame
        v.step([], 100)
    assert v.truth["mode"] == "POS_HOLD" and v.truth["state"] == "FLYING"
    for _ in range(80):                                  # the link failsafe lands after 2 s of silence
        v.step([], 100)
        if v.truth["state"] not in ("FLYING", "LANDING"):
            break
    assert v.truth["state"] not in ("FLYING", "LANDING") and -v.truth["pos"][2] < 0.1


def test_too_fast_ends_stick_mode_until_hover(flying):
    v = flying
    thr = float(v.telem.thrust_n) / FULL_THRUST_N
    for _ in range(150):                                 # full forward stick until the guard (2 m/s estimated) trips
        v.step([proto.stick(v.seq(), thr * 1.1, 0.0, 0.8, 0.0)], 20)
        if v.telem.stick_inhibit:
            break
    assert v.telem.stick_inhibit and not v.telem.stick_active
    assert np.hypot(*v.truth["vel"][:2]) < 2.6
    sticks_for(v, 0.3, pitch=0.8)                        # refused
    assert v.truth["mode"] == "POS_HOLD"
    v.step([proto.action(v.seq(), proto.ACT_HOVER)], 20)
    v.idle(0.3)
    assert not v.telem.stick_inhibit and v.truth["state"] == "FLYING"


def test_land_and_take_off_again_after_stick_mode(flying):
    v = flying
    sticks_for(v, 0.4)
    v.step([proto.action(v.seq(), proto.ACT_LAND)], 20)
    for _ in range(100):
        v.idle(0.1)
        if v.truth["state"] not in ("FLYING", "LANDING"):
            break
    assert v.truth["state"] not in ("FLYING", "LANDING")
    v.idle(2.0)
    v.step([proto.action(v.seq(), proto.ACT_TAKEOFF)], 100)
    for _ in range(120):
        v.idle(0.1)
        if v.truth["state"] == "FLYING":
            break
    assert v.truth["state"] == "FLYING" and v.truth["mode"] == "POS_HOLD"


def test_host_stick_hold_keeps_the_place_and_height():
    """sfa.sticks.StickHold on the telemetry, with SILS sensor noise (n2): 10 s in STABILIZE at the same place and
    height, then position hold takes the vehicle back."""
    from sfa.sticks import StickHold, hover_throttle
    with SilsVehicle(noise="n2") as v:
        assert v.takeoff()
        thr = []
        for _ in range(50):
            v.step([proto.ping(v.seq(), 0)], 20)
            thr.append(hover_throttle(v.telem))
        hold = StickHold(float(np.mean(thr)))
        p0 = v.truth["pos"].copy()
        worst_xy = worst_z = 0.0
        for _ in range(500):
            v.step([proto.stick(v.seq(), *hold.step(v.telem))], 20)
            d = v.truth["pos"] - p0
            worst_xy, worst_z = max(worst_xy, float(np.hypot(d[0], d[1]))), max(worst_z, abs(float(d[2])))
        assert v.truth["mode"] == "STABILIZE" and v.telem.stick_active
        assert worst_xy < 0.3 and worst_z < 0.12, (worst_xy, worst_z)
        v.step([proto.action(v.seq(), proto.ACT_HOVER)], 20)
        v.idle(2.0)
        assert v.truth["state"] == "FLYING" and v.truth["mode"] == "POS_HOLD"


def guide_for(v, seconds, climb=0.0, pitch=0.0):
    out = []
    for _ in range(int(round(seconds / 0.02))):
        v.step([proto.guide(v.seq(), climb, 0.0, pitch, 0.0)], 20)
        out.append((v.truth["pos"][2], v.truth["vel"][2]))
    return -np.array(out)


def test_guidance_flies_in_altitude_hold_and_ends_like_stick_mode(flying):
    v = flying
    guide_for(v, 0.2)
    assert v.truth["mode"] == "ALT_HOLD" and v.telem.stick_active
    p0 = v.truth["pos"].copy()
    h = guide_for(v, 1.0, pitch=-0.4)                    # leaning forward costs little height, with no word about the thrust
    assert np.hypot(*(v.truth["pos"] - p0)[:2]) > 0.3 and np.ptp(h[:, 0]) < 0.10
    for _ in range(20):                                  # silent for 0.4 s: position hold by itself
        v.step([], 20)
    assert v.truth["mode"] == "POS_HOLD" and v.truth["state"] == "FLYING"


def test_the_vehicle_holds_the_climb_rate_it_is_given(tmp_path):
    (tmp_path / "p.txt").write_text("altitude.vel.kp 0.25\n")          # the stock 0.12 follows slowly
    with SilsVehicle(env={"SILS_EMU_PARAMS_FILE": str(tmp_path / "p.txt")}) as v:
        assert v.takeoff()
        guide_for(v, 0.3)
        for climb in (0.25, -0.25):
            assert guide_for(v, 1.5, climb)[-25:, 1].mean() == pytest.approx(climb, abs=0.10)


def test_the_guide_scenario_of_the_flight_tool_on_the_real_firmware(tmp_path):
    """host/tools/fly_hover.py --scenario guide: what is flown without a gate before anything else."""
    import importlib.util
    from types import SimpleNamespace
    spec = importlib.util.spec_from_file_location("fly_hover", REPO / "host" / "tools" / "fly_hover.py")
    fh = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fh)
    (tmp_path / "p.txt").write_text("altitude.vel.kp 0.25\n")
    with SilsVehicle(noise="n1", env={"SILS_EMU_PARAMS_FILE": str(tmp_path / "p.txt")}) as v:
        assert v.takeoff()
        sent, track = [None], []
        link = SimpleNamespace(telem=v.telem, set_guide=lambda *g: sent.__setitem__(0, g), hover=lambda: v.step([proto.action(v.seq(), proto.ACT_HOVER)], 20) and "ok")

        def wait(pred, timeout, emergency_at=2):
            for _ in range(int(round(timeout / 0.02))):
                link.telem = v.telem
                if pred(v.telem):
                    return "ok"
                v.step([proto.guide(v.seq(), *sent[0]) if cmd["phase"] else proto.ping(v.seq(), 0)], 20)
                track.append(v.truth["pos"].copy())
            return "timeout"

        def bad(t):
            return False
        p0, cmd = v.truth["pos"].copy(), {"phase": ""}
        assert fh.guide(None, link, wait, bad, cmd) == "guide complete"
        d = np.array(track) - p0
        assert np.hypot(d[:, 0], d[:, 1]).max() < 0.45 and (-d[:, 2]).min() > -0.15 and (-d[:, 2]).max() < 0.35


def test_over_a_stool_it_neither_falls_nor_climbs():
    """Without firmware/patches/floor-step.patch it climbs by 31 cm here, as the real one did."""
    import sys
    sys.path.insert(0, str(REPO / "sim" / "scripts"))
    from sils_stool import fly
    o, state = fly(1.0, 0.44, 1, seconds=3.0)
    assert state == "FLYING" and np.abs(o[:, 2]).max() < 0.15 and np.abs(o[:, 4] - o[:, 3]).max() < 0.4


def test_the_air_holds_it_back_as_measured():
    """SILS_DRAG [1/s]: a = tilt * g - SILS_DRAG * v. Without it the plant has no drag at all, and the real vehicle has 1.1 (2026-12-29)."""
    fast = {}
    for drag in (None, "1.1"):
        with SilsVehicle(env={"SILS_DRAG": drag} if drag else {}) as v:
            assert v.takeoff()
            sticks_for(v, 1.0, pitch=0.2)
            fast[drag] = float(np.hypot(*v.truth["vel"][:2]))
    # after T at a constant tilt: (1 - exp(-T k)) / (T k) of the speed without the air, 0.61 for 1 s and 1.1
    assert 0.5 < fast["1.1"] / fast[None] < 0.75


def test_as_heavy_as_the_real_vehicle_it_hovers_at_the_real_throttle(tmp_path):
    """The simulated vehicle weighs 37 g, the author's with the XIAO 46.7 g; nine flights hover at 0.49 to 0.52 N ordered, 77 to 84 % duty."""
    (tmp_path / "params.txt").write_text(AUTHORS_PARAMS)
    with SilsVehicle(mass=0.0467, env={"SILS_EMU_THRUST_EFF": "0.94", "SILS_EMU_PARAMS_FILE": str(tmp_path / "params.txt")}) as v:
        assert v.takeoff()
        v.idle(3.0)
        ordered, duty = [], []
        for _ in range(50):
            v.idle(0.02)
            ordered.append(v.telem.thrust_n)
            duty.append(np.mean(v.telem.motor))
    assert 0.47 < np.mean(ordered) < 0.54 and 740 < np.mean(duty) < 860, (np.mean(ordered), np.mean(duty))


def test_errors_of_the_corners_that_last_are_the_same_from_picture_to_picture():
    import importlib.util
    spec = importlib.util.spec_from_file_location("sils_laps", REPO / "sim" / "scripts" / "sils_laps.py")
    laps = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(laps)
    now = [0.0]
    look = laps.lasting(lambda img: (np.zeros((8, 2)), np.ones(8)), 5.0, 2.0, np.random.default_rng(0), lambda: now[0])
    a, _ = look(None)
    now[0] = 0.03
    b, _ = look(None)
    many = []
    for i in range(400):
        now[0] += 20.0
        many.append(look(None)[0])
    assert np.abs(a).mean() > 2 and np.abs(b - a).mean() < 1.5 and 4.5 < np.std(many) < 5.5


def test_a_torque_that_turns_it_makes_one_pair_of_motors_work_harder(tmp_path):
    """SILS_YAW [N m]: on the real vehicle motors 1 and 3 run 0.07 to 0.26 above the others (2027-01-02)."""
    (tmp_path / "params.txt").write_text(AUTHORS_PARAMS)
    apart = []
    for yaw in ({}, {"SILS_YAW": "0.0004"}):
        with SilsVehicle(mass=0.0467, env={"SILS_EMU_THRUST_EFF": "0.94", "SILS_EMU_PARAMS_FILE": str(tmp_path / "params.txt"), **yaw}) as v:
            assert v.takeoff()
            v.idle(3.0)
            m = []
            for _ in range(50):
                v.idle(0.02)
                m.append(v.telem.motor)
        m = np.mean(m, 0) / 1000.0
        apart.append((m[0] + m[2] - m[1] - m[3]) / 2)
    assert abs(apart[0]) < 0.04 and 0.07 < apart[1] < 0.30, apart
