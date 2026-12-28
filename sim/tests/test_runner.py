"""The real-vehicle runner's pieces without a vehicle: forwarded frames in, the policy phase, the pilot's history."""
import threading
import time
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from stampfly_fpv import config
from stampfly_fpv.deploy import StudentPilot, pitch_floor, policy_image
from stampfly_fpv.runner import ForwardedFrames, PolicyPhase, forward



def telem(pos=(0.0, 0.0, -0.8), state="FLYING", inhibit=False, vel=(0.0, 0.0, 0.0)):
    return SimpleNamespace(pos=list(pos), vel=list(vel), state_name=state, stick_inhibit=inhibit)


class FakePilot:
    """StudentPilot's interface with a fixed output."""

    def __init__(self):
        self.capture = np.full(3, -1.0)
        self.have = False
        self.reset_with = None
        self.acts = 0

    def reset(self, hover_thr):
        self.reset_with = hover_thr

    def on_frame(self, img, t_capture):
        if self.have and t_capture <= self.capture[0]:
            return False
        self.capture[:] = t_capture
        self.have = True
        return True

    def act(self, now, pitch_floor=None):
        self.acts += 1
        self.floor = pitch_floor
        return np.array([0.5, 0.0, -0.1, 0.0], np.float32)


class FakeFrames:
    def __init__(self):
        self.next = None

    def take(self):
        f, self.next = self.next, None
        return f


def test_policy_image_is_rgb_at_the_policy_size():
    bgr = np.zeros((480, 640, 3), np.uint8)
    bgr[..., 2] = 255                                   # red in BGR
    img = policy_image(bgr, (64, 48))
    assert img.shape == (48, 64, 3) and img.dtype == np.float32
    assert np.allclose(img[..., 0], 1.0) and np.allclose(img[..., 1:], 0.0)


def test_forwarded_frames_are_decoded_and_only_the_newest_is_kept():
    rx = ForwardedFrames("127.0.0.1:0", (64, 48), latency=0.027)
    try:
        tx = forward.Forwarder(f"127.0.0.1:{rx.port}")
        for fid, level in ((7, 60), (8, 200)):
            ok, jpeg = cv2.imencode(".jpg", np.full((480, 640, 3), level, np.uint8))
            assert ok and tx.send(1000.0 + fid, fid, jpeg.tobytes())
        tx.sock.sendto(b"not a frame", tx.dest)
        t0 = time.monotonic()
        while rx.received < 2 and time.monotonic() - t0 < 2:
            time.sleep(0.01)
        t_cap, fid, img = rx.take()
        assert fid == 8 and abs(t_cap - (1008.0 - 0.027)) < 1e-6
        assert img.shape == (48, 64, 3) and abs(float(img.mean()) - 200 / 255) < 0.02
        assert rx.take() is None
        time.sleep(0.05)
        assert rx.bad == 1
    finally:
        rx.close()


def test_phase_without_a_frame_ends_at_once():
    ph = PolicyPhase(FakePilot(), FakeFrames(), 0.5, duration=1.0, max_distance=2.0)
    kind, reason, info = ph.step(100.0, telem())
    assert kind == "end" and reason == "no camera frame"


def test_phase_gives_sticks_until_the_duration():
    pilot, frames = FakePilot(), FakeFrames()
    ph = PolicyPhase(pilot, frames, 0.48, duration=0.09, max_distance=2.0)
    assert pilot.reset_with == 0.48
    out = []
    for i in range(8):
        now = 100.0 + 0.02 * i
        frames.next = (now - 0.03, i, None)
        out.append(ph.step(now, telem()))
    assert [o[0] for o in out] == ["sticks"] * 5 + ["end"] * 3 and out[5][1] == "duration"
    assert out[0][1] == pytest.approx((0.5, 0.0, -0.1, 0.0)) and all(isinstance(x, float) for x in out[0][1])
    assert out[2][2]["frame_id"] == 2 and abs(out[2][2]["frame_age"] - 0.03) < 1e-6


def test_phase_ends_when_the_estimate_has_moved_far_enough():
    pilot, frames = FakePilot(), FakeFrames()
    ph = PolicyPhase(pilot, frames, 0.5, duration=5.0, max_distance=1.0)
    frames.next = (99.99, 0, None)
    assert ph.step(100.0, telem(pos=(1.0, 2.0, -0.8)))[0] == "sticks"
    frames.next = (100.01, 1, None)
    assert ph.step(100.02, telem(pos=(1.6, 2.6, -0.8)))[0] == "sticks"      # 0.85 m
    frames.next = (100.03, 2, None)
    kind, reason, info = ph.step(100.04, telem(pos=(1.8, 2.6, -0.8)))        # 1.0 m
    assert kind == "end" and reason.startswith("moved 1.00")


def test_phase_ends_on_a_stale_camera_a_refusal_or_leaving_flight():
    for change, expect in ((dict(), "camera frame"), (dict(inhibit=True), "stick mode ended by the vehicle"),
                           (dict(state="LANDING"), "left FLYING")):
        pilot, frames = FakePilot(), FakeFrames()
        ph = PolicyPhase(pilot, frames, 0.5, duration=5.0, max_distance=2.0, max_frame_age=0.15)
        frames.next = (99.99, 0, None)
        assert ph.step(100.0, telem())[0] == "sticks"
        if change:
            frames.next = (100.01, 1, None)
            kind, reason, _ = ph.step(100.02, telem(**change))
        else:
            kind, reason, _ = ph.step(100.2, telem())                         # no new frame for 0.21 s
        assert kind == "end" and reason.startswith(expect)


def test_shadow_phase_ignores_the_vehicle_state():
    pilot, frames = FakePilot(), FakeFrames()
    ph = PolicyPhase(pilot, frames, 0.5, duration=5.0, max_distance=0.5, send=False)
    frames.next = (99.99, 0, None)
    assert ph.step(100.0, telem(state="IDLE_GROUND"))[0] == "sticks"
    frames.next = (100.01, 1, None)
    assert ph.step(100.02, telem(pos=(3.0, 0.0, 0.0), state="IDLE_GROUND", inhibit=True))[0] == "sticks"


def test_frames_from_another_computer_keep_their_age():
    """The forwarding computer's clock is off by an unknown amount (clock="arrival"): a frame that took 80 ms longer
    on the way than the others is 80 ms older, not new."""
    rx = ForwardedFrames("127.0.0.1:0", (64, 48), latency=0.03, clock="arrival")
    try:
        tx = forward.Forwarder(f"127.0.0.1:{rx.port}")
        ok, jpeg = cv2.imencode(".jpg", np.full((480, 640, 3), 90, np.uint8))
        off, got = -12345.678, []                                     # the other clock
        for i, late in enumerate((0.0, 0.0, 0.08)):
            now = time.time()
            assert ok and tx.send(now + off - late, i, jpeg.tobytes())
            while rx.received <= i and time.time() - now < 2:
                time.sleep(0.002)
            got.append(rx.take()[0] - now)
        assert abs(got[1] + 0.03) < 0.03 and abs(got[2] + 0.11) < 0.03
    finally:
        rx.close()


def test_a_missing_jpeg_library_is_an_error_at_once(monkeypatch):
    from stampfly_fpv import jpeg_strict
    monkeypatch.setattr(jpeg_strict, "available", lambda: False)
    with pytest.raises(RuntimeError, match="libturbojpeg"):
        ForwardedFrames("127.0.0.1:0", (64, 48), latency=0.0)


def test_forwarded_frames_drop_corrupt_jpegs():
    """A frame libjpeg only warns about (cut short with its end marker kept, as the XIAO sent them) is counted
    as bad and never handed to the policy; the newest good frame stays."""
    from stampfly_fpv import jpeg_strict
    if not jpeg_strict.available():
        pytest.skip("libturbojpeg not found")
    rx = ForwardedFrames("127.0.0.1:0", (64, 48), latency=0.0)
    try:
        tx = forward.Forwarder(f"127.0.0.1:{rx.port}")
        rng = np.random.default_rng(0)
        img = cv2.GaussianBlur(rng.integers(0, 255, (480, 640, 3), np.uint8), (0, 0), 3)
        ok, jpeg = cv2.imencode(".jpg", img)
        good = jpeg.tobytes()
        assert ok and tx.send(1000.0, 5, good)
        assert tx.send(1000.1, 6, good[: len(good) // 2] + b"\xff\xd9")
        t0 = time.monotonic()
        while rx.received + rx.bad < 2 and time.monotonic() - t0 < 2:
            time.sleep(0.01)
        t_cap, fid, _ = rx.take()
        assert fid == 5 and rx.bad == 1 and rx.received == 1
    finally:
        rx.close()


def test_student_pilot_keeps_frame_and_stick_history():
    ckpt = config.load()
    import pathlib
    path = pathlib.Path(__file__).resolve().parents[1] / "checkpoints" / "student" / "student.pkl"
    if not path.exists():
        pytest.skip("no student checkpoint")
    pilot = StudentPilot(str(path), ckpt)
    pilot.reset(0.5)
    a = np.full((48, 64, 3), 0.2, np.float32)
    b = np.full((48, 64, 3), 0.7, np.float32)
    assert pilot.on_frame(a, 10.00) and np.allclose(pilot.frames, 0.2)       # the first frame fills the stack
    assert pilot.on_frame(b, 10.02)
    assert not pilot.on_frame(a, 10.01)                                       # older than the newest held: dropped
    assert np.allclose(pilot.frames[0], 0.7) and np.allclose(pilot.frames[1:], 0.2)
    assert np.allclose(pilot.ages(10.05), [0.03, 0.05, 0.05], atol=1e-6)
    s = pilot.act(10.05)
    assert s.shape == (4,) and 0.0 <= s[0] <= 1.0 and np.all(np.abs(s[1:]) <= 1.0)
    assert np.allclose(pilot.act_hist[0], s) and np.allclose(pilot.act_hist[1], [0.5, 0, 0, 0])


# ---------------------------------------------------------------- scripts/fly_policy.py against a fake link
import importlib.util  # noqa: E402
import pathlib  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "fly_policy", pathlib.Path(__file__).resolve().parents[1] / "scripts" / "fly_policy.py")
fly_policy = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fly_policy)


class FlightLink:
    """The link as fly_policy uses it; the vehicle follows the commands at once."""

    def __init__(self, battery_mv=4000):
        self.calls, self.sticks = [], []
        self.telem = SimpleNamespace(state_name="IDLE_GROUND", mode_name="STABILIZE", armed=False, flags=0,
                                     tof_bottom_mm=0, battery_mv=battery_mv, thrust_n=0.336, pos=[0.0, 0.0, 0.0],
                                     vel=[0.0, 0.0, 0.0], att=[0.0, 0.0, 0.0], stick_inhibit=False)

    def takeoff(self):
        self.calls.append("takeoff")
        self.telem.state_name, self.telem.tof_bottom_mm, self.telem.armed = "FLYING", 500, True
        self.telem.pos = [0.0, 0.0, -0.5]
        return "OK"

    def set_sticks(self, *s):
        self.sticks.append(s)

    def set_velocity(self, vx, vy, up, yaw):
        if self.calls[-1] != "climb":
            self.calls.append("climb")
        self.telem.pos = [0.0, 0.0, self.telem.pos[2] - 0.2 * up]
        self.telem.tof_bottom_mm = int(-1000 * self.telem.pos[2])

    def hover(self):
        self.calls.append("hover")
        return "OK"

    def land(self):
        self.calls.append("land")
        self.telem.state_name, self.telem.armed = "IDLE_GROUND", False
        return "OK"

    def emergency(self):
        self.calls.append("emergency")
        return "OK"


class LiveFrames:
    """A camera that always has a fresh frame."""
    received, bad = 1, 0

    def __init__(self):
        self.n = 0

    def take(self):
        self.n += 1
        return (time.time() - 0.03, self.n, None)


def fast_args(tmp_path, *extra):
    return fly_policy.parse_args(["--port", "x", "--hold", "1.1", "--duration", "0.2", *extra])


def test_fly_policy_refuses_a_flight_without_approval(capsys):
    assert fly_policy.main(["--port", "x"]) == 2
    assert "refused" in capsys.readouterr().out


def test_fly_policy_flight_takes_off_gives_the_policy_the_sticks_then_holds_and_lands(tmp_path, monkeypatch):
    link, pilot, log = FlightLink(), FakePilot(), fly_policy.Log(tmp_path / "f.csv")
    a = fast_args(tmp_path)
    rc = fly_policy.fly(a, link, pilot, LiveFrames(), log, [0])
    log.close()
    assert rc == 0 and link.calls == ["takeoff", "hover", "land"]
    assert len(link.sticks) >= 3 and all(s == pytest.approx((0.5, 0.0, -0.1, 0.0)) for s in link.sticks)
    assert pilot.reset_with == pytest.approx(0.5)                      # 0.336 N measured in the hold / 0.672 N
    rows = list(__import__("csv").DictReader(open(tmp_path / "f.csv")))
    phases = [r["phase"] for r in rows]
    assert phases.index("policy") > phases.index("hold") and "after" in phases and phases[-1] == "land"
    assert rows[phases.index("policy")]["stick_pitch"] == "-0.1000"


def test_fly_policy_shadow_sends_nothing(tmp_path, monkeypatch):
    link, pilot, log = FlightLink(), FakePilot(), fly_policy.Log(tmp_path / "s.csv")
    a = fly_policy.parse_args(["--port", "x", "--shadow", "--seconds", "0.2"])
    rc = fly_policy.fly(a, link, pilot, LiveFrames(), log, [0])
    log.close()
    assert rc == 0 and link.calls == [] and link.sticks == [] and pilot.acts >= 3
    rows = list(__import__("csv").DictReader(open(tmp_path / "s.csv")))
    assert rows[0]["phase"] == "shadow" and rows[0]["stick_thr"] == "0.5000"


def test_fly_policy_lands_when_a_guard_trips_in_the_policy_phase(tmp_path, monkeypatch):
    link, log = FlightLink(), fly_policy.Log(tmp_path / "g.csv")
    orig = link.set_sticks

    def set_sticks(*s):
        orig(*s)
        if len(link.sticks) == 2:
            link.telem.tof_bottom_mm = 1600                            # above --max-alt 1.5 m
    link.set_sticks = set_sticks
    a = fast_args(tmp_path, "--duration", "5")
    assert fly_policy.fly(a, link, FakePilot(), LiveFrames(), log, [0]) == 0
    log.close()
    assert link.calls == ["takeoff", "hover", "land"] and len(link.sticks) == 2


def test_fly_policy_needs_a_charged_battery(tmp_path, capsys):
    link, log = FlightLink(battery_mv=3600), fly_policy.Log(tmp_path / "b.csv")
    assert fly_policy.fly(fast_args(tmp_path), link, FakePilot(), LiveFrames(), log, [0]) == 2
    log.close()
    assert link.calls == []


def test_pitch_floor_rises_from_full_forward_to_a_brake_between_the_soft_and_hard_speed():
    assert pitch_floor(0.0, 1.4, 1.8, 0.3) == -1.0
    assert pitch_floor(1.4, 1.4, 1.8, 0.3) == -1.0
    assert pitch_floor(1.6, 1.4, 1.8, 0.3) == pytest.approx(-0.35)
    assert pitch_floor(1.8, 1.4, 1.8, 0.3) == pytest.approx(0.3)
    assert pitch_floor(5.0, 1.4, 1.8, 0.3) == pytest.approx(0.3)


def test_policy_phase_passes_a_pitch_floor_from_the_estimated_speed_only_when_a_limit_is_set():
    for limit, want in ((None, None), ((1.4, 1.8, 0.3), 0.3)):
        pilot, frames = FakePilot(), FakeFrames()
        ph = PolicyPhase(pilot, frames, 0.5, duration=5.0, max_distance=2.0, speed_limit=limit)
        frames.next = (10.0, 1, np.zeros((48, 64, 3), np.float32))
        kind, _, _ = ph.step(10.01, telem(vel=(1.2, 1.6, 0.4)))      # 2.0 m/s over the ground
        assert kind == "sticks" and pilot.floor == (want if want is None else pytest.approx(want))


def test_pilot_clamps_the_pitch_stick_to_the_floor_and_remembers_what_it_sent():
    ck = "checkpoints/student_slow/student.pkl"
    if not __import__("os").path.exists(ck):
        pytest.skip("no checkpoint")
    pilot = StudentPilot(ck)
    pilot.reset(0.6)
    pilot.on_frame(np.zeros((48, 64, 3), np.float32), 0.0)
    free = pilot.act(0.02)
    pilot.reset(0.6)
    pilot.on_frame(np.zeros((48, 64, 3), np.float32), 0.0)
    held = pilot.act(0.02, pitch_floor=0.3)
    assert free[2] < 0.3 and held[2] == pytest.approx(0.3)
    assert np.allclose(held[[0, 1, 3]], free[[0, 1, 3]])
    assert pilot.act_hist[0, 2] == pytest.approx(0.3)


# ------------------------------------------------------------------ loaded and waiting
class Streaming:
    """Telemetry and camera frames that arrive at given rates while someone watches."""

    def __init__(self, telemetry=50, camera=41):
        self.t0, self.rates, self.bad = time.monotonic(), (telemetry, camera), 0

    @property
    def telem(self):
        return SimpleNamespace(seq=int((time.monotonic() - self.t0) * self.rates[0]))

    @property
    def received(self):
        return int((time.monotonic() - self.t0) * self.rates[1])


@pytest.mark.parametrize("telemetry, camera, wrong", [(50, 41, None), (30, 41, "telemetry"), (50, 5, "camera"), (0, 0, "telemetry")])
def test_the_link_check(telemetry, camera, wrong):
    s = Streaming(telemetry, camera)
    why = fly_policy.link_trouble(s, s, seconds=0.5)
    assert why is None if wrong is None else wrong in why


@pytest.mark.parametrize("answered, wrong", [(1.0, None), (0.3, "hardly hears"), (0.0, "hardly hears")])
def test_the_link_check_wants_answers_too(answered, wrong):
    s, n = Streaming(), [0]

    def ping(timeout=0.5):
        n[0] += 1
        return (4000, 0) if n[0] % 10 < 10 * answered else None
    s.ping = ping
    why = fly_policy.link_trouble(s, s, seconds=0.5)
    assert why is None if wrong is None else wrong in why


def test_it_waits_for_the_file_and_an_old_one_does_not_count(tmp_path, monkeypatch):
    go = tmp_path / "go"
    go.touch()                                                   # left over from an earlier flight
    link, log = FlightLink(battery_mv=4200), fly_policy.Log(tmp_path / "w.csv")
    monkeypatch.setattr(fly_policy, "link_trouble", lambda *_: None)
    a = fast_args(tmp_path, "--wait-for", str(go), "--wait-timeout", "0.3")
    assert fly_policy.fly(a, link, FakePilot(), LiveFrames(), log, [0]) == 1 and link.calls == []
    a.wait_timeout = 5.0
    threading.Timer(0.3, go.touch).start()
    assert fly_policy.fly(a, link, FakePilot(), LiveFrames(), log, [0]) == 0
    assert link.calls[0] == "takeoff" and not go.exists()
    log.close()


def test_it_does_not_take_off_on_a_bad_link(tmp_path, monkeypatch, capsys):
    go, link, log = tmp_path / "go", FlightLink(battery_mv=4200), fly_policy.Log(tmp_path / "b.csv")
    monkeypatch.setattr(fly_policy, "link_trouble", lambda *_: "telemetry 12/s")
    threading.Timer(0.1, go.touch).start()
    assert fly_policy.fly(fast_args(tmp_path, "--wait-for", str(go), "--link-wait", "0.1"), link, FakePilot(), LiveFrames(), log, [0]) == 2
    assert link.calls == [] and "telemetry 12/s" in capsys.readouterr().out
    log.close()


def test_it_climbs_to_the_asked_height_before_the_policy(tmp_path):
    link, log = FlightLink(battery_mv=4200), fly_policy.Log(tmp_path / "h.csv")
    link.telem.pos = [0.0, 0.0, -0.58]
    assert fly_policy.fly(fast_args(tmp_path, "--hold-height", "0.73"), link, FakePilot(), LiveFrames(), log, [0]) == 0
    log.close()
    assert link.calls == ["takeoff", "climb", "hover", "land"] and abs(-link.telem.pos[2] - 0.73) < 0.03


def test_the_height_is_steered_until_the_policy_has_the_sticks(tmp_path):
    """HOVER let the vehicle climb by another 10 cm in every flight, and the policy began that much too high."""
    link, log = FlightLink(battery_mv=4200), fly_policy.Log(tmp_path / "h.csv")
    link.telem.pos = [0.0, 0.0, -0.58]
    steer = link.set_velocity

    def drifting(vx, vy, up, yaw):
        steer(vx, vy, up, yaw)
        link.telem.pos[2] -= 0.004                  # it climbs by itself, as the real one
    link.set_velocity = drifting
    assert fly_policy.fly(fast_args(tmp_path, "--hold-height", "0.73"), link, FakePilot(), LiveFrames(), log, [0]) == 0
    log.close()
    z = [-float(r["z"]) for r in __import__("csv").DictReader(open(tmp_path / "h.csv")) if r["phase"] == "policy"]
    assert abs(z[0] - 0.73) < 0.04


def test_how_far_to_climb_is_read_off_the_gate_when_it_is_seen():
    t = SimpleNamespace(pos=[0.0, 0.0, -0.80])
    seen = SimpleNamespace(p=np.array([-0.8, 0.1, -0.15]), std=np.full(10, 0.02), age=0.05)          # 15 cm above the centre
    assert fly_policy.height_left(t, 0.73, None) == pytest.approx(-0.07)
    assert fly_policy.height_left(t, 0.73, seen) == pytest.approx(-0.15)
    assert fly_policy.height_left(t, 0.73, SimpleNamespace(**dict(vars(seen), age=0.5))) == pytest.approx(-0.07)
    assert fly_policy.height_left(t, 0.60, seen, centre=0.73) == pytest.approx(-0.28)     # another height was asked for: not the gate's centre
    far = SimpleNamespace(**dict(vars(seen), p=np.array([-0.8, 0.1, -0.60])))
    assert fly_policy.height_left(t, 0.73, far) == pytest.approx(-0.07)      # that is not the gate


def test_the_log_keeps_what_the_vehicle_felt(tmp_path):
    t = FlightLink().telem
    t.motor, t.gyro, t.flow_squal = (870, 758, 836, 769), [0.1, -0.2, 0.3], 105
    log = fly_policy.Log(tmp_path / "f.csv")
    log.row("hold", t)
    log.close()
    r = next(iter(__import__("csv").DictReader(open(tmp_path / "f.csv"))))
    assert (r["m1"], r["m4"], r["gz"], r["flow_squal"], r["ax_avg"]) == ("870", "769", "0.3", "105", "")


def test_a_battery_that_sags_too_far_is_not_flown_through_the_gate(tmp_path, capsys):
    link, log = FlightLink(battery_mv=4200), fly_policy.Log(tmp_path / "v.csv")
    up = link.takeoff
    link.takeoff = lambda: (setattr(link.telem, "battery_mv", 3680), up())[1]
    assert fly_policy.fly(fast_args(tmp_path), link, FakePilot(), LiveFrames(), log, [0]) == 0
    log.close()
    assert link.calls == ["takeoff", "land"] and link.sticks == [] and "weak battery: 3.68 V" in capsys.readouterr().out


@pytest.mark.parametrize("motor, flies", [((810, 790, 800, 780), True), ((900, 820, 880, 850), False)])
def test_without_power_to_spare_it_lands_instead_of_flying_at_the_gate(tmp_path, capsys, motor, flies):
    link, log = FlightLink(battery_mv=4200), fly_policy.Log(tmp_path / "p.csv")
    link.telem.motor = motor
    assert fly_policy.fly(fast_args(tmp_path), link, FakePilot(), LiveFrames(), log, [0]) == 0
    log.close()
    assert bool(link.sticks) == flies and link.calls[-1] == "land" and ("too little power" in capsys.readouterr().out) != flies
