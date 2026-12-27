"""velfs in host/tools/fly_hover.py against a fake link: the yaw rate follows the heading error while streaming."""
import math
import os
import sys
from types import SimpleNamespace

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools"))
import fly_hover  # noqa: E402


class FakeLink:
    def __init__(self):
        self.telem = SimpleNamespace(att=(0.0, 0.0, math.radians(5)), state_name="FLYING", tof_bottom_mm=500)
        self.sent, self.streaming, self.muted = [], False, False

    def set_velocity(self, vx, vy, vz, yr):
        self.sent.append((vx, vy, vz, yr))
        self.streaming = True

    def stop_stream(self):
        self.streaming = False

    def mute(self, on):
        self.muted = on


def test_velfs_holds_the_heading_it_started_with():
    link = FakeLink()
    yaws = iter([5, 9, 14, 3])  # deg, one per 20 ms step of the VEL wait

    def wait(pred, timeout, emergency_at=2):
        if link.streaming or not link.sent:  # the VEL phase: step through the yaws
            for y in yaws:
                link.telem.att = (0.0, 0.0, math.radians(y))
                if pred(link.telem):
                    return "ok"
            return "timeout"
        return "ctrl-c"  # end the scenario right after the stop

    a = SimpleNamespace(vx=0.1, vy=0.0, vel_s=2.0, yaw_k=1.5, yaw_max=0.5, max_alt=1.0)
    cmd_yaw = [""]
    r = fly_hover.velfs(a, link, wait, lambda t: False, {}, cmd_yaw)
    assert r == "ctrl-c" and not link.streaming and cmd_yaw[0] == ""
    rates = [s[3] for s in link.sent]
    assert all(s[0] == 0.1 for s in link.sent)
    assert rates[0] == 0.0                                       # on the start heading
    assert abs(rates[1] - (-1.5 * math.radians(4))) < 1e-9       # 4 deg clockwise -> turn back ccw
    assert abs(rates[2] - (-1.5 * math.radians(9))) < 1e-9
    assert rates[3] > 0                                          # 2 deg ccw -> turn back cw


def test_velfs_without_hold_sends_zero_yaw_rate():
    link = FakeLink()

    def wait(pred, timeout, emergency_at=2):
        if not link.sent:
            link.telem.att = (0.0, 0.0, math.radians(20))
            pred(link.telem)
            return "timeout"
        return "ctrl-c"

    a = SimpleNamespace(vx=0.1, vy=0.0, vel_s=2.0, yaw_k=0.0, yaw_max=0.5, max_alt=1.0)
    fly_hover.velfs(a, link, wait, lambda t: False, {}, [""])
    assert link.sent == [(0.1, 0.0, 0.0, 0.0)]


def test_velfs_sideways_sends_vy_and_holds_the_heading():
    link = FakeLink()

    def wait(pred, timeout, emergency_at=2):
        if not link.sent:
            link.telem.att = (0.0, 0.0, math.radians(8))   # 3 deg clockwise of the start heading (5 deg)
            pred(link.telem)
            return "timeout"
        return "ctrl-c"

    a = SimpleNamespace(vx=0.0, vy=0.2, vel_s=3.0, yaw_k=1.5, yaw_max=0.5, max_alt=1.0)
    fly_hover.velfs(a, link, wait, lambda t: False, {}, [""])
    (vx, vy, vz, yr), = link.sent
    assert (vx, vy, vz) == (0.0, 0.2, 0.0)
    assert abs(yr - (-1.5 * math.radians(3))) < 1e-9


def test_velfs_args_default_to_forward_only():
    a = fly_hover.parse_args(["--port", "x", "--scenario", "velfs", "--dry-run"])
    assert (a.vx, a.vy) == (0.1, 0.0)
    a = fly_hover.parse_args(["--port", "x", "--scenario", "velfs", "--vx", "0", "--vy", "-0.2", "--dry-run"])
    assert (a.vx, a.vy) == (0.0, -0.2)


def test_uturn_flies_the_mission_on_telemetry_and_stops_the_stream():
    sys.path.insert(0, os.path.dirname(__file__))
    from test_mission import Vehicle

    v = Vehicle(yaw=math.radians(10))
    link = FakeLink()
    link.telem = SimpleNamespace(pos=[0.0, 0.0, -0.5], att=[0.0, 0.0, v.yaw], state_name="FLYING", tof_bottom_mm=500)
    clock = [1000.0]  # the mission's clock follows the fake vehicle

    def wait(pred, timeout, emergency_at=2):
        t_end = clock[0] + timeout
        while clock[0] < t_end:
            link.telem.pos[:2] = [v.n, v.e]
            link.telem.att = [0.0, 0.0, v.yaw]
            if pred(link.telem):
                return "ok"
            v.step(link.sent[-1] if link.streaming else None, 0.02)
            clock[0] += 0.02
        return "timeout"

    a = SimpleNamespace(distance=0.5, pos_tol=0.05)
    cmd_yaw, cmd = [""], {"phase": "", "vx": "", "vy": "", "vz": ""}
    r = fly_hover.uturn(a, link, wait, lambda t: False, cmd_yaw, cmd, clock=lambda: clock[0])
    assert r == "uturn complete"
    assert not link.streaming and cmd == {"phase": "", "vx": "", "vy": "", "vz": ""} and cmd_yaw == [""]
    assert math.hypot(v.n, v.e) < 0.06
    assert any(s[3] > 0.3 for s in link.sent)  # turned clockwise at speed


def test_path_flies_the_legs_then_holds_and_stops_the_stream():
    sys.path.insert(0, os.path.dirname(__file__))
    from test_mission import Vehicle

    v = Vehicle(yaw=math.radians(-20))
    link = FakeLink()
    link.telem = SimpleNamespace(pos=[0.0, 0.0, -0.5], att=[0.0, 0.0, v.yaw], state_name="FLYING", tof_bottom_mm=500)
    clock = [1000.0]
    waits = []

    def wait(pred, timeout, emergency_at=2):
        waits.append(timeout)
        t_end = clock[0] + timeout
        while clock[0] < t_end:
            link.telem.pos[:2] = [v.n, v.e]
            link.telem.att = [0.0, 0.0, v.yaw]
            if pred(link.telem):
                return "ok"
            v.step(link.sent[-1] if link.streaming else None, 0.02)
            clock[0] += 0.02
        return "timeout"

    a = SimpleNamespace(plan={"legs": [{"go": 0.9}], "end_hold": 4.0}, pos_tol=0.05)
    cmd_yaw, cmd = [""], {"phase": "", "vx": "", "vy": "", "vz": ""}
    r = fly_hover.path(a, link, wait, lambda t: False, cmd_yaw, cmd, clock=lambda: clock[0])
    assert r == "path complete"
    assert not link.streaming and cmd == {"phase": "", "vx": "", "vy": "", "vz": ""}
    assert abs(v.n - 0.9 * math.cos(math.radians(-20))) < 0.06 and abs(v.e - 0.9 * math.sin(math.radians(-20))) < 0.06
    assert waits[-1] == 4.0   # hovers at the end point for --end-hold before the caller lands


def test_plan_file_is_read_and_checked_before_takeoff(tmp_path):
    f = tmp_path / "ab.json"
    f.write_text('{"name": "A to B", "legs": [{"go": 0.9}], "end_hold": 3}')
    a = fly_hover.parse_args(["--port", "x", "--scenario", "path", "--plan", str(f), "--dry-run"])
    assert a.plan["legs"] == [{"go": 0.9}] and a.plan_file == str(f)
    for bad in ('{"legs": [{"go": 0.9}, {"jump": 1}]}', "not json"):
        f.write_text(bad)
        try:
            fly_hover.parse_args(["--port", "x", "--scenario", "path", "--plan", str(f), "--dry-run"])
        except SystemExit:
            continue
        raise AssertionError(f"accepted {bad!r}")
    try:
        fly_hover.parse_args(["--port", "x", "--scenario", "path", "--dry-run"])
    except SystemExit:
        pass
    else:
        raise AssertionError("path without --plan was accepted")


def test_a_down_leg_lowers_the_too_low_guard_below_its_height(tmp_path):
    f = tmp_path / "down.json"
    f.write_text('{"legs": [{"go": 0.9}, {"down": 0.2}], "end_hold": 1}')
    a = fly_hover.parse_args(["--port", "x", "--scenario", "path", "--plan", str(f), "--dry-run"])
    assert abs(a.min_alt - 0.1) < 1e-9          # default 0.3 would land it early at the end of the descent
    a = fly_hover.parse_args(["--port", "x", "--scenario", "path", "--plan", str(f), "--min-alt", "0.05", "--dry-run"])
    assert a.min_alt == 0.05                    # an explicit lower guard is kept


def test_watch_needs_no_approval_and_parses():
    a = fly_hover.parse_args(["--port", "x", "--watch", "60"])
    assert a.watch == 60 and not a.i_have_approval


def test_watch_logs_without_takeoff(tmp_path, monkeypatch, capsys):
    import threading
    import time
    calls = []

    class Telem(SimpleNamespace):
        def __getattr__(self, k):             # every other scalar field reads 0
            return 0

    class WatchLink:
        def __init__(self, on_telem):
            self.on_telem = on_telem
            self.telem = self.cmd_lag = None

        def __enter__(self):
            self.stop = threading.Event()

            def run():   # telemetry at 50 Hz, standing still on the floor
                while not self.stop.is_set():
                    f = Telem(state_name="IDLE_GROUND", mode_name="", armed=False, battery_mv=3600,
                              tof_bottom_mm=30, pos=[0.1, 0.2, 0.0], vel=[0.0] * 3, att=[0.0, 0.0, 0.5],
                              motor=[0] * 4, gyro=[0.0] * 3, gyro_avg=[0.0] * 2, accel=[0.0] * 3,
                              accel_xy_avg=[0.0] * 2, accel_xy_std=[0.0] * 2)
                    self.telem = f
                    self.on_telem(f)
                    time.sleep(0.02)
            threading.Thread(target=run, daemon=True).start()
            return self

        def __exit__(self, *e):
            self.stop.set()

        def __getattr__(self, name):          # takeoff, land, ... must not be called
            calls.append(name)
            return lambda *a, **k: None

    monkeypatch.setattr(fly_hover, "ROOT", str(tmp_path))
    monkeypatch.setattr(fly_hover.Link, "open", staticmethod(lambda port, on_telem: WatchLink(on_telem)))
    written = []
    monkeypatch.setattr(fly_hover, "csv", SimpleNamespace(writer=lambda f: SimpleNamespace(
        writerow=lambda row: written.append(row))))
    monkeypatch.setattr(sys, "argv", ["fly_hover", "--port", "x", "--watch", "1.5"])
    assert fly_hover.main() == 0
    out = capsys.readouterr().out
    assert "watch: logging" in out and "est +0.100 +0.200" in out
    assert not [c for c in calls if c in ("takeoff", "land", "set_velocity", "emergency")]
    header, rows = written[0], written[1:]
    assert len(rows) > 50 and all(len(r) == len(header) for r in rows)


# ---------------------------------------------------------------- stick scenario
class StickLink:
    def __init__(self):
        self.telem = SimpleNamespace(att=(0.0, 0.0, 0.0), pos=[0.0, 0.0, -0.5], vel=[0.0, 0.0, 0.0], thrust_n=0.336,
                                     state_name="FLYING", tof_bottom_mm=500, stick_inhibit=False, stick_active=False)
        self.sticks, self.calls = [], []

    def set_sticks(self, *s):
        self.sticks.append(s)
        self.telem.stick_active = True

    def hover(self):
        self.calls.append("hover")
        self.telem.stick_active = False
        return "OK"

    def stop_stream(self):
        self.calls.append("stop_stream")


def stick_wait(link, script):
    """wait() that runs each phase for a fixed number of 20 ms steps; script(phase, step, link) may edit telem."""
    phase = [0]

    def wait(pred, timeout, emergency_at=2):
        n = int(round(timeout / 0.02))
        for i in range(n):
            script(phase[0], i, link)
            if pred(link.telem):
                phase[0] += 1
                return "ok"
        phase[0] += 1
        return "timeout"
    return wait


def stick_args(**kw):
    return SimpleNamespace(**{**dict(stick_s=1.0, stick_tilt=10.0), **kw})


def test_stick_hovers_on_sticks_then_gives_position_hold_back():
    link, cmd = StickLink(), {"phase": "", "sticks": ""}
    r = fly_hover.stick(stick_args(), link, stick_wait(link, lambda *_: None), lambda t: False, cmd)
    assert r == "stick complete"
    assert len(link.sticks) == 50                                # 1 s at 50 Hz
    assert all(abs(s[0] - 0.5) < 1e-6 and s[1:] == (0.0, 0.0, 0.0) for s in link.sticks)   # 0.336 N / 0.672 N
    assert link.calls == ["hover"] and cmd["phase"] == "" and cmd["sticks"] == ""


def test_stick_reacts_to_the_telemetry_while_it_has_the_sticks():
    link = StickLink()

    def script(phase, i, link):
        if phase == 1 and i >= 10:
            link.telem.vel = [0.2, 0.0, 0.1]                     # drifting forward and sinking
    fly_hover.stick(stick_args(), link, stick_wait(link, script), lambda t: False, {"phase": "", "sticks": ""})
    thr, roll, pitch, yaw = link.sticks[-1]
    assert thr > 0.5 and pitch > 0.05 and roll == 0.0


def test_stick_ends_when_the_vehicle_refuses_stick_mode():
    link = StickLink()

    def script(phase, i, link):
        if phase == 1 and i == 5:
            link.telem.stick_inhibit = True
    r = fly_hover.stick(stick_args(), link, stick_wait(link, script), lambda t: False, {"phase": "", "sticks": ""})
    assert r.startswith("stick mode ended by the vehicle") and link.calls == ["hover"]


def test_stick_ends_at_a_guard_and_hands_back_first():
    link = StickLink()
    n = [0]

    def bad(t):
        n[0] += 1
        bad.reason = "drift 0.60 m"
        return n[0] > 60                                         # 50 steps of averaging, then 10 of sticks
    r = fly_hover.stick(stick_args(), link, stick_wait(link, lambda *_: None), bad, {"phase": "", "sticks": ""})
    assert r == "early land: drift 0.60 m" and len(link.sticks) == 10 and link.calls == ["hover"]


def test_stick_args():
    a = fly_hover.parse_args(["--port", "x", "--scenario", "stick"])
    assert a.stick_s == 2.0 and a.stick_tilt == 10.0


def test_stick_move_shifts_the_target_forward_after_one_second():
    link = StickLink()
    fly_hover.stick(stick_args(stick_s=2.0, stick_move=0.3), link, stick_wait(link, lambda *_: None),
                    lambda t: False, {"phase": "", "sticks": ""})
    assert all(s[2] == 0.0 for s in link.sticks[:50]) and all(s[2] < -0.05 for s in link.sticks[50:])


def test_stick_return_moves_the_target_back():
    link = StickLink()
    fly_hover.stick(stick_args(stick_s=3.0, stick_move=0.3, stick_return=1.0), link, stick_wait(link, lambda *_: None),
                    lambda t: False, {"phase": "", "sticks": ""})
    assert all(s[2] < -0.05 for s in link.sticks[50:100]) and all(s[2] == 0.0 for s in link.sticks[100:])


# ---------------------------------------------------------------- guide scenario
class GuideLink(StickLink):
    def __init__(self):
        super().__init__()
        self.guides = []

    def set_guide(self, *g):
        self.guides.append(g)


def test_guide_runs_its_plan_and_gives_position_hold_back():
    link, cmd = GuideLink(), {"phase": "", "sticks": ""}
    assert fly_hover.guide(SimpleNamespace(), link, stick_wait(link, lambda *_: None), lambda t: False, cmd) == "guide complete"
    assert len(link.guides) == round(sum(s for s, *_ in fly_hover.GUIDE_PLAN) / 0.02) and link.calls == ["hover"] and link.sticks == []
    assert link.guides[0][0] > 0.3                                      # 12 cm below the target: up
    assert min(g[0] for g in link.guides) == -0.5 and {-0.4, 0.4} <= {g[2] for g in link.guides} and cmd["phase"] == ""


def test_guide_ends_when_the_vehicle_refuses_or_a_guard_trips():
    link = GuideLink()
    r = fly_hover.guide(SimpleNamespace(), link, stick_wait(link, lambda p, i, l: setattr(l.telem, "stick_inhibit", p == 1)), lambda t: False, {"phase": ""})
    assert r.startswith("guidance ended by the vehicle") and link.calls == ["hover"]

    def bad(t):
        bad.reason = "drift 0.60 m"
        return True
    link = GuideLink()
    assert fly_hover.guide(SimpleNamespace(), link, stick_wait(link, lambda *_: None), bad, {"phase": ""}) == "early land: drift 0.60 m"
    assert link.guides == [] and link.calls == ["hover"]
