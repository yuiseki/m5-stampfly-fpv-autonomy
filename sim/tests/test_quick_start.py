"""How soon the flight tool sends a guiding policy to the gate after the take-off (scripts/fly_policy.py)."""
import importlib.util
import tempfile
import time
import types
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("fly_policy", ROOT / "scripts" / "fly_policy.py")
fly = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fly)


def test_it_goes_when_the_gate_is_found_and_the_height_is_near():
    assert fly.may_go(1.0, 0.06, True) and fly.may_go(1.0, -0.06, True) and not fly.may_go(1.0, -0.12, True)    # low, it does not see the upper corners
    assert not fly.may_go(1.0, 0.06, False) and not fly.may_go(1.0, 0.30, True) and not fly.may_go(0.1, 0.0, True)
    assert fly.may_go(1.0, 0.05, True, lag=0.05) and not fly.may_go(1.0, 0.05, True, lag=0.5)


def test_the_climb_is_brisk_only_when_it_flies_on():
    assert fly.climb_to(0.3, True) == pytest.approx(0.4) and fly.climb_to(0.3, False) == pytest.approx(0.2)
    assert fly.climb_to(-1.0, True) == -0.2


@pytest.mark.skipif(not (ROOT.parent / "build" / "sils-app" / "emu_vehicle").exists(), reason="sim/sils_app/build.sh")
def test_the_vehicle_is_near_the_height_soon_after_the_take_off():
    from stampfly_fpv.sils_link import SilsVehicle, proto
    with tempfile.NamedTemporaryFile("w", suffix=".txt") as f:
        f.write("altitude.vel.kp 0.24\neskf.gate.tof_innov 0.7\n")
        f.flush()
        with SilsVehicle(noise="n1", seed=1, env={"SILS_EMU_PARAMS_FILE": f.name}) as v:
            assert v.takeoff()
            t, top = None, 0.0
            for i in range(200):
                left = 0.76 + v.telem.pos[2]
                if t is None and fly.may_go(0.02 * i, left, True):
                    t = 0.02 * i
                v.step([proto.vel(v.seq(), 0.0, 0.0, fly.climb_to(left, True), 0.0)], 20)
                top = max(top, -v.truth["pos"][2])
            print(f"after {t} s, highest {top:.2f} m")
            assert t is not None and t < 1.5 and top < 0.90 and v.truth["state"] == "FLYING"


def test_speeding_up_into_the_climb_is_not_the_hover():
    """The numbers of the flight that landed for it: 81 to 82 % at the end of the take-off, then 84 to 85 % for 0.6 s."""
    s = [(0.02 * i, 0.816) for i in range(70)] + [(1.4 + 0.02 * i, 0.845) for i in range(30)]
    assert fly.hover_duty(s) < 0.83
    assert fly.hover_duty([(0.02 * i, 0.85) for i in range(200)]) > 0.83       # a weak battery is one all the time


class FakeLink:
    """A vehicle that takes off to 0.46 m and then does what it is told, in real time."""
    def __init__(self, battery=4000):
        self.t, self.z, self.v, self.state, self.battery, self.said = time.monotonic(), 0.0, 0.0, "IDLE_GROUND", battery, []
        self.want, self.seq, self.ax = 0.0, 0, 0.0

    @property
    def telem(self):
        now = time.monotonic()
        dt, self.t = now - self.t, now
        self.seq += 1
        if self.state == "TAKEOFF":
            self.want = 0.5
            if self.z > 0.46:
                self.state, self.want = "FLYING", 0.0
        if self.state == "LANDING":
            self.want = -1.0
            if self.z <= 0.0:
                self.state, self.want, self.z = "IDLE_GROUND", 0.0, 0.0
        self.v += (self.want - self.v) * min(1.0, dt / 0.15)
        self.z += self.v * dt
        return types.SimpleNamespace(seq=self.seq, state_name=self.state, mode_name="POS_HOLD", flags=0, armed=self.state != "IDLE_GROUND", battery_mv=self.battery,
                                     tof_bottom_mm=int(1000 * self.z), pos=(0.0, 0.0, -self.z), vel=(0.0, 0.0, -self.v), att=(0.0, 0.0, 0.0),
                                     thrust_n=0.36, motor=(850 if self.state == "FLYING" and self.want > 0.05 else 810,) * 4, accel_z_avg=-9.8)

    def takeoff(self):
        self.state = "TAKEOFF"
        return "ok"

    def hover(self):
        self.want = 0.0
        return "ok"

    def land(self):
        self.state = "LANDING"
        self.said.append("land")
        return "ok"

    def set_velocity(self, vx, vy, vz, yaw):
        self.want = vz

    def __getattr__(self, name):
        if name.startswith("_") or name in ("cmd_lag",):
            raise AttributeError(name)
        return lambda *a, **k: "ok"


def rehearse(monkeypatch, tmp_path, capsys, battery=4000, laps=1, keep=None, aside=lambda z: 0.0):
    a = fly.argparse.Namespace(land_at=None, wait_for_pictures=None, wait_for=None, shadow=False, min_start_bat=3.9, min_hover_bat=3.75, max_hover_duty=0.83, hold=0.4, find_timeout=4.0,
                               hold_height=None, min_bat=3.4, max_alt=1.5, min_alt=0.25, duration=8.0, hand_over=0.1, hover_throttle=0.5, laps=laps, keep=keep, round=None)
    link, went = FakeLink(battery), []
    seen = lambda: types.SimpleNamespace(p=(-1.0, aside(link.z), 0.76 - link.z), age=0.01, std=np.full(7, 0.01), yaw=0.0)      # noqa: E731
    tracker = types.SimpleNamespace(state=seen, half=0.2, filter=types.SimpleNamespace(hgate=0.76, over_stand=lambda *_: False))
    monkeypatch.setattr(fly, "GatePhase", lambda *_, **k: went.append(k["laps"]) or types.SimpleNamespace(n_frames=1))
    monkeypatch.setattr(fly, "LeavePhase", lambda *_, **__: None)
    monkeypatch.setattr(fly, "run_phase", lambda *_, **__: (went.append(link.z) or "through the gate", 1))
    log = types.SimpleNamespace(row=lambda *_, **__: None)
    frames = types.SimpleNamespace(received=100, bad=0)
    assert fly.fly(a, link, types.SimpleNamespace(guide=True), frames, log, [0], tracker) == 0
    return went, link, capsys.readouterr().out


def test_a_whole_flight_goes_to_the_gate_at_once_and_lands(monkeypatch, tmp_path, capsys):
    went, link, out = rehearse(monkeypatch, tmp_path, capsys)
    assert went[0] == 1 and 0.60 < went[1] < 0.92 and link.said == ["land"] and link.state == "IDLE_GROUND", out
    assert float(out.split("on the way ")[1].split()[0]) < 1.5, out


def test_a_weak_battery_still_does_not_go(monkeypatch, tmp_path, capsys):
    went, link, out = rehearse(monkeypatch, tmp_path, capsys, battery=3950)
    assert went, out                                     # 3.95 V in hover is enough
    real = FakeLink.telem.fget
    monkeypatch.setattr(FakeLink, "telem", property(lambda s: (lambda t: (setattr(t, "battery_mv", 3700 if s.state == "FLYING" else 4100), t)[1])(real(s))))
    went, link, out = rehearse(monkeypatch, tmp_path, capsys)
    assert not went and "weak battery" in out and link.said == ["land"]


def test_laps_are_passed_on_and_the_free_space_is_kept(monkeypatch, tmp_path, capsys):
    went, link, out = rehearse(monkeypatch, tmp_path, capsys, laps=3, keep=(1.6, 1.1, 0.25, 1.1))
    assert went[0] == 3 and link.said == ["land"], out
    went, link, out = rehearse(monkeypatch, tmp_path, capsys, laps=3, keep=(0.9, 1.1, 0.25, 1.1))     # it stands 1.0 m in front
    assert not went and "out of the free space" in out and link.said == ["land"]


def test_low_down_where_only_the_lower_bar_is_seen_a_place_aside_does_not_land_it(monkeypatch, tmp_path, capsys):
    """2027-01-01 14:28: 0.31 m to the left by the lower bar alone, at 0.45 m in the take-off, and 0.22 m is free there."""
    went, link, out = rehearse(monkeypatch, tmp_path, capsys, laps=3, keep=(1.6, 1.1, 0.22, 1.6), aside=lambda z: -0.31 if z < 0.72 else -0.05)
    assert went and went[0] == 3, out
    went, link, out = rehearse(monkeypatch, tmp_path, capsys, laps=3, keep=(1.6, 1.1, 0.22, 1.6), aside=lambda z: -0.31)
    assert not went and "out of the free space" in out and link.said == ["land"], out               # really there, it does not go


def orders(monkeypatch, land_at, laps=3, wait=None):
    said = {}
    monkeypatch.setattr(fly, "GatePhase", lambda *_, **k: said.update(gate=k) or "gate")
    monkeypatch.setattr(fly, "LandPhase", lambda *_, **k: said.update(land=k) or "land")
    a = fly.argparse.Namespace(round=None, duration=36.0, hand_over=0.15, laps=laps, land_at=land_at, wait_for_pictures=wait)
    tracker = types.SimpleNamespace(half=0.2, filter=types.SimpleNamespace(hgate=0.76))
    fly.gate_phase(a, None, tracker, 0.5)
    if land_at:
        fly.land_phase(a, tracker, 0.5)
    return said


def test_down_in_front_of_the_gate_it_flies_on_until_it_sees_it_and_looks_at_it(monkeypatch):
    said = orders(monkeypatch, [-1.05, 0.40])
    assert said["gate"]["seen"] and said["gate"]["beside"] is None and said["land"]["look"] and said["gate"]["wait"] is None
    assert orders(monkeypatch, [-1.05, 0.40], wait=0.25)["gate"]["wait"] == 0.25


def test_down_behind_the_gate_it_only_gets_clear_of_it(monkeypatch):
    said = orders(monkeypatch, [0.45, 0.60])
    assert not said["gate"]["seen"] and said["gate"]["beside"] == 0.45 and not said["land"]["look"]
    assert orders(monkeypatch, None)["gate"]["beside"] is None


def test_a_policy_that_flies_the_laps_itself_is_left_alone_in_the_opening(monkeypatch):
    """As in every closed-loop evaluation of these policies (--no-lane --no-brake-ban)."""
    for home in ([-1.05, 0.40], [0.45, 0.60]):
        said = orders(monkeypatch, home)["gate"]
        assert said["lane"] is None and said["no_brake"] is None
    assert "lane" not in orders(monkeypatch, None)["gate"] and "lane" not in orders(monkeypatch, [0.45, 0.60], laps=1)["gate"]


def test_down_in_front_needs_laps(capsys):
    argv = ["--port", "x", "--gate-policy", "p", "--corners", "c", "--shadow", "--land-at", "-1.05", "0.4"]
    assert fly.main(argv) == 2 and "--laps" in capsys.readouterr().out         # after a single pass nothing flies it back round


def test_the_setup_for_laps_on_corners_alone_reckons_with_care():
    cfg = fly.config.load(overrides=["setup=loop_corners"])
    assert cfg["estimator"]["careful"] is True


def test_it_names_a_battery_that_sags(monkeypatch, tmp_path, capsys):
    """2026-12-31 to 2027-01-02: 8 of 12 flights with a battery that fell by over 0.36 V ended in a crash, 1 of 14 with the others."""
    real = FakeLink.telem.fget
    for down, weak in ((400, True), (310, False)):
        monkeypatch.setattr(FakeLink, "telem", property(lambda s: (lambda t: (setattr(t, "battery_mv", 4280 - (down if s.state != "IDLE_GROUND" else 0)), t)[1])(real(s))))
        went, link, out = rehearse(monkeypatch, tmp_path, capsys)
        assert went and ("THE WEAK KIND" in out) == weak, out
