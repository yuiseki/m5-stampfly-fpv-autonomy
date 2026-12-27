#!/usr/bin/env python3
"""First flight test: take off, hover in place, land. Every telemetry frame goes to a CSV.

    .venv/bin/python host/tools/fly_hover.py --port <bridge by-id> --hold 5 --i-have-approval

Run only after the pilot approved this flight. The stock auto-takeoff climbs to 0.5 m and holds position with the
optical flow; this script sends no velocity, only the link heartbeat (so the vehicle's link failsafe lands it if this
process dies). It lands early when the ToF reads above --max-alt or below --min-alt, the estimate drifts more than --max-drift, or the
battery drops below --min-bat. Ctrl-C lands; a second Ctrl-C sends EMERGENCY (motors off).
"""
import argparse
import csv
import json
import shutil
import math
import os
import signal
import sys
import threading
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from sfa.flight import Row, summarize  # noqa: E402
from sfa.heading import hold_rate  # noqa: E402
from sfa.mission import Path, UTurn, plan_legs  # noqa: E402
from sfa.link import Link  # noqa: E402
from sfa.sticks import StickHold, hover_throttle  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..", "..")


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", required=True)
    ap.add_argument("--hold", type=float, default=5.0, help="seconds to hover once FLYING")
    ap.add_argument("--max-alt", type=float, default=1.0, help="[m] land if the ToF reads above this")
    ap.add_argument("--min-alt", type=float, default=0.3, help="[m] land if a valid ToF reads below this")
    ap.add_argument("--max-drift", type=float, default=0.5, help="[m] land if the estimate moves this far")
    ap.add_argument("--min-bat", type=float, default=3.4, help="[V] land below this")
    ap.add_argument("--min-start-bat", type=float, default=4.0,
                    help="[V] refuse to take off below this resting voltage. The author's vehicle with the XIAO sagged "
                         "to 3.5..3.6 V in flight from 3.85..3.98 V at rest: the XIAO then reset (brownout) and the "
                         "vehicle ran out of thrust; from 4.09 V it stayed above 3.7 V and both were fine")
    ap.add_argument("--i-have-approval", action="store_true")
    ap.add_argument("--scenario", choices=["hover", "velfs", "uturn", "path", "stick", "guide"], default="hover",
                    help="guide: the host holds the place and the height by tilt and climb rate (GUIDE frames), with a nudge "
                         "forward and back and 0.3 s of a wrong descent in between, which it has to make good; "
                         "stick: hold, then the host hovers the vehicle on Angle-mode sticks for --stick-s (STABILIZE; "
                         "sfa.sticks.StickHold on the telemetry), then position hold again; velfs: hold, VEL (--vx forward, --vy right), stop, then go silent (link failsafe must hover, then land)")
    ap.add_argument("--distance", type=float, default=0.5,
                    help="[m] uturn: out this far along the start heading, turn 180 deg clockwise, come back")
    ap.add_argument("--pos-tol", type=float, default=0.08, help="[m] uturn, path: a point counts as reached within this")
    ap.add_argument("--plan", dest="plan_file",
                    help="path: flight plan JSON, e.g. plans/a_to_b_hover.json "
                         '{"legs": [{"go": 0.9}, {"turn": 88}], "end_hold": 3}; copied next to the flight CSV')
    ap.add_argument("--stick-s", type=float, default=2.0, help="[s] stick: how long the host has the sticks")
    ap.add_argument("--stick-move", type=float, default=0.0,
                    help="[m] stick: after 1 s on sticks shift the hold's target this far forward")
    ap.add_argument("--stick-return", type=float, default=0.0,
                    help="[s] stick: this long after --stick-move's shift, move the target back to the start")
    ap.add_argument("--stick-tilt", type=float, default=10.0, help="[deg] stick: tilt limit of the host's hover")
    ap.add_argument("--vx", type=float, default=0.1, help="[m/s] forward speed for velfs")
    ap.add_argument("--vy", type=float, default=0.0, help="[m/s] rightward speed for velfs (body frame; negative = left)")
    ap.add_argument("--vel-s", type=float, default=2.0, help="[s] how long to stream VEL for velfs")
    ap.add_argument("--yaw-k", type=float, default=1.5,
                    help="[1/s] heading hold gain while streaming VEL (0 = no hold, yaw rate 0 as before)")
    ap.add_argument("--yaw-max", type=float, default=0.5, help="[rad/s] heading hold rate limit")
    ap.add_argument("--viz", action="store_true", help="also serve the telemetry to the viewer (viz/) on ws :8807")
    ap.add_argument("--dry-run", action="store_true", help="preflight and countdown only, no takeoff")
    ap.add_argument("--watch", type=float, default=0.0, metavar="S",
                    help="no takeoff: log the telemetry for S seconds while the vehicle is "
                         "carried by hand; needs no approval, Ctrl-C ends it")
    a = ap.parse_args(argv)
    a.plan = None
    if a.scenario == "path":
        if not a.plan_file:
            ap.error("--scenario path needs --plan <file.json>")
        try:
            a.plan = json.load(open(a.plan_file))
            plan_legs(a.plan)
        except (OSError, ValueError) as e:
            ap.error(f"--plan {a.plan_file}: {e}")
        downs = [x for k, x in plan_legs(a.plan) if k == "down"]
        if downs and a.min_alt > min(downs) - 0.1:
            a.min_alt = round(min(downs) - 0.1, 3)  # the too-low guard must sit below the lowest down leg
    return a


def main():
    a = parse_args()
    if not a.i_have_approval and not a.dry_run and not a.watch:
        print("refused: pass --i-have-approval only after the pilot approved this flight")
        return 2

    os.makedirs(os.path.join(ROOT, "flights"), exist_ok=True)
    csv_path = os.path.join(ROOT, "flights", time.strftime("%Y%m%d-%H%M%S") + "-hover.csv")
    rows, out = [], open(csv_path, "w", newline="")
    if a.plan_file:
        shutil.copy(a.plan_file, csv_path.replace("-hover.csv", "-plan.json"))  # the plan this flight flew
    w = csv.writer(out)
    w.writerow(["t", "wall", "seq", "state", "mode", "flags", "tof_mm", "x", "y", "z", "vx", "vy", "vz", "roll", "pitch", "yaw",
                "m1", "m2", "m3", "m4", "battery_mv", "rssi", "cmd_age_ms", "arm_block", "guid_mode",
                "guidance_active", "takeoff_reached", "guid_alt_m", "throttle_axis", "thrust_n", "ctrl_vz_up",
                "cmd_yaw_rate", "phase", "cmd_vx", "cmd_vy", "cmd_vz",
                # raw flow and gyro (firmware/app/raw_accum.hpp): counts summed and gyro averaged since the last row
                "gx", "gy", "gz", "flow_dx", "flow_dy", "flow_n", "flow_squal", "gyro_avg_x", "gyro_avg_y", "gyro_n",
                # the 50 Hz single IMU sample, then raw accel z over every sample since the last row and the ESKF's
                # accel bias (the vz spikes that began with the XIAO, 2026-12-05)
                "ax", "ay", "az", "az_avg", "az_std", "az_min", "az_max", "accel_n", "accel_bias_z",
                "ax_avg", "ay_avg", "ax_std", "ay_std",
                # stick scenario: the sticks sent (throttle, roll, pitch, yaw), "" otherwise
                # (guide scenario: the climb rate [m/s] in place of the throttle)
                "stick_thr", "stick_roll", "stick_pitch", "stick_yaw", "cmd_lag"])
    lag = [lambda: None]
    cmd_yaw = [""]  # last VEL yaw rate sent [rad/s], "" while no VEL is streamed
    cmd = {"phase": "", "vx": "", "vy": "", "vz": "", "sticks": ""}  # mission phase, the body velocity or sticks sent

    feed = None
    if a.viz:
        from sfa.vizserver import Feed, VizServer      # only here: it needs websockets
        feed = Feed(VizServer().start())
    out_lock = threading.Lock()

    def on_telem(f):
        now, wall = time.monotonic(), time.time()
        if feed is not None:
            feed.on_telem(f, now)
        rows.append(Row(now, f.state_name, f.tof_bottom_mm, tuple(f.pos), f.battery_mv, f.flags, tuple(f.motor)))
        with out_lock:   # the telemetry thread can still deliver a row while the main thread closes the log
            if out.closed:
                return
            write_row(f, now, wall)

    def write_row(f, now, wall):
        w.writerow([f"{now:.4f}", f"{wall:.4f}", f.seq, f.state_name, f.mode_name, f.flags, f.tof_bottom_mm, *[f"{v:.4f}" for v in f.pos],
                    *[f"{v:.4f}" for v in f.vel], *[f"{math.degrees(v):.2f}" for v in f.att], *f.motor,
                    f.battery_mv, f.rssi, f.cmd_age_ms, f.arm_block, f.guid_mode, int(f.guidance_active),
                    int(f.takeoff_reached), f"{f.guid_alt_m:.3f}", f"{f.throttle_axis:.3f}", f"{f.thrust_n:.3f}",
                    f"{f.ctrl_vz_up:.3f}", cmd_yaw[0], cmd["phase"], cmd["vx"], cmd["vy"], cmd["vz"],
                    *[f"{v:.4f}" for v in f.gyro], f.flow_dx, f.flow_dy, f.flow_n, f.flow_squal,
                    *[f"{v:.4f}" for v in f.gyro_avg], f.gyro_n,
                    *[f"{v:.3f}" for v in f.accel], f"{f.accel_z_avg:.3f}", f"{f.accel_z_std:.3f}",
                    f"{f.accel_z_min:.3f}", f"{f.accel_z_max:.3f}", f.accel_n, f"{f.accel_bias_z:.4f}",
                    *[f"{v:.3f}" for v in f.accel_xy_avg + f.accel_xy_std],
                    *([f"{v:.4f}" for v in cmd["sticks"]] if cmd["sticks"] else [""] * 4),
                    "" if lag[0]() is None else f"{lag[0]():.4f}"])

    interrupts = [0]

    def on_sigint(*_):
        interrupts[0] += 1

    signal.signal(signal.SIGINT, on_sigint)
    t_takeoff = t_land = None
    marks = {}  # event -> host time (velfs)
    reason = "hold complete"
    with Link.open(a.port, on_telem=on_telem) as link:
        lag[0] = lambda: getattr(link, "cmd_lag", None)
        def wait(pred, timeout, emergency_at=2):
            t0 = time.monotonic()
            while time.monotonic() - t0 < timeout:
                if interrupts[0] >= emergency_at:
                    print("EMERGENCY:", link.emergency())
                    return "emergency"
                if interrupts[0] == 1:
                    return "ctrl-c"
                if pred(link.telem):
                    return "ok"
                time.sleep(0.02)
            return "timeout"

        if wait(lambda t: t is not None, 3.0) != "ok":
            print("no telemetry")
            return 1
        t = link.telem
        print("preflight:", t.state_name, f"bat {t.battery_mv / 1000:.2f}V", f"tof {t.tof_bottom_mm}mm",
              f"rssi {t.rssi}", "armed" if t.armed else "disarmed")
        if t.state_name != "IDLE_GROUND" or t.armed or (t.battery_mv < a.min_start_bat * 1000 and not a.watch):
            print(f"refused: need IDLE_GROUND, disarmed, battery >= {a.min_start_bat:.2f} V (--min-start-bat)")
            return 2
        if a.watch:
            print(f"watch: logging {a.watch:g} s, no takeoff (Ctrl-C ends)", flush=True)
            last = [0.0]

            def show(t):
                if time.monotonic() - last[0] >= 1.0:
                    last[0] = time.monotonic()
                    print(f"est {t.pos[0]:+.3f} {t.pos[1]:+.3f} tof {t.tof_bottom_mm} mm", flush=True)
                return False
            wait(show, a.watch, emergency_at=99)
            with out_lock:
                out.close()
            print("log:", os.path.relpath(csv_path, ROOT))
            return 0
        for n in (3, 2, 1):
            print(f"takeoff in {n}", flush=True)
            if wait(lambda t: False, 1.0) != "timeout":
                print("cancelled before takeoff")
                return 1

        if a.dry_run:
            print("dry run: no takeoff")
            return 0
        t_takeoff = time.monotonic()
        print("takeoff:", link.takeoff())
        r = wait(lambda t: t.state_name in ("ARMED_GROUND", "TAKEOFF", "FLYING"), 3.0)
        if r != "ok":
            reason = "takeoff did not start (ARM refused?)" if r == "timeout" else r
        else:
            r = wait(lambda t: t.state_name in ("FLYING", "LANDING", "IDLE_GROUND"), 12.0)
            if r == "ok" and link.telem.state_name != "FLYING":
                reason = f"vehicle aborted the takeoff ({link.telem.state_name})"
            elif r != "ok":
                reason = "no FLYING within 12 s" if r == "timeout" else r
            else:
                print("FLYING; holding", a.hold, "s", flush=True)
                x0, y0 = link.telem.pos[0], link.telem.pos[1]
                if a.scenario == "uturn" and a.max_drift < a.distance + 0.4:
                    a.max_drift = a.distance + 0.4  # the mission itself goes `distance` away
                    print(f"uturn: drift guard {a.max_drift:.2f} m", flush=True)
                if a.scenario == "path":
                    reach = sum(x for k, x in plan_legs(a.plan) if k == "go")
                    if a.max_drift < reach + 0.4:
                        a.max_drift = reach + 0.4  # at most the sum of the go legs away
                        print(f"path: drift guard {a.max_drift:.2f} m", flush=True)

                def bad(t):  # sets bad.reason
                    global_reason = None
                    if t.state_name != "FLYING":
                        global_reason = f"left FLYING ({t.state_name})"
                    elif t.tof_bottom_mm > a.max_alt * 1000:
                        global_reason = f"too high: tof {t.tof_bottom_mm} mm"
                    elif 0 < t.tof_bottom_mm < a.min_alt * 1000:
                        global_reason = f"too low: tof {t.tof_bottom_mm} mm"
                    elif math.hypot(t.pos[0] - x0, t.pos[1] - y0) > a.max_drift:
                        global_reason = f"drift {math.hypot(t.pos[0] - x0, t.pos[1] - y0):.2f} m"
                    elif 0 < t.battery_mv < a.min_bat * 1000:
                        global_reason = f"battery {t.battery_mv} mV"
                    bad.reason = global_reason
                    return global_reason is not None

                r = wait(bad, a.hold)
                if r == "ok":
                    reason = "early land: " + bad.reason
                elif r != "timeout":
                    reason = r
                elif a.scenario == "uturn":
                    reason = uturn(a, link, wait, bad, cmd_yaw, cmd)
                elif a.scenario == "path":
                    reason = path(a, link, wait, bad, cmd_yaw, cmd)
                elif a.scenario == "velfs":
                    reason = velfs(a, link, wait, bad, marks, cmd_yaw)
                elif a.scenario == "stick":
                    reason = stick(a, link, wait, bad, cmd)
                elif a.scenario == "guide":
                    reason = guide(a, link, wait, bad, cmd)
        link.mute(False)
        link.stop_stream()
        if reason == "failsafe landed":
            pass  # the vehicle landed by itself; nothing to send
        elif reason != "emergency":
            t_land = time.monotonic()
            print("land:", link.land(), f"({reason})", flush=True)
            interrupts[0] = 0  # from here one Ctrl-C means EMERGENCY
            on_ground = lambda t: t.state_name == "IDLE_GROUND" and not t.armed  # noqa: E731
            r = wait(on_ground, 15.0, emergency_at=1)
            if r == "timeout":
                print("still not on the ground after 15 s: land again:", link.land())
                r = wait(on_ground, 15.0, emergency_at=1)
            if r == "emergency":
                reason += " + emergency during landing"
        time.sleep(1.0)
    with out_lock:
        out.close()
    s = summarize(rows, t_takeoff, t_land)
    print("result:", reason)
    print("states:", " -> ".join(s["states"]))
    if s["reached_flying"]:
        lo, med, hi = s["hold_tof_m"] or (float("nan"),) * 3
        print(f"to FLYING {s['to_flying_s']:.2f} s, tof while FLYING min/median/max {lo:.3f}/{med:.3f}/{hi:.3f} m, "
              f"estimated horizontal drift {s['hold_drift_m']:.3f} m")
    if reason == "failsafe landed":
        print("landed: by the link failsafe (see after mute)")
    else:
        print("landed:", f"{s['land_s']:.2f} s after land" if s["landed"] else "NO")
    if marks:
        report_velfs(rows, marks)
    print("log:", os.path.relpath(csv_path, ROOT))
    return 0


def uturn(a, link, wait, bad, cmd_yaw, cmd, clock=time.monotonic):
    """Fly sfa.mission.UTurn on the vehicle's estimates, then stop the stream and hold 2 s; the caller lands."""
    print(f"uturn {a.distance} m", flush=True)
    return run_mission("uturn", UTurn(distance=a.distance, pos_tol=a.pos_tol), link, wait, bad, cmd_yaw, cmd,
                       2.0, clock)


def path(a, link, wait, bad, cmd_yaw, cmd, clock=time.monotonic):
    """Fly the legs of the --plan file (sfa.mission.Path), then hover its end_hold seconds (default 3); the caller
    lands."""
    print(f"path: {a.plan.get('name', '')} legs {a.plan['legs']}", flush=True)
    return run_mission("path", Path(plan_legs(a.plan), pos_tol=a.pos_tol), link, wait, bad, cmd_yaw, cmd,
                       float(a.plan.get("end_hold", 3.0)), clock)


def run_mission(name, m, link, wait, bad, cmd_yaw, cmd, end_hold, clock=time.monotonic):
    """Stream the mission's VEL on the vehicle's estimates, stop the stream, hover end_hold s."""
    out = {"c": None}

    def step(t):  # every 20 ms from wait(): next command from the newest telemetry, then the guards
        c = m.step(clock(), t)
        if c.phase != cmd["phase"] and c.kind == "vel":
            print(f"phase {c.phase}: pos {t.pos[0]:+.3f} {t.pos[1]:+.3f} yaw {math.degrees(t.att[2]):+.1f} deg",
                  flush=True)
        if c.kind != "vel":
            out["c"] = c
            return True
        link.set_velocity(*c.v)
        cmd_yaw[0], cmd["phase"] = f"{c.v[3]:.4f}", c.phase
        cmd["vx"], cmd["vy"], cmd["vz"] = f"{c.v[0]:.4f}", f"{c.v[1]:.4f}", f"{c.v[2]:.4f}"
        return bad(t)

    t = link.telem
    print(f"{name} from pos {t.pos[0]:+.3f} {t.pos[1]:+.3f} yaw {math.degrees(t.att[2]):+.1f} deg", flush=True)
    n_legs = len(getattr(m, "legs", [])) or 3
    r = wait(step, n_legs * m.phase_timeout_s + 5)
    link.stop_stream()
    cmd_yaw[0], cmd["phase"], cmd["vx"], cmd["vy"], cmd["vz"] = "", "", "", "", ""
    if r == "timeout":
        return f"{name} did not finish"
    if r != "ok":
        return r
    c = out["c"]
    if c is None:
        return "early land: " + bad.reason
    if c.kind == "abort":
        return f"{name} aborted: " + c.reason
    t = link.telem
    print(f"{name} done: pos {t.pos[0]:+.3f} {t.pos[1]:+.3f} yaw {math.degrees(t.att[2]):+.1f} deg; "
          f"holding {end_hold:g} s", flush=True)
    r = wait(bad, end_hold)
    if r == "ok":
        return "early land: " + bad.reason
    return f"{name} complete" if r == "timeout" else r


def stick(a, link, wait, bad, cmd):
    """Stick mode: average the hover throttle for 1 s of position hold, hover on Angle-mode sticks for stick_s
    (sfa.sticks.StickHold on the telemetry; the vehicle is in STABILIZE), send HOVER (position hold again) and
    watch 3 s; the caller lands. Any guard, Ctrl-C or the vehicle refusing stick mode hands back at once."""
    thr = []

    def collect(t):
        thr.append(hover_throttle(t))
        return bad(t)

    r = wait(collect, 1.0)
    if r == "ok":
        return "early land: " + bad.reason
    if r != "timeout":
        return r
    hold = StickHold(sum(thr) / len(thr), max_tilt_deg=a.stick_tilt)
    print(f"STICK for {a.stick_s:g} s: hover throttle {hold.hover_thr:.3f}", flush=True)
    refused, n, yaw0 = [False], [0], [0.0]

    def step(t):  # every 20 ms from wait()
        if t.stick_inhibit:
            refused[0] = True
            return True
        if bad(t):
            return True
        n[0] += 1
        if n[0] == 51 and getattr(a, "stick_move", 0.0):         # after 1 s on sticks
            yaw0[0] = t.att[2]
            hold.move(a.stick_move, yaw0[0])
            print(f"target {a.stick_move:+.2f} m forward", flush=True)
        back = getattr(a, "stick_return", 0.0)
        if back and getattr(a, "stick_move", 0.0) and n[0] == 51 + int(round(back / 0.02)):
            hold.move(-a.stick_move, yaw0[0])                    # along the same line, whatever the heading is now
            print("target back to the start", flush=True)
        cmd["sticks"] = hold.step(t)
        cmd["phase"] = "stick"
        link.set_sticks(*cmd["sticks"])
        return False

    r = wait(step, a.stick_s)
    print("hover:", link.hover(), flush=True)                # leaves stick mode: position hold at this place
    cmd["phase"], cmd["sticks"] = "", ""
    if refused[0]:
        return "stick mode ended by the vehicle (height or speed limit)"
    if r == "ok":
        return "early land: " + bad.reason
    if r != "timeout":
        return r
    print("position hold again; holding 3 s", flush=True)
    r = wait(bad, 3.0)
    if r == "ok":
        return "early land: " + bad.reason
    return "stick complete" if r == "timeout" else r


GUIDE_PLAN = ((2.0, "hold", None), (0.3, "forward", (None, -0.4)), (0.3, "back", (None, 0.4)), (2.0, "hold", None),
              (0.3, "wrong descent", (-0.5, None)), (2.5, "hold", None))       # [s], name, (climb [m/s], pitch stick) instead of the hold's


def guide(a, link, wait, bad, cmd, climb_gain=3.0):
    """Guidance (GUIDE frames; the vehicle is in ALT_HOLD and holds the climb rate it is given): hold the place with the
    tilt and the height with the climb rate, 12 cm above where position hold had it, through GUIDE_PLAN. Then HOVER
    and 3 s of position hold; the caller lands."""
    hold = StickHold(0.5)
    hold.target = (link.telem.pos[0], link.telem.pos[1], link.telem.pos[2] - 0.12)
    refused = [False]

    def leg(name, wrong):
        def step(t):
            if t.stick_inhibit:
                refused[0] = True
                return True
            if bad(t):
                return True
            _, roll, pitch, yaw = hold.step(t)
            down = t.pos[2] - hold.target[2]
            climb = max(-0.5, min(0.5, climb_gain * down))
            if wrong:
                climb, pitch = climb if wrong[0] is None else wrong[0], pitch if wrong[1] is None else wrong[1]
            cmd["phase"], cmd["sticks"] = "guide " + name, (climb, roll, pitch, yaw)
            link.set_guide(climb, roll, pitch, yaw)
            return False
        return step

    print("GUIDE:", ", ".join(f"{n} {s:g} s" for s, n, _ in GUIDE_PLAN), flush=True)
    r = "timeout"
    for seconds, name, wrong in GUIDE_PLAN:
        r = wait(leg(name, wrong), seconds)
        if r != "timeout":
            break
        t = link.telem
        print(f"after {name}: {100 * (hold.target[2] - t.pos[2]):+.0f} cm from the height, "
              f"{100 * math.hypot(t.pos[0] - hold.target[0], t.pos[1] - hold.target[1]):.0f} cm from the place", flush=True)
    print("hover:", link.hover(), flush=True)
    cmd["phase"], cmd["sticks"] = "", ""
    if refused[0]:
        return "guidance ended by the vehicle (height or speed limit)"
    if r == "ok":
        return "early land: " + bad.reason
    if r != "timeout":
        return r
    r = wait(bad, 3.0)
    if r == "ok":
        return "early land: " + bad.reason
    return "guide complete" if r == "timeout" else r


def velfs(a, link, wait, bad, marks, cmd_yaw):
    """VEL (body frame: vx forward, vy right) for vel_s, stop and hold 3 s, then mute the host: the vehicle must hover at 0.3 s and land at 2 s.

    While streaming, the yaw rate holds the heading the vehicle had when VEL started (sfa.heading, --yaw-k)."""
    marks["vel"] = time.monotonic()
    yaw0 = link.telem.att[2]
    print(f"VEL forward {a.vx} right {a.vy} m/s for {a.vel_s} s, heading hold k {a.yaw_k} on {math.degrees(yaw0):+.1f} deg",
          flush=True)

    def step(t):  # called every 20 ms by wait(): refresh the yaw rate from the newest telemetry, then the guards
        yr = hold_rate(t.att[2], yaw0, a.yaw_k, a.yaw_max) if a.yaw_k > 0 else 0.0
        link.set_velocity(a.vx, a.vy, 0.0, yr)
        cmd_yaw[0] = f"{yr:.4f}"
        return bad(t)

    r = wait(step, a.vel_s)
    link.stop_stream()
    cmd_yaw[0] = ""
    marks["stop"] = time.monotonic()
    if r == "ok":
        return "early land: " + bad.reason
    if r != "timeout":
        return r
    print("stop; holding 3 s", flush=True)
    r = wait(bad, 3.0)
    if r == "ok":
        return "early land: " + bad.reason
    if r != "timeout":
        return r
    print("MUTE: host silent, expecting hover at 0.3 s and land at 2 s", flush=True)
    link.mute(True)
    marks["mute"] = time.monotonic()
    r = wait(lambda t: t.state_name == "LANDING" or t.tof_bottom_mm > a.max_alt * 1000, 4.0)
    if r != "ok" or link.telem.state_name != "LANDING":
        link.mute(False)
        return "failsafe did not land within 4 s" if r == "timeout" else (r if r != "ok" else "too high while muted")
    r = wait(lambda t: t.state_name == "IDLE_GROUND" and not t.armed, 15.0, emergency_at=1)
    link.mute(False)
    if r == "ok":
        marks["ground"] = time.monotonic()
        return "failsafe landed"
    return "failsafe landing not finished in 15 s" if r == "timeout" else r


def report_velfs(rows, marks):
    def at(t):
        return min(rows, key=lambda r: abs(r.t - t))
    if "vel" in marks and "stop" in marks:
        p0, p1 = at(marks["vel"]).pos, at(marks["stop"]).pos
        p2 = at(marks["stop"] + 3.0).pos if "mute" in marks else p1
        print(f"VEL: moved {math.hypot(p1[0] - p0[0], p1[1] - p0[1]):.3f} m (NED dx {p1[0] - p0[0]:+.3f} "
              f"dy {p1[1] - p0[1]:+.3f}), after stop {math.hypot(p2[0] - p1[0], p2[1] - p1[1]):.3f} m more")
    if "mute" in marks:
        m = marks["mute"]
        def first(pred):
            r = next((r for r in rows if r.t >= m and pred(r)), None)
            return f"{(r.t - m) * 1000:.0f} ms" if r else "never"
        print("after mute: LINK_HOVER flag", first(lambda r: r.flags & 0x04), "| LINK_LAND flag",
              first(lambda r: r.flags & 0x08), "| LANDING", first(lambda r: r.state == "LANDING"),
              "| on the ground", first(lambda r: r.state == "IDLE_GROUND"))


if __name__ == "__main__":
    sys.exit(main())
