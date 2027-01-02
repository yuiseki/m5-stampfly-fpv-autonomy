#!/usr/bin/env python3
"""Run the FPV student on the real vehicle: XIAO frames and telemetry in, Angle-mode sticks out over the link.

Two ways to run it. Both need the camera frames, which the recorder hands over:

    .venv/bin/python host/tools/record.py rec/ --passive --forward 127.0.0.1:5611      (repository root, own terminal)

  Shadow (no approval needed, nothing is sent but the link heartbeat): the policy runs on the live frames and its
  sticks are only logged. The vehicle can sit on the floor or be carried by hand. Use it to check the whole
  chain (frames arriving, their age, the policy's rate and output) before any flight.

    sim/.venv/bin/python sim/scripts/fly_policy.py --port <bridge> --shadow --seconds 10

  Flight (only after the pilot approved this flight): take off, hold, hand the sticks to the policy for at most
  --duration seconds or --max-distance metres on the vehicle's own estimate, then position hold and land.

    sim/.venv/bin/python sim/scripts/fly_policy.py --port <bridge> --duration 1.5 --max-distance 2.5 --i-have-approval

  With --gate-policy the sticks go to a state policy instead, which flies on the position relative to the gate from the
  corner network and the gate filter (docs/sim/gate-state.md):

    sim/.venv/bin/python sim/scripts/fly_policy.py --port <bridge> --gate-policy sim/checkpoints/<policy>/teacher.pkl \
        --corners sim/checkpoints/<corners>/corners.pkl --setup cardboard_table_short_measured --duration 8 --i-have-approval

What ends the policy phase: the duration, the distance, a camera frame older than 150 ms, the vehicle refusing
stick mode (its height limits 0.2..1.6 m, its speed limit 2 m/s), a guard here (ToF height, battery), Ctrl-C
(a second Ctrl-C is EMERGENCY: motors off). If this process dies the vehicle goes to position hold after 0.1 s
and lands after 2 s by itself. The vehicle needs free room behind the gate to stop: see docs/sim/sils.md.

Every 20 ms step is logged to flights/<time>-policy.csv.
"""
import argparse
import csv
import math
import os
import signal
import statistics
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "host"))
from sfa.link import Link  # noqa: E402
from sfa.passon import pass_on  # noqa: E402
from sfa.sticks import hover_throttle, settled_hover_throttle  # noqa: E402

from stampfly_fpv import config  # noqa: E402
from stampfly_fpv.deploy import SPEED_LIMIT, climb_rate, StatePilot, StudentPilot  # noqa: E402
from stampfly_fpv.landing import LandPhase  # noqa: E402
from stampfly_fpv.room_positions import RoomPositions  # noqa: E402
from stampfly_fpv.runner import tell_orders, Keep, Limits, ForwardedFrames, GatePhase, LeavePhase, PolicyPhase, RoundPhase, gate_ready  # noqa: E402

STEP = 0.02
FIELDS = ["t", "wall", "phase", "state", "mode", "flags", "tof_mm", "x", "y", "z", "vx", "vy", "vz", "roll", "pitch",
          "yaw", "battery_mv", "thrust_n", "stick_thr", "stick_roll", "stick_pitch", "stick_yaw", "frame_id",
          "frame_age", "moved", "est_u", "est_v", "est_w", "est_vu", "est_vv", "est_vw", "est_yaw", "est_sd", "corners"]
LINK = ["cmd_lag"]           # [s] sfa.link.Link.cmd_lag: how old the sticks are that the vehicle flies on


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", required=True, help="the bridge's serial port")
    ap.add_argument("--student", default=str(REPO / "sim" / "checkpoints" / "student_slow" / "student.pkl"),
                    help="the speed-limited student by default (docs/sim/results.md)")
    ap.add_argument("--gate-policy", help="fly this state policy on the position relative to the gate")
    ap.add_argument("--corners", help="with --gate-policy: the corner network")
    ap.add_argument("--setup", default="cardboard_table_short_measured", help="with --gate-policy: the measured gate")
    ap.add_argument("--laps", type=int, default=1, help="with a policy trained on loop_one_gate: passes in a row, round the gate's side in between")
    ap.add_argument("--round", choices=("right", "left"), help="with --laps and a policy trained for one pass: a formula flies the way back, round this side of the gate")
    ap.add_argument("--leave", type=float, default=0.12, help="[m] with --round: so far on behind the gate before it brakes and turns")
    ap.add_argument("--turn", type=float, nargs=2, metavar=("RADIUS", "SPEED"), help="[m] [m/s] with --round: behind the gate half a circle without stopping, "
                    "from where --hand-over says, instead of --leave and the first two corners of --way")
    ap.add_argument("--way", type=float, nargs=5, default=[0.35, 0.90, 1.05, 1.0, 1.0], metavar=("BEHIND", "BESIDE", "FRONT", "SPEED", "GLANCE"),
                    help="[m] [m/s] [rad] with --round: how far from the gate's centre the way back leads, and how fast")
    ap.add_argument("--keep", type=float, nargs=4, metavar=("FRONT", "BACK", "LEFT", "RIGHT"),
                    help="[m] land when the vehicle is this far from the gate's centre by its own reckoning: what is free round the gate")
    ap.add_argument("--mirror", action="store_true", help="fly the policy left for right (learned round the left side, flown round the right)")
    ap.add_argument("--above", type=float, default=0.0, metavar="M", help="[m] a stick policy flies this much above the opening's centre: near full throttle a "
                    "vehicle that has sunk does not come up again, while there is room above")
    ap.add_argument("--aside", type=float, default=0.0, metavar="M", help="[m] pass this much to the right of the opening's centre (negative: left), "
                    "away from the post of the side it turns to")
    ap.add_argument("--hand-over", type=float, default=0.3, help="[m] behind the gate: position hold takes over")
    ap.add_argument("--room-positions", metavar="BIND", help="listen here (0.0.0.0:5612) for positions from a map of the room: scripts/room_map.py serve")
    ap.add_argument("--land-at", type=float, nargs=2, metavar=("U", "V"), help="[m] after the last pass down to the floor at this place beside the gate "
                    "(behind it, to its right), with a policy that works the throttle itself. U < 0, in front of it: the policy flies on until it "
                    "sees the gate again, and the vehicle looks at it on the way down (setup loop_corners, no map of the room)")
    ap.add_argument("--wait-for-pictures", type=float, metavar="S", help="[s] with --gate-policy: no picture for so long, the gate in view before and room "
                    "to stop in front of it: stop there and wait for the next, instead of going through blind")
    ap.add_argument("--find-timeout", type=float, default=12.0, help="[s] in the hold to find the gate, or land")
    ap.add_argument("--telem-to", nargs="?", const="127.0.0.1:5612", metavar="HOST:PORT",
                    help="pass every telemetry frame on to a dashboard on this computer (python -m dashboard --telem)")
    ap.add_argument("--frames", default="127.0.0.1:5611", help="where record.py --forward sends the frames")
    ap.add_argument("--frames-clock", choices=("sender", "arrival"), default="sender",
                    help="arrival: record.py runs on another computer (give --frames 0.0.0.0:5611)")
    ap.add_argument("--shadow", action="store_true", help="send no sticks and do not take off: log only")
    ap.add_argument("--seconds", type=float, default=10.0, help="[s] shadow: how long to run")
    ap.add_argument("--hold", type=float, default=5.0, help="[s] at least this long between FLYING and the policy, the climb included")
    ap.add_argument("--hold-height", type=float, help="[m] climb to this in position hold before the policy (default: with "
                    "--gate-policy the height of the opening's centre; 0: stay at the stock takeoff height, about 0.58 m)")
    ap.add_argument("--duration", type=float, default=1.5, help="[s] the longest the policy has the sticks")
    ap.add_argument("--max-distance", type=float, default=2.5,
                    help="[m] hand back when the vehicle's estimate has moved this far")
    ap.add_argument("--speed-limit", type=float, nargs=3, metavar=("SOFT", "HARD", "BRAKE"), default=list(SPEED_LIMIT),
                    help="[m/s, m/s, stick] hold the forward stick back from SOFT, nose-up BRAKE at HARD (estimated "
                         "speed), so the vehicle's own 2 m/s guard does not end stick mode before the gate")
    ap.add_argument("--no-speed-limit", dest="speed_limit", action="store_const", const=None)
    ap.add_argument("--max-frame-age", type=float, default=0.15, help="[s] hand back when the newest frame is older")
    ap.add_argument("--max-alt", type=float, default=1.5, help="[m] hand back and land if the ToF reads above this")
    ap.add_argument("--min-alt", type=float, default=0.25, help="[m] hand back and land if a valid ToF reads below")
    ap.add_argument("--min-bat", type=float, default=3.4, help="[V] land below this")
    ap.add_argument("--min-hover-bat", type=float, default=3.75,
                    help="[V] land instead of climbing on when the battery is below this 1 s after the takeoff. Of the "
                         "author's 8 flights on 2026-12-26 the 5 good ones were at 3.79..3.95 V then, the 2 falls and the "
                         "one that lost the gate at 3.60..3.71 V, all with rests above 4.0 V: one motor was at full duty")
    ap.add_argument("--max-hover-duty", type=float, default=0.83,
                    help="land instead of flying at the gate if the motors need more than this part of their range, on average, "
                         "to hover: in the simulation such vehicles sink on the way, whatever they are told")
    ap.add_argument("--height-gains", type=float, nargs=2, metavar=("KZ", "KVZ"),
                    help="the height comes from a law on the position relative to the gate instead of from the policy (deploy.StatePilot)")
    ap.add_argument("--min-start-bat", type=float, default=4.0,
                    help="[V] refuse to take off below this resting voltage. The author's vehicle with the XIAO sagged "
                         "to 3.5..3.6 V in flight from 3.85..3.98 V at rest: the XIAO then reset (brownout) and the "
                         "vehicle ran out of thrust; from 4.09 V it stayed above 3.7 V and both were fine")
    ap.add_argument("--hover-throttle", type=float, default=0.5,
                    help="shadow: the hover throttle the stick history starts with (in flight it is measured)")
    ap.add_argument("--i-have-approval", action="store_true")
    ap.add_argument("--wait-for", metavar="FILE", help="load everything, then wait until this file exists (it is removed) "
                    "and take off at once if both links are good: nobody should stand waiting for a takeoff")
    ap.add_argument("--wait-timeout", type=float, default=1800.0, help="[s] with --wait-for: give up after this")
    return ap.parse_args(argv)


# what the vehicle did and felt, to explain a fall afterwards (telemetry frame -> names of its values)
FELT = {"motor": ("m1", "m2", "m3", "m4"), "gyro": ("gx", "gy", "gz"), "accel_xy_avg": ("ax_avg", "ay_avg"), "accel_z_avg": ("az_avg",),
        "flow_dx": ("flow_dx",), "flow_dy": ("flow_dy",), "flow_squal": ("flow_squal",), "rssi": ("rssi",)}


class Log:
    def __init__(self, path):
        self.f = open(path, "w", newline="")
        self.w = csv.DictWriter(self.f, fieldnames=list(FIELDS) + LINK + [n for names in FELT.values() for n in names], restval="")
        self.w.writeheader()
        self.t0, self.link = time.monotonic(), None

    def row(self, phase, t, sticks=None, info=None):
        r = dict(t=f"{time.monotonic() - self.t0:.4f}", wall=f"{time.time():.4f}", phase=phase)
        if t is not None:
            r.update(state=t.state_name, mode=t.mode_name, flags=t.flags, tof_mm=t.tof_bottom_mm,
                     battery_mv=t.battery_mv, thrust_n=f"{t.thrust_n:.4f}",
                     **{k: f"{v:.4f}" for k, v in zip(("x", "y", "z", "vx", "vy", "vz", "roll", "pitch", "yaw"),
                                                      list(t.pos) + list(t.vel) + list(t.att))})
            for k, names in FELT.items():
                v = getattr(t, k, None)
                if v is not None:
                    r.update({n: f"{x:.4g}" for n, x in zip(names, v if isinstance(v, (list, tuple)) else [v])})
        lag = getattr(self.link, "cmd_lag", None)
        if lag is not None:
            r["cmd_lag"] = f"{lag:.4f}"
        if sticks is not None:
            r.update({k: f"{v:.4f}" for k, v in zip(("stick_thr", "stick_roll", "stick_pitch", "stick_yaw"), sticks)})
        if info:
            r.update(frame_id=info.get("frame_id", ""), frame_age=f"{info.get('frame_age', float('nan')):.4f}",
                     moved=f"{info['moved']:.3f}" if "moved" in info else "")
            if "est" in info:
                e = info["est"]
                r.update({k: f"{v:.4f}" for k, v in zip(FIELDS[-9:-1], (*e.p, *e.v, e.yaw, e.std[:3].max()))}, corners=info["used"])
        self.w.writerow(r)

    def close(self):
        self.f.close()


def run_phase(phase, link, log, guard, interrupted, clock=time.time, sleep=time.sleep, name="policy"):
    """Step the policy phase every 20 ms until it ends. Returns (reason, steps). Sticks go to the link only when
    phase.send is set."""
    n = 0
    next_t = time.monotonic()
    while True:
        t = link.telem
        if interrupted():
            return "ctrl-c", n
        bad = guard(t) if phase.send else None
        if bad:
            return bad, n
        now = clock()
        kind, out, info = phase.step(now, t)
        if kind == "end":
            log.row("end", t, None, info)
            return out, n
        if phase.send:
            tell_orders(getattr(phase, "tracker", None), now, out, getattr(getattr(phase, "pilot", None), "guide", False))
            if getattr(getattr(phase, "pilot", None), "guide", False):
                link.set_guide(climb_rate(out[0]), *out[1:])
            else:
                link.set_sticks(*out)
        log.row(name if phase.send else "shadow", t, out, info)
        n += 1
        next_t += STEP
        d = next_t - time.monotonic()
        if d > 0:
            sleep(d)
        else:
            next_t = time.monotonic()


def main(argv=None):
    a = parse_args(argv)
    if not a.shadow and not a.i_have_approval:
        print("refused: pass --i-have-approval only after the pilot approved this flight (or use --shadow)")
        return 2
    if a.gate_policy:
        return main_gate(a)
    cfg = config.load()
    print("loading the student", flush=True)
    pilot = StudentPilot(a.student, cfg)
    frames = ForwardedFrames(a.frames, pilot.size, cfg["timing"]["camera_latency"], clock=a.frames_clock)
    return session(a, pilot, frames)


def gate_phase(a, pilot, tracker, hover):
    tracker.hover = hover
    if a.round:
        return RoundPhase(pilot, tracker, hover, a.duration, tracker.half, a.hand_over, laps=a.laps, side=1 if a.round == "right" else -1,
                          back=dict(zip(("behind", "beside", "front", "speed", "glance"), a.way)), leave=a.leave, turn=a.turn)
    own = dict(lane=None, no_brake=None) if a.land_at and a.laps > 1 else {}      # these policies were trained and measured without that help
    return GatePhase(pilot, tracker, hover, a.duration, tracker.half, a.hand_over, laps=a.laps, **own, seen=in_front(a), wait=a.wait_for_pictures, beside=0.45 if a.land_at and a.laps > 1 and not in_front(a) else None)


def in_front(a):
    """Down in front of the gate, with the gate in view: where a vehicle that has only its corners knows best where it is."""
    return bool(a.land_at) and a.land_at[0] < 0


def land_phase(a, tracker, hover):
    return LandPhase(tracker, hover, a.land_at, tracker.filter.hgate, look=in_front(a))


def main_gate(a):
    from stampfly_fpv.gate_tracker import IMAGE, GateTracker, corner_finder
    if not a.corners:
        print("refused: --gate-policy needs --corners")
        return 2
    if in_front(a) and a.laps < 2:
        print("refused: --land-at in front of the gate needs --laps 2 or more, for the policy to fly back round it")
        return 2
    cfg = config.load(overrides=[f"setup={a.setup}"])
    print("loading the corner network and the state policy", flush=True)
    frames = ForwardedFrames(a.frames, IMAGE, cfg["timing"]["camera_latency"], clock=a.frames_clock)
    tracker = GateTracker(cfg, corner_finder(a.corners, cfg["camera"]), frames)
    tracker.half = cfg["course"]["gate_inner"] / 2
    pilot = StatePilot(a.gate_policy, tracker.filter.hgate, int(cfg["action"]["history"]), height_gains=a.height_gains, mirror=a.mirror)
    pilot.aside, pilot.above = a.aside, a.above
    if a.room_positions:
        tracker.room = RoomPositions(a.room_positions, frames, tracker)
        print(f"positions from the room map: listening on {a.room_positions}", flush=True)
    try:
        return session(a, pilot, frames, tracker)
    finally:
        tracker.close()
        if tracker.room:
            tracker.room.close()
            late = sorted(tracker.room.late)
            print(f"positions from the room map: {tracker.room.received} received, {tracker.room.taken} used, {tracker.room.weak} too weak, "
                  f"{tracker.room.bad} refused" + (f"; median {late[len(late) // 2]:.2f} s old" if late else ""))


def session(a, pilot, frames, tracker=None):
    os.makedirs(REPO / "flights", exist_ok=True)
    path = REPO / "flights" / (time.strftime("%Y%m%d-%H%M%S") + ("-shadow.csv" if a.shadow else "-policy.csv"))
    log = Log(path)
    interrupts = [0]
    signal.signal(signal.SIGINT, lambda *_: interrupts.__setitem__(0, interrupts[0] + 1))
    rc = 1
    try:
        heard = tracker.telemetry if tracker else None
        with Link.open(a.port, on_telem=pass_on(a.telem_to, then=heard) if a.telem_to else heard) as link:
            log.link = link
            if tracker:
                tracker.start()
            rc = fly(a, link, pilot, frames, log, interrupts, tracker)
    finally:
        frames.close()
        log.close()
        print(f"frames received {frames.received}, undecodable {frames.bad}")
        print("log:", os.path.relpath(path, REPO))
    return rc


def link_trouble(link, frames, seconds=2.0, telemetry=42.0, camera=30.0, gap=0.25, pings=15):
    """Watch both links for a moment. None if they are good enough to take off, or what is wrong."""
    t0 = last = time.monotonic()
    seq, n, worst, f0 = None, 0, 0.0, frames.received
    while (now := time.monotonic()) - t0 < seconds:
        t = link.telem
        if t is not None and t.seq != seq:
            worst, last, n, seq = max(worst, now - last), now, n + (seq is not None), t.seq
        time.sleep(0.002)
    worst = max(worst, time.monotonic() - last)
    fps = (frames.received - f0) / seconds
    print(f"links: telemetry {n / seconds:.0f}/s, longest gap {1e3 * worst:.0f} ms, camera {fps:.0f} frames/s", flush=True)
    if n / seconds >= telemetry and worst <= gap and hasattr(link, "ping"):
        # and the way there: the vehicle once sent everything and heard nothing, and only the take-off order told (2026-12-27)
        got = sum(link.ping(0.1) is not None for _ in range(pings))
        print(f"links: {got} of {pings} pings answered", flush=True)
        if got < 0.9 * pings:                                    # 13 of 15 was let through: minutes later the link was 0.4 s late
            return f"the vehicle hardly hears: {got} of {pings} pings answered"
    if n / seconds < telemetry or worst > gap:
        return f"telemetry {n / seconds:.0f}/s with a gap of {1e3 * worst:.0f} ms"
    return f"camera {fps:.0f} frames/s" if fps < camera else None


def climb_to(left, fast):
    """[m/s] towards the height that is `left` [m] above. Slowly if it has to stop there, briskly if it flies on."""
    return max(-0.2, min(0.4, 1.5 * left)) if fast else max(-0.2, min(0.2, left))


def may_go(flying, left, ready, at_least=0.4, within=0.08, lag=0.0):
    """Off to the gate? It is found, and the height is near enough: in the simulation 65 of 80 passes from 10 cm too low, 67 from the
    right height, 58 from 20 cm too low. Every second of hovering only gives the vehicle time to turn and drift."""
    # lag [s]: how old the commands are that the vehicle has. Up to 1 s in the hover before a pass (2026-12-27 18:58), 0.02 to 0.05 usually
    return bool(flying >= at_least and ready and abs(left) < within and (lag or 0.0) < 0.2)


class Arrived:
    """Is it at its height? Within `near` m of it and slower than `slow` m/s for `lasting` s: `left` [m] to go, `up` [m/s]. It is steered by what
    is left: stopping a steady climb carried it 6..14 cm too high. Not until it stands quite still: in 3 of 14 hovers of 2027-01-02 the
    vehicle began to spin 0.3 to 1.4 s after it had got there, and was landed before the policy had flown."""

    def __init__(self, near=0.06, slow=0.15, lasting=0.1):
        self.near, self.slow, self.lasting, self.since = near, slow, lasting, None

    def __call__(self, now, left, up):
        if abs(left) >= self.near or abs(up) >= self.slow:
            self.since = None
            return False
        self.since = now if self.since is None else self.since
        return now - self.since >= self.lasting


WEAK_BATTERY = 360.0             # [mV] from rest to the hover; its lift at full throttle leaves half the margin (docs/sim/all-flights.md)


def hover_duty(samples, window=2.0):
    """The motors' share in hover from (time [s], share): the median of the last seconds, the slow end of the take-off included. Speeding
    up into the climb takes 3 % more, and 84 % for 0.6 s ended a flight that had the power (2026-12-27 20:15). Within 1 % of the
    hover seconds later in 11 of 13 flights of that day."""
    return statistics.median(d for t, d in samples if t >= samples[-1][0] - window)


def wait_for_word(given, check, timeout=1800.0, stop=lambda: False, fresh=6.0, clock=time.monotonic, sleep=time.sleep, say=None):
    """Until the approval is given, check the links again and again and say how they are. Only after two good checks in a row does it say READY
    TO ASK: then the pilot may be asked. With the word it takes off at once (None) when the last check was good, else the word is refused
    at once (why): whoever has given it must not stand beside a vehicle that takes off half a minute later. check(): None if all is well."""
    say = say or (lambda m: print(m, flush=True))
    t0, good, last, told = clock(), 0, None, None
    while not given():
        if stop() or clock() - t0 > timeout:
            return "interrupted" if stop() else "no word came"
        why = check()
        last, good = clock(), 0 if why else good + 1
        now = f"NOT YET: {why}" if why else "READY TO ASK: links and battery are good" if good >= 2 else None
        if now and now != told:
            say(now)
            told = now
        sleep(0.05)
    if good >= 2 and clock() - last < fresh:
        return None
    return check() or None


def height_left(t, target, seen, centre=None):
    """[m] still to climb to `target`. By the gate as the camera sees it (gate_filter.State) when that is sure, whose
    opening's centre is at `centre` (default: at the target); else by the vehicle's own height."""
    own = target + t.pos[2]
    if seen is None or seen.age > 0.15 or seen.std[2] > 0.05:
        return own
    by_gate = seen.p[2] + target - (target if centre is None else centre)
    return by_gate if abs(by_gate - own) < 0.25 else own


def fly(a, link, pilot, frames, log, interrupts, tracker=None):
    def wait(pred, timeout, phase="", emergency_at=2):
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout:
            if interrupts[0] >= emergency_at:
                print("EMERGENCY:", link.emergency())
                return "emergency"
            if interrupts[0] == 1 and emergency_at > 1:
                return "ctrl-c"
            if link.telem is not None:
                if phase:
                    log.row(phase, link.telem)
                if pred(link.telem):
                    return "ok"
            time.sleep(STEP)
        return "timeout"

    limits = Limits(tracker, a.keep, a.min_alt, a.max_alt)
    def guard(t, space=True):
        if why := limits(time.monotonic(), t, space):
            return why
        if 0 < t.battery_mv < a.min_bat * 1000:
            return f"battery {t.battery_mv} mV"
        return None

    if a.wait_for:
        go, t0 = Path(a.wait_for), time.monotonic()
        go.unlink(missing_ok=True)                     # one left over from before is no approval
        print("ready, waiting for", go, flush=True)

        def check():
            t = link.telem
            if t is None or (age := link.telem_age() if hasattr(link, "telem_age") else 0.0) is None or age > 1.0:
                time.sleep(0.2)
                return "the vehicle is off"
            if t.battery_mv < a.min_start_bat * 1000:
                return f"battery {t.battery_mv / 1000:.2f} V"
            if t.state_name != "IDLE_GROUND" or t.armed:
                return f"the vehicle is {t.state_name}"
            return link_trouble(link, frames)
        why = wait_for_word(go.exists, check, a.wait_timeout, lambda: interrupts[0] > 0)
        go.unlink(missing_ok=True)
        if why in ("no word came", "interrupted"):
            print("not started:", why)
            return 1
        if why:
            print("refused:", why)
            return 2
    if wait(lambda t: True, 3.0) != "ok":
        print("no telemetry")
        return 1
    if wait(lambda t: frames.received > 0, 5.0) != "ok":
        print(f"no camera frame on {a.frames}: is record.py --forward {a.frames} running, and the XIAO streaming?")
        return 1
    t = link.telem
    print("preflight:", t.state_name, f"bat {t.battery_mv / 1000:.2f}V", f"tof {t.tof_bottom_mm}mm",
          f"frames {frames.received}", flush=True)

    if a.shadow:
        if tracker:
            wait(lambda t: tracker.state() is not None, a.find_timeout)
            phase = GatePhase(pilot, tracker, a.hover_throttle, a.seconds, tracker.half, a.hand_over, send=False)
        else:
            phase = PolicyPhase(pilot, frames, a.hover_throttle, a.seconds, float("inf"), send=False)
        t0 = time.monotonic()
        reason, n = run_phase(phase, link, log, guard, lambda: interrupts[0] > 0)
        dt = time.monotonic() - t0
        print(f"shadow: {n} policy steps in {dt:.1f} s ({n / max(dt, 1e-6):.1f} Hz), {phase.n_frames} frames used, "
              f"ended by: {reason}")
        return 0 if n else 1

    if t.state_name != "IDLE_GROUND" or t.armed or t.battery_mv < a.min_start_bat * 1000:
        print(f"refused: need IDLE_GROUND, disarmed, battery >= {a.min_start_bat:.2f} V (--min-start-bat)")
        return 2
    for n in () if a.wait_for else (3, 2, 1):         # the word has been given: now
        print(f"takeoff in {n}", flush=True)
        if wait(lambda t: False, 1.0) != "timeout":
            print("cancelled before takeoff")
            return 1
    if hasattr(tracker, "forget"):
        tracker.forget()
    print("takeoff:", link.takeoff(), flush=True)
    reason = None
    duty = []                                 # (time [s], share of their range the motors run at)
    rest, volts = t.battery_mv, []

    def power(t):
        if getattr(t, "motor", None):
            duty.append((time.monotonic(), sum(t.motor) / 4000.0))
            volts.append(t.battery_mv)
        return False
    r = wait(lambda t: power(t) or t.state_name == "FLYING", 15.0, "takeoff")
    if r != "ok":
        reason = "no FLYING within 15 s" if r == "timeout" else r
    else:
        t_flying = time.monotonic()
        yaw0 = link.telem.att[2]
        bad, steer, left = [None], [False], [0.0]
        centre = getattr(tracker.filter, "hgate", None) if tracker else None
        target = a.hold_height if a.hold_height is not None else centre or 0.0

        def hold_bad(t):
            hold.append((time.monotonic(), hover_throttle(t), -t.vel[2]))
            power(t)
            if steer[0]:                       # HOVER alone climbs by another 10 cm in the next seconds
                left[0] = height_left(t, target, tracker.state() if tracker else None, centre)
                link.set_velocity(0.0, 0.0, climb_to(left[0], fast), 0.0)
            turned = math.degrees(math.remainder(t.att[2] - yaw0, 2 * math.pi))        # nobody asked for a turn while it hovers
            bad[0] = (guard(t, space=False) or (None if t.state_name == "FLYING" else f"left FLYING ({t.state_name})")
                      or (f"turned by {turned:+.0f} deg in hover: propellers or motors?" if abs(turned) > 40 else None))
            return bad[0] is not None

        hold = []                              # (time [s], throttle, climb rate) of position hold
        volts = []
        fast = bool(tracker and target and getattr(pilot, "guide", False))   # it steers its height itself on the way to the gate
        if fast:                               # so climb, look for the gate and watch the battery all at once, and go
            left[0], steer[0] = target + link.telem.pos[2], True
            r = wait(lambda t: volts.append(t.battery_mv) or hold_bad(t)
                     or may_go(time.monotonic() - t_flying, left[0], gate_ready(tracker.state(), tracker.half) and not limits.outside(), max(a.hold, 0.4), lag=getattr(link, "cmd_lag", None)),
                     a.find_timeout, "climb")
            if r == "timeout":
                r, bad[0] = "ok", limits.outside() or f"the gate was not found well enough, or the height not reached ({left[0]:+.2f} m left): " + str(tracker.state())
            elif r == "ok" and bad[0] is None:
                r = "timeout"
                print(f"on the way {time.monotonic() - t_flying:.1f} s after the take-off, at {-link.telem.pos[2]:.2f} m, {left[0]:+.2f} m left", flush=True)
        elif tracker and target:               # with sticks too: climb, look and measure at once, and go as soon as it is there
            there, left[0], steer[0] = Arrived(), target + link.telem.pos[2], True
            r = wait(lambda t: volts.append(t.battery_mv) or hold_bad(t) or (there(time.monotonic(), left[0], -t.vel[2])
                     and time.monotonic() - t_flying >= a.hold and gate_ready(tracker.state(), tracker.half) and not limits.outside()), a.find_timeout, "climb")
            if r == "timeout":
                r, bad[0] = "ok", limits.outside() or f"the gate was not found well enough, or the height not reached ({left[0]:+.2f} m left): " + str(tracker.state())
            elif r == "ok" and bad[0] is None:
                r = "timeout"
                print(f"at {-link.telem.pos[2]:.2f} m {time.monotonic() - t_flying:.1f} s after the take-off", flush=True)
        else:
            r = wait(lambda t: volts.append(t.battery_mv) or hold_bad(t), 1.0, "hold")
        if r == "timeout" and (v := sorted(volts)[len(volts) // 2] / 1000) < a.min_hover_bat:
            r, bad[0] = "ok", f"weak battery: {v:.2f} V in hover"
        if r == "timeout" and target and not tracker:
            there, steer[0] = Arrived(), True
            r = wait(lambda t: hold_bad(t) or there(time.monotonic(), left[0], -t.vel[2]), 5.0, "climb")
            r = "timeout" if r == "ok" and bad[0] is None else r           # there, or as near as 5 s took it
            if r == "timeout":
                print(f"holding {-link.telem.pos[2]:.2f} m", flush=True)
        if r == "timeout" and not (tracker and target):
            r = wait(hold_bad, max(0.0, a.hold - (time.monotonic() - t_flying)), "hold")
        if r == "timeout" and tracker and not target:
            r = wait(lambda t: hold_bad(t) or (gate_ready(tracker.state(), tracker.half) and not limits.outside() and abs(left[0]) < 0.08), a.find_timeout, "hold")
            if r == "timeout":
                r, bad[0] = "ok", limits.outside() or f"the gate was not found well enough, or the height not reached ({left[0]:+.2f} m left): " + str(tracker.state())
            elif r == "ok" and bad[0] is None:
                r = "timeout"                      # ready: on to measuring the hover throttle
        if r == "timeout" and not (tracker and target) and not getattr(pilot, "guide", False):      # a guiding policy needs no hover throttle;
            r = wait(hold_bad, 1.0, "hold")    # on the way up to a gate it is known within 0.016 by the time it is there (14 flights, 2027-01-02)
        if duty:
            need = hover_duty(duty)
            print(f"motors in hover: {100 * need:.0f} % of their range", flush=True)
            sag = rest - sorted(volts[-50:])[len(volts[-50:]) // 2]
            print(f"battery: down {sag:.0f} mV from rest" + (": THE WEAK KIND. Mark it, and keep it for short tries" if sag > WEAK_BATTERY else ""), flush=True)
            if r == "timeout" and need > a.max_hover_duty:
                r, bad[0] = "ok", f"too little power: the motors need {100 * need:.0f} % just to hover"
        if r != "timeout":
            reason = bad[0] if r == "ok" else r
        else:
            hover = settled_hover_throttle(hold)
            steer[0] = False
            if tracker:
                s = tracker.state()
                print(f"GATE POLICY: at most {a.duration:g} s, hover throttle {hover:.3f}, from "
                      + ("nowhere" if s is None else f"{-s.p[0]:.2f} m in front, {s.p[1]:+.2f} m right, {-s.p[2]:+.2f} m above"), flush=True)
                phase = gate_phase(a, pilot, tracker, hover)
            else:
                print(f"POLICY: at most {a.duration:g} s or {a.max_distance:g} m, hover throttle {hover:.3f}", flush=True)
                phase = PolicyPhase(pilot, frames, hover, a.duration, a.max_distance, a.max_frame_age,
                                    speed_limit=a.speed_limit)
            why, n = run_phase(phase, link, log, guard, lambda: interrupts[0] > 0)
            if why.startswith("through the gate") and a.land_at and not getattr(pilot, "guide", False):
                down, _ = run_phase(land_phase(a, tracker, hover), link, log, guard, lambda: interrupts[0] > 0, name="land")
                print("in front of the gate:" if in_front(a) else "beside the gate:", down, flush=True)
                why = down if down == "ctrl-c" else f"{why}, {down}"
            if why.startswith("through the gate") and getattr(pilot, "guide", False):
                on, _ = run_phase(LeavePhase(pilot, tracker), link, log, guard, lambda: interrupts[0] > 0, name="leave")
                print("behind the gate:", on, flush=True)
                why = on if on == "ctrl-c" else f"{why}, {on}"
            lag = getattr(link, "cmd_lag", None)
            print("hover:", link.hover(), f"(sticks {1e3 * (lag or 0):.0f} ms old at the end; policy phase ended by: {why}; {n} steps, {phase.n_frames} frames)",
                  flush=True)
            reason = f"policy phase ended by: {why}"
            if why != "ctrl-c":
                # with a gate it lands where it is: nobody needs a hover, and it went up to the ceiling in one. But the vehicle takes
                # "hold here" 0.1 s after the hover order, and not at all once it lands: landing at once, it flew back to where it had
                # last held, by its own reckoning a metre off after three laps (the firmware in the simulator, 2026-12-28)
                wait(hold_bad if not tracker else (lambda t: False), 3.0 if not tracker else 0.3, "after")
    if reason != "emergency":
        interrupts[0] = 0                     # from here one Ctrl-C means EMERGENCY
        print("land:", link.land(), f"({reason})", flush=True)
        on_ground = lambda t: t.state_name == "IDLE_GROUND" and not t.armed  # noqa: E731
        if wait(on_ground, 15.0, "land", emergency_at=1) == "timeout":
            print("still not on the ground after 15 s: land again:", link.land())
            wait(on_ground, 15.0, "land", emergency_at=1)
    print("result:", reason)
    return 0


if __name__ == "__main__":
    sys.exit(main())
