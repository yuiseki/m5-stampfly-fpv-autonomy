"""The pieces of the real-vehicle policy runner (scripts/fly_policy.py) that need no vehicle: the frame intake and
the phase in which the policy has the sticks. Tested in tests/test_runner.py.

Frames come from host/tools/record.py --forward (one UDP datagram per complete XIAO frame: arrival wall time,
frame id, JPEG). The capture time the student needs is not in the datagram, so it is taken as the arrival time
minus `timing.camera_latency` (27 ms in configs/default.yaml). Frames that libjpeg only warns about are dropped
(jpeg_strict): OpenCV would return them half grey or as a mosaic of two frames.
"""
import socket
import struct
import sys
import threading
import time
from collections import deque
from pathlib import Path

import numpy as np

from . import jpeg_strict
from .deploy import height_stick, pitch_floor, policy_image
from .gate_filter import body_rot
from .landing import hold_sticks, stop_at

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "host"))
from xcam import forward  # noqa: E402


def tell_orders(tracker, now, out, guide):
    """What the vehicle is told, for the filter: with positions from a room map, that come late, it has to go by the orders until then. A
    policy that works the throttle (no guide) moves the vehicle up and down faster than they come: hence the lift. With one the filter is
    always told: untold it took the throttle's work for level flight, and on the firmware 6 of 10 single passes met the frame 0.1 to 0.2 m
    lower than it thought (docs/SIMULATION_PLAN.ja.md, W01). A guiding policy without a map: as on its real flights, nothing."""
    if tracker is None or guide and getattr(tracker, "room", None) is None and not getattr(tracker.filter, "careful", False):
        return
    lift = None if guide or not getattr(tracker, "hover", None) else out[0] / tracker.hover
    tracker.filter.order(now, np.radians(30.0) * out[1], np.radians(30.0) * out[2], 5.0 * out[3], lift=lift)


class ForwardedFrames:
    """Receive forwarded frames on a UDP port and keep the newest one (decoded, at the policy resolution).
    clock: "sender" takes the arrival time the recorder wrote into the datagram (recorder on this computer);
    "arrival" is for a recorder on another computer, whose clock differs by an unknown amount: the difference is
    taken from the fastest datagram of the last 10 s, so a frame held up on the way counts as old as it is. Only the
    fastest way itself (1 to 3 ms over a home network) is missed."""

    def __init__(self, bind, size, latency, clock="sender"):
        assert clock in ("sender", "arrival")
        if not jpeg_strict.available():          # here, not in the receiving thread, where it would only go quiet
            raise RuntimeError("libturbojpeg not found: install it (Debian: libturbojpeg0, macOS: brew install jpeg-turbo)")
        self.clock = clock
        self._trips = deque()       # (time here, time here - sender's time) of the last 10 s
        host, port = bind.rsplit(":", 1)
        self.size, self.latency = size, latency
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind((host, int(port)))
        self.sock.settimeout(0.2)
        self.port = self.sock.getsockname()[1]
        self.received = self.bad = 0
        self._new = None            # (t_capture, frame_id, policy image), not yet taken
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._th = threading.Thread(target=self._run, daemon=True, name="frames-rx")
        self._th.start()

    def _run(self):
        while not self._stop.is_set():
            try:
                b = self.sock.recv(65535)
                t_here = time.time()
            except socket.timeout:
                continue
            except OSError:
                return
            try:
                t_wall, fid, jpeg = forward.unpack(b)
                bgr = jpeg_strict.decode_bgr(jpeg)     # None on any libjpeg warning (truncated, spliced)
            except (ValueError, struct.error):   # not a forwarded frame; a missing libturbojpeg still raises
                bgr = None
            if bgr is None:
                self.bad += 1
                continue
            img = policy_image(bgr, self.size)
            with self._lock:
                self._new = (self._here(t_wall, t_here) - self.latency, fid, img)
                self.received += 1

    def _here(self, t_sent, t_here):
        """The recorder's arrival time on this computer's clock."""
        if self.clock == "sender":
            return t_sent
        self._trips.append((t_here, t_here - t_sent))
        while self._trips[0][0] < t_here - 10.0:
            self._trips.popleft()
        return t_sent + min(d for _, d in self._trips)

    def captured(self, t_sent):
        """When the picture with this time on it was taken, on this computer's clock."""
        return t_sent + (min((d for _, d in tuple(self._trips)), default=0.0) if self.clock == "arrival" else 0.0) - self.latency

    def take(self):
        """The newest frame that arrived since the last take(), as (t_capture, frame_id, image), or None."""
        with self._lock:
            f, self._new = self._new, None
        return f

    def close(self):
        self._stop.set()
        self._th.join(1)
        self.sock.close()


class PolicyPhase:
    """The policy has the sticks. step() once per 20 ms returns ("sticks", (thr, roll, pitch, yaw), info) or
    ("end", reason, info); after "end" the caller sends HOVER (position hold).

    It ends when
      - `duration` seconds have passed,
      - the vehicle's own position estimate has moved `max_distance` from where the phase began,
      - the newest frame is older than `max_frame_age` (the camera stream stalled),
      - the vehicle refuses stick mode (its height or speed limit) or is not FLYING.
    With `send=False` (shadow mode) the same runs but the caller sends nothing, so the vehicle state is not
    checked and nothing ends the phase but the duration.
    """

    def __init__(self, pilot, frames, hover_thr, duration, max_distance, max_frame_age=0.15, send=True,
                 speed_limit=None):
        self.pilot, self.frames = pilot, frames
        self.duration, self.max_distance, self.max_frame_age, self.send = duration, max_distance, max_frame_age, send
        self.speed_limit = speed_limit          # (soft, hard, brake) for deploy.pitch_floor, or None
        pilot.reset(hover_thr)
        self.t0 = self.p0 = None
        self.frame_id = -1
        self.n_frames = 0

    def step(self, now, telem):
        f = self.frames.take()
        if f is not None and self.pilot.on_frame(f[2], f[0]):
            self.frame_id = f[1]
            self.n_frames += 1
        age = float(now - self.pilot.capture[0]) if self.pilot.have else float("inf")
        info = dict(frame_id=self.frame_id, frame_age=age)
        if not self.pilot.have:
            return "end", "no camera frame", info
        if self.t0 is None:
            self.t0, self.p0 = now, (telem.pos[0], telem.pos[1])
        info["moved"] = moved = float(np.hypot(telem.pos[0] - self.p0[0], telem.pos[1] - self.p0[1]))
        if now - self.t0 >= self.duration:
            return "end", "duration", info
        if age > self.max_frame_age:
            return "end", f"camera frame {age * 1000:.0f} ms old", info
        if self.send:
            if telem.state_name != "FLYING":
                return "end", f"left FLYING ({telem.state_name})", info
            if telem.stick_inhibit:
                return "end", "stick mode ended by the vehicle (height or speed limit)", info
            if moved >= self.max_distance:
                return "end", f"moved {moved:.2f} m", info
        floor = None
        if self.speed_limit is not None:
            floor = pitch_floor(float(np.hypot(telem.vel[0], telem.vel[1])), *self.speed_limit)
        return "sticks", tuple(float(x) for x in self.pilot.act(now, pitch_floor=floor)), info


WAIT_FRONT, WAIT_MOST = 0.35, 3.0     # [m] a wait in front of the gate is no nearer than this; [s] and no longer


class GatePhase:
    """A state policy has the sticks, flying on the tracker's position (gate_tracker.py). The same protocol as
    PolicyPhase. It ends, and the vehicle's position hold takes over,
      - `hand_over` m behind the gate: "through the gate" (by the estimate; the recording decides whether it is true),
      - in front of the gate when it is about to meet the frame: the estimate is closer than `clearance` to the edge of
        the opening within the last 0.25 m,
      - when no corner has corrected the position for `max_blind` s, or the tracker lost the gate. The frame leaves the
        picture about 0.35 m before the gate: from there on `max_blind_pass` s, enough to come out behind it slowly,
      - after `duration` s, or when the vehicle leaves FLYING or refuses sticks.
    laps > 1: a policy trained to loop through one gate (setups/loop_one_gate.yaml) flies on until that many passes. On
    the way back the camera sees no gate, so after the first pass up to `max_blind_loop` s without a corner are allowed.
    """

    def __init__(self, pilot, tracker, hover_thr, duration, half, hand_over=0.3, clearance=0.05, max_blind=1.2, send=True, max_blind_pass=2.0,
                 laps=1, max_blind_loop=5.0, no_brake=0.35, no_brake_below=1.1, back_lift=0.0,
                 lane=(-0.35, 0.30), edge_until=None, fastest=None, beside=None, seen=False, wait=None):
        self.fastest = fastest                # [m/s] towards the gate, or None: as fast as the policy likes
        # with a stand whose edge the range sensor sees: not through before that edge, or before the estimate is `edge_until` [m] behind the
        # gate. 0.27 m ahead of itself it took itself for through 0.2 m in front of the gate, and turned into the post
        self.edge_until = edge_until
        self.laps, self.passes, self.in_front, self.max_blind_loop = laps, 0, False, max_blind_loop
        self.pilot, self.tracker, self.duration, self.half = pilot, tracker, duration, half
        self.hand_over, self.clearance, self.max_blind, self.send = hand_over, clearance, max_blind, send
        self.seen, self.sees, self.saw = seen, 0, None       # ... or until it is in front of the gate again and sees it: so many pictures, the last taken then
        # [s] no picture for so long, the last ones with the gate in view and room to stop in front of it: it stops and waits for the next
        self.wait, self.waiting, self.waits = wait, None, 0                   # waiting: where (u, v)
        self.beside = beside                  # [m] after the last lap the policy flies its turn on until it is so far beside the gate's middle
        self.max_blind_pass = max_blind_pass
        # from this far in front of the gate on the policy cannot brake, unless it is faster than no_brake_below [m/s]
        self.no_brake, self.no_brake_below = no_brake, no_brake_below
        # on a lap, from lane[0] to lane[1] [m] behind the gate the roll keeps it in the opening's middle, not the policy: a policy that
        # is off to the side as soon as it is through began that 10 to 15 cm too early, by an estimate that much ahead of the
        # vehicle, and caught the right post (2026-12-28). None: leave it to the policy
        self.lane = lane if laps > 1 else None
        self.t_opening = None                 # since when it has been there in this pass
        self.back_lift = back_lift            # [m] a loop's way back is this much higher (over a bed beside the gate)
        pilot.reset(hover_thr)
        self.t0 = None
        self.n0 = tracker.n

    @property
    def n_frames(self):
        return self.tracker.n - self.n0

    def step(self, now, telem):
        s = self.tracker.state(now)
        if self.t0 is None:
            self.t0 = now
        if s is None:
            return "end", "lost the gate", {}
        # the policy flies now, at the gate: a filter in doubt goes on from what it has rather than know nothing for seconds. Three of
        # the eleven real flights of 2026-12-28, replayed with every picture, gave up 0.6 to 1.0 s into the first approach
        self.tracker.filter.go_on = True
        info = dict(frame_id=self.tracker.n, frame_age=s.age, est=s, used=self.tracker.filter.used)
        if self.laps > 1:
            # through it from well in front: on the way back beside it, a correction of 3 cm to the estimate is no crossing
            self.in_front = self.in_front or s.p[0] < (-0.15 if self.passes else 0.0)
            crossed = self.in_front and s.p[0] >= 0
            if crossed:
                self.in_front = False
            pair = bool(getattr(self.tracker.filter, "pair", None))
            if crossed and np.abs(s.p[1:3]).max() >= (2 * self.half if pair else self.half):
                return "end", f"past the gate, {100 * np.abs(s.p[1:3]).max():.0f} cm off its centre", info
            self.passes += crossed
            if crossed and pair:             # from here on everything is as seen from the other gate
                self.tracker.next_gate()
                self.pilot.gate_z = -self.tracker.filter.hgate
                s = info["est"] = self.tracker.state(now)
            if self.passes:              # in front of the gate again it can do better than land: it knows roughly where it is
                self.tracker.filter.go_on = True
        edge = self.edge_until is None or s.p[0] >= self.edge_until or getattr(self.tracker.filter, "edges", None) is None or self.tracker.filter.edge_t >= self.t0
        if self.seen and self.passes >= self.laps:
            # two pictures with the gate's corners, however late they come: "younger than 0.12 s" was never true with the gate in full
            # view and pictures 0.12 s under way. Not seen, it goes round once more; then down it goes by its reckoning
            front, taken = s.p[0] < -0.45, now - s.age
            if not front:
                self.sees, self.saw = 0, None
            elif s.age < 0.4 and (self.saw is None or taken > self.saw + 0.01):
                self.sees, self.saw = self.sees + 1, taken
            out = front and (self.sees >= 2 or self.passes > self.laps)
        elif self.beside is not None and self.passes >= self.laps:
            out = abs(s.p[1]) > self.beside or s.p[0] < -0.3          # (or already in front of it again)
        else:
            out = s.p[0] >= self.hand_over and edge and (self.laps == 1 or self.passes >= self.laps)
        if out:
            return "end", "through the gate" + (f" {self.passes} times" if self.laps > 1 else ""), info
        if now - self.t0 >= self.duration:
            return "end", "duration", info
        loop = max(self.max_blind_loop, 8.0) if getattr(self.tracker.filter, "careful", False) else self.max_blind_loop     # (it reckons well)
        blind = loop if self.passes else self.max_blind_pass if s.p[0] > -0.4 else self.max_blind
        self._wait_for_pictures(now, s)
        if self.waiting is not None:
            if now - self.tracker.filter.t > WAIT_MOST:
                return "end", f"no picture for {now - self.tracker.filter.t:.1f} s", info
        elif s.age > blind:
            return "end", f"no corner for {s.age:.1f} s", info
        if self.edge_until is not None and s.p[0] < -0.5 and getattr(telem, "late", 0.0) > 2 * BackPhase.LATE:
            return "end", f"the telemetry is {1e3 * telem.late:.0f} ms late", info       # still far enough in front to wait
        off = float(np.abs(s.p[1:3]).max())
        coming = self.laps == 1 or (s.v[0] > 0 and off < 0.5)                      # not on the way back beside the gate
        # round a pair it flies on: it was in the opening nearly every time, its estimate was not, and to land there is to come down on
        # the gate's stand (simulated flights, 2027-01-02)
        pair = self.laps > 1 and getattr(self.tracker.filter, "pair", None)
        if -0.25 < s.p[0] < 0.0 and off > self.half - self.clearance and coming and not pair:
            return "end", f"{100 * off:.0f} cm off the centre at the gate", info
        if self.send:
            if telem.state_name != "FLYING":
                return "end", f"left FLYING ({telem.state_name})", info
            if telem.stick_inhibit:
                return "end", "stick mode ended by the vehicle (height or speed limit)", info
        att, gyro = telem.att, telem.gyro
        if getattr(telem, "late", 0.0) > 0.05:                   # its attitude of then is no use to the policy
            att, gyro = self.tracker.filter.attitude(now), (0.0, 0.0, 0.0)
        R = body_rot(att[0], att[1], s.yaw)
        if self.back_lift:
            back = self.passes and self.passes < self.laps and (s.p[0] > 0.3 or abs(s.p[1]) > 0.35)
            self.pilot.lift = self.back_lift if back else 0.0
        self.pilot.blind = max(float(s.age), 0.0)
        if self.waiting is not None:
            sticks = hold_sticks(s, self.waiting, self.pilot.hover)
            own = np.array(sticks) * ([1.0, -1.0, 1.0, -1.0] if self.pilot.mirror else 1.0)            # as the policy, mirrored or not, remembers it
            self.pilot.act_hist = np.concatenate([own[None], self.pilot.act_hist[:-1]])
            return "sticks", tuple(float(x) for x in sticks), info
        sticks = list(self.pilot.act(s.p, s.v, R, gyro))
        # in a loop only in the opening itself: behind it the way back begins with a brake, and without one it drifted off for good
        opening = self.laps == 1 or (s.p[0] < 0.25 and coming)
        there = self.no_brake is not None and opening and s.p[0] > -self.no_brake
        self.t_opening = None if not there else now if self.t_opening is None else self.t_opening
        # on a lap for as long as the opening takes at 0.6 m/s and no longer: with an estimate that stood still in it, the vehicle was
        # kept from braking for a second and flew on into what hung behind the gate (2026-12-28)
        in_time = self.laps == 1 or (there and now - self.t_opening < (self.no_brake + 0.25) / 0.6)
        if there and in_time and sticks[2] > 0.0 and s.v[0] < self.no_brake_below:
            sticks[2] = 0.0                      # no nose up in the opening: it stopped 18 cm behind the gate and drifted back
            self.pilot.act_hist[0][2] = 0.0      # what was sent, not what the policy asked for
        if self.fastest is not None and s.v[0] > self.fastest and -1.0 < s.p[0] < 0.3:
            # no faster through the gate than the half circle behind it can take: at 1.26 m/s it went 0.7 m deep, into a chair
            sticks[2] = max(sticks[2], float(np.clip(3.0 * (s.v[0] - self.fastest), 0.0, 0.6)))
            if hasattr(self.pilot, "act_hist"):
                self.pilot.act_hist[0][2] = sticks[2]
        if self.lane is not None and self.lane[0] < s.p[0] < self.lane[1] and s.v[0] > 0 and off < 0.35:
            sticks[1] = lane_roll(s.p[1], s.v[1])
            if hasattr(self.pilot, "act_hist"):
                self.pilot.act_hist[0][1] = -sticks[1] if getattr(self.pilot, "mirror", False) else sticks[1]
        return "sticks", tuple(float(x) for x in sticks), info


    def _wait_for_pictures(self, now, s):
        """Flown on blind, 1.3 s before and in the gate put it 9 cm to the side (simulated flights with the delays of real pictures)."""
        if self.wait is None:
            return
        gap = now - self.tracker.filter.t                          # since the last picture was taken, whatever it showed
        if self.waiting is not None:
            if gap < self.wait:
                self.waiting = None
        elif gap >= self.wait and s.age - gap < 0.1 and s.p[0] > -1.6 and abs(s.p[1]) < 1.0:
            place = stop_at(s.p[:2], s.v[:2])
            if place[0] < -WAIT_FRONT:
                self.waiting, self.waits = place, self.waits + 1


def lane_roll(v, vv, kp=7.0, kd=5.0, max_tilt=0.30):
    """The roll stick that brings a vehicle v [m] right of the gate's middle, moving right at vv [m/s], back to it."""
    return float(np.clip(np.arctan2(-kp * v - kd * vv, 9.81), -max_tilt, max_tilt) / np.radians(30.0))


class LeavePhase:
    """From the gate to a place well behind it, after a guiding policy came through: on along the gate's normal at `speed` for
    `distance` on the vehicle's own position estimate, then to a stop. Handing over to position hold at once stopped the
    vehicle 18 cm behind the gate, where its hold drew it back into the frame (2026-12-27): the filter, blind since 0.35 m
    before the gate, thought it 20 cm farther than it was. The vehicle's own estimate reads distances short (0.6 to 1.1 of the
    real ones), so what it has measured has really been flown. The height is held on the filter's as before.
    The same protocol as GatePhase; "end" with "clear of the gate" when it has stopped (stop=False: when it is there), or after `timeout`."""

    def __init__(self, pilot, tracker, speed=0.5, distance=0.35, kv=5.0, max_tilt=0.35, timeout=3.0, height_gains=(5.0, 0.5), stop=True):
        self.pilot, self.tracker, self.speed, self.distance, self.stop = pilot, tracker, speed, distance, stop
        self.kv, self.max_tilt, self.timeout, self.height_gains = kv, max_tilt, timeout, height_gains
        self.send, self.t0, self.n0, self.stopping, self.psi = True, None, tracker.n, None, 0.0

    @property
    def n_frames(self):
        return self.tracker.n - self.n0

    def step(self, now, telem):
        s = self.tracker.state(now)
        if self.t0 is None:
            self.t0, self.p0 = now, (telem.pos[0], telem.pos[1])
            self.psi = (s.yaw if s is not None else 0.0) - telem.att[2]            # take-off frame -> gate frame
        c, d = np.cos(self.psi), np.sin(self.psi)
        dx, dy = telem.pos[0] - self.p0[0], telem.pos[1] - self.p0[1]
        flown, v = c * dx - d * dy, np.array([c * telem.vel[0] - d * telem.vel[1], d * telem.vel[0] + c * telem.vel[1]])
        info = dict(frame_id=-1, frame_age=float("nan"), moved=float(flown))
        if telem.state_name != "FLYING":
            return "end", f"left FLYING ({telem.state_name})", info
        if telem.stick_inhibit:
            return "end", "guidance ended by the vehicle (height or speed limit)", info
        if self.stopping is None and flown >= self.distance:
            self.stopping = now
        if self.stopping is not None and (not self.stop or np.hypot(*v) < 0.15 or now - self.stopping > 1.2):
            return "end", f"clear of the gate, {100 * flown:.0f} cm on by its own estimate", info
        if now - self.t0 >= self.timeout:
            return "end", f"still leaving the gate, {100 * flown:.0f} cm on", info
        a = self.kv * (np.array([0.0 if self.stopping is not None else self.speed, 0.0]) - v)      # gate frame [m/s2]
        yaw = telem.att[2] + self.psi
        fwd, right = np.cos(yaw) * a[0] + np.sin(yaw) * a[1], -np.sin(yaw) * a[0] + np.cos(yaw) * a[1]
        tilt = [float(np.clip(np.arctan2(x, 9.81), -self.max_tilt, self.max_tilt) / np.radians(30.0)) for x in (right, -fwd)]
        up = height_stick(s.p[2], s.v[2], *self.height_gains) if s is not None else 0.5
        return "sticks", (up, tilt[0], tilt[1], 0.0), info


class BackPhase:
    """From behind the gate round its side to a place in front of it, by a formula on the filter's position: no policy. The way keeps
    `beside` m from the gate's middle and passes corners at `behind` and `front` m from its plane. It turns
    by `glance` [rad] towards the gate's side while it goes round, so that the corners are back in view as soon as it is in front of the plane;
    until it has seen them it does not come in from the side, for by then its position may be half a metre wrong. The same protocol as GatePhase; "end" with
    "in front again" when it is on the gate's axis, heading along it, slow, and sure of its position."""

    SEEN = 0.3                    # [s] corners used no longer ago than this: the position is a measured one
    IN = 0.6                      # [m/s] at most, onto the gate's axis: with 1 m/s it went 14 cm past it, to where the curtain hangs
    # Near its resting point no faster than NEAR [1/s] times what is left, and HOLD [1/s] against a velocity that is not the one wanted.
    # Flights 13 and 14 hung in front of the gate for 12 and 10 s, swinging 0.14 m to either side every 1.4 s and never still: the
    # square root above asks 0.35 m/s at 0.1 m, and with 4 /s that is more than a vehicle answering 0.2 s late can follow.
    NEAR, HOLD = 1.2, 3.5
    # Handed over within OFF [m] of its resting point and slower than SLOW [m/s]; after WAIT s there, by 2 s later, within the second
    # values. In front of the gate it is hardly ever that still (14 % of the time on the firmware in the simulator, 4 to 7 % in flights
    # 13 and 14, which waited 10 s and more and drifted to the curtain). Looser from the start it waits 1.7 s instead of 2.9 s (median),
    # but comes out of the gate less straight: 40 of 60 came home instead of 47.
    OFF, SLOW, WAIT = (0.08, 0.15), (0.25, 0.35), 2.0
    ASIDE = 0.15                  # [m] it comes to rest this far to the side it came from: 0.28 m from what hangs on the other
    ACROSS = (6.0, 4.0)           # [1/s2], [1/s] back to the line beside the gate, and against moving across it
    LATE = 0.08                   # [s] it does not begin a pass while the telemetry comes later than this
    BLIND = 0.35                  # [m] farther to the front than `front` at most, looking for the gate

    def __init__(self, pilot, tracker, side=1, behind=0.50, beside=0.90, front=1.05, speed=0.8, timeout=14.0, height_gains=(5.0, 0.5), glance=0.7):
        self.pilot, self.tracker, self.speed, self.timeout, self.height_gains, self.glance = pilot, tracker, speed, timeout, height_gains, glance
        # the last one a little to the side it came from: it swings past by 0.1 to 0.15 m, and on the other side a curtain hangs 0.2 m away
        self.way = [np.array(p) for p in ((behind, 0.0), (behind, side * beside), (-front, side * beside), (-front, side * self.ASIDE))]
        self.send, self.t0, self.n0, self.sure, self.at = True, None, tracker.n, None, 0
        self.trim = 0.0               # [rad/s]
        self.push = np.zeros(2)       # [m/s2] what it takes to stay in place
        self.there = None             # since when it has been on the last stretch, in front of the gate

    @property
    def n_frames(self):
        return self.tracker.n - self.n0

    def step(self, now, telem):
        s = self.tracker.state(now)
        self.t0 = now if self.t0 is None else self.t0
        if s is None:
            return "end", "lost the gate on the way back", {}
        info = dict(frame_id=self.tracker.n, frame_age=s.age, est=s, used=self.tracker.filter.used)
        if telem.state_name != "FLYING":
            return "end", f"left FLYING ({telem.state_name})", info
        if telem.stick_inhibit:
            return "end", "guidance ended by the vehicle (height or speed limit)", info
        if now - self.t0 >= self.timeout:
            return "end", "did not find the gate again", info
        p, v = np.asarray(s.p[:2], float), np.asarray(s.v[:2], float)
        # on to the next corner when near this one, or past it: behind the gate and then beside it by enough, whatever the other axis says
        a, seen = self.at, s.age < self.SEEN
        if (a == 0 and p[0] > self.way[0][0] - 0.12 or a == 1 and abs(p[1]) > abs(self.way[1][1]) - 0.15
                or a == 2 and seen and p[0] < self.way[2][0] + 0.25):
            self.at = a = a + 1
        self.there = (now if self.there is None else self.there) if a == 3 else None
        long = 0.0 if self.there is None else float(np.clip((now - self.there - self.WAIT) / 2.0, 0.0, 1.0))
        off, slow = (lo + long * (hi - lo) for lo, hi in (self.OFF, self.SLOW))
        # on the axis to 0.10 m and slow: from 0.15 m beside it and 0.35 m/s the third pass in a row touched a post
        ready = a == 3 and gate_ready(s, 0.0) and abs(p[1] - self.way[3][1]) < off and p[0] < -0.7 and np.hypot(*v) < slow and abs(s.yaw) < 0.2
        # and at the gate's height: from 0.2 m below it the upper corners are out of the picture, and what is left decides little
        ready = ready and getattr(telem, "late", 0.0) < self.LATE and abs(s.p[2]) < 0.10
        self.sure = (now if self.sure is None else self.sure) if ready else None
        if ready and now - self.sure > 0.15:
            return "end", "in front again", info
        to = self.way[a] - (np.array([self.BLIND, 0.0]) if a == 2 and not seen else 0.0)
        want = 1.8 * (to - p)
        want *= min(1.0, self.speed / max(np.hypot(*want), 1e-6))
        if a == 3:
            # onto the axis no faster than it can stop from, 0.25 s late: coming in at 0.7 m/s it swung 0.18 m past, where a curtain hangs.
            # (The last 0.4 m as a damped spring instead: 8 of 60 into the curtain, the firmware in the simulator.)
            far = float(np.hypot(*(to - p)))
            want = (to - p) / max(far, 1e-6) * min(self.IN, np.sqrt(2 * 0.6 * max(far - 0.25 * float(np.hypot(*v)), 0.0)), self.NEAR * far)
        if a == 3 and np.hypot(*(to - p)) < 0.3:                 # a vehicle that hangs to one side (its balance, a draught) gets there too
            self.push = np.clip(self.push + 0.02 * 3.0 * (to - p), -1.0, 1.0)
        # (Leaning against whatever the velocity does not do that it was told to, an integral of it: 1 of 60 came home; it swings.)
        acc = (self.HOLD if a == 3 else 4.0) * (want - v) + self.push
        if a == 2:
            # beside the gate it keeps to its line, not to a point a metre away: between the gate's post and a bed there is 0.3 m to
            # either side, and aiming at the far end let it wander by 0.16 m (sd, the firmware in the simulator)
            acc[1] = self.ACROSS[0] * (self.way[2][1] - p[1]) - self.ACROSS[1] * v[1]
        fwd, right = np.cos(s.yaw) * acc[0] + np.sin(s.yaw) * acc[1], -np.sin(s.yaw) * acc[0] + np.cos(s.yaw) * acc[1]
        tilt = [float(np.clip(np.arctan2(x, 9.81), -0.30, 0.30) / np.radians(30.0)) for x in (right, -fwd)]
        glance = -self.glance * np.sign(self.way[1][1])
        look = 0.0 if a == 0 else float(np.arctan2(-p[1], -p[0])) if a == 3 or seen and p[0] < -0.25 else glance
        off = float(np.arctan2(np.sin(look - s.yaw), np.cos(look - s.yaw)))
        if a == 3 and abs(off) < 0.4:                            # what its yaw loop leaves standing, or it never gets straight
            self.trim = float(np.clip(self.trim + 0.02 * 2.0 * off, -0.5, 0.5))
        turn = float(np.clip(2.5 * off + self.trim, -1.5, 1.5)) / 5.0
        return "sticks", (climb(s, self.tracker, self.height_gains), *tilt, turn), info


class TurnPhase:
    """Half a circle behind the gate, without stopping: out of the opening it goes round to `side` and comes back beside the gate, 2 `radius` from
    its middle. Stopping there and moving aside needs the position to 0.2 m, between the post and what stands behind the gate, and the
    filter was 0.3 m off (flight 8 of 2026-12-28).

    It steers by its velocity: it is pushed across the way it flies, v^2 / radius, and along it only to get down to `speed`; and by the
    circle that begins where it is, a little, since its velocity reads 20 % low in a turn and the circle came out that much wider. The
    first version aimed at a direction that turned by the clock. The vehicle follows its orders 0.1 to 0.15 s late, so it was behind that
    direction all the way round and was pushed after it: on the real firmware in the simulator it went into the half circle at 0.9 m/s and
    came out at 1.6, twice as wide, as the three real flights with it had come out over the bed. `lead` [s]: the push is aimed where
    the velocity will point when the vehicle obeys (there: 0.20 to 0.28 s were good, 0.12 too little, 0.36 cut the corner into the post).
    The same protocol as GatePhase; "end" with "half way round" once it flies back."""

    def __init__(self, pilot, tracker, side=1, radius=0.35, speed=0.8, timeout=4.0, height_gains=(5.0, 0.5), glance=0.7, kv=4.0, max_tilt=0.42,
                 lead=0.25, kp=8.0, kd=4.0, on=0.05):
        self.pilot, self.tracker, self.side, self.radius, self.speed, self.timeout = pilot, tracker, side, radius, speed, timeout
        self.height_gains, self.glance, self.kv, self.max_tilt, self.lead = height_gains, glance, kv, max_tilt, lead
        self.send, self.t0, self.n0, self.turned, self.way, self.centre, self.kp, self.kd = True, None, tracker.n, 0.0, None, None, kp, kd
        self.rate, self.on = 0.0, on

    @property
    def n_frames(self):
        return self.tracker.n - self.n0

    def step(self, now, telem):
        s = self.tracker.state(now)
        if s is None:
            return "end", "lost the gate in the turn", {}
        info = dict(frame_id=self.tracker.n, frame_age=s.age, est=s, used=self.tracker.filter.used)
        if telem.state_name != "FLYING":
            return "end", f"left FLYING ({telem.state_name})", info
        if telem.stick_inhibit:
            return "end", "guidance ended by the vehicle (height or speed limit)", info
        v = np.asarray(s.v[:2], float)
        fast = float(np.hypot(*v))
        way = float(np.arctan2(v[1], v[0])) if fast > 0.25 else 0.0 if self.way is None else self.way
        if self.t0 is None:
            self.t0 = self.last = now
            self.way = way
            # the circle begins `on` m farther on: straight out of the gate first, clear of the post it turns round
            self.centre = (np.asarray(s.p[:2], float) + self.on * np.array([np.cos(way), np.sin(way)])
                           + self.side * self.radius * np.array([-np.sin(way), np.cos(way)]))
        dt, self.last = min(now - self.last, 0.1), now
        by = self.side * float(np.arctan2(np.sin(way - self.way), np.cos(way - self.way)))
        self.turned += by                                                            # what it has really turned
        self.rate += min(1.0, dt / 0.1) * (by / max(dt, 1e-3) - self.rate)            # [rad/s], and how fast it is turning
        self.way = way
        if self.turned >= np.pi - 0.2 or now - self.t0 >= self.timeout:
            return "end", "half way round" if self.turned >= np.pi - 0.2 else "still turning", info
        fast = float(np.clip(fast, 0.4, 1.5))
        # where it will be heading when this order works. By the turning it has got into: at the beginning it is not turning yet, and a
        # push aimed ahead braked it and slid it sideways into the post (the firmware in the simulator)
        ahead = way + self.side * float(np.clip(self.lead * self.rate, 0.0, 0.9))
        along = np.array([np.cos(ahead), np.sin(ahead)])
        across = self.side * np.array([-along[1], along[0]])
        out = np.asarray(s.p[:2], float) - self.centre                               # from the circle's middle
        far = float(np.hypot(*out))
        push = fast ** 2 / self.radius + self.kp * (far - self.radius) + self.kd * float(out @ v) / max(far, 1e-3)
        acc = across * max(push, 0.0) + along * self.kv * min(self.speed - fast, 0.0)      # slower if need be, never faster: it gets deeper
        fwd, right = np.cos(s.yaw) * acc[0] + np.sin(s.yaw) * acc[1], -np.sin(s.yaw) * acc[0] + np.cos(s.yaw) * acc[1]
        size, most = np.hypot(fwd, right), 9.81 * np.tan(self.max_tilt)
        fwd, right = (fwd, right) if size <= most else (fwd * most / size, right * most / size)
        tilt = [float(np.arctan2(x, 9.81) / np.radians(30.0)) for x in (right, -fwd)]
        look = -self.glance * self.side * min(self.turned / 1.5, 1.0)
        turn = float(np.clip(2.5 * np.arctan2(np.sin(look - s.yaw), np.cos(look - s.yaw)), -1.5, 1.5)) / 5.0
        return "sticks", (climb(s, self.tracker, self.height_gains), *tilt, turn), info


class DescendPhase:
    """Down to just above the floor, in place: the last thing after the laps. The vehicle's own landing holds no place. It keeps level and
    sinks, and with a tilt of a degree it does not know of it lands most of a metre from where it began to (the firmware in the simulator,
    2026-12-28: on a treadmill, a bed, in a curtain). So the ground holds it over `home` (u, v) down to `low` m by the range sensor, and
    only the rest is the vehicle's. The same protocol as GatePhase; "end" with "down at home"."""

    def __init__(self, pilot, tracker, home, rate=0.35, low=0.18, timeout=6.0, push=(0.0, 0.0)):
        self.pilot, self.tracker, self.home, self.rate, self.low, self.timeout = pilot, tracker, np.asarray(home, float), rate, low, timeout
        self.push = np.asarray(push, float)                      # [m/s2] what it took to stay in place before
        self.send, self.t0, self.n0, self.there = True, None, tracker.n, 0

    @property
    def n_frames(self):
        return self.tracker.n - self.n0

    def step(self, now, telem):
        s = self.tracker.state(now)
        self.t0 = now if self.t0 is None else self.t0
        if s is None:
            return "end", "lost the gate on the way down", {}
        info = dict(frame_id=self.tracker.n, frame_age=s.age, est=s, used=self.tracker.filter.used)
        if telem.state_name != "FLYING":
            return "end", f"left FLYING ({telem.state_name})", info
        if telem.stick_inhibit:
            return "end", "guidance ended by the vehicle (height or speed limit)", info
        self.there = self.there + 1 if 0 < telem.tof_bottom_mm < 1000 * self.low else 0
        if self.there >= 2 or now - self.t0 >= self.timeout:
            return "end", "down at home" if self.there >= 2 else "still on the way down", info
        p, v = np.asarray(s.p[:2], float), np.asarray(s.v[:2], float)
        want = 1.5 * (self.home - p)
        want *= min(1.0, 0.4 / max(np.hypot(*want), 1e-6))
        acc = 4.0 * (want - v) + self.push
        fwd, right = np.cos(s.yaw) * acc[0] + np.sin(s.yaw) * acc[1], -np.sin(s.yaw) * acc[0] + np.cos(s.yaw) * acc[1]
        tilt = [float(np.clip(np.arctan2(x, 9.81), -0.2, 0.2) / np.radians(30.0)) for x in (right, -fwd)]
        turn = float(np.clip(2.5 * -s.yaw, -1.0, 1.0)) / 5.0
        return "sticks", (0.5 - self.rate, *tilt, turn), info          # the first stick is a climb rate: deploy.climb_rate()


class RoundPhase:
    """`laps` passes with a policy that was trained for one: it flies through (GatePhase), LeavePhase takes the vehicle clear of the gate
    and BackPhase round to the front, where the policy takes over again. A pass that the policy's phase breaks off in front of the gate
    is tried again from there, `retries` times in all. `leave` [m]: so far on behind the gate before it brakes and turns. The same protocol as GatePhase, one phase for the flight tool."""
    AGAIN = ("off the centre at the gate", "no corner for")

    def __init__(self, pilot, tracker, hover_thr, duration, half, hand_over=0.1, laps=3, side=1, retries=2, pass_time=8.0, back=None, leave=0.12, turn=None):
        self.pilot, self.tracker, self.hover, self.duration, self.half = pilot, tracker, hover_thr, duration, half
        self.hand_over, self.laps, self.side, self.retries, self.pass_time, self.back = hand_over, laps, side, retries, pass_time, back or {}
        self.passes, self.send, self.t0, self.n0, self.leave = 0, True, None, tracker.n, leave
        self.turn = turn                                         # (radius [m], speed [m/s]) of TurnPhase, or None: stop and go aside
        self.part = self._gate()

    def _gate(self):
        return GatePhase(self.pilot, self.tracker, self.hover, self.pass_time, self.half, self.hand_over, edge_until=0.45 if self.turn else None,
                         fastest=0.9 if self.turn else None)

    @property
    def n_frames(self):
        return self.tracker.n - self.n0

    def step(self, now, telem):
        self.t0 = now if self.t0 is None else self.t0
        for _ in range(4):                                       # a part that ends hands over within the same step
            kind, out, info = self.part.step(now, telem)
            if now - self.t0 >= self.duration:
                return "end", "duration", info
            if kind != "end":
                if kind == "sticks" and hasattr(self.tracker.filter, "order"):
                    self.tracker.filter.order(now, np.radians(30.0) * out[1], np.radians(30.0) * out[2], 5.0 * out[3])
                return kind, out, info
            if isinstance(self.part, GatePhase):
                if out.startswith("through the gate"):
                    self.passes += 1
                    self.tracker.filter.go_on = True
                    if self.passes >= self.laps and not self.turn:
                        return "end", f"through the gate {self.passes} times", info
                    self.part = TurnPhase(self.pilot, self.tracker, self.side, *self.turn) if self.turn else LeavePhase(self.pilot, self.tracker, distance=self.leave, stop=False)       # no stop: every second out of view costs position
                elif "late" in out or self.retries > 0 and any(w in out for w in self.AGAIN):
                    self.retries -= "late" not in out
                    self.part = BackPhase(self.pilot, self.tracker, self.side, **self.back)
                    self.part.at = 3
                else:
                    return "end", f"{out} (after {self.passes} passes)", info
            elif isinstance(self.part, (LeavePhase, TurnPhase)):
                if out.startswith(("left FLYING", "lost")) or "guidance ended" in out:
                    return "end", out, info
                self.part = BackPhase(self.pilot, self.tracker, self.side, **self.back)
                self.part.at = 2 if self.turn else 0
            elif isinstance(self.part, DescendPhase) or self.passes >= self.laps and out != "in front again":
                return "end", f"{self.passes} laps, {out}", info
            elif self.passes >= self.laps:                       # home, to land where it took off: behind the gate it held its place over a chair,
                self.part = DescendPhase(self.pilot, self.tracker, self.part.way[3], push=self.part.push)     # rose by half a metre on false ranges
            elif out == "in front again":
                self.part = self._gate()
            else:
                return "end", f"{out} (after {self.passes} passes)", info
        return "end", "no part of the round would fly", info


class Keep:
    """Out of the free space round the gate? Not for one estimate: the first corners after a long spell without any throw it by up to
    half a metre for a moment (32 of 120 simulated flights of three laps, all of them well inside). Farther out than `far`, at once."""

    def __init__(self, front, back, left, right, lasting=0.4, far=0.6):
        self.keep, self.lasting, self.far, self.since = (front, back, left, right), lasting, far, None

    def over(self, u, v):
        """[m] how far outside, below zero: inside."""
        return max(d - k for d, k in zip((-u, u, -v, v), self.keep))

    def __call__(self, now, u, v):
        over = self.over(u, v)
        if over <= 0:
            self.since = None
            return None
        self.since = now if self.since is None else self.since
        if over > self.far or now - self.since >= self.lasting:
            return f"out of the free space: {u:+.2f} m behind, {v:+.2f} m right of the gate"
        return None


class Limits:
    """When the flight tool hands back and lands: out of the free space, too high, or too low. The closed loop flies with the same.
    Too low by the range sensor alone is not enough at once: just behind the gate it read 3 to 6 cm for 0.3 s with the vehicle 0.8 m up,
    and one such reading landed a flight that had just passed cleanly (2026-12-28 17:21). The vehicle's own height, which follows the ranges
    unless they jump by more than 0.7 m, has to be low as well; or the ranges stay low for `lasting` s, zeros (no range) in between or not.
    And when the vehicle does not know its height: no believable range for `lost` s, or one that is `above` m more than its own height for
    0.3 s. No floor lies lower than the one it started from, so it is higher than it thinks. Holding such a height it went up to the ceiling
    in 2.4 s after its first three laps (2026-12-28 21:50). Not so while a careful filter, whose height the policy flies by, has it right: the
    vehicle's own height then holds nothing."""

    def __init__(self, tracker=None, keep=None, min_alt=0.25, max_alt=1.5, lasting=1.0, near=0.2, lost=0.8, above=0.3):
        self.tracker, self.keep, self.min_alt, self.max_alt = tracker, Keep(*keep) if keep else None, min_alt, max_alt
        self.lasting, self.near, self.since = lasting, near, None
        self.lost, self.above, self.heard, self.higher = lost, above, None, None

    def _filters_height(self):
        if not getattr(getattr(self.tracker, "filter", None), "careful", False) or (s := self.tracker.state()) is None:
            return -np.inf
        return self.tracker.filter.hgate - float(s.p[2])

    def _height_unknown(self, now, tof, telem):
        if tof > 0.08 or self.heard is None:
            self.heard = now
        if now - self.heard >= self.lost and -telem.pos[2] > 0.3:
            return f"no range for {now - self.heard:.1f} s"
        att = getattr(telem, "att", (0.0, 0.0, 0.0))
        down = tof * np.cos(att[0]) * np.cos(att[1])
        if down > max(-telem.pos[2], self._filters_height()) + self.above:
            self.higher = now if self.higher is None else self.higher
            if now - self.higher >= 0.3:
                return f"higher than it thinks: tof {1000 * tof:.0f} mm, {-telem.pos[2]:.2f} m by its own estimate"
        elif tof > 0.08:
            self.higher = None
        return None

    def _place(self, est):
        """(u, v) from the gate that the free space was measured from: of a pair the first."""
        p = est.p if not getattr(self.tracker.filter, "pair", None) else self.tracker.filter.in_first(est.p)
        return float(p[0]), float(p[1])

    def outside(self):
        """Why it may not set off from here, or None: the place as it is now, without waiting."""
        est = self.tracker.state() if self.tracker else None
        if not self.keep or est is None or self.keep.over(*self._place(est)) <= 0:
            return None
        return f"out of the free space: {est.p[0]:+.2f} m behind, {est.p[1]:+.2f} m right of the gate"

    def __call__(self, now, telem, space=True):
        """space=False: wherever it is. So while the vehicle climbs over its own take-off point by itself: low down the camera sees only the
        gate's lower bar, which hardly tells the place aside (0.3 m wrong, and it landed a flight of 2027-01-01 before it had begun)."""
        tof = telem.tof_bottom_mm / 1000
        if why := self._height_unknown(now, tof, telem):
            return why
        if tof > self.max_alt:
            return f"too high: tof {1000 * tof:.0f} mm"
        est = self.tracker.state() if self.tracker else None        # by the tracker's own clock: `now` is another one
        if space and self.keep and est is not None and (why := self.keep(now, *self._place(est))):
            return why
        over_stand = est is not None and self.tracker.filter.over_stand(est.p[0], 0.08, est.p[1])      # the range is to what the gate stands on
        if tof >= self.min_alt or over_stand:
            self.since = None
        elif tof > 0:
            self.since = now if self.since is None else self.since
            # its own height may be a metre wrong, either way: not low while corners seen a moment ago say otherwise (2027-01-02 18:34)
            own = -telem.pos[2] if est is None or getattr(est, "age", np.inf) > 1.5 else max(-telem.pos[2], self._filters_height())
            if own < self.min_alt + self.near and tof > 0.08 or now - self.since >= self.lasting:      # (less is a stray reading)
                return f"too low: tof {1000 * tof:.0f} mm, {-telem.pos[2]:.2f} m by its own estimate"
        return None


TOO_HIGH = 0.15           # [m] a range this much longer than the gate's middle is high: it is higher than it should be, wherever it is


def climb(state, tracker, gains):
    """The first stick of guidance: to the gate's height by the filter's, where that can be believed (corners in the last 0.3 s, or over the
    flat floor in front). Elsewhere it does not climb or sink: behind the gate the range is to a treadmill's end, a chair, a bed, and
    the filter took them for the floor, 0.2 m too low as it thought, and climbed into the gate's upper bar (the firmware in the simulator)."""
    f = tracker.filter
    known = state.age < 0.3 or getattr(f, "_on_flat_floor", lambda: True)()
    # (Letting it sink there, on the thought that nothing makes a range long: 3 of 60 sat down behind the gate.)
    if known:
        return height_stick(state.p[2], state.v[2], *gains)
    # ... except down when the range itself is longer than the gate is high: no floor lies lower than the one it started from, so it is
    # at least that high (flight 10 went to the ceiling; 4 of 60 on the firmware in the simulator went too high)
    tel = getattr(f, "tel", None)
    down = tel[-1][6] if tel else None
    return 0.5 if down is None else 0.5 - float(np.clip(1.5 * (down - f.hgate - TOO_HIGH), 0.0, 0.25))


def gate_ready(state, half):
    """Good enough to hand the sticks to a state policy: sure of the position, just corrected, in front of the gate."""
    return (state is not None and state.age < 0.15 and state.std[:3].max() < 0.05 and state.std[6] < np.radians(5)
            and -1.7 < state.p[0] < -0.45 and np.abs(state.p[1:3]).max() < 0.6)
