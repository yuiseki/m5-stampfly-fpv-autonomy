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
from .deploy import pitch_floor, policy_image
from .gate_filter import body_rot

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "host"))
from xcam import forward  # noqa: E402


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
                 laps=1, max_blind_loop=5.0):
        self.laps, self.passes, self.u, self.max_blind_loop = laps, 0, None, max_blind_loop
        self.pilot, self.tracker, self.duration, self.half = pilot, tracker, duration, half
        self.hand_over, self.clearance, self.max_blind, self.send = hand_over, clearance, max_blind, send
        self.max_blind_pass = max_blind_pass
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
        info = dict(frame_id=self.tracker.n, frame_age=s.age, est=s, used=self.tracker.filter.used)
        if self.laps > 1:
            crossed = self.u is not None and self.u < 0 <= s.p[0]
            self.u = s.p[0]
            if crossed and np.abs(s.p[1:3]).max() >= self.half:
                return "end", f"past the gate, {100 * np.abs(s.p[1:3]).max():.0f} cm off its centre", info
            self.passes += crossed
        if s.p[0] >= self.hand_over and (self.laps == 1 or self.passes >= self.laps):
            return "end", "through the gate" + (f" {self.passes} times" if self.laps > 1 else ""), info
        if now - self.t0 >= self.duration:
            return "end", "duration", info
        blind = self.max_blind_loop if self.passes else self.max_blind_pass if s.p[0] > -0.4 else self.max_blind
        if s.age > blind:
            return "end", f"no corner for {s.age:.1f} s", info
        off = float(np.abs(s.p[1:3]).max())
        coming = self.laps == 1 or (s.v[0] > 0 and off < 0.5)                      # not on the way back beside the gate
        if -0.25 < s.p[0] < 0.0 and off > self.half - self.clearance and coming:
            return "end", f"{100 * off:.0f} cm off the centre at the gate", info
        if self.send:
            if telem.state_name != "FLYING":
                return "end", f"left FLYING ({telem.state_name})", info
            if telem.stick_inhibit:
                return "end", "stick mode ended by the vehicle (height or speed limit)", info
        R = body_rot(telem.att[0], telem.att[1], s.yaw)
        return "sticks", tuple(float(x) for x in self.pilot.act(s.p, s.v, R, telem.gyro)), info


def gate_ready(state, half):
    """Good enough to hand the sticks to a state policy: sure of the position, just corrected, in front of the gate."""
    return (state is not None and state.age < 0.15 and state.std[:3].max() < 0.05 and state.std[6] < np.radians(5)
            and -1.7 < state.p[0] < -0.45 and np.abs(state.p[1:3]).max() < 0.6)
