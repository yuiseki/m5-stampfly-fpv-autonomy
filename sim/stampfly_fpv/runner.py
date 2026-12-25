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
