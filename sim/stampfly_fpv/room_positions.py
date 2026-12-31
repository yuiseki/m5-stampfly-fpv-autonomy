"""Positions from a map of the room, between the computer that matches pictures (scripts/room_map.py serve) and the flight tool.

The matcher gets the same datagrams as the flight tool (record.py --forward TOOL,MATCHER) and answers with where the camera was and the time
that stood on the picture. The flight tool reads that time as it reads the picture's: so the two computers' clocks need not agree."""
import math
import socket
import struct
import threading
import time
from collections import deque

MSG = struct.Struct("<4sdI3fH")      # what it is, the picture's time as it stood on it, its number, the camera in the gate frame [m], inliers
MAGIC = b"ROOM"


def pack(t_wall, frame_id, p, inliers):
    return MSG.pack(MAGIC, t_wall, frame_id & 0xFFFFFFFF, *(float(x) for x in p), min(int(inliers), 65535))


def unpack(b):
    """(time, number, position, inliers); ValueError for anything else."""
    if len(b) != MSG.size or b[:4] != MAGIC:
        raise ValueError("not a position")
    _, t, fid, u, v, w, n = MSG.unpack(b)
    if not all(map(math.isfinite, (t, u, v, w))):
        raise ValueError("not a number")
    return t, fid, (u, v, w), n


class RoomPositions:
    """Receives them and hands them to the tracker's filter. min_inliers: one with 6 to 30 was 0.48 m off."""

    def __init__(self, bind, frames, tracker, min_inliers=30, clock=time.time):
        host, port = bind.rsplit(":", 1)
        self.frames, self.tracker, self.min_inliers, self.clock = frames, tracker, min_inliers, clock
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind((host, int(port)))
        self.sock.settimeout(0.2)
        self.port = self.sock.getsockname()[1]
        self.received = self.weak = self.bad = self.taken = self.again = 0
        self.heard = deque(maxlen=50)                            # when the pictures were taken that it had a position of: each counts once, whatever its number
        self.last, self.late = None, []                          # when the last one was taken, how old each was then [s]
        self._stop = threading.Event()
        self._th = threading.Thread(target=self._run, daemon=True, name="room-positions")
        self._th.start()

    def _run(self):
        while not self._stop.is_set():
            try:
                b = self.sock.recv(2048)
            except socket.timeout:
                continue
            except OSError:
                return
            self.handle(b)

    def handle(self, b):
        try:
            t, _, p, n = unpack(b)
        except ValueError:
            self.bad += 1
            return
        self.received += 1
        if t in self.heard:
            self.again += 1
            return
        self.heard.append(t)
        if n < self.min_inliers:
            self.weak += 1
            return
        t_cap, now = self.frames.captured(t), self.clock()
        if not now - 2.0 < t_cap <= now + 0.05:                     # an old one, or a clock that is not the pictures'
            self.bad += 1
            return
        self.taken += bool(self.tracker.position(t_cap, p))
        self.last = now
        self.late.append(now - t_cap)

    def close(self):
        self._stop.set()
        self._th.join(1)
        self.sock.close()


def serve(sock, reply_to, locate, unpack_frame, stop=lambda: False):
    """The matcher: the newest picture that has come, `locate(jpeg)` -> {pos, inliers}, and its answer to reply_to; older pictures are left
    out. Returns (matched, left out)."""
    done = skipped = 0
    out = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.settimeout(0.2)
    try:
        while not stop():
            try:
                b = sock.recv(65535)
            except socket.timeout:
                continue
            sock.setblocking(False)
            try:
                while True:
                    b = sock.recv(65535)
                    skipped += 1
            except BlockingIOError:
                pass
            sock.settimeout(0.2)
            try:
                t, fid, jpeg = unpack_frame(b)
            except struct.error:
                continue
            r = locate(jpeg)
            done += 1
            if r is not None and "pos" in r:
                out.sendto(pack(t, fid, r["pos"], r["inliers"]), reply_to)
    finally:
        out.close()
    return done, skipped
