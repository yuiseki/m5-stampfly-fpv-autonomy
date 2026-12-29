"""Hand each complete XIAO frame to another process on this machine, as one UDP datagram.

The XIAO streams to one port, which the recorder binds; a live consumer
gets the frames from the recorder instead: record.py --forward 127.0.0.1:5611. A datagram is a 12-byte header
(wall-clock time as float64 seconds, frame id as uint32, little endian) followed by the JPEG. The time is when
the frame would have arrived without being held up (CaptureClock).
"""
import socket
import struct
from collections import deque

HDR = struct.Struct("<dI")
MAX_JPEG = 65507 - HDR.size     # one IPv4 UDP datagram


def pack(t_wall, frame_id, data):
    return HDR.pack(t_wall, frame_id & 0xFFFFFFFF) + data


def unpack(b):
    t, fid = HDR.unpack_from(b)
    return t, fid, b[HDR.size:]


class CaptureClock:
    """Frames held up on the way (retries on a busy channel: 0.2 to 0.5 s in the flight of 2026-12-27, usually 27 ms) must not
    pass for newer than they are. The camera's own clock stands on every frame: from it and the fastest frame of the last 10 s
    follows when this one would have arrived in the usual time, which is what a consumer that takes off the usual delay needs."""
    USUAL, FASTEST = 0.027, 0.0245      # [s] capture to arrival: the median and the least of nine recordings

    def __init__(self, window=10.0):
        self.window, self.seen, self.last = window, deque(), None

    def usual_arrival(self, t_vsync_us, t_here):
        t = t_vsync_us / 1e6
        if self.last is not None and t < self.last - 1.0:       # the camera started again: its clock too
            self.seen.clear()
        self.last = t
        self.seen.append((t_here, t_here - t))
        while self.seen[0][0] < t_here - self.window:
            self.seen.popleft()
        return min(t_here, t + min(d for _, d in self.seen) + self.USUAL - self.FASTEST)


class Forwarder:
    def __init__(self, dest):
        # the first is the one that counts (a flight tool); others, after commas, are viewers
        self.dest, *self.also = [(h, int(p)) for h, p in (d.strip().rsplit(":", 1) for d in dest.split(","))]
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        # macOS refuses datagrams larger than the send buffer, 9 KB by default; a frame is about 20 KB
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 1 << 20)
        self.sent = self.skipped = 0

    def send(self, t_wall, frame_id, data):
        """False (counted) when the frame does not fit a datagram or the send fails; never raises."""
        if len(data) > MAX_JPEG:
            self.skipped += 1
            return False
        try:
            self.sock.sendto(pack(t_wall, frame_id, data), self.dest)
        except OSError:
            self.skipped += 1
            return False
        for d in self.also:
            try:
                self.sock.sendto(pack(t_wall, frame_id, data), d)
            except OSError:
                pass
        self.sent += 1
        return True
