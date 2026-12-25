"""Hand each complete XIAO frame to another process on this machine, as one UDP datagram.

The XIAO streams to one port, which the recorder binds; a live consumer
gets the frames from the recorder instead: record.py --forward 127.0.0.1:5611. A datagram is a 12-byte header
(wall-clock arrival time as float64 seconds, frame id as uint32, little endian) followed by the JPEG.
"""
import socket
import struct

HDR = struct.Struct("<dI")
MAX_JPEG = 65507 - HDR.size     # one IPv4 UDP datagram


def pack(t_wall, frame_id, data):
    return HDR.pack(t_wall, frame_id & 0xFFFFFFFF) + data


def unpack(b):
    t, fid = HDR.unpack_from(b)
    return t, fid, b[HDR.size:]


class Forwarder:
    def __init__(self, dest):
        host, port = dest.rsplit(":", 1)
        self.dest = (host, int(port))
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
        self.sent += 1
        return True
