"""Frame receivers for the five transport modes, and a latest-only hand-off slot.

Every receiver turns network input into Frame objects and calls sink(frame).
Incomplete/stale frames are reported through event(dict) and never delivered.
Nothing is retransmitted or queued beyond one in-flight frame per receiver.
"""
import socket
import struct
import threading
import time
from dataclasses import dataclass, field

from .proto import HDR_SIZE, Hdr, PF_JPEG, HTTP_PORT, TCP_PORT
from . import rtpjpeg


def mono_ns():
    return time.monotonic_ns()


@dataclass
class Frame:
    frame_id: int
    fmt: int
    width: int
    height: int
    data: bytes
    t_vsync_us: int          # device clock
    d_get_us: int
    d_send_us: int
    prev_send_us: int
    t_rx_first_ns: int       # host clock: first byte/packet of this frame
    t_rx_done_ns: int        # host clock: frame complete (reassembled)
    n_pkts: int = 1
    n_pkts_expected: int = 1
    extra: dict = field(default_factory=dict)


class LatestSlot:
    """Single-slot mailbox. put() overwrites an unconsumed frame (counted), get() waits."""

    def __init__(self):
        self.cv = threading.Condition()
        self.item = None
        self.overwritten = 0
        self.closed = False

    def put(self, f):
        with self.cv:
            if self.item is not None:
                self.overwritten += 1
            self.item = f
            self.cv.notify()

    def get(self, timeout=0.5):
        with self.cv:
            if self.item is None:
                self.cv.wait(timeout)
            f, self.item = self.item, None
            return f

    def close(self):
        with self.cv:
            self.closed = True
            self.cv.notify_all()


class FifoQueue:
    """Unbounded FIFO hand-off. Exists only as the counter-example to LatestSlot (stale frames pile up)."""

    def __init__(self):
        import collections
        self.cv = threading.Condition()
        self.q = collections.deque()
        self.overwritten = 0
        self.max_depth = 0

    def put(self, f):
        with self.cv:
            self.q.append(f)
            self.max_depth = max(self.max_depth, len(self.q))
            self.cv.notify()

    def get(self, timeout=0.5):
        with self.cv:
            if not self.q:
                self.cv.wait(timeout)
            return self.q.popleft() if self.q else None


def _udp_socket(bind_ip, port, rcvbuf):
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    if rcvbuf:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, rcvbuf)
    s.bind((bind_ip, port))
    s.settimeout(0.2)
    return s


def sender_restarted(frame_id, last_done, slack=200):
    """A frame id far behind the last completed one cannot be a late datagram (those are a few frames old): the
    sender started counting again."""
    return frame_id < last_done - slack


class UdpXcReceiver:
    """UDP1 (one datagram per frame), UDPC (chunked) and UDPS (chunks streamed before the frame is complete;
    only the last datagram carries chunk_cnt and frame_size) share the xc header."""

    def __init__(self, bind_ip, port, rcvbuf=4 << 20, frame_timeout_ms=150):
        self.sock = _udp_socket(bind_ip, port, rcvbuf)
        self.timeout_ns = frame_timeout_ms * 1_000_000
        self.pkts = 0
        self.bytes = 0

    def run(self, stop, sink, event):
        partial = {}   # frame_id -> state
        last_done = -1
        buf = bytearray(70000)
        while not stop.is_set():
            try:
                n = self.sock.recv_into(buf)
            except socket.timeout:
                n = 0
            now = mono_ns()
            if n:
                self.pkts += 1
                self.bytes += n
                try:
                    h = Hdr.parse(buf)
                except (ValueError, struct.error):
                    event({"ev": "bad_packet", "len": n})
                    continue
                if sender_restarted(h.frame_id, last_done):
                    # the XIAO rebooted (its frame ids start again at 0): without this every later frame would
                    # be dropped as late. Seen in flight on 2026-12-06 (brownout resets).
                    event({"ev": "sender_restart", "frame_id": h.frame_id, "last_done": last_done})
                    partial.clear()
                    last_done = -1
                if h.frame_id <= last_done:
                    event({"ev": "late_packet", "frame_id": h.frame_id})
                    continue
                st = partial.get(h.frame_id)
                if st is None:
                    # UDPS sends chunk_cnt/frame_size only in the last datagram (0 before), so keep chunks
                    # by index and assemble once the count is known and every index has arrived
                    st = partial[h.frame_id] = {"h": h, "chunks": {}, "cnt": 0, "size": 0, "t0": now}
                if h.chunk_cnt:
                    st["cnt"], st["size"], st["h"] = h.chunk_cnt, h.frame_size, h
                if h.chunk_idx not in st["chunks"]:
                    st["chunks"][h.chunk_idx] = (h.chunk_off, bytes(buf[HDR_SIZE:n]))
                if st["cnt"] and len(st["chunks"]) == st["cnt"]:
                    del partial[h.frame_id]
                    # anything older that is still partial can never become fresher than this one
                    for fid in [k for k in partial if k < h.frame_id]:
                        s2 = partial.pop(fid)
                        event({"ev": "incomplete", "frame_id": fid, "got": len(s2["chunks"]),
                               "expected": s2["cnt"], "reason": "superseded"})
                    last_done = h.frame_id
                    data = bytearray(st["size"])
                    for off, d in st["chunks"].values():
                        data[off:off + len(d)] = d
                    hl = st["h"]  # the datagram that carried the count also carries the final timings
                    sink(Frame(hl.frame_id, hl.fmt, hl.width, hl.height, bytes(data), hl.t_vsync_us,
                               hl.d_get_us, hl.d_send_us, hl.prev_send_us, st["t0"], now,
                               n_pkts=st["cnt"], n_pkts_expected=st["cnt"]))
            for fid in [k for k, v in partial.items() if now - v["t0"] > self.timeout_ns]:
                s2 = partial.pop(fid)
                event({"ev": "incomplete", "frame_id": fid, "got": len(s2["chunks"]),
                       "expected": s2["cnt"], "reason": "timeout"})


class RtpJpegReceiver:
    def __init__(self, bind_ip, port, rcvbuf=4 << 20, frame_timeout_ms=150):
        self.sock = _udp_socket(bind_ip, port, rcvbuf)
        self.timeout_ns = frame_timeout_ms * 1_000_000
        self.pkts = 0
        self.bytes = 0
        self.seq_lost = 0

    def run(self, stop, sink, event):
        cur = None
        last_seq = None
        last_done_ts = None
        buf = bytearray(2048)
        while not stop.is_set():
            try:
                n = self.sock.recv_into(buf)
            except socket.timeout:
                n = 0
            now = mono_ns()
            if cur and now - cur["t0"] > self.timeout_ns:
                event({"ev": "incomplete", "frame_id": cur["fid"], "got": cur["n"], "reason": "timeout"})
                cur = None
            if not n:
                continue
            self.pkts += 1
            self.bytes += n
            try:
                p = rtpjpeg.parse_packet(bytes(buf[:n]))
            except (ValueError, struct.error, IndexError):
                event({"ev": "bad_packet", "len": n})
                continue
            if last_seq is not None:
                gap = (p["seq"] - last_seq - 1) & 0xFFFF
                if gap and gap < 30000:
                    self.seq_lost += gap
            last_seq = p["seq"]
            if last_done_ts is not None and p["ts"] == last_done_ts:
                continue
            if cur is None or cur["ts"] != p["ts"]:
                if cur is not None:
                    event({"ev": "incomplete", "frame_id": cur["fid"], "got": cur["n"], "reason": "superseded"})
                fid = int.from_bytes(p["ext"].get(2, b"\0\0\0\0"), "little")
                cur = {"ts": p["ts"], "t0": now, "parts": {}, "n": 0, "qt": None, "fid": fid, "p": p}
            cur["parts"][p["off"]] = bytes(p["payload"])
            cur["n"] += 1
            if p["qt"] is not None:
                cur["qt"] = p["qt"]
            if p["marker"]:
                # contiguous from 0?
                pos, chunks = 0, []
                for off in sorted(cur["parts"]):
                    if off != pos:
                        break
                    chunks.append(cur["parts"][off])
                    pos += len(cur["parts"][off])
                else:
                    if cur["qt"] is not None and len(cur["qt"]) >= 128:
                        p0 = cur["p"]
                        hdr = rtpjpeg.make_headers(p0["type"], p0["w"], p0["h"], cur["qt"][:64], cur["qt"][64:128],
                                                   p0["dri"])
                        data = hdr + b"".join(chunks) + b"\xff\xd9"
                        ext = p0["ext"]
                        t_vs = int.from_bytes(ext.get(1, b"\0" * 8), "little")
                        d_send = int.from_bytes(ext.get(3, b"\0" * 4), "little")
                        sink(Frame(cur["fid"], PF_JPEG, p0["w"], p0["h"], data, t_vs, 0, d_send, 0, cur["t0"], now,
                                   n_pkts=cur["n"], n_pkts_expected=cur["n"]))
                        last_done_ts = cur["ts"]
                        cur = None
                        continue
                event({"ev": "incomplete", "frame_id": cur["fid"], "got": cur["n"], "reason": "gap"})
                last_done_ts = cur["ts"]
                cur = None


class TcpXcReceiver:
    def __init__(self, dev_ip, port=TCP_PORT, rcvbuf=0):
        self.dev_ip, self.port, self.rcvbuf = dev_ip, port, rcvbuf
        self.bytes = 0
        self.pkts = 0

    def _connect(self):
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        if self.rcvbuf:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, self.rcvbuf)
        s.settimeout(3)
        s.connect((self.dev_ip, self.port))
        return s

    @staticmethod
    def _read_exact(s, n, stop):
        b = bytearray(n)
        mv = memoryview(b)
        got = 0
        while got < n:
            if stop.is_set():
                raise EOFError
            k = s.recv_into(mv[got:])
            if not k:
                raise EOFError
            got += k
        return b

    def run(self, stop, sink, event):
        while not stop.is_set():
            s = None
            try:
                s = self._connect()
                event({"ev": "connected"})
                while not stop.is_set():
                    hb = self._read_exact(s, HDR_SIZE, stop)
                    t0 = mono_ns()
                    h = Hdr.parse(hb)
                    data = self._read_exact(s, h.frame_size, stop)
                    now = mono_ns()
                    self.bytes += HDR_SIZE + h.frame_size
                    self.pkts += 1
                    sink(Frame(h.frame_id, h.fmt, h.width, h.height, bytes(data), h.t_vsync_us, h.d_get_us,
                               h.d_send_us, h.prev_send_us, t0, now))
            except (OSError, EOFError, ValueError) as e:
                if not stop.is_set():
                    event({"ev": "disconnected", "err": repr(e)})
                    time.sleep(0.5)
            finally:
                if s is not None:
                    s.close()


class HttpMjpegReceiver(TcpXcReceiver):
    def __init__(self, dev_ip, port=HTTP_PORT, rcvbuf=0):
        super().__init__(dev_ip, port, rcvbuf)

    @staticmethod
    def _read_until(s, buf, sep, stop):
        while sep not in buf:
            if stop.is_set():
                raise EOFError
            d = s.recv(4096)
            if not d:
                raise EOFError
            buf += d
        i = buf.index(sep)
        return buf[:i], buf[i + len(sep):]

    def run(self, stop, sink, event):
        while not stop.is_set():
            s = None
            try:
                s = self._connect()
                s.sendall(b"GET /stream HTTP/1.1\r\nHost: xcam\r\n\r\n")
                buf = bytearray()
                head, buf = self._read_until(s, buf, b"\r\n\r\n", stop)
                if b"200" not in head.split(b"\r\n")[0]:
                    raise EOFError("bad status")
                event({"ev": "connected"})
                while not stop.is_set():
                    ph, buf = self._read_until(s, buf, b"\r\n\r\n", stop)
                    t0 = mono_ns()
                    hd = {}
                    for line in bytes(ph).split(b"\r\n"):
                        if b":" in line:
                            k, v = line.split(b":", 1)
                            hd[k.strip().lower()] = v.strip()
                    n = int(hd[b"content-length"])
                    while len(buf) < n + 2:
                        d = s.recv(65536)
                        if not d:
                            raise EOFError
                        buf += d
                    data, buf = bytes(buf[:n]), buf[n + 2:]
                    now = mono_ns()
                    self.bytes += len(ph) + n + 6
                    self.pkts += 1
                    sink(Frame(int(hd[b"x-frame-id"]), PF_JPEG, 0, 0, data, int(hd[b"x-t-vsync-us"]),
                               int(hd[b"x-d-get-us"]), int(hd[b"x-d-send-us"]), int(hd[b"x-prev-send-us"]),
                               t0, now))
            except (OSError, EOFError, ValueError, KeyError) as e:
                if not stop.is_set():
                    event({"ev": "disconnected", "err": repr(e)})
                    time.sleep(0.5)
            finally:
                if s is not None:
                    s.close()
