"""Link (host/sfa/link.py) against a fake serial port: no hardware."""
import os
import struct
import sys
import threading
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from sfa import proto  # noqa: E402
from sfa.link import Link  # noqa: E402


class FakePort:
    """Serial-like: write() records host->bridge bytes, read() returns what the test pushes."""

    def __init__(self):
        self.written = bytearray()
        self.rx = bytearray()
        self.cv = threading.Condition()
        self.closed = False

    def write(self, b):
        with self.cv:
            self.written += b
        return len(b)

    def read(self, n=1):
        with self.cv:
            if not self.rx:
                self.cv.wait(0.02)
            out, self.rx = bytes(self.rx[:n]), self.rx[n:]
            return out

    def push(self, frame):
        with self.cv:
            self.rx += proto.cobs_encode(frame) + b"\x00"
            self.cv.notify_all()

    def close(self):
        self.closed = True

    def frames(self):
        with self.cv:
            return proto.Deframer().feed(bytes(self.written))


def telem(seq=1, state=5, flags=proto.TF_FLYING | proto.TF_ARMED, last_cmd_seq=0, t_us=1000):
    body = proto.MAGIC + bytes([proto.VERSION, proto.T_TELEM]) + proto._TELEM.pack(
        seq, t_us, state, 3, flags, 80, 3900, last_cmd_seq, 5, *([0.0] * 15), 300, 0, 0, 0, 0, -50,
        0, 0, 0, 0.0, 0.0, 0.0, 0.0, 0, 0, 0, 0, 0.0, 0.0, 0, 0.0, 0.0, 0.0, 0.0, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0)[:-2]
    return body + struct.pack("<H", proto.crc16(body))


def ack(ref_type, ref_seq, result=0):
    body = proto.MAGIC + bytes([proto.VERSION, proto.T_ACK]) + struct.pack("<HBHB", 0, ref_type, ref_seq, result)
    return body + struct.pack("<H", proto.crc16(body))


def wait_for(pred, timeout=1.0):
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        if pred():
            return True
        time.sleep(0.005)
    return False


def test_latest_telemetry_is_kept():
    port = FakePort()
    with Link(port) as link:
        port.push(telem(seq=1))
        port.push(telem(seq=2, state=4))
        assert wait_for(lambda: link.telem is not None and link.telem.seq == 2)
        assert link.telem.state_name == "TAKEOFF"
        assert link.telem_age() < 0.5


def test_action_waits_for_its_ack():
    port = FakePort()
    with Link(port) as link:
        def responder():
            assert wait_for(lambda: any(proto.parse(f).type == "action" for f in port.frames()))
            f = next(proto.parse(f) for f in port.frames() if proto.parse(f).type == "action")
            port.push(ack(proto.T_ACTION, f.seq, 0))
        threading.Thread(target=responder, daemon=True).start()
        assert link.takeoff(timeout=1.0) == "ok"


def test_action_reports_timeout_without_ack():
    port = FakePort()
    with Link(port) as link:
        assert link.land(timeout=0.1) == "timeout"


def test_velocity_streams_at_50hz_and_stops_on_hold():
    port = FakePort()
    with Link(port) as link:
        link.set_velocity(0.2, 0.0, 0.0, 0.0)
        time.sleep(0.5)
        vels = [proto.parse(f) for f in port.frames() if proto.parse(f).type == "vel"]
        assert 20 <= len(vels) <= 30, len(vels)
        assert abs(vels[-1].vx - 0.2) < 1e-6  # float32 on the wire
        assert all(b.seq != a.seq for a, b in zip(vels, vels[1:]))
        link.stop_stream()
        n = len([f for f in port.frames() if proto.parse(f).type == "vel"])
        time.sleep(0.2)
        assert len([f for f in port.frames() if proto.parse(f).type == "vel"]) == n


def test_sticks_stream_at_50hz_replace_velocity_and_stop():
    port = FakePort()
    with Link(port) as link:
        link.set_velocity(0.1, 0, 0, 0)
        time.sleep(0.1)
        link.set_sticks(0.6, 0.1, -0.2, 0.0)
        time.sleep(0.05)
        n0 = len(port.frames())
        time.sleep(0.5)
        frames = [proto.parse(f) for f in port.frames()[n0:]]
        sticks = [f for f in frames if f.type == "stick"]
        assert 20 <= len(sticks) <= 30 and not [f for f in frames if f.type == "vel"]
        assert abs(sticks[-1].throttle - 0.6) < 1e-6 and abs(sticks[-1].pitch + 0.2) < 1e-6
        link.stop_stream()
        time.sleep(0.1)
        n1 = len(port.frames())
        time.sleep(0.3)
        assert not [f for f in map(proto.parse, port.frames()[n1:]) if f.type == "stick"]


def test_sticks_must_be_finite():
    port = FakePort()
    with Link(port) as link:
        try:
            link.set_sticks(float("nan"), 0, 0, 0)
            assert False
        except ValueError:
            pass


def test_heartbeat_keeps_the_link_alive_without_a_velocity_stream():
    """While nothing is streamed the host still pings at >= 10 Hz, so the vehicle's 0.3 s hover never triggers."""
    port = FakePort()
    with Link(port, heartbeat_hz=20) as link:
        time.sleep(0.5)
        pings = [proto.parse(f) for f in port.frames() if proto.parse(f).type == "ping"]
        assert len(pings) >= 8
        del link


def test_emergency_is_sent_even_when_streaming():
    port = FakePort()
    with Link(port) as link:
        link.set_velocity(0.1, 0, 0, 0)
        link.emergency(timeout=0.05)
        acts = [proto.parse(f) for f in port.frames() if proto.parse(f).type == "action"]
        assert acts and acts[-1].action == proto.ACT_EMERGENCY
        # streaming stops: an emergency must not be followed by more velocity commands
        n = len([f for f in port.frames() if proto.parse(f).type == "vel"])
        time.sleep(0.15)
        assert len([f for f in port.frames() if proto.parse(f).type == "vel"]) == n


def test_close_stops_threads():
    port = FakePort()
    link = Link(port)
    link.close()
    assert port.closed


class BlockingPort(FakePort):
    """Like pyserial: read(n) waits until n bytes are buffered or the timeout passes; in_waiting is what is buffered."""

    def __init__(self, timeout=0.5):
        super().__init__()
        self.timeout = timeout

    @property
    def in_waiting(self):
        with self.cv:
            return len(self.rx)

    def read(self, n=1):
        with self.cv:
            self.cv.wait_for(lambda: len(self.rx) >= n, self.timeout)
            out, self.rx = bytes(self.rx[:n]), self.rx[n:]
            return out


def test_a_frame_is_delivered_without_waiting_for_the_read_timeout():
    # Found on hardware 2026-12-04: read(256) held each ~100-byte frame until the 20 ms timeout, so every
    # ping measured 20 ms. A short frame must reach the caller long before the port timeout.
    port = BlockingPort(timeout=0.5)
    with Link(port) as link:
        time.sleep(0.05)
        t0 = time.monotonic()
        port.push(telem(seq=7))
        assert wait_for(lambda: link.telem is not None and link.telem.seq == 7, timeout=1.0)
        assert time.monotonic() - t0 < 0.1


def test_on_telem_sees_every_frame_in_order():
    seen = []
    port = FakePort()
    with Link(port, on_telem=lambda f: seen.append(f.seq)) as link:
        for s in (1, 2, 4):
            port.push(telem(seq=s))
        assert wait_for(lambda: len(seen) == 3)
        assert seen == [1, 2, 4] and link.telem.seq == 4


def test_bench_sends_the_frame_and_waits_for_its_ack():
    port = FakePort()
    with Link(port) as link:
        def answer():
            assert wait_for(lambda: any(f[3] == proto.T_BENCH for f in port.frames()))
            f = next(f for f in port.frames() if f[3] == proto.T_BENCH)
            seq, motor, duty, ms = struct.unpack("<HBBH", f[4:10])
            assert (motor, duty, ms) == (proto.BENCH_ALL, 30, 20000)
            port.push(ack(proto.T_BENCH, seq))
        th = threading.Thread(target=answer)
        th.start()
        assert link.bench(proto.BENCH_ALL, 30, 20.0) == "ok"
        th.join()


def test_mute_stops_every_transmission_and_unmute_resumes():
    # the link-loss test on hardware: the host goes silent (no VEL, no heartbeat) while telemetry keeps arriving
    port = FakePort()
    with Link(port, heartbeat_hz=20) as link:
        link.set_velocity(0.1, 0, 0, 0)
        time.sleep(0.1)
        link.mute(True)
        time.sleep(0.05)
        n0 = len(port.frames())
        port.push(telem(seq=3))
        time.sleep(0.3)
        assert len(port.frames()) == n0                  # nothing sent while muted
        assert wait_for(lambda: link.telem is not None and link.telem.seq == 3)  # but still receiving
        link.mute(False)
        assert wait_for(lambda: len(port.frames()) > n0)


def test_a_corrupt_frame_is_skipped_and_reading_goes_on():
    port = FakePort()
    with Link(port) as link:
        bad = bytearray(telem(seq=1))
        bad[-1] ^= 0xFF  # CRC mismatch
        port.push(bytes(bad))
        port.push(telem(seq=2))
        assert wait_for(lambda: link.telem is not None and link.telem.seq == 2)


def test_an_exception_in_on_telem_does_not_stop_reading():
    seen = []

    def cb(f):
        seen.append(f.seq)
        if f.seq == 1:
            raise RuntimeError("viewer bug")

    port = FakePort()
    with Link(port, on_telem=cb) as link:
        port.push(telem(seq=1))
        port.push(telem(seq=2))
        assert wait_for(lambda: seen == [1, 2])
        assert link.telem.seq == 2 and link.callback_errors == 1


def test_hover_and_land_are_repeated_until_acknowledged():
    """One lost frame left the vehicle on its own for a second after the gate."""
    port = FakePort()
    with Link(port, heartbeat_hz=0.001) as link:
        def answer_the_third():
            assert wait_for(lambda: len([f for f in port.frames() if f[3] == proto.T_ACTION]) >= 3)
            f = [f for f in port.frames() if f[3] == proto.T_ACTION]
            assert f[0] == f[1] == f[2]
            port.push(ack(proto.T_ACTION, struct.unpack_from("<H", f[0], 4)[0]))
        th = threading.Thread(target=answer_the_third)
        th.start()
        assert link.hover() == "ok"
        th.join()


def test_the_age_of_what_the_vehicle_has_heard():
    port = FakePort()
    with Link(port, heartbeat_hz=0.001) as link:
        port.push(telem(seq=1, last_cmd_seq=999))
        assert wait_for(lambda: link.telem is not None) and link.cmd_lag is None
        seq = link._next_seq()
        time.sleep(0.2)
        port.push(telem(seq=2, last_cmd_seq=seq))
        assert wait_for(lambda: link.cmd_lag is not None)
        assert 0.1 < link.cmd_lag < 0.35


def test_a_frame_that_comes_late_is_known_to():
    """2026-12-28 21:03: the ranges of the stool came 0.4 s after the vehicle had flown over it."""
    link = Link(FakePort())
    try:
        t0, late = 0xFFFFFFFF - 90_000, []                                        # its clock wraps on the way
        for i, delay in enumerate([0.004, 0.010, 0.002, 0.003, 0.300, 0.350, 0.2, 0.005]):
            late.append(link._late((t0 + 20_000 * i) & 0xFFFFFFFF, 50.0 + 0.02 * i + delay))
        assert max(late[2:4]) < 0.002 and abs(late[4] - 0.298) < 0.002 and abs(late[5] - 0.348) < 0.002 and late[7] < 0.004
        assert link._late(5000, 60.0) == 0.0                                      # the vehicle has restarted
    finally:
        link.close()


def test_telemetry_says_how_late_it_is():
    port = FakePort()
    with Link(port) as link:
        port.push(telem(seq=1, t_us=1_000_000))
        assert wait_for(lambda: link.telem is not None and link.telem.seq == 1)
        time.sleep(0.15)
        port.push(telem(seq=2, t_us=1_020_000))
        assert wait_for(lambda: link.telem.seq == 2) and 0.1 < link.telem.late < 0.3
