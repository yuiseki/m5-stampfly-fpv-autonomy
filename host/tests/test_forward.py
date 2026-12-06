"""xcam.forward: a complete frame goes to another process as one datagram (record.py --forward)."""
import os
import socket
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from xcam.forward import MAX_JPEG, Forwarder, pack, unpack


def test_pack_round_trip_keeps_time_id_and_bytes():
    b = pack(1764940000.123456, 42, b"\xff\xd8jpeg\xff\xd9")
    t, fid, data = unpack(b)
    assert abs(t - 1764940000.123456) < 1e-6 and fid == 42 and data == b"\xff\xd8jpeg\xff\xd9"


def test_forwarder_sends_and_skips_oversize():
    rx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    rx.bind(("127.0.0.1", 0)); rx.settimeout(1.0)
    fw = Forwarder(f"127.0.0.1:{rx.getsockname()[1]}")
    assert fw.send(5.0, 1, b"x" * 1000)
    assert not fw.send(5.0, 2, b"x" * (MAX_JPEG + 1))
    t, fid, data = unpack(rx.recv(70000))
    assert fid == 1 and len(data) == 1000 and fw.sent == 1 and fw.skipped == 1
