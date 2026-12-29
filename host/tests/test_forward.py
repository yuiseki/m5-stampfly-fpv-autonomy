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


def test_a_frame_held_up_on_the_way_is_not_taken_for_a_new_one():
    from xcam.forward import CaptureClock
    c = CaptureClock()
    for i in range(100):                                                    # 41 a second, on the way for 25 to 30 ms
        c.usual_arrival(7_000_000 + 24_390 * i, 500.0 + 0.02439 * i + 0.0245 + 0.0055 * (i % 4) / 3)
    held = c.usual_arrival(7_000_000 + 24_390 * 100, 500.0 + 2.439 + 0.300)  # this one for 300 ms
    assert abs(held - (500.0 + 2.439 + 0.027)) < 0.002                       # as if it had come in 27 ms
    again = c.usual_arrival(1_000_000, 510.0)                                # the camera started again
    assert abs(again - 510.0) < 0.004


def test_frames_go_to_every_consumer_named():
    """A flight tool and a dashboard on one computer each get every frame: --forward host:port,host:port."""
    rx = [socket.socket(socket.AF_INET, socket.SOCK_DGRAM) for _ in range(2)]
    for r in rx:
        r.bind(("127.0.0.1", 0))
        r.settimeout(1.0)
    fw = Forwarder(",".join(f"127.0.0.1:{r.getsockname()[1]}" for r in rx))
    assert fw.send(12.5, 7, b"\xff\xd8jpeg") and fw.sent == 1 and fw.skipped == 0
    assert [unpack(r.recv(65535)) for r in rx] == [(12.5, 7, b"\xff\xd8jpeg")] * 2
    rx[1].close()                                     # the second one gone: the first still gets its frames, and it counts as sent
    assert fw.send(12.6, 8, b"\xff\xd8next") and unpack(rx[0].recv(65535))[1] == 8
    rx[0].close()
