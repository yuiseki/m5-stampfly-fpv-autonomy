"""stampfly_fpv/room_positions.py: from the matcher to the filter, over the network."""
import socket
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from stampfly_fpv import room_positions as RP
from stampfly_fpv.runner import ForwardedFrames, forward


def test_a_position_comes_through_as_it_was_sent_and_nothing_else_does():
    t, fid, p, n = RP.unpack(RP.pack(1.7e9 + 0.123456, 77, [-1.25, 0.5, -0.125], 1436))
    assert t == 1.7e9 + 0.123456 and fid == 77 and p == (-1.25, 0.5, -0.125) and n == 1436
    for b in (b"", b"ROOM", b"x" * RP.MSG.size):
        with pytest.raises(ValueError):
            RP.unpack(b)


def test_the_filter_gets_the_time_the_picture_was_taken_on_its_own_clock():
    """The recorder's clock is 5 s ahead, and the picture took 27 ms to it: neither may show in the time the filter gets."""
    rx = ForwardedFrames("127.0.0.1:0", (64, 48), latency=0.027, clock="arrival")
    got = []
    tr = SimpleNamespace(position=lambda t, p: got.append((t, p)) or True)
    room = RP.RoomPositions("127.0.0.1:0", rx, tr)
    try:
        now = time.time()
        for k in range(5):
            rx._here(now + 5.0 - 0.1 * k, now - 0.1 * k + 0.002)                  # pictures, 2 ms on the way
        room.handle(RP.pack(now + 5.0 - 0.2, 3, [-1.0, 0.0, 0.0], 100))          # one of them, matched 0.2 s later
        assert got and got[0][0] == pytest.approx(now - 0.2 + 0.002 - 0.027, abs=0.004) and got[0][1] == (-1.0, 0.0, 0.0)
        room.handle(RP.pack(now + 5.0, 4, [-1.0, 0.0, 0.0], 12))                 # too few points agree
        room.handle(RP.pack(now + 500.0, 5, [-1.0, 0.0, 0.0], 100))              # no picture of this flight
        assert len(got) == 1 and (room.weak, room.bad, room.taken) == (1, 1, 1)
    finally:
        room.close()
        rx.close()


def test_the_matcher_answers_with_the_newest_picture_and_the_time_that_stood_on_it():
    sock, back = (socket.socket(socket.AF_INET, socket.SOCK_DGRAM) for _ in range(2))
    sock.bind(("127.0.0.1", 0)), back.bind(("127.0.0.1", 0)), back.settimeout(2.0)
    end, seen = [False], []

    def locate(jpeg):
        seen.append(jpeg)
        return dict(pos=[-1.0, 0.25, 0.0], inliers=200) if jpeg != b"dark" else dict(inliers=0)
    tx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    for k, b in enumerate((b"a", b"b", b"c")):
        tx.sendto(forward.pack(100.0 + k, k, b), sock.getsockname())
    th = threading.Thread(target=lambda: RP.serve(sock, back.getsockname(), locate, forward.unpack, stop=lambda: end[0]), daemon=True)
    th.start()
    try:
        t, fid, p, n = RP.unpack(back.recv(2048))
        assert (t, fid, p, n) == (102.0, 2, (-1.0, 0.25, 0.0), 200) and seen == [b"c"]
        tx.sendto(forward.pack(103.0, 3, b"dark"), sock.getsockname())           # nothing recognised: no answer
        tx.sendto(b"x", sock.getsockname())                                      # and no picture at all
        time.sleep(0.3)
        tx.sendto(forward.pack(104.0, 4, b"d"), sock.getsockname())
        assert RP.unpack(back.recv(2048))[1] == 4
    finally:
        end[0] = True
        th.join(2)
        for s in (sock, back, tx):
            s.close()


def test_the_filter_is_told_what_the_policy_orders_and_how_much_it_lifts():
    from stampfly_fpv.runner import tell_orders
    said = []
    tr = SimpleNamespace(room=object(), hover=0.8, filter=SimpleNamespace(order=lambda *a, **k: said.append((a, k))))
    tell_orders(tr, 1.0, (0.88, 0.5, -0.5, 0.1), guide=False)
    (t, roll, pitch, yaw), k = said[0]
    assert t == 1.0 and np.degrees([roll, pitch]) == pytest.approx([15.0, -15.0]) and yaw == pytest.approx(0.5) and k["lift"] == pytest.approx(1.1)
    tell_orders(tr, 1.0, (0.5, 0.0, 0.0, 0.0), guide=True)                       # there the vehicle works the throttle
    assert said[1][1]["lift"] is None
    tr.room = None
    tell_orders(tr, 1.0, (0.5, 0.0, 0.0, 0.0), guide=True)                       # without a map a guided flight stays as it was
    assert len(said) == 2
    tell_orders(tr, 1.0, (0.88, 0.0, 0.0, 0.0), guide=False)                     # but whoever works the throttle always says so
    assert len(said) == 3 and said[2][1]["lift"] == pytest.approx(1.1)


def test_a_position_that_is_no_number_is_no_position():
    for bad in (float("nan"), float("inf")):
        with pytest.raises(ValueError):
            RP.unpack(RP.pack(1.7e9, 1, [bad, 0.0, 0.0], 100))
        with pytest.raises(ValueError):
            RP.unpack(RP.pack(bad, 1, [0.0, 0.0, 0.0], 100))


def test_a_picture_counts_once_however_often_its_position_comes():
    got, now = [], time.time()
    room = RP.RoomPositions("127.0.0.1:0", SimpleNamespace(captured=lambda t: t), SimpleNamespace(position=lambda t, p: got.append(t) or True))
    try:
        for _ in range(3):
            room.handle(RP.pack(now - 0.2, 7, [-1.0, 0.0, 0.0], 100))
        assert len(got) == 1 and (room.again, room.taken) == (2, 1)
        room.handle(RP.pack(now - 0.1, 8, [-1.0, 0.0, 0.0], 100))
        room.handle(RP.pack(now - 0.3, 6, [-1.0, 0.0, 0.0], 100))             # an older picture, heard later, is another one
        assert len(got) == 3
    finally:
        room.close()
