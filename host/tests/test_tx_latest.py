"""What the bridge sends next (firmware/bridge/main/tx_latest.h), compiled for this computer."""
import ctypes
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "host"))
from sfa import proto  # noqa: E402

WRAP = """
#include "%s"
static tx_latest_t q;
void reset(void) { tx_reset(&q); }
void put(const unsigned char* f, int n) { tx_put(&q, f, (uint8_t)n); }
int next(unsigned now, unsigned char* out) { tx_frame_t f; if (!tx_next(&q, now, &f)) return 0; memcpy(out, f.data, f.len); return f.len; }
void done(void) { tx_done(&q); }
unsigned dropped(void) { return q.dropped; }
"""


@pytest.fixture(scope="module")
def lib(tmp_path_factory):
    d = tmp_path_factory.mktemp("c")
    (d / "w.c").write_text(WRAP % (ROOT / "firmware" / "bridge" / "main" / "tx_latest.h"))
    subprocess.run(["cc", "-Wall", "-Wextra", "-Werror", "-I", str(ROOT / "protocol"), "-shared", "-fPIC", "-o", str(d / "w.so"), str(d / "w.c")], check=True)
    return ctypes.CDLL(str(d / "w.so"))


@pytest.fixture
def q(lib):
    lib.reset()
    buf = ctypes.create_string_buffer(256)

    class Q:
        put = staticmethod(lambda f: lib.put(bytes(f), len(f)))
        done = staticmethod(lib.done)
        dropped = staticmethod(lib.dropped)

        @staticmethod
        def next(now=0):
            n = lib.next(now, buf)
            return buf.raw[:n] if n else None
    return Q


def stick(i):
    return proto.stick(i, 0.5, 0.0, 0.0, 0.0)


def test_one_frame_at_a_time_and_only_the_newest_sticks(q):
    q.put(stick(1))
    assert q.next() == stick(1)
    for i in range(2, 50):                                  # the radio is still busy with the first
        q.put(stick(i))
        assert q.next() is None
    q.done()
    assert q.next() == stick(49) and q.dropped() == 47


def test_a_setpoint_is_repeated_a_little_apart_until_a_newer_one_comes(q):
    q.put(stick(1))
    got = []
    for ms in range(40):
        f = q.next(ms)
        if f is not None:
            got.append((ms, f))
            q.done()
    assert got == [(0, stick(1)), (4, stick(1)), (8, stick(1)), (12, stick(1))]
    q.put(stick(2))
    assert q.next(40) == stick(2)
    q.done()
    q.put(stick(3))
    assert q.next(41) == stick(3)


def test_a_ping_is_sent_once(q):
    q.put(proto.ping(1, 0))
    assert q.next(0) == proto.ping(1, 0)
    q.done()
    assert all(q.next(ms) is None for ms in range(1, 40))


def test_guidance_is_a_setpoint_too(q):
    q.put(stick(1))
    q.put(proto.guide(2, 0.1, 0.0, 0.0, 0.0))
    assert q.next() == proto.guide(2, 0.1, 0.0, 0.0, 0.0)
    q.done()
    assert q.next() is None


def test_an_action_goes_first_and_no_older_stick_follows_it(q):
    q.put(stick(1))
    q.next()
    q.put(stick(2))
    q.put(proto.action(3, proto.ACT_HOVER))
    q.done()
    assert q.next() == proto.action(3, proto.ACT_HOVER)
    q.done()
    assert q.next() is None                                 # stick 2 was from before HOVER
    q.put(stick(4))
    assert q.next() == stick(4)


def test_actions_are_all_sent_in_order(q):
    f = [proto.action(i, proto.ACT_HOVER) for i in range(3)]
    for x in f:
        q.put(x)
    for x in f:
        assert q.next() == x
        q.done()


def test_emergency_overtakes_everything(q):
    for i in range(3):
        q.put(proto.action(i, proto.ACT_HOVER))
    q.put(proto.action(9, proto.ACT_EMERGENCY))
    assert q.next() == proto.action(9, proto.ACT_EMERGENCY)
    q.done()
    assert q.next() is None


def test_a_lost_sent_callback_does_not_silence_the_link(q):
    q.put(stick(1))
    assert q.next(1000) == stick(1)
    q.put(stick(2))
    assert q.next(1900) is None and q.next(2001) == stick(2)


def test_full_of_actions_the_newest_is_kept(q):
    for i in range(20):
        q.put(proto.action(i, proto.ACT_HOVER))
    got = []
    while (f := q.next()) is not None:
        got.append(f)
        q.done()
    assert got[-1] == proto.action(19, proto.ACT_HOVER) and len(got) <= 8
