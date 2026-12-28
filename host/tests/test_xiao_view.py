"""Watching the XIAO alone: firmware/xiao/examples/view.py and host/tools/viewer.py, against a XIAO made of sockets."""
import importlib.util
import random
import socket
import sys
import threading
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "host"))
from xcam.proto import HDR  # noqa: E402


def load(path):
    spec = importlib.util.spec_from_file_location(path.stem + "_t", path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


view = load(ROOT / "firmware/xiao/examples/view.py")


def pieces(frame, jpeg, size=1200):
    """As the firmware's UDPS mode sends them (stream.c): count and size only in the last one."""
    n = (len(jpeg) + size - 1) // size
    return [HDR.pack(b"XC", 1, 4, frame, i, n if i == n - 1 else 0, len(jpeg) if i == n - 1 else 0, 640, 480, i * size, 0, 0, 0, 0)
            + jpeg[i * size:(i + 1) * size] for i in range(n)]


def picture(i):
    return bytes([i % 256]) * 5000 + b"end"


def test_a_frame_comes_out_whole_whatever_the_order():
    f, p = view.Frames(), pieces(7, picture(1))
    random.Random(1).shuffle(p)
    out = [f.add(x) for x in p]
    assert out[:-1] == [None] * (len(p) - 1) and out[-1] == (7, picture(1))
    assert f.add(p[0]) is None                                        # a late copy


def test_a_frame_with_a_piece_missing_is_dropped_and_a_restart_is_noticed():
    f = view.Frames()
    for x in pieces(900, picture(1))[1:]:
        assert f.add(x) is None
    assert [f.add(x) for x in pieces(901, picture(2))][-1] == (901, picture(2)) and not f.parts
    assert [f.add(x) for x in pieces(0, picture(3))][-1] == (0, picture(3))
    assert f.add(b"something else") is None


class Xiao(threading.Thread):
    """Streams to whoever sent "set", and rests when it has heard nothing for `patience` seconds."""

    def __init__(self, patience=1.6):
        super().__init__(daemon=True)
        self.s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.s.bind(("127.0.0.1", 0))
        self.s.settimeout(0.02)
        self.port, self.patience, self.over, self.heard, self.rested = self.s.getsockname()[1], patience, False, [], False

    def run(self):
        to, last, i = None, 0.0, 0
        while not self.over:
            try:
                b, a = self.s.recvfrom(2048)
                self.heard.append(b.decode())
                last = time.monotonic()
                if b.startswith(b"set "):
                    to = (a[0], int(dict(x.split("=") for x in b.decode().split()[1:])["port"]))
            except socket.timeout:
                pass
            if to and time.monotonic() - last > self.patience:
                self.rested = True
            elif to:
                for x in pieces(i, picture(i)):
                    self.s.sendto(x, to)
                i += 1


@pytest.fixture
def xiao():
    x = Xiao()
    x.start()
    yield x
    x.over = True
    x.join(1)


def free_port():
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_the_example_asks_for_video_and_keeps_the_camera_awake(xiao):
    port, got, t0 = free_port(), [], time.monotonic()
    for done in view.receive("127.0.0.1", port, xiao.port, view.SETTINGS.replace(str(view.VIDEO), str(port))):
        got += [done] if done else []
        if time.monotonic() - t0 > 3.5:
            break
    assert len(got) > 50 and all(j == picture(i) for i, j in got)
    assert not xiao.rested and any(h.startswith("rx ") for h in xiao.heard)


def test_the_viewer_tells_the_xiao_that_it_is_there():
    """Without a word for 10 s the camera goes to rest (firmware 0.7.0): the viewer's picture froze after 10 s."""
    viewer, said, stop = load(ROOT / "host/tools/viewer.py"), [], threading.Event()
    t = threading.Thread(target=viewer.keep_awake, args=(stop, said.append, lambda: 41), kwargs=dict(period=0.05), daemon=True)
    t.start()
    time.sleep(0.4)
    stop.set()
    t.join(1)
    assert len(said) >= 3 and set(said) == {b"rx 41"}
