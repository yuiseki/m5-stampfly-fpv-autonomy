"""The relay hands frames on, reports to the XIAO, and writes nothing."""
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

spec = importlib.util.spec_from_file_location("relay", Path(__file__).resolve().parents[1] / "tools" / "relay.py")
R = importlib.util.module_from_spec(spec)
spec.loader.exec_module(R)


def test_frames_are_handed_on_and_the_last_one_is_reported():
    sent, told = [], []
    r = R.Relay(lambda t, i, d: sent.append((i, d)), lambda b, ip: told.append((b, ip)))
    r.tick(0.0)
    assert told == []                                      # no address yet: nobody to tell
    r.on_hello(json.dumps({"ip": "192.0.2.7"}).encode())
    r.on_frame(SimpleNamespace(frame_id=41, data=b"jpeg", t_vsync_us=5_000_000))
    r.tick(5.0)
    assert sent == [(41, b"jpeg")] and told == [(b"rx 41", "192.0.2.7")] and r.n == 1


def test_a_broken_hello_is_ignored_and_a_new_address_is_taken():
    r = R.Relay(None, None)
    for b in (b"\xff", b"[]", b"{}"):
        r.on_hello(b)
    assert r.ip is None
    for ip in ("192.0.2.7", "192.0.2.8"):
        r.on_hello(json.dumps({"ip": ip}).encode())
    assert r.ip == "192.0.2.8"
