"""Telemetry to the browser visualiser (host/sfa/vizserver.py)."""
import json
import os
import sys
import time
from types import SimpleNamespace

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from sfa.vizserver import RateMeter, VizServer, telem_message  # noqa: E402

from websockets.sync.client import connect  # noqa: E402


def telem(**kw):
    base = dict(att=[0.1, -0.2, 0.3], pos=[1.0, 2.0, -0.5], vel=[0.1, 0.0, 0.0], battery_mv=4120, battery_pct=91,
                state_name="FLYING", mode_name="POS_HOLD", tof_bottom_mm=543, flags=3, rssi=-35, cmd_age_ms=12,
                guid_mode=1, motor=(500, 510, 520, 530), armed=True)
    base.update(kw)
    return SimpleNamespace(**base)


def test_message_carries_attitude_in_radians_and_the_flight_state():
    m = telem_message(telem(), hz=50, link=True)
    assert m["type"] == "telemetry" and m["link"] is True and m["hz"] == 50
    assert (m["roll"], m["pitch"], m["yaw"]) == (0.1, -0.2, 0.3)
    assert m["voltageMv"] == 4120 and m["batteryPct"] == 91
    assert m["state"] == "FLYING" and m["mode"] == "POS_HOLD" and m["guidMode"] == 1 and m["armed"] is True
    assert m["tofM"] == 0.543 and m["pos"] == [1.0, 2.0, -0.5] and m["motor"] == [500, 510, 520, 530]
    assert m["flags"] == 3 and m["rssi"] == -35 and m["cmdAgeMs"] == 12
    json.dumps(m)  # must be serialisable as is


def test_invalid_tof_is_null_and_nonfinite_numbers_become_null():
    m = telem_message(telem(tof_bottom_mm=0, att=[float("nan"), 0.0, 0.0]), hz=0, link=False)
    assert m["tofM"] is None and m["roll"] is None
    assert "NaN" not in json.dumps(m)


def test_rate_meter_counts_frames_per_second_window():
    r = RateMeter(window_s=1.0)
    for i in range(50):
        r.tick(10.0 + i * 0.02)
    assert r.hz(11.0) == 50
    assert r.hz(12.5) == 0  # nothing in the last second


def test_server_sends_the_latest_on_connect_and_then_every_publish():
    srv = VizServer(host="127.0.0.1", port=0)
    srv.start()
    try:
        srv.publish({"type": "telemetry", "n": 1})
        with connect(f"ws://127.0.0.1:{srv.port}") as ws:
            assert json.loads(ws.recv(timeout=2)) == {"type": "telemetry", "n": 1}
            srv.publish({"type": "telemetry", "n": 2})
            assert json.loads(ws.recv(timeout=2))["n"] == 2
            srv.publish({"type": "statustext", "text": "hello"})
            assert json.loads(ws.recv(timeout=2))["text"] == "hello"
    finally:
        srv.stop()


def test_a_slow_or_gone_client_does_not_block_publish():
    srv = VizServer(host="127.0.0.1", port=0)
    srv.start()
    try:
        with connect(f"ws://127.0.0.1:{srv.port}"):
            pass  # connects, then goes away
        t0 = time.monotonic()
        for i in range(500):
            srv.publish({"type": "telemetry", "n": i})
        assert time.monotonic() - t0 < 0.5
    finally:
        srv.stop()


class FakeServer:
    def __init__(self):
        self.sent = []

    def publish(self, m):
        self.sent.append(m)


def test_feed_publishes_every_frame_with_the_rate_and_marks_the_link_lost_after_1s():
    from sfa.vizserver import Feed
    srv = FakeServer()
    feed = Feed(srv)
    for i in range(50):
        feed.on_telem(telem(), now=100.0 + i * 0.02)
    assert len(srv.sent) == 50 and srv.sent[-1]["link"] is True and srv.sent[-1]["hz"] == 50
    feed.refresh(now=100.98 + 0.5)
    assert len(srv.sent) == 50  # still fresh: nothing extra
    feed.refresh(now=100.98 + 1.5)
    assert srv.sent[-1]["link"] is False and srv.sent[-1]["hz"] == 0


def test_feed_refresh_before_any_frame_sends_nothing():
    from sfa.vizserver import Feed
    srv = FakeServer()
    Feed(srv).refresh(now=5.0)
    assert srv.sent == []
