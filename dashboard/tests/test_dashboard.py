"""The dashboard's picture and its state, without a screen or hardware."""
import math
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from dashboard import draw as drawing, inputs, layout, model as state, screensaver  # noqa: E402

D = SimpleNamespace(**{k: v for m in (layout, state, screensaver, drawing, inputs) for k, v in vars(m).items() if not k.startswith("__")})


def telem(**kw):
    return SimpleNamespace(**dict(dict(state_name="FLYING", mode_name="POS_HOLD", armed=True, rssi=-50, battery_mv=3940, tof_bottom_mm=730,
                                       motor=(900, 700, 880, 720), vel=[0.1, 0.0, 0.0], att=[0.0, 0.0, 0.0]), **kw))


@pytest.fixture
def model():
    m = D.Model(clock=lambda: m.now)
    m.now = 100.0
    return m


def test_rates_and_what_counts_as_gone(model):
    for i in range(100):
        model.now = 100 + 0.02 * i
        model.on_telem(telem())
    s = model.snapshot()
    assert s.telem_rate == pytest.approx(50, abs=1) and s.telem is not None and s.jpeg is None and s.fps == 0
    assert s.history[-1][1:] == (0.73, 360)
    model.now += 1.5
    assert model.snapshot().telem is None


def test_the_history_covers_the_charts_span_only(model):
    for i in range(100):
        model.now = 100.0 + i
        model.on_telem(telem())
    assert model.snapshot().history[0][0] >= model.now - D.SPAN


@pytest.mark.parametrize("t", [None, telem(), telem(att=[math.pi, 1.5, -3.0], motor=(1000, 0, 1000, 0), tof_bottom_mm=9000, battery_mv=0),
                               telem(state_name="ARMED_GROUND")])
@pytest.mark.parametrize("video", [False, True])
def test_every_state_can_be_drawn(model, t, video):
    if t:
        model.on_telem(t)
        model.now += 0.02
        model.on_telem(t)
    im = D.draw(model.snapshot(), np.full((480, 640, 3), 200, np.uint8) if video else None)
    assert im.shape == (D.H, D.W, 3) and im.dtype == np.uint8 and im[D.VH:, :240].max() > 100
    assert (im[20:60, 20:60].mean() > 150) == video


def test_the_horizon_tilts_and_moves_like_the_view(model):
    def horizon(att):
        model.on_telem(telem(att=att))
        im = D.draw(model.snapshot(), np.zeros((480, 640, 3), np.uint8))[:D.VH, :D.VW]
        ys, xs = np.nonzero((im == D.GOOD).all(2))
        return [ys[abs(xs - (D.VW / 2 + d)) < 8].mean() for d in (-100, 100)]
    left, right = horizon([0.0, 0.2, 0.0])
    assert left == pytest.approx(right, abs=1) and left > D.VH / 2          # nose up: the horizon lies lower in the view
    left, right = horizon([0.2, 0.0, 0.0])
    assert right < left                                                     # right side down: the horizon rises to the right


def test_battery_colours_follow_the_flight_limits():
    assert [D.battery_color(v) for v in (3.3, 3.6, 3.9)] == [D.BAD, D.WARN, D.GOOD]


def test_usb_power_is_not_shown_as_an_empty_battery(model):
    model.on_telem(telem(battery_mv=1680))
    im = D.draw(model.snapshot(), None)
    assert not (im[70:120, D.VW:] == D.BAD).all(2).any()


def news(t_telem=-1e9, t_image=-1e9):
    return SimpleNamespace(t_telem=t_telem, t_image=t_image)


def test_the_screensaver_starts_after_five_minutes_without_any_news():
    s = D.Saver(300.0, now=0.0)
    assert not s.active(299.0, news()) and s.active(300.0, news())
    assert not D.Saver(0.0, now=0.0).active(1e6, news())                    # 0 turns it off


@pytest.mark.parametrize("kind", ["t_telem", "t_image"])
def test_telemetry_or_video_ends_it_at_once_and_holds_it_off(kind):
    s = D.Saver(300.0, now=0.0)
    assert s.active(400.0, news())
    assert not s.active(400.1, news(**{kind: 400.05}))
    assert not s.active(700.0, news(**{kind: 400.05})) and s.active(700.1, news(**{kind: 400.05}))


def test_a_touch_ends_it_for_another_five_minutes():
    s = D.Saver(300.0, now=0.0)
    assert s.active(400.0, news())
    s.touch(400.0)
    assert not s.active(699.0, news()) and s.active(700.0, news())


def test_the_snapshot_tells_when_the_last_news_came(model):
    model.on_telem(telem())
    model.now += 500
    model.on_jpeg(b"x")
    s = model.snapshot()
    assert s.telem is None and (s.t_telem, s.t_image) == (100.0, 600.0)


def test_the_logo_stays_on_the_screen_and_changes_colour_at_each_wall(tmp_path):
    s, seen, places = D.Saver(300.0, now=0.0, logo=str(tmp_path / "none.png")), set(), set()
    for i in range(3000):
        color = s.color
        vx, vy = s.vx, s.vy
        im = s.draw(i / 30.0)
        x, y = int(s.x), int(s.y)
        assert im.shape == (D.H, D.W, 3)
        assert 0 <= s.x <= D.W - D.LOGO_W and 0 <= s.y <= D.H - D.LOGO_H
        assert np.count_nonzero(im[y:y + D.LOGO_H, x:x + D.LOGO_W].any(2)) > 200
        assert not (im[:y].any() or im[y + D.LOGO_H:].any() or im[y:y + D.LOGO_H, :x].any() or im[y:y + D.LOGO_H, x + D.LOGO_W:].any())
        assert (s.color != color) == ((s.vx, s.vy) != (vx, vy))
        seen.add(s.color)
        places.add((x, y))
    assert len(seen) == len(D.LOGO_COLORS) and len(places) > 1000
    s.draw(5000.0)                                                          # a long pause does not throw it off the screen
    assert 0 <= s.x <= D.W - D.LOGO_W and 0 <= s.y <= D.H - D.LOGO_H


def test_the_logos_shape_is_the_alpha_of_the_picture(tmp_path):
    import cv2
    rgba = np.zeros((60, 100, 4), np.uint8)                                 # black on transparent, like the usual logo file
    rgba[:, :50, 3] = 255
    cv2.imwrite(str(tmp_path / "logo.png"), rgba)
    mask = D.load_logo(str(tmp_path / "logo.png"))
    assert mask.shape == (D.LOGO_H, D.LOGO_W) and mask[:, :60].min() > 250 and mask[:, 80:].max() < 5


def test_only_a_touchscreen_counts_as_touch(tmp_path):
    for name, key in (("event0", "10000000000000 0"), ("event1", "400 0 0 0 0 0"), ("event2", "ffffc000000000 3ff 0 400000320fc200 1 0"), ("event3", "0")):
        d = tmp_path / name / "device" / "capabilities"
        d.mkdir(parents=True)
        (d / "key").write_text(key + "\n")
    assert D.touch_devices(tmp_path) == ["/dev/input/event1"]


def test_the_demo_needs_no_hardware():
    model, stop = D.Model(), threading.Event()
    threads = [threading.Thread(target=f, args=a, daemon=True) for f, a in
               ((D.demo, (model, stop)), (D.play, (model, ROOT / "docs/images/sim/gate-corners.gif", stop)))]
    for t in threads:
        t.start()
    time.sleep(1.5)
    s = model.snapshot()
    stop.set()
    for t in threads:
        t.join(2)
    assert s.telem.state_name == "DEMO" and s.telem_rate > 20 and s.fps > 2 and s.jpeg[:2] == b"\xff\xd8"
    assert D.draw(s, np.zeros((480, 640, 3), np.uint8)).shape == (D.H, D.W, 3)


def test_it_shows_what_a_flight_tool_passes_on_without_the_bridge():
    """A flight tool on the same computer owns the bridge's serial port. It passes every telemetry frame on as it came, and the
    dashboard shows that: nobody has to look away from the screen to fly."""
    import struct
    from sfa import proto
    from sfa.passon import pass_on
    body = proto.MAGIC + bytes([proto.VERSION, proto.T_TELEM]) + proto._TELEM.pack(
        7, 1000, 5, 3, proto.TF_FLYING | proto.TF_ARMED, 80, 3900, 0, 5, *([0.0] * 15), 640, 0, 0, 0, 0, -50,
        0, 0, 0, 0.0, 0.0, 0.0, 0.0, 0, 0, 0, 0, 0.0, 0.0, 0, 0.0, 0.0, 0.0, 0.0, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0)[:-2]
    raw = body + struct.pack("<H", proto.crc16(body))
    model, stop, seen = D.Model(), threading.Event(), []
    t = threading.Thread(target=D.read_passed_on, args=(model, "127.0.0.1:45612", stop), daemon=True)
    t.start()
    time.sleep(0.2)
    send = pass_on("127.0.0.1:45612", then=seen.append)
    for _ in range(5):
        send(proto.parse(raw))
        send(SimpleNamespace(raw=b"not a frame"))                      # rubbish on the port is not shown, and stops nothing
        time.sleep(0.02)
    time.sleep(0.2)
    s = model.snapshot()
    stop.set()
    t.join(2)
    assert s.telem.tof_bottom_mm == 640 and s.telem.state_name == proto.FLIGHT_STATES[5] and s.telem_rate >= 2
    assert len(seen) == 10 and "flight tool" in s.bridge               # and the tool's own listener still gets every frame
    pass_on("127.0.0.1:9", then=None)(proto.parse(raw))                # nobody listening: the flight goes on
