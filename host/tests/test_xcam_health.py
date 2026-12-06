import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from xcam.health import RxReporter, camera_status  # noqa: E402
from xcam.receivers import sender_restarted  # noqa: E402

UP = dict(fw="0.7.0", cam="up", mode="udps", cam_stage="ok", cam_err="ESP_OK", cam_attempts=1, cam_fail=0,
          sccb_sda=1, sccb_scl=1, reset=1)


def test_a_streaming_camera_needs_no_line():
    assert camera_status(UP) is None


def test_a_camera_that_is_down_says_why_with_what_was_measured():
    s = camera_status(UP | dict(cam="down", cam_stage="sccb_no_ack", cam_err="ESP_ERR_NOT_SUPPORTED", cam_attempts=42,
                                cam_fail=42, cam_why="no sensor answers on SCCB (lines idle high)"))
    assert s.startswith("XIAO CAMERA DOWN: no sensor answers on SCCB")
    assert "sccb_no_ack" in s and "42 failed of 42" in s and "sda=1 scl=1" in s and "retries" in s


def test_stopped_stream_old_firmware_and_silence_are_told_apart():
    assert "mode=stop" in camera_status(UP | dict(mode="stop"))
    assert "0.6.1" in camera_status(dict(fw="0.6.1", mode="udps"))
    assert camera_status(None).startswith("no hello")
    assert camera_status(UP | dict(cam="idle")).startswith("XIAO is idle")


def test_rx_reporter_sends_the_last_frame_id_once_a_period():
    sent = []
    r = RxReporter(sent.append, period=1.0)
    assert r.tick(10.0, None) and not r.tick(10.5, 7) and r.tick(11.0, 7) and not r.tick(11.2, 8)
    assert sent == [b"rx 4294967295", b"rx 7"]


def test_a_frame_id_far_behind_means_the_sender_restarted():
    assert sender_restarted(3, 5000) and sender_restarted(0, 201)
    assert not sender_restarted(4990, 5000) and not sender_restarted(5001, 5000) and not sender_restarted(0, -1)
