"""Recording the stream to disk (xcam/record.py): python3 -m pytest host/tests -q"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from xcam.receivers import Frame  # noqa: E402
from xcam.record import FrameLog, read_raw, write_frames_tsv  # noqa: E402


def frame(fid, data, vsync_us, rx_ns):
    return Frame(fid, 1, 320, 240, data, vsync_us, 100, 200, 0, rx_ns - 3_000_000, rx_ns)


def test_frame_log_appends_jpegs_and_keeps_their_offsets(tmp_path):
    jpgs = [b"\xff\xd8" + bytes([i]) * (10 + i) + b"\xff\xd9" for i in range(3)]
    with FrameLog(tmp_path / "xiao") as log:
        for i, j in enumerate(jpgs):
            log.write(frame(10 + i, j, 1_000_000 + 25_000 * i, 5_000_000_000 + 25_000_000 * i))
    rows = read_raw(tmp_path / "xiao.raw.tsv")
    assert [r["frame_id"] for r in rows] == [10, 11, 12]
    blob = (tmp_path / "xiao.mjpeg").read_bytes()
    assert [blob[r["offset"]:r["offset"] + r["size"]] for r in rows] == jpgs


def test_frames_tsv_maps_device_vsync_to_wall_clock(tmp_path):
    with FrameLog(tmp_path / "xiao") as log:
        log.write(frame(7, b"\xff\xd8x\xff\xd9", 2_000_000, 9_030_000_000))
    # host_ns = 1000 * dev_us + 7e9: vsync 2 s on the device = 9.000 s host monotonic
    clock = {"a": 1000.0, "b": 7e9}
    mono_to_wall_ns = 1_700_000_000_000_000_000
    write_frames_tsv(tmp_path / "xiao.raw.tsv", tmp_path / "xiao.frames.tsv", clock, mono_to_wall_ns)
    lines = (tmp_path / "xiao.frames.tsv").read_text().splitlines()
    assert lines[0] == "index\trtp\tcapture_time\tarrival_time\tkeyframe"  # a common per-frame timing format
    idx, fid, cap, arr, key = lines[1].split("\t")
    assert (idx, fid, key) == ("0", "7", "1")
    assert abs(float(cap) - 1_700_000_009.000) < 1e-6
    assert abs(float(arr) - 1_700_000_009.030) < 1e-6


def test_frames_tsv_without_a_clock_fit_leaves_capture_empty(tmp_path):
    with FrameLog(tmp_path / "xiao") as log:
        log.write(frame(1, b"\xff\xd8\xff\xd9", 1, 2_000_000_000))
    write_frames_tsv(tmp_path / "xiao.raw.tsv", tmp_path / "xiao.frames.tsv", None, 0)
    _, _, cap, arr, _ = (tmp_path / "xiao.frames.tsv").read_text().splitlines()[1].split("\t")
    assert cap == "" and abs(float(arr) - 2.0) < 1e-9


def test_clock_collect_gives_up_after_consecutive_misses():
    from xcam.control import ClockSync

    class Gone:  # a XIAO whose battery was pulled: every ping times out
        calls = 0

        def ping(self):
            Gone.calls += 1
            return None

    s = ClockSync(Gone())
    assert s.collect(60, period_s=0, max_misses=3) == 0
    assert Gone.calls == 3
