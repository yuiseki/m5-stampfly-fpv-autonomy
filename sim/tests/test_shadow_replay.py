"""scripts/shadow_replay.py on a tiny synthetic record.py recording: the CSV has one row per 20 ms step and sticks
in the firmware's ranges, and the video is written."""
import csv
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import shadow_replay  # noqa: E402

RAW_HEADER = "offset\tsize\tframe_id\twidth\theight\tt_vsync_us\tt_rx_first_ns\tt_rx_done_ns"
FRAMES_HEADER = "index\trtp\tcapture_time\tarrival_time\tkeyframe"


def make_recording(root, n=12, dt=0.024, t0=1796633975.0):
    """n VGA JPEGs (a moving square) in record.py's layout: <root>/xiao/xiao.{mjpeg,raw.tsv,frames.tsv}."""
    d = root / "xiao"
    d.mkdir(parents=True)
    raw, fr, off = [RAW_HEADER], [FRAMES_HEADER], 0
    with open(d / "xiao.mjpeg", "wb") as fh:
        for i in range(n):
            img = np.full((480, 640, 3), 60, np.uint8)
            cv2.rectangle(img, (100 + 20 * i, 120), (300 + 20 * i, 320), (40, 200, 230), 25)
            b = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()
            fh.write(b)
            t_arr = t0 + i * dt
            raw.append(f"{off}\t{len(b)}\t{i}\t0\t0\t{i * 24000}\t{int(t_arr * 1e9) - 5000000}\t{int(t_arr * 1e9)}")
            fr.append(f"{i}\t{i}\t{t_arr - 0.027:.6f}\t{t_arr:.6f}\t1")
            off += len(b)
    (d / "xiao.raw.tsv").write_text("\n".join(raw) + "\n")
    (d / "xiao.frames.tsv").write_text("\n".join(fr) + "\n")
    return n, dt


def test_shadow_replay_csv_and_video(tmp_path):
    n, dt = make_recording(tmp_path / "rec")
    out_csv, out_mp4 = tmp_path / "shadow.csv", tmp_path / "shadow.mp4"
    assert shadow_replay.main([str(tmp_path / "rec"), "--out-csv", str(out_csv), "--out-video", str(out_mp4)]) == 0

    rows = list(csv.DictReader(open(out_csv)))
    assert list(rows[0].keys()) == shadow_replay.FIELDS
    assert len(rows) == int((n - 1) * dt / shadow_replay.STEP) + 1
    t = np.array([float(r["t"]) for r in rows])
    assert np.allclose(np.diff(t), shadow_replay.STEP, atol=1e-3)
    frame = np.array([int(r["frame"]) for r in rows])
    assert frame[0] == 0 and np.all(np.diff(frame) >= 0) and frame.max() <= n - 1
    age = np.array([float(r["frame_age"]) for r in rows])
    assert np.all(age >= 0.027 - 1e-6) and np.all(age < 0.027 + dt + 1e-3)   # latency plus at most one interval
    thr = np.array([float(r["stick_thr"]) for r in rows])
    assert np.all((thr >= 0) & (thr <= 1))
    for k in ("stick_roll", "stick_pitch", "stick_yaw"):
        v = np.array([float(r[k]) for r in rows])
        assert np.all(np.isfinite(v)) and np.all((v >= -1) & (v <= 1))
    assert out_mp4.stat().st_size > 0
