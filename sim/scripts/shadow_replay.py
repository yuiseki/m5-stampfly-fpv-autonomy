#!/usr/bin/env python3
"""Shadow mode offline: run the FPV student on a XIAO recording (host/tools/record.py) instead of live frames.

    python scripts/shadow_replay.py <recording dir> --out-csv shadow.csv [--out-video shadow.mp4]

The recording dir holds xiao/xiao.mjpeg, xiao/xiao.raw.tsv and xiao/xiao.frames.tsv (host/xcam/record.py), or
those files directly. The replay is what fly_policy.py --shadow would have logged had the frames been forwarded to
it: the same PolicyPhase (runner.py) steps every 20 ms on a clock that starts at the first frame's arrival; at each
step it takes the newest frame that had arrived by then, decoded and area-downscaled to the policy input
(deploy.policy_image), with the capture time taken as arrival minus timing.camera_latency, as ForwardedFrames does.
Hover throttle 0.5 (fly_policy's --hover-throttle), no speed limit (no telemetry), and no frame-age stop: a stall
is logged in frame_age instead of ending the run.

CSV: one row per policy step: t (s from the first frame's arrival), frame (index in the recording), frame_age (s,
step time minus the frame's capture time), stick_thr, stick_roll, stick_pitch, stick_yaw.
Video (optional): every recorded frame at 640x480 with the sticks in force when it arrived, as bars and numbers.
"""
import argparse
import csv
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import imageio_ffmpeg
import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "sim"))
from stampfly_fpv import config  # noqa: E402
from stampfly_fpv.deploy import StudentPilot, policy_image  # noqa: E402
from stampfly_fpv.runner import PolicyPhase  # noqa: E402

STEP = 0.02
HOVER_THROTTLE = 0.5
FIELDS = ["t", "frame", "frame_age", "stick_thr", "stick_roll", "stick_pitch", "stick_yaw"]
VIDEO_MAX_BYTES = 25 * 1024 * 1024


def find_stem(rec):
    """The <stem> of a record.py recording: <rec>/xiao/xiao or <rec>/<name> with <name>.mjpeg beside it."""
    rec = Path(rec)
    for d in (rec / "xiao", rec):
        m = sorted(d.glob("*.mjpeg"))
        if m:
            return m[0].with_suffix("")
    raise FileNotFoundError(f"no .mjpeg in {rec} or {rec / 'xiao'}")


def read_tsv(path):
    with open(path) as fh:
        keys = next(fh).rstrip("\n").split("\t")
        return [dict(zip(keys, line.rstrip("\n").split("\t"))) for line in fh if line.strip()]


class Recording:
    """The frames of a recording: arrival times (wall s, as forwarded live) and the JPEG bytes by index."""

    def __init__(self, rec):
        stem = find_stem(rec)
        raw = read_tsv(stem.with_suffix(".raw.tsv"))
        frames = read_tsv(Path(str(stem) + ".frames.tsv"))
        if len(raw) != len(frames):
            raise ValueError(f"{len(raw)} rows in raw.tsv, {len(frames)} in frames.tsv")
        self.offset = np.array([int(r["offset"]) for r in raw], np.int64)
        self.size = np.array([int(r["size"]) for r in raw], np.int64)
        self.frame_id = np.array([int(r["frame_id"]) for r in raw], np.int64)
        self.arrival = np.array([float(r["arrival_time"]) for r in frames])
        self.mjpeg = open(stem.with_suffix(".mjpeg"), "rb")

    def __len__(self):
        return len(self.arrival)

    def decode(self, i):
        """BGR uint8, or None when the JPEG does not decode."""
        self.mjpeg.seek(int(self.offset[i]))
        b = self.mjpeg.read(int(self.size[i]))
        try:
            return cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR)
        except cv2.error:
            return None

    def close(self):
        self.mjpeg.close()


class ReplayFrames:
    """ForwardedFrames' take() on a recording: set `now`, then take() gives the newest frame that arrived since the
    last take() (frames in between are skipped, as the live intake overwrites them)."""

    def __init__(self, recording, size, latency):
        self.rec, self.size, self.latency = recording, size, latency
        self.now = -np.inf
        self.next = 0                       # first frame not yet seen
        self.received = self.bad = 0

    def take(self):
        j = int(np.searchsorted(self.rec.arrival, self.now, side="right"))   # frames [next, j) have arrived
        if j <= self.next:
            return None
        first, self.next = self.next, j
        self.received += j - first
        for i in range(j - 1, first - 1, -1):   # the newest new one that decodes; a bad one is dropped, as live
            bgr = self.rec.decode(i)
            if bgr is not None:
                return self.rec.arrival[i] - self.latency, i, policy_image(bgr, self.size)
            self.bad += 1
        return None


def replay(recording, pilot, latency, hover=HOVER_THROTTLE):
    """Rows (t, frame, frame_age, thr, roll, pitch, yaw) for every 20 ms step from the first frame's arrival to the
    last one's, and the ReplayFrames used."""
    frames = ReplayFrames(recording, pilot.size, latency)
    phase = PolicyPhase(pilot, frames, hover, float("inf"), float("inf"), max_frame_age=float("inf"), send=False)
    telem = SimpleNamespace(pos=[0.0, 0.0, 0.0], vel=[0.0, 0.0, 0.0])
    t0 = recording.arrival[0]
    rows = []
    for k in range(int((recording.arrival[-1] - t0) / STEP) + 1):
        now = t0 + k * STEP
        frames.now = now
        kind, out, info = phase.step(now, telem)
        if kind != "sticks":                # only before the first frame, which cannot happen from t0 on
            continue
        rows.append((k * STEP, info["frame_id"], info["frame_age"], *out))
    return rows, frames


def write_csv(rows, path):
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(FIELDS)
        for t, i, age, *s in rows:
            w.writerow([f"{t:.3f}", i, f"{age:.4f}"] + [f"{v:.4f}" for v in s])


def draw_overlay(img, t, sticks, frame):
    """Sticks as horizontal bars (throttle 0..1 from the left, the others -1..1 from the centre) and the time."""
    h, w = img.shape[:2]
    x0, y0, bw, bh, gap = 10, h - 4 * 26 - 8, 200, 18, 26
    cv2.rectangle(img, (0, y0 - 8), (x0 + bw + 150, h), (0, 0, 0), -1)
    names = ("thr", "roll", "pitch", "yaw")
    for k, (name, v) in enumerate(zip(names, sticks)):
        y = y0 + k * gap
        cv2.rectangle(img, (x0, y), (x0 + bw, y + bh), (90, 90, 90), 1)
        if k == 0:
            a, b = x0, x0 + int(round(np.clip(v, 0, 1) * bw))
        else:
            c = x0 + bw // 2
            a, b = sorted((c, c + int(round(np.clip(v, -1, 1) * bw / 2))))
            cv2.line(img, (c, y), (c, y + bh), (200, 200, 200), 1)
        cv2.rectangle(img, (a, y + 2), (max(b, a + 1), y + bh - 2), (0, 200, 255), -1)
        cv2.putText(img, f"{name} {v:+.2f}", (x0 + bw + 8, y + bh - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (255, 255, 255), 1, cv2.LINE_AA)
    cv2.rectangle(img, (0, 0), (220, 30), (0, 0, 0), -1)
    cv2.putText(img, f"t {t:7.2f} s  #{frame}", (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1,
                cv2.LINE_AA)
    return img


def write_video(recording, rows, path, fps_keep=None, crf=26):
    """Every recorded frame (or every n-th, to fit VIDEO_MAX_BYTES) with the sticks of the latest step at or
    before its arrival. Encodes with libx264 at the recording's mean frame rate; retries with fewer frames or a
    higher CRF if the file is too large."""
    t_steps = np.array([r[0] for r in rows])
    sticks = np.array([r[3:] for r in rows], np.float32)
    t0 = recording.arrival[0]
    span = recording.arrival[-1] - t0
    fps = (len(recording) - 1) / span if span > 0 else 10.0
    for every, crf_try in ((1, crf), (1, crf + 4), (2, crf + 4), (3, crf + 6)):
        out_fps = fps / every
        ff = imageio_ffmpeg.get_ffmpeg_exe()
        p = subprocess.Popen([ff, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", "640x480",
                              "-r", f"{out_fps:.3f}", "-i", "-", "-c:v", "libx264", "-preset", "medium",
                              "-crf", str(crf_try), "-pix_fmt", "yuv420p", str(path)], stdin=subprocess.PIPE)
        for i in range(0, len(recording), every):
            t = recording.arrival[i] - t0
            k = max(int(np.searchsorted(t_steps, t, side="right")) - 1, 0)
            bgr = recording.decode(i)
            img = np.zeros((480, 640, 3), np.uint8) if bgr is None else cv2.resize(bgr, (640, 480))
            p.stdin.write(draw_overlay(img, t, sticks[k], i).tobytes())
        p.stdin.close()
        if p.wait() != 0:
            raise RuntimeError("ffmpeg failed")
        if Path(path).stat().st_size <= VIDEO_MAX_BYTES:
            return every, crf_try
    return every, crf_try


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("recording", help="a record.py recording dir (holding xiao/xiao.mjpeg or *.mjpeg)")
    ap.add_argument("--student", default=str(REPO / "sim" / "checkpoints" / "student_slow" / "student.pkl"))
    ap.add_argument("--out-csv", required=True)
    ap.add_argument("--out-video", default=None)
    a = ap.parse_args(argv)
    cfg = config.load()
    pilot = StudentPilot(a.student, cfg)
    rec = Recording(a.recording)
    try:
        rows, frames = replay(rec, pilot, cfg["timing"]["camera_latency"])
        write_csv(rows, a.out_csv)
        print(f"{len(rows)} policy steps over {rows[-1][0]:.1f} s, frames arrived {frames.received}, "
              f"undecodable {frames.bad}, max frame age {max(r[2] for r in rows) * 1000:.0f} ms", flush=True)
        if a.out_video:
            every, crf = write_video(rec, rows, a.out_video)
            print(f"video: every {every} frame(s), crf {crf}, {Path(a.out_video).stat().st_size / 1e6:.1f} MB")
    finally:
        rec.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
