"""Write received frames to disk for later analysis (tools/record.py).

<stem>.mjpeg: the JPEGs back to back, as received (ffmpeg -f mjpeg reads it).
<stem>.raw.tsv: one row per frame: offset and size in the .mjpeg, frame id, device VSYNC time (us, device clock),
  host receive times (ns, CLOCK_MONOTONIC).
write_frames_tsv() turns the raw rows into <stem>.frames.tsv in the room cameras' format (stampfly-outside-in:
index, rtp, capture_time, arrival_time, keyframe; wall-clock seconds), with the frame id in the rtp column, the
VSYNC mapped through the clock fit as capture_time and the reassembly time as arrival_time.
"""
from pathlib import Path

RAW_HEADER = "offset\tsize\tframe_id\twidth\theight\tt_vsync_us\tt_rx_first_ns\tt_rx_done_ns"
FRAMES_HEADER = "index\trtp\tcapture_time\tarrival_time\tkeyframe"


class FrameLog:
    def __init__(self, stem):
        stem = Path(stem)
        self.jpg = open(stem.with_suffix(".mjpeg"), "wb")
        self.tsv = open(stem.with_suffix(".raw.tsv"), "w")
        self.tsv.write(RAW_HEADER + "\n")
        self.offset = 0
        self.n = 0

    def write(self, f):
        self.jpg.write(f.data)
        self.tsv.write(f"{self.offset}\t{len(f.data)}\t{f.frame_id}\t{f.width}\t{f.height}\t{f.t_vsync_us}\t"
                       f"{f.t_rx_first_ns}\t{f.t_rx_done_ns}\n")
        self.offset += len(f.data)
        self.n += 1

    def close(self):
        self.jpg.close()
        self.tsv.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def read_raw(path):
    rows = []
    with open(path) as fh:
        keys = next(fh).rstrip("\n").split("\t")
        for line in fh:
            rows.append(dict(zip(keys, map(int, line.rstrip("\n").split("\t")))))
    return rows


def write_frames_tsv(raw, out, clock, mono_to_wall_ns):
    """clock: {"a", "b"} with host_mono_ns = a * dev_us + b (control.fit_clock), or None if the fit failed.
    mono_to_wall_ns: time.time_ns() - time.monotonic_ns(), sampled on the recording host."""
    with open(out, "w") as fh:
        fh.write(FRAMES_HEADER + "\n")
        for i, r in enumerate(read_raw(raw)):
            cap = "" if clock is None else \
                f"{(clock['a'] * r['t_vsync_us'] + clock['b'] + mono_to_wall_ns) / 1e9:.6f}"
            arr = f"{(r['t_rx_done_ns'] + mono_to_wall_ns) / 1e9:.6f}"
            fh.write(f"{i}\t{r['frame_id']}\t{cap}\t{arr}\t1\n")
