"""How late the camera's pictures reach the flight tool, as measured. The Wi-Fi holds them up: usually 31 ms from being taken to being
complete, but in 240 s of real flights nothing came for more than 0.1 s 67 times and for more than 0.2 s 18 times, and then
everything at once. Hardly a picture is lost. A constant delay has none of this.

configs/measured/picture_delays.txt has one line per real flight (25, 2026-12-27 to 29): the delay of every picture [ms], the least of a
flight taken as 24.5; -1: it never came."""
from pathlib import Path

import numpy as np

MEASURED = Path(__file__).resolve().parents[1] / "configs" / "measured" / "picture_delays.txt"
# [s] for one picture on the Raspberry Pi 5: decoding, in a thread of its own while the last picture is still looked at; corners and filter.
# With these two both the age of the pictures and their number per second are the real ones
DECODE, WORK = 0.007, 0.031


def measured(path=MEASURED):
    """[s] the delays of all flights in a row; negative: lost."""
    d = np.array([float(x) for x in Path(path).read_text().split()])
    return np.where(d < 0, -1.0, d / 1000.0)


class PictureQueue:
    """Picture i is taken at i / fps and comes `delays[start + i]` later (not before the one in front of it). One look at a time, `work` long,
    always at the newest that is there: what gate_tracker.GateTracker does with runner.ForwardedFrames."""

    def __init__(self, delays, fps=41.0, work=WORK, start=0, decode=0.0):
        self.delays, self.fps, self.work, self.start, self.decode = np.asarray(delays, float), fps, work, start, decode
        self.i, self.came = 0, 0.0            # the next picture to arrive; when the last one did
        self.free = 0.0                       # when the last look was over
        self.received = 0

    def _next(self):
        """When the next picture that is not lost is there, decoded."""
        while (d := self.delays[(self.start + self.i) % len(self.delays)]) < 0:
            self.i += 1
        return max(self.came, self.i / self.fps + d + self.decode)

    def done(self, now):
        """The pictures whose look was over since the last call, up to `now`."""
        out = []
        while True:
            begin, newest = max(self.free, self._next()), None
            if begin + self.work > now + 1e-9:
                return out
            while (t := self._next()) <= begin + 1e-9:
                newest, self.came = self.i, t
                self.i += 1
                self.received += 1
            self.free = begin + self.work
            out.append(newest)
