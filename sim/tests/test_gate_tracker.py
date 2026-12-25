"""The live tracker on made-up flights: frames and telemetry as they arrive."""
from types import SimpleNamespace

import numpy as np

from stampfly_fpv.gate_tracker import GateTracker
from test_gate_filter import CFG, Flight


class Frames:
    def __init__(self):
        self.new = None

    def take(self):
        f, self.new = self.new, None
        return f


def _fly(end, every=1):
    """Run a Flight through the tracker; the 'image' carries the capture time and the finder makes the corners."""
    fl, fr, now = Flight(seed=0), Frames(), [0.0]
    find = lambda img: (lambda uv, use: (uv, use.astype(float)))(*fl.corners(float(img)))      # noqa: E731
    tr = GateTracker(CFG, find, fr, clock=lambda: now[0])
    k = 0
    while now[0] < end:
        m = fl.telemetry(now[0])
        tr.telemetry(SimpleNamespace(att=m["att"], vel=m["vel"], pos=[0, 0, -m["height"]]))
        while (k + 1) / 41 + 0.03 <= now[0]:
            k += 1
            if k % every == 0:
                fr.new = (k / 41, k, k / 41)
                assert tr.look()
        now[0] += 0.02
    return tr, fl, now[0]


def test_tracks_the_position_live():
    tr, fl, t = _fly(5.0)
    assert np.linalg.norm(tr.state().p - fl.truth(t)[0]) < 0.03 and tr.n > 150


def test_every_third_frame_is_enough():
    """A computer that manages only 14 frames a second."""
    tr, fl, t = _fly(5.0, every=3)
    assert np.linalg.norm(tr.state().p - fl.truth(t)[0]) < 0.05


def test_no_position_before_it_has_found_the_gate():
    tr = GateTracker(CFG, None, Frames(), clock=lambda: 0.0)
    assert tr.state() is None and not tr.look()
