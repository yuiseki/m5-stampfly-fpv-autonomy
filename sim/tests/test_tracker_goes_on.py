"""One picture that the arithmetic fails on does not end the thread that knows where the vehicle is."""
import time
from types import SimpleNamespace

import numpy as np

from stampfly_fpv import config
from stampfly_fpv.gate_tracker import GateTracker


def test_a_picture_that_cannot_be_used_is_left_out_and_said(capsys):
    n = iter(range(10 ** 9))
    frames = SimpleNamespace(take=lambda: (time.time(), next(n), np.zeros((240, 320, 3), np.float32)))
    tr = GateTracker(config.load(overrides=["setup=pair_corners_treadmill"]), lambda img: (np.zeros((8, 2)), np.zeros(8)), frames)
    calls = []

    def frame(t, uv, use):
        calls.append(t)
        if len(calls) == 3:
            raise np.linalg.LinAlgError("Singular matrix")
    tr.filter.frame = frame
    tr.start()
    until = time.time() + 5
    while len(calls) < 10 and time.time() < until:
        time.sleep(0.01)
    tr.close()
    assert len(calls) >= 10 and tr.failed == 1
    assert "Singular matrix" in capsys.readouterr().out
