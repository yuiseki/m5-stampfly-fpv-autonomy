"""The camera's pictures in the simulator: as late as on real flights, and looked at one after the other."""
import numpy as np
import pytest

from stampfly_fpv.picture_delays import DECODE, MEASURED, PictureQueue, measured


def looks(q, seconds, step=0.02):
    """(when, picture) of everything looked at, asked every step as the simulator does."""
    return [(k * step, i) for k in range(int(seconds / step)) for i in q.done(k * step)]


def test_without_delay_the_newest_picture_is_looked_at_when_the_last_look_is_over():
    got = looks(PictureQueue([0.0], fps=40.0, work=0.05), 1.0)
    n = [i for _, i in got]
    assert n[:4] == [0, 2, 4, 6] and all(t >= i / 40.0 + 0.05 - 1e-9 for t, i in got)      # 20 looks a second at 40 pictures


def test_what_is_held_up_comes_all_at_once_and_only_the_newest_counts():
    d = [0.03] * 10 + [0.33 - 0.025 * i for i in range(13)] + [0.03] * 50                 # nothing comes for 0.3 s, then everything
    n = [i for _, i in looks(PictureQueue(d, fps=40.0, work=0.02), 1.5)]
    assert n == sorted(set(n))                                                             # never an older one after a newer one
    assert not [i for i in n if 10 < i < 21] and 22 in n


def test_a_lost_picture_is_never_looked_at():
    n = [i for _, i in looks(PictureQueue([0.03, -1.0, 0.03, 0.03], fps=40.0, work=0.001), 2.0)]
    assert n and not [i for i in n if i % 4 == 1]


def test_the_real_flights_pictures():
    """As old as in 22 real flights when the policy first uses them: median 94 ms, 5 % over 165 ms, 29 of 41 a second."""
    d = measured()
    assert MEASURED.exists() and len(d) > 9000 and np.median(d) == pytest.approx(0.031, abs=0.002) and (d > 0.2).sum() > 50
    got = looks(PictureQueue(d, fps=41.0, decode=DECODE), len(d) / 41.0)
    age = np.array([t - i / 41.0 for t, i in got])
    assert np.median(age) == pytest.approx(0.094, abs=0.006)
    assert 0.13 < np.percentile(age, 95) < 0.20
    assert 27 < len(got) / (len(d) / 41.0) < 32
