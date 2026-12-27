"""The split of round trips into the way there, the vehicle and the way back."""
import importlib.util
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location("link_probe", Path(__file__).resolve().parents[1] / "tools" / "link_probe.py")
P = importlib.util.module_from_spec(spec)
spec.loader.exec_module(P)


def test_delays_are_put_where_they_happened_though_the_clocks_differ_and_drift():
    rng, n = np.random.default_rng(0), 3000
    t1 = np.arange(n) * 20000.0 + 5e6
    up, inside, down = 2000 + rng.exponential(800, n), 300 + rng.exponential(100, n), 2000 + rng.exponential(800, n)
    up[1000:1200] += 80000                                  # a jam on the way there,
    down[2000:2100] += 50000                                # and one on the way back
    clock = lambda t: t * (1 + 20e-6) + 123456789.0          # noqa: E731  20 ppm fast, other zero
    rows = np.c_[t1, clock(t1 + up), clock(t1 + up + inside), t1 + up + inside + down]
    u, i, d = P.split(rows)
    assert abs(np.median(u[1000:1200]) - 82.5) < 1.5 and abs(np.median(u[:900]) - 2.6) < 1.0
    assert abs(np.median(d[2000:2100]) - 52.5) < 1.5 and abs(np.median(d[:900]) - 2.6) < 1.0 and abs(np.median(i) - 0.37) < 0.05
