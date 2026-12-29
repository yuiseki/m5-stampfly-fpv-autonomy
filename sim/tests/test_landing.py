"""stampfly_fpv/landing.py on a point that tilts as told (0.06 s behind) and is a little heavier than it thinks."""
from types import SimpleNamespace

import numpy as np
import pytest

from stampfly_fpv.landing import LandPhase


def land(p, v, yaw=0.0, home=(0.45, 0.60), heavier=1.03, tilt=(0.02, -0.02), noise=0.0, hgate=0.86):
    rng = np.random.default_rng(0)
    p, v, a, now, way = np.array(p, float), np.array(v, float), np.zeros(2), 0.0, []
    tr = SimpleNamespace(n=0, filter=SimpleNamespace(used=0))
    tr.state = lambda now: SimpleNamespace(p=p + rng.normal(0, noise, 3), v=v + rng.normal(0, noise, 3), yaw=yaw, age=0.1)
    phase = LandPhase(tr, 0.8, home, hgate)
    while True:
        kind, out, _ = phase.step(now, None)
        if kind == "end":
            return out, p, v, np.array(way), now
        a += (np.radians(30.0) * np.array(out[1:3]) - a) * (1 - np.exp(-0.02 / 0.06))
        r, q = a + tilt
        T = 9.81 * out[0] / 0.8 / heavier
        fwd, right = -T * np.sin(q), T * np.sin(r)
        v += 0.02 * np.array([np.cos(yaw) * fwd - np.sin(yaw) * right, np.sin(yaw) * fwd + np.cos(yaw) * right, 9.81 - T * np.cos(r) * np.cos(q)])
        p += 0.02 * v
        way.append(p.copy())
        now += 0.02


@pytest.mark.parametrize("yaw", [0.0, 1.5, -2.5])
@pytest.mark.parametrize("noise", [0.0, 0.03])
def test_after_the_last_pass_it_comes_down_beside_the_gate(yaw, noise):
    why, p, v, way, t = land([0.12, 0.0, 0.0], [1.0, 0.2, 0.0], yaw, noise=noise)
    assert why == "down at home" and t < 9.0
    assert np.hypot(*(p[:2] - [0.45, 0.60])) < 0.15 and np.hypot(*v[:2]) < 0.3 and 0.05 < v[2] < 0.5
    assert way[:, 0].max() < 0.95                                                     # what stands behind the gate begins at 1.1 m


def test_on_its_way_it_keeps_clear_of_the_gates_post():
    _, _, _, way, _ = land([0.12, 0.05, 0.0], [0.6, 0.3, 0.0])
    high = way[way[:, 2] < 0.29]
    near = (np.abs(high[:, 0]) < 0.035 + 0.06) & (np.abs(high[:, 1]) > 0.2125 - 0.06) & (np.abs(high[:, 1]) < 0.285 + 0.06)
    assert not near.any()
