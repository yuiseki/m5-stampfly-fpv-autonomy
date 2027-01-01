"""The world of the whole-flight simulator with two gates: what is touched, what lies below, and what counts as a pass."""
import sys
from pathlib import Path

import numpy as np
import pytest

from stampfly_fpv import config

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
sils = pytest.importorskip("sils_laps")
CFG = config.load(overrides=["setup=pair_corners_treadmill"])
STOOL, APART, DROP = CFG["course"]["table"]["height"], CFG["course"]["pair"]["apart"], CFG["course"]["pair"]["drop"]


@pytest.fixture()
def world():
    return sils.World(CFG, (np.zeros(2), np.pi / 2), 1.05, 0.0, 0.0)


def test_the_first_gate_is_the_higher_one(world):
    assert [round(g.h, 4) for g in world.gates] == [round(world.hgate, 4), round(world.hgate - DROP, 4)]
    assert world.hgate == pytest.approx(STOOL + 0.285 + DROP)


def test_both_gates_can_be_touched_and_flown_through(world):
    for g in world.gates:
        assert world.touches((g.u, g.v, g.h)) is None
        for dv, dh in ((0.25, 0), (-0.25, 0), (0, 0.25), (0, -0.25)):
            assert world.touches((g.u, g.v + dv, g.h + dh)) == "the gate"
    assert world.touches((0.0, APART / 2, world.hgate)) is None                             # between them there is 0.23 m


def test_what_lies_below(world):
    top = world.height(np.array([0.1, 0.1, 0.5]), np.array([0.0, APART, APART]))
    assert top == pytest.approx([STOOL + DROP, STOOL, 0.0])


def test_a_pass_counts_through_the_next_gate_its_way_only(world):
    n = sils.Passes(world)
    a, b = world.gates
    assert n.step((-0.01, b.v, b.h)) == n.step((0.01, b.v, b.h)) == 0                       # the second gate, and the wrong way
    for u, v, h, want in ((-0.01, 0, a.h, 0), (0.01, 0, a.h, 1), (-0.01, 0, a.h, 1), (0.01, 0, a.h, 1),          # back and out again: once
                          (0.01, b.v, b.h, 1), (-0.01, b.v, b.h, 2), (-0.01, 0.1, a.h, 2), (0.01, 0.1, a.h, 3)):
        assert n.step((u, v, h)) == want


def test_one_gate_is_as_before():
    w = sils.World(config.load(overrides=["setup=loop_corners_treadmill"]), (np.zeros(2), 0.0), 1.05, 0.0, 0.0)
    assert len(w.gates) == 1 and w.touches((0.0, 0.25, w.hgate)) == "the gate"
    n = sils.Passes(w)
    assert [n.step((u, 0.0, w.hgate)) for u in (-0.1, 0.1, -0.1, 0.1)] == [0, 1, 1, 2]
