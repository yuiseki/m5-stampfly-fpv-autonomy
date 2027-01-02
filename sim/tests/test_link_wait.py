"""What the flight tool checks before the pilot is asked, and how soon it is off to the gate (scripts/fly_policy.py)."""
import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location("fly_policy", Path(__file__).resolve().parents[1] / "scripts" / "fly_policy.py")
fly = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fly)


def test_it_is_there_as_soon_as_it_is_near_and_nearly_still():
    """Waiting for it to stand quite still took 1 to 2.5 s more, and in three of 14 hovers the vehicle began to spin in them (2027-01-02)."""
    there = fly.Arrived()
    assert not there(0.0, 0.20, 0.30) and not there(0.1, 0.05, 0.25)          # still climbing fast
    assert not there(0.2, 0.05, 0.10) and there(0.32, 0.03, 0.10)             # near and slow for a tenth of a second
    there = fly.Arrived()
    assert not there(0.0, 0.05, 0.10) and not there(0.05, 0.08, 0.10) and not there(0.12, 0.05, 0.10) and there(0.23, -0.04, -0.1)


class Waiting:
    """A tool that waits for the word: what its checks say one after the other, and when the word comes."""

    def __init__(self, checks, word_after):
        self.checks, self.word_after, self.said, self.t, self.n = list(checks), word_after, [], 0.0, 0

    def run(self, **k):
        def check():
            self.t += 3.0
            self.n += 1
            return self.checks.pop(0) if self.checks else None
        def sleep(s):
            self.t += s
        return fly.wait_for_word(lambda: self.n >= self.word_after, check, clock=lambda: self.t, sleep=sleep, say=self.said.append, **k)


def test_the_links_are_checked_before_the_word_and_then_it_takes_off_at_once():
    """Who has said "take off" stands by a vehicle that may start at any moment: no check is left for then (pilot, 2026-12-26 and 2027-01-02)."""
    w = Waiting(["camera 3 frames/s", "10 of 15 pings", None, None], word_after=4)
    assert w.run() is None
    assert [s.split(":")[0] for s in w.said] == ["NOT YET", "NOT YET", "READY TO ASK"]           # twice good in a row, said once
    assert w.n == 4                                                                             # nothing was checked after the word


def test_a_word_while_the_links_are_bad_is_refused_at_once_and_not_kept():
    w = Waiting([None, None, "camera 3 frames/s"] + ["camera 3 frames/s"] * 50, word_after=3)
    assert "camera 3 frames/s" in w.run() and w.n <= 4


def test_it_gives_up_when_no_word_comes():
    assert "no word" in Waiting([], word_after=10 ** 9).run(timeout=60.0)
