"""After the approval the flight tool waits for the links by itself (scripts/fly_policy.py)."""
import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location("fly_policy", Path(__file__).resolve().parents[1] / "scripts" / "fly_policy.py")
fly = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fly)


def test_it_waits_until_the_camera_is_there():
    said = iter(["camera 6 frames/s", "camera 17 frames/s", None])
    assert fly.settled_links(None, None, 5.0, check=lambda *_: next(said)) is None


def test_it_refuses_when_they_never_get_good():
    assert fly.settled_links(None, None, 0.05, check=lambda *_: "camera 3 frames/s") == "camera 3 frames/s"


def test_an_interrupt_is_never_a_go():
    assert fly.settled_links(None, None, 5.0, stop=lambda: True, check=lambda *_: None) == "interrupted"


def test_it_is_there_as_soon_as_it_is_near_and_nearly_still():
    """Waiting for it to stand quite still took 1 to 2.5 s more, and in three of 14 hovers the vehicle began to spin in them (2027-01-02)."""
    there = fly.Arrived()
    assert not there(0.0, 0.20, 0.30) and not there(0.1, 0.05, 0.25)          # still climbing fast
    assert not there(0.2, 0.05, 0.10) and there(0.32, 0.03, 0.10)             # near and slow for a tenth of a second
    there = fly.Arrived()
    assert not there(0.0, 0.05, 0.10) and not there(0.05, 0.08, 0.10) and not there(0.12, 0.05, 0.10) and there(0.23, -0.04, -0.1)
