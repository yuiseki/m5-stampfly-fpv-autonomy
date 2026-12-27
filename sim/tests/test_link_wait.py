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
