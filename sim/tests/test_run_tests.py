"""Unit tests for sim/scripts/run_tests.py batching and argument filtering."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import run_tests  # noqa: E402


def test_build_batches_preserves_every_nodeid_and_splits_large_files():
    ids = [f"tests/test_big.py::test_{i}" for i in range(75)] + [f"tests/test_small.py::test_{i}" for i in range(5)]
    batches = run_tests.build_batches(ids, chunk_size=32)
    flat = [nid for _, chunk in batches for nid in chunk]
    assert sorted(flat) == sorted(ids)
    assert len(batches) == 4
    assert [len(chunk) for _, chunk in batches] == [32, 32, 11, 5]


def test_filter_worker_args_keeps_flags_and_drops_selection_filters():
    args = ["tests/test_env.py", "-k", "hover", "-m=not slow", "--tb=short", "--durations=5", "--ignore", "tests/foo.py"]
    assert run_tests.filter_worker_args(args) == ["--tb=short", "--durations=5"]


def test_filter_worker_args_keeps_the_value_that_belongs_to_a_flag():
    args = ["tests/test_env.py", "-p", "no:cacheprovider", "-x", "--tb", "short", "-o", "addopts=", "-khover", "-W", "error"]
    assert run_tests.filter_worker_args(args) == ["-p", "no:cacheprovider", "-x", "--tb", "short", "-o", "addopts=", "-W", "error"]


def test_build_batches_orders_slower_batches_first_when_timings_are_known():
    ids = ["tests/test_fast.py::test_a", "tests/test_fast.py::test_b", "tests/test_slow.py::test_x"]
    batches = run_tests.build_batches(ids, timings={"tests/test_slow.py": 30.0, "tests/test_fast.py": 1.0})
    assert [label for label, _ in batches] == ["tests/test_slow.py", "tests/test_fast.py"]


def test_a_batch_that_fails_beside_others_is_tried_again_alone(monkeypatch, tmp_path, capsys):
    """Some tests measure real time: on a busy computer they fail beside others. What fails alone too has failed."""
    monkeypatch.setattr(run_tests, "TIMINGS_FILE", tmp_path / "t.json")
    monkeypatch.setattr(run_tests, "save_timings", lambda *_: None)
    monkeypatch.setattr(run_tests, "collect_nodeids", lambda _: ["tests/test_a.py::x", "tests/test_busy.py::x", "tests/test_bad.py::x"])
    tried = []

    def run(label, ids, extra):
        tried.append(label)
        bad = "bad" in label or "busy" in label and tried.count(label) == 1
        return label, 1, 0.1, int(bad), "1 failed in 0.1s" if bad else "1 passed in 0.1s", ""
    monkeypatch.setattr(run_tests, "run_batch", run)
    assert run_tests.main(["-j", "3"]) == 1
    said = capsys.readouterr().out
    assert sorted(tried) == ["tests/test_a.py"] + ["tests/test_bad.py"] * 2 + ["tests/test_busy.py"] * 2
    assert "1 failed, 2 passed" in said and "[ALONE] tests/test_busy.py: PASS" in said and "[ALONE] tests/test_bad.py: FAIL" in said
