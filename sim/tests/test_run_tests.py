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


def test_build_batches_orders_slower_batches_first_when_timings_are_known():
    ids = ["tests/test_fast.py::test_a", "tests/test_fast.py::test_b", "tests/test_slow.py::test_x"]
    batches = run_tests.build_batches(ids, timings={"tests/test_slow.py": 30.0, "tests/test_fast.py": 1.0})
    assert [label for label, _ in batches] == ["tests/test_slow.py", "tests/test_fast.py"]
