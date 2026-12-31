#!/usr/bin/env python3
"""Parallel pytest runner for sim/tests using only the standard library.

Splits large test files into chunks and runs them across worker processes so
multi-core machines finish the full suite in a fraction of serial time while
running the exact same pytest test cases.
"""
import argparse
import json
import os
import re
import subprocess
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TIMINGS_FILE = ROOT / ".jax_cache" / "test_times.json"
CHUNK_SIZE = 32
SUMMARY_RE = re.compile(r"(\d+)\s+(passed|failed|error|errors|skipped|xfailed|xpassed|warnings?)")


def collect_nodeids(pytest_args):
    cmd = [sys.executable, "-m", "pytest", "--collect-only", "-q", *pytest_args]
    res = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    if res.returncode not in (0, 5):
        sys.stderr.write(res.stdout)
        sys.stderr.write(res.stderr)
        sys.exit(res.returncode)
    return [line.strip() for line in res.stdout.splitlines() if "::" in line]


def load_timings(path=TIMINGS_FILE):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return {}


def save_timings(timings, path=TIMINGS_FILE):
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(timings, indent=2, sort_keys=True))
    except OSError:
        pass


def build_batches(nodeids, chunk_size=CHUNK_SIZE, timings=None):
    timings = timings or {}
    by_file = defaultdict(list)
    for nid in nodeids:
        by_file[nid.split("::", 1)[0]].append(nid)
    batches = []
    for path, ids in by_file.items():
        if len(ids) <= chunk_size:
            batches.append((path, ids))
        else:
            for i in range(0, len(ids), chunk_size):
                batches.append((f"{path}[{i // chunk_size + 1}]", ids[i:i + chunk_size]))
    # Longest Processing Time first using previous timings when available, falling back to batch size.
    batches.sort(key=lambda item: (timings.get(item[0], 0.0), len(item[1])), reverse=True)
    return batches


def run_batch(label, ids, extra_args):
    t0 = time.monotonic()
    cmd = [sys.executable, "-m", "pytest", "-q", "--no-header", *extra_args, *ids]
    res = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    return label, len(ids), time.monotonic() - t0, res.returncode, res.stdout, res.stderr


def filter_worker_args(pytest_args):
    """Keep pytest flags for workers while dropping positional paths and selection filters already applied at collection."""
    out = []
    skip_next = False
    for a in pytest_args:
        if skip_next:
            skip_next = False
            continue
        if a in ("-k", "-m", "--ignore", "--ignore-glob", "--deselect"):
            skip_next = True
            continue
        if a.startswith(("-k=", "-m=", "--ignore=", "--ignore-glob=", "--deselect=")):
            continue
        if a.startswith("-"):
            out.append(a)
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description="Run sim pytest suite in parallel.")
    parser.add_argument("-j", "--jobs", type=int, default=min(os.cpu_count() or 4, 8),
                        help="Number of parallel pytest workers (default: min(nproc, 8))")
    parser.add_argument("--chunk-size", type=int, default=CHUNK_SIZE,
                        help=f"Max tests per batch for large files (default: {CHUNK_SIZE})")
    args, pytest_args = parser.parse_known_args(argv)

    t0 = time.monotonic()
    nodeids = collect_nodeids(pytest_args)
    if not nodeids:
        print("No tests collected.")
        return 0

    timings = load_timings()
    batches = build_batches(nodeids, args.chunk_size, timings)
    workers = max(1, min(args.jobs, len(batches)))
    extra_args = filter_worker_args(pytest_args)

    counts = defaultdict(int)
    failures = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(run_batch, label, ids, extra_args) for label, ids in batches]
        for fut in as_completed(futs):
            label, n, dt, rc, out, err = fut.result()
            timings[label] = round(dt, 2)
            last = out.strip().splitlines()[-1] if out.strip() else ""
            for num, kind in SUMMARY_RE.findall(last):
                key = "error" if kind.startswith("error") else ("warning" if kind.startswith("warning") else kind)
                counts[key] += int(num)
            status = "PASS" if rc == 0 else "FAIL"
            print(f"[{status}] {dt:5.1f}s ({n:3d} tests) {label}", flush=True)
            if rc != 0:
                failures.append((label, out, err))
    save_timings(timings)

    elapsed = time.monotonic() - t0
    if failures:
        print("\n=== FAILURES ===", file=sys.stderr)
        for label, out, err in failures:
            print(f"\n--- {label} ---", file=sys.stderr)
            sys.stderr.write(out)
            sys.stderr.write(err)

    parts = [f"{counts[k]} {k}" for k in ("failed", "error", "passed", "skipped", "xfailed", "xpassed") if counts[k]]
    print(f"\n{', '.join(parts)} in {elapsed:.2f}s ({workers} workers)")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
