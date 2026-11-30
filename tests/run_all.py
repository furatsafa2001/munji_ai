"""Run every test file and say which passed, which were skipped, which failed.

    python tests/run_all.py                 # every test
    python tests/run_all.py --torch-only    # only the tests that need torch
    python tests/run_all.py -k rules        # only files whose name holds "rules"

Each tests/test_*.py runs on its own, as `python tests/test_x.py`, from the
repository root. A test is:
    passed   exit code 0
    skipped  it says SKIP (an optional package, such as NeuroKit2, is missing),
             or it needs torch and torch is not installed here
    failed   anything else
The exit code is 1 if any test failed, so CI (.github/workflows/tests.yml)
turns red. Works the same on macOS, Linux and Windows.
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TIMEOUT_S = 1800


def needs_torch(path: Path) -> bool:
    """The file imports torch itself (tests that reach torch only through
    munji_ai are found when they run)."""
    text = path.read_text(encoding="utf-8", errors="replace")
    return "import torch" in text or "from torch" in text


def run(path: Path) -> tuple[str, float, str]:
    """(status, seconds, last lines of output) for one test file."""
    t0 = time.time()
    env = dict(os.environ, PYTHONIOENCODING="utf-8", MPLBACKEND="Agg")
    try:
        p = subprocess.run([sys.executable, str(path)], cwd=ROOT, capture_output=True, text=True,
                           timeout=TIMEOUT_S, env=env, encoding="utf-8", errors="replace")
    except subprocess.TimeoutExpired:
        return "failed", time.time() - t0, f"timed out after {TIMEOUT_S} s"
    out = (p.stdout or "") + (p.stderr or "")
    tail = "\n".join(out.strip().splitlines()[-12:])
    have_torch = importlib.util.find_spec("torch") is not None
    if p.returncode == 0:
        last = out.strip().splitlines()[-1] if out.strip() else ""
        return ("skipped" if last.startswith("SKIP") else "passed"), time.time() - t0, tail
    if not have_torch and "No module named 'torch'" in out:
        return "skipped", time.time() - t0, "needs torch (not installed here)"
    return "failed", time.time() - t0, tail


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--torch-only", action="store_true", help="only the test files that import torch")
    ap.add_argument("-k", default="", help="only test files whose name contains this")
    a = ap.parse_args(argv)

    files = sorted(p for p in (ROOT / "tests").glob("test_*.py") if a.k in p.name)
    if a.torch_only:
        files = [p for p in files if needs_torch(p)]
    results = {"passed": [], "skipped": [], "failed": []}
    t0 = time.time()
    for i, f in enumerate(files, 1):
        status, sec, tail = run(f)
        results[status].append((f.name, tail))
        print(f"[{i}/{len(files)}] {status.upper():<7} {f.name}  ({sec:.0f} s)", flush=True)
        if status == "failed":
            print("    " + tail.replace("\n", "\n    "), flush=True)
    print(f"\n{len(results['passed'])} passed, {len(results['skipped'])} skipped, "
          f"{len(results['failed'])} failed, {time.time() - t0:.0f} s")
    for name, why in results["skipped"]:
        print(f"  skipped {name}: {why.splitlines()[-1] if why else ''}")
    for name, _ in results["failed"]:
        print(f"  FAILED  {name}")
    return 1 if results["failed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
