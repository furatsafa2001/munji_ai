"""Fetch the Chapman-Shaoxing-Ningbo signals that the wide-baseline bars need.

    python -m munji_ai.data.chapman_fetch            # val patients' signals
    python -m munji_ai.data.chapman_fetch --dry-run  # only count them

Chapman-Shaoxing-Ningbo (PhysioNet ecg-arrhythmia 1.0.0) is the external check
for the wide-baseline model (docs/wide_baseline.md, bar X): 45,152 ECGs, one
per patient. Only the patients our split puts in val are needed, and the test
patients must never be read, so this fetches the val patients' .mat files and
nothing else, about 15% of the set.

First the headers (small), with the AWS command in the docs:

    aws s3 sync --no-sign-request s3://physionet-open/ecg-arrhythmia/1.0.0/ data/raw/chapman/ \\
        --exclude "*" --include "*.hea" --include "*.txt" --include "*.csv"

The patient id is "chapman:<record>" (one ECG per patient), split by the same
hash as every MUNJI source (data/splits.assign). A file is written under a
temporary name and renamed when whole, so a stopped run leaves no half file;
files already there are skipped, so it can be run again.
"""

from __future__ import annotations

import argparse
import os
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from ..config import RAW_DIR
from .splits import assign

ROOT = RAW_DIR / "chapman"
URL = "https://physionet-open.s3.amazonaws.com/ecg-arrhythmia/1.0.0/"
WORKERS = 16
TRIES = 3


def patient_id(record: str) -> str:
    return f"chapman:{record}"


def headers(root: Path) -> list:
    """Every header under root/WFDBRecords, as paths relative to root, sorted."""
    base = root / "WFDBRecords"
    return sorted(p.relative_to(root) for p in base.rglob("*.hea")) if base.exists() else []


def wanted(root: Path, split: str = "val") -> list:
    """The .mat files (relative to root) of the records in that split."""
    return [h.with_suffix(".mat") for h in headers(root) if assign(patient_id(h.stem)) == split]


def _fetch_one(rel: Path, root: Path, fetch) -> str:
    dest = root / rel
    if dest.exists() and dest.stat().st_size > 0:
        return "there"
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    for k in range(TRIES):
        try:
            data = fetch(URL + rel.as_posix())
            tmp.write_bytes(data)
            os.replace(tmp, dest)
            return "fetched"
        except Exception as e:                       # network: retry, then report
            err = e
            time.sleep(1.0 * (k + 1))
    if tmp.exists():
        tmp.unlink()
    return f"failed: {err}"


def _http(url: str) -> bytes:
    with urllib.request.urlopen(url, timeout=60) as r:
        return r.read()


def fetch_all(files: list, root: Path, fetch=_http, workers: int = WORKERS, log=print) -> dict:
    """Fetch the files; returns counts of fetched, already there and failed
    (with the failed names)."""
    out = {"fetched": 0, "there": 0, "failed": []}
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(_fetch_one, f, root, fetch): f for f in files}
        for k, fu in enumerate(as_completed(futs), 1):
            r = fu.result()
            if r in ("fetched", "there"):
                out[r] += 1
            else:
                out["failed"].append(str(futs[fu]))
            if k % 500 == 0 or k == len(files):
                log(f"  {k}/{len(files)} files, {time.time() - t0:.0f} s")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--split", default="val", choices=("val", "train"),
                    help="whose signals to fetch (never test)")
    ap.add_argument("--workers", type=int, default=WORKERS)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--list", type=Path, default=None,
                    help="only write the files' paths to this file, one a line (to fetch with the AWS CLI)")
    a = ap.parse_args(argv)
    hs = headers(a.root)
    if not hs:
        print(f"no headers under {a.root / 'WFDBRecords'}: fetch them first (see the docstring)")
        return 1
    files = wanted(a.root, a.split)
    print(f"{len(hs)} headers; {len(files)} records in {a.split} ({100 * len(files) / len(hs):.1f}%)")
    if a.list:
        a.list.write_text("".join(f.as_posix() + "\n" for f in files))
        print(f"-> {a.list}")
        return 0
    if a.dry_run:
        return 0
    res = fetch_all(files, a.root, workers=a.workers)
    print(f"fetched {res['fetched']}, already there {res['there']}, failed {len(res['failed'])}")
    if res["failed"]:
        print("  failed (run again to retry): " + ", ".join(res["failed"][:10]))
    return 0 if not res["failed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
