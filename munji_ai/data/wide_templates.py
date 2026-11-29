"""Templates for the wide-baseline model (docs/wide_baseline.md).

    python -m munji_ai.data.wide_templates --workers 4

From each 10 s ECG, lead V5 (the standard lead nearest CM5), resampled to
250 Hz and filtered on the model path, the template as the app makes it at
patch-on (data/template_pairs.templates_from_signal); when no 10 s stretch
qualifies in a 10 s record, the median of the beats that match the median
beat (correlation 0.90 or more, the app's own match), marked as such.

PTB-XL (data/raw/ptbxl, 500 Hz): folds 1 to 8 are train, fold 9 is val (the
bars); fold 10 is the authors' test fold and is never read, not even its
signal. Truth: the global QRS duration from GE 12SL (PTB-XL+,
data/raw/ptbxl_plus/features/12sl_features.csv, QRS_Dur_Global, ms), and the
cardiologists' SCP statements.

Chapman-Shaoxing-Ningbo (data/raw/chapman): only the records our split puts in
val, fetched by data/chapman_fetch; truth: the physicians' SNOMED codes. Its
codes are coarse (ConditionNames_SNOMED-CT.csv): LBBB shares its code with the
left anterior and posterior fascicular blocks, and RBBB has one code for
complete and incomplete, so those are reported, not judged (bar X).

Writes data/cache/wide_templates_ptbxl.npz and wide_templates_chapman.npz.
"""

from __future__ import annotations

import argparse
import ast
import csv
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from ..config import CACHE_DIR, RAW_DIR, TARGET_FS
from ..rules import beat_match as bm
from . import preprocess as pp
from . import template_pairs as TP
from .splits import assign

LEAD = "V5"
PTBXL = RAW_DIR / "ptbxl"
PTBXL_PLUS = RAW_DIR / "ptbxl_plus"
CHAPMAN = RAW_DIR / "chapman"
TEST_FOLD = 10
VAL_FOLD = 9
SCP = ("CLBBB", "CRBBB", "ILBBB", "IRBBB", "IVCD", "WPW", "PACE", "LAFB", "LPFB")
SNOMED = {"LBBB_code": "164909002", "RBBB_code": "59118001", "IVB": "698252002", "WPW": "74390002",
          "VPE": "195060002", "VPB": "17338001", "AFIB": "164889003", "AFL": "164890007"}
NORMAL_RHYTHM = {"426783006", "426177001", "427084000", "427393009"}   # SR, SB, ST, sinus irregularity


# ------------------------------------------------------------------ one signal
def template_of(x: np.ndarray, fs_in: int) -> tuple:
    """(wide template (201,) or None, method): the app's patch-on template, or
    the median of beats matching the median beat."""
    x = pp.model_path(np.asarray(x, float), fs_in)
    fs = TARGET_FS
    _, wide = TP.templates_from_signal(x, fs)
    if wide is not None:
        return wide.astype(np.float32), "app"
    wpre, W, _ = TP.wide_sizes(fs)
    peaks = TP.detect_all(x, fs)
    peaks = peaks[(peaks - wpre >= 0) & (peaks - wpre + W <= len(x))]
    if len(peaks) < 3:
        return None, "none"
    beats = x[(peaks - wpre)[:, None] + np.arange(W)[None, :]]
    med = np.median(beats, axis=0)
    r = np.array([np.corrcoef(b, med)[0, 1] if np.std(b) > 0 else 0.0 for b in beats])
    good = beats[r >= bm.CAL_MATCH]
    if len(good) < 3:
        return None, "none"
    return np.median(good, axis=0).astype(np.float32), "median"


# ------------------------------------------------------------------ PTB-XL
def ptbxl_rows(root: Path = PTBXL, plus: Path = PTBXL_PLUS) -> list:
    """The PTB-XL records to read (fold 10 left out), with their truth."""
    qrs = {}
    feat = plus / "features" / "12sl_features.csv"
    if feat.exists():
        with open(feat, newline="") as f:
            rd = csv.DictReader(f)
            idc = "ecg_id" if "ecg_id" in (rd.fieldnames or []) else (rd.fieldnames or ["ecg_id"])[0]
            for r in rd:
                try:
                    qrs[int(float(r[idc]))] = float(r["QRS_Dur_Global"])
                except (KeyError, ValueError, TypeError):
                    pass
    rows = []
    with open(root / "ptbxl_database.csv", newline="") as f:
        for r in csv.DictReader(f):
            fold = int(float(r["strat_fold"]))
            if fold == TEST_FOLD:
                continue
            ecg = int(float(r["ecg_id"]))
            codes = ast.literal_eval(r["scp_codes"]) if r.get("scp_codes") else {}
            rows.append({"ecg_id": ecg, "patient": f"ptbxl:{int(float(r['patient_id']))}",
                         "path": str(root / r["filename_hr"]), "split": "val" if fold == VAL_FOLD else "train",
                         "fold": fold, "qrs": qrs.get(ecg, float("nan")),
                         "pacemaker": bool((r.get("pacemaker") or "").strip()),
                         **{c: c in codes for c in SCP}})
    return rows


def _read_v5(path: str) -> tuple:
    import wfdb
    rec = wfdb.rdrecord(path, channel_names=[LEAD])
    return rec.p_signal[:, 0], int(rec.fs)


def _ptbxl_job(row: dict) -> dict:
    try:
        x, fs = _read_v5(row["path"])
        tpl, how = template_of(x, fs)
    except Exception as e:                      # one bad file must not stop the run
        tpl, how = None, f"error: {e}"
    return dict(row, tpl=tpl, method=how)


# ------------------------------------------------------------------ Chapman
def chapman_rows(root: Path = CHAPMAN) -> list:
    """Chapman records in val whose signal is on disk, with their codes."""
    from .chapman_fetch import headers, patient_id
    rows = []
    for h in headers(root):
        if assign(patient_id(h.stem)) != "val":
            continue
        if not (root / h.with_suffix(".mat")).exists():
            continue
        dx = set()
        for line in (root / h).read_text(errors="ignore").splitlines():
            if line.startswith("#Dx:"):
                dx = {c.strip() for c in line[4:].split(",") if c.strip()}
        rows.append({"record": h.stem, "patient": patient_id(h.stem), "path": str(root / h.with_suffix("")),
                     "split": "val", "normal": bool(dx) and dx <= NORMAL_RHYTHM,
                     **{k: v in dx for k, v in SNOMED.items()}})
    return rows


def _chapman_job(row: dict) -> dict:
    return _ptbxl_job(row)


# ------------------------------------------------------------------ assemble
def assemble(results: list, keys: tuple) -> dict:
    keep = [r for r in results if r["tpl"] is not None]
    out = {"X": np.stack([r["tpl"] for r in keep]).astype(np.float32) if keep else np.zeros((0, 201), np.float32),
           "patient": np.array([r["patient"] for r in keep]), "split": np.array([r["split"] for r in keep]),
           "method": np.array([r["method"] for r in keep])}
    for k in keys:
        out[k] = np.array([r[k] for r in keep])
    return out


def build(rows: list, job, keys: tuple, workers: int, log=print, name: str = "") -> tuple:
    t0 = time.time()
    res = []
    if workers > 1:
        with Pool(workers) as pool:
            for k, r in enumerate(pool.imap_unordered(job, rows, chunksize=16), 1):
                res.append(r)
                if k % 2000 == 0 or k == len(rows):
                    log(f"  {name}: {k}/{len(rows)} records, {time.time() - t0:.0f} s")
    else:
        for k, row in enumerate(rows, 1):
            res.append(job(row))
            if k % 2000 == 0 or k == len(rows):
                log(f"  {name}: {k}/{len(rows)} records, {time.time() - t0:.0f} s")
    res.sort(key=lambda r: r["patient"] + str(r.get("ecg_id", r.get("record", ""))))
    return assemble(res, keys), res


def summary(arr: dict, res: list, name: str, flags: tuple) -> list:
    n_all, n = len(res), len(arr["X"])
    lines = [f"{name}: {n_all} read, {n} with a template ({np.mean(arr['method'] == 'app') * 100 if n else 0:.1f}% "
             f"the app's, the rest the matching median), {n_all - n} without"]
    errs = [r["method"] for r in res if str(r["method"]).startswith("error")]
    if errs:
        lines.append(f"  read errors: {len(errs)}, e.g. {errs[0][:120]}")
    for sp in ("train", "val"):
        m = arr["split"] == sp
        if not m.any():
            continue
        parts = [f"{sp}: {int(m.sum())}"]
        if "qrs" in arr:
            q = arr["qrs"][m]
            parts.append(f"QRS >= 120 ms {int((q >= 120).sum())}, 110-119 {int(((q >= 110) & (q < 120)).sum())}, "
                         f"< 110 {int((q < 110).sum())}, no measure {int(np.isnan(q).sum())}")
        parts.append(", ".join(f"{k} {int(arr[k][m].sum())}" for k in flags))
        lines.append("  " + "; ".join(parts))
    return lines


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ptbxl", type=Path, default=PTBXL)
    ap.add_argument("--plus", type=Path, default=PTBXL_PLUS)
    ap.add_argument("--chapman", type=Path, default=CHAPMAN)
    ap.add_argument("--cache", type=Path, default=CACHE_DIR)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=None, help="only the first N records of each (a quick look)")
    a = ap.parse_args(argv)
    a.cache.mkdir(parents=True, exist_ok=True)
    code = 0
    if (a.ptbxl / "ptbxl_database.csv").exists():
        rows = ptbxl_rows(a.ptbxl, a.plus)[:a.limit]
        if not (a.plus / "features" / "12sl_features.csv").exists():
            print(f"no {a.plus / 'features' / '12sl_features.csv'}: the width truth is missing")
            code = 1
        keys = ("ecg_id", "fold", "qrs", "pacemaker") + SCP
        arr, res = build(rows, _ptbxl_job, keys, a.workers, name="ptbxl")
        np.savez_compressed(a.cache / "wide_templates_ptbxl.npz", **arr)
        print("\n".join(summary(arr, res, "PTB-XL (fold 10 never read)", SCP)))
        print(f"  -> {a.cache / 'wide_templates_ptbxl.npz'}")
    else:
        print(f"no {a.ptbxl / 'ptbxl_database.csv'}")
        code = 1
    rows = chapman_rows(a.chapman)[:a.limit]
    if rows:
        keys = ("record", "normal") + tuple(SNOMED)
        arr, res = build(rows, _chapman_job, keys, a.workers, name="chapman")
        np.savez_compressed(a.cache / "wide_templates_chapman.npz", **arr)
        print("\n".join(summary(arr, res, "Chapman (val patients only)", ("normal",) + tuple(SNOMED))))
        print(f"  -> {a.cache / 'wide_templates_chapman.npz'}")
    else:
        print(f"no Chapman val signals under {a.chapman} (python -m munji_ai.data.chapman_fetch)")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
