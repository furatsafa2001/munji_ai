"""Which real paced ECG can MUNJI be tested on, outside the test split?

    python experiments/pacemaker_survey.py

Why
---
Paced patients are a documented limit (docs/model_card_shockable_en.md, the
plan): none in any training set, and over 1 in 50 people aged 75 and over
have a pacemaker. Before a test is designed, this counts the real paced ECG
we may use. Reads annotation files and PTB-XL's table only; no signal, no
model.

Where it looks, and the test-split rule
---------------------------------------
- Beat-annotated sets in the registry (WFDB "/" = paced beat, "f" = fusion
  of paced and normal): only records outside the test split. MITDB holds 4
  paced records (102, 104, 107, 217), but the whole of MITDB is test
  (registry role "val"), so they are named and never opened.
- SDDB (Holter tapes, about 24 h each): only the tapes the slow-VT survey
  matched to a VFDB training record (data/cache/sddb_vfdb_map.json); any
  other tape may be a test patient's and is not opened. The 35 minutes cut
  into VFDB are counted apart: ShockableNet trained on them.
- VFDB: rhythm stretches marked "(PM" (pacemaker rhythm), training and
  validation records only.
- PTB-XL: records whose metadata says pacemaker or whose statements hold
  PACE, folds 1 to 9 (fold 10 is the authors' test fold and is not read).
  10 s each, so they test the patch-on template, beat counting and short
  windows, not alerts that need 30 s.

A minute counts as paced when 80% or more of its annotated beats are paced or
paced fusion (ours, to tell continuous from intermittent pacing); 20% to 80%
is "mixed" (intermittent pacing, the case where a paced beat differs from the
patient's own template).

Reads only; writes data/cache/pacemaker_survey.json.
"""

from __future__ import annotations

import argparse
import ast
import csv
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from munji_ai import config as C  # noqa: E402

PACED = {"/", "f"}
BEATS = set("NLRBAaJSVrFejnE/fQ?")
PACED_MIN = 0.80
MIXED_MIN = 0.20
BEAT_SETS = ("nsrdb", "svdb", "ltafdb", "edb", "stdb", "fantasia", "cudb", "afdb", "mitdb")
MITDB_PACED = ("102", "104", "107", "217")
OUT = C.CACHE_DIR / "pacemaker_survey.json"


def minutes(t: np.ndarray, sym: np.ndarray, skip: tuple | None = None) -> dict:
    """Paced and mixed minutes from beat times (s) and symbols; skip: (from, to)
    in s, left out (counted apart)."""
    out = Counter()
    if t.size == 0:
        return dict(out)
    m = np.floor(t / 60.0).astype(np.int64)
    for k in np.unique(m):
        sel = m == k
        if sel.sum() < 20:                          # under 20 beats: no rate to speak of
            continue
        share = np.isin(sym[sel], list(PACED)).mean()
        kind = "paced" if share >= PACED_MIN else "mixed" if share >= MIXED_MIN else None
        if kind is None:
            continue
        inside = skip is not None and skip[0] <= k * 60.0 < skip[1]
        out[kind + ("_excerpt" if inside else "")] += 1
    return dict(out)


def read_ann(stem: Path) -> tuple:
    """(times s, symbols, rhythm (time, token) list) from the first beat file."""
    import wfdb

    hdr = wfdb.rdheader(str(stem))
    for ext in ("atr", "ari", "ecg", "qrs"):
        if not Path(f"{stem}.{ext}").exists():
            continue
        ann = wfdb.rdann(str(stem), ext)
        sym = np.asarray(ann.symbol)
        smp = np.asarray(ann.sample, dtype=np.int64)
        fs = float(ann.fs or hdr.fs)
        aux = [str(a).strip("\x00").strip() for a in (ann.aux_note or [""] * len(sym))]
        rhythm = [(smp[i] / fs, a) for i, a in enumerate(aux) if a.startswith("(")]
        keep = np.isin(sym, list(BEATS))
        return smp[keep] / fs, sym[keep], rhythm, hdr.sig_len / fs
    return np.zeros(0), np.zeros(0, str), [], hdr.sig_len / float(hdr.fs)


def survey_beat_sets(raw: Path) -> list:
    from munji_ai.data import splits as S
    from munji_ai.data.loader import _patient_id, list_records
    from munji_ai.data.registry import get
    from sddb_slow_vt_survey import stem_of

    rows = []
    for key in BEAT_SETS:
        try:
            ds = get(key)
            names = list_records(key, raw)
        except (KeyError, FileNotFoundError):
            continue
        for name in names:
            split = "test" if ds.role == "val" else S.assign(_patient_id(ds, name))
            if split == "test":
                continue                                # never opened
            stem = stem_of(raw, key, name)
            if stem is None:
                continue
            t, sym, rhythm, sec = read_ann(stem)
            n_p = int(np.isin(sym, list(PACED)).sum())
            pm = [r for r in rhythm if r[1].startswith("(P")]
            if n_p == 0 and not pm:
                continue
            rows.append({"source": key, "record": name, "split": split, "hours": sec / 3600.0,
                         "paced_beats": n_p, "beats": int(sym.size), "rhythm_marks": len(pm),
                         **minutes(t, sym)})
    return rows


def survey_vfdb_pm(raw: Path) -> list:
    """VFDB stretches marked (PM, training and validation records only."""
    from sddb_slow_vt_survey import names_in, stem_of, vfdb_split

    rows = []
    for name in names_in(raw, "vfdb"):
        if vfdb_split(name) == "test":
            continue
        stem = stem_of(raw, "vfdb", name)
        if stem is None:
            continue
        _, _, rhythm, sec = read_ann(stem)
        if not rhythm:
            continue
        span = 0.0
        tok = [r[1] for r in rhythm]
        for i, (t0, a) in enumerate(rhythm):
            if a == "(PM":
                t1 = rhythm[i + 1][0] if i + 1 < len(rhythm) else sec
                span += t1 - t0
        if span > 0:
            rows.append({"source": "vfdb", "record": name, "split": vfdb_split(name), "pm_min": span / 60.0,
                         "rhythms": sorted(set(tok))})
    return rows


def survey_sddb(raw: Path, map_file: Path) -> tuple:
    """Paced minutes in the SDDB tapes matched to a VFDB training record."""
    from sddb_slow_vt_survey import VF_ONSET, names_in, read_beats, sec_of, stem_of

    tapes = names_in(raw, "sddb")
    if not tapes:
        return [], "no SDDB under data/raw/sddb (python experiments/sddb_slow_vt_survey.py --download)"
    if not map_file.exists():
        return [], f"no {map_file}: run python experiments/sddb_slow_vt_survey.py first (it builds the map)"
    mp = json.loads(map_file.read_text())
    safe = [s for s, d in mp.get("sddb", {}).items() if d.get("vfdb")]
    rows = []
    for s in sorted(safe):
        b = read_beats(stem_of(raw, "sddb", s), s)
        if b is None:
            continue
        # the VFDB excerpts of this tape (ShockableNet trained on them): start .. start + 36 min
        ex = [mp["vfdb"][v] for v in d_vfdb(mp, s)]
        skip = None
        if ex:
            lo = min(max(r.get("start", 0.0), 0.0) for r in ex)
            hi = max(max(r.get("start", 0.0), 0.0) for r in ex) + 36 * 60.0
            skip = (lo, hi)
        n_p = int(np.isin(b["sym"], list(PACED)).sum())
        vf = sec_of(VF_ONSET.get(s))
        rows.append({"source": "sddb", "record": s, "hours": b["sig_len"] / b["fs"] / 3600.0, "file": b["ext"],
                     "paced_beats": n_p, "beats": int(b["sym"].size), "vf_onset_h": None if vf is None else vf / 3600,
                     "excerpt_min": None if skip is None else [round(skip[0] / 60, 1), round(skip[1] / 60, 1)],
                     **minutes(b["t"], b["sym"], skip)})
    return rows, f"{len(safe)} of {len(tapes)} tapes safe to read: {' '.join(sorted(safe)) or '-'}"


def d_vfdb(mp: dict, tape: str) -> list:
    return list(mp.get("sddb", {}).get(tape, {}).get("vfdb", []))


def survey_ptbxl(raw: Path) -> dict:
    db = raw / "ptbxl" / "ptbxl_database.csv"
    if not db.exists():
        return {"note": f"no {db}"}
    out = Counter()
    with open(db, newline="") as f:
        for r in csv.DictReader(f):
            fold = int(float(r["strat_fold"]))
            if fold == 10:
                continue                                    # the authors' test fold, never read
            codes = ast.literal_eval(r["scp_codes"]) if r.get("scp_codes") else {}
            meta = bool((r.get("pacemaker") or "").strip())
            if meta or "PACE" in codes:
                out["records"] += 1
                out["fold 9" if fold == 9 else "folds 1-8"] += 1
                out["metadata"] += int(meta)
                out["PACE statement"] += int("PACE" in codes)
    return dict(out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", type=Path, default=C.RAW_DIR)
    ap.add_argument("--map-file", type=Path, default=C.CACHE_DIR / "sddb_vfdb_map.json")
    a = ap.parse_args(argv)

    print("PACEMAKER SURVEY: real paced ECG outside the test split\n")
    beat = survey_beat_sets(a.raw)
    print("Beat-annotated sets (paced beats '/' and paced fusion 'f'; minutes 80%+ paced, 20-80% mixed)")
    for r in beat:
        print(f"  {r['source']:<8}{r['record']:<8}{r['split']:<6}{r['hours']:>6.1f} h  paced beats "
              f"{r['paced_beats']:>7} of {r['beats']:>7}  paced min {r.get('paced', 0):>5}  mixed min "
              f"{r.get('mixed', 0):>4}  (P marks {r['rhythm_marks']}")
    if not beat:
        print("  none")
    print(f"  MITDB {' '.join(MITDB_PACED)} are paced, but MITDB is all test split: not opened")

    sd, note = survey_sddb(a.raw, a.map_file)
    print(f"\nSDDB Holter tapes ({note})")
    for r in sd:
        ex = f"  VFDB excerpt {r['excerpt_min'][0]:.0f}-{r['excerpt_min'][1]:.0f} min" if r["excerpt_min"] else ""
        vf = "-" if r["vf_onset_h"] is None else f"{r['vf_onset_h']:.1f} h"
        print(f"  sddb {r['record']:<4}{r['hours']:>6.1f} h ({r['file']})  paced beats {r['paced_beats']:>7} of "
              f"{r['beats']:>7}  paced min {r.get('paced', 0):>5} (+{r.get('paced_excerpt', 0)} in excerpt)  "
              f"mixed min {r.get('mixed', 0):>4}  VF at {vf}{ex}")
    if not sd:
        print("  none")

    pm = survey_vfdb_pm(a.raw)
    print("\nVFDB stretches marked (PM (training and validation records)")
    for r in pm:
        print(f"  vfdb {r['record']:<5}{r['split']:<6}{r['pm_min']:>6.1f} min  rhythms in the record: "
              f"{' '.join(r['rhythms'])}")
    if not pm:
        print("  none")

    px = survey_ptbxl(a.raw)
    print(f"\nPTB-XL paced records, folds 1-9 (10 s each): {px}")

    hours = sum(r.get("paced", 0) for r in beat + sd) / 60.0
    mixed = sum(r.get("mixed", 0) for r in beat + sd) / 60.0
    print(f"\nIn all: {hours:.1f} h of paced rhythm and {mixed:.1f} h of mixed (intermittent) pacing in long "
          f"recordings, {sum(r['pm_min'] for r in pm):.0f} min of (PM in VFDB, {px.get('records', 0)} PTB-XL "
          "records of 10 s")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"beat_sets": beat, "sddb": sd, "sddb_note": note, "vfdb_pm": pm, "ptbxl": px},
                              indent=1, default=float))
    print(f"written: {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
