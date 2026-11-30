"""Training pairs for the template comparator: the patient's own beat, and one beat to judge.

    python -m munji_ai.data.template_pairs                   # Icentia11k, train and val patients
    python -m munji_ai.data.template_pairs --patients 50     # a quick look: 50 patients per split
    python -m munji_ai.data.template_pairs --workers 4
    python -m munji_ai.data.template_pairs --workers 4 --caps V=600 N=600 S=200   # more beats per patient

Why
---
The slow VT and WCT alert has to tell, beat by beat, whether a beat comes from
the ventricles. Two ways have failed:
- the beat model judges a beat by its neighbours, so in sustained VT, with no
  normal beat near, it calls VT beats normal (beat v3 evaluation, 25 Nov);
- the correlation template (rules/beat_match) finds 46 to 58% of slow VT beats
  on VTaC (handover, 23 Nov).
ICDs and the wearable defibrillator judge a beat against the patient's own
sinus beat, the template. The comparator is to learn that judgement: given the
patient's template and one beat, is the beat ventricular? It sees no
neighbours, so a long run of VT cannot fool it. This module builds its data.
Plan and pass bars: docs/template_comparator.md.

Data
----
Icentia11k: a single-lead chest patch (modified lead I), 250 Hz, worn for days
by older patients, every beat labelled by technologists (N, S, V; Q for
unclassifiable, which the loader drops). The closest public data to MUNJI.
Patients in the test split are never opened; train and val patients are kept
apart (splits.assign, by patient).

For each patient
----------------
1. Beats are found as the app finds them: detect_beats (Pan-Tompkins++) over
   40 s windows, each keeping the beats of its middle 38 s, so every beat is
   seen 1 s or more from a window edge. A label is matched to the detected
   peak nearest it within 75 ms (half of the EC57 150 ms match window); a
   label with none is a missed beat, counted and not used.
2. The template, as the app makes it (beat_match.first_template), on the
   first record (patch-on), within its first 30 minutes, skipping stretches
   within 1 s of a ventricular beat or holding an unlabelled gap over 2 s, so
   the template is a normal beat. Also a wide template: the median of the same
   aligned beats, 300 ms before to 500 ms after R (the T wave included).
3. Beats to judge, from up to 3 later records spread over the wear, so the
   template is hours or days old, as in the app (the first record after the
   template when there is no other), drawn at random from all of them
   together: ventricular (V, E) up to 120; normal up to 120, half of them at
   100 bpm or more where there are such (sinus tachycardia: the beats a VT
   rule must not call ventricular); supraventricular (S) up to 60. A beat is
   taken only with labelled beats within 2 s on both sides, so not next to an
   unlabelled, noisy stretch.
4. Kept for each: the signal from 340 ms before to 540 ms after its detected
   peak (the wide window plus 40 ms either side to align), the label, the
   local rate, the hours since patch-on, and the current rule's shape and size
   against the template (beat_match.match): the baseline to beat.

The caps, the windows and the 2 s context are our choices; 75 ms is EC57's;
100 bpm is the VT rate (config.VT_MIN_BPM).

Output
------
data/cache/template_pairs_{train,val}.npz, one row per beat:
    beat (n, 221) float16 mV, label (1 ventricular, 0 not), cls ("N", "S", "V"),
    pidx (row of the patient), record, peak (sample), label_offset (samples,
    label minus peak), bpm (local, from the labels), rr_prev, rr_next (s),
    hours (since patch-on), shape, size (beat_match against the template);
and per patient: patient, dataset, tpl (51 samples, the app's), tpl_wide (201),
tpl_start, tpl_end (s). Plus a summary, and data/cache/template_pairs.json with
the settings and counts.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import re
import time
import zlib
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from .. import config as C
from ..rules import beat_match as bm
from ..rules.rate_engine import detect_beats
from . import registry
from .loader import _patient_id, list_records, load_record
from .splits import assign

VENT = {"V", "E"}
NORMAL = {"N", "L", "R", "e", "j"}
SUPRA = {"A", "a", "J", "S"}
CAPS = {"V": 120, "N": 120, "S": 60}
FAST_BPM = C.VT_MIN_BPM                 # normal beats at or above: the hard ones
CONTEXT_SEC = 2.0
MATCH_SEC = 0.075                       # half of EC57's 150 ms match window
DETECT_WIN_SEC, DETECT_EDGE_SEC = 40.0, 1.0
TEMPLATE_SEARCH_SEC = 1800.0
BLOCK_NEAR_V_SEC = 1.0
LATER_RECORDS = 3
WIDE_PRE_SEC, WIDE_POST_SEC = 0.30, 0.50
BLOCK_TOKENS = ("(VT", "(VF", "(VFL", "(VFIB", "(VER", "(IVR", "(PM", "(P", "(ASYS", "(NOISE", "(UNKNOWN")
DATASETS = ("icentia11k",)
VERSION = 1


def wide_sizes(fs: int) -> tuple:
    """(samples before R, wide length W, alignment lag) at fs."""
    pre = int(round(WIDE_PRE_SEC * fs))
    lag = int(round(bm.LAG_SEC * fs))
    return pre, pre + int(round(WIDE_POST_SEC * fs)) + 1, lag


def cls_of(sym: str) -> str | None:
    if sym in VENT:
        return "V"
    if sym in NORMAL:
        return "N"
    if sym in SUPRA:
        return "S"
    return None


# ------------------------------------------------------------------ beats
def detect_all(x: np.ndarray, fs: int, end: int | None = None) -> np.ndarray:
    """detect_beats over 40 s windows; each keeps the peaks of its middle 38 s
    (the record's own edges excepted), so the windows' kept parts tile x."""
    n = len(x) if end is None else min(len(x), int(end))
    W, e = int(DETECT_WIN_SEC * fs), int(DETECT_EDGE_SEC * fs)
    step = W - 2 * e
    out = []
    lo = 0
    while lo < n:
        hi = min(n, lo + W)
        p = np.asarray(detect_beats(np.asarray(x[lo:hi], float), fs)[0], np.int64) + lo
        keep_lo = lo if lo == 0 else lo + e
        keep_hi = hi if hi >= n else hi - e
        out.append(p[(p >= keep_lo) & (p < keep_hi)])
        if hi >= n:
            break
        lo += step
    return np.unique(np.concatenate(out)) if out else np.zeros(0, np.int64)


def match_labels(labels: np.ndarray, peaks: np.ndarray, fs: int) -> np.ndarray:
    """For every label sample, the detected peak nearest it within MATCH_SEC, else -1."""
    labels = np.asarray(labels, np.int64)
    out = np.full(len(labels), -1, np.int64)
    if len(peaks) == 0 or len(labels) == 0:
        return out
    tol = int(round(MATCH_SEC * fs))
    i = np.clip(np.searchsorted(peaks, labels), 1, len(peaks) - 1) if len(peaks) > 1 else np.zeros(len(labels), int)
    left, right = peaks[np.maximum(i - 1, 0)], peaks[i]
    near = np.where(np.abs(labels - left) <= np.abs(right - labels), left, right)
    ok = np.abs(near - labels) <= tol
    out[ok] = near[ok]
    return out


def blocked_spans(rec, fs: int, until: float) -> list:
    """(start s, end s) where no template may come from: near a ventricular
    beat, an unlabelled gap over CONTEXT_SEC, or a rhythm marked VT, VF, paced,
    noise and the like."""
    s = np.asarray(rec.beat_samples, np.int64) / fs
    y = np.asarray(rec.beat_symbols)
    keep = s <= until + CONTEXT_SEC
    s, y = s[keep], y[keep]
    out = [(t - BLOCK_NEAR_V_SEC, t + BLOCK_NEAR_V_SEC) for t, c in zip(s, y) if c in VENT]
    if len(s):
        out.append((0.0, float(s[0])))
        gaps = np.flatnonzero(np.diff(s) > CONTEXT_SEC)
        out += [(float(s[i]), float(s[i + 1])) for i in gaps]
        out.append((float(s[-1]), np.inf))
    else:
        out.append((0.0, np.inf))
    starts = np.asarray(rec.rhythm_starts, np.int64)
    if len(starts):
        o = np.argsort(starts, kind="stable")
        ends = np.append(starts[o][1:], len(rec.signal))
        for a, b, i in zip(starts[o], ends, o):
            tok = str(rec.rhythm_labels[i]).split("\x00")[0].strip()
            if tok.startswith(BLOCK_TOKENS):
                out.append((a / fs, b / fs))
    return out


def make_template(rec, fs: int):
    """(Template, wide template) from the patch-on record, or (None, None)."""
    return templates_from_signal(np.asarray(rec.signal, float), fs,
                                 blocked_spans(rec, fs, TEMPLATE_SEARCH_SEC), TEMPLATE_SEARCH_SEC)


def patient_qrs_mv(wide: np.ndarray | None, fs: int) -> float | None:
    """The patient's QRS size, peak to valley in mV, on the wide template: over
    +/- QRS_AMP_HALF_MS around its R (WIDE_PRE_SEC into it), as the detector
    reads every beat. None without a template. The rate engine's ref_amp_mv."""
    if wide is None:
        return None
    w = np.asarray(wide, float)
    r, half = int(round(WIDE_PRE_SEC * fs)), max(1, int(C.QRS_AMP_HALF_MS / 1000.0 * fs))
    seg = w[max(0, r - half):min(len(w), r + half + 1)]
    return float(np.ptp(seg)) if seg.size else None


def templates_from_signal(x: np.ndarray, fs: int, blocked: list = (), search_sec: float | None = None):
    """(Template, wide template) from a signal, as the app makes them at
    patch-on: the first qualifying 10 s stretch within search_sec, outside
    the blocked (start, end) spans in seconds; or (None, None)."""
    x = np.asarray(x, float)
    peaks = detect_all(x, fs, end=None if search_sec is None else search_sec * fs)
    p, ext = bm.beat_windows(x, peaks, fs)
    if len(p) < bm.CAL_MIN_BEATS:
        return None, None
    tpl = bm.first_template(p / fs, ext, fs, blocked=list(blocked))
    if tpl is None:
        return None, None
    t = p / fs
    idx = np.flatnonzero((t >= tpl.start) & (t < tpl.end))
    r, k = bm.best_corr(ext[idx], tpl.waveform, with_shift=True)
    good = r >= bm.CAL_MATCH
    wpre, W, _ = wide_sizes(fs)
    lag = bm.sizes(fs)[2]
    centres = p[idx][good] + (k[good] - lag)
    ok = (centres - wpre >= 0) & (centres - wpre + W <= len(x))
    if not ok.any():
        return None, None
    wide = x[(centres[ok] - wpre)[:, None] + np.arange(W)[None, :]]
    return tpl, np.median(wide, axis=0)


# ------------------------------------------------------------------ one record's beats
def candidates(rec, fs: int, start_sec: float = 0.0) -> dict:
    """Labelled beats that may be taken, by class: dict cls -> list of
    (label sample, peak, bpm, rr_prev, rr_next); and counts of missed beats."""
    x = np.asarray(rec.signal, float)
    s = np.asarray(rec.beat_samples, np.int64)
    y = np.asarray(rec.beat_symbols)
    o = np.argsort(s, kind="stable")
    s, y = s[o], y[o]
    out: dict = {"V": [], "N": [], "S": []}
    missed: Counter = Counter()
    if len(s) < 3:
        return {"beats": out, "missed": missed, "seen": Counter()}
    peaks = detect_all(x, fs)
    near = match_labels(s, peaks, fs)
    wpre, W, lag = wide_sizes(fs)
    rr = np.diff(s) / fs
    seen: Counter = Counter()
    for i in range(1, len(s) - 1):
        c = cls_of(y[i])
        if c is None or s[i] < start_sec * fs:
            continue
        if rr[i - 1] > CONTEXT_SEC or rr[i] > CONTEXT_SEC:
            continue
        seen[c] += 1
        pk = int(near[i])
        if pk < 0:
            missed[c] += 1
            continue
        if pk - wpre - lag < 0 or pk - wpre + W + lag > len(x):
            continue
        lo, hi = max(0, i - 4), min(len(rr), i + 4)
        bpm = 60.0 / float(np.median(rr[lo:hi]))
        out[c].append((int(s[i]), pk, bpm, float(rr[i - 1]), float(rr[i])))
    return {"beats": out, "missed": missed, "seen": seen}


def pick(cands: dict, caps: dict, rng) -> dict:
    """Up to the caps of each class; normal beats half from FAST_BPM or more
    where there are such."""
    out = {}
    for c, rows in cands.items():
        n = min(caps.get(c, 0), len(rows))
        if n == 0:
            out[c] = []
            continue
        if c == "N":
            fast = [r for r in rows if r[2] >= FAST_BPM]
            slow = [r for r in rows if r[2] < FAST_BPM]
            nf = min(len(fast), n // 2)
            ns = min(len(slow), n - nf)
            nf = min(len(fast), n - ns)
            chosen = ([fast[i] for i in rng.choice(len(fast), nf, replace=False)] if nf else []) + \
                     ([slow[i] for i in rng.choice(len(slow), ns, replace=False)] if ns else [])
        else:
            chosen = [rows[i] for i in rng.choice(len(rows), n, replace=False)]
        out[c] = sorted(chosen)
    return out


def later_records(names: list, k: int = LATER_RECORDS) -> list:
    """Up to k records after the first, spread evenly over the wear."""
    rest = names[1:]
    if len(rest) <= k:
        return rest
    return [rest[int(round(i))] for i in np.linspace(0, len(rest) - 1, k)]


def seg_index(name: str) -> int:
    m = re.search(r"_s(\d+)$", name)
    return int(m.group(1)) if m else 0


def patient_pairs(first, later: list, fs: int, rng, caps: dict = CAPS) -> dict:
    """Everything kept for one patient, or {"no_template": True}."""
    tpl, wide = make_template(first, fs)
    if tpl is None:
        return {"no_template": True}
    sources = [(r, 0.0) for r in later] or [(first, tpl.end + 60.0)]
    cands = [(rec, candidates(rec, fs, start)) for rec, start in sources]
    missed, seen = Counter(), Counter()
    for _, cd in cands:
        missed.update(cd["missed"])
        seen.update(cd["seen"])
    # every record's candidates in one pool per class, so the caps and the
    # fast half are met over the whole wear, the records sharing at random
    pool = {c: [row + (k,) for k, (_, cd) in enumerate(cands) for row in cd["beats"][c]] for c in caps}
    chosen = pick(pool, caps, rng)
    rows = [(c, cands[r[5]][0], r[0], r[1], r[2], r[3], r[4]) for c in ("V", "N", "S") for r in chosen.get(c, [])]
    wpre, W, lag = wide_sizes(fs)
    pre, L, blag = bm.sizes(fs)
    n = len(rows)
    beat = np.zeros((n, W + 2 * lag), np.float16)
    ext = np.zeros((n, L + 2 * blag))
    meta = {k: [] for k in ("cls", "record", "peak", "label_offset", "bpm", "rr_prev", "rr_next", "hours")}
    for j, (c, rec, lab, pk, bpm, rp, rn) in enumerate(rows):
        x = rec.signal
        beat[j] = x[pk - wpre - lag: pk - wpre + W + lag]
        ext[j] = x[pk - pre - blag: pk - pre + L + blag]
        meta["cls"].append(c)
        meta["record"].append(rec.name)
        meta["peak"].append(pk)
        meta["label_offset"].append(lab - pk)
        meta["bpm"].append(bpm)
        meta["rr_prev"].append(rp)
        meta["rr_next"].append(rn)
        meta["hours"].append((seg_index(rec.name) * len(rec.signal) + pk) / fs / 3600.0)
    shape, size = bm.match(ext, tpl, fs) if n else (np.zeros(0), np.zeros(0))
    return {"tpl": tpl.waveform, "tpl_wide": wide, "tpl_start": tpl.start, "tpl_end": tpl.end,
            "beat": beat, "shape": shape, "size": size, "missed": missed, "seen": seen, **meta}


# ------------------------------------------------------------------ the build
def plan(datasets=DATASETS, root: Path = C.RAW_DIR, names_of=list_records) -> dict:
    """split -> [(dataset, patient, record names in order)]; the test split is
    left out here, from the names alone, before anything is read."""
    out = defaultdict(list)
    for key in datasets:
        ds = registry.get(key)
        groups = defaultdict(list)
        for name in names_of(key, root):
            groups[_patient_id(ds, name)].append(name)
        for pid in sorted(groups):
            split = assign(pid)
            if split == "test":
                continue
            out[split].append((key, pid, sorted(groups[pid])))
    return dict(out)


def _job(args) -> dict:
    key, pid, names, root, seed, *rest = args
    caps = rest[0] if rest else CAPS
    rng = np.random.default_rng(seed)
    first = load_record(key, names[0], root)
    later = [load_record(key, n, root) for n in later_records(names)]
    res = patient_pairs(first, later, first.fs, rng, caps)
    res.update(dataset=key, patient=pid)
    return res


def _seed(pid: str) -> int:
    return zlib.crc32(pid.encode())


def assemble(results: list) -> dict:
    """One split's patients into arrays (patients without a template left out)."""
    res = [r for r in results if not r.get("no_template") and len(r["cls"])]
    out = {"patient": np.array([r["patient"] for r in res]), "dataset": np.array([r["dataset"] for r in res])}
    if not res:
        return out
    out["tpl"] = np.stack([r["tpl"] for r in res]).astype(np.float32)
    out["tpl_wide"] = np.stack([r["tpl_wide"] for r in res]).astype(np.float32)
    out["tpl_start"] = np.array([r["tpl_start"] for r in res], np.float32)
    out["tpl_end"] = np.array([r["tpl_end"] for r in res], np.float32)
    out["beat"] = np.concatenate([r["beat"] for r in res])
    out["pidx"] = np.concatenate([np.full(len(r["cls"]), i, np.int32) for i, r in enumerate(res)])
    out["cls"] = np.concatenate([np.array(r["cls"]) for r in res])
    out["label"] = (out["cls"] == "V").astype(np.int8)
    out["record"] = np.concatenate([np.array(r["record"]) for r in res])
    for k, dt in (("peak", np.int64), ("label_offset", np.int32), ("bpm", np.float32), ("rr_prev", np.float32),
                  ("rr_next", np.float32), ("hours", np.float32), ("shape", np.float32), ("size", np.float32)):
        out[k] = np.concatenate([np.asarray(r[k], dt) for r in res])
    return out


def summary(split: str, results: list, arr: dict) -> dict:
    no_tpl = sum(1 for r in results if r.get("no_template"))
    seen, missed = Counter(), Counter()
    for r in results:
        seen.update(r.get("seen", {}))
        missed.update(r.get("missed", {}))
    n = len(arr.get("cls", []))
    print(f"\n{split}: {len(results)} patients read, {len(arr['patient'])} kept, {no_tpl} without a template, "
          f"{n} beats")
    s = {"patients_read": len(results), "patients_kept": int(len(arr["patient"])), "no_template": no_tpl,
         "beats": {}, "missed": {}, "baseline_unlike": {}}
    if not n:
        return s
    unlike = bm.unlike(arr["shape"], arr["size"])
    fast = arr["bpm"] >= FAST_BPM
    print(f"  {'class':<15}{'beats':>8}{'patients':>10}   {'detector missed':<24}{'current rule: unlike':>20}")
    for c, title in (("V", "ventricular"), ("N", "normal"), ("S", "supraventric.")):
        m = arr["cls"] == c
        miss = f"{missed[c]}/{seen[c]} ({100 * missed[c] / max(seen[c], 1):.1f}%)"
        print(f"  {title:<15}{int(m.sum()):>8}{len(np.unique(arr['pidx'][m])):>10}   {miss:<24}"
              f"{100 * unlike[m].mean() if m.any() else 0:>19.1f}%")
        s["beats"][c] = int(m.sum())
        s["missed"][c] = [int(missed[c]), int(seen[c])]
        s["baseline_unlike"][c] = float(unlike[m].mean()) if m.any() else None
    m = (arr["cls"] == "N") & fast
    print(f"  {'normal, 100+':<15}{int(m.sum()):>8}{len(np.unique(arr['pidx'][m])):>10}   {'':<24}"
          f"{100 * unlike[m].mean() if m.any() else 0:>19.1f}%")
    s["beats"]["N_fast"] = int(m.sum())
    s["baseline_unlike"]["N_fast"] = float(unlike[m].mean()) if m.any() else None
    print(f"  hours since patch-on: median {np.median(arr['hours']):.0f}, "
          f"10-90% {np.percentile(arr['hours'], 10):.0f}-{np.percentile(arr['hours'], 90):.0f}")
    print("  current rule: beat_match.unlike (shape under 0.60, or size outside half to twice)")

    # by patient: is it everyone, or a few?
    per = []
    for i, pid in enumerate(arr["patient"]):
        m = (arr["pidx"] == i) & (arr["cls"] == "N")
        if m.sum() >= 10:
            per.append((float(unlike[m].mean()), str(pid)))
    if per:
        v = np.array([u for u, _ in per])
        worst = ", ".join(f"{pid.split(':')[-1]} {100 * u:.0f}%" for u, pid in sorted(per, reverse=True)[:3])
        print(f"  normal beats called unlike, by patient ({len(per)} with 10+): median {100 * np.median(v):.0f}%, "
              f"90th {100 * np.percentile(v, 90):.0f}%, worst: {worst}")
        s["N_unlike_by_patient"] = {"median": float(np.median(v)), "p90": float(np.percentile(v, 90)),
                                    "worst": [[pid, u] for u, pid in sorted(per, reverse=True)[:3]]}
    pv = [(r["missed"].get("V", 0), r["seen"].get("V", 0), r["patient"]) for r in results
          if not r.get("no_template") and r.get("seen", {}).get("V", 0) >= 10]
    if pv:
        worst = ", ".join(f"{pid.split(':')[-1]} {mi}/{se}" for mi, se, pid in
                          sorted(pv, key=lambda t: t[0] / t[1], reverse=True)[:3])
        share = np.array([mi / se for mi, se, _ in pv])
        print(f"  PVCs the detector missed, by patient ({len(pv)} with 10+): median {100 * np.median(share):.0f}%, "
              f"worst: {worst}")
        s["V_missed_by_patient"] = {"median": float(np.median(share)),
                                    "worst": [[pid, mi, se] for mi, se, pid in
                                              sorted(pv, key=lambda t: t[0] / t[1], reverse=True)[:3]]}
    return s


def build(jobs_by_split: dict, out_dir: Path, workers: int = 1, run=_job, caps: dict = CAPS) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    info = {"version": VERSION, "settings": {
        "caps": caps, "fast_bpm": FAST_BPM, "context_sec": CONTEXT_SEC, "match_sec": MATCH_SEC,
        "detect_win_sec": DETECT_WIN_SEC, "template_search_sec": TEMPLATE_SEARCH_SEC,
        "later_records": LATER_RECORDS, "wide_pre_sec": WIDE_PRE_SEC, "wide_post_sec": WIDE_POST_SEC,
        "lag_sec": bm.LAG_SEC}, "splits": {}}
    for split, jobs in sorted(jobs_by_split.items()):
        t0 = time.time()
        results = []
        if workers > 1:
            with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool:
                futs = [pool.submit(run, j) for j in jobs]
                for i, f in enumerate(as_completed(futs), 1):
                    results.append(f.result())
                    if i % 50 == 0:
                        print(f"  {split}: {i}/{len(jobs)} patients, {time.time() - t0:.0f} s", flush=True)
        else:
            for i, j in enumerate(jobs, 1):
                results.append(run(j))
                if i % 50 == 0:
                    print(f"  {split}: {i}/{len(jobs)} patients, {time.time() - t0:.0f} s", flush=True)
        results.sort(key=lambda r: r["patient"])
        arr = assemble(results)
        path = out_dir / f"template_pairs_{split}.npz"
        np.savez(path, **arr)
        info["splits"][split] = summary(split, results, arr)
        print(f"  -> {path} ({time.time() - t0:.0f} s)")
    (out_dir / "template_pairs.json").write_text(json.dumps(info, indent=1))
    return info


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", nargs="*", default=list(DATASETS))
    ap.add_argument("--raw", type=Path, default=C.RAW_DIR)
    ap.add_argument("--out", type=Path, default=C.CACHE_DIR)
    ap.add_argument("--patients", type=int, default=None, help="at most this many patients per split")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--caps", nargs="*", default=None, metavar="CLS=N",
                    help=f"beats per patient and class (default {' '.join(f'{k}={v}' for k, v in CAPS.items())})")
    a = ap.parse_args(argv)
    caps = dict(CAPS)
    for item in a.caps or []:
        k, _, v = item.partition("=")
        if k not in CAPS or not v.isdigit():
            print(f"--caps: expected CLS=N with CLS in {', '.join(CAPS)}, got {item!r}")
            return 2
        caps[k] = int(v)
    print("caps per patient: " + ", ".join(f"{k} {v}" for k, v in caps.items()))

    groups = plan(a.datasets, a.raw)
    if not groups:
        print(f"no records under {a.raw} for {', '.join(a.datasets)}")
        return 1
    jobs = {}
    for split, items in groups.items():
        if a.patients:
            items = items[:a.patients]
        jobs[split] = [(k, pid, names, a.raw, _seed(pid), caps) for k, pid, names in items]
        print(f"{split}: {len(jobs[split])} patients")
    build(jobs, a.out, a.workers, caps=caps)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
