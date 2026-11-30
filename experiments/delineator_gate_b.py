"""Gate B for the delineator: does a VT beat read wide, and a fast beat from above narrow?

    python experiments/delineator_gate_b.py --download          # INCART once, about 800 MB;
                                                                # again after an error: only what is missing
    python experiments/delineator_gate_b.py --checkpoint checkpoints/delineator.pt
    python experiments/delineator_gate_b.py --max-records 3     # smoke test

Why
---
Gate A passed on LUDB V5 (QRS duration +4.0 +/- 9.1 ms). But on beats the
expert measured 20 ms or more wider than the record's usual beat, the model
saw much less of the widening (V5: 36 ms by the expert, 10 ms by the model).
LUDB is resting ECGs with few wide beats and no VT. A WCT alert built on
width needs VT beats to read wide and fast beats from above to read narrow,
and that is asked here, on Holter recordings the delineator never saw.

Two measures, on the same beats
-------------------------------
width     QRS end minus onset, read off the delineator's mask, against 120 ms
          (the WCT definition).
change    width minus the patient's own usual width (the baseline), learnt
          as the patch would learn it at patch-on: the median width of the
          first 30 resting beats of the record (usual conducted beats N, L,
          R, B, e, j, n, with both RR intervals 0.6 to 1.5 s, 40 to 100 bpm).
          A patient whose usual beat is already wide (bundle branch block)
          keeps a change near 0 in a fast rhythm from above, where width
          alone reads wide; and a fixed single-lead bias cancels. No
          baseline (fewer than 10 such beats in the record): no change.

Beats
-----
A run is a stretch of consecutive beats of one kind with every RR interval
inside it under 0.6 s (over 100 bpm), 3 beats or more.
  VT runs     V beats: ventricular tachycardia by its definition (3 or more
              ventricular beats over 100 bpm). Should read wide.
  from above  N, A, a, J, S, j, e, n: sinus tachycardia, SVT, AF with a fast
              response. Should read narrow.
  BBB         L, R, B: conducted from above but wide by nature. Reported
              apart: a fast rhythm with bundle branch block is a WCT, which
              the alert names "possible VT"; the baseline is what can tell it
              apart.
Beats within 0.5 s of either end are not scored. A beat's QRS is the
predicted QRS that holds its annotation, or the nearest within 100 ms.

Data
----
INCART (PRIMARY): 75 half-hour 12-lead Holter excerpts from 32 patients
with coronary disease, 257 Hz, beat labels corrected by hand (the label sits
in the QRS as seen across all 12 leads). Lead V5, the nearest to CM5. Not in
MUNJI's splits and never trained on, so every record is used.
SVDB (REPORTED): a MUNJI training set; train and validation patients only,
the test split is not read. Rich in fast rhythms from above. Channel as the
loader picks it (index 0), which is not a chest lead.
MITDB is not used: it is MUNJI's benchmark, forced whole into the test split.

Pass criteria, written before the first run (docs/delineator.md)
----------------------------------------------------------------
PRIMARY   INCART V5:
            found   at least 0.95 of VT-run beats and of from-above beats
                    have a QRS read
            width   at 120 ms, at least 0.90 of VT-run beats read wide and at
                    least 0.90 of from-above beats read narrow
REPORTED  95% intervals by resampling records; the same at run level (each
          run's median width); width against change as AUC on the same beats
          (the better one goes to Gate C; best cuts are picked on this data,
          so they are not results); BBB runs; every V beat at any rate; VT
          runs per record with the header's notes; SVDB.

The annotation is the reference for beat type and timing, not for width: no
expert widths exist here, so this measures separation, not accuracy. Reads
only.
"""

from __future__ import annotations

import argparse
import importlib.util
import re
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from munji_ai import config as C  # noqa: E402
from munji_ai.data.delineation import qrs_bounds  # noqa: E402
from munji_ai.data.preprocess import model_path  # noqa: E402

FS = C.TARGET_FS
WIDE_MS = float(C.NARROW_QRS_MS)        # 120
FAST_RR = 0.6                          # s, over 100 bpm
REST_RR = (0.6, 1.5)                   # s, 40 to 100 bpm
MIN_RUN = 3                            # beats
BASELINE_BEATS = 30
MIN_BASELINE = 10                      # fewer resting beats in the whole record: no baseline
MATCH_SEC = 0.10                       # a predicted QRS this close is the beat's
EDGE_SEC = 0.5                         # beats this close to an end are not scored
MIN_FOUND = 0.95
MIN_SHARE = 0.90
N_BOOT = 1000
PATCH_LEAD = "v5"
INCART_SLUG = "incartdb"
INCART_RECORDS = tuple(f"I{k:02d}" for k in range(1, 76))
DL_TRIES = 4                           # PhysioNet answers 502 now and then; each record is retried

VENTRICULAR = frozenset("V")
ABOVE = frozenset("NAaJSjen")
BBB = frozenset("LRB")
USUAL = frozenset("NLRBejn")           # the patient's usual beat, for the baseline
BEATS = frozenset("NLRBAaJSVrFejnE/fQ?")
GROUPS = {"vt": VENTRICULAR, "above": ABOVE, "bbb": BBB}
NAMES = {"vt": "VT runs", "above": "from above, fast", "bbb": "BBB, fast", "all_v": "every V beat"}
NAN = float("nan")


# ------------------------------------------------------------------ reading
def read_record(path: Path, lead: str | None = None, channel: int = 0) -> dict:
    """One record on the model path (250 Hz, band-passed, notch): the signal,
    its beat annotations (every beat symbol, rest dropped) at FS and in
    seconds, the lead used and the header's comments."""
    import wfdb
    stem = str(Path(path).with_suffix(""))
    rec = wfdb.rdrecord(stem)
    names = [str(s).strip().lower() for s in rec.sig_name]
    if lead is not None:
        if lead not in names:
            raise ValueError(f"no lead {lead} ({', '.join(names)})")
        ch = names.index(lead)
    else:
        ch = min(channel, len(names) - 1)
    fs_in = float(rec.fs)
    y = model_path(np.nan_to_num(np.asarray(rec.p_signal[:, ch], float)), int(round(fs_in)))
    ann = wfdb.rdann(stem, "atr")
    sym = np.asarray(ann.symbol)
    keep = np.isin(sym, list(BEATS))
    t = np.asarray(ann.sample, float)[keep] / fs_in
    return {"y": y, "samples": np.round(t * FS).astype(np.int64), "symbols": sym[keep], "times": t,
            "lead": names[ch], "comments": [str(c).strip() for c in (rec.comments or [])]}


def patient_of(record: str, comments: list) -> str:
    """The patient number in the header's comments (INCART writes one), else
    the record itself."""
    for c in comments:
        m = re.search(r"patient\D{0,3}(\d+)", c, re.I)
        if m:
            return m.group(1)
    return record


# ------------------------------------------------------------------ beats
def runs(symbols, times, members) -> list:
    """Index arrays of every run: consecutive beats whose symbol is in
    members, every RR interval inside under FAST_RR, MIN_RUN beats or more."""
    out, cur = [], []
    for i, s in enumerate(symbols):
        if s in members and cur and times[i] - times[cur[-1]] < FAST_RR:
            cur.append(i)
            continue
        if len(cur) >= MIN_RUN:
            out.append(np.array(cur, np.int64))
        cur = [i] if s in members else []
    if len(cur) >= MIN_RUN:
        out.append(np.array(cur, np.int64))
    return out


def widths_at(samples, onsets, ends) -> np.ndarray:
    """QRS width (ms) per annotated beat: the predicted QRS that holds the
    annotation, or the nearest one within MATCH_SEC; NaN where none is."""
    w = np.full(len(samples), np.nan)
    if not len(onsets):
        return w
    tol = MATCH_SEC * FS
    for i, p in enumerate(samples):
        k = int(np.searchsorted(onsets, p, side="right")) - 1
        best, dist = -1, tol + 1
        if k >= 0:
            d = max(0, p - ends[k])                 # 0 when the QRS holds it
            if d < dist:
                best, dist = k, d
        if k + 1 < len(onsets):
            d = onsets[k + 1] - p
            if d < dist:
                best, dist = k + 1, d
        if best >= 0 and dist <= tol:
            w[i] = (ends[best] - onsets[best]) * 1000.0 / FS
    return w


def baseline(symbols, times, widths, scored) -> tuple:
    """(usual width in ms, time in s when learnt, beats used): the median
    width of the first BASELINE_BEATS resting usual beats that have one.
    NaN for both when the record holds fewer than MIN_BASELINE."""
    rr = np.diff(times)
    before, after = np.r_[np.inf, rr], np.r_[rr, np.inf]
    lo, hi = REST_RR
    ok = (np.isin(symbols, list(USUAL)) & scored & np.isfinite(widths)
          & (before >= lo) & (before <= hi) & (after >= lo) & (after <= hi))
    idx = np.flatnonzero(ok)[:BASELINE_BEATS]
    if idx.size < MIN_BASELINE:
        return NAN, NAN, int(idx.size)
    return float(np.median(widths[idx])), float(times[idx[-1]]), int(idx.size)


def measure_record(path: Path, dataset: str, predict, lead: str | None = None, channel: int = 0) -> dict:
    """Widths of every beat of one record, its baseline and its runs.
    predict(signal at FS) -> class mask (models/delineator.predict_long)."""
    r = read_record(path, lead, channel)
    on, end = qrs_bounds(predict(r["y"]))
    smp, n = r["samples"], len(r["y"])
    edge = int(EDGE_SEC * FS)
    scored = (smp >= edge) & (smp < n - edge)
    w = widths_at(smp, on, end)
    w[~scored] = np.nan
    base, base_t, base_n = baseline(r["symbols"], r["times"], w, scored)
    groups = {}
    for g, members in GROUPS.items():
        kept = [run[scored[run]] for run in runs(r["symbols"], r["times"], members)]
        groups[g] = [run for run in kept if run.size]
    groups["all_v"] = [np.array([i]) for i in np.flatnonzero(scored & (r["symbols"] == "V"))]
    return {"set": dataset, "record": Path(path).stem, "patient": patient_of(Path(path).stem, r["comments"]),
            "lead": r["lead"], "note": " ".join(r["comments"]), "width": w, "baseline": base,
            "baseline_t": base_t, "baseline_n": base_n, "runs": groups, "hours": n / FS / 3600.0}


# ------------------------------------------------------------------ scoring
def pooled(results: list, group: str) -> dict:
    """Every beat of one group over the records: width, change (NaN without a
    baseline), record index; and per run its median width and change."""
    cols = {k: [] for k in ("width", "change", "rec", "run_width", "run_change", "run_rec")}
    for i, r in enumerate(results):
        for run in r["runs"][group]:
            w = r["width"][run]
            cols["width"].append(w)
            cols["change"].append(w - r["baseline"])
            cols["rec"].append(np.full(run.size, i))
            fin = w[np.isfinite(w)]
            mw = float(np.median(fin)) if fin.size else NAN
            cols["run_width"].append([mw])
            cols["run_change"].append([mw - r["baseline"]])
            cols["run_rec"].append([i])
    return {k: np.concatenate([np.asarray(v, float) for v in vs]) if vs else np.zeros(0)
            for k, vs in cols.items()}


def share_ci(hit: np.ndarray, rec: np.ndarray, rng, n_boot: int = N_BOOT) -> tuple:
    """(share, 2.5th, 97.5th percentile): a pooled share and its interval from
    resampling records with replacement (beats of one record move together)."""
    if not hit.size:
        return NAN, NAN, NAN
    share = float(hit.mean())
    ids = np.unique(rec)
    if ids.size < 2:
        return share, NAN, NAN
    by = [hit[rec == i] for i in ids]
    vals = np.empty(n_boot)
    for b in range(n_boot):
        pick = rng.integers(0, ids.size, ids.size)
        h = np.concatenate([by[k] for k in pick])
        vals[b] = h.mean()
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return share, float(lo), float(hi)


def auc(pos, neg) -> float:
    """P(a positive reads higher than a negative), ties half (Mann-Whitney)."""
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    pos, neg = pos[np.isfinite(pos)], neg[np.isfinite(neg)]
    if not pos.size or not neg.size:
        return NAN
    from scipy.stats import rankdata
    r = rankdata(np.r_[pos, neg])
    return float((r[:pos.size].sum() - pos.size * (pos.size + 1) / 2.0) / (pos.size * neg.size))


def best_cut(pos, neg) -> tuple:
    """(cut, balanced accuracy) at the cut that maximises it; a value at or
    over the cut reads as ventricular. Picked on the data it is scored on."""
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    pos, neg = pos[np.isfinite(pos)], neg[np.isfinite(neg)]
    if not pos.size or not neg.size:
        return NAN, NAN
    best = (NAN, -1.0)
    for c in np.unique(np.round(np.r_[pos, neg])):
        b = ((pos >= c).mean() + (neg < c).mean()) / 2.0
        if b > best[1]:
            best = (float(c), float(b))
    return best


def group_stats(results: list, group: str, rng) -> dict:
    t = pooled(results, group)
    w, rec = t["width"], t["rec"]
    fin = np.isfinite(w)
    recs = np.unique(rec).astype(int)
    out = {"beats": int(w.size), "runs": int(t["run_width"].size), "records": int(recs.size),
           "patients": len({results[i]["patient"] for i in recs}),
           "found": float(fin.mean()) if w.size else NAN,
           "wide": share_ci(w[fin] >= WIDE_MS, rec[fin], rng),
           "median_width": float(np.median(w[fin])) if fin.any() else NAN,
           "median_change": float(np.nanmedian(t["change"])) if np.isfinite(t["change"]).any() else NAN}
    rw = t["run_width"][np.isfinite(t["run_width"])]
    out["run_wide"] = float(np.mean(rw >= WIDE_MS)) if rw.size else NAN
    out["table"] = t
    return out


def compare(vt: dict, above: dict) -> dict:
    """Width against change, VT-run beats against from-above beats, on the
    beats that have both (a width and a baseline); beats and runs."""
    out = {}
    for level, wk, ck in (("beat", "width", "change"), ("run", "run_width", "run_change")):
        pv, pa = vt["table"], above["table"]
        sv = np.isfinite(pv[wk]) & np.isfinite(pv[ck])
        sa = np.isfinite(pa[wk]) & np.isfinite(pa[ck])
        out[level] = {"n": (int(sv.sum()), int(sa.sum())),
                      "width": (auc(pv[wk][sv], pa[wk][sa]),) + best_cut(pv[wk][sv], pa[wk][sa]),
                      "change": (auc(pv[ck][sv], pa[ck][sa]),) + best_cut(pv[ck][sv], pa[ck][sa])}
    return out


# ------------------------------------------------------------------ report
def _f(v, fmt="{:.2f}"):
    return fmt.format(v) if v is not None and np.isfinite(v) else "-"


def _share(s: tuple) -> str:
    v, lo, hi = s
    return f"{_f(v)} ({_f(lo)}-{_f(hi)})" if np.isfinite(lo) else _f(v)


def report(results: list, title: str, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    pats = {r["patient"] for r in results}
    hours = sum(r["hours"] for r in results)
    print(f"\n{title}: {len(results)} records, {len(pats)} patients, {hours:.1f} h, lead "
          f"{', '.join(sorted({r['lead'] for r in results}))}")
    has_base = [r for r in results if np.isfinite(r["baseline"])]
    if has_base:
        b = np.array([r["baseline"] for r in has_base])
        print(f"baseline learnt in {len(has_base)} of {len(results)} records, median {np.median(b):.0f} ms "
              f"(range {b.min():.0f} to {b.max():.0f}), complete by {np.median([r['baseline_t'] for r in has_base]):.0f} s "
              "(median)")
    else:
        print(f"baseline learnt in 0 of {len(results)} records")
    stats = {g: group_stats(results, g, rng) for g in ("vt", "above", "bbb", "all_v")}
    print(f"{'':<18}{'runs':>6}{'beats':>8}{'recs':>6}{'pats':>6}{'found':>7}   "
          f"{'read wide >= 120 (95% CI)':<26}{'run wide':>9}{'width':>7}{'change':>8}")
    for g, s in stats.items():
        runs_n = "-" if g == "all_v" else str(s["runs"])
        print(f"{NAMES[g]:<18}{runs_n:>6}{s['beats']:>8}{s['records']:>6}{s['patients']:>6}"
              f"{_f(s['found']):>7}   {_share(s['wide']):<26}{_f(s['run_wide'] if g != 'all_v' else NAN):>9}"
              f"{_f(s['median_width'], '{:.0f}'):>7}{_f(s['median_change'], '{:+.0f}'):>8}")
    print("(width and change: medians in ms; for from-above beats, narrow = 1 - wide)")

    if stats["vt"]["beats"] and stats["above"]["beats"]:
        cmp = compare(stats["vt"], stats["above"])
        print("width or change? VT-run beats against from-above beats, the same beats (both with a baseline):")
        for level, c in cmp.items():
            nv, na = c["n"]
            print(f"  {level:<5} {nv} against {na}:  AUC width {_f(c['width'][0], '{:.3f}')}, "
                  f"change {_f(c['change'][0], '{:.3f}')}   best cut width {_f(c['width'][1], '{:.0f}')} ms "
                  f"(bal {_f(c['width'][2])}), change {_f(c['change'][1], '{:+.0f}')} ms (bal {_f(c['change'][2])})")
        print("  (best cuts are picked on these beats: a direction for Gate C, not a result)")
        stats["compare"] = cmp
        bb = stats["bbb"]["table"]
        if bb["width"].size:
            cut = cmp["beat"]["change"][1]
            ok_w = np.isfinite(bb["width"])
            ok_c = np.isfinite(bb["change"])
            print(f"BBB fast beats: {_f(np.mean(bb['width'][ok_w] >= WIDE_MS) if ok_w.any() else NAN)} "
                  "read wide by width; "
                  + (f"{np.mean(bb['change'][ok_c] >= cut):.2f} read changed at the change's best cut"
                     if ok_c.any() and np.isfinite(cut) else "no baseline for their change"))

    vt_recs = [r for r in results if r["runs"]["vt"]]
    if vt_recs:
        print("VT runs by record:")
        print(f"  {'record':<8}{'patient':>8}{'runs':>6}{'beats':>7}{'base':>6}{'width':>7}{'change':>8}{'wide':>6}  notes")
        for r in vt_recs:
            idx = np.concatenate(r["runs"]["vt"])
            w = r["width"][idx]
            fin = w[np.isfinite(w)]
            mw = float(np.median(fin)) if fin.size else NAN
            print(f"  {r['record']:<8}{r['patient']:>8}{len(r['runs']['vt']):>6}{idx.size:>7}"
                  f"{_f(r['baseline'], '{:.0f}'):>6}{_f(mw, '{:.0f}'):>7}{_f(mw - r['baseline'], '{:+.0f}'):>8}"
                  f"{_f(np.mean(fin >= WIDE_MS) if fin.size else NAN):>6}  {r['note'][:60]}")
        if stats["vt"]["patients"] < 3:
            print(f"  VT-run beats come from {stats['vt']['patients']} patient(s): the share is theirs, not a population's")
    return stats


def verdict(stats: dict) -> tuple:
    """(code, lines): 0 PASS, 2 FAIL, 1 not run."""
    vt, ab = stats.get("vt"), stats.get("above")
    if not vt or not ab or not vt["beats"] or not ab["beats"]:
        return 1, ["  PRIMARY not run (no VT-run or no from-above beats in INCART)"]
    wide, narrow = vt["wide"][0], 1.0 - ab["wide"][0]
    found_ok = vt["found"] >= MIN_FOUND and ab["found"] >= MIN_FOUND
    share_ok = wide >= MIN_SHARE and narrow >= MIN_SHARE
    lo_n, hi_n = 1.0 - ab["wide"][2], 1.0 - ab["wide"][1]
    lines = [f"  found    VT runs {_f(vt['found'])}, from above {_f(ab['found'])}  ->  "
             f"{'PASS' if found_ok else 'FAIL'} (at least {MIN_FOUND:.2f} each)",
             f"  width    VT-run beats wide {_share(vt['wide'])}, from-above beats narrow "
             f"{_share((narrow, lo_n, hi_n))}  ->  {'PASS' if share_ok else 'FAIL'} "
             f"(at least {MIN_SHARE:.2f} each at {WIDE_MS:.0f} ms)"]
    return (0 if found_ok and share_ok else 2), lines


# ------------------------------------------------------------------ main
def load_model(path: Path, device: str):
    spec = importlib.util.spec_from_file_location("delineator_gate", ROOT / "experiments" / "delineator_gate.py")
    gate = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gate)
    return gate.load_model(path, device)


def incart_records(root: Path) -> list:
    return sorted(Path(root).rglob("I*.hea"), key=lambda p: p.stem)


def download_incart(root: Path, tries: int = DL_TRIES, wait: float = 5.0) -> list:
    """Fetch INCART one record at a time, each retried on PhysioNet's passing
    errors (a 502 midway used to end the whole download). wfdb skips files
    already complete and resumes cut ones, so a rerun fetches only what is
    missing. Returns the records that still failed."""
    import wfdb
    root.mkdir(parents=True, exist_ok=True)
    failed = []
    for i, name in enumerate(INCART_RECORDS, 1):
        for k in range(tries):
            try:
                wfdb.dl_database(INCART_SLUG, str(root), records=[name])
                break
            except Exception as e:                   # noqa: BLE001  retried, then reported
                if k == tries - 1:
                    failed.append(name)
                    print(f"  {name} not downloaded: {type(e).__name__}: {e}", flush=True)
                else:
                    time.sleep(wait * (k + 1))
        if i % 15 == 0 or i == len(INCART_RECORDS):
            print(f"  INCART {i}/{len(INCART_RECORDS)}", flush=True)
    return failed


def svdb_records(root: Path) -> list:
    """SVDB records of the train and validation patients only."""
    from munji_ai.data.loader import _patient_id
    from munji_ai.data.registry import get
    from munji_ai.data.splits import assign
    ds = get("svdb")
    return [p for p in sorted(Path(root).rglob("*.hea"), key=lambda p: p.stem)
            if assign(_patient_id(ds, p.stem)) != "test"]


def run_set(paths: list, dataset: str, predict, lead, channel) -> tuple:
    out, errors = [], []
    t0 = time.time()
    for i, p in enumerate(paths, 1):
        try:
            out.append(measure_record(p, dataset, predict, lead, channel))
        except Exception as e:                       # noqa: BLE001  one bad record must not end the run
            errors.append(f"{p.stem}: {type(e).__name__}: {e}")
        if i % 10 == 0 or i == len(paths):
            print(f"  {dataset} {i}/{len(paths)}  ({time.time() - t0:.0f} s)", flush=True)
    return out, errors


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", type=Path, default=Path("checkpoints/delineator.pt"))
    ap.add_argument("--incart", type=Path, default=Path("data/incart"))
    ap.add_argument("--svdb", type=Path, default=C.RAW_DIR / "svdb")
    ap.add_argument("--sets", nargs="*", default=["incart", "svdb"], choices=["incart", "svdb"])
    ap.add_argument("--download", action="store_true", help="download INCART if it is not there (wfdb, PhysioNet)")
    ap.add_argument("--max-records", type=int, default=0, help="per set (0 = all)")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--seed", type=int, default=0, help="for the record resampling")
    a = ap.parse_args(argv)

    if a.download:
        print(f"INCART into {a.incart} (about 800 MB the first time; complete files are skipped)", flush=True)
        failed = download_incart(a.incart)
        if failed:
            print(f"{len(failed)} records not downloaded ({', '.join(failed)}): run the same command again "
                  "to fetch only those")
            return 1

    from munji_ai.models.delineator import predict_long
    model, ck = load_model(a.checkpoint, a.device)
    print(f"delineator {a.checkpoint} (epoch {ck.get('epoch')}, {ck.get('trained_on', '')})")

    def predict(y):
        return predict_long(model, y, device=a.device)

    from munji_ai.data.registry import get
    plan = {"incart": (incart_records(a.incart), PATCH_LEAD, 0,
                       f"no records under {a.incart} (--download fetches them)"),
            "svdb": (svdb_records(a.svdb) if a.svdb.exists() else [], None, get("svdb").channel,
                     f"no records under {a.svdb} (python -m munji_ai.data.download svdb)")}
    stats = {}
    for ds in a.sets:
        paths, lead, channel, missing = plan[ds]
        if a.max_records:
            paths = paths[:a.max_records]
        if not paths:
            print(f"\n{ds}: {missing}")
            continue
        results, errors = run_set(paths, ds, predict, lead, channel)
        if errors:
            print(f"{len(errors)} records not read: " + "; ".join(errors[:5]) + (" ..." if len(errors) > 5 else ""))
        if not results:
            continue
        title = ("INCART V5 (PRIMARY)" if ds == "incart"
                 else "SVDB, train and validation patients (REPORTED, not a chest lead)")
        stats[ds] = report(results, title, a.seed)
        stats[ds]["records_read"] = len(results)

    print("\nGATE B")
    code, lines = verdict(stats.get("incart", {}))
    print("\n".join(lines))
    n_inc = stats.get("incart", {}).get("records_read", 0)
    if code != 1 and n_inc < len(INCART_RECORDS):
        print(f"  WARNING  {n_inc} of {len(INCART_RECORDS)} INCART records read: the verdict is on those only")
    if code != 1:
        print(f"  PRIMARY  ->  {'PASS' if code == 0 else 'FAIL'}")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
