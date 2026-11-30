"""Gate C for the delineator: the WCT rule on real VT and in daily life.

    python experiments/delineator_gate_c.py --checkpoint checkpoints/delineator.pt
    python experiments/delineator_gate_c.py --negatives nsrdb svdb      # quicker: LTAFDB is the long one
    python experiments/delineator_gate_c.py --max-records 2             # smoke test

Why
---
Gate B failed on width alone: at 120 ms only 0.73 of VT-run beats in INCART
V5 read wide (the delineator reads VT beats narrower than they are), while
fast beats from above read narrow (0.99). Width against the patient's own
baseline separated them better (run level AUC 0.988 against 0.964; best cut
+16 ms, picked there). Gate C asks whether a rule built on that change
catches sustained VT, the 30 s ARIC alert, without alarming in daily life.

The rule (fixed before the first run, docs/delineator.md)
---------------------------------------------------------
beats     the delineator's own QRS complexes (no separate detector), on the
          loader's model path and channel
baseline  as at patch-on: the median QRS width of the record's first 30
          resting beats (both RR intervals 0.6 to 1.5 s), outside any
          stretch whose rhythm token is ventricular, paced, noisy or unknown
          (template_wct.CAL_EXCLUDED); fixed for the whole record. Fewer than
          10 such beats: no baseline, so no alert in that record.
decision  at the end of every stride (2.5 s on CUDB and VFDB, 5 s on the long
          negative sets), over the last 30 s of beats (30 s of beats, as the
          decision layer asks):
            rate    60 / the rate engine's trimmed mean of the RR intervals
                    (3/16 off each end), over 120 bpm (ARIC: wide QRS
                    tachycardia over 120 bpm sustained over 30 s)
            change  the median QRS width of those beats minus the baseline,
                    +16 ms or more (Gate B's run-level cut on INCART, kept)
alert     the first decision of every episode, re-armed after 30 s without
          the condition (template_wct.alert_times, as the decision layer).
          As in the template rule and the rate engine, the trimmed mean lets
          the 30 s hold a few slower beats, so VT of about 20 s at 150 bpm
          can alert; it is scored as VT under 30 s, not as a false alert.

Scored as the template rule was (template_wct.score), on the same records:
VT episodes of 30 s or more in CUDB and VFDB should alert; shorter ones are
reported; alerts in VF are counted apart; every other alert is false, per
24 h: CUDB and VFDB outside VT and VF, NSRDB, LTAFDB and SVDB (their
annotated span). Test-split patients are skipped (eval_beats_model.eligible).
Long records run through the delineator in 30 min chunks with 10 s either
side, so memory stays small.

Pass criteria
-------------
PRIMARY   more sustained VT episodes alerted than the best template rule
          (8 of 11), at no more than 0.29 false alerts per 24 h on NSRDB
          (the wearable-defibrillator goal used for ShockableNet)
REPORTED  false alerts on LTAFDB, SVDB, CUDB and VFDB; VT under 30 s; two
          variants beside it, not gated: the same rule over 100 bpm (the
          client's VT is over 100) and ARIC as written (median width 120 ms
          or more, no baseline); per VT episode: rate on the signal and from
          the delineator's beats, baseline, width, change, delay; false
          alerts by record with the rhythm label at the alert.

The cuts come from INCART (Gate B), not from these records, so this tests
the rule rather than fitting it. Reads only.
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from munji_ai import config as C  # noqa: E402
from munji_ai.data.delineation import MIN_WAVE_MS, WAVE_ID  # noqa: E402
from munji_ai.data.windows import _episode_bpm, rhythm_intervals  # noqa: E402
from munji_ai.rules.rate_engine import _trimmed_mean  # noqa: E402


def _experiment(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "experiments" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


T = _experiment("template_wct")        # its episodes, alert re-arming and scoring, unchanged

SUSTAIN = T.SUSTAIN                    # 30 s
POS_STEP = T.POS_STEP                  # 2.5 s
NEG_STEP = 5.0
REST_RR = (0.6, 1.5)                   # s, 40 to 100 bpm
BASELINE_BEATS = 30
MIN_BASELINE = 10
CHANGE_MS = 16.0                       # Gate B, INCART run level
WIDE_MS = float(C.NARROW_QRS_MS)       # 120
TEMPLATE_BEST = 8                      # sustained VT episodes alerted by the best template rule
TEMPLATE_OF = 11
MAX_FALSE_NSRDB = 0.29                 # per 24 h
CHUNK_SEC, MARGIN_SEC = 1800.0, 10.0
PRIMARY = "change, over 120 bpm"
CONFIGS = [
    (PRIMARY, {"R": 120.0, "measure": "change", "cut": CHANGE_MS}),
    ("change, over 100 bpm", {"R": 100.0, "measure": "change", "cut": CHANGE_MS}),
    ("width 120 ms, over 120 bpm", {"R": 120.0, "measure": "width", "cut": WIDE_MS}),
]
NAN = float("nan")


# ------------------------------------------------------------------ beats
def qrs_spans(mask, fs: int) -> tuple:
    """(onsets, ends) of every QRS run in a mask, end inclusive, runs shorter
    than MIN_WAVE_MS dropped: delineation.qrs_bounds, vectorised for 24 h."""
    q = (np.asarray(mask) == WAVE_ID["QRS"]).astype(np.int8)
    d = np.diff(np.concatenate([[0], q, [0]]))
    on, end = np.flatnonzero(d == 1), np.flatnonzero(d == -1) - 1
    keep = end - on + 1 >= int(round(MIN_WAVE_MS["QRS"] * fs / 1000.0))
    return on[keep], end[keep]


def predict_chunked(predict, x: np.ndarray, fs: int, chunk_sec: float = CHUNK_SEC,
                    margin_sec: float = MARGIN_SEC) -> np.ndarray:
    """The delineator's mask over a long record, chunk by chunk, each chunk
    seen with margin_sec either side (24 h whole would need gigabytes for the
    averaged probabilities)."""
    n = len(x)
    step, m = int(chunk_sec * fs), int(margin_sec * fs)
    out = np.zeros(n, np.int8)
    for a in range(0, n, step):
        b = min(n, a + step)
        lo, hi = max(0, a - m), min(n, b + m)
        out[a:b] = predict(x[lo:hi])[a - lo:b - lo]
    return out


def baseline(t: np.ndarray, w: np.ndarray, blocked: list) -> tuple:
    """(median width ms, time s when complete, beats used) of the first
    BASELINE_BEATS resting beats outside the blocked stretches; NaN, NaN when
    fewer than MIN_BASELINE."""
    rr = np.diff(t)
    before, after = np.r_[np.inf, rr], np.r_[rr, np.inf]
    lo, hi = REST_RR
    ok = (before >= lo) & (before <= hi) & (after >= lo) & (after <= hi)
    for s, e in blocked:
        ok &= ~((t >= s) & (t < e))
    idx = np.flatnonzero(ok)[:BASELINE_BEATS]
    if idx.size < MIN_BASELINE:
        return NAN, NAN, int(idx.size)
    return float(np.median(w[idx])), float(t[idx[-1]]), int(idx.size)


def decisions(t: np.ndarray, w: np.ndarray, base: float, duration: float, step: float, rmin: float) -> dict:
    """At the end of every stride, over the last 30 s of beats: whether 30 s
    of beats are there, the rate, and (where the rate is over rmin) the
    median width and its change from the baseline."""
    t_end = np.arange(SUSTAIN, duration + 1e-9, step)
    n = t_end.size
    ok = np.zeros(n, bool)
    bpm, width = np.full(n, np.nan), np.full(n, np.nan)
    i0 = np.searchsorted(t, t_end - SUSTAIN, side="right")
    j0 = np.searchsorted(t, t_end, side="right")
    need = SUSTAIN - 60.0 / C.VT_MIN_BPM
    for k in range(n):
        i, j = int(i0[k]), int(j0[k])
        if j - i < 3 or t[j - 1] - t[i] < need:
            continue
        ok[k] = True
        m = _trimmed_mean(np.sort(np.diff(t[i:j])), C.RATE_RUN_TRIM)
        bpm[k] = 60.0 / m if m > 0 else np.nan
        if bpm[k] > rmin:
            width[k] = float(np.median(w[i:j]))
    return {"t": t_end, "ok": ok, "bpm": bpm, "width": width, "change": width - base}


def config_alerts(dec: dict, cfg: dict, step: float) -> np.ndarray:
    with np.errstate(invalid="ignore"):
        cond = dec["ok"] & (dec["bpm"] > cfg["R"]) & (dec[cfg["measure"]] >= cfg["cut"])
    return T.alert_times(dec["t"], cond, step)


# ------------------------------------------------------------------ record
def process(rec, predict, negative: bool, step: float) -> dict:
    """One record as the app would run it: the delineator's beats, the
    baseline, the decisions and every configuration's alerts, with the VT
    episodes for scoring. Negative sets are read over their annotated span."""
    fs = rec.fs
    lo, hi = 0, len(rec.signal)
    if negative and len(rec.beat_samples) >= 2:
        lo, hi = int(rec.beat_samples.min()), int(rec.beat_samples.max()) + 1
    x = rec.signal[lo:hi]
    ivs = [((max(s, lo) - lo) / fs, (min(e, hi) - lo) / fs, lab)
           for s, e, lab in rhythm_intervals(rec) if e > lo and s < hi]
    blocked = [(s, e) for s, e, tok in T.raw_intervals(rec, lo, hi) if tok in T.CAL_EXCLUDED]
    on, end = qrs_spans(predict_chunked(predict, x, fs), fs)
    t, w = on / fs, (end - on) * 1000.0 / fs
    base, base_t, base_n = baseline(t, w, blocked)
    dec = decisions(t, w, base, len(x) / fs, step, min(c["R"] for _, c in CONFIGS))
    alerts = {name: config_alerts(dec, c, step) for name, c in CONFIGS}
    episodes = []
    for s, e, lab in ivs:
        if lab != "VT":
            continue
        i, j = np.searchsorted(t, [s, e])
        ref = _episode_bpm(x[int(s * fs):int(e * fs)], fs)
        mw = float(np.median(w[i:j])) if j > i else NAN
        episodes.append({"s": s, "e": e, "dur": e - s, "rate_sig": float(ref) if ref else NAN,
                         "rate_beats": float(60.0 / np.median(np.diff(t[i:j]))) if j - i >= 3 else NAN,
                         "beats": int(j - i), "width": mw, "change": mw - base,
                         "baseline": "none" if not np.isfinite(base_t) else ("before" if base_t <= s else "after")})
    return {"dataset": rec.dataset, "name": rec.name, "patient": rec.patient, "hours": len(x) / fs / 3600.0,
            "n_beats": int(t.size), "ivs": ivs, "baseline": base, "baseline_t": base_t, "baseline_n": base_n,
            "alerts": alerts, "episodes": episodes}


# ------------------------------------------------------------------ report
def report(results: list) -> dict:
    hours = defaultdict(float)
    for r in results:
        hours[r["dataset"]] += r["hours"]
    print("\n" + ", ".join(f"{k} {v:.1f} h" for k, v in hours.items()))
    nob = [r for r in results if not np.isfinite(r["baseline"])]
    print(f"records without a baseline: {len(nob)} of {len(results)}"
          + (" (" + ", ".join(f"{r['dataset']} {r['name']}" for r in nob[:12]) + (" ..." if len(nob) > 12 else "") + ")"
             if nob else ""))
    sc = {name: T.score(results, name) for name, _ in CONFIGS}
    eps = [(r, ep) for r in results for ep in r["episodes"]]
    long_ = [(r, ep) for r, ep in eps if ep["dur"] >= SUSTAIN]

    names = [n for n, _ in CONFIGS]
    print("\nVT episodes of 30 s or more (times from the start of the record)")
    print(f"{'set':<6}{'record':<8}{'start':>8}{'dur':>5}{'rate':>6}{'beats':>7}{'n':>5}{'base':>6}{'width':>7}"
          f"{'change':>8}{'baseline':>9}" + "".join(f"{k + 1:>6}" for k in range(len(names))))
    for r, ep in long_:
        key = (r["dataset"], r["name"], ep["s"])
        delays = [sc[n]["caught"][key] for n in names]
        print(f"{r['dataset']:<6}{r['name']:<8}{T._mmss(ep['s']):>8}{ep['dur']:>5.0f}{T._f(ep['rate_sig']):>6}"
              f"{T._f(ep['rate_beats']):>7}{ep['beats']:>5}{T._f(r['baseline']):>6}{T._f(ep['width']):>7}"
              f"{T._f(ep['change'], '{:+.0f}'):>8}{ep['baseline']:>9}" + "".join(f"{T._f(d):>6}" for d in delays))
    print("(rate: on the signal; beats: from the delineator's QRS; n: its beats in the episode; base, width,\n"
          " change: ms; baseline: learnt before or after the episode; 1..3: seconds from the episode start to\n"
          " the alert of each configuration below, '-' none)")

    sets = list(hours)
    print(f"\nVT columns: episodes alerted / episodes. False alerts per 24 h.")
    print(f"{'':<4}{'configuration':<30}{'VT>=30s':>9}{'VT<30s':>8}{'in VF':>7}" + "".join(f"{s:>9}" for s in sets))
    for k, name in enumerate(names, 1):
        s = sc[name]
        print(f"{k:<4}{name:<30}{s['long'][0]:>5}/{s['long'][1]:<3}{s['short'][0]:>4}/{s['short'][1]:<3}"
              f"{s['vf']:>7}" + "".join(f"{s['false'][d] / (hours[d] / 24.0):>9.2f}" for d in sets))
    print(f"(1 is the rule under test; 2 and 3 are reported beside it. Change: median width minus the\n"
          f" patient's baseline, +{CHANGE_MS:.0f} ms or more. Template rule for comparison: {TEMPLATE_BEST} of "
          f"{TEMPLATE_OF})")

    fl = sc[PRIMARY]["false_list"]
    print(f"\nFalse alerts, '{PRIMARY}': {len(fl)}" + (" (most first; time and rhythm label at the alert)" if fl else ""))
    by_rec = defaultdict(list)
    for d, n, a, lab in fl:
        by_rec[(d, n)].append((a, lab))
    for (d, n), v in sorted(by_rec.items(), key=lambda kv: -len(kv[1]))[:25]:
        print(f"  {d} {n}: {len(v)}  " + ", ".join(f"{T._mmss(a)} {lab}" for a, lab in v[:6])
              + (" ..." if len(v) > 6 else ""))
    return {"scores": sc, "hours": dict(hours), "n_long": len(long_)}


def verdict(rep: dict) -> tuple:
    """(code, lines): 0 PASS, 2 FAIL, 1 not run."""
    sc, hours = rep["scores"][PRIMARY], rep["hours"]
    if not rep["n_long"] or "nsrdb" not in hours:
        return 1, ["  PRIMARY not run (needs the VT episodes of CUDB/VFDB and NSRDB)"]
    caught, n = sc["long"]
    per_day = sc["false"]["nsrdb"] / (hours["nsrdb"] / 24.0)
    vt_ok, fa_ok = caught > TEMPLATE_BEST, per_day <= MAX_FALSE_NSRDB
    lines = [f"  VT       {caught} of {n} sustained episodes  ->  {'PASS' if vt_ok else 'FAIL'} "
             f"(more than the template rule's {TEMPLATE_BEST} of {TEMPLATE_OF})",
             f"  NSRDB    {per_day:.2f} false alerts per 24 h  ->  {'PASS' if fa_ok else 'FAIL'} "
             f"(at most {MAX_FALSE_NSRDB})"]
    if n != TEMPLATE_OF:
        lines.append(f"  NOTE     {n} sustained episodes here, {TEMPLATE_OF} in the template run: compare with care")
    return (0 if vt_ok and fa_ok else 2), lines


# ------------------------------------------------------------------ main
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", type=Path, default=Path("checkpoints/delineator.pt"))
    ap.add_argument("--positives", nargs="*", default=["cudb", "vfdb"])
    ap.add_argument("--negatives", nargs="*", default=["nsrdb", "svdb", "ltafdb"])
    ap.add_argument("--raw", type=Path, default=C.RAW_DIR)
    ap.add_argument("--max-records", type=int, default=0, help="per set (0 = all)")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--batch", type=int, default=64, help="delineator windows per forward pass")
    a = ap.parse_args(argv)

    from munji_ai.data.loader import load_record
    from munji_ai.eval.eval_beats_model import eligible
    from munji_ai.models.delineator import predict_long
    model, ck = _experiment("delineator_gate").load_model(a.checkpoint, a.device)
    print(f"delineator {a.checkpoint} (epoch {ck.get('epoch')}, {ck.get('trained_on', '')})")

    def predict(y):
        return predict_long(model, y, device=a.device, batch=a.batch)

    order = list(a.positives) + list(a.negatives)
    jobs = [(ds, name) for ds in order for name in eligible(ds, a.raw, a.max_records)]
    if not jobs:
        print("no records")
        return 1
    print(f"{len(jobs)} records (train and validation patients only)")
    t0, results, failed = time.time(), [], []
    for ds, name in jobs:
        t1 = time.time()
        try:
            neg = ds in a.negatives
            r = process(load_record(ds, name, a.raw), predict, neg, NEG_STEP if neg else POS_STEP)
        except Exception as e:                       # noqa: BLE001  one bad record must not end the run
            failed.append(f"{ds} {name}: {type(e).__name__}: {e}")
            print(f"  {ds} {name}: FAILED {type(e).__name__}: {e}", flush=True)
            continue
        results.append(r)
        print(f"  {ds} {name}: {r['hours']:.1f} h, {r['n_beats']} beats, baseline "
              + (f"{r['baseline']:.0f} ms at {T._mmss(r['baseline_t'])}" if np.isfinite(r["baseline"]) else "none")
              + f", {len(r['episodes'])} VT, {len(r['alerts'][PRIMARY])} alerts, {time.time() - t1:.0f} s", flush=True)
    if not results:
        print("no record could be read")
        return 1
    rep = report(results)
    if failed:
        print(f"\n{len(failed)} records failed: " + "; ".join(failed[:8]))
    print("\nGATE C")
    code, lines = verdict(rep)
    print("\n".join(lines))
    if code != 1:
        print(f"  PRIMARY  ->  {'PASS' if code == 0 else 'FAIL'}")
    print(f"\n{time.time() - t0:.0f} s")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
