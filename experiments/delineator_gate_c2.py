"""Gate C2: QRS width at the rate engine's beats, beside the template rule.

    python experiments/delineator_gate_c2.py --checkpoint checkpoints/delineator.pt --device mps
    python experiments/delineator_gate_c2.py --max-records 2               # smoke test

Why
---
Gate C failed (6 of 11 sustained VT episodes): on CUDB and VFDB the
delineator found about twice the beats inside VT and read them narrower than
the patient's own beat, so the change from the baseline was negative in 10
of 11 episodes. It was splitting the wide VT complex into pieces. In Gate B
the beats came from the annotation and the width separated well. So here the
beats come from the rate engine's detector, exactly as the template rule gets
them (template_wct: detect_beats on every 40 s window afresh), and the
delineator only measures the width of the QRS that holds each detected beat.

The rule (fixed before the first run, docs/delineator.md)
---------------------------------------------------------
beats     template_wct's: every window's own detected R peaks
width     the delineator's QRS that holds each R peak, or the nearest within
          100 ms (delineator_gate_b.widths_at); none, no width
baseline  the median width of the beats of the template's own patch-on
          stretch (template_wct, dominant calibration); no template, no
          baseline, so no alert, as the template rule
decision  at every window end, over its last 30 s of beats (30 s of beats,
          as the decision layer): the rate engine's trimmed-mean rate over
          120 bpm, and the median width of those beats minus the baseline
          +16 ms or more (Gate B's cut, kept; at least half the beats must
          have a width)
alert     first decision of every episode, re-armed after 30 s

Reported in the same run, on the same beats and templates: every template
rule configuration (template_wct.CONFIGS, gate off), so the 8 of 11 it is
compared with is measured here and not quoted; and each of them OR the width
rule. Which of those is best is picked on these 11 episodes, so a best row
there is a direction, not a result.

Pass criteria
-------------
PRIMARY   the width rule over 120 bpm: more sustained VT episodes alerted than
          the best template rule in this run, at no more than 0.29 false
          alerts per 24 h on NSRDB
REPORTED  the width rule over 100 bpm; the template configurations and their
          union with the width rule; per episode detail; false alerts.

Scored as Gate C and the template rule (template_wct.score). Test-split
patients are skipped. Reads only.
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
from munji_ai.data.windows import _episode_bpm  # noqa: E402
from munji_ai.rules.rate_engine import _trimmed_mean  # noqa: E402


def _experiment(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "experiments" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


T = _experiment("template_wct")
GB = _experiment("delineator_gate_b")
GC = _experiment("delineator_gate_c")

SUSTAIN = T.SUSTAIN
CHANGE_MS = GC.CHANGE_MS
MAX_FALSE_NSRDB = GC.MAX_FALSE_NSRDB
PRIMARY = "width, over 120 bpm"
WIDTH_CONFIGS = [(PRIMARY, 120.0), ("width, over 100 bpm", 100.0)]
TEMPLATE_CONFIGS = T.configs(False)
NAN = float("nan")


# ------------------------------------------------------------------ rules
def template_cond(dec: dict, onset: dict, c: dict) -> np.ndarray:
    """Per window, the template configuration's condition
    (template_wct.config_alerts before alert_times)."""
    with np.errstate(invalid="ignore"):
        cond = dec["ok"] & (dec["frac"][T._unlike_key(c)] >= T.FRACTION) & (dec["bpm"] > c["R"])
        if c["M"] is not None:
            cond &= dec["mono"] >= c["M"]
        if c["stab"]:
            cond &= dec["stab"] <= T.STABILITY_MS
    if c["onset"]:
        cond &= onset[c["R"]]
    return cond


def width_table(ends, wbeats, pos, wpos, base: float, fs: int) -> dict:
    """Per window end, over its last 30 s of its own beats: enough beats, the
    rate, and the median width minus the baseline."""
    n = len(ends)
    ok = np.zeros(n, bool)
    bpm, change = np.full(n, np.nan), np.full(n, np.nan)
    S30 = int(SUSTAIN * fs)
    need = SUSTAIN - 60.0 / C.VT_MIN_BPM
    for w in range(n):
        b = wbeats[w]
        b = b[b >= ends[w] - S30]
        if b.size < 3 or (b[-1] - b[0]) / fs < need:
            continue
        ok[w] = True
        m = _trimmed_mean(np.sort(np.diff(b) / fs), C.RATE_RUN_TRIM)
        bpm[w] = 60.0 / m if m > 0 else np.nan
        idx = T.index_of(pos, b)
        ww = wpos[idx]
        ww = ww[np.isfinite(ww)]
        if ww.size >= max(3, b.size / 2):
            change[w] = float(np.median(ww)) - base
    return {"t": ends / fs, "ok": ok, "bpm": bpm, "change": change}


def width_cond(wt: dict, R: float) -> np.ndarray:
    with np.errstate(invalid="ignore"):
        return wt["ok"] & (wt["bpm"] > R) & (wt["change"] >= CHANGE_MS)


# ------------------------------------------------------------------ record
def process(rec, predict, negative: bool, step: float) -> dict:
    """The template rule as template_wct.process runs it (gate off), and the
    width rule on the same beats, for one record."""
    b = T.beats_and_template(rec, step, annotated_span=negative)
    x, fs, ivs = b["x"], b["fs"], b["ivs"]
    ends, wbeats, pos, si, ts, first = b["ends"], b["wbeats"], b["pos"], b["si"], b["ts"], b["first"]

    u = {k: T.unlike(b["corr"], k) for k in {T._unlike_key(c) for _, c in TEMPLATE_CONFIGS}}
    dec = T.decision_table(ends, wbeats, pos, u, b["ext"], b["L"], b["lag"], fs, None)
    runs = {R: T.onset_runs(ts, R) for R in {c["R"] for _, c in TEMPLATE_CONFIGS}}
    onset = {R: T.onset_ok(dec["t"], ts, *runs[R]) for R in runs}
    tcond = {name: template_cond(dec, onset, c) for name, c in TEMPLATE_CONFIGS}

    on, end = GC.qrs_spans(GC.predict_chunked(predict, x, fs), fs)
    wpos = GB.widths_at(pos, on, end)
    base = NAN
    if first is not None:
        cal = si[(ts >= first[0]) & (ts < first[1])]
        cw = wpos[cal]
        if np.isfinite(cw).sum() >= 3:
            base = float(np.nanmedian(cw))
    wt = width_table(ends, wbeats, pos, wpos, base, fs)
    wcond = {name: width_cond(wt, R) for name, R in WIDTH_CONFIGS}

    t = dec["t"]
    alerts = {f"template: {n}": T.alert_times(t, c, step) for n, c in tcond.items()}
    alerts.update({n: T.alert_times(t, c, step) for n, c in wcond.items()})
    alerts.update({f"template: {n} OR width": T.alert_times(t, c | wcond[PRIMARY], step) for n, c in tcond.items()})

    unlike = T.unlike(b["corr"], ("shape", False, T.SHOW_C))
    episodes = []
    for s, e, lab in ivs:
        if lab != "VT":
            continue
        i, j = np.searchsorted(ts, [s, e])
        k = si[i:j]
        ww = wpos[k]
        mw = float(np.nanmedian(ww)) if np.isfinite(ww).any() else NAN
        ref = _episode_bpm(x[int(s * fs):int(e * fs)], fs)
        episodes.append({"s": s, "e": e, "dur": e - s, "rate_sig": float(ref) if ref else NAN,
                         "rate_det": float(60.0 / np.median(np.diff(ts[i:j]))) if j - i >= 3 else NAN,
                         "beats": int(j - i), "found": float(np.mean(np.isfinite(ww))) if ww.size else NAN,
                         "width": mw, "change": mw - base,
                         "unlike": float(np.mean(unlike[k])) if first is not None and k.size else NAN,
                         "template": "none" if first is None else ("before" if first[1] <= s else "after")})
    return {"dataset": rec.dataset, "name": rec.name, "patient": rec.patient, "hours": len(x) / fs / 3600.0,
            "n_beats": int(len(ts)), "ivs": ivs, "baseline": base, "template_at": first[1] if first else None,
            "alerts": alerts, "episodes": episodes}


# ------------------------------------------------------------------ report
def report(results: list) -> dict:
    hours = defaultdict(float)
    for r in results:
        hours[r["dataset"]] += r["hours"]
    print("\n" + ", ".join(f"{k} {v:.1f} h" for k, v in hours.items()))
    nob = [r for r in results if not np.isfinite(r["baseline"])]
    print(f"records without a template (no baseline, no alert): {len(nob)} of {len(results)}")
    names = list(results[0]["alerts"])
    sc = {n: T.score(results, n) for n in names}
    long_ = [(r, ep) for r in results for ep in r["episodes"] if ep["dur"] >= SUSTAIN]

    best_t = max((n for n in names if n.startswith("template: ") and not n.endswith(" OR width")),
                 key=lambda n: sc[n]["long"][0])
    show = [PRIMARY, best_t, f"{best_t} OR width"]
    print("\nVT episodes of 30 s or more (times from the start of the record)")
    print(f"{'set':<6}{'record':<8}{'start':>8}{'dur':>5}{'rate':>6}{'det':>5}{'found':>7}{'base':>6}{'width':>7}"
          f"{'change':>8}{'shape':>7}{'template':>9}{'W':>5}{'T':>5}{'T|W':>5}")
    for r, ep in long_:
        key = (r["dataset"], r["name"], ep["s"])
        d = [sc[n]["caught"][key] for n in show]
        print(f"{r['dataset']:<6}{r['name']:<8}{T._mmss(ep['s']):>8}{ep['dur']:>5.0f}{T._f(ep['rate_sig']):>6}"
              f"{T._f(ep['rate_det']):>5}{T._f(ep['found'], '{:.0%}'):>7}{T._f(r['baseline']):>6}"
              f"{T._f(ep['width']):>7}{T._f(ep['change'], '{:+.0f}'):>8}{T._f(ep['unlike'], '{:.0%}'):>7}"
              f"{ep['template']:>9}" + "".join(f"{T._f(v):>5}" for v in d))
    print(f"(rate: on the signal; det: from the detector; found: share of its beats the delineator\n"
          f" measured; base, width, change: ms; shape: share of beats unlike the template (C {T.SHOW_C});\n"
          f" W, T, T|W: seconds to the alert of '{PRIMARY}', '{best_t}' and both, '-' none)")

    sets = list(hours)
    print("\nVT columns: episodes alerted / episodes. False alerts per 24 h.")
    print(f"{'configuration':<52}{'VT>=30s':>9}{'VT<30s':>8}{'in VF':>7}" + "".join(f"{s:>9}" for s in sets))
    for n in [PRIMARY, WIDTH_CONFIGS[1][0]] + [n for n in names if n.startswith("template: ")]:
        s = sc[n]
        print(f"{n[:51]:<52}{s['long'][0]:>5}/{s['long'][1]:<3}{s['short'][0]:>4}/{s['short'][1]:<3}"
              f"{s['vf']:>7}" + "".join(f"{s['false'][d] / (hours[d] / 24.0):>9.2f}" for d in sets))
    print(f"(width: median QRS width of the window's beats minus the baseline, +{CHANGE_MS:.0f} ms or more;\n"
          f" template rows are template_wct's configurations, gate off, measured here; 'OR width': either)")

    fl = sc[PRIMARY]["false_list"]
    print(f"\nFalse alerts, '{PRIMARY}': {len(fl)}" + (" (most first; time and rhythm label at the alert)" if fl else ""))
    by_rec = defaultdict(list)
    for d, n, a, lab in fl:
        by_rec[(d, n)].append((a, lab))
    for (d, n), v in sorted(by_rec.items(), key=lambda kv: -len(kv[1]))[:20]:
        print(f"  {d} {n}: {len(v)}  " + ", ".join(f"{T._mmss(a)} {lab}" for a, lab in v[:6])
              + (" ..." if len(v) > 6 else ""))
    return {"scores": sc, "hours": dict(hours), "n_long": len(long_), "best_template": best_t}


def verdict(rep: dict) -> tuple:
    """(code, lines): 0 PASS, 2 FAIL, 1 not run."""
    sc, hours = rep["scores"], rep["hours"]
    if not rep["n_long"] or "nsrdb" not in hours:
        return 1, ["  PRIMARY not run (needs the VT episodes of CUDB/VFDB and NSRDB)"]
    caught, n = sc[PRIMARY]["long"]
    best = sc[rep["best_template"]]["long"][0]
    per_day = sc[PRIMARY]["false"]["nsrdb"] / (hours["nsrdb"] / 24.0)
    vt_ok, fa_ok = caught > best, per_day <= MAX_FALSE_NSRDB
    return (0 if vt_ok and fa_ok else 2), [
        f"  VT       {caught} of {n} sustained episodes  ->  {'PASS' if vt_ok else 'FAIL'} "
        f"(more than the best template rule here: {best}, '{rep['best_template'][10:]}')",
        f"  NSRDB    {per_day:.2f} false alerts per 24 h  ->  {'PASS' if fa_ok else 'FAIL'} (at most {MAX_FALSE_NSRDB})"]


# ------------------------------------------------------------------ main
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", type=Path, default=Path("checkpoints/delineator.pt"))
    ap.add_argument("--positives", nargs="*", default=["cudb", "vfdb"])
    ap.add_argument("--negatives", nargs="*", default=["nsrdb", "svdb"])
    ap.add_argument("--neg-stride", type=float, default=5.0)
    ap.add_argument("--raw", type=Path, default=C.RAW_DIR)
    ap.add_argument("--max-records", type=int, default=0, help="per set (0 = all)")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--batch", type=int, default=64)
    a = ap.parse_args(argv)

    from munji_ai.data.loader import load_record
    from munji_ai.eval.eval_beats_model import eligible
    from munji_ai.models.delineator import predict_long
    model, ck = _experiment("delineator_gate").load_model(a.checkpoint, a.device)
    print(f"delineator {a.checkpoint} (epoch {ck.get('epoch')}, {ck.get('trained_on', '')})")

    def predict(y):
        return predict_long(model, y, device=a.device, batch=a.batch)

    jobs = [(ds, name) for ds in list(a.positives) + list(a.negatives) for name in eligible(ds, a.raw, a.max_records)]
    if not jobs:
        print("no records")
        return 1
    print(f"{len(jobs)} records (train and validation patients only)")
    t0, results, failed = time.time(), [], []
    for ds, name in jobs:
        t1 = time.time()
        try:
            neg = ds in a.negatives
            r = process(load_record(ds, name, a.raw), predict, neg, a.neg_stride if neg else T.POS_STEP)
        except Exception as e:                       # noqa: BLE001  one bad record must not end the run
            failed.append(f"{ds} {name}: {type(e).__name__}: {e}")
            print(f"  {ds} {name}: FAILED {type(e).__name__}: {e}", flush=True)
            continue
        results.append(r)
        print(f"  {ds} {name}: {r['hours']:.1f} h, {r['n_beats']} beats, baseline "
              + (f"{r['baseline']:.0f} ms" if np.isfinite(r["baseline"]) else "none")
              + f", {len(r['episodes'])} VT, {len(r['alerts'][PRIMARY])} alerts, {time.time() - t1:.0f} s", flush=True)
    if not results:
        print("no record could be read")
        return 1
    rep = report(results)
    if failed:
        print(f"\n{len(failed)} records failed: " + "; ".join(failed[:8]))
    print("\nGATE C2")
    code, lines = verdict(rep)
    print("\n".join(lines))
    if code != 1:
        print(f"  PRIMARY  ->  {'PASS' if code == 0 else 'FAIL'}")
    print(f"\n{time.time() - t0:.0f} s")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
