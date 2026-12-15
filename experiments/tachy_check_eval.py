"""The beat model before the tachycardia alert: do the false ones drop without losing a true one?

    caffeinate -i python experiments/tachy_check_eval.py
    python experiments/tachy_check_eval.py --records 3          # a quick look, not judged

Why. tachy_false_why.py: every one of the 54 false tachycardia alerts on the new patients (3.81 per 24 h, bar F 0.5)
is beats the app counted on top of the real ones, 39 T waves, 14 noise, 1 other; the labels held a median 89 bpm
where the app held 182. The beat model marks QRS complexes (QRS F1 0.996 on its val patients, v3) and already checks
the bradycardia and pause findings in the app (beat_check_eval.py). This asks, by measurement, whether it can check
the tachycardia finding too.

The check (fixed before running), beat_check_eval.py's rule for brady carried over: in each 40 s rate window the
beat model covered whole, ours's tachycardia findings are kept only when the rate engine's rules on the beat model's
beats there give a tachycardia finding too (any: over 100 bpm held over 17 beats, or 180 held 30 s); a window it did
not cover whole keeps every finding (no evidence against them: UNSURE sends). A held finding works as the gate's
rejection does: the window counts as one without it. Nothing is added and no threshold is new. Each signal is run
twice, the app today (now_p: the beat model check on brady and pause) and the app with the check, as
tachy_rules_eval.record_job runs a record: the tachycardia findings are the only difference.

The data (fixed before running), no test split:
    false alerts: the new Icentia11k patients of tachy_rules_eval.py (300, 341 h) whose record had a tachycardia
        alert today, false or matched. The others had no window with the alert's finding, and the check only takes
        findings away: it can give them none.
    true fast rhythms the beat model did not learn from:
        SHDB-AF, shdb_tachy_eval.py's stretches: its labelled alerts that are FAST and REAL (55, 7 patients);
        LTAFDB's val split, from tachy_rules_eval.py: stretches as SHDB-AF's (shdb_tachy_eval.PRE_SEC before each
            REAL labelled alert's window, POST_SEC after) around its REAL labelled alerts (10).
        LTAFDB's train split is left out: the beat model learnt from it.
    A labelled alert within 30 s of its stretch's end is left out (shdb_tachy_eval.py's rule).

Pass (fixed before running), all must hold:
    A. every record and stretch ran, the beat model without an error; today's false alerts on the new patients are
       those tachy_rules_eval.py found;
    K. of the REAL alerts the app matches today (SHDB-AF and LTAFDB's val split), the check loses none;
    D. the false tachycardia alerts on the new patients, per 24 h, at most half of today's (MAX_SHARE).
    Reported: whether tachy_rules_eval.py's bar F (0.5 per 24 h) would pass with the check; the false alerts left and
    why (the beat model did not cover their window, or its beats give a tachycardia finding too); the rate the beat
    model's beats hold in the true alerts' windows (how near they came to being held).
    PASS: worth building into the app (the decision layer checks the tachycardia finding against the beat model's
    beats as it does brady and pause; Dart), a separate step with approval. FAIL: the app stays as it is.

Expected, written before the run: K holds (the beat model sees the QRS of fast AF); D passes, most of the T waves
and much of the noise dropped, as the beat model marks QRS only. F may still fail, on noise the beat model also
reads as beats and on windows it did not cover whole.

Run again with beat model v3 (written 15 December 2026, before the run; the pipeline review's item 3): on the
machine this ran on before, the beat model may have been v2 (experiments/beat_check_v3_eval.py, why), and the app
ships v3. beat_check_v3_eval.py measured brady and pause with v3, but its tachycardia counts did not go through this
check (its `checked` has no tachycardia part), so this check on v3 has not been measured. The same data, the same
bars, nothing changed; the checkpoints are the app's (app_reference.checkpoint_check passed first), and the results
go to a folder of their own, so the earlier ones stay:
    caffeinate -i python experiments/tachy_check_eval.py --out checkpoints/tachy_check_v3
Expected (ours): A, K and D hold, as before: of the REAL alerts the app matches today, the check loses none, and the
false tachycardia alerts on the new patients come to at most half of today's (before: 54 -> 9 in 341 h, 3.81 -> 0.63
per 24 h). F (0.5 per 24 h) is reported. If K fails, the tachycardia check is the team's decision before the test
split, as the pause check was.

Result with v3 (15 December 2026, 374 s, ours): NOT as expected. A holds. K holds: of the 64 REAL alerts the app
matches today, the check loses none. D fails: the false tachycardia alerts on the new patients come to 54 -> 42 in
341 h (3.81 -> 2.96 per 24 h), over the bar (half of today's, 1.90). F would fail too (2.96). The verdict line is the
one written for v2 ("FAIL: the app stays as it is"), when the app had no tachycardia check yet. With v2 the check
left 9 of the 54; with v3 it leaves 42. Why the 42 stay is in the run's results (checkpoints/tachy_check_v3), not
read here. experiments/tachy_check_app.py on this run: PASS (the decision layer does what was measured).
The team's decision (15 December 2026): the tachycardia check stays on (config.BEAT_CHECK_TACHY), because it loses no
REAL alert here and sends 22% fewer false ones, not because it passed D. No REAL alert lost of 64 still allows a loss
of up to about 5% (95% upper bound, rule of three: 3/64; ours). The false tachycardia alerts on the new patients stay
an open limitation (bar F, 0.5 per 24 h).

Reads only (what tachy_rules_eval.py and shdb_tachy_eval.py fetched and wrote); writes checkpoints/tachy_check/
(OUT_FILE).
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import beat_check_eval as BC  # noqa: E402
import beat_check_more as BM  # noqa: E402
import carry_fix_eval as CF  # noqa: E402
import carry_recheck_eval as G  # noqa: E402
import rate_alert_why as W  # noqa: E402
import rate_vote_eval as V  # noqa: E402
import shdb_tachy_eval as SD  # noqa: E402
import tachy_rules_eval as TR  # noqa: E402

from munji_ai import config as C  # noqa: E402

FS = C.TARGET_FS
OURS, CHECK = BC.OURS, BC.CHECK
BASE, FAMILY = TR.BASE, TR.FAMILY
NOW, WITH = "now", "tachy_check"                             # the app today; with the check
MAX_SHARE = 0.5                                            # bar D: at most this share of today's false alerts
TACHY_RESULTS = TR.OUT / TR.OUT_FILE
SHDB_COUNT = SD.OUT / SD.COUNT_FILE
OUT = Path("checkpoints/tachy_check")
OUT_FILE = "tachy_check_eval.json"
_CHECKED = BC.checked                                      # beat_check_eval's, as imported


# ------------------------------------------------------------------ the check
def tachy_checked(rep, bm_rep, asystole: bool):
    """beat_check_eval.checked, and each tachycardia finding dropped too when the beat model's beats give none."""
    out = _CHECKED(rep, bm_rep, asystole)
    if FAMILY in {f.family for f in bm_rep.findings}:
        return out
    return dataclasses.replace(out, findings=[f for f in out.findings if f.family != FAMILY])


def beat_model_at(bm, covered, t: float) -> dict:
    """The beat model in the 40 s window ending at t (s): did it cover it whole, the rate its beats hold 30 s there,
    and do the rules on them give a tachycardia finding."""
    from munji_ai.eval.eval_rules_holter import reference_report
    from munji_ai.rules import rate_engine as R

    win = int(C.RULES_WINDOW_SEC * FS)
    e = int(round(t * FS))
    s = max(0, e - win)
    b = np.sort(np.asarray(bm, np.int64))
    b = b[(b >= s) & (b < e)] - s
    rep = reference_report(b, 0, e - s)
    return {"whole": bool(np.asarray(covered[s:e], bool).all()),
            "bm_bpm": float(R.held_rates_for(np.diff(b) / FS, C.NOTIFY_SUSTAIN_SEC)[1]) if b.size > 1 else float("nan"),
            "bm_tachy": FAMILY in {f.family for f in rep.findings}}


def app_run(sig, beats, skip, valid, gate_ckpt, beat_ckpt) -> dict:
    """The app today and the app with the check on one signal, as tachy_rules_eval.record_job runs a record: each
    one's tachycardia alerts (tachy_rules_eval.tachy_alerts), the hours read, the patch-on QRS size, the beat model's
    errors, and the beat model at each alert's window (beat_model_at, by time)."""
    from munji_ai.data import template_pairs as TP

    tpl, wide, pw = CF.learnt(sig, TP.TEMPLATE_SEARCH_SEC)
    size = TP.patient_qrs_mv(wide, FS)
    p5 = BC.RG.gate_blocks(gate_ckpt, sig)
    bm, covered, errors = BC.beat_model_beats(sig, p5, valid, BC.segmenter(beat_ckpt))
    alerts, hours = {}, 0.0
    for v in (NOW, WITH):
        V.set_version(BASE)                                      # the app today: no vote, no second search
        BC.checked = tachy_checked if v == WITH else _CHECKED
        try:
            run = G.version_run(sig, beats, skip, p5, bm, covered, pw, tpl)
        finally:
            BC.checked = _CHECKED
            V.restore()
        alerts[v] = TR.tachy_alerts(sig, beats, run, size)
        hours = run["used"] * C.RULES_STRIDE_SEC / 3600.0
    times = {round(a["t"], 3) for v in alerts.values() for a in v["labelled"]}
    times |= {round(t, 3) for v in alerts.values() for t in v["false"][CHECK]}
    return {"alerts": alerts, "hours": hours, "size_mv": size, "errors": list(errors),
            "bm": {str(t): beat_model_at(bm, covered, t) for t in sorted(times)}}


# ------------------------------------------------------------------ the units
def unit_job(args: tuple) -> tuple:
    """One unit: ("icentia", record, extra, gate, beat) a new patient's record; ("ltafdb", record, raw, gate, beat,
    times) a val record's stretches around these REAL labelled alerts; ("shdbaf", record, a, b, folder, gate, beat,
    sig_len) an SHDB-AF stretch. (key, result, note)."""
    kind, name = args[0], args[1]
    key = f"{kind}/{name}" + (f"/{args[2]}" if kind == "shdbaf" else "")
    try:
        if kind == "icentia":
            return key, icentia_unit(*args[1:]), ""
        if kind == "ltafdb":
            return key, ltafdb_unit(*args[1:]), ""
        return key, shdb_unit(*args[1:]), ""
    except Exception as e:                                       # report, do not stop the run
        return key, None, f"{type(e).__name__}: {e}"
    finally:
        BC.checked = _CHECKED
        V.restore()


def icentia_unit(name: str, extra: Path, gate_ckpt, beat_ckpt) -> dict:
    """A new patient's record, whole, as tachy_rules_eval.record_job reads it."""
    from munji_ai.eval import eval_rules_holter as H

    sig, beats, skip = W.load(name, extra, "icentia11k")
    valid = ~H.missing_mask("icentia11k", name, extra, len(sig))
    return app_run(sig, np.sort(np.asarray(beats, np.int64)), skip, valid, gate_ckpt, beat_ckpt)


def ltafdb_unit(name: str, raw: Path, gate_ckpt, beat_ckpt, times: list) -> dict:
    """An LTAFDB val record read as tachy_rules_eval.record_job reads it, cut into stretches (shdb_tachy_eval's
    PRE_SEC and POST_SEC) around these labelled alert times; each stretch run (its alert times in s of the record)."""
    from munji_ai.eval import eval_rules_holter as H

    sig, beats, skip = W.load(name, raw, "ltafdb")
    beats = np.sort(np.asarray(beats, np.int64))
    valid = ~H.missing_mask("ltafdb", name, raw, len(sig))
    rec = {"fs": float(FS), "sig_len": len(sig), "alerts": [{"t": float(t), "fast": True} for t in times]}
    out = []
    for a, b in SD.stretches(rec):
        r = app_run(sig[a:b], beats[(beats >= a) & (beats < b)] - a, skip[a:b], valid[a:b], gate_ckpt, beat_ckpt)
        out.append({"start_s": a / FS, "end_s": b / FS, **r})
    return {"stretches": out}


def shdb_unit(name: str, a: int, b: int, folder: Path, gate_ckpt, beat_ckpt, sig_len: int) -> dict:
    """An SHDB-AF stretch read as shdb_tachy_eval.stretch_job reads it; each labelled alert's FAST (its run's fast
    part against the experts' labels)."""
    import wfdb

    import patient_size_eval as PS
    from munji_ai.data import preprocess as pp
    from munji_ai.eval import eval_rules_holter as H

    z = np.load(SD.stretch_path(folder, name, a, b))
    raw, fs = np.asarray(z["raw"], np.float64), float(z["fs"])
    sig = pp.model_path(np.nan_to_num(raw, nan=0.0, posinf=0.0, neginf=0.0), int(round(fs)))
    stem = str(Path(folder) / name)
    q = SD.beats_of(wfdb.rdann(stem, "qrs"))
    q = q[(q >= a) & (q < b)] - a
    beats = np.sort(np.round(q * len(sig) / max(len(raw), 1)).astype(np.int64))
    starts, labels = SD.rhythm(wfdb.rdann(stem, "atr"))
    miss = SD.missing(raw, fs, len(sig))
    gone = miss | H.outside_annotation(beats, len(sig))
    drop, _ = H.dropout_gaps(beats, gone)
    skip = gone | drop | H.unannotated_mask(beats, len(sig), PS.UNANNOTATED_SEC)
    r = app_run(sig, beats, skip, ~miss, gate_ckpt, beat_ckpt)
    win, t0 = int(C.RULES_WINDOW_SEC * FS), a / fs
    fast = {}
    for lab in r["alerts"][NOW]["labelled"]:
        e = int(round(lab["t"] * FS))
        run = SD.held_run(beats, max(0, e - win), e)
        fast[str(round(lab["t"], 3))] = SD.rhythm_of(starts, labels, sig_len, fs, t0 + run / FS)["fast"]
    return {"start_s": t0, "end_s": t0 + len(raw) / fs, "fast": fast, **r}


def run_jobs(jobs: list, workers: int, log=print) -> list:
    """[unit_job's result] over jobs (in workers processes), in the order they end."""
    import tachy_check_eval as M                               # by module name, so spawned workers find it

    t0 = time.time()
    if workers <= 1:
        results = map(M.unit_job, jobs)
    else:
        import multiprocessing
        from concurrent.futures import ProcessPoolExecutor, as_completed

        ex = ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"))
        results = (f.result() for f in as_completed([ex.submit(M.unit_job, j) for j in jobs]))
    out = []
    for i, r in enumerate(results):
        out.append(r)
        log(f"  {i + 1}/{len(jobs)}  {r[0]}  {time.time() - t0:.0f} s" + (f"  ({r[-1]})" if r[-1] else ""), flush=True)
    if workers > 1:
        ex.shutdown()
    return out


# ------------------------------------------------------------------ the verdict
def true_alerts(done: dict) -> list:
    """Every REAL labelled alert of the true fast rhythms, not within MATCH_SEC of its stretch's end: its source,
    record, time (s of the record), matched today and with the check, and the beat model at its window."""
    from munji_ai.eval.eval_rules_holter import MATCH_SEC

    out = []
    for key, r in sorted(done.items()):
        kind, name = key.split("/")[:2]
        if kind == "icentia":
            continue
        parts = r["stretches"] if kind == "ltafdb" else [r]
        for p in parts:
            with_ = {round(a["t"], 3): a for a in p["alerts"][WITH]["labelled"]}
            for a in p["alerts"][NOW]["labelled"]:
                t = round(a["t"], 3)
                late = p["start_s"] + a["t"] > p["end_s"] - MATCH_SEC
                fast = p["fast"].get(str(t), False) if kind == "shdbaf" else True
                if not a["real"] or not fast or late:
                    continue
                out.append({"source": kind, "record": name, "t": p["start_s"] + a["t"], "now": bool(a[CHECK]),
                            "with": bool(with_.get(t, {}).get(CHECK, False)), **p["bm"].get(str(t), {})})
    return out


def false_alerts(done: dict) -> dict:
    """{version: [(record, time, the beat model at its window)]}: the false tachycardia alerts on the new patients."""
    units = [(key.split("/")[1], r) for key, r in sorted(done.items()) if key.startswith("icentia/")]
    return {v: [(name, t, r["bm"].get(str(round(t, 3)), {}))
                for name, r in units for t in r["alerts"][v]["false"][CHECK]] for v in (NOW, WITH)}


def verdict(done: dict, earlier: dict, hours: float, judged: bool, notes: list) -> tuple:
    """(lines, passed): bars A, K and D; passed {bar: True, False, or None when not judged}."""
    fal = false_alerts(done)
    tru = true_alerts(done)
    n_now, n_with = len(fal[NOW]), len(fal[WITH])
    per = {v: 24.0 * len(fal[v]) / hours if hours else float("nan") for v in (NOW, WITH)}
    left = fal[WITH]
    lines = ["(reported) the app today -> with the check",
             f"  the new patients, daily life: false tachycardia alerts {n_now} -> {n_with} in {hours:.0f} h "
             f"({per[NOW]:.2f} -> {per[WITH]:.2f} per 24 h), from {len({r for r, _, _ in fal[NOW]})} -> "
             f"{len({r for r, _, _ in left})} patients",
             f"    those left: the beat model did not cover their window {sum(not b.get('whole') for _, _, b in left)};"
             f" its beats give a tachycardia finding too "
             f"{sum(bool(b.get('whole') and b.get('bm_tachy')) for _, _, b in left)}"]
    for src, label in (("shdbaf", "SHDB-AF, FAST and REAL"), ("ltafdb", "LTAFDB val, REAL")):
        some = [a for a in tru if a["source"] == src]
        lines.append(f"  {label}: matched {sum(a['now'] for a in some)} -> {sum(a['with'] for a in some)} of "
                     f"{len(some)}, {len({a['record'] for a in some})} records")
    bpm = [a.get("bm_bpm", float("nan")) for a in tru if a["now"]]
    bpm = [b for b in bpm if np.isfinite(b)]
    lines.append(f"  the beat model's rate held 30 s in the true alerts' windows: lowest "
                 f"{min(bpm) if bpm else float('nan'):.0f}, median {np.median(bpm) if bpm else float('nan'):.0f} bpm; "
                 f"windows it did not cover whole {sum(not a.get('whole') for a in tru)}")
    lost = [a for a in tru if a["now"] and not a["with"]]
    for a in lost:
        lines.append(f"  LOST {a['source']} {a['record']} at {SD._hms(a['t'])}: the beat model covered "
                     f"{'all' if a.get('whole') else 'part'}, its rate {a.get('bm_bpm', float('nan')):.0f} bpm")
    errors = sum(len(r["errors"]) for r in done.values() if "errors" in r)
    errors += sum(len(p["errors"]) for r in done.values() for p in r.get("stretches", []))
    differ = [k for k, r in done.items() if k.startswith("icentia/")
              and sorted(round(t, 3) for t in r["alerts"][NOW]["false"][CHECK])
              != sorted(round(t, 3) for t in earlier.get(k.split("/")[1], []))]
    a_ok = not errors and not notes and not differ
    n_matched = sum(a["now"] for a in tru)
    why = "a quick look" if not judged else "A failed" if not a_ok else ""
    k_ok = None if why else not lost
    d_ok = None if why or not n_now else bool(per[WITH] <= MAX_SHARE * per[NOW])
    lines.append(f"A. units not run and the beat model's errors: {errors + len(notes)}; records whose false alerts "
                 f"today differ from tachy_rules_eval.py's: {len(differ)}" + (f" ({', '.join(differ[:3])})" if differ
                                                                              else "")
                 + ("   ok" if a_ok else "   FAILED") + (f" ({'; '.join(notes[:3])})" if notes else ""))
    lines.append(f"K. REAL alerts the app matches today that the check loses: {len(lost)} of {n_matched}; none   "
                 + (f"not judged ({why})" if why else "ok" if k_ok else "LOST"))
    word = f"not judged ({why or 'none today'})" if d_ok is None else "ok" if d_ok else "HIGHER"
    lines.append(f"D. false tachycardia alerts per 24 h on the new patients: {per[NOW]:.2f} -> {per[WITH]:.2f}; at "
                 f"most {MAX_SHARE * per[NOW]:.2f} (half)   {word}")
    lines.append(f"(reported) tachy_rules_eval.py's bar F with the check: {per[WITH]:.2f} per 24 h; at most "
                 f"{TR.MAX_FALSE_24H:g}   " + ("would pass" if per[WITH] <= TR.MAX_FALSE_24H else "would fail"))
    passed = {"K": k_ok, "D": d_ok}
    if k_ok and d_ok:
        lines.append("-> PASS: worth building into the app (the decision layer checks the tachycardia finding against "
                     "the beat model's beats); a separate step, with approval")
    elif k_ok is None or d_ok is None:
        lines.append("-> not judged")
    else:
        lines.append("-> FAIL: the app stays as it is")
    return lines, passed


# ------------------------------------------------------------------ running
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tachy", type=Path, default=TACHY_RESULTS, help="tachy_rules_eval.py's results")
    ap.add_argument("--shdb-count", type=Path, default=SHDB_COUNT, help="shdb_tachy_eval.py's step 1 count")
    ap.add_argument("--raw", type=Path, default=C.RAW_DIR)
    ap.add_argument("--extra", type=Path, default=BM.EXTRA)
    ap.add_argument("--gate-ckpt", type=Path, default=Path("checkpoints/quality_gate.pt"))
    ap.add_argument("--beat-ckpt", type=Path, default=BC.BEAT_CKPT)
    ap.add_argument("--records", type=int, default=None, help="the first N of each kind only: a quick look")
    ap.add_argument("--workers", type=int, default=max(1, min(4, (os.cpu_count() or 2) - 1)))
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args(argv)

    for p, what in ((a.tachy, "tachy_rules_eval.py's results"), (a.shdb_count, "shdb_tachy_eval.py's count"),
                    (a.gate_ckpt, "quality gate"), (a.beat_ckpt, "beat model")):
        if not p.exists():
            print(f"no {what} at {p}")
            return 1
    res = json.loads(a.tachy.read_text())
    count = json.loads(a.shdb_count.read_text())["records"]
    recs = res["records"]
    hours = sum(r["hours"] for k, r in recs.items() if k.startswith("icentia_new/"))
    earlier = {k.split("/", 1)[1]: r["false"][CHECK] for k, r in recs.items() if k.startswith("icentia_new/")}
    icentia = [k.split("/", 1)[1] for k, r in sorted(recs.items()) if k.startswith("icentia_new/")
               and (r["false"][CHECK] or any(x[CHECK] for x in r["labelled"]))]
    ltafdb = {k.split("/", 1)[1]: [x["t"] for x in r["labelled"] if x["real"]] for k, r in sorted(recs.items())
              if k.startswith("ltafdb/") and r["split"] == "val" and any(x["real"] for x in r["labelled"])}
    shdb = [(n, s, e) for n in sorted(count) for s, e in SD.stretches(count[n])]
    if a.records is not None:
        icentia, shdb = icentia[:a.records], shdb[:a.records]
        ltafdb = dict(list(ltafdb.items())[:a.records])
    folder = a.extra / SD.DATASET
    jobs = ([("icentia", n, a.extra, a.gate_ckpt, a.beat_ckpt) for n in icentia]
            + [("ltafdb", n, a.raw, a.gate_ckpt, a.beat_ckpt, t) for n, t in ltafdb.items()]
            + [("shdbaf", n, s, e, folder, a.gate_ckpt, a.beat_ckpt, count[n]["sig_len"]) for n, s, e in shdb])
    print(f"  new patients with a tachycardia alert today: {len(icentia)} (of {len(earlier)}, {hours:.0f} h); "
          f"LTAFDB val records with REAL alerts: {len(ltafdb)}; SHDB-AF stretches: {len(shdb)}", flush=True)
    if a.workers > 1:
        os.environ.setdefault("OMP_NUM_THREADS", "1")
    t0 = time.time()
    done, notes = {}, []
    for key, r, note in run_jobs(jobs, a.workers):
        if r is None:
            notes.append(f"{key}: {note}")
        else:
            done[key] = r
    lines, passed = verdict(done, {n: earlier[n] for n in icentia}, hours, a.records is None, notes)
    print("\nTHE BEAT MODEL BEFORE THE TACHYCARDIA ALERT\n" + "\n".join(lines), flush=True)
    a.out.mkdir(parents=True, exist_ok=True)
    path = a.out / OUT_FILE
    path.write_text(json.dumps({"lines": lines, "passed": passed, "judged": a.records is None,
                                "beat_ckpt": str(a.beat_ckpt), "true": true_alerts(done),
                                "false": false_alerts(done), "units": done, "notes": notes}, indent=1, default=float))
    print(f"\n{time.time() - t0:.0f} s; results in {path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
