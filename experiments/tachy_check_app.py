"""The tachycardia check as the app runs it: does the decision layer give the alerts tachy_check_eval.py measured?

    caffeinate -i python experiments/tachy_check_app.py
    python experiments/tachy_check_app.py --records 2          # a quick look, not judged

Why. tachy_check_eval.py measured the check offline: the beat model over the whole signal first, then every rate
window checked (tachy_check_eval.tachy_checked), then the decision layer in window order. The app cannot see ahead:
a beat window comes every 10 s and a rate window every 2.5 s, so the decision layer now holds a rate window's
tachycardia findings, with its brady and absence findings, until the beat model's beats for it are final
(config.BEAT_CHECK_TACHY, DecisionLayer.on_beat_check). This replays tachy_check_eval.py's units through that path
and compares its alerts with the rule's, alert by alert, as beat_check_app.py did for brady and pause. Nothing is
trained or tuned.

The paths, on the same units, the same beat model output, the same reports and the same gate
    today      tachy_check_eval.app_run's run without the check (carry_recheck_eval.version_run), as measured
    the rule   its run with the check (beat_check_eval.checked set to tachy_check_eval.tachy_checked): the candidate
               with the beat model check, the decision layer in window order
    the app    the reports that run handed its ours candidate (carry_fix_eval.reports, kept as handed), every one
               into DecisionLayer.on_rate as it comes, and every beat window in time order into
               rules.beat_check.BeatTrack and DecisionLayer.on_beat_check (the beat window first when both end at the
               same time), then BeatTrack.flush and DecisionLayer.flush (beat_check_app.app_alerts)
    The beat model runs once per unit, in the batches beat_check_eval.beat_model_beats uses (beat_check_app.
    window_centres); the rule's beats and cover come from the same windows (beat_check_app.rule_beats).

The data (fixed before running): tachy_check_eval.py's units, no test split: the new Icentia11k patients whose
record had a tachycardia alert today, LTAFDB val's stretches around its REAL alerts, SHDB-AF's stretches.

Pass (fixed before running), all must hold:
    A. every unit ran, the beat model without an error, and the runs here are the runs measured: each unit's
       tachycardia alerts today and with the check (each false one's time, each labelled one's match) are
       tachy_check_eval.py's, unit for unit, and the rule's alerts are the version run's;
    B. every alert the rule sends, the app sends, of the same kind at the same window time, except a pause just
       before an asystole the app had already sent (that asystole at most BEAT_CHECK_MAX_WAIT_SEC after it), and the
       app sends nothing else the rule does not, except an asystole told twice in one episode (beat_check_app.py's
       two documented differences; counted and listed);
    C. the app's false tachycardia alerts on the new patients not more than the rule's, and of the REAL alerts the
       rule matches (SHDB-AF fast and real, LTAFDB val), the app matches every one;
    D. every asystole the app sends goes out when its window comes (delay 0), and no alert waits longer than
       BEAT_CHECK_MAX_WAIT_SEC.
    Reported: how long the sustained tachycardia alerts waited (delay_s).
    PASS: the decision layer runs the tachycardia check as measured; the Dart port matches tests/test_beat_check.py
    next. FAIL: the differences are listed by unit, and the decision layer is fixed before anything else.

Expected, written before the run: all hold. tests/test_beat_check.py's chain test with the tachycardia check gives
the rule's alerts exactly on built records; the tachycardia alerts wait 10 to 17.5 s.

Run again with beat model v3 (written 15 December 2026, before the run), on tachy_check_eval.py's v3 run:
    caffeinate -i python experiments/tachy_check_app.py --measured checkpoints/tachy_check_v3/tachy_check_eval.json \
        --out checkpoints/tachy_check_v3
The decision layer runs with the pause check on (DecisionConfig(beat_check_pause=True)), as the rule measured it;
the app checks no pause since 15 December 2026 (config.BEAT_CHECK_PAUSE), which leaves the tachycardia alerts as
they are. Expected (ours): all hold, as before.
Result with v3 (15 December 2026, 384 s, ours): PASS, all hold, as expected.
    A. units not run and the beat model's errors 0; runs not as tachy_check_eval.py measured them 0.
    B. alerts: the rule 500, the app 493, the same 492; a pause just before an asystole already sent 8; an asystole
       told twice 1.
    C. false tachycardia alerts on the new patients (341 h): today 54 (3.81 per 24 h), the rule 42 (2.96), the app 42
       (2.96). REAL alerts: 65, of which the rule matches 64 and the app 64 (the one left is not matched today
       either; tachy_check_eval.py's K: 64 matched today, none lost).
    D. no asystole sent late; the longest wait 17.5 s.
    The sustained tachycardia alerts waited 10.0 to 17.5 s, median 12.5 (127 alerts).
tachy_check_eval.py's bar D failed on the same run (54 -> 42, not at most half); the check stays on by the team's
decision (config.BEAT_CHECK_TACHY).

Reads only (tachy_check_eval.py's results, and what tachy_rules_eval.py and shdb_tachy_eval.py fetched and wrote);
writes checkpoints/tachy_check/tachy_check_app.json (--out).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import beat_check_app as BA  # noqa: E402
import beat_check_eval as BC  # noqa: E402
import beat_check_more as BM  # noqa: E402
import carry_fix_eval as CF  # noqa: E402
import carry_recheck_eval as G  # noqa: E402
import rate_vote_eval as V  # noqa: E402
import shdb_tachy_eval as SD  # noqa: E402
import tachy_check_eval as TC  # noqa: E402
import tachy_rules_eval as TR  # noqa: E402

from munji_ai import config as C  # noqa: E402

FS = C.TARGET_FS
OURS, CHECK = BC.OURS, BC.CHECK
NOW, WITH, APP = TC.NOW, TC.WITH, "app"                  # today; the rule (with the check); the app's path
KIND = "sustained_tachycardia"                             # the tachycardia alert
MEASURED = TC.OUT / TC.OUT_FILE
OUT_FILE = "tachy_check_app.json"
_APP_RUN = TC.app_run                                      # tachy_check_eval's, as imported


# ------------------------------------------------------------------ one signal
def used_starts(n: int, skip) -> list:
    """The rate windows carry_recheck_eval.version_run analyses (no sample to skip), by start: those it hands to
    carry_fix_eval.reports, in that order."""
    win, step = int(C.RULES_WINDOW_SEC * FS), int(C.RULES_STRIDE_SEC * FS)
    cum = np.concatenate([[0], np.cumsum(np.asarray(skip, bool))])
    return [s for s in range(0, n - win + 1, step) if not cum[s + win] - cum[s]]


def in_order(n: int, p5, reports: dict) -> list:
    """The rule's alerts [(t, kind)]: these reports (by start; the others not complete) into a decision layer in
    window order, nothing waiting, as carry_recheck_eval.version_run feeds its candidates."""
    from munji_ai.decision.decision_layer import DecisionLayer
    from munji_ai.rules import rate_engine as R

    win, step = int(C.RULES_WINDOW_SEC * FS), int(C.RULES_STRIDE_SEC * FS)
    dl, out = DecisionLayer(), []
    for s in range(0, n - win + 1, step):
        t = (s + win) / FS
        if s not in reports:
            dl.on_rate(t, R.RateReport(), usable=True, lead_off=False, complete=False)
            continue
        out += [(t, a.kind) for a in dl.on_rate(t, reports[s], usable=BA._gate_ok(p5, s, win), lead_off=False)
                if a.severity != "info"]
    return out


def replay_run(sig, beats, skip, valid, gate_ckpt, beat_ckpt) -> dict:
    """In place of tachy_check_eval.app_run: today's run and the rule's, as app_run makes them, and the app's path on
    the reports the rule's run handed its ours candidate. Each one's tachycardia alerts (tachy_rules_eval.tachy_alerts:
    today, the rule, the app), every alert of the rule and the app compared (beat_check_app.compare), whether the
    rule's alerts are its version run's, the hours read and the beat model's errors."""
    from munji_ai.data import template_pairs as TP
    from munji_ai.decision.decision_layer import DecisionConfig
    from munji_ai.eval.eval_rules_holter import FAMILY_OF

    tpl, wide, pw = CF.learnt(sig, TP.TEMPLATE_SEARCH_SEC)
    size = TP.patient_qrs_mv(wide, FS)
    p5 = BC.RG.gate_blocks(gate_ckpt, sig)
    windows, errors = BA.window_centres(sig, p5, valid, BC.segmenter(beat_ckpt))
    bm, covered = BA.rule_beats(sig, windows)
    real, handed, runs, alerts = CF.reports, [], {}, {}

    def kept(*args):
        reps, carry = real(*args)
        handed.append(reps)
        return reps, carry

    V.set_version(TC.BASE)                                       # the app today: no vote, no second search
    try:
        for v in (NOW, WITH):
            BC.checked = TC.tachy_checked if v == WITH else TC._CHECKED
            CF.reports = kept if v == WITH else real
            try:
                runs[v] = G.version_run(sig, beats, skip, p5, bm, covered, pw, tpl)
            finally:
                BC.checked, CF.reports = TC._CHECKED, real
            alerts[v] = TR.tachy_alerts(sig, beats, runs[v], size)
        starts = used_starts(len(sig), skip)
        if len(starts) != len(handed):
            raise RuntimeError(f"{len(handed)} reports handed for {len(starts)} windows")
        rule = in_order(len(sig), p5, {s: h[CHECK] for s, h in zip(starts, handed)})
        app = BA.app_alerts(sig, p5, windows, {s: h[OURS] for s, h in zip(starts, handed)},
                            DecisionConfig(beat_check_pause=True))   # the pause check as measured (off since 15 Dec)
    finally:
        V.restore()
    as_run = ([(round(t, 3), FAMILY_OF[k]) for t, k in rule]
              == [(round(t, 3), f) for t, f, _ in runs[WITH]["eng"][CHECK]])
    eng = {OURS: runs[WITH]["eng"][OURS], CHECK: [(t, FAMILY_OF[k], None) for t, k, _ in app]}
    alerts[APP] = TR.tachy_alerts(sig, beats, {"ref": runs[WITH]["ref"], "eng": eng}, size)
    return {"alerts": alerts, "compare": BA.compare(rule, app), "rule_as_run": bool(as_run),
            "hours": runs[WITH]["used"] * C.RULES_STRIDE_SEC / 3600.0, "size_mv": size, "errors": list(errors)}


def unit_job(args: tuple) -> tuple:
    """tachy_check_eval.unit_job, each signal run by replay_run in place of its app_run: the same units, read the
    same way. (key, result, note)."""
    TC.app_run = replay_run
    try:
        return TC.unit_job(args)
    finally:
        TC.app_run = _APP_RUN


def run_jobs(jobs: list, workers: int, log=print) -> list:
    """[unit_job's result] over jobs (in workers processes), in the order they end."""
    import tachy_check_app as M                                # by module name, so spawned workers find it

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
def parts(key: str, r: dict) -> list:
    """A unit's signals run: an LTAFDB record's stretches, else the unit itself."""
    return r.get("stretches", []) if key.startswith("ltafdb/") else [r]


def summary(a: dict) -> tuple:
    """One path's tachycardia alerts, to compare: the false ones' times and each labelled one's REAL and matches."""
    return ({c: sorted(round(float(t), 3) for t in a["false"][c]) for c in (OURS, CHECK)},
            sorted((round(float(x["t"]), 3), bool(x["real"]), bool(x[OURS]), bool(x[CHECK])) for x in a["labelled"]))


def not_as_measured(done: dict, measured: dict, every: bool = True) -> list:
    """The units (and paths) whose runs differ from tachy_check_eval.py's, and (every) the units it ran that did not
    run here."""
    out = [f"{k}: not run here" for k in sorted(set(measured) - set(done))] if every else []
    for key, r in sorted(done.items()):
        m = measured.get(key)
        if m is None:
            out.append(f"{key}: not in tachy_check_eval.py's results")
            continue
        mine, theirs = parts(key, r), parts(key, m)
        if len(mine) != len(theirs):
            out.append(f"{key}: {len(mine)} stretches, measured {len(theirs)}")
            continue
        for i, (p, q) in enumerate(zip(mine, theirs)):
            out += [f"{key}{f' stretch {i}' if len(mine) > 1 else ''} {v}" for v in (NOW, WITH)
                    if summary(p["alerts"][v]) != summary(q["alerts"][v])]
            if not p["rule_as_run"]:
                out.append(f"{key}{f' stretch {i}' if len(mine) > 1 else ''}: the rule's alerts not the version run's")
    return out


def true_alerts(done: dict) -> list:
    """tachy_check_eval.true_alerts' REAL labelled alerts of the true fast rhythms (FAST for SHDB-AF, not within
    MATCH_SEC of a stretch's end), each matched today, by the rule and by the app."""
    from munji_ai.eval.eval_rules_holter import MATCH_SEC

    out = []
    for key, r in sorted(done.items()):
        kind, name = key.split("/")[:2]
        if kind == "icentia":
            continue
        for p in parts(key, r):
            by = {v: {round(a["t"], 3): a for a in p["alerts"][v]["labelled"]} for v in (NOW, WITH, APP)}
            for t, a in by[NOW].items():
                late = p["start_s"] + a["t"] > p["end_s"] - MATCH_SEC
                fast = p["fast"].get(str(t), False) if kind == "shdbaf" else True
                if not a["real"] or not fast or late:
                    continue
                out.append({"source": kind, "record": name, "t": p["start_s"] + a["t"],
                            **{v: bool(by[v].get(t, {}).get(CHECK, False)) for v in (NOW, WITH, APP)}})
    return out


def pooled(done: dict) -> dict:
    """beat_check_app.compare's results over every signal run, each difference named by its unit."""
    out = {"rule": 0, "app": 0, "same": 0, "longest_wait": 0.0}
    lists = ("pause_before_asystole", "asystole_twice", "only_rule", "only_app", "asystole_late")
    out.update({k: [] for k in lists})
    waited: dict = {}
    for key, r in sorted(done.items()):
        for p in parts(key, r):
            c = p["compare"]
            for k in ("rule", "app", "same"):
                out[k] += c[k]
            for k in lists:
                out[k] += [(key, *v) for v in c[k]]
            out["longest_wait"] = max(out["longest_wait"], c["longest_wait"])
            for k, ds in c["waited"].items():
                waited.setdefault(k, []).extend(d for d in ds if d is not None)
    out["waited"] = {k: {"n": len(v), "min": min(v), "median": float(np.median(v)), "max": max(v)}
                     for k, v in sorted(waited.items()) if v}
    return out


def verdict(done: dict, measured: dict, hours: float, judged: bool, notes: list) -> tuple:
    """(lines, passed): bars A, B, C and D; passed None when not judged."""
    errors = sum(len(p["errors"]) for k, r in done.items() for p in parts(k, r))
    differ = not_as_measured(done, measured, every=judged)
    p = pooled(done)
    icentia = [(k, r) for k, r in sorted(done.items()) if k.startswith("icentia/")]
    false = {v: sum(len(r["alerts"][v]["false"][CHECK]) for _, r in icentia) for v in (NOW, WITH, APP)}
    per = {v: 24.0 * n / hours if hours else float("nan") for v, n in false.items()}
    tru = true_alerts(done)
    lost = [a for a in tru if a[WITH] and not a[APP]]
    a_ok = not errors and not notes and not differ
    b_ok = not p["only_rule"] and not p["only_app"]
    c_ok = false[APP] <= false[WITH] and not lost
    d_ok = not p["asystole_late"] and p["longest_wait"] <= C.BEAT_CHECK_MAX_WAIT_SEC
    lines = [f"A. units not run and the beat model's errors: {errors + len(notes)}; runs not as tachy_check_eval.py "
             f"measured them: {len(differ)}" + (f" ({'; '.join(differ[:4])})" if differ else "")
             + ("   ok" if a_ok else "   FAILED") + (f" ({'; '.join(notes[:3])})" if notes else ""),
             f"B. alerts: the rule {p['rule']}, the app {p['app']}, the same {p['same']}; a pause just before an "
             f"asystole already sent {len(p['pause_before_asystole'])}; asystole told twice "
             f"{len(p['asystole_twice'])}" + ("   ok" if b_ok else
                                              f"   DIFFERENT: rule only {p['only_rule'][:6]}, app only "
                                              f"{p['only_app'][:6]}"),
             f"C. false tachycardia alerts on the new patients ({hours:.0f} h): today {false[NOW]} "
             f"({per[NOW]:.2f} per 24 h), the rule {false[WITH]} ({per[WITH]:.2f}), the app {false[APP]} "
             f"({per[APP]:.2f}); REAL alerts the rule matches {sum(a[WITH] for a in tru)} of {len(tru)}, the app "
             f"{sum(a[APP] for a in tru)}" + ("   ok" if c_ok else "   NOT OK")]
    lines += [f"   LOST {a['source']} {a['record']} at {SD._hms(a['t'])}" for a in lost]
    lines.append(f"D. asystole sent late: {len(p['asystole_late'])}; longest wait {p['longest_wait']:.1f} s"
                 + ("   ok" if d_ok else "   NOT OK"))
    w = p["waited"].get(KIND)
    lines.append("(reported) the sustained tachycardia alerts waited: " + (
        f"n={w['n']}, {w['min']:.1f} to {w['max']:.1f} s, median {w['median']:.1f}" if w else "none sent"))
    if not judged:
        lines.append("-> not judged (a quick look)")
        return lines, None
    passed = bool(a_ok and b_ok and c_ok and d_ok)
    lines.append("-> " + ("PASS: the decision layer runs the tachycardia check as measured" if passed
                          else "FAIL: the decision layer differs from the rule; see the units above"))
    return lines, passed


# ------------------------------------------------------------------ running
def jobs_for(res: dict, count: dict, raw: Path, extra: Path, gate_ckpt, beat_ckpt, records=None) -> tuple:
    """(jobs, hours): tachy_check_eval.main's units, built as it builds them, and the new patients' hours."""
    recs = res["records"]
    hours = sum(r["hours"] for k, r in recs.items() if k.startswith("icentia_new/"))
    icentia = [k.split("/", 1)[1] for k, r in sorted(recs.items()) if k.startswith("icentia_new/")
               and (r["false"][CHECK] or any(x[CHECK] for x in r["labelled"]))]
    ltafdb = {k.split("/", 1)[1]: [x["t"] for x in r["labelled"] if x["real"]] for k, r in sorted(recs.items())
              if k.startswith("ltafdb/") and r["split"] == "val" and any(x["real"] for x in r["labelled"])}
    shdb = [(n, s, e) for n in sorted(count) for s, e in SD.stretches(count[n])]
    if records is not None:
        icentia, shdb = icentia[:records], shdb[:records]
        ltafdb = dict(list(ltafdb.items())[:records])
    folder = extra / SD.DATASET
    jobs = ([("icentia", n, extra, gate_ckpt, beat_ckpt) for n in icentia]
            + [("ltafdb", n, raw, gate_ckpt, beat_ckpt, t) for n, t in ltafdb.items()]
            + [("shdbaf", n, s, e, folder, gate_ckpt, beat_ckpt, count[n]["sig_len"]) for n, s, e in shdb])
    return jobs, hours


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--measured", type=Path, default=MEASURED, help="tachy_check_eval.py's results")
    ap.add_argument("--tachy", type=Path, default=TC.TACHY_RESULTS, help="tachy_rules_eval.py's results")
    ap.add_argument("--shdb-count", type=Path, default=TC.SHDB_COUNT, help="shdb_tachy_eval.py's step 1 count")
    ap.add_argument("--raw", type=Path, default=C.RAW_DIR)
    ap.add_argument("--extra", type=Path, default=BM.EXTRA)
    ap.add_argument("--gate-ckpt", type=Path, default=Path("checkpoints/quality_gate.pt"))
    ap.add_argument("--beat-ckpt", type=Path, default=BC.BEAT_CKPT)
    ap.add_argument("--records", type=int, default=None, help="the first N of each kind only: a quick look")
    ap.add_argument("--workers", type=int, default=max(1, min(4, (os.cpu_count() or 2) - 1)))
    ap.add_argument("--out", type=Path, default=TC.OUT)
    a = ap.parse_args(argv)

    for p, what in ((a.measured, "tachy_check_eval.py's results"), (a.tachy, "tachy_rules_eval.py's results"),
                    (a.shdb_count, "shdb_tachy_eval.py's count"), (a.gate_ckpt, "quality gate"),
                    (a.beat_ckpt, "beat model")):
        if not p.exists():
            print(f"no {what} at {p}")
            return 1
    measured = json.loads(a.measured.read_text())
    if not measured.get("judged"):
        print(f"{a.measured} is a quick look, not judged: run experiments/tachy_check_eval.py in full first")
        return 1
    jobs, hours = jobs_for(json.loads(a.tachy.read_text()), json.loads(a.shdb_count.read_text())["records"], a.raw,
                           a.extra, a.gate_ckpt, a.beat_ckpt, a.records)
    print(f"  tachy_check_eval.py's units: {len(jobs)}; {a.workers} workers", flush=True)
    if a.workers > 1:
        os.environ.setdefault("OMP_NUM_THREADS", "1")
    t0 = time.time()
    done, notes = {}, []
    for key, r, note in run_jobs(jobs, a.workers):
        if r is None:
            notes.append(f"{key}: {note}")
        else:
            done[key] = r
    judged = a.records is None
    lines, passed = verdict(done, measured["units"], hours, judged, notes)
    print("\nTHE TACHYCARDIA CHECK AS THE APP RUNS IT\n" + "\n".join(lines), flush=True)
    a.out.mkdir(parents=True, exist_ok=True)
    path = a.out / OUT_FILE
    path.write_text(json.dumps({"lines": lines, "passed": passed, "judged": judged, "beat_ckpt": str(a.beat_ckpt),
                                "true": true_alerts(done), "units": done, "notes": notes}, indent=1, default=float))
    print(f"\n{time.time() - t0:.0f} s; results in {path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
