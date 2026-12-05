"""The beat model check at the alert's level: a slow-rate alert goes out only if the beat model's beats give one too.

    caffeinate -i python experiments/beat_check_level.py
    python experiments/beat_check_level.py --icentia 5 --edb 2 --fantasia 2    # a quick look, not judged

Why. alerts_left.py (3 Dec 2026) read the 603 false brady alerts beat_check leaves on the new Icentia11k patients:
in 344 of them the beat model's beats gave only a slow rate for the report (a "bradycardia" tier, or a run of a
few slow beats), not an alert. beat_check compares families (brady with brady), so a report-level slow rate let
an alert through. The alert itself is for a sustained slow rate: under 40 bpm held 30 s, or 30 or less held 30 s
(MCOT and ARIC monitoring criteria, config). The beat model rarely counts a beat that is not there (QRS precision
0.995 on validation, beat model v3), so when its beats do not give an alerting slow rate, ours's missed beats
are the likelier cause.

The candidates
    ours               the rate engine as deployed
    beat_check         beat_check_eval.checked (the check that passed on 2 and 3 Dec)
    beat_check_level   beat_check with one change: a brady finding that alerts (urgent or emergent) is sent only
                       when the beat model's beats give an alerting brady finding too. A brady finding for the
                       report only, a pause, and the rest exactly as beat_check; asystole is never held.
Nothing is trained. The windows, the gate, the beat model's beats and the data are beat_check_more.py's: this
script sets beat_check_eval's candidates (CANDS and reports, at import, so every worker has them) and runs its
own code.

The data (fixed before running): beat_check_more.py's, no test split, nothing the beat model learnt from:
the 300 new Icentia11k patients of data/beat_check_extra/icentia11k/selection.json; every train and val EDB and
Fantasia record; CinC 2015; the synthetic cases.

Pass (fixed before running), all must hold, for beat_check_level:
    A. the beat model ran on every record without an error;
    B. CinC 2015: not fewer true alarms raised than ours alone, for each type;
    C. synthetic: every brady or absence finding of the right family that ours gives is kept;
    D. no true alert lost: in each source, for brady and for absence, the labelled alerts its alerts match are not
       fewer than those ours alone matches;
    E. new Icentia11k patients: fewer false alerts per 24 h than beat_check, and the 95% interval of the cut
       (patients resampled BOOT_N times) above zero;
    F. EDB and Fantasia, each: false alerts per 24 h not higher than beat_check by more than 0.1.
    A record that cannot be read is named and left out of the sums. Reported, not judged: brady and absence apart,
    and against ours alone.
    PASS: beat_check_level is the check to build into the app. FAIL: beat_check stays the one.

Writes checkpoints/beat_check/beat_check_level.json (--out).
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import beat_check_eval as BC  # noqa: E402
import beat_check_more as BM  # noqa: E402
import detector_compare as D  # noqa: E402
import patient_size_eval as PS  # noqa: E402

from munji_ai import config as C  # noqa: E402

FS = C.TARGET_FS
OURS, CHECK, LEVEL = BC.OURS, BC.CHECK, "beat_check_level"
CANDS = (OURS, CHECK, LEVEL)
ALERTING = ("urgent", "emergent")
FAMILIES = BM.FAMILIES
OUT_FILE = "beat_check_level.json"
SOURCES = BM.SOURCES


# ------------------------------------------------------------------ the rule
def checked_level(rep, bm_rep):
    """beat_check (beat_check_eval.checked, asystole never held) with one change: a brady finding that alerts is
    kept only when the beat model's beats give an alerting brady finding too."""
    have = {f.family for f in bm_rep.findings}
    alerting = {f.family for f in bm_rep.findings if f.notify in ALERTING}
    keep = []
    for f in rep.findings:
        if f.family == "brady" and "brady" not in (alerting if f.notify in ALERTING else have):
            continue
        if f.kind == "pause" and "absence" not in have:
            continue
        keep.append(f)
    return dataclasses.replace(rep, findings=keep)


def reports(x: np.ndarray, bm, whole: bool) -> dict:
    """Each candidate's report on one window, as beat_check_eval.reports."""
    from munji_ai.eval.eval_rules_holter import reference_report
    from munji_ai.rules import rate_engine as R

    rep = R.analyse(np.asarray(x, float), FS)
    if not whole:
        return {c: rep for c in CANDS}
    bm_rep = reference_report(np.asarray(bm, np.int64), 0, len(x))
    return {OURS: rep, CHECK: BC.checked(rep, bm_rep, False), LEVEL: checked_level(rep, bm_rep)}


BC.CANDS, BC.reports = CANDS, reports          # beat_check_eval's own code, with these candidates


# ------------------------------------------------------------------ jobs
def cinc_job(args: tuple) -> tuple:
    return BC.cinc_job(args)


def holter_job(args: tuple) -> tuple:
    """One record, as beat_check_more.holter_job, with these candidates."""
    tag, ds, name, raw, gate_ckpt, beat_ckpt = args
    try:
        from munji_ai.eval import eval_rules_holter as H

        sig, beats, skip = BC.W.load(name, raw, ds)
        valid = ~H.missing_mask(ds, name, raw, len(sig))
        p5 = BC.RG.gate_blocks(gate_ckpt, sig)
        bm, covered, errors = BC.beat_model_beats(sig, p5, valid, BC.segmenter(beat_ckpt))
        run = BC.alert_run(sig, beats, skip, p5, bm, covered)
        ref = run["ref"]
        out = {"hours": run["used"] * C.RULES_STRIDE_SEC / 3600.0, "windows": run["used"], "whole": run["whole"],
               "held": run["held"], "labelled": dict(Counter(f for _, f in ref)), "errors": errors, "cand": {}}
        for c in CANDS:
            eng = run["eng"][c]
            out["cand"][c] = {"false": dict(Counter(f for t, f in eng if not BC.W.matched(t, f, ref))),
                              "caught": dict(Counter(f for t, f in ref if BC.W.matched(t, f, eng))),
                              "eng": len(eng)}
        return tag, name, out, ""
    except Exception as e:                                       # report, do not stop the run
        return tag, name, None, f"{type(e).__name__}: {e}"


def run_jobs(fn_name: str, jobs: list, workers: int, per: dict, notes: list, t0: float) -> None:
    import beat_check_level as M                             # by module name, so spawned workers find it

    fn = getattr(M, fn_name)
    if workers <= 1:
        results = map(fn, jobs)
    else:
        import multiprocessing

        ex = ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"))
        results = (f.result() for f in as_completed([ex.submit(fn, j) for j in jobs]))
    for i, (tag, name, r, note) in enumerate(results):
        if r is None:
            notes.append(f"{tag}/{name}: {note}")
        else:
            per[f"{tag}/{name}"] = r
        print(f"  {i + 1}/{len(jobs)}  {tag}/{name}  {time.time() - t0:.0f} s" + (f"  ({note})" if note else ""),
              flush=True)
    if workers > 1:
        ex.shutdown()


# ------------------------------------------------------------------ pooled and the verdict
def pooled(per: dict, tag: str) -> dict:
    recs = {k.split("/", 1)[1]: r for k, r in per.items() if k.startswith(tag + "/")}
    hours = sum(r["hours"] for r in recs.values())
    windows = sum(r["windows"] for r in recs.values())
    out = {"records": len(recs), "hours": hours, "errors": sum(len(r["errors"]) for r in recs.values()),
           "labelled": dict(sum((Counter(r["labelled"]) for r in recs.values()), Counter()))}
    for c in CANDS:
        fam = sum((Counter(r["cand"][c]["false"]) for r in recs.values()), Counter())
        false = sum(fam.values())
        out[c] = {"false": false, "false_24h": false * 24.0 / hours if hours else float("nan"),
                  "by_family": dict(fam),
                  "caught": dict(sum((Counter(r["cand"][c]["caught"]) for r in recs.values()), Counter())),
                  "held_share": sum(r["held"].get(c, 0) for r in recs.values()) / windows if windows else float("nan")}
    out["lost"] = sorted(f"{n} ({f})" for n, r in recs.items() for f in FAMILIES
                         if r["cand"][LEVEL]["caught"].get(f, 0) < r["cand"][OURS]["caught"].get(f, 0))
    out["rows"] = [(r["hours"], sum(r["cand"][CHECK]["false"].values()), sum(r["cand"][LEVEL]["false"].values()))
                   for r in recs.values()]
    return out


def verdict(per: dict, syn: dict, judged: bool) -> tuple:
    """(lines, passed): the bars fixed before running. passed is None when not judged."""
    lines, checks = [], []
    cinc = BC.pooled_cinc(per)
    lines.append(f"CinC 2015, alarms experts labelled ({cinc['records']} records), raised: ours alone -> beat_check "
                 f"-> beat_check_level")
    have_cinc = False
    for kind in D.CINC_KINDS:
        k = cinc[kind]
        if not (k["true"] or k["false"]):
            continue
        have_cinc = have_cinc or k["true"] > 0
        ok = k[LEVEL]["on_true"] >= k[OURS]["on_true"]
        checks.append(ok)
        lines.append(f"  {kind:<12s} true {k[OURS]['on_true']:3d} -> {k[CHECK]['on_true']:3d} -> "
                     f"{k[LEVEL]['on_true']:3d} of {k['true']:3d}   false {k[OURS]['on_false']:3d} -> "
                     f"{k[CHECK]['on_false']:3d} -> {k[LEVEL]['on_false']:3d} of {k['false']:3d}   "
                     + ("ok" if ok else "TRUE ALARMS LOST: " + ", ".join(k[LEVEL]["lost_true"])))
    if not have_cinc:
        lines.append("  no CinC 2015 true alarms: safety not checked")
    lost = BC.lost_synthetic(syn, LEVEL)
    right = sum(1 for r in syn.values() if r[OURS])
    checks.append(not lost)
    lines.append(f"Synthetic, right answers ours gives: {right} windows, kept {right - len(lost)}"
                 + ("   ok" if not lost else "   LOST: " + ", ".join(lost)))
    errors, missing = cinc["errors"], []
    for tag, label in SOURCES:
        p = pooled(per, tag)
        if not p["records"]:
            missing.append(label)
            continue
        a, b, z = p[OURS], p[CHECK], p[LEVEL]
        errors += p["errors"]
        lines.append(f"{label}: {p['records']} records, {p['hours']:.0f} h")
        ok_d = not p["lost"]
        checks.append(ok_d)
        lines.append("  true alerts (labelled) matched, ours -> beat_check_level: "
                     + ", ".join(f"{f} {a['caught'].get(f, 0)} -> {z['caught'].get(f, 0)} of "
                                 f"{p['labelled'].get(f, 0)}" for f in FAMILIES)
                     + "   " + ("ok" if ok_d else "TRUE ALERTS LOST: " + ", ".join(p["lost"])))
        if tag == "icentia_new":
            ci = BM.cut_interval(p["rows"])
            ok = z["false_24h"] < b["false_24h"] and ci["low"] > 0
            word = "ok" if ok else ("NOT LOWER" if not z["false_24h"] < b["false_24h"] else "THE INTERVAL REACHES ZERO")
        else:
            ci = None
            ok = z["false_24h"] <= b["false_24h"] + PS.FALSE_MARGIN
            word = "ok" if ok else "HIGHER"
        checks.append(ok)
        lines.append(f"  false per 24 h, ours {a['false_24h']:.2f} -> beat_check {b['false_24h']:.2f} -> "
                     f"beat_check_level {z['false_24h']:.2f}   {word}")
        lines.append(f"    by family: {a['by_family']} -> {b['by_family']} -> {z['by_family']}")
        if ci:
            top = (f"the 5 biggest cuts are {100 * ci['top5_share']:.0f}% of it" if np.isfinite(ci["top5_share"])
                   else "no patient has fewer")
            lines.append(f"  the cut from beat_check: {ci['cut_24h']:.2f} per 24 h, 95% interval {ci['low']:.2f} to "
                         f"{ci['high']:.2f}; {ci['with_cut']} of the {ci['with_false']} patients with a false alert "
                         f"under beat_check have fewer; {top}")
    errors += sum(len(r.get("errors", [])) for r in syn.values())
    checks.append(errors == 0)
    lines.append(f"beat model errors: {errors}")
    if not judged or missing or not have_cinc:
        why = ("a quick look" if not judged else "missing: " + ", ".join(missing) if missing
               else "no CinC true alarms")
        lines.append(f"-> not judged ({why})")
        return lines, None
    passed = bool(all(checks))
    lines.append("-> " + ("PASS: beat_check_level is the check to build into the app" if passed
                          else "FAIL: beat_check stays the one"))
    return lines, passed


# ------------------------------------------------------------------ running
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", type=Path, default=C.RAW_DIR)
    ap.add_argument("--extra", type=Path, default=BM.EXTRA)
    ap.add_argument("--gate-ckpt", type=Path, default=Path("checkpoints/quality_gate.pt"))
    ap.add_argument("--beat-ckpt", type=Path, default=BC.BEAT_CKPT)
    ap.add_argument("--cinc", type=Path, default=D.CINC_DIR)
    ap.add_argument("--icentia", type=int, default=None, help=f"new Icentia11k patients (default {BM.N_ICENTIA})")
    ap.add_argument("--edb", type=int, default=-1)
    ap.add_argument("--fantasia", type=int, default=-1)
    ap.add_argument("--workers", type=int, default=max(1, min(4, (os.cpu_count() or 2) - 1)))
    ap.add_argument("--out", type=Path, default=BC.OUT)
    a = ap.parse_args(argv)

    n_ic = BM.N_ICENTIA if a.icentia is None else a.icentia
    sel_file = a.extra / "icentia11k" / BM.SELECTION_FILE
    sel = json.loads(sel_file.read_text())["accepted"][:n_ic] if sel_file.exists() else []
    if len(sel) < n_ic:
        print(f"{len(sel)} new Icentia11k patients in {sel_file}, {n_ic} needed. Once:\n"
              f"  python experiments/beat_check_more.py --download-only")
        return 1
    for p, what in ((a.gate_ckpt, "quality gate"), (a.beat_ckpt, "beat model")):
        if not p.exists():
            print(f"no {what} at {p}")
            return 1
    src = {}
    for ds, lim in (("edb", a.edb), ("fantasia", a.fantasia)):
        try:
            names = BM.records(ds, a.raw, set())[0]
        except FileNotFoundError:
            print(f"no {ds} under {a.raw}. Once:\n  python -m munji_ai.data.download {ds}")
            return 1
        src[ds] = names[:lim] if lim >= 0 else names
    cinc = D.cinc_records(a.cinc)
    if not cinc:
        print(f"no CinC 2015 records in {a.cinc}")
        return 1
    if a.workers > 1:
        os.environ.setdefault("OMP_NUM_THREADS", "1")
    judged = a.icentia is None and a.edb == -1 and a.fantasia == -1
    print(f"  new Icentia11k {len(sel)}, EDB {len(src['edb'])}, Fantasia {len(src['fantasia'])}, CinC 2015 "
          f"{len(cinc)}; {a.workers} workers", flush=True)
    t0 = time.time()
    syn = BC.synthetic(BC.segmenter(a.beat_ckpt))
    per, notes = {}, []
    run_jobs("cinc_job", [(str(p), a.gate_ckpt, a.beat_ckpt) for p in cinc], a.workers, per, notes, t0)
    jobs = ([("icentia_new", "icentia11k", f"{p}_s00", a.extra, a.gate_ckpt, a.beat_ckpt) for p in sel]
            + [("edb", "edb", n, a.raw, a.gate_ckpt, a.beat_ckpt) for n in src["edb"]]
            + [("fantasia", "fantasia", n, a.raw, a.gate_ckpt, a.beat_ckpt) for n in src["fantasia"]])
    run_jobs("holter_job", jobs, a.workers, per, notes, t0)
    lines, passed = verdict(per, syn, judged)
    print("\nTHE BEAT MODEL CHECK AT THE ALERT'S LEVEL\n" + "\n".join(lines))
    if notes:
        print("  records not run: " + "; ".join(notes))
    a.out.mkdir(parents=True, exist_ok=True)
    pools = {tag: {k: v for k, v in pooled(per, tag).items() if k != "rows"} for tag, _ in SOURCES}
    (a.out / OUT_FILE).write_text(json.dumps(
        {"lines": lines, "passed": passed, "judged": judged, "beat_ckpt": str(a.beat_ckpt), "icentia_new": sel,
         "edb": src["edb"], "fantasia": src["fantasia"], "pooled": pools, "synthetic": syn, "records": per,
         "notes": notes}, indent=1, default=float))
    print(f"\n{time.time() - t0:.0f} s; results in {a.out / OUT_FILE}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
