"""The size memory that must earn its say (qrs_detect.MEMORY_TRUST): fewer false alerts on new patients, with no
real alert lost and the standstill still caught?

    caffeinate -i python experiments/memory_trust_eval.py --download-only      # fetch the new patients
    caffeinate -i python experiments/memory_trust_eval.py                      # the run, judged
    python experiments/memory_trust_eval.py --icentia 5 --edb 2 --fantasia 2   # a quick look, not judged

Why. missed_beats_why.py (5 Dec 2026) found the size rule behind 59% of the labelled beats missed under the false
brady and pause alerts the beat model check leaves; at 73% of those turn-downs the memory held one or two beats,
and at 87% what it held was over twice the size of the labelled beats around it when it went in: an artifact,
noise or an odd beat first in the window locked it. The change (qrs_detect.MEMORY_TRUST): the memory judges a
recovered beat only once it holds 3 beats spanning 2 s; before that, a beat unlike it starts it again. It was
formed on the windows of beat_check_more.py's patients, EDB and Fantasia, so its gain is judged on Icentia11k
patients nobody has looked at; EDB, Fantasia, CinC 2015 and the synthetic cases judge that it does no harm.

The versions, as the app runs them: the gate as deployed, leads on, the beat model check (beat_check_eval's
candidate beat_check, which the decision layer runs). now: MEMORY_TRUST off; trust: on. Nothing else changes: the
beat model's beats, the gate and the windows are the same for both.

The data (fixed before running), no test split:
    Icentia11k, new patients: the next N_ICENTIA in beat_check_more.py's order (val patients from p02000, in its
        fixed hash order) after every patient it accepted or skipped, segment s00 each, skipped as it skips;
        fetched into data/beat_check_extra, kept in its own selection file. Without beat_check_more.py's selection
        file there is no knowing which patients are new: refused.
    EDB and Fantasia: every train and val record, as beat_check_more.py.
    CinC 2015: the training alarms experts labelled, as beat_check_eval.py.
    Synthetic: beat_check_eval's cases; and ventricular standstill streamed at the app's stride: 1 mV beats at
        75 bpm, then from 60 s only P waves of 0.20, 0.25 or 0.30 mV (tests/test_rules.py's sizes).

Pass (fixed before running), all must hold, trust against now:
    A. the beat model and every record ran without an error (a record that cannot be read is named and left out);
    B. CinC 2015, each alarm type: true alarms raised not fewer; false alarms raised not more;
    C. synthetic: every right-family finding now gives in beat_check_eval's cases, trust gives too; in the streamed
       standstill, the first asystole alert comes at the same moment;
    D. no real alert lost: in no record of the new Icentia11k patients, EDB or Fantasia, for brady or for absence,
       does trust match fewer real labelled alerts (real as size05_real_eval.is_real, unchanged);
    E. heart rate within EC13 (a window's rate within 10% or 5 bpm of the labelled one), each source: not lower by
       more than 0.5 percentage points (patient_size_eval.HR_MARGIN);
    F. new Icentia11k patients: fewer false alerts per 24 h, and the 95% interval of the cut (patients resampled
       BOOT_N times, beat_check_more's seed) above zero, so the cut is not one or two patients;
    G. EDB and Fantasia, each: false alerts per 24 h not higher by more than 0.1 (patient_size_eval.FALSE_MARGIN).
    Reported, not judged: every labelled alert matched, real or not; brady and absence apart; ours alone (no
    check); how many patients carry the cut; how many streamed standstill windows read asystole.
    PASS: MEMORY_TRUST goes on in the app (qrs_detect, docs/rules_engine.md, the Dart port). FAIL: it stays off.

Fetches into data/beat_check_extra (--extra); writes checkpoints/memory_trust/memory_trust_eval.json (--out).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import beat_check_eval as BC  # noqa: E402
import beat_check_more as BM  # noqa: E402
import detector_compare as D  # noqa: E402
import patient_size_eval as PS  # noqa: E402
import size05_real_eval as S5  # noqa: E402

from munji_ai import config as C  # noqa: E402

FS = C.TARGET_FS
OURS, CHECK = BC.OURS, BC.CHECK
VERSIONS = ("now", "trust")
FAMILIES = ("brady", "absence")
SOURCES = BM.SOURCES
N_ICENTIA = 300
SELECTION_FILE = "selection_memory_trust.json"
OUT = Path("checkpoints/memory_trust")
OUT_FILE = "memory_trust_eval.json"
STANDSTILL_MV, STANDSTILL_ONSET, STANDSTILL_SEC = PS.P_WAVE_MV, 60.0, 120.0


def set_version(v: str) -> None:
    from munji_ai.rules import qrs_detect as Q

    Q.MEMORY_TRUST = v == "trust"


# ------------------------------------------------------------------ the new Icentia11k patients
def select_new(extra: Path, n: int, raw: Path, seen: set, log=print, fetcher=None) -> dict:
    """The next n patients of beat_check_more.py's order after every one it accepted or skipped, on disk (fetched
    if need be) with their beats annotated; kept in extra/icentia11k/SELECTION_FILE, so a second run takes the same
    ones. Without beat_check_more.py's selection file: FileNotFoundError."""
    fetcher = fetcher or BM.fetch
    theirs = Path(extra) / "icentia11k" / BM.SELECTION_FILE
    if not theirs.exists():
        raise FileNotFoundError(theirs)
    used = json.loads(theirs.read_text())
    before = set(used.get("accepted", [])) | set(used.get("skipped", {}))
    path = Path(extra) / "icentia11k" / SELECTION_FILE
    old = json.loads(path.read_text()) if path.exists() else {}
    accepted, skipped = list(old.get("accepted", [])), dict(old.get("skipped", {}))
    local = Path(raw) / "icentia11k"
    todo = [p for p in BM.candidates() if p not in before and p not in skipped and p not in accepted]
    i = 0

    def save():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"order_seed": BM.ORDER_SEED, "after": str(theirs), "left_out": len(before),
                                    "accepted": accepted, "skipped": skipped}, indent=1))

    try:
        while len(accepted) < n and i < len(todo):
            batch = []
            while len(batch) < BM.FETCH_BATCH and i < len(todo):
                p = todo[i]
                i += 1
                if (local / BM.rel(p)).parent.exists():
                    skipped[p] = "already under data/raw"
                elif f"icentia11k:{p}" in seen:
                    skipped[p] = "in a beat cache"
                else:
                    batch.append(p)
            if not batch:
                continue
            with ThreadPoolExecutor(max_workers=len(batch)) as ex:
                why = list(ex.map(lambda p: fetcher(p, extra), batch))
            for p, w in zip(batch, why):
                if len(accepted) >= n:
                    break
                if w:
                    skipped[p] = w
                else:
                    accepted.append(p)
            log(f"  new patients {len(accepted)}/{n}, skipped {len(skipped)}")
    finally:
        save()
    return {"accepted": accepted[:n], "skipped": skipped, "left_out": len(before)}


# ------------------------------------------------------------------ one version on one record
def version_run(sig, beats, skip, p5, bm, covered) -> dict:
    """beat_check_eval.alert_run (the same windows, gate, beat model and decision layers) under the detector as set,
    and size05_real_eval.run's EC13 count on the same reports."""
    from munji_ai.decision.decision_layer import DecisionLayer
    from munji_ai.eval.eval_rules_holter import FAMILY_OF, reference_report
    from munji_ai.rules import rate_engine as R

    import gate_rule_eval as G

    win, step = int(C.RULES_WINDOW_SEC * FS), int(C.RULES_STRIDE_SEC * FS)
    cum = np.concatenate([[0], np.cumsum(skip)])
    cov = np.concatenate([[0], np.cumsum(~np.asarray(covered, bool))])
    bm = np.sort(np.asarray(bm, np.int64))
    dl_ref, dls = DecisionLayer(), {c: DecisionLayer() for c in BC.CANDS}
    eng, ref = {c: [] for c in BC.CANDS}, []
    used = hr_ok = hr_n = 0
    for s in range(0, len(sig) - win + 1, step):
        t = (s + win) / FS
        if cum[s + win] - cum[s]:
            for dl in (dl_ref, *dls.values()):
                dl.on_rate(t, R.RateReport(), usable=True, lead_off=False, complete=False)
            continue
        used += 1
        ok = G.usable(p5, s, win)["mean"] if p5 is not None else True
        r = reference_report(beats, s, s + win)
        ref += [(t, FAMILY_OF[a.kind]) for a in dl_ref.on_rate(t, r, usable=True, lead_off=False)
                if a.severity != "info"]
        whole = cov[s + win] - cov[s] == 0
        inside = bm[np.searchsorted(bm, s):np.searchsorted(bm, s + win)] - s
        reps = BC.reports(sig[s:s + win], inside, whole)
        e = reps[OURS]
        if np.isfinite(e.bpm) and np.isfinite(r.bpm):
            hr_n += 1
            hr_ok += int(abs(e.bpm - r.bpm) <= max(0.10 * r.bpm, 5.0))
        for c in BC.CANDS:
            eng[c] += [(t, FAMILY_OF[a.kind]) for a in dls[c].on_rate(t, reps[c], usable=ok, lead_off=False)
                       if a.severity != "info"]
    return {"ref": ref, "eng": eng, "used": used, "hr_ok": hr_ok, "hr_n": hr_n}


def record_job(args: tuple) -> tuple:
    """One record, both versions: false alerts, labelled and real labelled alerts matched, by family, and the EC13
    count."""
    tag, ds, name, raw, gate_ckpt, beat_ckpt = args
    try:
        from munji_ai.data import template_pairs as TP
        from munji_ai.eval import eval_rules_holter as H

        sig, beats, skip = BC.W.load(name, raw, ds)
        valid = ~H.missing_mask(ds, name, raw, len(sig))
        _, wide = TP.templates_from_signal(sig, FS, (), TP.TEMPLATE_SEARCH_SEC)
        size = TP.patient_qrs_mv(wide, FS)
        p5 = BC.RG.gate_blocks(gate_ckpt, sig)
        bm, covered, errors = BC.beat_model_beats(sig, p5, valid, BC.segmenter(beat_ckpt))
        runs = {}
        for v in VERSIONS:
            set_version(v)
            runs[v] = version_run(sig, beats, skip, p5, bm, covered)
        win = int(C.RULES_WINDOW_SEC * FS)
        labelled = []
        for t, fam in runs["now"]["ref"]:
            e = int(round(t * FS))
            s = max(0, e - win)
            real, why = S5.is_real(fam, sig[s:e], beats[(beats >= s) & (beats < e)] - s, size)
            labelled.append({"t": t, "family": fam, "real": bool(real), "why": why})
        ref = runs["now"]["ref"]
        out = {"hours": runs["now"]["used"] * C.RULES_STRIDE_SEC / 3600.0, "size_mv": size, "errors": errors,
               "labelled": labelled, "same_ref": runs["trust"]["ref"] == ref}
        for v, rr in runs.items():
            out[v] = {"hr_ok": rr["hr_ok"], "hr_n": rr["hr_n"]}
            for c in (OURS, CHECK):
                eng = rr["eng"][c]
                hit = [BC.W.matched(a["t"], a["family"], eng) for a in labelled]
                out[v][c] = {"false": dict(Counter(f for t, f in eng if not BC.W.matched(t, f, ref))),
                             "caught": dict(Counter(a["family"] for a, h in zip(labelled, hit) if h)),
                             "caught_real": dict(Counter(a["family"] for a, h in zip(labelled, hit)
                                                         if h and a["real"])),
                             "eng": len(eng)}
        return tag, name, out, ""
    except Exception as e:                                       # report, do not stop the run
        return tag, name, None, f"{type(e).__name__}: {e}"
    finally:
        set_version("now")


def cinc_job(args: tuple) -> tuple:
    """One CinC 2015 record, both versions (beat_check_eval.cinc_job under each)."""
    out = {}
    try:
        for v in VERSIONS:
            set_version(v)
            tag, name, r, note = BC.cinc_job(args)
            if r is None:
                return tag, name, None, note
            out[v] = r
        return "cinc", name, out, ""
    finally:
        set_version("now")


def run_jobs(fn_name: str, jobs: list, workers: int, per: dict, notes: list, t0: float) -> None:
    import memory_trust_eval as M                            # by module name, so spawned workers find it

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


# ------------------------------------------------------------------ synthetic
def standstill(p_mv: float) -> np.ndarray:
    """1 mV beats at 75 bpm, then from STANDSTILL_ONSET only P waves of p_mv."""
    import bsqi_check as B

    x = B.clean_at(np.arange(0.6, STANDSTILL_ONSET, 0.8), STANDSTILL_SEC)
    p = PS.p_waves_only(p_mv, STANDSTILL_SEC, bpm=75.0)
    k = int((STANDSTILL_ONSET + 0.3) * FS)
    x[k:] = p[k:]
    return x


def streamed(x: np.ndarray) -> dict:
    """The first asystole alert (leads on, the app's stride) and how many windows read asystole."""
    from munji_ai.decision.decision_layer import DecisionLayer
    from munji_ai.rules import rate_engine as R

    dl, first, n = DecisionLayer(), None, 0
    for t, rep in R.sliding_reports(x):
        n += "asystole" in rep.kinds()
        if first is None and any(a.kind == "asystole" for a in dl.on_rate(t, rep, usable=True, lead_off=False)):
            first = t
    return {"first_alert": first, "windows": n}


def synthetic(model) -> dict:
    out = {"cases": {}, "standstill": {}}
    try:
        for v in VERSIONS:
            set_version(v)
            out["cases"][v] = BC.synthetic(model)
            out["standstill"][v] = {f"{p:.2f}": streamed(standstill(p)) for p in STANDSTILL_MV}
    finally:
        set_version("now")
    return out


def lost_synthetic(syn: dict) -> list:
    a, b = syn["cases"]["now"], syn["cases"]["trust"]
    lost = [n for n, r in a.items() if not set(r[CHECK]) <= set(b.get(n, {}).get(CHECK, []))]
    a, b = syn["standstill"]["now"], syn["standstill"]["trust"]
    lost += [f"standstill P waves {p} mV" for p, r in a.items()
             if r["first_alert"] is None or b[p]["first_alert"] != r["first_alert"]]
    return lost


# ------------------------------------------------------------------ pooled
def pooled(per: dict, tag: str) -> dict:
    recs = {k.split("/", 1)[1]: r for k, r in per.items() if k.startswith(tag + "/")}
    hours = sum(r["hours"] for r in recs.values())
    out = {"records": len(recs), "hours": hours, "errors": sum(len(r["errors"]) for r in recs.values()),
           "labelled": dict(Counter(a["family"] for r in recs.values() for a in r["labelled"])),
           "real": dict(Counter(a["family"] for r in recs.values() for a in r["labelled"] if a["real"])),
           "same_ref": all(r["same_ref"] for r in recs.values())}
    for v in VERSIONS:
        o = {}
        for c in (OURS, CHECK):
            fam = sum((Counter(r[v][c]["false"]) for r in recs.values()), Counter())
            o[c] = {"false": sum(fam.values()), "false_24h": 24.0 * sum(fam.values()) / hours if hours else np.nan,
                    "by_family": dict(fam),
                    "caught": dict(sum((Counter(r[v][c]["caught"]) for r in recs.values()), Counter())),
                    "caught_real": dict(sum((Counter(r[v][c]["caught_real"]) for r in recs.values()), Counter()))}
        n = sum(r[v]["hr_n"] for r in recs.values())
        o["hr"] = sum(r[v]["hr_ok"] for r in recs.values()) / n if n else np.nan
        out[v] = o

    def lost(key):
        return sorted(f"{n} ({f})" for n, r in recs.items() for f in FAMILIES
                      if r["trust"][CHECK][key].get(f, 0) < r["now"][CHECK][key].get(f, 0))

    out["lost_real"], out["lost_any"] = lost("caught_real"), lost("caught")
    out["rows"] = [(r["hours"], sum(r["now"][CHECK]["false"].values()), sum(r["trust"][CHECK]["false"].values()))
                   for r in recs.values()]
    return out


def pooled_cinc(per: dict) -> dict:
    return {v: BC.pooled_cinc({k: r[v] for k, r in per.items() if k.startswith("cinc/")}) for v in VERSIONS}


# ------------------------------------------------------------------ the verdict
def verdict(per: dict, syn: dict, judged: bool) -> tuple:
    """(lines, passed): the bars fixed before running; passed is None when not judged."""
    lines, checks = [], []
    cinc = pooled_cinc(per)
    a, b = cinc["now"], cinc["trust"]
    lines.append(f"B. CinC 2015, alarms experts labelled ({a['records']} records), raised with the beat model "
                 "check: now -> trust")
    have_cinc = False
    for kind in D.CINC_KINDS:
        ka, kb = a[kind], b[kind]
        if not (ka["true"] or ka["false"]):
            continue
        have_cinc = have_cinc or ka["true"] > 0
        ok = kb[CHECK]["on_true"] >= ka[CHECK]["on_true"] and kb[CHECK]["on_false"] <= ka[CHECK]["on_false"]
        checks.append(ok)
        lines.append(f"  {kind:<12s} true {ka[CHECK]['on_true']} -> {kb[CHECK]['on_true']} of {ka['true']}   false "
                     f"{ka[CHECK]['on_false']} -> {kb[CHECK]['on_false']} of {ka['false']}   "
                     + ("ok" if ok else "WORSE"))
    if not have_cinc:
        lines.append("  no CinC 2015 true alarms: safety not checked")
    lost = lost_synthetic(syn)
    checks.append(not lost)
    sa, sb = syn["standstill"]["now"], syn["standstill"]["trust"]
    lines.append(f"C. synthetic: {len(syn['cases']['now'])} cases and the streamed standstill, every right answer "
                 "kept" + ("   ok" if not lost else "   LOST: " + ", ".join(lost)))
    lines.append("  standstill, first asystole alert (windows reading asystole): "
                 + "; ".join(f"{p} mV {sa[p]['first_alert']} s ({sa[p]['windows']}) -> {sb[p]['first_alert']} s "
                             f"({sb[p]['windows']})" for p in sa))
    errors = (sum(k["errors"] for k in cinc.values())
              + sum(len(r.get("errors", [])) for v in VERSIONS for r in syn["cases"][v].values()))
    missing = []
    for tag, label in SOURCES:
        p = pooled(per, tag)
        if not p["records"]:
            missing.append(label)
            continue
        errors += p["errors"]
        na, nb = p["now"], p["trust"]
        lines.append(f"{label}: {p['records']} records, {p['hours']:.0f} h")
        ok_d = not p["lost_real"]
        checks.append(ok_d)
        lines.append("  D. real labelled alerts matched, now -> trust: "
                     + ", ".join(f"{f} {na[CHECK]['caught_real'].get(f, 0)} -> {nb[CHECK]['caught_real'].get(f, 0)} "
                                 f"of {p['real'].get(f, 0)}" for f in FAMILIES)
                     + "   " + ("ok" if ok_d else "REAL ALERTS LOST: " + ", ".join(p["lost_real"])))
        lines.append("     (reported) every labelled alert: "
                     + ", ".join(f"{f} {na[CHECK]['caught'].get(f, 0)} -> {nb[CHECK]['caught'].get(f, 0)} of "
                                 f"{p['labelled'].get(f, 0)}" for f in FAMILIES)
                     + (f"; fewer in {', '.join(p['lost_any'])}" if p["lost_any"] else ""))
        ok_e = nb["hr"] >= na["hr"] - PS.HR_MARGIN
        checks.append(ok_e)
        lines.append(f"  E. heart rate within EC13 {na['hr']:.4f} -> {nb['hr']:.4f}   " + ("ok" if ok_e else "LOWER"))
        if tag == "icentia_new":
            ci = BM.cut_interval(p["rows"])
            ok = nb[CHECK]["false_24h"] < na[CHECK]["false_24h"] and ci["low"] > 0
            word = "ok" if ok else ("NOT LOWER" if not nb[CHECK]["false_24h"] < na[CHECK]["false_24h"]
                                    else "THE INTERVAL REACHES ZERO")
            bar = "F"
        else:
            ci = None
            ok = nb[CHECK]["false_24h"] <= na[CHECK]["false_24h"] + PS.FALSE_MARGIN
            word, bar = ("ok" if ok else "HIGHER"), "G"
        checks.append(ok)
        lines.append(f"  {bar}. false alerts per 24 h {na[CHECK]['false_24h']:.2f} -> {nb[CHECK]['false_24h']:.2f}   "
                     f"by family {na[CHECK]['by_family']} -> {nb[CHECK]['by_family']}   {word}")
        if ci:
            top = (f"the 5 biggest cuts are {100 * ci['top5_share']:.0f}% of it" if np.isfinite(ci["top5_share"])
                   else "no patient has fewer")
            lines.append(f"     the cut {ci['cut_24h']:.2f} per 24 h, 95% interval {ci['low']:.2f} to "
                         f"{ci['high']:.2f}; {ci['with_cut']} of the {ci['with_false']} patients with a false alert "
                         f"have fewer; {top}")
        lines.append(f"     (reported) ours alone, no check: {na[OURS]['false_24h']:.2f} -> {nb[OURS]['false_24h']:.2f}"
                     + ("" if p["same_ref"] else "; THE LABELLED ALERTS DIFFER BETWEEN VERSIONS"))
    checks.append(errors == 0)
    lines.append(f"A. errors (beat model, records): {errors}")
    if not judged or missing or not have_cinc:
        why = ("a quick look" if not judged else "missing: " + ", ".join(missing) if missing
               else "no CinC true alarms")
        lines.append(f"-> not judged ({why})")
        return lines, None
    passed = bool(all(checks))
    lines.append("-> " + ("PASS: MEMORY_TRUST goes on in the app" if passed else "FAIL: MEMORY_TRUST stays off"))
    return lines, passed


# ------------------------------------------------------------------ running
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", type=Path, default=C.RAW_DIR)
    ap.add_argument("--extra", type=Path, default=BM.EXTRA, help="where the new Icentia11k patients are fetched")
    ap.add_argument("--cache-dir", type=Path, default=None, help="where the beat caches are (default: config)")
    ap.add_argument("--gate-ckpt", type=Path, default=Path("checkpoints/quality_gate.pt"))
    ap.add_argument("--beat-ckpt", type=Path, default=BC.BEAT_CKPT)
    ap.add_argument("--cinc", type=Path, default=D.CINC_DIR,
                    help="the folder CinC 2015's training.zip is unpacked in (its .hea files are found inside)")
    ap.add_argument("--icentia", type=int, default=None,
                    help=f"new Icentia11k patients (default {N_ICENTIA}; fewer is a quick look)")
    ap.add_argument("--edb", type=int, default=-1, help="EDB records (-1: every train and val one)")
    ap.add_argument("--fantasia", type=int, default=-1, help="Fantasia records (-1: every train and val one)")
    ap.add_argument("--download-only", action="store_true", help="fetch the new Icentia11k patients and stop")
    ap.add_argument("--workers", type=int, default=max(1, min(4, (os.cpu_count() or 2) - 1)))
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args(argv)

    n_ic = N_ICENTIA if a.icentia is None else a.icentia
    seen, cache_files = BM.cached_patients(a.cache_dir)
    t0 = time.time()
    try:
        sel = select_new(a.extra, n_ic, a.raw, seen)
    except FileNotFoundError as e:
        print(f"no {e}: beat_check_more.py's selection says which patients are not new. Run it first:\n"
              "  caffeinate -i python experiments/beat_check_more.py --download-only")
        return 1
    except BM.Transient as e:
        print(f"PhysioNet could not be reached ({e}). What was fetched is kept; run the same command again.")
        return 1
    size = sum(f.stat().st_size for p in sel["accepted"]
               for f in (a.extra / "icentia11k" / BM.rel(p)).parent.glob(f"{p}_s00.*"))
    print(f"  new Icentia11k patients: {len(sel['accepted'])} of {n_ic} ({size / 1e6:.0f} MB in {a.extra}), after "
          f"the {sel['left_out']} beat_check_more.py took or skipped; skipped {dict(Counter(sel['skipped'].values()))}",
          flush=True)
    if len(sel["accepted"]) < n_ic:
        print("not enough new patients")
        return 1
    if a.download_only:
        return 0
    for p, what in ((a.gate_ckpt, "quality gate"), (a.beat_ckpt, "beat model")):
        if not p.exists():
            print(f"no {what} at {p}")
            return 1
    src = {}
    for ds, lim in (("edb", a.edb), ("fantasia", a.fantasia)):
        try:
            names, left = BM.records(ds, a.raw, seen)
        except FileNotFoundError:
            print(f"no {ds} under {a.raw}. Once:\n  python -m munji_ai.data.download {ds}")
            return 1
        src[ds] = names[:lim] if lim >= 0 else names
        print(f"  {ds}: {len(src[ds])} records (left out: {left or 'none'})", flush=True)
    cinc = D.cinc_records(a.cinc)
    if not cinc:
        print(f"no CinC 2015 records in {a.cinc}. Once:\n  mkdir -p {a.cinc} && curl -L -o "
              f"{a.cinc / 'training.zip'} {D.CINC_URL}\n  unzip -q {a.cinc / 'training.zip'} -d {a.cinc}")
        return 1
    if a.workers > 1:
        os.environ.setdefault("OMP_NUM_THREADS", "1")
    judged = a.icentia is None and a.edb == -1 and a.fantasia == -1
    print(f"  CinC 2015 {len(cinc)}; {a.workers} workers", flush=True)

    syn = synthetic(BC.segmenter(a.beat_ckpt))
    per, notes = {}, []
    run_jobs("cinc_job", [(str(p), a.gate_ckpt, a.beat_ckpt) for p in cinc], a.workers, per, notes, t0)
    jobs = ([("icentia_new", "icentia11k", f"{p}_s00", a.extra, a.gate_ckpt, a.beat_ckpt) for p in sel["accepted"]]
            + [("edb", "edb", n, a.raw, a.gate_ckpt, a.beat_ckpt) for n in src["edb"]]
            + [("fantasia", "fantasia", n, a.raw, a.gate_ckpt, a.beat_ckpt) for n in src["fantasia"]])
    run_jobs("record_job", jobs, a.workers, per, notes, t0)
    lines, passed = verdict(per, syn, judged)
    print("\nTHE SIZE MEMORY THAT MUST EARN ITS SAY, ON NEW PATIENTS\n" + "\n".join(lines))
    if notes:
        print("  records not run: " + "; ".join(notes))
    a.out.mkdir(parents=True, exist_ok=True)
    pools = {tag: {k: v for k, v in pooled(per, tag).items() if k != "rows"} for tag, _ in SOURCES}
    (a.out / OUT_FILE).write_text(json.dumps(
        {"lines": lines, "passed": passed, "judged": judged, "beat_ckpt": str(a.beat_ckpt),
         "beat_caches_here": cache_files, "icentia_new": sel["accepted"], "icentia_skipped": sel["skipped"],
         "edb": src["edb"], "fantasia": src["fantasia"], "pooled": pools, "cinc": pooled_cinc(per),
         "synthetic": syn, "records": per, "notes": notes}, indent=1, default=float))
    print(f"\n{time.time() - t0:.0f} s; results in {a.out / OUT_FILE}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
