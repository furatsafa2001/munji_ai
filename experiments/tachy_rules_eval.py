"""The sustained tachycardia alert (rate_engine: 180 bpm or more held 30 s, warning) measured by our own rule on the
experts' beats, as the bradycardia and pause alerts are: how many real ones the app sends, and how many false ones.

    caffeinate -i python experiments/tachy_rules_eval.py --download-only      # fetch the new patients
    caffeinate -i python experiments/tachy_rules_eval.py                      # the run, judged
    python experiments/tachy_rules_eval.py --icentia 5 --ltafdb 2 --svdb 2    # a quick look, not judged

Why. The bradycardia and pause alerts are measured against the alerts our own rules give on the experts' beats
(carry_recheck_eval.py and the runs after it); the tachycardia alert never was: CinC 2015 draws its line at 140 bpm
(eval_rules_challenge2015.py), not at our 180 bpm held 30 s, so its alarms do not test our rule. The other
fast-rhythm alerts have their own evaluations and are not run here: reported from them, below.

What is run: the app today, as gap_search_eval.py's now_p (the gate as deployed, leads on, the beat model check, the
P-wave check, each record's P wave, QRS template and patch-on QRS size learnt once, as at patch-on; window agreement
and the second search off), on each record as carry_recheck_eval.version_run runs it. A labelled alert is one the same
rules and decision layer send on the experts' beats; it is REAL when size05_real_eval.is_real calls it real (the
labels hold and their beats are visible); matched when the app sends a tachycardia alert within 30 s
(eval_rules_holter.MATCH_SEC). A false alert is a tachycardia alert of the app's that no labelled one matches.

The data (fixed before running), no test split:
    LTAFDB and SVDB: every train and val record (their beat labels reviewed by experts). The quality gate and the beat
        model learnt from their train split, and the gate's verdict counts for a rate alert, so the train split may
        read a little better than unseen patients: it is reported apart, not judged.
    Icentia11k, new patients: the next N_ICENTIA (300) in carry_fix_eval.pool()'s order after every patient the eleven
        earlier runs took or skipped (AFTER: rate_vote_eval.py's ten and rate_vote_eval.py itself), segment s00, kept in
        SELECTION_FILE. Without the eleven selection files there is no knowing which patients are new: refused.

Pass (fixed before running), with the beat model check:
    A. every record ran, and the beat model without an error;
    T. of the REAL labelled tachycardia alerts in the records the models did not learn from (LTAFDB's and SVDB's val
       split, the new patients), the app matches at least MIN_CAUGHT (90%). Ours: above the AHA goal the WCT alert was
       held to (VT sensitivity over 75%, docs/template_comparator.md), a rate being simpler to read than a shape.
       Judged with MIN_REAL (20) of them or more: with fewer, the 95% interval is too wide to say anything; what there
       is is reported;
    F. false tachycardia alerts on the new patients, daily life: at most MAX_FALSE_24H (0.5) per 24 h. Ours: the
       other warnings sit under it (AF 0.11 per 24 h on NSRDB, commit 3f57305; possible SVT 0.008 on Icentia11k,
       docs/fast_narrow_rhythm.md; WCT 0.30 in noise the gate passed, docs/template_comparator.md).
    T and F are judged one by one, and neither when A fails. Both pass: the tachycardia alert stays as it is and its
    figures go to the docs. A fail: the misses or the false alerts (record and time, kept in the results) are looked
    at for their cause, as rate_alert_why.py looked at the bradycardia and pause ones; nothing in the app changes
    without approval.

Expected, written before the run: F fails. gap_search_eval.py's 300 new patients gave 32 false tachycardia alerts of
now_p's in about 341 h, about 2.3 per 24 h. T is judged only if LTAFDB's fast AF gives enough labelled alerts in its
val split; then most are matched, as the app reads the same signal the labels come from, the misses coming from beats
the detector misses or counts twice at fast rates.

Reported, not judged: T and F by source and split, without the beat model check too; each labelled alert's record,
time, REAL or not and why, matched or not; each false alert's record and time; the other fast-rhythm alerts from their
own evaluations (OTHER_PATHS), not measured here.

Fetches into data/beat_check_extra (--extra); writes checkpoints/tachy_rules/tachy_rules_eval.json (--out).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import beat_check_eval as BC  # noqa: E402
import beat_check_more as BM  # noqa: E402
import carry_fix_eval as CF  # noqa: E402
import carry_recheck_eval as G  # noqa: E402
import rate_vote_eval as V  # noqa: E402
import size05_real_eval as S5  # noqa: E402
import template_guard_eval as TG  # noqa: E402

from munji_ai import config as C  # noqa: E402

FS = C.TARGET_FS
OURS, CHECK = BC.OURS, BC.CHECK
BASE = "now_p"
FAMILY = "tachy"
N_ICENTIA = 300
AFTER = V.AFTER + (V.SELECTION_FILE,)                      # the patients already used: eleven runs
SELECTION_FILE = "selection_tachy_rules.json"
SOURCES = (("icentia_new", "icentia11k", "Icentia11k, new patients"), ("ltafdb", "ltafdb", "LTAFDB"),
           ("svdb", "svdb", "SVDB"))
MIN_CAUGHT = 0.90                                          # bar T, ours (docstring)
MIN_REAL = 20                                              # bar T judged from this many REAL labelled alerts
MAX_FALSE_24H = 0.5                                        # bar F, ours (docstring)
OTHER_PATHS = (
    "possible SVT (fast_narrow): alerts on 4 of 17 SVT episodes at 150 bpm or more, shares not stable; 0.008 false "
    "alerts per 24 h in Icentia11k daily life, 199 patients, 476 days (95% upper 0.022) (docs/fast_narrow_rhythm.md)",
    "WCT, possible VT (template comparator): 75% of 24 verified VT runs (VFDB) reach the alert's share, at the AHA "
    "goal; no false alert in labelled signal over 889 h of 255 Icentia11k patients, 0.30 per 24 h in noise the gate "
    "passed, 3 patients (docs/template_comparator.md, run 4)")
OUT = Path("checkpoints/tachy_rules")
OUT_FILE = "tachy_rules_eval.json"


# ------------------------------------------------------------------ the data
def select_new(extra: Path, n: int, raw: Path, seen: set, log=print, fetcher=None) -> dict:
    """template_guard_eval.select_new after the eleven earlier runs, kept in this run's own SELECTION_FILE."""
    keep = TG.AFTER, TG.SELECTION_FILE
    TG.AFTER, TG.SELECTION_FILE = AFTER, SELECTION_FILE
    try:
        return TG.select_new(extra, n, raw, seen, log, fetcher)
    finally:
        TG.AFTER, TG.SELECTION_FILE = keep


def records(ds: str, raw: Path) -> tuple:
    """({record: split}, left out): a dataset's train and val records on disk; the test ones counted, never read."""
    from munji_ai.data import splits as S
    from munji_ai.data.loader import _patient_id, list_records
    from munji_ai.data.registry import get

    d = get(ds)
    names, out = {}, Counter()
    for n in list_records(ds, raw):
        split = S.assign(_patient_id(d, n))
        if split == "test":
            out["test split"] += 1
        else:
            names[n] = split
    return names, dict(out)


# ------------------------------------------------------------------ one record
def tachy_alerts(sig, beats, run: dict, size) -> dict:
    """A record's tachycardia alerts from one carry_recheck_eval.version_run: each labelled one (its time, REAL or not
    and why, matched with the beat model check and without) and each false one of each candidate (its time)."""
    win = int(C.RULES_WINDOW_SEC * FS)
    labelled = []
    for t, fam, _ in run["ref"]:
        if fam != FAMILY:
            continue
        e = int(round(t * FS))
        s = max(0, e - win)
        real, why = S5.is_real(fam, sig[s:e], beats[(beats >= s) & (beats < e)] - s, size)
        labelled.append({"t": float(t), "real": bool(real), "why": why,
                         **{c: bool(BC.W.matched(t, fam, run["eng"][c])) for c in (OURS, CHECK)}})
    false = {c: [float(t) for t, f, _ in run["eng"][c] if f == FAMILY and not BC.W.matched(t, f, run["ref"])]
             for c in (OURS, CHECK)}
    return {"labelled": labelled, "false": false}


def record_job(args: tuple) -> tuple:
    """One record: its split, hours, patch-on QRS size, the beat model's errors, and its tachycardia alerts in the
    app today (tachy_alerts)."""
    tag, ds, name, raw, gate_ckpt, beat_ckpt, split = args
    try:
        from munji_ai.data import template_pairs as TP
        from munji_ai.eval import eval_rules_holter as H

        sig, beats, skip = BC.W.load(name, raw, ds)
        beats = np.sort(np.asarray(beats, np.int64))
        valid = ~H.missing_mask(ds, name, raw, len(sig))
        tpl, wide, pw = CF.learnt(sig, TP.TEMPLATE_SEARCH_SEC)
        size = TP.patient_qrs_mv(wide, FS)
        p5 = BC.RG.gate_blocks(gate_ckpt, sig)
        bm, covered, errors = BC.beat_model_beats(sig, p5, valid, BC.segmenter(beat_ckpt))
        V.set_version(BASE)                                      # the app today: no vote, no second search
        run = G.version_run(sig, beats, skip, p5, bm, covered, pw, tpl)
        out = {"split": split, "hours": run["used"] * C.RULES_STRIDE_SEC / 3600.0, "size_mv": size,
               "errors": list(errors), **tachy_alerts(sig, beats, run, size)}
        return tag, name, out, ""
    except Exception as e:                                       # report, do not stop the run
        return tag, name, None, f"{type(e).__name__}: {e}"
    finally:
        V.restore()


def run_jobs(jobs: list, workers: int, per: dict, notes: list, t0: float) -> None:
    import tachy_rules_eval as M                               # by module name, so spawned workers find it

    if workers <= 1:
        results = map(M.record_job, jobs)
    else:
        import multiprocessing
        from concurrent.futures import ProcessPoolExecutor, as_completed

        ex = ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"))
        results = (f.result() for f in as_completed([ex.submit(M.record_job, j) for j in jobs]))
    for i, (tag, name, r, note) in enumerate(results):
        if r is None:
            notes.append(f"{tag}/{name}: {note}")
        else:
            per[f"{tag}/{name}"] = r
        print(f"  {i + 1}/{len(jobs)}  {tag}/{name}  {time.time() - t0:.0f} s" + (f"  ({note})" if note else ""),
              flush=True)
    if workers > 1:
        ex.shutdown()


# ------------------------------------------------------------------ pooled
def wilson_low(k: int, n: int, z: float = 1.96) -> float:
    """The lower end of the Wilson 95% interval of k of n (nan for none)."""
    if not n:
        return float("nan")
    p = k / n
    d = 1 + z * z / n
    return float((p + z * z / (2 * n) - z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / d)


def pooled(rows: list, c: str = CHECK) -> dict:
    """Records' tachycardia counts for one candidate: hours, labelled, REAL, REAL matched, false (and per 24 h)."""
    hours = sum(r["hours"] for r in rows)
    lab = [a for r in rows for a in r["labelled"]]
    real = [a for a in lab if a["real"]]
    false = sum(len(r["false"][c]) for r in rows)
    return {"records": len(rows), "hours": hours, "labelled": len(lab), "real": len(real),
            "caught_real": sum(a[c] for a in real), "caught": sum(a[c] for a in lab), "false": false,
            "false_24h": 24.0 * false / hours if hours else float("nan"),
            "not_real_why": dict(Counter(a["why"] for a in lab if not a["real"]))}


def part(per: dict, tag: str | None = None, split: str | None = None) -> list:
    """The records of one source (tag) and split (None: all)."""
    return [r for k, r in sorted(per.items()) if (tag is None or k.startswith(tag + "/"))
            and (split is None or r["split"] == split)]


def unseen(per: dict) -> list:
    """The records the quality gate and the beat model did not learn from: the new patients, and LTAFDB's and SVDB's
    val split."""
    return part(per, "icentia_new") + [r for tag in ("ltafdb", "svdb") for r in part(per, tag, "val")]


def share(k: int, n: int) -> str:
    return f"{k} of {n}" + (f" ({100 * k / n:.0f}%, 95% low {100 * wilson_low(k, n):.0f}%)" if n else "")


# ------------------------------------------------------------------ the verdict
def verdict(per: dict, judged: bool, notes: list) -> tuple:
    """(lines, passed): bars A, T and F; passed {T: True, False or None when not judged, F: the same}."""
    lines = ["(reported) the app's tachycardia alerts against our rule on the experts' beats, by source and split: "
             "hours; REAL labelled alerts matched, with the beat model check and without; false alerts per 24 h"]
    for tag, _, label in SOURCES:
        for split in (("val", "train") if tag != "icentia_new" else (None,)):
            rows = part(per, tag, split)
            if not rows:
                continue
            p, o = pooled(rows, CHECK), pooled(rows, OURS)
            lines.append(f"  {label}" + (f", {split} split" if split else "") + f": {p['records']} records, "
                         f"{p['hours']:.0f} h; REAL {share(p['caught_real'], p['real'])}, without the check "
                         f"{o['caught_real']}; labelled {p['labelled']}, not REAL {p['not_real_why'] or 'none'}; false "
                         f"{p['false']} ({p['false_24h']:.2f} per 24 h), without the check {o['false']}")
    lines.append("(reported) the other fast-rhythm alerts, from their own evaluations, not measured here:")
    lines += [f"  {t}" for t in OTHER_PATHS]
    errors = sum(len(r["errors"]) for r in per.values()) + len(notes)
    u = pooled(unseen(per))
    f = pooled(part(per, "icentia_new"))
    why_t = ("a quick look" if not judged else "A failed" if errors else f"fewer than {MIN_REAL} REAL"
             if u["real"] < MIN_REAL else "")
    why_f = "a quick look" if not judged else "A failed" if errors else "no hours" if not f["hours"] else ""
    t_ok = None if why_t else bool(u["caught_real"] >= MIN_CAUGHT * u["real"])
    f_ok = None if why_f else bool(f["false_24h"] <= MAX_FALSE_24H)
    lines.append(f"A. records not run and the beat model's errors: {errors}" + ("   ok" if not errors else "   FAILED")
                 + (f" ({'; '.join(notes[:3])})" if notes else ""))
    lines.append(f"T. REAL labelled tachycardia alerts matched in the records the models did not learn from, with the "
                 f"beat model check: {share(u['caught_real'], u['real'])}; at least {100 * MIN_CAUGHT:.0f}%   "
                 + (f"not judged ({why_t})" if why_t else "ok" if t_ok else "MISSED"))
    lines.append(f"F. false tachycardia alerts on the new patients, daily life: {f['false']} in {f['hours']:.0f} h, "
                 f"{f['false_24h']:.2f} per 24 h; at most {MAX_FALSE_24H:g}   "
                 + (f"not judged ({why_f})" if why_f else "ok" if f_ok else "HIGHER"))
    passed = {"T": t_ok, "F": f_ok}
    for bar, word in (("T", "the misses"), ("F", "the false alerts")):
        if passed[bar] is False:
            lines.append(f"-> {bar} fails: {word} are kept in the results (record and time) for a look at their "
                         "cause; nothing in the app changes without approval")
        elif passed[bar] is True:
            lines.append(f"-> {bar} passes")
        else:
            lines.append(f"-> {bar} not judged")
    return lines, passed


# ------------------------------------------------------------------ running
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", type=Path, default=C.RAW_DIR)
    ap.add_argument("--extra", type=Path, default=BM.EXTRA, help="where the new Icentia11k patients are fetched")
    ap.add_argument("--cache-dir", type=Path, default=None, help="where the beat caches are (default: config)")
    ap.add_argument("--gate-ckpt", type=Path, default=Path("checkpoints/quality_gate.pt"))
    ap.add_argument("--beat-ckpt", type=Path, default=BC.BEAT_CKPT)
    ap.add_argument("--icentia", type=int, default=None,
                    help=f"new Icentia11k patients (default {N_ICENTIA}; fewer is a quick look)")
    ap.add_argument("--ltafdb", type=int, default=-1, help="LTAFDB records (-1: every train and val one)")
    ap.add_argument("--svdb", type=int, default=-1, help="SVDB records (-1: every train and val one)")
    ap.add_argument("--download-only", action="store_true", help="fetch the new Icentia11k patients and stop")
    ap.add_argument("--workers", type=int, default=max(1, min(4, (os.cpu_count() or 2) - 1)))
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args(argv)

    n_ic = N_ICENTIA if a.icentia is None else a.icentia
    seen, _ = BM.cached_patients(a.cache_dir)
    t0 = time.time()
    try:
        sel = select_new(a.extra, n_ic, a.raw, seen)
    except FileNotFoundError as e:
        print(f"no {e}: the selections of the eleven earlier runs say which patients are not new. Run "
              "rate_vote_eval.py --download-only first (and the runs before it).")
        return 1
    except BM.Transient as e:
        print(f"PhysioNet could not be reached ({e}). What was fetched is kept; run the same command again.")
        return 1
    print(f"  new Icentia11k patients: {len(sel['accepted'])} of {n_ic}, after the {sel['left_out']} the eleven "
          f"earlier runs took or skipped; by split {sel['split']}; skipped {dict(Counter(sel['skipped'].values()))}",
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
    for ds, lim in (("ltafdb", a.ltafdb), ("svdb", a.svdb)):
        try:
            names, left = records(ds, a.raw)
        except FileNotFoundError:
            print(f"no {ds} under {a.raw}. Once:\n  python -m munji_ai.data.download {ds}")
            return 1
        src[ds] = dict(list(names.items())[:lim]) if lim >= 0 else names
        print(f"  {ds}: {len(src[ds])} records, by split {dict(Counter(src[ds].values()))} (left out: "
              f"{left or 'none'})", flush=True)
    if a.workers > 1:
        os.environ.setdefault("OMP_NUM_THREADS", "1")
    judged = a.icentia is None and a.ltafdb == -1 and a.svdb == -1
    jobs = ([("icentia_new", "icentia11k", f"{p}_s00", a.extra, a.gate_ckpt, a.beat_ckpt, CF.split_of(p))
             for p in sel["accepted"]]
            + [(ds, ds, n, a.raw, a.gate_ckpt, a.beat_ckpt, split) for ds in ("ltafdb", "svdb")
               for n, split in src[ds].items()])
    per, notes = {}, []
    run_jobs(jobs, a.workers, per, notes, t0)
    lines, passed = verdict(per, judged, notes)
    print("\nTHE SUSTAINED TACHYCARDIA ALERT BY OUR RULE ON THE EXPERTS' BEATS\n" + "\n".join(lines))
    a.out.mkdir(parents=True, exist_ok=True)
    path = a.out / OUT_FILE
    result = {"lines": lines, "passed": passed, "judged": judged, "beat_ckpt": str(a.beat_ckpt),
              "icentia_new": sel["accepted"], "icentia_split": sel["split"], "ltafdb": src["ltafdb"],
              "svdb": src["svdb"], "unseen": pooled(unseen(per)), "records": per, "notes": notes}
    path.write_text(json.dumps(result, indent=1, default=float))
    print(f"\n{time.time() - t0:.0f} s; results in {path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
