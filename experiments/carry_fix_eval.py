"""Two fixes for the memory that goes on (qrs_detect.SHAPE_CHECK and GAP_ANCHOR): fewer false alerts with no real alert
lost, on patients nobody has looked at?

    caffeinate -i python experiments/carry_fix_eval.py --download-only      # fetch the new patients
    caffeinate -i python experiments/carry_fix_eval.py                      # the run, judged
    python experiments/carry_fix_eval.py --icentia 5 --edb 2 --fantasia 2   # a quick look, not judged

Why. p_wave_eval.py (6 Dec 2026): with the P-wave check on, the memory that goes on (MEMORY_CARRY) cut false alerts on
300 new Icentia11k patients from 60.31 to 17.44 per 24 h, but lost CinC 2015 b187l's true bradycardia and a labelled
pause in Icentia11k p02161_s00. p_wave_lost_why.py found both lost the same way: the memory handed on had sunk under
the patient's beats, a search-back took a smaller wave, the levels fell and more small waves came in the normal way;
no P wave had been learnt for either. The fixes (qrs_detect's docstring, with their sources): SHAPE_CHECK, a recovered
beat and a beat entering the size memory must look like the patient's QRS template from patch-on (Philips' ST/AR, a
wearable defibrillator's templates); GAP_ANCHOR, a beat found by search-back must also be half the beat before the gap
or more (Medtronic's channel that confirms a pause). On built signals (tests/test_carry_fix.py) SHAPE_CHECK keeps a
pause with P waves in it and, with no memory handed on, finds the beats after an artifact first in the window; it
fails a heart block from patch-on, whose template is the P waves' shape, which GAP_ANCHOR reads right; GAP_ANCHOR
alone lets P waves in through re-learning under a sunk memory, which SHAPE_CHECK closes.

The versions, as the app runs them: the gate as deployed, leads on, the beat model check, the P-wave check on (the app
today). now_p: nothing else (the app today); now_a: SHAPE_CHECK, no memory handed on; carry_a: SHAPE_CHECK with
MEMORY_CARRY; carry_ab: SHAPE_CHECK and GAP_ANCHOR with MEMORY_CARRY. GAP_ANCHOR alone is not run: its hole is on
record. Each record's P wave and QRS template are learnt once, as the app would at patch-on (the first qualifying 10 s
within template_pairs.TEMPLATE_SEARCH_SEC; for a CinC alarm, within its 300 s); with none, SHAPE_CHECK does nothing.
Each job puts the switches back as imported.

The data (fixed before running), no test split. MIT-BIH is not used: its DS2 half is the held-out test, its DS1 half
the beat model's own.
    Icentia11k, new patients: the next N_ICENTIA in beat_check_more.py's order after every patient beat_check_more.py,
        memory_trust_eval.py, memory_carry_eval.py or p_wave_eval.py accepted or skipped, segment s00 each, skipped as
        they skip; fetched into data/beat_check_extra, kept in its own selection file. Without the four selection files
        there is no knowing which patients are new: refused.
        Amended 6 Dec 2026, before any version was run: the val-split patients numbered p02000 and up ran out after
        172 (the four earlier runs took or skipped 1,200), so the rest come from the train-split patients numbered
        p02000 and up, in the same hash order (pool()). The pipeline downloads p00000 to p01999 only, so no model
        trained on them or chose an epoch on them. A test-split patient is never taken. The selection file and the
        results name each patient's split.
    EDB and Fantasia: every train and val record, as beat_check_more.py.
    CinC 2015: the training alarms experts labelled, b187l among them.
    Synthetic: as p_wave_eval.py (beat_check_eval's cases, memory_carry_eval's streams, p_streams()).
    Reported, not judged (looked at already): Icentia11k p02161_s00, the pause p_wave_eval.py's carry_p lost.

Real labelled alerts and matching as p_wave_eval.py: size05_real_eval.is_real, then real_check.judge with the whole
record; an absence matches only on the same gap (overlapping by more than 150 ms).

Pass (fixed before running), each of now_a, carry_a and carry_ab against now_p, judged on its own:
    A. the beat model and every record ran without an error (a record that cannot be read is named and left out);
    B. CinC 2015, each alarm type: true alarms raised not fewer; false alarms raised not more;
    C. synthetic: every right-family finding now_p gives in beat_check_eval's cases, it gives too; in each stream with
       an event, every kind of alert now_p sends, it sends too, no later; in each stream without one, no more alerts
       (p_wave_eval.py's known limit reported apart);
    D. no real alert lost: in no record of the new Icentia11k patients, EDB or Fantasia, for brady or for absence, does
       it match fewer real labelled alerts;
    E. heart rate within EC13, each source: not lower by more than 0.5 percentage points;
    F. new Icentia11k patients: fewer false alerts per 24 h, and the 95% interval of the cut (patients resampled
       BOOT_N times, beat_check_more's seed) above zero, so the cut is not one or two patients;
    G. EDB and Fantasia: false alerts per 24 h not higher by more than 0.1;
    H. each heart block of p_wave_eval.p_streams(): the ventricles' rate read (EC13) and a bradycardia alert sent.
    Of the versions that pass, the one with the fewest false alerts per 24 h on the new Icentia11k patients goes on in
    the app (ties: the first of now_a, carry_a, carry_ab, the fewest changes; its switches, the template handed to
    every window, the Dart port). None: everything stays as it is.
Reported, not judged: as p_wave_eval.py; how many records have a template; b187l and p02161_s00 in every version.

Fetches into data/beat_check_extra (--extra); writes checkpoints/carry_fix/carry_fix_eval.json (--out).
"""

from __future__ import annotations

import argparse
import hashlib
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
import memory_carry_eval as E  # noqa: E402
import p_wave_eval as PE  # noqa: E402
import patient_size_eval as PS  # noqa: E402
import real_recount as RR  # noqa: E402
import size05_real_eval as S5  # noqa: E402

from munji_ai import config as C  # noqa: E402
from munji_ai.rules import qrs_detect as Q  # noqa: E402

FS = C.TARGET_FS
DEFAULTS = (Q.P_WAVE_CHECK, Q.MEMORY_CARRY, Q.SHAPE_CHECK, Q.GAP_ANCHOR)   # as imported, put back after every job
OURS, CHECK = BC.OURS, BC.CHECK
BASE = "now_p"
FLAGS = {"now_p": (False, False, False), "now_a": (False, True, False),     # (MEMORY_CARRY, SHAPE_CHECK, GAP_ANCHOR)
         "carry_a": (True, True, False), "carry_ab": (True, True, True)}
VERSIONS = tuple(FLAGS)
STEPS = (("now_a", "A, the QRS shape, no memory handed on", "SHAPE_CHECK on"),
         ("carry_a", "A with the memory that goes on", "SHAPE_CHECK and MEMORY_CARRY on"),
         ("carry_ab", "A and B with the memory that goes on", "SHAPE_CHECK, GAP_ANCHOR and MEMORY_CARRY on"))
FAMILIES = PE.FAMILIES
SOURCES = BM.SOURCES
N_ICENTIA = 300
AFTER = PE.AFTER + (PE.SELECTION_FILE,)        # the patients already used
SELECTION_FILE = "selection_carry_fix.json"
SEEN = ("p02161",)                              # reported, not judged: p_wave_eval's carry_p lost its pause
OUT = Path("checkpoints/carry_fix")
OUT_FILE = "carry_fix_eval.json"
WATCH = PE.WATCH                                # b187l
SMALL_QRS_MV = PE.SMALL_QRS_MV


def set_version(v: str) -> None:
    Q.P_WAVE_CHECK = True
    Q.MEMORY_CARRY, Q.SHAPE_CHECK, Q.GAP_ANCHOR = FLAGS[v]


def restore() -> None:
    """The app's switches back as they were imported (DEFAULTS)."""
    Q.P_WAVE_CHECK, Q.MEMORY_CARRY, Q.SHAPE_CHECK, Q.GAP_ANCHOR = DEFAULTS


def learnt(x: np.ndarray, search_sec: float | None = None) -> tuple:
    """(QRS template, wide template, P wave) as the app learns them at patch-on, each None when there is none."""
    from munji_ai.data import template_pairs as TP
    from munji_ai.rules import p_wave as PW

    tpl, wide = TP.templates_from_signal(x, FS, (), search_sec)
    return tpl, wide, PW.from_signal(x, FS, (), search_sec)


# ------------------------------------------------------------------ the new Icentia11k patients
def split_of(pid: str) -> str:
    from munji_ai.data import splits as S

    return S.assign(f"icentia11k:{pid}")


def pool() -> list:
    """The order new patients are taken in: beat_check_more.candidates() (the val-split patients numbered FIRST_NEW
    and up), then the train-split patients numbered FIRST_NEW and up, in the same hash order (amended 6 Dec 2026, see
    the docstring). Never a test-split patient."""
    pids = [f"p{k:05d}" for k in range(BM.FIRST_NEW, BM.LAST_PATIENT + 1)]
    train = [p for p in pids if split_of(p) == "train"]
    return BM.candidates() + sorted(train, key=lambda p: hashlib.sha256(f"{BM.ORDER_SEED}:{p}".encode()).hexdigest())


def select_new(extra: Path, n: int, raw: Path, seen: set, log=print, fetcher=None) -> dict:
    """p_wave_eval.select_new after the four earlier runs, from pool(), kept in its own SELECTION_FILE with each
    accepted patient's split."""
    fetcher = fetcher or BM.fetch
    before = set()
    for name in AFTER:
        theirs = Path(extra) / "icentia11k" / name
        if not theirs.exists():
            raise FileNotFoundError(theirs)
        used = json.loads(theirs.read_text())
        before |= set(used.get("accepted", [])) | set(used.get("skipped", {}))
    path = Path(extra) / "icentia11k" / SELECTION_FILE
    old = json.loads(path.read_text()) if path.exists() else {}
    accepted, skipped = list(old.get("accepted", [])), dict(old.get("skipped", {}))
    local = Path(raw) / "icentia11k"
    todo = [p for p in pool() if p not in before and p not in skipped and p not in accepted]
    i = 0

    def save():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"order_seed": BM.ORDER_SEED, "after": list(AFTER), "left_out": len(before),
                                    "accepted": accepted, "split": {p: split_of(p) for p in accepted},
                                    "skipped": skipped}, indent=1))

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
    return {"accepted": accepted[:n], "skipped": skipped, "left_out": len(before),
            "split": dict(Counter(split_of(p) for p in accepted[:n]))}


# ------------------------------------------------------------------ one version on one record
def reports(x: np.ndarray, bm, whole: bool, carry, step: int, pw, tpl) -> tuple:
    """p_wave_eval.reports with the record's QRS template too (tpl; None when none was learnt)."""
    from munji_ai.eval.eval_rules_holter import reference_report
    from munji_ai.rules import rate_engine as R

    rep = R.analyse(np.asarray(x, float), FS, carry=carry, carry_at=step, p_wave=pw, template=tpl)
    if not whole:
        return {c: rep for c in BC.CANDS}, rep.carry
    bm_rep = reference_report(np.asarray(bm, np.int64), 0, len(x))
    return ({OURS: rep, CHECK: BC.checked(rep, bm_rep, False), BC.CHECK_ASYS: BC.checked(rep, bm_rep, True)},
            rep.carry)


def version_run(sig, beats, skip, p5, bm, covered, pw, tpl) -> dict:
    """p_wave_eval.version_run, each window analysed with the record's P wave and QRS template."""
    from munji_ai.decision.decision_layer import DecisionLayer
    from munji_ai.eval.eval_rules_holter import FAMILY_OF, reference_report
    from munji_ai.rules import rate_engine as R

    import gate_rule_eval as G

    win, step = int(C.RULES_WINDOW_SEC * FS), int(C.RULES_STRIDE_SEC * FS)
    cum = np.concatenate([[0], np.cumsum(skip)])
    cov = np.concatenate([[0], np.cumsum(~np.asarray(covered, bool))])
    bm = np.sort(np.asarray(bm, np.int64))
    dl_ref, dls = DecisionLayer(), {c: DecisionLayer() for c in (OURS, CHECK)}
    eng, ref = {c: [] for c in (OURS, CHECK)}, []
    used = hr_ok = hr_n = 0
    carry = [] if Q.MEMORY_CARRY else None
    for s in range(0, len(sig) - win + 1, step):
        t = (s + win) / FS
        if cum[s + win] - cum[s]:
            for dl in (dl_ref, *dls.values()):
                dl.on_rate(t, R.RateReport(), usable=True, lead_off=False, complete=False)
            if carry is not None:
                carry = Q.carry_on(carry, step, FS)
            continue
        used += 1
        ok = G.usable(p5, s, win)["mean"] if p5 is not None else True
        r = reference_report(beats, s, s + win)
        gap = E.labelled_gap(beats, s, s + win)
        ref += [(t, FAMILY_OF[a.kind], gap) for a in dl_ref.on_rate(t, r, usable=True, lead_off=False)
                if a.severity != "info"]
        whole = cov[s + win] - cov[s] == 0
        inside = bm[np.searchsorted(bm, s):np.searchsorted(bm, s + win)] - s
        reps, carry = reports(sig[s:s + win], inside, whole, carry, step, pw, tpl)
        e = reps[OURS]
        if np.isfinite(e.bpm) and np.isfinite(r.bpm):
            hr_n += 1
            hr_ok += int(abs(e.bpm - r.bpm) <= max(0.10 * r.bpm, 5.0))
        for c in (OURS, CHECK):
            g = (s + reps[c].gap_at[0], s + reps[c].gap_at[1]) if reps[c].gap_at else None
            eng[c] += [(t, FAMILY_OF[a.kind], g) for a in dls[c].on_rate(t, reps[c], usable=ok, lead_off=False)
                       if a.severity != "info"]
    return {"ref": ref, "eng": eng, "used": used, "hr_ok": hr_ok, "hr_n": hr_n}


def record_job(args: tuple) -> tuple:
    """One record, every version: false alerts, labelled and real labelled alerts matched (p_wave_eval.matches), the
    EC13 count, and the P wave and QRS template learnt at patch-on."""
    tag, ds, name, raw, gate_ckpt, beat_ckpt = args
    try:
        from munji_ai.data import template_pairs as TP
        from munji_ai.eval import eval_rules_holter as H

        sig, beats, skip = BC.W.load(name, raw, ds)
        valid = ~H.missing_mask(ds, name, raw, len(sig))
        tpl, wide, pw = learnt(sig, TP.TEMPLATE_SEARCH_SEC)
        size = TP.patient_qrs_mv(wide, FS)
        p5 = BC.RG.gate_blocks(gate_ckpt, sig)
        bm, covered, errors = BC.beat_model_beats(sig, p5, valid, BC.segmenter(beat_ckpt))
        runs = {}
        for v in VERSIONS:
            set_version(v)
            runs[v] = version_run(sig, beats, skip, p5, bm, covered, pw, tpl)
        restore()
        win = int(C.RULES_WINDOW_SEC * FS)
        labelled = []
        for t, fam, gap in runs[BASE]["ref"]:
            e = int(round(t * FS))
            s = max(0, e - win)
            real, why = S5.is_real(fam, sig[s:e], beats[(beats >= s) & (beats < e)] - s, size)
            labelled.append({"t": t, "family": fam, "real": bool(real), "why": why, "gap": list(gap)})
        labelled = RR.judged(sig, beats, labelled, size)
        ref = runs[BASE]["ref"]
        out = {"hours": runs[BASE]["used"] * C.RULES_STRIDE_SEC / 3600.0, "size_mv": size,
               "p_wave": PE.p_info(pw), "template": tpl is not None, "errors": errors, "labelled": labelled,
               "same_ref": all(rr["ref"] == ref for rr in runs.values())}
        for v, rr in runs.items():
            out[v] = {"hr_ok": rr["hr_ok"], "hr_n": rr["hr_n"]}
            for c in (OURS, CHECK):
                out[v][c] = PE.matches(labelled, rr["eng"][c], ref)
        return tag, name, out, ""
    except Exception as e:                                       # report, do not stop the run
        return tag, name, None, f"{type(e).__name__}: {e}"
    finally:
        restore()


def cinc_job(args: tuple) -> tuple:
    """One CinC 2015 record, every version (p_wave_eval.cinc_job), with the P wave and QRS template learnt from its
    300 s."""
    path, gate_ckpt, beat_ckpt = args
    path = Path(path)
    try:
        import wfdb

        from munji_ai.data.preprocess import model_path
        from munji_ai.eval import eval_rules_challenge2015 as CE

        rec = wfdb.rdrecord(str(path.with_suffix("")))
        kind, label = CE._alarm(rec.comments or [])
        if kind is None or label is None:
            return "cinc", path.stem, None, "no true or false label for a rate alarm"
        ch = CE._pick_lead(rec.sig_name)
        if ch is None:
            return "cinc", path.stem, None, "no ECG lead"
        fs = int(round(rec.fs))
        raw = np.asarray(rec.p_signal[:int(D.CINC_BEFORE_SEC * fs), ch], float)
        last = raw[int((D.CINC_BEFORE_SEC - CE.LOOKBACK_SEC) * fs):]
        if raw.size < int(D.CINC_BEFORE_SEC * fs) or np.isnan(last).any():
            return "cinc", path.stem, None, "no signal in the 50 s before the alarm"
        x = model_path(np.nan_to_num(raw), fs)
        valid = ~np.isnan(raw)
        if len(x) != len(raw):                                   # resampled: the gaps scaled with it
            valid = valid[np.minimum((np.arange(len(x)) * len(raw) // len(x)), len(raw) - 1)]
        tpl, _, pw = learnt(x)
        p5 = BC.RG.gate_blocks(gate_ckpt, x)
        bm, covered, errors = BC.beat_model_beats(x, p5, valid, BC.segmenter(beat_ckpt))
        win, step = int(C.RULES_WINDOW_SEC * FS), int(C.RULES_STRIDE_SEC * FS)
        lo = int((D.CINC_BEFORE_SEC - CE.LOOKBACK_SEC) * FS)
        out = {"p_wave": PE.p_info(pw), "template": tpl is not None}
        for v in VERSIONS:
            set_version(v)
            carry = [] if Q.MEMORY_CARRY else None
            raised, n, whole_n = {c: False for c in BC.CANDS}, 0, 0
            for s in range(lo % step if carry is not None else lo, len(x) - win + 1, step):
                if s < lo and not valid[s:s + win].all():            # a gap before the alarm: not analysed, aged
                    carry = Q.carry_on(carry, step, FS)
                    continue
                whole = bool(covered[s:s + win].all())
                reps, carry = reports(x[s:s + win], bm[(bm >= s) & (bm < s + win)] - s, whole, carry, step, pw, tpl)
                if s < lo:
                    continue
                n, whole_n = n + 1, whole_n + whole
                for c in BC.CANDS:
                    raised[c] |= bool(reps[c].kinds() & CE.ALARMS[kind])
            out[v] = {"kind": kind, "true": bool(label), "lead": rec.sig_name[ch], "raised": raised, "windows": n,
                      "whole": whole_n, "errors": errors}
        return "cinc", path.stem, out, ""
    except Exception as e:                                       # report, do not stop the run
        return "cinc", path.stem, None, f"{type(e).__name__}: {e}"
    finally:
        restore()


def run_jobs(fn_name: str, jobs: list, workers: int, per: dict, notes: list, t0: float) -> None:
    import carry_fix_eval as M                               # by module name, so spawned workers find it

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
def streamed(x: np.ndarray, pw=None, tpl=None, block_from: float | None = None) -> dict:
    """p_wave_eval.streamed with the stream's QRS template too."""
    from munji_ai.decision.decision_layer import DecisionLayer
    from munji_ai.rules import rate_engine as R

    dl, alerts, kinds, bpm, block = DecisionLayer(), [], Counter(), [], []
    for t, rep in R.sliding_reports(x, p_wave=pw, template=tpl):
        kinds.update(rep.kinds())
        if np.isfinite(rep.bpm):
            bpm.append(rep.bpm)
        if block_from is not None and t - C.RULES_WINDOW_SEC >= block_from:
            block.append(float(rep.bpm))
        alerts += [[t, a.kind] for a in dl.on_rate(t, rep, usable=True, lead_off=False) if a.severity != "info"]
    out = {"alerts": alerts, "windows": dict(kinds), "bpm": float(np.median(bpm)) if bpm else float("nan")}
    if block_from is not None:
        out["block_rates"] = block
        out["block_brady"] = [k for t, k in alerts if t > block_from and R.KINDS[k][0] == "brady"]
    return out


def synthetic(model) -> dict:
    """p_wave_eval.synthetic, each version, each stream with the P wave and QRS template learnt from it."""
    cases = [(n, x, e, None, False) for n, x, e in E.streams()] + PE.p_streams()
    got = {n: learnt(x) for n, x, *_ in cases}
    out = {"cases": {}, "streams": {}, "event": {n: e for n, _, e, _, _ in cases},
           "p_wave": {n: PE.p_info(g[2]) for n, g in got.items()},
           "template": {n: g[0] is not None for n, g in got.items()},
           "block": {n: {"rate": r, "judged": j} for n, _, _, r, j in cases if r is not None}}
    try:
        for v in VERSIONS:
            set_version(v)
            out["cases"][v] = BC.synthetic(model)
            out["streams"][v] = {n: streamed(x, got[n][2], got[n][0], None if r is None else PE.SINUS_SEC)
                                 for n, x, _, r, _ in cases}
    finally:
        restore()
    return out


# ------------------------------------------------------------------ pooled
def pooled(per: dict, tag: str) -> dict:
    """p_wave_eval.pooled over this run's versions, with how many records have a template."""
    recs = PE.records_of(per, tag)
    hours = sum(r["hours"] for r in recs.values())
    alerts = [a for r in recs.values() for a in r["labelled"]]
    out = {"records": len(recs), "hours": hours, "errors": sum(len(r["errors"]) for r in recs.values()),
           "labelled": dict(Counter(a["family"] for a in alerts)),
           "real": dict(Counter(a["family"] for a in alerts if a["real_new"])),
           "same_ref": all(r["same_ref"] for r in recs.values()),
           "templates": sum(bool(r.get("template")) for r in recs.values()),
           "p_waves": sum(bool(r["p_wave"]["found"]) for r in recs.values())}
    for v in VERSIONS:
        o = {}
        for c in (OURS, CHECK):
            fam = sum((Counter(r[v][c]["false"]) for r in recs.values()), Counter())
            o[c] = {"false": sum(fam.values()), "false_24h": 24.0 * sum(fam.values()) / hours if hours else np.nan,
                    "by_family": dict(fam)}
            for key in ("caught", "caught_real", "caught_real_loose", "caught_real_time", "caught_real_size05"):
                o[c][key] = dict(sum((Counter(r[v][c][key]) for r in recs.values()), Counter()))
        n = sum(r[v]["hr_n"] for r in recs.values())
        o["hr"] = sum(r[v]["hr_ok"] for r in recs.values()) / n if n else np.nan
        out[v] = o
    small = [r for r in recs.values() if r["size_mv"] is not None and np.isfinite(r["size_mv"])
             and r["size_mv"] < SMALL_QRS_MV]
    out["small"] = {"records": len(small), "real": sum(a["real_new"] for r in small for a in r["labelled"]),
                    "false": {v: sum(sum(r[v][CHECK]["false"].values()) for r in small) for v in VERSIONS}}
    return out


def pooled_cinc(per: dict) -> dict:
    return {v: BC.pooled_cinc({k: r[v] for k, r in per.items() if k.startswith("cinc/")}) for v in VERSIONS}


def errors_of(per: dict, syn: dict) -> int:
    """Bar A: the beat model's errors on CinC, the synthetic cases and every record."""
    return (sum(k["errors"] for k in pooled_cinc(per).values())
            + sum(len(r.get("errors", [])) for v in VERSIONS for r in syn["cases"][v].values())
            + sum(len(r["errors"]) for k, r in per.items() if not k.startswith("cinc/")))


# ------------------------------------------------------------------ the verdict
def step(per: dict, syn: dict, b: str) -> tuple:
    """(lines, checks, missing sources, whether CinC has true alarms): bars B to H, b against now_p."""
    a = BASE
    lines, checks = [], []
    cinc = pooled_cinc(per)
    ca, cb = cinc[a], cinc[b]
    lines.append(f"B. CinC 2015, alarms experts labelled ({ca['records']} records), raised with the beat model check")
    have_cinc = False
    for kind in D.CINC_KINDS:
        ka, kb = ca[kind], cb[kind]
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
    gone = PE.lost_synthetic(syn, a, b)
    checks.append(not gone)
    lines.append(f"C. synthetic: {len(syn['cases'][a])} cases and {len(syn['event'])} streams, every right answer "
                 "kept, no stream without an event alerting more" + ("   ok" if not gone else "   LOST: "
                                                                     + "; ".join(gone)))
    hl, fails = PE.h_lines(syn, a, b)
    checks.append(not fails)
    lines += hl
    missing = []
    for tag, label in SOURCES:
        p = pooled(per, tag)
        if not p["records"]:
            missing.append(label)
            continue
        na, nb = p[a], p[b]
        lines.append(f"{label}: {p['records']} records, {p['hours']:.0f} h")
        gone = PE.lost(per, tag, a, b, "caught_real")
        checks.append(not gone)
        lines.append("  D. real labelled alerts matched (real_check; absence on the same gap): "
                     + ", ".join(f"{f} {na[CHECK]['caught_real'].get(f, 0)} -> {nb[CHECK]['caught_real'].get(f, 0)} "
                                 f"of {p['real'].get(f, 0)}" for f in FAMILIES)
                     + "   " + ("ok" if not gone else "REAL ALERTS LOST: " + ", ".join(gone)))
        for key, what in (("caught_real_loose", "on gaps overlapping at all"), ("caught", "every labelled alert")):
            fewer = PE.lost(per, tag, a, b, key)
            lines.append(f"     (reported) {what}: "
                         + ", ".join(f"{f} {na[CHECK][key].get(f, 0)} -> {nb[CHECK][key].get(f, 0)}" for f in FAMILIES)
                         + (f"; fewer in {', '.join(fewer)}" if fewer else ""))
        ok = nb["hr"] >= na["hr"] - PS.HR_MARGIN
        checks.append(ok)
        lines.append(f"  E. heart rate within EC13 {na['hr']:.4f} -> {nb['hr']:.4f}   " + ("ok" if ok else "LOWER"))
        ci = None
        if tag == "icentia_new":
            ci = BM.cut_interval(PE.cut_rows(per, tag, a, b))
            ok = nb[CHECK]["false_24h"] < na[CHECK]["false_24h"] and ci["low"] > 0
            word = "ok" if ok else ("NOT LOWER" if not nb[CHECK]["false_24h"] < na[CHECK]["false_24h"]
                                    else "THE INTERVAL REACHES ZERO")
            bar = "F"
        else:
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
        sm = p["small"]
        lines.append(f"     (reported) ours alone, no check: {na[OURS]['false_24h']:.2f} -> "
                     f"{nb[OURS]['false_24h']:.2f}; patch-on QRS under {SMALL_QRS_MV} mV: {sm['records']} records, "
                     f"{sm['real']} real alerts, false alerts {sm['false'][a]} -> {sm['false'][b]}"
                     + ("" if p["same_ref"] else "; THE LABELLED ALERTS DIFFER BETWEEN VERSIONS"))
    return lines, checks, missing, have_cinc


def reported(per: dict, syn: dict) -> list:
    """(reported) templates and P waves learnt; b187l and the records looked at already, every version."""
    lines = ["(reported) learnt at patch-on: QRS template, P wave"]
    for tag, label in SOURCES + (("cinc", "CinC 2015"),):
        rs = PE.records_of(per, tag)
        if rs:
            lines.append(f"  {label}: {sum(bool(r.get('template')) for r in rs.values())} and "
                         f"{sum(bool(r['p_wave']['found']) for r in rs.values())} of {len(rs)}")
    lines.append(f"  synthetic streams: {sum(syn['template'].values())} and "
                 f"{sum(p['found'] for p in syn['p_wave'].values())} of {len(syn['template'])}")
    w = per.get(f"cinc/{WATCH}")
    if w:
        lines.append(f"(reported) {WATCH}, {'true' if w[BASE]['true'] else 'false'} {w[BASE]['kind']}, template "
                     f"{'learnt' if w.get('template') else 'none'}: raised "
                     + ", ".join(f"{v} {w[v]['raised'][CHECK]}" for v in VERSIONS))
    for key, r in sorted(per.items()):
        if key.startswith("icentia_seen/"):
            got = "; ".join(f"{v} " + ", ".join(f"{f} {r[v][CHECK]['caught_real'].get(f, 0)}" for f in FAMILIES)
                            for v in VERSIONS)
            lines.append(f"(reported, looked at already) {key.split('/', 1)[1]}, template "
                         f"{'learnt' if r.get('template') else 'none'}: real labelled alerts matched {got}")
    return lines


def verdict(per: dict, syn: dict, judged: bool) -> tuple:
    """(lines, passed, chosen): passed {version: True, False, or None when not judged}; chosen, the version that
    goes on (the fewest false alerts per 24 h on the new Icentia11k patients among those that pass; ties, the first
    in STEPS), or None."""
    lines = reported(per, syn)
    errors = errors_of(per, syn)
    passed = {}
    for v, title, what in STEPS:
        sl, checks, missing, have_cinc = step(per, syn, v)
        checks.append(errors == 0)
        lines.append(f"{title}: {BASE} -> {v}")
        lines += ["  " + ln for ln in sl]
        lines.append(f"  A. errors (beat model, records): {errors}")
        if not judged or missing or not have_cinc:
            why = ("a quick look" if not judged else "missing: " + ", ".join(missing) if missing
                   else "no CinC true alarms")
            lines.append(f"  -> not judged ({why})")
            passed[v] = None
        else:
            passed[v] = bool(all(checks))
            lines.append("  -> " + ("PASS" if passed[v] else "FAIL"))
    ok = [v for v in passed if passed[v]]
    chosen = None
    if ok:
        ic = pooled(per, "icentia_new")
        chosen = min(ok, key=lambda v: ic[v][CHECK]["false_24h"])
        what = dict((v, w) for v, _, w in STEPS)[chosen]
        lines.append(f"-> {chosen} goes on: {what} (of those that pass, the fewest false alerts on the new patients)")
    elif all(p is False for p in passed.values()):
        lines.append("-> none passes: everything stays as it is")
    else:
        lines.append("-> not judged")
    return lines, passed, chosen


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
        print(f"no {e}: the selections of the four earlier runs say which patients are not new. Run them first:\n"
              "  caffeinate -i python experiments/beat_check_more.py --download-only\n"
              "  caffeinate -i python experiments/memory_trust_eval.py --download-only\n"
              "  caffeinate -i python experiments/memory_carry_eval.py --download-only\n"
              "  caffeinate -i python experiments/p_wave_eval.py --download-only")
        return 1
    except BM.Transient as e:
        print(f"PhysioNet could not be reached ({e}). What was fetched is kept; run the same command again.")
        return 1
    size = sum(f.stat().st_size for p in sel["accepted"]
               for f in (a.extra / "icentia11k" / BM.rel(p)).parent.glob(f"{p}_s00.*"))
    print(f"  new Icentia11k patients: {len(sel['accepted'])} of {n_ic} ({size / 1e6:.0f} MB in {a.extra}), after "
          f"the {sel['left_out']} the four earlier runs took or skipped; by split {sel['split']}; skipped "
          f"{dict(Counter(sel['skipped'].values()))}", flush=True)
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
    seen_recs = [p for p in SEEN if (a.extra / "icentia11k" / BM.rel(p)).parent.exists()]
    if a.workers > 1:
        os.environ.setdefault("OMP_NUM_THREADS", "1")
    judged = a.icentia is None and a.edb == -1 and a.fantasia == -1
    print(f"  CinC 2015 {len(cinc)}; looked at already, reported: {seen_recs or 'none on disk'}; {a.workers} workers",
          flush=True)

    syn = synthetic(BC.segmenter(a.beat_ckpt))
    per, notes = {}, []
    run_jobs("cinc_job", [(str(p), a.gate_ckpt, a.beat_ckpt) for p in cinc], a.workers, per, notes, t0)
    jobs = ([("icentia_new", "icentia11k", f"{p}_s00", a.extra, a.gate_ckpt, a.beat_ckpt) for p in sel["accepted"]]
            + [("edb", "edb", n, a.raw, a.gate_ckpt, a.beat_ckpt) for n in src["edb"]]
            + [("fantasia", "fantasia", n, a.raw, a.gate_ckpt, a.beat_ckpt) for n in src["fantasia"]]
            + [("icentia_seen", "icentia11k", f"{p}_s00", a.extra, a.gate_ckpt, a.beat_ckpt) for p in seen_recs])
    run_jobs("record_job", jobs, a.workers, per, notes, t0)
    lines, passed, chosen = verdict(per, syn, judged)
    print("\nTWO FIXES FOR THE MEMORY THAT GOES ON: THE QRS SHAPE (A) AND THE BEAT BEFORE THE GAP (B)\n"
          + "\n".join(lines))
    if notes:
        print("  records not run: " + "; ".join(notes))
    a.out.mkdir(parents=True, exist_ok=True)
    pools = {tag: pooled(per, tag) for tag, _ in SOURCES}
    (a.out / OUT_FILE).write_text(json.dumps(
        {"lines": lines, "passed": passed, "chosen": chosen, "judged": judged, "beat_ckpt": str(a.beat_ckpt),
         "beat_caches_here": cache_files, "icentia_new": sel["accepted"], "icentia_split": sel["split"],
         "icentia_skipped": sel["skipped"],
         "edb": src["edb"], "fantasia": src["fantasia"], "seen": seen_recs, "pooled": pools,
         "cinc": pooled_cinc(per), "synthetic": syn, "records": per, "notes": notes}, indent=1, default=float))
    print(f"\n{time.time() - t0:.0f} s; results in {a.out / OUT_FILE}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
