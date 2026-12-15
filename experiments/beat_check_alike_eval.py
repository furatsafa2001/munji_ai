"""The beat model check with a guard on pauses: a pause is withheld only on beats alike the patient's own, and the
clean built pauses measured as the check measures a beat (15 December 2026).

    caffeinate -i python experiments/beat_check_alike_eval.py                                  # the run, judged
    python experiments/beat_check_alike_eval.py --icentia 5 --edb 2 --fantasia 2 --ltstdb 2   # a quick look, not judged

Why. beat_check_v3_eval.py (15 December 2026) failed D and I: with the check the app sent no alert on 7 of the 558
clean built pauses of the new Icentia11k patients, and it lost a REAL bradycardia (p02915_s00 at 72.5 s) and an UNSURE
absence (p04555_s00 at 580.0 s). beat_check_v3_why.py found why: inside each, the beat model counted something that is
no beat. Of the 18 clean built pauses weaker with the check (EDB 11, Icentia11k 7), by eye 11 were the build's own
leftovers, 3 the P waves a block keeps going and 4 noise or spikes the recording itself has; none of the 96 beats that
withheld a built pause, clean or not, was alike the patient's beat by judge_local's search, and the shape of a wave
(its width, its slope per mV) did not tell the P waves from the beats. Devices keep such waves from deciding by the
patient's own beat: Medtronic compares suspected oversensed events with the R-wave template (US 10,328,274), Philips'
ST/AR turns down a candidate alike the P waves it learnt (both as rules/p_wave.py cites them). The team chose (15
December 2026) to measure the clean pauses as the check measures a beat, and to test this guard.

The guard (ALIKE; here only, nothing in the app changes). The check as it is (beat_check_eval.checked: a brady finding
held when the beat model's beats in the window give none, a pause when they give no absence), but before a pause is
held, each beat model beat inside one of the detector's quiet gaps (rate_engine.long_gaps; more than
qrs_detect.LOCATE_MS from its ends) counts only when the app's own gap search kept a beat within LOCATE_MS of it
(gap_search.search on the window for the pause alone, its intervals: the patient's beat learnt from the detector's
beats next to the gap that are alike the patch-on template, local_templates; every beat alike it inside the gap,
found; turned down under the EC13 floor and as the patch-on or the local P wave). The other beats are taken away and
the check's rule runs again: the pause is held only if what is left still gives no absence. UNSURE in any form keeps
the pause: no patch-on template, no beat learnt next to a gap, an error. Brady and every other finding as the check.
No number is new: the gap search's, the check's and the detector's.

The clean measure, changed after beat_check_v3_eval.py's run for the reason above. A built pause was clean when the
leftover of every beat taken out, peak to valley over +-config.QRS_AMP_HALF_MS at its labelled R, was under the EC13
floor (pause_leftovers.pause_left); the check reads a beat where the beat model put it, its R anywhere within
LOCATE_MS (beat_check.place_and_floor), and 11 of those 18 had a leftover of 0.15 to 0.21 mV there. Now
(left_as_check): the largest peak to valley over +-QRS_AMP_HALF_MS at every place within LOCATE_MS of the labelled R,
each window kept inside the part the build subtracted (real_check_eval.PRE_ASYS or PRE_BLOCK before R, POST after),
so the P waves a block keeps are not read as leftovers; clean when every one is under the floor. Bar I is judged on
it, the old measure reported beside it.

What is compared, in one run: the app today (now_p, as beat_check_v3_eval.py runs it) without the check (OURS), with
it (CHECK) and with it and the guard (ALIKE), all from the same rate reports; the beat model the exported checkpoint
(refused otherwise, as the gate).

The data (fixed before running), no test split: beat_check_v3_eval.py's, so the two runs compare.
    Icentia11k, new patients: gap_search_eval.py's 300 (its selection file, on disk).
    EDB and Fantasia: every train and val record (beat_check_more.records).
    LTSTDB: every train and val record with a lead near CM5 (ltstdb_eval.plan), on that lead.
    CinC 2015: the training alarms experts labelled.
    Synthetic: beat_check_eval.synthetic, the beat model on every window.
    Built true pauses: 8 in every record of the four sources (gap_search_eval.PAUSES_PER_RECORD; --pauses), built as
        beat_check_v3_eval.py builds them.
Real labelled alerts and their matching: as beat_check_v3_eval.py.

Pass (fixed before running), the check with the guard against no check:
    A. no error: the beat model, every record, every built pause, every synthetic case; no record failed;
    B. CinC 2015, each alarm type: every true alarm raised without the check is raised with the guard, and no false
       one is raised with the guard alone;
    C. synthetic: every right answer without the check kept with the guard;
    D. no REAL labelled absence alert caught without the check is missed with the guard: new Icentia11k patients,
       EDB, Fantasia, LTSTDB (the guard is for pauses: the bradycardias are reported, with the check and the guard);
    I. built true pauses of the new patients, clean by the measure above: on every one the app alerts on without the
       check, it alerts with the guard too, as strong. Judged when the app sends a pause alert (not an asystole)
       without the check on gap_search_eval.MIN_PAUSE_ALERTED (200) of them or more; with fewer, more pauses a record
       (--pauses) and run again.
    Judged only on every record of the four sources and with CinC true alarms. Passes: the guard brings back what the
    check withheld and loses nothing; what it costs is reported and the team decides. Fails: what was lost is listed,
    and the team decides. The app stays as it is either way.
Reported, not judged: false alerts per 24 h each way, each source, by family and at a patch-on QRS under
config.SMALL_QRS_MV; what the guard gives back of the check's cut (ALIKE minus CHECK per 24 h with its 95% interval,
patients resampled: beat_check_more.cut_interval); the bradycardias and the UNSURE absences each way; the built pauses
of every source by both measures each way; heart rate within EC13; whether OURS and CHECK match beat_check_v3_eval.py's
run, record by record (the same code and data, so they should).

Expected answer (written 15 December 2026, before any run; ours):
  E1. fewer built pauses are clean by the new measure than by the old; of those, the check alone withholds none the
      build left, only the recording's own on the new patients (at most 5: p03096_s00, p04128_s00, p06644_s00,
      p07347_s00, p08971_s00);
  E2. A, B, C, D and I pass with the guard;
  E3. the guard gives back fewer than half of the check's cut in false absence alerts on the new Icentia11k patients
      (50.70 -> 37.18 per 24 h in beat_check_v3_eval.py: fewer than 6.76 back);
  E4. p02915_s00's bradycardia stays withheld (the guard is for pauses); p04555_s00's UNSURE absence comes back;
  E5. OURS and CHECK match beat_check_v3_eval.py's run on every record.

Known limits: the gap search finds no beat under half the size of the beats next to the gap (gap_search.py), so a
pause the beat model rightly broke with a small beat is sent (a false pause back, counted in the cost); the clean
measure reads the subtracted part by the labelled R, while the build aligns each subtraction on the shape match
(within beat_match's lag, 40 ms), so the end of a P wave can fall in it; the synthetic cases run with no template
(beat_check_eval.synthetic), so the guard keeps every pause there. The guard is for pauses: a bradycardia the beat
model breaks with P waves is held by the check and the guard alike (seen while building this, on a made-up 2:1 block
with a stand-in beat model that counts every sharp wave; not measured on real data, and the heart-block streams of
p_wave_eval run no check).

Result (15 December 2026, Safa's Mac, 25,984 s, every record of the four sources and CinC): PASS. A, B, C, D and I
pass with the guard. I by both measures: of the new patients' clean built pauses, 519 by the new measure (the check
alone weaker on 2, the guard on 0; 293 pause alerts without the check, 200 needed) and 558 by the old (the check
alone weaker on 7, the guard on 0); not clean, the check weaker on 320, 192, 68 and 95 (the new patients, EDB,
Fantasia, LTSTDB), the guard on none. CinC as before: true 6, 28 and 86 raised all three ways; false bradycardia 6 ->
5 -> 5. The bradycardia p02915_s00 at 72.5 s stays lost with the check and with the guard (14 of 15).
False alerts per 24 h, no check -> the check -> the guard: the new patients 105.13 -> 66.33 -> 76.54 (absence 50.70 ->
37.18 -> 47.39; bradycardia 52.18 -> 26.90 -> 26.90); EDB 4.95 -> 3.25 -> 4.80; Fantasia 0.38 -> 0.00 -> 0.00; LTSTDB
20.63 -> 2.07 -> 5.43 (absence 6.16 -> 1.76 -> 5.11). The guard gives back 10.21 of the check's cut on the new patients
(95% interval 6.33 to 14.82, 49 of 300 records), 1.55 on EDB, 3.36 on LTSTDB (0.44 to 8.51, 5 of 40). At a patch-on
QRS under 0.5 mV: the new patients 337.08 -> 237.96 -> 278.00 (67 records), LTSTDB 181.35 -> 23.10 -> 61.37 (3).
Expected answer: E1 in part (fewer clean by the new measure: 519 against 558, EDB 22 against 43, the rest the same;
but of those the check alone still holds p03196_s00, a build leftover by eye in beat_check_v3_why.py, beside
p03096_s00, the recording's own; and four of the five listed, p04128_s00, p06644_s00, p07347_s00 and p08971_s00, are
no longer clean by the new measure, since the check holds them as before, E5); E2 as expected; E3 NOT as expected
(10.21 back, three quarters of the check's 13.52, not under 6.76); E4 as expected (p04555_s00's UNSURE absence comes
back); E5 as expected (450 of 450 records). Reading (ours, from the printed rates): the guard loses nothing, and for
pauses it gives back about three quarters of what the check saved (75.5% on the new patients, 76.1% on LTSTDB, all
on EDB). The check turned off for pauses alone would give 79.85, 4.79, 0.00 and 6.47 per 24 h on the four sources:
the guard is 3.31 and 1.04 lower on the new patients and LTSTDB, the same on EDB, and needs the gap search in the
app. The team decides.

Reads the records beat_check_v3_eval.py read, and its results when there (--v3); writes
checkpoints/beat_check_alike/beat_check_alike_eval.json (--out). About 6 to 7 hours on four workers (an estimate:
beat_check_v3_eval.py took 6.2 h); a stopped run goes on from where it stopped (each job kept as it ends).
"""

from __future__ import annotations

import argparse
import copy
import dataclasses
import json
import os
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import beat_check_eval as BC  # noqa: E402
import beat_check_more as BM  # noqa: E402
import beat_check_v3_eval as V  # noqa: E402
import carry_fix_eval as CF  # noqa: E402
import carry_recheck_eval as G  # noqa: E402
import detector_compare as D  # noqa: E402
import gap_search_eval as GSE  # noqa: E402
import ltstdb_eval as LE  # noqa: E402  (registers LTSTDB in this process and in each worker)
import must_count_eval as MC  # noqa: E402
import pause_leftovers as PL  # noqa: E402
import real_check as RC  # noqa: E402
import real_check_eval as RCE  # noqa: E402

from munji_ai import config as C  # noqa: E402
from munji_ai.rules import gap_search as GS  # noqa: E402
from munji_ai.rules import qrs_detect as Q  # noqa: E402

FS = C.TARGET_FS
OURS, CHECK = BC.OURS, BC.CHECK
ALIKE = "beat_check_alike"
ENGINES = (OURS, CHECK, ALIKE)
WAY = {OURS: "no check", CHECK: "the check", ALIKE: "the check with the guard"}
BASE = V.BASE                                              # now_p
SOURCES = V.SOURCES                                        # the new patients, EDB, Fantasia, LTSTDB
JUDGED_TAG = V.JUDGED_TAG                                  # icentia_new: bar I's built pauses
FAMILIES = V.FAMILIES
RANK = V.RANK
LOC = int(Q.LOCATE_MS / 1000.0 * FS)                       # the check's R: within this of the beat model's
HALF = int(C.QRS_AMP_HALF_MS / 1000.0 * FS)                # the EC13 floor's measure: peak to valley over +-this
OUT = Path("checkpoints/beat_check_alike")
OUT_FILE = "beat_check_alike_eval.json"
V3_FILE = V.OUT / V.OUT_FILE                               # beat_check_v3_eval.py's results
SYNTHETIC_FILE = MC.SYNTHETIC_FILE
SIGNATURE_FILE = MC.SIGNATURE_FILE


# ------------------------------------------------------------------ the guard
def alike_found(x: np.ndarray, rep, pw, tpl):
    """The detector's quiet gaps in the window, each with the beats the app's gap search kept inside it
    (gap_search.Interval, pause ones: found, e["kept"]), from gap_search.search on a copy of the report with its pause
    alone; None when it cannot say (no pause, no template, a reason in its why, no quiet gap, a gap where no beat could
    be learnt): UNSURE."""
    pause = next((f for f in rep.findings if f.kind == "pause"), None)
    if pause is None or tpl is None:
        return None
    tmp = copy.copy(rep)
    tmp.findings, tmp.gap_search = [pause], None
    GS.search(np.asarray(x, float), FS, tmp, tpl, pw)
    gs = tmp.gap_search
    if gs is None or gs.why:
        return None
    ivs = [iv for iv in gs.intervals if iv.pause]
    if not ivs or any(iv.unsure for iv in ivs):
        return None
    return ivs


def unalike_dropped(bm, ivs) -> np.ndarray:
    """The beat model's beats, those inside a quiet gap (more than LOC from its ends) with no beat the search kept
    within LOC of them taken away."""
    bm = np.sort(np.asarray(bm, np.int64))
    drop = np.zeros(len(bm), bool)
    for iv in ivs:
        kept = np.array([e["at"] for e in iv.found if e["kept"]], np.int64)
        inside = (bm > iv.start + LOC) & (bm < iv.end - LOC)
        near = (np.min(np.abs(bm[:, None] - kept[None, :]), axis=1) <= LOC) if kept.size and bm.size \
            else np.zeros(len(bm), bool)
        drop |= inside & ~near
    return bm[~drop]


def alike_checked(x: np.ndarray, rep, bm, pw, tpl):
    """The report with the check and the guard (docstring): beat_check_eval.checked's rule, but a pause is held only
    when the beat model's beats, those the gap search did not find alike taken away, still give no absence; UNSURE
    keeps it."""
    from munji_ai.eval.eval_rules_holter import reference_report

    bm = np.sort(np.asarray(bm, np.int64))
    have = {f.family for f in reference_report(bm, 0, len(x)).findings}
    keep, ivs = [], False                                   # ivs: False until the search has run
    for f in rep.findings:
        if f.family == "brady" and "brady" not in have:
            continue
        if f.kind == "pause" and "absence" not in have:
            if ivs is False:
                ivs = alike_found(x, rep, pw, tpl)
            if ivs is not None:
                again = reference_report(unalike_dropped(bm, ivs), 0, len(x))
                if "absence" not in {g.family for g in again.findings}:
                    continue
        keep.append(f)
    return dataclasses.replace(rep, findings=keep)


def with_alike(reps: dict, x, bm, whole: bool, pw, tpl) -> dict:
    """A window's reports (carry_fix_eval.reports or beat_check_eval.reports) with the guard's beside them; a window
    the beat model did not cover whole keeps every finding, as the check."""
    out = dict(reps)
    out[ALIKE] = alike_checked(x, reps[OURS], bm, pw, tpl) if whole else reps[OURS]
    return out


@contextmanager
def alike_on():
    """The guard as a third candidate where the other evaluations make their candidates (carry_fix_eval.reports for
    CinC, beat_check_eval.reports for the synthetic cases, beat_check_eval.CANDS); all put back. The records and built
    pauses need none: version_run adds it."""
    keep = (BC.CANDS, CF.reports, BC.reports)
    cf, bc = keep[1], keep[2]

    def cf_reports(x, bm, whole, carry, step, pw, tpl):
        reps, handed = cf(x, bm, whole, carry, step, pw, tpl)
        return with_alike(reps, x, bm, whole, pw, tpl), handed

    def bc_reports(x, bm, whole):
        return with_alike(bc(x, bm, whole), x, bm, whole, None, None)

    BC.CANDS, CF.reports, BC.reports = keep[0] + (ALIKE,), cf_reports, bc_reports
    try:
        yield
    finally:
        BC.CANDS, CF.reports, BC.reports = keep


# ------------------------------------------------------------------ the clean measure
def left_as_check(y: np.ndarray, at: int, kind: str) -> float:
    """What the build left of a beat taken out (its labelled R at sample at of y), read as the check would read a beat
    there: rate_engine.qrs_amplitudes_mv's peak to valley over +-HALF at every place within LOC of at, the largest;
    each window kept inside the part the build subtracted (docstring)."""
    pre = int(round((RCE.PRE_ASYS if kind == "asystole" else RCE.PRE_BLOCK) * FS))
    lo, hi = max(0, int(at) - pre), min(len(y), int(at) + int(round(RCE.POST * FS)) + 1)
    best = 0.0
    for p in range(int(at) - LOC, int(at) + LOC + 1):
        a, b = max(p - HALF, lo), min(p + HALF + 1, hi)
        if b > a:
            best = max(best, float(np.ptp(y[a:b])))
    return best


# ------------------------------------------------------------------ one version run, three candidates
def version_run(sig, beats, skip, p5, bm, covered, pw, tpl) -> dict:
    """carry_recheck_eval.version_run with the guard's candidate too (ENGINES), each through its own decision layer;
    run inside beat_check_v3_eval.now_p. Without its looks (not read here)."""
    from munji_ai.decision.decision_layer import DecisionConfig, DecisionLayer
    from munji_ai.eval.eval_rules_holter import FAMILY_OF, reference_report
    from munji_ai.rules import rate_engine as R

    import gate_rule_eval as GR
    import memory_carry_eval as E

    win, step = int(C.RULES_WINDOW_SEC * FS), int(C.RULES_STRIDE_SEC * FS)
    glo, ghi = R.guard_span(win, step, FS)
    cum = np.concatenate([[0], np.cumsum(skip)])
    cov = np.concatenate([[0], np.cumsum(~np.asarray(covered, bool))])
    bm = np.sort(np.asarray(bm, np.int64))
    dl_ref, dls = DecisionLayer(DecisionConfig(rate_vote=None)), {c: DecisionLayer() for c in ENGINES}
    eng, ref = {c: [] for c in ENGINES}, []
    used = hr_ok = hr_n = 0
    carry = [] if Q.MEMORY_CARRY else None
    guard = R.template_guard(tpl, FS)
    last_gap = {c: None for c in ENGINES}                  # each candidate's latest quiet gap (samples of sig)
    for s in range(0, len(sig) - win + 1, step):
        t = (s + win) / FS
        if cum[s + win] - cum[s]:
            dl_ref.on_rate(t, R.RateReport(), usable=True, lead_off=False, complete=False)
            for c in ENGINES:
                eng[c] += [(t, FAMILY_OF[a.kind], last_gap[c])
                           for a in dls[c].on_rate(t, R.RateReport(), usable=True, lead_off=False, complete=False)
                           if a.severity != "info"]
            if carry is not None:
                carry = Q.carry_on(carry, step, FS)
            if guard is not None:
                guard.new_stream()
            continue
        used += 1
        on = R.template_stands(guard)
        ok = GR.usable(p5, s, win)["mean"] if p5 is not None else True
        r = reference_report(beats, s, s + win)
        gap = E.labelled_gap(beats, s, s + win)
        ref += [(t, FAMILY_OF[a.kind], gap) for a in dl_ref.on_rate(t, r, usable=True, lead_off=False)
                if a.severity != "info"]
        whole = cov[s + win] - cov[s] == 0
        inside = bm[np.searchsorted(bm, s):np.searchsorted(bm, s + win)] - s
        x = sig[s:s + win]
        reps, handed = CF.reports(x, inside, whole, carry if on else None, step, pw, tpl if on else None)
        if ALIKE not in reps:                                # outside alike_on
            reps = with_alike(reps, x, inside, whole, pw, tpl if on else None)
        if carry is not None:
            carry = handed if on else []
        if guard is not None:
            guard.feed(x, reps[OURS].peaks, s, glo, ghi)
        e = reps[OURS]
        if np.isfinite(e.bpm) and np.isfinite(r.bpm):
            hr_n += 1
            hr_ok += int(abs(e.bpm - r.bpm) <= max(0.10 * r.bpm, 5.0))
        for c in ENGINES:
            g = (s + reps[c].gap_at[0], s + reps[c].gap_at[1]) if reps[c].gap_at else None
            last_gap[c] = g or last_gap[c]
            eng[c] += [(t, FAMILY_OF[a.kind], g) for a in dls[c].on_rate(t, reps[c], usable=ok, lead_off=False)
                       if a.severity != "info"]
    return {"ref": ref, "eng": eng, "used": used, "hr_ok": hr_ok, "hr_n": hr_n}


# ------------------------------------------------------------------ one record
def pause_windows(beats, skip, n: int, per_record: int) -> list:
    """carry_recheck_eval.pause_windows with per_record a record."""
    keep = G.PAUSES_PER_RECORD
    G.PAUSES_PER_RECORD = int(per_record)
    try:
        return G.pause_windows(beats, skip, n)
    finally:
        G.PAUSES_PER_RECORD = keep


def pause_case(name: str, sig, beats, skip, valid, c: int, kind: str, gap_sec: float, size, pw, tpl, gate_ckpt,
               model) -> dict:
    """beat_check_v3_eval.pause_case with the three candidates, and both clean measures: clean (left_as_check) and
    clean_old (pause_leftovers.pause_left)."""
    win = int(C.RULES_WINDOW_SEC * FS)
    s = c - win // 2
    row = {"centre": int(c), "start": int(s), "kind": kind, "gap_sec": gap_sec, "built": False}
    y, kept, gap = G.build_pause(sig, beats, c, kind, gap_sec)
    if y is None:
        row["why_not"] = kept
        return row
    s0, s1 = s - int(G.HISTORY_SEC * FS), s + win + int(G.AFTER_SEC * FS)
    ys = y[s0:s1]
    lab = kept[(kept >= s0) & (kept < s1)] - s0
    p5 = BC.RG.gate_blocks(gate_ckpt, ys)
    bm, covered, errors = BC.beat_model_beats(ys, p5, np.asarray(valid[s0:s1], bool), model)
    g = (gap[0] - s0, gap[1] - s0)
    with V.now_p():
        rr = version_run(ys, lab, np.asarray(skip[s0:s1], bool), p5, bm, covered, pw, tpl)
    ann = kept[(kept >= s) & (kept < s + win)] - s
    verdict, why, _ = RC.judge_local("absence", y[s:s + win], ann, size, {"sig": y, "beats": kept, "start": s})
    got = {}
    for e in ENGINES:
        h = G.on_gap(rr["eng"][e], g)
        got[e] = {"kind": h["kind"], "t": None if h["t"] is None else h["t"] + s0 / FS}
    row.update(built=True, gap=[int(gap[0]), int(gap[1])], gap_len_sec=(gap[1] - gap[0]) / FS, errors=errors,
               local={"verdict": verdict, "why": why}, labels=G.on_gap(rr["ref"], g)["kind"], engines=got,
               versions={BASE: {"kind": got[CHECK]["kind"]}})
    lf = PL.pause_left(name, row, sig, beats)
    if not lf["built_again"]:
        raise RuntimeError(f"leftovers not measured: {lf['why']}")
    taken = np.sort(np.asarray(beats, np.int64))
    taken = taken[(taken > gap[0]) & (taken < gap[1])]
    left = [left_as_check(y, int(t), kind) for t in taken]
    row.update(clean_old=bool(lf["clean"]), left_max_mv_old=lf["left_max_mv"], n_taken=lf["n_taken"],
               noise_mv=lf["noise_mv"], left_max_mv=max(left) if left else None,
               clean=bool(left) and max(left) < C.QRS_MIN_AMP_MV)
    return row


def record_job(args: tuple) -> tuple:
    """beat_check_v3_eval.record_job with the three candidates and per_record built pauses."""
    tag, ds, name, raw, gate_ckpt, beat_ckpt, turn, build, per_record = args
    try:
        from munji_ai.data import template_pairs as TP
        from munji_ai.eval import eval_rules_holter as H

        sig, beats, skip = BC.W.load(name, raw, ds)
        beats = np.sort(np.asarray(beats, np.int64))
        valid = ~H.missing_mask(ds, name, raw, len(sig))
        tpl, wide, pw = CF.learnt(sig, TP.TEMPLATE_SEARCH_SEC)
        size = TP.patient_qrs_mv(wide, FS)
        p5 = BC.RG.gate_blocks(gate_ckpt, sig)
        model = BC.segmenter(beat_ckpt)
        bm, covered, errors = BC.beat_model_beats(sig, p5, valid, model)
        with V.now_p():
            rr = version_run(sig, beats, skip, p5, bm, covered, pw, tpl)
        ref = rr["ref"]
        labelled = V.labelled_of(sig, beats, ref, size)
        out = {"hours": rr["used"] * C.RULES_STRIDE_SEC / 3600.0, "size_mv": size, "template": tpl is not None,
               "errors": errors, "labelled": labelled, "hr_ok": rr["hr_ok"], "hr_n": rr["hr_n"], "pauses": []}
        for e in ENGINES:
            out[e] = G.matches_local(labelled, rr["eng"][e], ref)
        if build:
            for k, (c, rr_sec) in enumerate(pause_windows(beats, skip, len(sig), per_record)):
                kind, gap_sec = G.CASES[(k + turn) % len(G.CASES)]
                try:
                    row = pause_case(name, sig, beats, skip, valid, c, kind, gap_sec, size, pw, tpl, gate_ckpt, model)
                except Exception as err:                     # one pause: named, counted by bar A
                    row = {"centre": int(c), "kind": kind, "gap_sec": gap_sec, "built": False,
                           "why_not": f"error: {type(err).__name__}: {err}"}
                row["rr_sec"] = rr_sec
                out["pauses"].append(row)
        return tag, name, out, ""
    except Exception as e:                                   # report, do not stop the run
        return tag, name, None, f"{type(e).__name__}: {e}"


def cinc_job(args: tuple) -> tuple:
    """beat_check_v3_eval.cinc_job with the guard's candidate (raised[ALIKE])."""
    with alike_on():
        return V.cinc_job(args)


def synthetic(model) -> dict:
    """beat_check_v3_eval.synthetic with the guard's candidate."""
    with alike_on():
        return V.synthetic(model)


# ------------------------------------------------------------------ the jobs, kept as they end
def code_files() -> list:
    """beat_check_v3_eval.code_files from this file: every file of munji_ai and every experiment imported here."""
    import ast

    root = Path(__file__).resolve().parents[1]
    exp = root / "experiments"
    todo, seen = [Path(__file__).resolve()], set()
    while todo:
        f = todo.pop()
        if f in seen:
            continue
        seen.add(f)
        for node in ast.walk(ast.parse(f.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                names = [n.name for n in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
                names = [node.module]
            else:
                continue
            for n in names:
                g = exp / (n.split(".")[0] + ".py")
                if g.exists():
                    todo.append(g.resolve())
    return sorted(set((root / "munji_ai").rglob("*.py")) | seen)


def signature(gate_ckpt: Path, beat_ckpt: Path, per_record: int) -> dict:
    return {"what": "now_p: no check, the check, the check with the guard", "pauses_per_record": int(per_record),
            "code": MC.digest(code_files()), "gate_ckpt": MC.digest([gate_ckpt]), "beat_ckpt": MC.digest([beat_ckpt])}


def run_jobs(fn_name: str, jobs: list, workers: int, per: dict, notes: list, t0: float, folder=None) -> None:
    """beat_check_v3_eval.run_jobs with this file's jobs."""
    import beat_check_alike_eval as M                       # by module name, so spawned workers find it

    fn = getattr(M, fn_name)
    todo = [j for j in jobs if MC.key_of(fn_name, j) not in per]
    if len(todo) < len(jobs):
        print(f"  {len(jobs) - len(todo)} of these {len(jobs)} kept from before: not run again", flush=True)
    if not todo:
        return
    if workers <= 1:
        results = ((j, fn(j)) for j in todo)
    else:
        import multiprocessing
        from concurrent.futures import ProcessPoolExecutor, as_completed

        ex = ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"))
        futs = {ex.submit(fn, j): j for j in todo}
        results = ((futs[f], f.result()) for f in as_completed(futs))
    for i, (job, (tag, name, r, note)) in enumerate(results):
        if r is None:
            notes.append((f"{tag}/{name}", note))
        else:
            per[f"{tag}/{name}"] = r
            if folder is not None:
                MC.keep(folder, f"{tag}/{name}", job, r)
        print(f"  {i + 1}/{len(todo)}  {tag}/{name}  {time.time() - t0:.0f} s" + (f"  ({note})" if note else ""),
              flush=True)
    if workers > 1:
        ex.shutdown()


# ------------------------------------------------------------------ the bars
def lost_labelled(recs: dict, cand: str, families=None) -> tuple:
    """beat_check_v3_eval.lost_labelled for one candidate: (REAL labelled alerts caught without the check and missed
    by cand, the same for the UNSURE ones, {family: [REAL, caught without, caught by cand]}); families: only these."""
    fams = tuple(families or FAMILIES)
    real, unsure, counts = [], [], {f: [0, 0, 0] for f in fams}
    for k, r in recs.items():
        for a, o, c in zip(r["labelled"], r[OURS]["hits"], r[cand]["hits"]):
            if a["family"] not in counts:
                continue
            if a["real_new"]:
                counts[a["family"]][0] += 1
                counts[a["family"]][1] += bool(o)
                counts[a["family"]][2] += bool(c)
            if o and not c:
                where = f"{k} {a['family']} at {a['t']:.1f} s"
                if a["real_new"]:
                    real.append(where)
                elif a.get("unsure"):
                    unsure.append(where)
    return real, unsure, counts


def weaker(rows: list, cand: str) -> list:
    """Built pauses the app alerts on without the check where cand's alert is weaker or none."""
    return [p for p in rows if p["engines"][OURS]["kind"] is not None
            and RANK[p["engines"][cand]["kind"]] < RANK[p["engines"][OURS]["kind"]]]


def built_rows(recs: dict, clean_key: str | None, clean: bool = True) -> list:
    """The built pauses of these records; clean_key "clean" or "clean_old" keeps those clean (or not) by it, None
    every one."""
    return [dict(p, record=k) for k, r in recs.items() for p in r.get("pauses", [])
            if p.get("built") and (clean_key is None or bool(p.get(clean_key)) == clean)]


def pooled_cinc(per: dict) -> dict:
    """beat_check_eval.pooled_cinc with the guard's candidate."""
    with alike_on():
        return BC.pooled_cinc({k: r for k, r in per.items() if k.startswith("cinc/")})


def named(rows: list, cand: str, n: int = 10) -> str:
    return "; ".join(f"{p['record']} at {p['centre'] / FS:.0f} s ({p['engines'][OURS]['kind']} -> "
                     f"{p['engines'][cand]['kind']})" for p in rows[:n]) + (" ..." if len(rows) > n else "")


def judge(per: dict, syn: dict, notes: list, judged: bool) -> tuple:
    """(lines, passed or None when not judged, bars): the bars on the guard (ALIKE) against no check, the check (CHECK)
    reported beside it."""
    lines, bars = [], {}
    errs = V.errors_of(per, syn, notes)
    bars["A"] = not errs
    lines.append("A. no error: " + ("ok" if not errs else f"{len(errs)}: " + "; ".join(errs[:10])))

    cinc = pooled_cinc(per)
    lines.append(f"B. CinC 2015, alarms experts labelled ({cinc['records']} records), raised: no check -> the check -> "
                 "the guard")
    ok_b, have_cinc = True, False
    for kind in D.CINC_KINDS:
        kc = cinc[kind]
        if not (kc["true"] or kc["false"]):
            continue
        have_cinc = have_cinc or kc["true"] > 0
        lost = kc[ALIKE]["lost_true"]
        more_false = kc[ALIKE]["on_false"] > kc[OURS]["on_false"]
        ok = not lost and not more_false
        ok_b = ok_b and ok
        lines.append(f"  {kind:<12s} true {kc[OURS]['on_true']} -> {kc[CHECK]['on_true']} -> {kc[ALIKE]['on_true']} "
                     f"of {kc['true']}   false {kc[OURS]['on_false']} -> {kc[CHECK]['on_false']} -> "
                     f"{kc[ALIKE]['on_false']} of {kc['false']}   "
                     + ("ok" if ok else "LOST: " + ", ".join(lost) + ("; MORE FALSE" if more_false else "")))
    if not have_cinc:
        lines.append("  no CinC 2015 true alarms: not judged")
    bars["B"] = ok_b

    gone = BC.lost_synthetic(syn, ALIKE)
    bars["C"] = not gone
    lines.append(f"C. synthetic: {len(syn)} cases, every right answer without the check kept with the guard   "
                 + ("ok" if not gone else "LOST: " + ", ".join(gone))
                 + f"   (the check alone lost {len(BC.lost_synthetic(syn, CHECK))})")

    ok_d, missing = True, []
    for tag, label in SOURCES:
        recs = V.records_of(per, tag)
        if not recs:
            missing.append(label)
            continue
        hours = sum(r["hours"] for r in recs.values())
        lines.append(f"{label}: {len(recs)} records, {hours:.0f} h")
        real, unsure, counts = lost_labelled(recs, ALIKE, ("absence",))
        ok_d = ok_d and not real
        n = counts["absence"]
        lines.append(f"  D. REAL labelled absences matched, no check -> the guard: {n[1]} -> {n[2]} of {n[0]}   "
                     + ("ok" if not real else "REAL ALERTS LOST: " + "; ".join(real)))
        for cand in (CHECK, ALIKE):
            r_all, u_all, c_all = lost_labelled(recs, cand)
            lines.append(f"     (reported) {WAY[cand]}: REAL matched "
                         + ", ".join(f"{f} {v[1]} -> {v[2]} of {v[0]}" for f, v in c_all.items())
                         + (f"; lost {'; '.join(r_all)}" if r_all else "")
                         + f"; UNSURE lost {len(u_all)}" + (f" ({'; '.join(u_all[:5])})" if u_all else ""))
        per_way = {c: V.per_24h(recs, c) for c in ENGINES}
        lines.append("     (reported) false alerts per 24 h " + " -> ".join(f"{per_way[c][0]:.2f}" for c in ENGINES)
                     + "   absence " + " -> ".join(f"{per_way[c][1].get('absence', 0.0):.2f}" for c in ENGINES)
                     + "   brady " + " -> ".join(f"{per_way[c][1].get('brady', 0.0):.2f}" for c in ENGINES))
        ci = BM.cut_interval([(r["hours"], sum(r[ALIKE]["false"].values()), sum(r[CHECK]["false"].values()))
                              for r in recs.values()])
        lines.append(f"     (reported) the guard gives back {ci['cut_24h']:.2f} false alerts per 24 h of the check's "
                     f"cut, 95% interval {ci['low']:.2f} to {ci['high']:.2f} ({ci['with_cut']} of {ci['patients']} "
                     "records)")
        small = {k: r for k, r in recs.items() if r["size_mv"] is not None and np.isfinite(r["size_mv"])
                 and r["size_mv"] < C.SMALL_QRS_MV}
        if small:
            lines.append(f"     (reported) patch-on QRS under {C.SMALL_QRS_MV} mV: {len(small)} records, false alerts "
                         "per 24 h " + " -> ".join(f"{V.per_24h(small, c)[0]:.2f}" for c in ENGINES))
        hr_n = sum(r["hr_n"] for r in recs.values())
        if hr_n:
            lines.append(f"     (reported) heart rate within EC13: {sum(r['hr_ok'] for r in recs.values()) / hr_n:.4f}")
        every = built_rows(recs, None)
        for key, what in (("clean", "new"), ("clean_old", "old")):
            cl = built_rows(recs, key)
            lines.append(f"     (reported) built pauses {len(every)}, clean by the {what} measure {len(cl)}; weaker: "
                         f"the check {len(weaker(cl, CHECK))}, the guard {len(weaker(cl, ALIKE))}; not clean: the "
                         f"check {len(weaker(built_rows(recs, key, False), CHECK))}, the guard "
                         f"{len(weaker(built_rows(recs, key, False), ALIKE))}")
    bars["D"] = ok_d

    rows = built_rows(V.records_of(per, JUDGED_TAG), "clean")
    n_pause = sum(p["engines"][OURS]["kind"] == "pause" for p in rows)
    alerted = sum(p["engines"][OURS]["kind"] is not None for p in rows)
    weak, weak_check = weaker(rows, ALIKE), weaker(rows, CHECK)
    enough = n_pause >= GSE.MIN_PAUSE_ALERTED
    bars["I"] = (not weak) if enough else None
    lines.append(f"I. built true pauses of the new patients, clean by the new measure: {len(rows)}; the app alerts on "
                 f"{alerted} without the check ({n_pause} pause alerts, {GSE.MIN_PAUSE_ALERTED} needed to judge); "
                 f"weaker or none with the guard on {len(weak)}   "
                 + ("ok" if enough and not weak else "not judged: too few (--pauses)" if not enough
                    else "WEAKER: " + named(weak, ALIKE)))
    lines.append(f"     (reported) with the check alone: weaker or none on {len(weak_check)}"
                 + (f": {named(weak_check, CHECK)}" if weak_check else ""))
    judged = judged and have_cinc and not missing and enough
    if not judged:
        why = ([f"missing {', '.join(missing)}"] if missing else []) + ([] if have_cinc else ["no CinC true alarms"]) \
            + ([] if enough else ["too few built pauses for I"])
        lines.append("-> not judged (a part, or a quick look" + (f"; {'; '.join(why)}" if why else "") + ")")
        return lines, None, bars
    passed = all(bars[b] for b in ("A", "B", "C", "D", "I"))
    lines.append("-> PASS: the guard brings back what the check withheld and loses nothing; its cost is above, and the "
                 "team decides" if passed
                 else "-> FAIL: " + ", ".join(b for b in ("A", "B", "C", "D", "I") if not bars[b])
                 + " (listed above); the team decides")
    return lines, passed, bars


def same_as_v3(per: dict, v3: dict) -> dict:
    """Records in both runs whose OURS and CHECK hits and false alerts are the same as beat_check_v3_eval.py's (E5):
    {"both": n, "same": n, "differ": [keys]}."""
    old = v3.get("records", {})
    both = [k for k in per if k in old and not k.startswith("cinc/")]
    differ = [k for k in both if any(per[k][c]["hits"] != old[k][c]["hits"] or per[k][c]["false"] != old[k][c]["false"]
                                     for c in (OURS, CHECK))]
    return {"both": len(both), "same": len(both) - len(differ), "differ": differ}


# ------------------------------------------------------------------ the run
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", type=Path, default=C.RAW_DIR)
    ap.add_argument("--extra", type=Path, default=BM.EXTRA, help="where the new Icentia11k patients and LTSTDB are")
    ap.add_argument("--cache-dir", type=Path, default=None, help="where the beat caches are (default: config)")
    ap.add_argument("--gate-ckpt", type=Path, default=Path("checkpoints/quality_gate.pt"))
    ap.add_argument("--beat-ckpt", type=Path, default=BC.BEAT_CKPT)
    ap.add_argument("--exports", type=Path, default=Path("exports"))
    ap.add_argument("--cinc", type=Path, default=D.CINC_DIR, help="the folder CinC 2015's training.zip is unpacked in")
    ap.add_argument("--icentia", type=int, default=None, help=f"new Icentia11k patients (default {GSE.N_ICENTIA})")
    ap.add_argument("--edb", type=int, default=-1, help="EDB records (-1: every train and val one)")
    ap.add_argument("--fantasia", type=int, default=-1, help="Fantasia records (-1: every train and val one)")
    ap.add_argument("--ltstdb", type=int, default=-1, help="LTSTDB records (-1: every one with a lead near CM5)")
    ap.add_argument("--pauses", type=int, default=GSE.PAUSES_PER_RECORD, help="built pauses a record")
    ap.add_argument("--workers", type=int, default=max(1, min(4, (os.cpu_count() or 2) - 1)))
    ap.add_argument("--ltstdb-workers", type=int, default=None,
                    help="workers for LTSTDB's 24 h records (default: --workers, at most 3)")
    ap.add_argument("--fresh", action="store_true", help="start again: what a stopped run kept is dropped")
    ap.add_argument("--v3", type=Path, default=V3_FILE, help="beat_check_v3_eval.py's results, to compare with (E5)")
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args(argv)

    for key, p in (("gate", a.gate_ckpt), ("beat", a.beat_ckpt)):
        if not p.exists():
            print(f"no {key} checkpoint at {p}")
            return 1
        ok, got = V.exported(key, p, a.exports)
        if not ok:
            print(f"{p} is not the {key} checkpoint the app's TFLite file was made from (SHA-256 {got[:12]}; "
                  f"exports/{key} records another): refused")
            return 1
    n_ic = GSE.N_ICENTIA if a.icentia is None else a.icentia
    judged = a.icentia is None and a.edb == -1 and a.fantasia == -1 and a.ltstdb == -1
    seen, cache_files = BM.cached_patients(a.cache_dir)
    t0 = time.time()
    try:
        sel = GSE.select_new(a.extra, n_ic, a.raw, seen)
    except FileNotFoundError as e:
        print(f"no {e}: run gap_search_eval.py's --download-only first (it chose the new patients this run reuses)")
        return 1
    except BM.Transient as e:
        print(f"PhysioNet could not be reached ({e}). What was fetched is kept; run the same command again.")
        return 1
    if len(sel["accepted"]) < n_ic:
        print("not enough new patients")
        return 1
    runs, left, test = LE.plan(a.extra, LE.RECORDS, seen)
    if judged and any(w == "not on disk whole" for w in left.values()):
        print("LTSTDB is not on disk whole. Once:\n  python experiments/ltstdb_eval.py --download-only")
        return 1
    runs = runs[:a.ltstdb] if a.ltstdb >= 0 else runs
    src = {}
    for ds, lim in (("edb", a.edb), ("fantasia", a.fantasia)):
        try:
            names, _ = BM.records(ds, a.raw, seen)
        except FileNotFoundError:
            print(f"no {ds} under {a.raw}. Once:\n  python -m munji_ai.data.download {ds}")
            return 1
        src[ds] = names[:lim] if lim >= 0 else names
    cinc = D.cinc_records(a.cinc)
    if not cinc:
        print(f"no CinC 2015 records in {a.cinc}: unpack its training.zip there (gap_search_eval.py says how)")
        return 1
    if a.workers > 1:
        os.environ.setdefault("OMP_NUM_THREADS", "1")
    lw = a.ltstdb_workers or max(1, min(3, a.workers))
    print(f"  {BASE}: no check, the check and the check with the guard ({a.beat_ckpt}, the export's): new Icentia11k "
          f"patients {len(sel['accepted'])}, EDB {len(src['edb'])}, Fantasia {len(src['fantasia'])}, LTSTDB "
          f"{len(runs)} (left out {len(left)}; the test split, {test} records, not read), CinC 2015 {len(cinc)}; "
          f"{a.pauses} built pauses a record; {a.workers} workers, LTSTDB {lw}", flush=True)

    import pickle
    import shutil

    folder = a.out / MC.KEPT_DIR
    if a.fresh and folder.exists():
        shutil.rmtree(folder)
    folder.mkdir(parents=True, exist_ok=True)
    sig, sig_file = signature(a.gate_ckpt, a.beat_ckpt, a.pauses), folder / SIGNATURE_FILE
    if sig_file.exists() and json.loads(sig_file.read_text()) != sig:
        print(f"what a stopped run kept in {folder} was made with other code, checkpoints or pauses, so it cannot be "
              "used with this run; to start again, the same command with --fresh")
        return 1
    sig_file.write_text(json.dumps(sig))
    cinc_jobs = [(str(p), a.gate_ckpt, a.beat_ckpt) for p in cinc]
    jobs = ([("icentia_new", "icentia11k", f"{p}_s00", a.extra, a.gate_ckpt, a.beat_ckpt, i, True, a.pauses)
             for i, p in enumerate(sel["accepted"])]
            + [("edb", "edb", n, a.raw, a.gate_ckpt, a.beat_ckpt, i, True, a.pauses) for i, n in enumerate(src["edb"])]
            + [("fantasia", "fantasia", n, a.raw, a.gate_ckpt, a.beat_ckpt, i, True, a.pauses)
               for i, n in enumerate(src["fantasia"])])
    lt_jobs = [("ltstdb", LE.DS, n, a.extra, a.gate_ckpt, a.beat_ckpt, i, True, a.pauses)
               for i, (n, _) in enumerate(runs)]
    order = [("cinc_job", j) for j in cinc_jobs] + [("record_job", j) for j in jobs + lt_jobs]
    have, per = MC.kept(folder), {}
    for fn_name, j in order:
        k = MC.key_of(fn_name, j)
        if k in have and have[k]["job"] == MC.job_id(j):
            per[k] = have[k]["result"]
    if per:
        print(f"  going on from where it stopped: {len(per)} of {len(order)} jobs kept in {folder} (--fresh starts "
              "again)", flush=True)
    syn_file = folder / SYNTHETIC_FILE
    if syn_file.exists():
        syn = pickle.loads(syn_file.read_bytes())
        print("  synthetic: kept from before", flush=True)
    else:
        syn = synthetic(BC.segmenter(a.beat_ckpt))
        tmp = syn_file.with_name(syn_file.name + ".part")
        tmp.write_bytes(pickle.dumps(syn))
        tmp.replace(syn_file)
        print(f"  synthetic: {len(syn)} cases, {time.time() - t0:.0f} s", flush=True)
    notes: list = []
    run_jobs("cinc_job", cinc_jobs, a.workers, per, notes, t0, folder)
    run_jobs("record_job", jobs, a.workers, per, notes, t0, folder)
    run_jobs("record_job", lt_jobs, lw, per, notes, t0, folder)
    per = {MC.key_of(f, j): per[MC.key_of(f, j)] for f, j in order if MC.key_of(f, j) in per}
    lines, passed, bars = judge(per, syn, notes, judged)
    if a.v3.exists():
        same = same_as_v3(per, json.loads(a.v3.read_text()))
        differ = f"; differ: {', '.join(same['differ'][:10])}" if same["differ"] else ""
        lines.append(f"(reported) E5, no check and the check against beat_check_v3_eval.py's run: the same on "
                     f"{same['same']} of {same['both']} records{differ}")
    else:
        same = None
        lines.append(f"(reported) E5: no {a.v3}, not compared")
    print("\nTHE BEAT MODEL CHECK WITH THE GUARD: DOES IT BRING BACK WHAT THE CHECK WITHHELD, AND LOSE NOTHING?\n"
          + "\n".join(lines))
    left_out = [f"{k} ({n})" for k, n in notes if k.startswith("cinc/") and n in V.CINC_SKIPS]
    if left_out:
        print(f"  left out ({len(left_out)}): " + "; ".join(left_out[:8]) + (" ..." if len(left_out) > 8 else ""))
    a.out.mkdir(parents=True, exist_ok=True)
    path = a.out / OUT_FILE
    result = {"lines": lines, "passed": passed, "bars": bars, "judged": passed is not None, "same_as_v3": same,
              "beat_ckpt": str(a.beat_ckpt), "beat_ckpt_sha256": V.exported("beat", a.beat_ckpt, a.exports)[1],
              "pauses_per_record": a.pauses, "beat_caches_here": cache_files, "icentia_new": sel["accepted"],
              "edb": src["edb"], "fantasia": src["fantasia"], "ltstdb": [n for n, _ in runs], "ltstdb_left_out": left,
              "synthetic": syn, "records": per, "notes": [list(n) for n in notes]}
    path.write_text(json.dumps(result, indent=1, default=float))
    print(f"\n{time.time() - t0:.0f} s; results in {path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
