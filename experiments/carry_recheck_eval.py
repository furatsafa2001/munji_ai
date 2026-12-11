"""The memory that goes on with the QRS shape check, tested again: carry_a, and carry_a while the patch-on template
stands (carry_g), against the app today (now_p), with real labelled pauses judged by the local check and with true
pauses built into the patients' own recordings. Fewer false alerts with no real pause lost, on patients nobody has
looked at?

    caffeinate -i python experiments/carry_recheck_eval.py --download-only      # fetch the new patients
    caffeinate -i python experiments/carry_recheck_eval.py                      # the run, judged
    python experiments/carry_recheck_eval.py --icentia 5 --edb 2 --fantasia 2   # a quick look, not judged

Why. carry_fix_eval.py (6 Dec 2026) and template_guard_eval.py (7 Dec) failed on bar D: both fixes cut false alerts
on 300 new Icentia11k patients (carry_a 83.13 to 57.40 per 24 h, then 97.40 to 75.55; carry_g 97.40 to 79.85, the
95% interval of the cut 11.11 to 24.13), but matched fewer real labelled pauses in a few patients, real as
real_check.judge called them. guard_lost_why.py (7 Dec) found small beats going on through both pauses carry_g was
said to lose. real_check_eval.py (7 Dec) passed real_check.judge_local, which learns the patient's beat from the
labelled beats next to the gap and says UNSURE where the search could not have seen it; it judges the evaluations from
here on. It called 0 of the 242 labelled absences of that run's 200 new patients REAL (29 UNSURE), so bar D alone
protects few pauses. Bar I adds pauses whose answer is known: true pauses built into the patients' own recordings,
their own noise and small beats kept, by average beat subtraction as real_check_eval.py builds them. A version that
loses a pause the app today alerts on is found without the labels.
carry_s (carry_a at a patch-on QRS of 0.5 mV or more) is not run again: it failed on bar F (the interval of its cut
reached zero), which nothing here changes.

The versions as template_guard_eval.py runs them (its FLAGS and set_version): the gate as deployed, leads on, the beat
model check, the P-wave check on; each record's P wave, QRS template and patch-on QRS size learnt once, as at patch-on
(template_guard_eval.record_job, cinc_job):
    now_p: the app today;
    carry_a: qrs_detect.SHAPE_CHECK with MEMORY_CARRY;
    carry_g: TEMPLATE_GUARD with them (carry_a while the template stands, now_p while it is stale).

The data (fixed before running), no test split. MIT-BIH is not used: its DS2 half is the held-out test, its DS1 half
the beat model's own.
    Icentia11k, new patients: the next N_ICENTIA in carry_fix_eval.pool()'s order after every patient the seven
        earlier runs took or skipped (beat_check_more, memory_trust_eval, memory_carry_eval, p_wave_eval,
        carry_fix_eval, template_guard_eval, real_check_eval), segment s00, fetched into data/beat_check_extra, kept
        in SELECTION_FILE with each patient's split. Without the seven selection files there is no knowing which
        patients are new: refused.
    EDB and Fantasia: every train and val record, as beat_check_more.py.
    CinC 2015: the training alarms experts labelled, b187l among them.
    Synthetic: as template_guard_eval.py.
    Built true pauses: in every record of those three sources (new Icentia11k patients, EDB, Fantasia), up to
        PAUSES_PER_RECORD 40 s windows (pause_windows: spread through the record as real_check_eval.windows_of spreads
        them; no sample left out, no labelled gap over 2 s, a median labelled interval from RR_BUILD_MIN (0.75 s, so a
        beat comes out whole) to 1.5 s; room for the stretch below). One pause is built in each, of CASES in turn
        (asystole or block, of 4.5 or 8 s; the turn moved on by the record's place in its list): the labelled beats
        between the gap's edges are taken out by average beat subtraction as real_check_eval.take_out takes them out
        (asystole: P wave, QRS and T; block: QRS and T, the P waves left going on), and their labels with them. Every
        version is run on a stretch of the built record from HISTORY_SEC before the window to AFTER_SEC after it,
        the gate and the beat model run on the stretch, the template, P wave and size the record's own: what the
        memory (40 s), the decision layer's episode (6 windows) and the template guard (its last 100 steady beats)
        hold at the pause comes from the 300 s before it.
    Reported, not judged (looked at already): Icentia11k SEEN, the patients whose real labelled pauses carry_a or
        carry_g was said to lose on 6 and 7 Dec.

Real labelled alerts: brady, size05_real_eval.is_real as before; an absence, real_check.judge_local with the whole
record (REAL, UNSURE or NOT). Matching as before: an engine alert of the family within 30 s; an absence only on the
same gap (overlapping by more than 150 ms). A version alerts on a built pause when it sends an absence alert whose
gap overlaps the built gap by more than 150 ms, as an asystole when that gap is over config.ASYSTOLE_CRITICAL_SEC
(rate_engine.classify_gap's line, on the gap its finding measured).

Pass (fixed before running), each of carry_a and carry_g against now_p, judged on its own, with the beat model check:
    A. the beat model, every record and every built pause's stretch ran without an error (a record that cannot be
       read is named and left out);
    B. CinC 2015, each alarm type: true alarms raised not fewer; false alarms raised not more;
    C. synthetic: every right-family finding now_p gives in beat_check_eval's cases, it gives too; in each stream with
       an event, every kind of alert now_p sends, it sends too, no later; in each stream without one, no more alerts
       (p_wave_eval.py's known limit reported apart);
    D. no REAL labelled alert lost: in no record of the new Icentia11k patients, EDB or Fantasia, for brady or for
       absence, does it match fewer. The UNSURE absences are counted apart and not judged; each one now_p matches
       and it does not is drawn for a person to look at (up to DRAW_PER_RECORD a record);
    E. heart rate within EC13, each source: not lower by more than 0.5 percentage points;
    F. new Icentia11k patients: fewer false alerts per 24 h, and the 95% interval of the cut (patients resampled
       BOOT_N times, beat_check_more's seed) above zero;
    G. EDB and Fantasia: false alerts per 24 h not higher by more than 0.1;
    H. each heart block of p_wave_eval.p_streams(): the ventricles' rate read (EC13) and a bradycardia alert sent;
    I. built true pauses: on every built pause now_p sends an absence alert on, it sends one too, as strong (an
       asystole where now_p's is an asystole). Judged only when now_p alerts on MIN_ALERTED built pauses or more.
    Of the versions that pass, the one with the fewest false alerts per 24 h on the new Icentia11k patients goes on in
    the app once agreed (ties: carry_a, the fewer changes). None: everything stays as it is.
Reported, not judged: judge_local's verdicts on the labelled absences, and the UNSURE ones each version matches; the
built pauses by kind, length and patch-on QRS, with judge_local's verdict on each, the labels' alert and every
version's; the built pauses a fix alerts on and now_p does not; how much later than now_p's a fix's first alert on a
built pause comes; carry_g's windows without the template; templates and P waves learnt; b187l and the records looked
at already, every version. Drawn, in this order (PER_PAGE to a page, MAX_PAGES pages at most): every built pause a fix
misses or sends a weaker alert on, every REAL labelled alert lost, then the UNSURE ones lost.

Fetches into data/beat_check_extra (--extra); writes checkpoints/carry_recheck/carry_recheck_eval.json and the
pictures in checkpoints/carry_recheck/pictures (--out).
"""

from __future__ import annotations

import argparse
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
import carry_fix_eval as CF  # noqa: E402
import detector_compare as D  # noqa: E402
import memory_carry_eval as E  # noqa: E402
import p_wave_eval as PE  # noqa: E402
import patient_size_eval as PS  # noqa: E402
import real_check as RC  # noqa: E402
import real_check_eval as RCE  # noqa: E402
import real_recount as RR  # noqa: E402
import size05_real_eval as S5  # noqa: E402
import template_guard_eval as TG  # noqa: E402

from munji_ai import config as C  # noqa: E402
from munji_ai.rules import qrs_detect as Q  # noqa: E402

FS = C.TARGET_FS
OURS, CHECK = BC.OURS, BC.CHECK
BASE = TG.BASE                                             # now_p, the app today
VERSIONS = TG.RUN                                          # now_p, carry_a, carry_g (template_guard_eval.FLAGS)
STEPS = (("carry_a", "the memory that goes on with the shape check", "SHAPE_CHECK and MEMORY_CARRY on"),
         ("carry_g", "carry_a while the template stands", "TEMPLATE_GUARD, SHAPE_CHECK and MEMORY_CARRY on"))
FAMILIES = PE.FAMILIES
SOURCES = BM.SOURCES
N_ICENTIA = 300
AFTER = RCE.AFTER + (RCE.SELECTION_FILE,)                  # the patients already used: seven runs
SELECTION_FILE = "selection_carry_recheck.json"
SEEN = ("p02161", "p04800", "p08124", "p02756", "p04491")  # reported, not judged: said lost on 6 and 7 Dec
WATCH = TG.WATCH                                           # b187l
SMALL_QRS_MV = TG.SMALL_QRS_MV
PAUSES_PER_RECORD = 4
CASES = (("asystole", 4.5), ("block", 4.5), ("asystole", 8.0), ("block", 8.0))
HISTORY_SEC = 300.0                                        # the stretch: this much of the record before the window
AFTER_SEC = 20.0                                           # ... and this much after it
MIN_ALERTED = 100                                          # bar I judged from this many built pauses now_p alerts on
RANK = {None: 0, "pause": 1, "asystole": 2}
MARKS = ("judge_local",) + VERSIONS                        # what a picture marks over the trace, bottom to top
OUT = Path("checkpoints/carry_recheck")
OUT_FILE = "carry_recheck_eval.json"
PIC_DIR = "pictures"
PER_PAGE, MAX_PAGES = 4, 15
DRAW_PER_RECORD = 2                                        # UNSURE labelled alerts lost, drawn per record


# ------------------------------------------------------------------ the new Icentia11k patients
def select_new(extra: Path, n: int, raw: Path, seen: set, log=print, fetcher=None) -> dict:
    """template_guard_eval.select_new after the seven earlier runs, kept in this run's own SELECTION_FILE."""
    keep = TG.AFTER, TG.SELECTION_FILE
    TG.AFTER, TG.SELECTION_FILE = AFTER, SELECTION_FILE
    try:
        return TG.select_new(extra, n, raw, seen, log, fetcher)
    finally:
        TG.AFTER, TG.SELECTION_FILE = keep


# ------------------------------------------------------------------ one version on one signal
def saw(reps: dict, s: int) -> dict:
    """What a window starting at sample s showed: the beats ours counted (samples of the signal), and the check's
    report's absence finding (None, pause or asystole) with its gap."""
    rep = reps[CHECK]
    kinds = [f.kind for f in rep.findings if f.kind in RANK]
    return {"start": int(s), "peaks": [int(s + p) for p in reps[OURS].peaks],
            "absence": max(kinds, key=RANK.get) if kinds else None,
            "gap": [int(s + rep.gap_at[0]), int(s + rep.gap_at[1])] if rep.gap_at else None}


def version_run(sig, beats, skip, p5, bm, covered, pw, tpl, looks=()) -> dict:
    """template_guard_eval.version_run, and what each candidate saw (saw) in the window of each labelled alert
    (ref_seen, one per alert of ref) and in the first analysed window that holds each span of looks (two samples of
    sig) whole (looked, one per span; None when no window does). An alert a candidate sends in a window left out
    (only window agreement can, config.RATE_VOTE: a finding that waited) is kept, on the last gap it saw. The layer
    that makes the labelled alerts from the experts' beats never votes: the labels stay the same in every version."""
    from munji_ai.decision.decision_layer import DecisionConfig, DecisionLayer
    from munji_ai.eval.eval_rules_holter import FAMILY_OF, reference_report
    from munji_ai.rules import rate_engine as R

    import gate_rule_eval as G

    win, step = int(C.RULES_WINDOW_SEC * FS), int(C.RULES_STRIDE_SEC * FS)
    glo, ghi = R.guard_span(win, step, FS)
    cum = np.concatenate([[0], np.cumsum(skip)])
    cov = np.concatenate([[0], np.cumsum(~np.asarray(covered, bool))])
    bm = np.sort(np.asarray(bm, np.int64))
    dl_ref, dls = DecisionLayer(DecisionConfig(rate_vote=None)), {c: DecisionLayer() for c in (OURS, CHECK)}
    eng, ref, ref_seen = {c: [] for c in (OURS, CHECK)}, [], []
    looks = [(int(lo), int(hi)) for lo, hi in looks]
    looked = [None] * len(looks)
    used = hr_ok = hr_n = without = 0
    carry = [] if Q.MEMORY_CARRY else None
    guard = R.template_guard(tpl, FS)
    last_gap = {c: None for c in (OURS, CHECK)}            # each candidate's latest quiet gap (samples of sig)
    for s in range(0, len(sig) - win + 1, step):
        t = (s + win) / FS
        if cum[s + win] - cum[s]:
            dl_ref.on_rate(t, R.RateReport(), usable=True, lead_off=False, complete=False)
            # only window agreement (config.RATE_VOTE) can send here: a finding that waited, on the gap seen last
            for c in (OURS, CHECK):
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
        without += not on
        ok = G.usable(p5, s, win)["mean"] if p5 is not None else True
        r = reference_report(beats, s, s + win)
        gap = E.labelled_gap(beats, s, s + win)
        new_ref = [(t, FAMILY_OF[a.kind], gap) for a in dl_ref.on_rate(t, r, usable=True, lead_off=False)
                   if a.severity != "info"]
        ref += new_ref
        whole = cov[s + win] - cov[s] == 0
        inside = bm[np.searchsorted(bm, s):np.searchsorted(bm, s + win)] - s
        x = sig[s:s + win]
        reps, handed = CF.reports(x, inside, whole, carry if on else None, step, pw, tpl if on else None)
        if carry is not None:
            carry = handed if on else []
        if guard is not None:
            guard.feed(x, reps[OURS].peaks, s, glo, ghi)
        e = reps[OURS]
        if np.isfinite(e.bpm) and np.isfinite(r.bpm):
            hr_n += 1
            hr_ok += int(abs(e.bpm - r.bpm) <= max(0.10 * r.bpm, 5.0))
        for c in (OURS, CHECK):
            g = (s + reps[c].gap_at[0], s + reps[c].gap_at[1]) if reps[c].gap_at else None
            last_gap[c] = g or last_gap[c]
            eng[c] += [(t, FAMILY_OF[a.kind], g) for a in dls[c].on_rate(t, reps[c], usable=ok, lead_off=False)
                       if a.severity != "info"]
        want = [i for i, (lo, hi) in enumerate(looks) if looked[i] is None and s <= lo and hi < s + win]
        if new_ref or want:
            this = saw(reps, s)
            ref_seen += [this] * len(new_ref)
            for i in want:
                looked[i] = this
    return {"ref": ref, "eng": eng, "used": used, "hr_ok": hr_ok, "hr_n": hr_n, "without": without,
            "ref_seen": ref_seen, "looked": looked}


def kind_of(gap) -> str:
    """The absence an alert on this gap is: asystole over config.ASYSTOLE_CRITICAL_SEC, else pause (the line
    rate_engine.classify_gap draws, on the gap the finding measured)."""
    return "asystole" if (int(gap[1]) - int(gap[0])) / FS > C.ASYSTOLE_CRITICAL_SEC else "pause"


def on_gap(alerts: list, gap) -> dict:
    """A version's absence alerts [(t, family, gap)] on a gap (theirs overlapping it by more than
    real_recount.OVERLAP): the strongest (None, pause or asystole), and the time of the first (None without one)."""
    hits = [(t, kind_of(g)) for t, f, g in alerts if f == "absence" and g and RR.overlap(gap, g) > RR.OVERLAP]
    if not hits:
        return {"kind": None, "t": None}
    return {"kind": max((k for _, k in hits), key=RANK.get), "t": float(min(t for t, _ in hits))}


# ------------------------------------------------------------------ real labelled alerts
def judged_local(sig: np.ndarray, beats: np.ndarray, labelled: list, size) -> list:
    """The record's labelled alerts, each with real_old (size05_real_eval's), and real_new, unsure, verdict and
    why_new: real_check.judge_local's for every absence alert, the whole record given (with its window's start, the
    recall and the beats the search found, in the window); size05's for the rest."""
    beats = np.sort(np.asarray(beats, np.int64))
    out = []
    for a in labelled:
        b = {**a, "real_old": bool(a["real"]), "real_new": bool(a["real"]), "unsure": False,
             "verdict": RC.REAL if a["real"] else RC.NOT, "why_new": a["why"]}
        if a["family"] == "absence":
            s, _, x, ann = RR.window_of(sig, beats, a["t"])
            v, why, d = RC.judge_local("absence", x, ann, size, {"sig": sig, "beats": beats, "start": s})
            b.update(real_new=v == RC.REAL, unsure=v == RC.UNSURE, verdict=v, why_new=why, start=int(s),
                     recall=None if d is None else d["recall"],
                     found=[] if d is None else [int(f["at"]) for f in d["beats"]])
        out.append(b)
    return out


def matches_local(labelled: list, eng: list, ref: list) -> dict:
    """p_wave_eval.matches (caught_real: judge_local's REAL), with the UNSURE absences matched (caught_unsure) and
    whether each labelled alert was matched (hits, on the same gap)."""
    m = PE.matches(labelled, eng, ref)
    hits = [bool(RR.caught_strict(a["t"], a["family"], a.get("gap"), eng)) for a in labelled]
    m["caught_unsure"] = dict(Counter(a["family"] for a, h in zip(labelled, hits) if h and a["unsure"]))
    m["hits"] = hits
    return m


# ------------------------------------------------------------------ built true pauses
def pause_windows(beats: np.ndarray, skip: np.ndarray, n: int) -> list:
    """The windows a pause is built in (docstring): of the 40 s windows centred every real_check_eval.SCAN_SEC that
    leave room for the stretch (HISTORY_SEC before, AFTER_SEC after), have no sample left out, no labelled gap over
    real_check_eval.MAX_LABEL_GAP_SEC and a median labelled interval from real_check_eval.RR_BUILD_MIN to the top of
    real_check.RR_RANGE, up to PAUSES_PER_RECORD: the one nearest each of as many points evenly through the record,
    real_check_eval.SPACING_SEC apart at least. [(centre, median interval s)]."""
    win = int(C.RULES_WINDOW_SEC * FS)
    half = win // 2
    beats = np.sort(np.asarray(beats, np.int64))
    cum = np.concatenate([[0], np.cumsum(np.asarray(skip, bool))])
    cands = []
    for c in range(int(HISTORY_SEC * FS) + half, n - half - int(AFTER_SEC * FS) + 1, int(RCE.SCAN_SEC * FS)):
        s, e = c - half, c + half
        if cum[e] - cum[s]:
            continue
        bw = beats[(beats >= s) & (beats < e)]
        if bw.size < 2 or np.max(np.diff(np.r_[s, bw, e - 1])) > RCE.MAX_LABEL_GAP_SEC * FS:
            continue
        rr = float(np.median(np.diff(bw))) / FS
        if RCE.RR_BUILD_MIN <= rr <= RC.RR_RANGE[1]:
            cands.append((c, rr))
    chosen = []
    for k in range(PAUSES_PER_RECORD):
        target = (k + 0.5) * n / PAUSES_PER_RECORD
        free = [cr for cr in cands if all(abs(cr[0] - c2) >= RCE.SPACING_SEC * FS for c2, _ in chosen)]
        if free:
            chosen.append(min(free, key=lambda cr: (abs(cr[0] - target), cr[0])))
    return sorted(chosen)


def build_pause(sig: np.ndarray, beats: np.ndarray, c: int, kind: str, gap_sec: float) -> tuple:
    """(the record with a true pause built in the window centred at c, its labels, the gap: its beat before and beat
    after), or (None, why not, None): real_check_eval.cases_of's asystole or block of gap_sec, the labelled beats
    between the gap's edges taken out (real_check_eval.take_out), with their labels."""
    win = int(C.RULES_WINDOW_SEC * FS)
    s = c - win // 2
    beats = np.sort(np.asarray(beats, np.int64))
    ij = RCE.gap_of(beats, c, gap_sec)
    if ij is None or beats[ij[0]] < s or beats[ij[1]] >= s + win:
        return None, "no gap of that length in the window", None
    i, j = ij
    near_b, near_a = RC.local_beats(beats, int(beats[i]), int(beats[j]), True, True)
    y = RCE.take_out(sig, beats[i + 1:j], np.r_[near_b, near_a], RCE.PRE_ASYS if kind == "asystole" else RCE.PRE_BLOCK)
    if y is None:
        return None, "no median beat", None
    return y, np.r_[beats[:i + 1], beats[j:]], (int(beats[i]), int(beats[j]))


def outcome(runs: dict, gap, off: float) -> dict:
    """Each version's alerts on a built gap (on_gap, with the beat model check; t in s of the record, off the
    stretch's start) and the absence the window the pause was built in showed it (looked[0], saw)."""
    out = {}
    for v, rr in runs.items():
        h = on_gap(rr["eng"][CHECK], gap)
        lk = rr["looked"][0] if rr["looked"] else None
        out[v] = {"kind": h["kind"], "t": None if h["t"] is None else h["t"] + off,
                  "in_window": None if lk is None else lk["absence"]}
    return out


def weaker(got: dict) -> list:
    """The candidates whose alert on a built pause is weaker than now_p's (none where now_p's is)."""
    return [b for b, _, _ in STEPS if RANK[got[b]["kind"]] < RANK[got[BASE]["kind"]]]


def strip(x, start: int, ann, gap, marks: dict, title: str, rank: int) -> dict:
    """One picture's data: the window x starting at sample start of the record, its labels, the gap (in x; None for
    none), the beats to mark ({name: positions in x}), the title; rank orders the pictures (0 first)."""
    n = len(x)
    return {"x": [round(float(v), 4) for v in x], "start": int(start), "ann": [int(a) for a in ann],
            "gap": None if gap is None else [int(gap[0]), int(gap[1])],
            "marks": {k: [int(p) for p in v if 0 <= p < n] for k, v in marks.items()}, "title": title, "rank": rank}


def pause_case(name: str, sig, beats, skip, valid, c: int, kind: str, gap_sec: float, size, pw, tpl, gate_ckpt,
               model) -> tuple:
    """One built pause (docstring), every version run on its stretch: (its row, its picture or None). The picture
    when a candidate's alert on it is weaker than now_p's: the window it was built in, with the beats each version
    counted there."""
    win = int(C.RULES_WINDOW_SEC * FS)
    s = c - win // 2
    row = {"centre": int(c), "start": int(s), "kind": kind, "gap_sec": gap_sec, "built": False}
    y, kept, gap = build_pause(sig, beats, c, kind, gap_sec)
    if y is None:
        row["why_not"] = kept
        return row, None
    s0, s1 = s - int(HISTORY_SEC * FS), s + win + int(AFTER_SEC * FS)
    ys = y[s0:s1]
    lab = kept[(kept >= s0) & (kept < s1)] - s0
    p5 = BC.RG.gate_blocks(gate_ckpt, ys)
    bm, covered, errors = BC.beat_model_beats(ys, p5, np.asarray(valid[s0:s1], bool), model)
    g = (gap[0] - s0, gap[1] - s0)
    runs = {}
    try:
        for v in VERSIONS:
            TG.set_version(v)
            runs[v] = version_run(ys, lab, np.asarray(skip[s0:s1], bool), p5, bm, covered, pw, tpl,
                                  [(s - s0, s - s0 + win - 1)])
    finally:
        TG.restore()
    ann = kept[(kept >= s) & (kept < s + win)] - s
    verdict, why, _ = RC.judge_local("absence", y[s:s + win], ann, size, {"sig": y, "beats": kept, "start": s})
    got = outcome(runs, g, s0 / FS)
    row.update(built=True, gap=[int(gap[0]), int(gap[1])], gap_len_sec=(gap[1] - gap[0]) / FS, errors=errors,
               local={"verdict": verdict, "why": why}, labels=on_gap(runs[BASE]["ref"], g)["kind"], versions=got,
               same_ref=all(rr["ref"] == runs[BASE]["ref"] for rr in runs.values()))
    lost = weaker(got)
    if not lost:
        return row, None
    marks = {v: [p - (s - s0) for p in (runs[v]["looked"][0] or {}).get("peaks", [])] for v in VERSIONS}
    title = (f"{name} at {s / FS:.0f} s: built {kind} of {row['gap_len_sec']:.1f} s (judge_local {verdict}); alert "
             + ", ".join(f"{v} {got[v]['kind'] or 'none'}" for v in VERSIONS))
    return row, strip(y[s:s + win], s, ann, (gap[0] - s, gap[1] - s), marks, title, 0)


# ------------------------------------------------------------------ one record
def lost_strips(name: str, sig, beats, labelled: list, out: dict, runs: dict) -> list:
    """The pictures of the record's REAL and UNSURE labelled alerts now_p matches and a candidate does not (REAL
    every one, UNSURE up to DRAW_PER_RECORD): the alert's window, with the beats the search found (judge_local) and
    the beats each version counted there."""
    rows, drawn = [], 0
    hits = {v: out[v][CHECK]["hits"] for v in VERSIONS}
    for k, a in enumerate(labelled):
        if not (a["real_new"] or a["unsure"]):
            continue
        lost = [b for b, _, _ in STEPS if hits[BASE][k] and not hits[b][k]]
        if not lost or (a["unsure"] and drawn >= DRAW_PER_RECORD):
            continue
        drawn += a["unsure"]
        s, _, x, ann = RR.window_of(sig, beats, a["t"])
        marks = {"judge_local": a.get("found", [])}
        for v in VERSIONS:
            if k < len(runs[v]["ref_seen"]):
                marks[v] = [p - s for p in runs[v]["ref_seen"][k]["peaks"]]
        gap = (a["gap"][0] - s, a["gap"][1] - s) if a["family"] == "absence" else None
        title = (f"{name}, labelled {a['family']} at {a['t']:.0f} s, judge_local {a['verdict']}: matched by "
                 + ", ".join(f"{v} {'yes' if hits[v][k] else 'NO'}" for v in VERSIONS))
        rows.append(strip(x, s, ann, gap, marks, title, 1 if a["real_new"] else 2))
    return rows


def record_job(args: tuple) -> tuple:
    """One record, every version: template_guard_eval.record_job's results with the labelled alerts judged by
    judge_local (matches_local); and, with build, its built pauses (pause_case), CASES turned by turn."""
    tag, ds, name, raw, gate_ckpt, beat_ckpt, turn, build = args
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
        runs = {}
        for v in VERSIONS:
            TG.set_version(v)
            runs[v] = version_run(sig, beats, skip, p5, bm, covered, pw, tpl)
        TG.restore()
        win = int(C.RULES_WINDOW_SEC * FS)
        ref = runs[BASE]["ref"]
        labelled = []
        for t, fam, gap in ref:
            e = int(round(t * FS))
            s = max(0, e - win)
            real, why = S5.is_real(fam, sig[s:e], beats[(beats >= s) & (beats < e)] - s, size)
            labelled.append({"t": t, "family": fam, "real": bool(real), "why": why, "gap": list(gap)})
        labelled = judged_local(sig, beats, labelled, size)
        out = {"hours": runs[BASE]["used"] * C.RULES_STRIDE_SEC / 3600.0, "size_mv": size, "sized": TG.sized(size),
               "group": RCE.group_of(size), "p_wave": PE.p_info(pw), "template": tpl is not None, "errors": errors,
               "labelled": labelled, "same_ref": all(rr["ref"] == ref for rr in runs.values()), "pauses": []}
        for v, rr in runs.items():
            out[v] = {"hr_ok": rr["hr_ok"], "hr_n": rr["hr_n"], "used": rr["used"], "without": rr["without"],
                      OURS: PE.matches(labelled, rr["eng"][OURS], ref),
                      CHECK: matches_local(labelled, rr["eng"][CHECK], ref)}
        strips = lost_strips(name, sig, beats, labelled, out, runs)
        if build:
            for k, (c, rr_sec) in enumerate(pause_windows(beats, skip, len(sig))):
                kind, gap_sec = CASES[(k + turn) % len(CASES)]
                try:
                    row, st = pause_case(name, sig, beats, skip, valid, c, kind, gap_sec, size, pw, tpl, gate_ckpt,
                                         model)
                except Exception as err:                     # one pause: named, counted by bar A
                    row, st = {"centre": int(c), "kind": kind, "gap_sec": gap_sec, "built": False,
                               "why_not": f"error: {type(err).__name__}: {err}"}, None
                row["rr_sec"] = rr_sec
                out["pauses"].append(row)
                if st:
                    strips.append(st)
        out["strips"] = strips
        return tag, name, out, ""
    except Exception as e:                                       # report, do not stop the run
        return tag, name, None, f"{type(e).__name__}: {e}"
    finally:
        TG.restore()


def cinc_job(args: tuple) -> tuple:
    """template_guard_eval.cinc_job (its carry_s, built from the others, not used here)."""
    return TG.cinc_job(args)


def run_jobs(fn_name: str, jobs: list, workers: int, per: dict, notes: list, t0: float) -> None:
    import carry_recheck_eval as M                           # by module name, so spawned workers find it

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


# ------------------------------------------------------------------ pooled
def pooled(per: dict, tag: str) -> dict:
    """template_guard_eval.pooled over this run's versions, with the UNSURE absences and judge_local's verdicts."""
    recs = PE.records_of(per, tag)
    hours = sum(r["hours"] for r in recs.values())
    alerts = [a for r in recs.values() for a in r["labelled"]]
    out = {"records": len(recs), "hours": hours, "errors": sum(len(r["errors"]) for r in recs.values()),
           "labelled": dict(Counter(a["family"] for a in alerts)),
           "real": dict(Counter(a["family"] for a in alerts if a["real_new"])),
           "unsure": dict(Counter(a["family"] for a in alerts if a["unsure"])),
           "verdicts": dict(Counter(a["verdict"] for a in alerts if a["family"] == "absence")),
           "same_ref": all(r["same_ref"] for r in recs.values()),
           "templates": sum(bool(r.get("template")) for r in recs.values()),
           "p_waves": sum(bool(r["p_wave"]["found"]) for r in recs.values())}
    for v in VERSIONS:
        o = {}
        for c in (OURS, CHECK):
            fam = sum((Counter(r[v][c]["false"]) for r in recs.values()), Counter())
            o[c] = {"false": sum(fam.values()), "false_24h": 24.0 * sum(fam.values()) / hours if hours else np.nan,
                    "by_family": dict(fam)}
            keys = ("caught", "caught_real", "caught_real_loose", "caught_real_time", "caught_real_size05")
            for key in keys + (("caught_unsure",) if c == CHECK else ()):
                o[c][key] = dict(sum((Counter(r[v][c][key]) for r in recs.values()), Counter()))
        n = sum(r[v]["hr_n"] for r in recs.values())
        o["hr"] = sum(r[v]["hr_ok"] for r in recs.values()) / n if n else np.nan
        out[v] = o
    small = [r for r in recs.values() if r["size_mv"] is not None and np.isfinite(r["size_mv"])
             and r["size_mv"] < SMALL_QRS_MV]
    out["small"] = {"records": len(small), "real": sum(a["real_new"] for r in small for a in r["labelled"]),
                    "false": {v: sum(sum(r[v][CHECK]["false"].values()) for r in small) for v in VERSIONS}}
    return out


def built_rows(per: dict) -> list:
    """Every pause built in the records of the three judged sources: (source tag, record, patch-on group, row)."""
    return [(tag, name, r["group"], p) for tag, _ in SOURCES for name, r in sorted(PE.records_of(per, tag).items())
            for p in r.get("pauses", []) if p["built"]]


def pause_tally(per: dict) -> dict:
    """The built pauses, counted: by case (kind and nominal length) and by patch-on group, judge_local's verdicts,
    the labels' alerts and every version's (asystole, pause or none); the pauses not built, by why."""
    rows = built_rows(per)
    out = {"by_case": {}, "by_group": {}}
    for kind, gap_sec in CASES:
        got = [p for _, _, _, p in rows if p["kind"] == kind and p["gap_sec"] == gap_sec]
        out["by_case"][f"{kind} {gap_sec}"] = {
            "built": len(got), "judge_local": dict(Counter(p["local"]["verdict"] for p in got)),
            "labels": dict(Counter(str(p["labels"]) for p in got)),
            **{v: dict(Counter(str(p["versions"][v]["kind"]) for p in got)) for v in VERSIONS}}
    for grp in RCE.GROUPS:
        got = [p for _, _, gg, p in rows if gg == grp]
        alerted = [p for p in got if p["versions"][BASE]["kind"]]
        out["by_group"][grp] = {"built": len(got), "alerted": len(alerted),
                                **{b: len([p for p in alerted if b in weaker(p["versions"])]) for b, _, _ in STEPS}}
    every = [(tag, r) for tag, _ in SOURCES for r in PE.records_of(per, tag).values()]
    out["not_built"] = dict(Counter(p["why_not"].split(":")[0] for _, r in every for p in r.get("pauses", [])
                                    if not p["built"]))
    out["records"] = len(every)
    out["no_window"] = sum(not r.get("pauses") for _, r in every)
    return out


def pause_bar(per: dict, b: str) -> tuple:
    """(lines, ok, judged) for bar I, b against now_p, and the alerts b sends on built pauses now_p does not, and
    how much later than now_p's its first alert on one comes (reported)."""
    rows = built_rows(per)
    alerted = [(n, p) for _, n, _, p in rows if p["versions"][BASE]["kind"]]
    lost = [(n, p) for n, p in alerted if b in weaker(p["versions"])]
    judged = len(alerted) >= MIN_ALERTED
    ok = judged and not lost
    asys = sum(p["versions"][BASE]["kind"] == "asystole" for _, p in alerted)
    named = ", ".join(f"{n} at {p['start'] / FS:.0f} s ({p['kind']} {p['gap_len_sec']:.1f} s: "
                      f"{p['versions'][BASE]['kind']} -> {p['versions'][b]['kind'] or 'none'})" for n, p in lost[:10])
    word = (f"MISSED OR WEAKER ({len(lost)}): {named}" + (f" and {len(lost) - 10} more" if len(lost) > 10 else "")
            if lost else "ok")
    if not judged:
        word += f"; not judged (now_p alerts on fewer than {MIN_ALERTED})"
    lines = [f"I. built true pauses: {len(rows)} built in {len({(t, n) for t, n, _, _ in rows})} records; now_p "
             f"alerts on {len(alerted)} ({asys} as asystole); {b} on every one, as strong   {word}"]
    gained = [p for _, _, _, p in rows if not p["versions"][BASE]["kind"] and p["versions"][b]["kind"]]
    late = [p["versions"][b]["t"] - p["versions"][BASE]["t"] for _, p in alerted if p["versions"][b]["t"] is not None]
    later = [d for d in late if d > 0]
    lines.append(f"   (reported) {b} alerts on {len(gained)} built pauses now_p does not; its first alert on one "
                 f"now_p alerts on: later in {len(later)}" + (f" (by up to {max(later):.1f} s)" if later else "")
                 + f", earlier in {sum(d < 0 for d in late)}, at the same time in {sum(d == 0 for d in late)}")
    return lines, ok, judged


def errors_of(per: dict, syn: dict) -> int:
    """Bar A: template_guard_eval.errors_of, and every built pause's stretch (the beat model's errors on it, and a
    stretch that did not run)."""
    pauses = [p for k, r in per.items() if not k.startswith("cinc/") for p in r.get("pauses", [])]
    return (TG.errors_of(per, syn) + sum(len(p.get("errors", [])) for p in pauses)
            + sum(p.get("why_not", "").startswith("error") for p in pauses))


# ------------------------------------------------------------------ the verdict
def step(per: dict, syn: dict, b: str) -> tuple:
    """(lines, checks, missing sources, whether CinC has true alarms): bars B to H, b against now_p
    (template_guard_eval.step, D judged by judge_local)."""
    a = BASE
    lines, checks = [], []
    cinc = TG.pooled_cinc(per)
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
        lines.append("  D. REAL labelled alerts matched (an absence REAL by judge_local, on the same gap): "
                     + ", ".join(f"{f} {na[CHECK]['caught_real'].get(f, 0)} -> {nb[CHECK]['caught_real'].get(f, 0)} "
                                 f"of {p['real'].get(f, 0)}" for f in FAMILIES)
                     + "   " + ("ok" if not gone else "REAL ALERTS LOST: " + ", ".join(gone)))
        fewer = PE.lost(per, tag, a, b, "caught_unsure")
        lines.append(f"     (reported) UNSURE absences matched {na[CHECK]['caught_unsure'].get('absence', 0)} -> "
                     f"{nb[CHECK]['caught_unsure'].get('absence', 0)} of {p['unsure'].get('absence', 0)}"
                     + (f"; fewer in {', '.join(fewer)} (drawn)" if fewer else ""))
        for key, what in (("caught_real_loose", "REAL on gaps overlapping at all"), ("caught", "every labelled alert")):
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
                     f"{sm['real']} REAL alerts, false alerts {sm['false'][a]} -> {sm['false'][b]}"
                     + ("" if p["same_ref"] else "; THE LABELLED ALERTS DIFFER BETWEEN VERSIONS"))
    return lines, checks, missing, have_cinc


def reported(per: dict, syn: dict) -> list:
    """What is reported beside the bars (docstring)."""
    lines = ["(reported) judge_local on the labelled absences: REAL, UNSURE, NOT"]
    for tag, label in SOURCES:
        p = pooled(per, tag)
        if p["records"]:
            v = p["verdicts"]
            lines.append(f"  {label}: {v.get(RC.REAL, 0)}, {v.get(RC.UNSURE, 0)}, {v.get(RC.NOT, 0)}")
    t = pause_tally(per)
    lines.append("(reported) built true pauses (kind, length s): built; judge_local's verdicts; the labels' alert; "
                 + "; ".join(f"{v}'s" for v in VERSIONS))
    for key, c in t["by_case"].items():
        lines.append(f"  {key}: {c['built']}; {c['judge_local']}; {c['labels']}; "
                     + "; ".join(str(c[v]) for v in VERSIONS))
    lines.append(f"(reported) built pauses by patch-on QRS (under {SMALL_QRS_MV} mV, at it or more, no template): "
                 "built, now_p alerts on, then each fix's weaker")
    for grp, c in t["by_group"].items():
        lines.append(f"  {grp}: {c['built']}, {c['alerted']}, " + ", ".join(f"{b} {c[b]}" for b, _, _ in STEPS))
    lines.append(f"(reported) pauses not built: {t['not_built'] or 'none'}; records with no window for one: "
                 f"{t['no_window']} of {t['records']}")
    lines.append("(reported) carry_g on the records with a template: the windows run without it (stale), and the "
                 "records where it was ever stale, by patch-on QRS")
    for tag, label in SOURCES + (("cinc", "CinC 2015"),):
        g = TG.guard_stats(per, tag)
        if g["records"]:
            share = f"{100 * g['share']:.1f}%" if np.isfinite(g["share"]) else "no windows"
            lines.append(f"  {label}: {share} of {g['windows']} windows; ever stale in {g['under']['stale']} of "
                         f"{g['under']['records']} under {SMALL_QRS_MV} mV, {g['over']['stale']} of "
                         f"{g['over']['records']} at it or more")
    lines.append("(reported) learnt at patch-on: QRS template, P wave")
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
                     f"{'learnt' if w.get('template') else 'none'}, QRS {PE.size_text(w.get('size_mv'))}: raised "
                     + ", ".join(f"{v} {w[v]['raised'][CHECK]}" for v in VERSIONS))
    for key, r in sorted(per.items()):
        if key.startswith("icentia_seen/"):
            ab = [a for a in r["labelled"] if a["family"] == "absence"]
            n = Counter(a["verdict"] for a in ab)
            got = "; ".join(f"{v} {r[v][CHECK]['caught_real'].get('absence', 0)} and "
                            f"{r[v][CHECK]['caught_unsure'].get('absence', 0)}" for v in VERSIONS)
            lines.append(f"(reported, looked at already) {key.split('/', 1)[1]}, QRS {PE.size_text(r['size_mv'])}: "
                         f"labelled absences REAL {n.get(RC.REAL, 0)}, UNSURE {n.get(RC.UNSURE, 0)}, NOT "
                         f"{n.get(RC.NOT, 0)}; REAL and UNSURE matched: {got}")
    return lines


def verdict(per: dict, syn: dict, judged: bool) -> tuple:
    """(lines, passed, chosen): passed {version: True, False, or None when not judged}; chosen, the version that
    goes on (the fewest false alerts per 24 h on the new Icentia11k patients among those that pass; ties, the first
    in STEPS), or None."""
    lines = reported(per, syn)
    errors = errors_of(per, syn)
    passed = {}
    for v, title, _ in STEPS:
        sl, checks, missing, have_cinc = step(per, syn, v)
        il, iok, ijudged = pause_bar(per, v)
        checks += [iok, errors == 0]
        lines.append(f"{title}: {BASE} -> {v}")
        lines += ["  " + ln for ln in sl + il]
        lines.append(f"  A. errors (beat model, records, built pauses' stretches): {errors}")
        if not judged or missing or not have_cinc or not ijudged:
            why = ("a quick look" if not judged else "missing: " + ", ".join(missing) if missing
                   else "no CinC true alarms" if not have_cinc
                   else f"now_p alerts on fewer than {MIN_ALERTED} built pauses")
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
        lines.append(f"-> {chosen} goes on once agreed: {what} (of those that pass, the fewest false alerts on the "
                     "new patients)")
    elif all(p is False for p in passed.values()):
        lines.append("-> none passes: everything stays as it is")
    else:
        lines.append("-> not judged")
    return lines, passed, chosen


# ------------------------------------------------------------------ pictures
def ordered_strips(per: dict) -> list:
    """The pictures, most needed first: built pauses a fix missed, REAL labelled alerts lost, UNSURE ones."""
    rows = [st for r in per.values() for st in r.get("strips", [])]
    return sorted(rows, key=lambda st: st["rank"])


def draw(strips: list, out: Path) -> list:
    """PER_PAGE strips to a file (at most MAX_PAGES): the window and a close-up of its gap; the labels under the
    trace, the gap shaded, above it the beats the local check found and each version counted in that window."""
    strips = [s for s in strips if s]
    if not strips:
        return []
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    colours = {"trace": "#333333", "label": "#0072B2", "gap": "#DDDDDD", "judge_local": "#56B4E9",
               "now_p": "#E69F00", "carry_a": "#CC79A7", "carry_g": "#009E73"}
    handles = [Line2D([], [], color=colours[k], lw=2) for k in ("label",) + MARKS] + [Patch(color=colours["gap"])]
    names = ["labelled beats", "found by judge_local"] + [f"counted by {v}" for v in VERSIONS] + ["the gap"]
    out.mkdir(parents=True, exist_ok=True)
    files = []
    for page in range(0, min(len(strips), PER_PAGE * MAX_PAGES), PER_PAGE):
        part = strips[page:page + PER_PAGE]
        tall = 2.8 * len(part) + 0.7
        fig, axes = plt.subplots(len(part), 2, figsize=(15, tall), squeeze=False, gridspec_kw={"width_ratios": [3, 2]})
        for row, st in zip(axes, part):
            x = np.asarray(st["x"], float)
            t0 = st["start"] / FS
            g0, g1 = st["gap"] if st["gap"] else (len(x) // 2, len(x) // 2)
            pad = int(2 * FS)
            for ax, (lo, hi) in zip(row, ((0, len(x)), (max(0, g0 - pad), min(len(x), g1 + pad)))):
                k = np.arange(lo, hi)
                ax.plot(t0 + k / FS, x[lo:hi], color=colours["trace"], lw=0.7)
                if st["gap"]:
                    ax.axvspan(t0 + g0 / FS, t0 + g1 / FS, color=colours["gap"], zorder=0)
                top, bot = float(np.max(x[lo:hi])), float(np.min(x[lo:hi]))
                h = max(top - bot, 1e-6)
                p = np.asarray(st["ann"], float)
                p = p[(p >= lo) & (p < hi)]
                ax.vlines(t0 + p / FS, bot - 0.12 * h, bot - 0.04 * h, color=colours["label"], lw=1.4)
                for i, m in enumerate(MARKS):
                    if m not in st["marks"]:
                        continue
                    p = np.asarray(st["marks"][m], float)
                    p = p[(p >= lo) & (p < hi)]
                    y0 = top + (0.06 + 0.1 * i) * h
                    ax.vlines(t0 + p / FS, y0, y0 + 0.08 * h, color=colours[m], lw=1.4)
                ax.set_ylim(bot - 0.2 * h, top + (0.1 + 0.1 * len(MARKS)) * h)
                ax.set_ylabel("mV", fontsize=8)
                ax.tick_params(labelsize=7)
            row[0].set_title(st["title"], fontsize=8, loc="left")
            row[1].set_title("close up", fontsize=8, loc="left")
        for ax in axes[-1]:
            ax.set_xlabel("s in the record", fontsize=8)
        fig.legend(handles, names, loc="upper center", ncol=len(names), frameon=False, fontsize=8)
        fig.tight_layout(rect=(0, 0, 1, 1 - 0.7 / tall))
        f = out / f"page_{page // PER_PAGE + 1}.png"
        fig.savefig(f, dpi=110)
        plt.close(fig)
        files.append(str(f))
    return files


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
        print(f"no {e}: the selections of the seven earlier runs say which patients are not new. Run their "
              "--download-only first (beat_check_more, memory_trust_eval, memory_carry_eval, p_wave_eval, "
              "carry_fix_eval, template_guard_eval, real_check_eval).")
        return 1
    except BM.Transient as e:
        print(f"PhysioNet could not be reached ({e}). What was fetched is kept; run the same command again.")
        return 1
    size = sum(f.stat().st_size for p in sel["accepted"]
               for f in (a.extra / "icentia11k" / BM.rel(p)).parent.glob(f"{p}_s00.*"))
    print(f"  new Icentia11k patients: {len(sel['accepted'])} of {n_ic} ({size / 1e6:.0f} MB in {a.extra}), after "
          f"the {sel['left_out']} the seven earlier runs took or skipped; by split {sel['split']}; skipped "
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

    syn = TG.synthetic(BC.segmenter(a.beat_ckpt))
    per, notes = {}, []
    run_jobs("cinc_job", [(str(p), a.gate_ckpt, a.beat_ckpt) for p in cinc], a.workers, per, notes, t0)
    jobs = ([("icentia_new", "icentia11k", f"{p}_s00", a.extra, a.gate_ckpt, a.beat_ckpt, i, True)
             for i, p in enumerate(sel["accepted"])]
            + [("edb", "edb", n, a.raw, a.gate_ckpt, a.beat_ckpt, i, True) for i, n in enumerate(src["edb"])]
            + [("fantasia", "fantasia", n, a.raw, a.gate_ckpt, a.beat_ckpt, i, True)
               for i, n in enumerate(src["fantasia"])]
            + [("icentia_seen", "icentia11k", f"{p}_s00", a.extra, a.gate_ckpt, a.beat_ckpt, 0, False)
               for p in seen_recs])
    run_jobs("record_job", jobs, a.workers, per, notes, t0)
    lines, passed, chosen = verdict(per, syn, judged)
    print("\nTHE MEMORY THAT GOES ON, TESTED AGAIN: REAL PAUSES BY THE LOCAL CHECK, AND TRUE PAUSES BUILT INTO THE "
          "PATIENTS' OWN RECORDINGS\n" + "\n".join(lines))
    if notes:
        print("  records not run: " + "; ".join(notes))
    a.out.mkdir(parents=True, exist_ok=True)
    path = a.out / OUT_FILE
    keep = {k: {kk: vv for kk, vv in r.items() if kk != "strips"} for k, r in per.items()}
    result = {"lines": lines, "passed": passed, "chosen": chosen, "judged": judged, "beat_ckpt": str(a.beat_ckpt),
              "beat_caches_here": cache_files, "icentia_new": sel["accepted"], "icentia_split": sel["split"],
              "icentia_skipped": sel["skipped"], "edb": src["edb"], "fantasia": src["fantasia"], "seen": seen_recs,
              "pooled": {tag: pooled(per, tag) for tag, _ in SOURCES}, "pauses": pause_tally(per),
              "guard": {tag: TG.guard_stats(per, tag) for tag, _ in SOURCES + (("cinc", ""),)},
              "cinc": TG.pooled_cinc(per), "synthetic": syn, "records": keep, "notes": notes, "pictures": []}
    path.write_text(json.dumps(result, indent=1, default=float))           # kept even if the drawing fails
    result["pictures"] = draw(ordered_strips(per), a.out / PIC_DIR)
    path.write_text(json.dumps(result, indent=1, default=float))
    print(f"\n{time.time() - t0:.0f} s; results in {path}; pictures: {', '.join(result['pictures']) or 'none'}",
          flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
