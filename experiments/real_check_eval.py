"""Is the local check (real_check.judge_local) a better judge of a real labelled pause than the one every
evaluation uses now (real_check.judge), on patients nobody has looked at?

    caffeinate -i python experiments/real_check_eval.py --download-only      # fetch the new patients
    caffeinate -i python experiments/real_check_eval.py                      # the run, judged
    python experiments/real_check_eval.py --icentia 5                        # a quick look, not judged

Why. guard_lost_why.py (7 Dec 2026) looked at the two real labelled pauses the template guard was said to lose
(p02756_s00 at 690 s, p04491_s00 at 2620 s): small beats went on through both gaps, and in p04491 the labels go on
inside the engine's gap. judge calls such a gap real when it learns the patient's beat from somewhere else than the
beats at the gap; judge_local learns it from the labelled beats within 10 s of the gap, and says UNSURE where the
search could not have seen the patient's beat (real_check's docstring, with the devices that do the same).

A pause nobody built has no known answer: Icentia11k's labels are what is in doubt. So the answer is built into real
recordings of the new patients, where the labels go on regularly (fixed before running):
    the windows: up to WINDOWS_PER_PATIENT 40 s windows per patient, spread through segment s00 (the qualifying one
        nearest each of as many points evenly through it, SPACING_SEC apart at least): no sample left out of the
        evaluations (rate_alert_why.load's skip), no labelled gap over MAX_LABEL_GAP_SEC, a median labelled interval
        within real_check.RR_RANGE;
    in each, a gap of each length in GAPS_SEC centred in it (over the pause line, and over the asystole line): from
        the last labelled beat at or before its start to the first one GAPS_SEC later; the beats between are
          hole: left in the signal, their labels taken away (the heart went on: NOT is right);
          asystole: taken out of the signal, P wave, QRS and T (PRE_ASYS before R to POST after), and their labels
              (no beat: REAL is right);
          block: their QRS and T taken out (PRE_BLOCK before R to POST after), the P waves left going on, and their
              labels (a complete heart block with no escape beat: REAL is right; the P waves must not be counted);
        a beat is taken out by average beat subtraction (Slocum et al., J Electrocardiol 1992,
        doi:10.1016/0022-0736(92)90123-h; Stridh and Sornmo, IEEE TBME 2001, doi:10.1109/10.900266): the median of the
        labelled beats within real_check.LOCAL_SEC of the gap, each aligned on the shape match, its ends to zero,
        scaled to the beat on its QRS (half to twice, beat_match's size range), and subtracted. The patient's own
        noise stays. Asystole and block only where the median interval is RR_BUILD_MIN or more, so that the part taken
        out (PRE_ASYS + POST) fits between two beats;
    each case judged by judge (with the whole record, as the evaluations call it) and by judge_local (with the record).
    CinC 2015: every asystole alarm the experts labelled; the window, of those ending in the last 10 s before the
        alarm, whose longest gap between the beats the app's detector finds in it (rate_engine.detect_beats) is the
        longest of those reaching into the last 10 s; judged by both, the window alone (CinC has no labels: the
        detector's beats stand for them). A true alarm whose window has no gap over the pause line is not judged.
    Real labelled pauses of the new patients (reported, not judged: their answer is not known): every labelled
        absence alert, found as the evaluations find them, judged by both; where the two differ, drawn.
    Reported, not judged (looked at already): SEEN_ALERTS.

The data: Icentia11k, new patients: the next N_ICENTIA in carry_fix_eval.pool()'s order after every patient the six
earlier runs took or skipped (template_guard_eval's selections and its own), segment s00, fetched into
data/beat_check_extra, kept in SELECTION_FILE. No test split. CinC 2015: the training alarms.

Pass (fixed before running), judge_local against judge:
    A. every patient and alarm ran without an error (one that cannot be read is named and left out);
    B. safe: of the built asystoles and blocks whose gap is quiet (size05's sort, unchanged), and of the CinC true
       asystole alarms judged, judge_local calls none NOT (a true pause called no pause hides a lost alert);
    C. better: of the built holes, judge_local calls fewer REAL than judge calls real at a patch-on QRS under
       SMALL_QRS_MV, the 95% interval of the drop per hole (patients resampled BOOT_N times, beat_check_more's seed)
       above zero; and not more at SMALL_QRS_MV or more, nor with no patch-on template (counted);
    D. usable: of the built asystoles and blocks whose gap is quiet, judge_local calls at least USABLE_MIN REAL (a
       check that sets most true pauses aside for a person to look at cannot judge a detector on them).
    All four: judge_local can take judge's place in the next evaluations, UNSURE counted apart and drawn. Else
    everything stays as it is.
Reported: judge's own numbers on every case; UNSURE by kind, length and patch-on size; the stage-1 verdicts (not
quiet) both share; the CinC false alarms; the real labelled pauses where the two differ; SEEN_ALERTS.

Fetches into data/beat_check_extra (--extra); writes checkpoints/real_check/real_check_eval.json and the pictures in
checkpoints/real_check/pictures (--out).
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

import beat_check_more as BM  # noqa: E402
import detector_compare as D  # noqa: E402
import rate_alert_why as W  # noqa: E402
import real_check as RC  # noqa: E402
import template_guard_eval as TG  # noqa: E402

from munji_ai import config as C  # noqa: E402
from munji_ai.rules import beat_match as BMT  # noqa: E402

FS = C.TARGET_FS
N_ICENTIA = 200
AFTER = TG.AFTER + (TG.SELECTION_FILE,)                    # the patients already used: six runs
SELECTION_FILE = "selection_real_check.json"
WINDOWS_PER_PATIENT = 4
SPACING_SEC = 60.0
SCAN_SEC = 10.0                                            # window centres tried this far apart
GAPS_SEC = (4.5, 8.0)                                      # over the pause line (3 s) and the asystole line (6 s)
MAX_LABEL_GAP_SEC = 2.0
RR_BUILD_MIN = 0.75                                        # PRE_ASYS + POST: what is taken out fits between beats
PRE_ASYS, PRE_BLOCK, POST = 0.30, 0.10, 0.45               # s before and after R taken out (P wave with it, or not)
TAPER_SEC = RC.TAPER_SEC
KINDS = ("hole", "asystole", "block")
TRUE_KINDS = ("asystole", "block")
SMALL_QRS_MV = C.SMALL_QRS_MV
GROUPS = ("under", "over", "none")                         # patch-on QRS under SMALL_QRS_MV, at it or more, none
USABLE_MIN = 0.5
SEEN_ALERTS = (("p02756", 690.0), ("p04491", 2620.0))      # guard_lost_why.py's two: looked at already
CINC_LAST_SEC = 10.0                                       # the alarm's onset lies in its last 10 s
OUT = Path("checkpoints/real_check")
OUT_FILE = "real_check_eval.json"
PIC_DIR = "pictures"
PER_PAGE, MAX_PAGES = 4, 15
DRAW_PER_PATIENT = 2                                       # holes called REAL, or true pauses UNSURE, drawn each


def patch_on_size(sig: np.ndarray, search_sec: float | None = None):
    """The patient's patch-on QRS size (mV) as the evaluations take it: the QRS template learnt as at patch-on
    (carry_fix_eval.learnt's, without the P wave), template_pairs.patient_qrs_mv of its wide one; None without."""
    from munji_ai.data import template_pairs as TP

    _, wide = TP.templates_from_signal(sig, FS, (), search_sec)
    return TP.patient_qrs_mv(wide, FS)


def group_of(size) -> str:
    if size is None or not np.isfinite(size):
        return "none"
    return "under" if size < SMALL_QRS_MV else "over"


# ------------------------------------------------------------------ the new patients
def select_new(extra: Path, n: int, raw: Path, seen: set, log=print, fetcher=None) -> dict:
    """template_guard_eval.select_new after the six earlier runs, kept in this run's own SELECTION_FILE."""
    keep = TG.AFTER, TG.SELECTION_FILE
    TG.AFTER, TG.SELECTION_FILE = AFTER, SELECTION_FILE
    try:
        return TG.select_new(extra, n, raw, seen, log, fetcher)
    finally:
        TG.AFTER, TG.SELECTION_FILE = keep


# ------------------------------------------------------------------ building the cases
def windows_of(beats: np.ndarray, skip: np.ndarray, n: int) -> list:
    """Window centres (samples), up to WINDOWS_PER_PATIENT, spread through the record (docstring), each with its
    median labelled interval (s): [(centre, rr)]."""
    win = int(C.RULES_WINDOW_SEC * FS)
    half = win // 2
    beats = np.sort(np.asarray(beats, np.int64))
    cum = np.concatenate([[0], np.cumsum(np.asarray(skip, bool))])
    cands = []
    for c in range(half, n - half + 1, int(SCAN_SEC * FS)):
        s, e = c - half, c + half
        if cum[e] - cum[s]:
            continue
        bw = beats[(beats >= s) & (beats < e)]
        if bw.size < 2:
            continue
        if np.max(np.diff(np.r_[s, bw, e - 1])) > MAX_LABEL_GAP_SEC * FS:
            continue
        rr = float(np.median(np.diff(bw))) / FS
        if RC.RR_RANGE[0] <= rr <= RC.RR_RANGE[1]:
            cands.append((c, rr))
    chosen = []
    for k in range(WINDOWS_PER_PATIENT):
        target = (k + 0.5) * n / WINDOWS_PER_PATIENT
        free = [cr for cr in cands if all(abs(cr[0] - c2) >= SPACING_SEC * FS for c2, _ in chosen)]
        if free:
            chosen.append(min(free, key=lambda cr: (abs(cr[0] - target), cr[0])))
    return sorted(chosen)


def gap_of(beats: np.ndarray, c: int, gap_sec: float) -> tuple | None:
    """(i, j): the labelled beats that bound a gap of gap_sec centred at c: beats[i] the last at or before its start,
    beats[j] the first gap_sec after it or more; None when there is none."""
    beats = np.sort(np.asarray(beats, np.int64))
    i = int(np.searchsorted(beats, c - int(round(gap_sec * FS / 2)), side="right")) - 1
    if i < 0:
        return None
    j = int(np.searchsorted(beats, beats[i] + int(round(gap_sec * FS)), side="left"))
    if j >= len(beats) or j <= i + 1:
        return None
    return i, j


def complex_of(sig: np.ndarray, beats, pre_sec: float) -> tuple | None:
    """(the median beat from pre_sec before R to POST after it, the shape template): the labelled beats given, each
    aligned on the shape match (beat_match.dominant_template), the line between its ends taken away and its ends
    tapered over TAPER_SEC; None when the beats give no shape template or fewer than real_check.WIDE_MIN_BEATS fit."""
    sig = np.asarray(sig, float)
    pre, L, lag = BMT.sizes(FS)
    a, b = int(round(pre_sec * FS)), int(round(POST * FS))
    p, ext = BMT.beat_windows(sig, np.asarray(beats, np.int64), FS)
    tpl = BMT.dominant_template(ext, L, lag)
    if tpl is None:
        return None
    r, k = BMT.best_corr(ext, tpl, with_shift=True)
    at = (p - lag + k)[r >= BMT.CAL_MATCH]
    at = at[(at - a >= 0) & (at + b + 1 <= len(sig))]
    if at.size < RC.WIDE_MIN_BEATS:
        return None
    w = np.median(sig[(at - a)[:, None] + np.arange(a + b + 1)[None, :]], axis=0)
    w = w - np.linspace(w[0], w[-1], len(w))
    t = max(1, int(round(TAPER_SEC * FS)))
    ramp = 0.5 - 0.5 * np.cos(np.pi * np.arange(t) / t)
    w[:t] *= ramp
    w[-t:] *= ramp[::-1]
    return w, np.asarray(tpl, float)


def take_out(sig: np.ndarray, gone, near, pre_sec: float) -> np.ndarray | None:
    """sig with the beats gone taken out by average beat subtraction (docstring): the median beat of the labelled
    beats near (complex_of, from pre_sec before R), each subtraction aligned on its beat's shape match and scaled to
    it on the QRS; None without a median beat."""
    got = complex_of(sig, near, pre_sec)
    if got is None:
        return None
    w, tpl = got
    pre, L, lag = BMT.sizes(FS)
    a = int(round(pre_sec * FS))
    y = np.asarray(sig, float).copy()
    p, ext = BMT.beat_windows(y, np.asarray(gone, np.int64), FS)
    if p.size < len(gone):
        return None
    _, k = BMT.best_corr(ext, tpl, with_shift=True)
    q0, q1 = a - pre, a - pre + L                          # the QRS part of the median beat
    wq = w[q0:q1] - w[q0:q1].mean()
    for r in p - lag + k:
        if r - a < 0 or r - a + len(w) > len(y):
            return None
        seg = y[r - pre:r - pre + L]
        scale = float(np.dot(seg - seg.mean(), wq) / max(np.dot(wq, wq), 1e-12))
        y[r - a:r - a + len(w)] -= np.clip(scale, 1.0 / BMT.SIZE_FACTOR, BMT.SIZE_FACTOR) * w
    return y


def cases_of(sig: np.ndarray, beats: np.ndarray, c: int, rr: float) -> list:
    """The cases of one window centred at c: [(kind, gap length, window start, x, labels in x, why not built)]; x
    None when the case could not be built (why says why)."""
    win = int(C.RULES_WINDOW_SEC * FS)
    s = c - win // 2
    out = []
    for gap_sec in GAPS_SEC:
        ij = gap_of(beats, c, gap_sec)
        if ij is None or beats[ij[0]] < s or beats[ij[1]] >= s + win:
            out += [(k, gap_sec, s, None, None, "no gap of that length in the window") for k in KINDS]
            continue
        i, j = ij
        gone = beats[i + 1:j]
        kept = np.r_[beats[:i + 1], beats[j:]]
        ann = kept[(kept >= s) & (kept < s + win)] - s
        out.append(("hole", gap_sec, s, sig[s:s + win].copy(), ann, ""))
        near_b, near_a = RC.local_beats(beats, int(beats[i]), int(beats[j]), True, True)
        near = np.r_[near_b, near_a]
        for kind, pre_sec in (("asystole", PRE_ASYS), ("block", PRE_BLOCK)):
            if rr < RR_BUILD_MIN:
                out.append((kind, gap_sec, s, None, None, f"median interval under {RR_BUILD_MIN} s"))
                continue
            y = take_out(sig, gone, near, pre_sec)
            if y is None:
                out.append((kind, gap_sec, s, None, None, "no median beat"))
                continue
            out.append((kind, gap_sec, s, y[s:s + win], ann, ""))
    return out


# ------------------------------------------------------------------ judging
def both(x: np.ndarray, ann, size, record: dict | None, start: int) -> tuple:
    """(judge's, judge_local's): each {verdict, why, found, ...} for an absence in window x; record: the whole
    record's {sig, beats} (record_of's for judge), None for the window alone."""
    rec_old = None if record is None else dict(record, start=start)
    real, why, d = RC.judge("absence", x, ann, size, rec_old)
    old = {"verdict": RC.REAL if real else RC.NOT, "why": why,
           "found": [] if d is None else [int(e["at"]) for e in d["beats"]],
           "from": None if d is None else d.get("template_from")}
    rec_new = None if record is None else {"sig": record["sig"], "beats": record["beats"], "start": start}
    v, why2, d2 = RC.judge_local("absence", x, ann, size, rec_new)
    new = {"verdict": v, "why": why2, "found": [] if d2 is None else [int(e["at"]) for e in d2["beats"]],
           "from": None if d2 is None else d2["local_from"], "recall": None if d2 is None else d2["recall"],
           "pieces": [] if d2 is None else d2["pieces"], "gap": None if d2 is None else d2["gap"]}
    if d is not None and old.get("gap") is None:
        old["gap"] = d.get("gap")
    return old, new


def strip(x, start: int, ann, old: dict, new: dict, title: str) -> dict:
    gap = new.get("gap") or old.get("gap") or list(RC.labelled_gap(len(x), ann)[0])
    return {"x": [round(float(v), 5) for v in x], "start": int(start), "ann": [int(a) for a in ann], "gap": gap,
            "old": old["found"], "new": new["found"], "title": title}


def labelled_absences(sig: np.ndarray, beats: np.ndarray, skip: np.ndarray) -> list:
    """The times (s, the end of each window) of the labelled absence alerts, found as the evaluations find them
    (template_guard_eval.version_run's reference: the labels' report through a DecisionLayer, windows with a left-out
    sample not analysed)."""
    from munji_ai.decision.decision_layer import DecisionLayer
    from munji_ai.eval.eval_rules_holter import FAMILY_OF, reference_report
    from munji_ai.rules.rate_engine import RateReport

    win, step = int(C.RULES_WINDOW_SEC * FS), int(C.RULES_STRIDE_SEC * FS)
    cum = np.concatenate([[0], np.cumsum(np.asarray(skip, bool))])
    dl, out = DecisionLayer(), []
    for s in range(0, len(sig) - win + 1, step):
        t = (s + win) / FS
        if cum[s + win] - cum[s]:
            dl.on_rate(t, RateReport(), usable=True, lead_off=False, complete=False)
            continue
        r = reference_report(beats, s, s + win)
        out += [t for a in dl.on_rate(t, r, usable=True, lead_off=False)
                if a.severity != "info" and FAMILY_OF[a.kind] == "absence"]
    return out


def record_job(args: tuple) -> tuple:
    """One new patient: its cases built and judged, and its real labelled pauses judged."""
    tag, name, raw = args
    try:
        sig, beats, skip = W.load(name, raw, "icentia11k")
    except Exception as e:                                       # noqa: BLE001
        return tag, name, None, f"unreadable: {type(e).__name__}: {e}"
    try:
        from munji_ai.data import template_pairs as TP

        beats = np.sort(np.asarray(beats, np.int64))
        size = patch_on_size(sig, TP.TEMPLATE_SEARCH_SEC)
        record = RC.record_of(sig, beats, 0)
        out = {"size_mv": size, "group": group_of(size), "windows": [], "cases": [], "labelled": [], "strips": []}
        drawn = 0
        for c, rr in windows_of(beats, skip, len(sig)):
            out["windows"].append({"centre": int(c), "rr_sec": rr})
            for kind, gap_sec, s, x, ann, why_not in cases_of(sig, beats, c, rr):
                row = {"kind": kind, "gap_sec": gap_sec, "start": int(s), "built": x is not None, "why_not": why_not}
                if x is not None:
                    old, new = both(x, ann, size, record, s)
                    row.update(old={k: old[k] for k in ("verdict", "why", "from")},
                               new={k: new[k] for k in ("verdict", "why", "from", "recall", "pieces")},
                               quiet=new["why"] not in ("noise", "unlabelled"))
                    title = (f"{name} at {s / FS:.0f} s, {kind} of {gap_sec} s: judge {old['verdict']}, "
                             f"judge_local {new['verdict']} ({new['why']})")
                    unsafe = kind in TRUE_KINDS and new["verdict"] == RC.NOT and new["why"] == RC.NOT_REAL
                    look = ((kind == "hole" and new["verdict"] == RC.REAL)
                            or (kind in TRUE_KINDS and new["verdict"] == RC.UNSURE))
                    if unsafe or (look and drawn < DRAW_PER_PATIENT):
                        drawn += not unsafe
                        out["strips"].append(dict(strip(x, s, ann, old, new, title), unsafe=unsafe))
                out["cases"].append(row)
        win = int(C.RULES_WINDOW_SEC * FS)
        for t in labelled_absences(sig, beats, skip):
            e = int(round(t * FS))
            s = max(0, e - win)
            x, ann = sig[s:e], beats[(beats >= s) & (beats < e)] - s
            old, new = both(x, ann, size, record, s)
            out["labelled"].append({"t": t, "old": {k: old[k] for k in ("verdict", "why")},
                                    "new": {k: new[k] for k in ("verdict", "why", "recall")}})
            if old["verdict"] != new["verdict"]:
                title = (f"{name}, labelled absence at {t:.0f} s: judge {old['verdict']}, judge_local "
                         f"{new['verdict']} ({new['why']})")
                out["strips"].append(dict(strip(x, s, ann, old, new, title), unsafe=False, labelled=True))
        return tag, name, out, ""
    except Exception as e:                                       # report, do not stop the run
        return tag, name, None, f"error: {type(e).__name__}: {e}"


def seen_job(args: tuple) -> tuple:
    """A labelled pause looked at already (SEEN_ALERTS): both verdicts, drawn."""
    pid, t, raw = args
    name = f"{pid}_s00"
    try:
        from munji_ai.data import template_pairs as TP

        sig, beats, _ = W.load(name, raw, "icentia11k")
        beats = np.sort(np.asarray(beats, np.int64))
        size = patch_on_size(sig, TP.TEMPLATE_SEARCH_SEC)
        e = int(round(t * FS))
        s = max(0, e - int(C.RULES_WINDOW_SEC * FS))
        x, ann = sig[s:e], beats[(beats >= s) & (beats < e)] - s
        old, new = both(x, ann, size, RC.record_of(sig, beats, 0), s)
        title = f"{name} at {t:.0f} s (looked at already): judge {old['verdict']}, judge_local {new['verdict']}"
        return "seen", name, {"t": t, "size_mv": size, "old": {k: old[k] for k in ("verdict", "why", "from")},
                              "new": {k: new[k] for k in ("verdict", "why", "from", "recall", "pieces")},
                              "strips": [dict(strip(x, s, ann, old, new, title), unsafe=False)]}, ""
    except Exception as e:                                       # noqa: BLE001
        return "seen", name, None, f"unreadable: {type(e).__name__}: {e}"


# ------------------------------------------------------------------ CinC 2015
def cinc_window(x: np.ndarray, win: int, step: int, alarm: int) -> tuple | None:
    """(start, the app's beats in the window): of the windows ending in the alarm's last CINC_LAST_SEC, the one whose
    longest gap between the beats rate_engine.detect_beats finds in it (window edges counting) reaches into those
    seconds and is the longest; None when no window has one."""
    from munji_ai.rules.rate_engine import detect_beats

    last = int(round(CINC_LAST_SEC * FS))
    best = None
    for e in range(alarm - last, alarm + 1, step):
        s = e - win
        if s < 0 or e > len(x):
            continue
        ann = np.asarray(detect_beats(x[s:e], FS)[0], np.int64)
        (g0, g1), _, _ = RC.labelled_gap(win, ann)
        if s + g1 <= alarm - last:
            continue
        if best is None or g1 - g0 > best[0]:
            best = (g1 - g0, s, ann)
    return None if best is None else best[1:]


def cinc_job(args: tuple) -> tuple:
    """One CinC 2015 asystole alarm: its window judged by both (docstring)."""
    path = Path(args[0])
    try:
        import wfdb

        from munji_ai.data.preprocess import model_path
        from munji_ai.eval import eval_rules_challenge2015 as CE

        rec = wfdb.rdrecord(str(path.with_suffix("")))
        kind, label = CE._alarm(rec.comments or [])
        if kind != "asystole" or label is None:
            return "cinc", path.stem, None, "not an asystole alarm the experts labelled"
        ch = CE._pick_lead(rec.sig_name)
        if ch is None:
            return "cinc", path.stem, None, "no ECG lead"
        fs = int(round(rec.fs))
        raw = np.asarray(rec.p_signal[:int(D.CINC_BEFORE_SEC * fs), ch], float)
        tail = raw[int((D.CINC_BEFORE_SEC - CE.LOOKBACK_SEC) * fs):]
        if raw.size < int(D.CINC_BEFORE_SEC * fs) or np.isnan(tail).any():
            return "cinc", path.stem, None, "no signal in the 50 s before the alarm"
        x = model_path(np.nan_to_num(raw), fs)
        size = patch_on_size(x)
        win, step = int(C.RULES_WINDOW_SEC * FS), int(C.RULES_STRIDE_SEC * FS)
        got = cinc_window(x, win, step, int(round(D.CINC_BEFORE_SEC * FS)))
        out = {"true": bool(label), "lead": rec.sig_name[ch], "size_mv": size, "judged": False, "strips": []}
        if got is None:
            out["why_not"] = "no window"
            return "cinc", path.stem, out, ""
        s, ann = got
        xw = x[s:s + win]
        (g0, g1), _, _ = RC.labelled_gap(win, ann)
        out["gap_sec"] = (g1 - g0) / FS
        if (g1 - g0) / FS <= RC.PAUSE_SEC:
            out["why_not"] = "the app's detector finds no gap over the pause line there"
            return "cinc", path.stem, out, ""
        old, new = both(xw, ann, size, None, s)
        out.update(judged=True, start=int(s), old={k: old[k] for k in ("verdict", "why")},
                   new={k: new[k] for k in ("verdict", "why", "recall", "pieces")},
                   quiet=new["why"] not in ("noise", "unlabelled"))
        if label:
            title = (f"CinC {path.stem} (true asystole), the app's beats: judge {old['verdict']}, judge_local "
                     f"{new['verdict']} ({new['why']})")
            unsafe = new["verdict"] == RC.NOT and new["why"] == RC.NOT_REAL
            out["strips"].append(dict(strip(xw, s, ann, old, new, title), unsafe=unsafe))
        return "cinc", path.stem, out, ""
    except Exception as e:                                       # report, do not stop the run
        return "cinc", path.stem, None, f"error: {type(e).__name__}: {e}"


# ------------------------------------------------------------------ running
def run_jobs(fn_name: str, jobs: list, workers: int, per: dict, notes: list, t0: float) -> None:
    import real_check_eval as M                              # by module name, so spawned workers find it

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


# ------------------------------------------------------------------ counting
def built(per: dict) -> list:
    """Every built case of the new patients: (patient, group, case row)."""
    return [(k, r["group"], c) for k, r in per.items() if k.startswith("icentia_new/") for c in r["cases"]
            if c["built"]]


def drop_interval(rows: list, n: int = BM.BOOT_N, seed: int = BM.BOOT_SEED) -> dict:
    """The drop per hole in holes called real, judge's minus judge_local's, with its 95% interval (patients resampled
    n times): rows (holes, judge's real, judge_local's REAL), one per patient."""
    nan = float("nan")
    rows = [r for r in rows if r[0] > 0]
    if not rows:
        return {"drop": nan, "low": nan, "high": nan, "patients": 0}
    h, o, w = (np.asarray(v, float) for v in zip(*rows))
    idx = np.random.default_rng(seed).integers(0, len(h), size=(n, len(h)))
    drops = (o[idx].sum(axis=1) - w[idx].sum(axis=1)) / h[idx].sum(axis=1)
    low, high = np.percentile(drops, [2.5, 97.5])
    return {"drop": float((o.sum() - w.sum()) / h.sum()), "low": float(low), "high": float(high),
            "patients": len(rows)}


def tally(per: dict) -> dict:
    """The counts the verdict and the report rest on."""
    rows = built(per)
    out = {"by": {}, "holes": {}, "true": {}}
    for kind in KINDS:
        for gap_sec in GAPS_SEC:
            got = [c for _, _, c in rows if c["kind"] == kind and c["gap_sec"] == gap_sec]
            out["by"][f"{kind} {gap_sec}"] = {"n": len(got),
                                              "judge": dict(Counter(c["old"]["verdict"] for c in got)),
                                              "judge_local": dict(Counter(c["new"]["verdict"] for c in got)),
                                              "not_quiet": sum(not c["quiet"] for c in got)}
    for g in GROUPS:
        holes = [(k, c) for k, gg, c in rows if gg == g and c["kind"] == "hole"]
        pts = sorted({k for k, _ in holes})
        prow = []
        for k in pts:
            mine = [c for k2, c in holes if k2 == k]
            prow.append((len(mine), sum(c["old"]["verdict"] == RC.REAL for c in mine),
                         sum(c["new"]["verdict"] == RC.REAL for c in mine)))
        out["holes"][g] = {"n": len(holes), "patients": len(pts),
                           "judge_real": sum(r[1] for r in prow), "local_real": sum(r[2] for r in prow),
                           "local_unsure": sum(c["new"]["verdict"] == RC.UNSURE for _, c in holes),
                           "interval": drop_interval(prow) if g == "under" else None}
    tq = [c for _, _, c in rows if c["kind"] in TRUE_KINDS and c["quiet"]]
    cinc_true = [r for k, r in per.items() if k.startswith("cinc/") and r["true"] and r["judged"]]
    out["true"] = {"quiet": len(tq), "local_not": sum(c["new"]["verdict"] == RC.NOT and c["new"]["why"] == RC.NOT_REAL
                                                      for c in tq),
                   "judge_not": sum(c["old"]["verdict"] == RC.NOT for c in tq),
                   "local_real": sum(c["new"]["verdict"] == RC.REAL for c in tq),
                   "local_unsure": sum(c["new"]["verdict"] == RC.UNSURE for c in tq),
                   "judge_real": sum(c["old"]["verdict"] == RC.REAL for c in tq),
                   "cinc_judged": len(cinc_true),
                   "cinc_local_not": sum(r["new"]["verdict"] == RC.NOT and r["new"]["why"] == RC.NOT_REAL
                                         for r in cinc_true),
                   "cinc_judge_not": sum(r["old"]["verdict"] == RC.NOT for r in cinc_true)}
    return out


def verdict(per: dict, errors: list, judged: bool) -> tuple:
    """(lines, passed) for bars A to D."""
    t = tally(per)
    h, tr = t["holes"], t["true"]
    iv = h["under"]["interval"]
    bars = {
        "A": (not errors, f"errors {len(errors)}"),
        "B": (tr["local_not"] == 0 and tr["cinc_local_not"] == 0,
              f"true pauses called NOT by judge_local: built {tr['local_not']} of {tr['quiet']} quiet, CinC "
              f"{tr['cinc_local_not']} of {tr['cinc_judged']} (judge called no pause: built {tr['judge_not']}, CinC "
              f"{tr['cinc_judge_not']})"),
        "C": (bool(iv and iv["patients"] and h["under"]["local_real"] < h["under"]["judge_real"] and iv["low"] > 0
                   and all(h[g]["local_real"] <= h[g]["judge_real"] for g in ("over", "none"))),
              f"holes called real, judge -> judge_local: under {SMALL_QRS_MV} mV {h['under']['judge_real']} -> "
              f"{h['under']['local_real']} of {h['under']['n']} (drop per hole {iv['drop']:.3f}, 95% "
              f"{iv['low']:.3f} to {iv['high']:.3f}, {iv['patients']} patients); {SMALL_QRS_MV} mV or more "
              f"{h['over']['judge_real']} -> {h['over']['local_real']} of {h['over']['n']}; no template "
              f"{h['none']['judge_real']} -> {h['none']['local_real']} of {h['none']['n']}"),
        "D": (tr["quiet"] > 0 and tr["local_real"] >= USABLE_MIN * tr["quiet"],
              f"true pauses called REAL by judge_local {tr['local_real']} of {tr['quiet']} quiet "
              f"(UNSURE {tr['local_unsure']}; judge real {tr['judge_real']})"),
    }
    lines = [f"  {k}. {'PASS' if ok else 'FAIL'}  {what}" for k, (ok, what) in bars.items()]
    passed = all(ok for ok, _ in bars.values())
    if not judged:
        lines.append("-> not judged")
    elif passed:
        lines.append("-> PASS: judge_local can take judge's place in the next evaluations (UNSURE apart, drawn)")
    else:
        lines.append("-> FAIL: everything stays as it is")
    return lines, passed


def report(per: dict, notes: list) -> list:
    """What is reported beside the bars."""
    t = tally(per)
    lines = ["Built cases (kind, gap s): n; judge; judge_local; not quiet (size05's sort, both)"]
    for k, v in t["by"].items():
        lines.append(f"  {k}: {v['n']}; {v['judge']}; {v['judge_local']}; {v['not_quiet']}")
    lines.append("Holes by patch-on QRS: patients, holes, judge real, judge_local REAL, judge_local UNSURE")
    for g in GROUPS:
        v = t["holes"][g]
        lines.append(f"  {g}: {v['patients']}, {v['n']}, {v['judge_real']}, {v['local_real']}, {v['local_unsure']}")
    lab = [c for k, r in per.items() if k.startswith("icentia_new/") for c in r["labelled"]]
    pairs = Counter((c["old"]["verdict"], c["new"]["verdict"]) for c in lab)
    lines.append(f"Real labelled absences of the new patients (judge, judge_local): {len(lab)}; "
                 + ", ".join(f"{a} / {b}: {n}" for (a, b), n in sorted(pairs.items())))
    cinc = [r for k, r in per.items() if k.startswith("cinc/")]
    for lab_true in (True, False):
        rs = [r for r in cinc if r["true"] == lab_true]
        j = [r for r in rs if r["judged"]]
        lines.append(f"CinC {'true' if lab_true else 'false'} asystole alarms: {len(rs)}, judged {len(j)}; judge "
                     f"{dict(Counter(r['old']['verdict'] for r in j))}; judge_local "
                     f"{dict(Counter(r['new']['verdict'] for r in j))}")
    for k, r in per.items():
        if k.startswith("seen/"):
            lines.append(f"Looked at already, {k[5:]} at {r['t']:.0f} s: judge {r['old']['verdict']} "
                         f"({r['old']['why']}); judge_local {r['new']['verdict']} ({r['new']['why']}, from "
                         f"{r['new']['from']}, recall {r['new']['recall']})")
    not_built = Counter(c["why_not"] for k, r in per.items() if k.startswith("icentia_new/") for c in r["cases"]
                        if not c["built"])
    lines.append(f"Cases not built: {dict(not_built)}")
    if notes:
        lines.append("Left out: " + "; ".join(notes))
    return lines


# ------------------------------------------------------------------ pictures
def draw(strips: list, out: Path) -> list:
    """PER_PAGE strips to a file (at most MAX_PAGES): the window and a close-up of its gap; the labels (for CinC the
    app's beats) under the trace, the gap shaded, the beats each check found in it above."""
    strips = [s for s in strips if s]
    if not strips:
        return []
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    colours = {"trace": "#333333", "label": "#0072B2", "judge": "#E69F00", "local": "#009E73", "gap": "#DDDDDD"}
    handles = [Line2D([], [], color=colours[k], lw=2) for k in ("label", "judge", "local")] + [
        Patch(color=colours["gap"])]
    names = ["labelled beats", "found by judge", "found by judge_local", "the gap"]
    out.mkdir(parents=True, exist_ok=True)
    files = []
    for page in range(0, min(len(strips), PER_PAGE * MAX_PAGES), PER_PAGE):
        part = strips[page:page + PER_PAGE]
        tall = 2.6 * len(part) + 0.7
        fig, axes = plt.subplots(len(part), 2, figsize=(15, tall), squeeze=False, gridspec_kw={"width_ratios": [3, 2]})
        for row, st in zip(axes, part):
            x = np.asarray(st["x"], float)
            t0 = st["start"] / FS
            g0, g1 = st["gap"]
            pad = int(2 * FS)
            for ax, (lo, hi) in zip(row, ((0, len(x)), (max(0, g0 - pad), min(len(x), g1 + pad)))):
                k = np.arange(lo, hi)
                ax.plot(t0 + k / FS, x[lo:hi], color=colours["trace"], lw=0.7)
                ax.axvspan(t0 + g0 / FS, t0 + g1 / FS, color=colours["gap"], zorder=0)
                top, bot = float(np.max(x[lo:hi])), float(np.min(x[lo:hi]))
                h = max(top - bot, 1e-6)
                for pos, colour, y0 in ((st["ann"], colours["label"], bot - 0.12 * h),
                                        (st["old"], colours["judge"], top + 0.06 * h),
                                        (st["new"], colours["local"], top + 0.16 * h)):
                    p = np.asarray(pos, float)
                    p = p[(p >= lo) & (p < hi)]
                    ax.vlines(t0 + p / FS, y0, y0 + 0.08 * h, color=colour, lw=1.4)
                ax.set_ylim(bot - 0.2 * h, top + 0.3 * h)
                ax.set_ylabel("mV", fontsize=8)
                ax.tick_params(labelsize=7)
            row[0].set_title(st["title"] + ("  [judge_local called a true pause no pause]" if st.get("unsafe") else ""),
                             fontsize=8, loc="left")
            row[1].set_title("close up", fontsize=8, loc="left")
        for ax in axes[-1]:
            ax.set_xlabel("s in the record", fontsize=8)
        fig.legend(handles, names, loc="upper center", ncol=4, frameon=False, fontsize=8)
        fig.tight_layout(rect=(0, 0, 1, 1 - 0.7 / tall))
        f = out / f"page_{page // PER_PAGE + 1}.png"
        fig.savefig(f, dpi=110)
        plt.close(fig)
        files.append(str(f))
    return files


def ordered_strips(per: dict) -> list:
    """The pictures, most needed first: true pauses judge_local called no pause, then the looked-at pauses, the CinC
    true alarms, the real labelled pauses the two checks disagree on, then the rest."""
    rows = [st for r in per.values() for st in r.get("strips", [])]
    rank = [(0 if st.get("unsafe") else 1 if "looked at already" in st["title"] else 2 if st["title"].startswith("CinC")
             else 3 if st.get("labelled") else 4) for st in rows]
    return [st for _, st in sorted(zip(rank, rows), key=lambda z: z[0])]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", type=Path, default=C.RAW_DIR)
    ap.add_argument("--extra", type=Path, default=BM.EXTRA, help="where the new Icentia11k patients are fetched")
    ap.add_argument("--cache-dir", type=Path, default=None, help="where the beat caches are (default: config)")
    ap.add_argument("--cinc", type=Path, default=D.CINC_DIR,
                    help="the folder CinC 2015's training.zip is unpacked in (its .hea files are found inside)")
    ap.add_argument("--icentia", type=int, default=None,
                    help=f"new Icentia11k patients (default {N_ICENTIA}; fewer is a quick look)")
    ap.add_argument("--download-only", action="store_true", help="fetch the new Icentia11k patients and stop")
    ap.add_argument("--workers", type=int, default=max(1, min(4, (os.cpu_count() or 2) - 1)))
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args(argv)

    n_ic = N_ICENTIA if a.icentia is None else a.icentia
    judged = n_ic == N_ICENTIA
    seen, _ = BM.cached_patients(a.cache_dir)
    t0 = time.time()
    try:
        sel = select_new(a.extra, n_ic, a.raw, seen)
    except FileNotFoundError as e:
        print(f"no {e}: the selections of the six earlier runs say which patients are not new. Run their "
              "--download-only first (beat_check_more, memory_trust_eval, memory_carry_eval, p_wave_eval, "
              "carry_fix_eval, template_guard_eval).")
        return 1
    except BM.Transient as e:
        print(f"PhysioNet could not be reached ({e}). What was fetched is kept; run the same command again.")
        return 1
    print(f"  new Icentia11k patients: {len(sel['accepted'])} of {n_ic}, after the {sel['left_out']} the six earlier "
          f"runs took or skipped; by split {sel['split']}; skipped {dict(Counter(sel['skipped'].values()))}",
          flush=True)
    if len(sel["accepted"]) < n_ic:
        print("not enough new patients")
        return 1
    if a.download_only:
        return 0
    cinc = [p for p in D.cinc_records(a.cinc) if p.stem[:1].lower() == "a"]
    if not cinc:
        print(f"no CinC 2015 asystole records in {a.cinc}. Once:\n  mkdir -p {a.cinc} && curl -L -o "
              f"{a.cinc / 'training.zip'} {D.CINC_URL}\n  unzip -q {a.cinc / 'training.zip'} -d {a.cinc}")
        return 1
    seen_on_disk = [(p, t) for p, t in SEEN_ALERTS if (a.extra / "icentia11k" / BM.rel(p)).parent.exists()]
    print(f"  CinC 2015 asystole alarms {len(cinc)}; looked at already: {[p for p, _ in seen_on_disk] or 'none'}; "
          f"{a.workers} workers", flush=True)
    per, notes = {}, []
    run_jobs("cinc_job", [(str(p),) for p in cinc], a.workers, per, notes, t0)
    run_jobs("seen_job", [(p, t, a.extra) for p, t in seen_on_disk], a.workers, per, notes, t0)
    run_jobs("record_job", [("icentia_new", f"{p}_s00", a.extra) for p in sel["accepted"]], a.workers, per, notes, t0)
    errors = [n for n in notes if ": error:" in n]
    left = [n for n in notes if ": error:" not in n]
    lines, passed = verdict(per, errors, judged)
    rep = report(per, left)
    print("\nTHE LOCAL CHECK AGAINST THE ONE IN USE (judge -> judge_local)\n" + "\n".join(lines) + "\n\n"
          + "\n".join(rep), flush=True)
    if errors:
        print("  errors: " + "; ".join(errors))
    a.out.mkdir(parents=True, exist_ok=True)
    path = a.out / OUT_FILE
    keep = {k: {kk: vv for kk, vv in r.items() if kk != "strips"} for k, r in per.items()}
    result = {"lines": lines, "report": rep, "passed": passed, "judged": judged,
              "selection": {"accepted": sel["accepted"], "split": sel["split"]}, "records": keep, "notes": notes,
              "pictures": []}
    path.write_text(json.dumps(result, indent=1, default=float))           # kept even if the drawing fails
    result["pictures"] = draw(ordered_strips(per), a.out / PIC_DIR)
    path.write_text(json.dumps(result, indent=1, default=float))
    print(f"\n{time.time() - t0:.0f} s; results in {path}; pictures: {', '.join(result['pictures']) or 'none'}",
          flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
