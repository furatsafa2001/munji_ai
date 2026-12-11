"""Is a labelled pause real? size05_real_eval's check, then the patient's own beat looked for inside the gap.

    import real_check as RC
    real, why = RC.is_real(family, x, ann, size)        # as size05_real_eval.is_real
    real, why, d = RC.judge(family, x, ann, size)       # and what the search found (look)
    record = RC.record_of(sig, beats, start)            # the whole record, for a template the window cannot give
    real, why, d = RC.judge(family, x, ann, size, record)
    verdict, why, d = RC.judge_local(family, x, ann, size)   # REAL, NOT or UNSURE: the local check, in use

Why. carry_lost_why.py (5 Dec 2026) showed that most of the real labelled pauses MEMORY_CARRY lost on new
Icentia11k patients were no pauses: the heart went on, at the same rate and with the same shape, where the labels
stop (p02795_s00, p09192_s00 and p10911_s00 plainly). size05_real_eval.is_real took them for real because it calls
a gap quiet under 0.5 mV peak to peak (config.ABSENCE_MAX_PTP_MV), and these patients' beats are smaller than that.

What it adds. A gap size05_real_eval.is_real calls a real absence is searched again for the patient's own beat, the
way loop recorders check a pause before they keep it: Medtronic searches the gap again with a second, more
sensitive sense and drops the pause when the beats it finds leave it shorter than the pause line (US 2021/0267528
A1), and Boston Scientific checks a pause for a weak R wave before keeping it (Richards 2025). Here:
  - the patient's beat, two ways, from the window's labelled beats: the shape (beat_match.dominant_template, R +/-
    100 ms: one main shape, held by 60% of them at a correlation of 0.90 or more), and the wide span (100 ms before
    to 250 ms after R, so the T wave counts too: template_wct's, the median of the beats that match the shape at
    0.90, aligned as it aligned them, from 3 of them). When the window's labelled beats give none (noise around the
    gap: 30 of the 41 pauses real_recount.py kept on 5 Dec), and the whole record is given, both are taken from the
    record's 10 s stretch nearest the gap that beat_match's patch-on calibration accepts (beat_match.calibrations:
    stretches counted from the record's start, a rate of 40 to 100 bpm from 6 labelled beats or more, one main
    shape), the gap left out. Still none: the verdict is kept (too little to judge). A template from further away
    may be another size than the beats in the gap; then they fail the size check, and the pause stays real;
  - the search: every position of the gap, trimmed as the engine trims it (rate_engine.analyse: 0.45 s past the
    beat before, for its T wave; 0.25 s short of the beat after, for its P wave), against both: a beat there is
    alike in shape (beat_match.alike: correlation 0.90 or more, size from half to twice) and over the wide span too
    (correlation 0.90 or more); the best one within each refractory period of the detector (qrs_detect.REFRACTORY_MS);
  - the verdict: when the beats found leave no piece of the gap longer than the pause line (config.PAUSE_WARNING_SEC,
    3 s), it was no pause; otherwise it stays real.
Why the wide span: a P wave nearly as narrow as the patient's QRS and over half its size passes the shape alone
(built ones, a Gaussian of 15 ms as big as the QRS, at 0.93 to 0.95: tests/test_real_check.py); no T wave follows
it, so the wide span turns it down. Its limit: a P wave with the R wave's own width (12 ms there) and size passes
both, and the check cannot tell it from the patient's QRS; real P waves are wider and smaller, and every verdict the
check changes is drawn to be looked at (real_recount.py). Beats of another shape do not count either. So the check
takes a pause away only where it finds the patient's own beat, T wave and all, again and again inside it.

It changes nothing in the app: it is a measuring tool for the evaluations, which judge a labelled alert real before
counting whether the engine kept it.

The local check (judge_local), in use from 7 Dec 2026: experiments/real_check_eval.py judged it against judge on 200 new
Icentia11k patients and CinC 2015, and it passed every bar (no true pause called no pause, fewer holes called real, most
true pauses REAL); the evaluations from then on judge a labelled absence by it, UNSURE counted apart and drawn
(experiments/carry_recheck_eval.py the first). Why. guard_lost_why.py (7 Dec 2026): the two real labelled pauses the
template guard was said to lose (p02756_s00 at 690 s, p04491_s00 at 2620 s) were no pauses to look at. Small beats went
on through both gaps, and in p04491 the labels themselves go on inside the engine's 25.8 s gap, on the waves the guarded
detector counted. judge learnt the patient's beat from the whole window's labelled beats, or, when those are in noise,
from the record's nearest clean 10 s stretch, which can be another size than the beats at the gap (its known limit,
above). Devices judge a pause by the beats next to it: Boston Scientific's LUX-Dx II+ confirms a pause from the R waves
just before it against the baseline signal, and rejects one where the signal is too weak to tell (Richards et al., PACE
2025, doi:10.1111/pace.70043: false pauses 48.6% fewer on its test set, every true one the earlier algorithm found
kept); Abbott's SharpSense looks at the P and R waves of the 6 s before a pause; and a change of the patient's posture
can make the R waves smaller for a while (US 10,646,131). What changes:
  - the patient's beat (its shape, the wide span, and the whole beat, to add below) from the labelled beats within
    LOCAL_SEC of the gap: both sides together, else the side before, else the side after. None: UNSURE (no record
    stretch from further away);
  - the size check is so against the beats at the gap. size05's "beats not visible" verdict (the beats at the gap
    under half the patch-on size: no pause) is not used: those gaps are searched like any other;
  - the search, as judge's; beats found that leave no piece longer than the pause line: NOT;
  - a piece longer than the pause line with no beat found is REAL only where the search could have seen the
    patient's beat there: it finds at least RECALL_MIN of the labelled beats it learnt the beat from, and copies of
    the patient's beat added in the piece, one every local interval from the beat before it, are found again and
    leave no piece longer than the pause line. Otherwise UNSURE: the signal there could hide the patient's beat, and
    a person has to look.
RECALL_MIN = 0.9: with nine beats in ten found and the misses independent, a rhythm that went on would leave three
beats in a row unfound (an unbroken 3.2 s at 75 bpm) about once in a thousand places.
Known limit: a flat line (the electrodes off) is REAL, since nothing in it could hide a beat.

One copy of the search (8 Dec 2026). found, wide_of, whole_of, local_beats, local_templates and their constants
(REFRACTORY, WIDE_AFTER, WIDE_MIN_BEATS, LOCAL_SEC, RR_RANGE, WHOLE_AFTER, TAPER_SEC) moved unchanged to
munji_ai/rules/gap_search.py, where the app's second search for missed beats uses them (switch GAP_SEARCH, off); they
are imported here under the same names, so judge, judge_local and every evaluation run the code the app runs. Their
numbers are named in config.py (GAP_*), the values as before.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import rate_alert_why as W  # noqa: E402
import size05_real_eval as S5  # noqa: E402

from munji_ai import config as C  # noqa: E402
from munji_ai.rules import beat_match as BMT  # noqa: E402
from munji_ai.rules.gap_search import (LOCAL_SEC, REFRACTORY, RR_RANGE, TAPER_SEC, WHOLE_AFTER,  # noqa: E402,F401
                                       WIDE_AFTER, WIDE_MIN_BEATS, found, local_beats, local_templates, whole_of,
                                       wide_of)

FS = C.TARGET_FS
PAUSE_SEC = C.PAUSE_WARNING_SEC                    # a gap strictly longer than this is a pause
NOT_REAL = "quiet, the patient's own beats inside"
NO_TEMPLATE = "quiet; no template of the patient's beat, kept"


def labelled_gap(n: int, ann) -> tuple:
    """((beat before, beat after), the first edge a labelled beat, the second edge one): the longest gap between the
    labels of an n-sample window, its edges counting, as rate_alert_why.reference_gap measures it."""
    edges = np.concatenate([[0], np.sort(np.asarray(ann, np.int64)), [n - 1]])
    k = int(np.argmax(np.diff(edges)))
    return (int(edges[k]), int(edges[k + 1])), k > 0, k + 1 < len(edges) - 1


def templates(x: np.ndarray, ann) -> tuple:
    """(the shape template, the wide one): the patient's beat from the window's labelled beats, each None when it
    cannot be made."""
    _, L, lag = BMT.sizes(FS)
    _, ext = BMT.beat_windows(np.asarray(x, float), np.asarray(ann, np.int64), FS)
    tpl = BMT.dominant_template(ext, L, lag)
    if tpl is None:
        return None, None
    return tpl, wide_of(x, ann, tpl)


def record_of(sig: np.ndarray, beats, start: int) -> dict:
    """The whole record for look: its signal, labelled beats, the window's start in it, and its 10 s stretches
    beat_match's patch-on calibration accepts ([(start s, end s, shape template)], beat_match.calibrations)."""
    sig, beats = np.asarray(sig, float), np.sort(np.asarray(beats, np.int64))
    p, ext = BMT.beat_windows(sig, beats, FS)
    cal, _ = BMT.calibrations(p / FS, ext, FS)
    return {"sig": sig, "beats": beats, "start": int(start), "stretches": cal}


def nearest(stretches: list, a: float, b: float) -> tuple | None:
    """The stretch (start s, end s, template) nearest the gap [a, b] (s in the record) that does not overlap it; the
    earlier of two as near."""
    best = None
    for s, e, tpl in stretches:
        if e <= a:
            dist = a - e
        elif s >= b:
            dist = s - b
        else:
            continue
        if best is None or (dist, s) < (best[0], best[1]):
            best = (dist, s, e, tpl)
    return None if best is None else best[1:]


def record_templates(record: dict, g0: int, g1: int) -> tuple:
    """(shape template, wide one, (start s, end s) of the stretch) from the record's stretch nearest the gap [g0, g1)
    (samples of the window); (None, None, None) when there is none or it gives no wide span."""
    st = nearest(record["stretches"], (record["start"] + g0) / FS, (record["start"] + g1) / FS)
    if st is None:
        return None, None, None
    s, e, tpl = st
    b = record["beats"]
    tplw = wide_of(record["sig"], b[(b >= int(round(s * FS))) & (b < int(round(e * FS)))], tpl)
    return (None, None, None) if tplw is None else (np.asarray(tpl, float), tplw, (float(s), float(e)))


def look(x: np.ndarray, ann, record: dict | None = None) -> dict:
    """The window's labelled gap, the part of it searched, the patient's beat (both spans) and where it came from
    ("window", or the record stretch's (start s, end s); record: record_of's, or None for the window alone), the
    beats alike it found there, and the longest piece of the gap they leave (s)."""
    x = np.asarray(x, float)
    (g0, g1), beat_before, beat_after = labelled_gap(len(x), ann)
    a, b = g0 + (W.AFTER if beat_before else 0), g1 - (W.BEFORE if beat_after else 0)
    tpl, tplw = templates(x, ann)
    source = "window"
    if (tpl is None or tplw is None) and record is not None:
        tpl, tplw, source = record_templates(record, g0, g1)
    beats = found(x, tpl, tplw, a, b)
    longest = float(np.max(np.diff([g0, *[e["at"] for e in beats], g1])) / FS)

    def listed(v):
        return None if v is None else [float(u) for u in v]

    return {"gap": [g0, g1], "gap_sec": (g1 - g0) / FS, "searched": [int(a), int(b)], "template": listed(tpl),
            "template_wide": listed(tplw), "template_from": source if tplw is not None else None, "beats": beats,
            "longest_sec": longest}


def judge(family: str, x: np.ndarray, ann, size, record: dict | None = None) -> tuple:
    """(real, why, look's dict or None) for a labelled alert whose 40 s window is x, labels ann (positions in x):
    size05_real_eval.is_real, and for an absence it calls real, the search (record: record_of's, to take the
    patient's beat from the record when the window gives none)."""
    real, why = S5.is_real(family, x, ann, size)
    if family != "absence" or not real:
        return real, why, None
    d = look(x, ann, record)
    if d["template"] is None or d["template_wide"] is None:
        return True, NO_TEMPLATE, d
    if d["longest_sec"] <= PAUSE_SEC:
        return False, NOT_REAL, d
    return True, why, d


def is_real(family: str, x: np.ndarray, ann, size) -> tuple:
    """(real, why), as size05_real_eval.is_real."""
    return judge(family, x, ann, size)[:2]


# ------------------------------------------------------------------ the local check (in use from 7 Dec 2026)
REAL, NOT, UNSURE = "real", "not real", "unsure"
RECALL_MIN = 0.9                                 # the search finds this share of the beats it learnt from (docstring)
NO_LOCAL = "quiet; no beat of the patient's close to the gap to judge by"
HIDDEN = "quiet; the patient's beat could not be seen in it"


def listed(v):
    return None if v is None else [float(u) for u in v]


def recall(sig: np.ndarray, loc: dict) -> float:
    """The share of the labelled beats the patient's beat was learnt from (positions in sig) that the search (found)
    finds, each within the alignment lag of its label."""
    _, _, lag = BMT.sizes(FS)
    beats = np.sort(np.asarray(loc["beats"], np.int64))
    if beats.size == 0:
        return 0.0
    got = np.asarray([e["at"] for e in found(sig, loc["template"], loc["wide"], int(beats[0]) - lag,
                                             int(beats[-1]) + lag + 1)], np.int64)
    if got.size == 0:
        return 0.0
    return float(np.mean([np.min(np.abs(got - b)) <= lag for b in beats]))


def would_see(x: np.ndarray, loc: dict, p0: int, p1: int, beat0: bool, beat1: bool) -> dict:
    """Could the search have seen the patient's beat in the piece [p0, p1] of a gap (p0, p1 a beat each, or a window
    edge)? Copies of the whole beat added one every local interval from the beat that starts the piece (back from the
    one that ends it when it starts at the window's edge), where the search looks (trimmed as the gap is), and the
    search run again over the piece: seen when the copies it finds again leave no piece longer than the pause line.
    {added, found, longest_sec, seen}."""
    x = np.asarray(x, float)
    pre, _, lag = BMT.sizes(FS)
    whole, step = loc["whole"], loc["step"]
    lo, hi = p0 + (W.AFTER if beat0 else 0), p1 - (W.BEFORE if beat1 else 0)
    if beat0:
        pos = np.arange(p0 + step, hi + 1, step)
    elif beat1:
        pos = np.arange(p1 - step, lo - 1, -step)[::-1]
    else:
        pos = np.zeros(0, np.int64)
    pos = pos[(pos >= lo) & (pos <= hi) & (pos - pre >= 0) & (pos - pre + len(whole) <= len(x))]
    y = x.copy()
    for p in pos:
        y[p - pre:p - pre + len(whole)] += whole
    got = np.asarray([e["at"] for e in found(y, loc["template"], loc["wide"], lo, hi + 1)], np.int64)
    again = [int(p) for p in pos if got.size and np.min(np.abs(got - p)) <= lag]
    longest = float(np.max(np.diff([p0, *again, p1])) / FS)
    return {"added": int(pos.size), "found": len(again), "longest_sec": longest, "seen": longest <= PAUSE_SEC}


def judge_local(family: str, x: np.ndarray, ann, size, record: dict | None = None) -> tuple:
    """(verdict, why, d), verdict REAL, NOT or UNSURE, for a labelled alert whose 40 s window is x, labels ann
    (positions in x): size05_real_eval.is_real's for any family but absence (d None); for an absence, a gap that is
    not quiet (size05's sort) is NOT, as there; a quiet one is judged by the patient's beat at the gap (docstring).
    record (record_of's, or any {sig, beats, start} with x = sig[start:start + len(x)] outside the gap): the
    labelled beats close to the gap are taken from the whole record, past the window's ends too; without it, from
    the window alone. d: the gap, the part searched, where the beat came from, the beats found, the longest piece
    they leave, the recall, and each long piece's test."""
    x = np.asarray(x, float)
    ann = np.sort(np.asarray(ann, np.int64))
    if family != "absence":
        real, why = S5.is_real(family, x, ann, size)
        return (REAL if real else NOT), why, None
    cls = W.sort_reference("absence", W.reference_gap(x, ann, size))
    if cls != "quiet":
        return NOT, cls, None
    (g0, g1), before, after = labelled_gap(len(x), ann)
    a, b = g0 + (W.AFTER if before else 0), g1 - (W.BEFORE if after else 0)
    if record is None:
        sig, beats_all, off, near_b, near_a = x, ann, 0, before, after
    else:
        sig, beats_all, off = (np.asarray(record["sig"], float), np.asarray(record["beats"], np.int64),
                               int(record["start"]))
        near_b = before or bool(np.any(beats_all < off))
        near_a = after or bool(np.any(beats_all >= off + len(x)))
    loc = local_templates(sig, beats_all, off + g0, off + g1, near_b, near_a)
    d = {"gap": [g0, g1], "gap_sec": (g1 - g0) / FS, "searched": [int(a), int(b)],
         "local_from": None if loc is None else loc["side"], "step_sec": None if loc is None else loc["step"] / FS,
         "template": None if loc is None else listed(loc["template"]),
         "template_wide": None if loc is None else listed(loc["wide"]), "beats": [],
         "longest_sec": (g1 - g0) / FS, "recall": None, "pieces": []}
    if loc is None:
        return UNSURE, NO_LOCAL, d
    beats = found(x, loc["template"], loc["wide"], a, b)
    edges = [g0, *[e["at"] for e in beats], g1]
    is_beat = [before, *[True] * len(beats), after]
    d["beats"], d["longest_sec"] = beats, float(np.max(np.diff(edges)) / FS)
    if d["longest_sec"] <= PAUSE_SEC:
        return NOT, NOT_REAL, d
    d["recall"] = recall(sig, loc)
    for i in range(len(edges) - 1):
        if (edges[i + 1] - edges[i]) / FS > PAUSE_SEC:
            d["pieces"].append(would_see(x, loc, edges[i], edges[i + 1], is_beat[i], is_beat[i + 1]))
    if d["recall"] >= RECALL_MIN and any(p["seen"] for p in d["pieces"]):
        return REAL, "quiet", d
    return UNSURE, HIDDEN, d
