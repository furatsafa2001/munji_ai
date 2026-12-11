"""How many gaps over 3 s the app reads as unreadable (not quiet: no pause, no asystole) only because the T wave of the
beat before them reaches past the 0.45 s trim, and what reading them with that T wave's measured end would change: on
every CinC 2015 asystole alarm, true and false, and on new Icentia11k patients. A count before any change: the app is
not changed.

    caffeinate -i python experiments/t_wave_count.py --download-only      # fetch the new patients
    caffeinate -i python experiments/t_wave_count.py                      # the count
    python experiments/t_wave_count.py --icentia 0                        # CinC only, a quick look

Why. cinc_asystole_why.py (9 Dec 2026): of the 15 true asystole alarms the app does not raise, a203l is one of two
whose gap is not quiet (rate_engine.long_gaps: 0.5 mV or more inside it after the trims); the T wave of its last beat,
about 1.4 mV by eye, reaches past GAP_TRIM_AFTER_SEC (0.45 s, ours, no clinical source). The QT interval lengthens as
the heart slows: in acquired AV block the mean QT was 523 ms without torsades and 716 ms with it (Cho et al., Heart
Rhythm 2015), 635 and 753 ms in complete AV block (Kurita et al., Am J Cardiol 1992), all past 0.45 s. How often a
fixed 0.45 s cuts a T wave short, in which alarms and patients, and at what cost in false alarms, was never counted.
This counts it; any change is a later step, with its own bars.

The rules (fixed before looking). Each reads a gap by rate_engine.long_gaps, unchanged; only the trim after the beat
before a gap differs, and only for a gap over 3 s that is not quiet and has a beat before it (a longer trim can only
make a gap quiet, so no other gap can change):
    now: GAP_TRIM_AFTER_SEC, 0.45 s: the app today (now_p);
    t_end: the end of that beat's T wave, measured (t_end, below), plus MARGIN_SEC; never less than FLOOR_SEC (today's
        0.45 s, about the upper limit of a normal QT at 60 bpm: QTc under 450 ms in men, AHA/ACCF/HRS 2009), never more
        than CAP_SEC; CAP_SEC when the end cannot be measured (the way that sends the alarm);
    cap: CAP_SEC for every such gap.
CAP_SEC, 0.9 s: the longest QT reported in slow ventricular rhythms, mean + 2 SD of the groups with torsades: 753 +/-
58 ms, 0.87 s (Kurita 1992) and 716 +/- 99 ms, 0.91 s (Cho 2015); a QT is measured from the QRS onset and the trim from
R, later, so a little longer. Small groups (6 and 20 patients) and a statistical convention, not a clinical line.
MARGIN_SEC, 30.6 ms: the CSE Working Party's tolerance for the end of the T wave (2 SD between experts; Eur Heart J
1985), until the measurement is checked against cardiologists' marks on the QT Database (the next step).

The T wave's end (t_end): the tangent method (the most reproducible way to place it by hand, MJA 2017), as Hermans et
al. automated it beat by beat (PLoS ONE 2017: against three observers, bias under 4 ms, limits of agreement +/- 25
ms), on the one lead the engine reads, on the model path:
    the QRS onset: the largest second difference from 100 to 20 ms before R (the paper; on one lead, its size);
    the baseline: the median of the 30 ms before the onset, the PQ segment (the paper);
    the lead smoothed: Savitzky-Golay, second order, SMOOTH samples (the paper's 50 ms at 250 Hz);
    the T peak: the largest deflection from the baseline from T_FROM_SEC after R (ours, 100 ms: past a wide escape QRS;
        the paper starts at 50 ms on twelve leads) to 0.7 RR after R (the paper), no later than CAP_SEC;
    the steepest slope back toward the baseline from the peak to 0.3 RR after it (the paper; a central difference over
        8 ms, its 10 ms at 250 Hz); the tangent there meets the baseline at the end of the T wave;
    RR: the interval before the beat in the window; without one, the window's median; without that, 1 s (ours);
    not measured: a T wave under 50 uV (the paper), no PQ segment inside the window, no slope back to the baseline, or a
        tangent meeting the baseline before the peak.

A gap read again falls in the first category that holds (fixed before looking):
    1. "the T wave": its T end measured, quiet with t_end's trim;
    2. "past the T wave's end": its T end measured, quiet only with the cap (something between the end and 0.9 s);
    3. "T end not measured": quiet with the cap (t_end used the cap);
    4. "more than the T wave": not quiet even with the cap (a missed beat, noise or artifact further in).

The data (fixed before running), no test split:
    CinC 2015: every asystole alarm, true and false, with signal in the 50 s before it (as the evaluations leave them
        out), now_p as cinc_asystole_why runs it (template_guard_eval.cinc_job's windows on the lead the evaluations
        read, the beat model check, the P wave and QRS template learnt from the record): raised, an asystole in a
        window before the alarm; a pause sent, a pause in one (eval_rules_challenge2015.ALARMS and NOTIFIED);
    Icentia11k, new patients: the next N_ICENTIA in carry_fix_eval.pool()'s order after every patient the ten earlier
        runs took or skipped (AFTER: the nine selections gap_search_eval.py reads, and its own), segment s00, fetched
        into data/beat_check_extra, kept in SELECTION_FILE; every 40 s window every 2.5 s with no sample the
        evaluations skip (rate_alert_why.load: missing, outside the labels, a stretch nobody labelled), now_p
        with the beat model check as carry_fix_eval.version_run runs it, read where the quality gate passes it (the
        windows the decision layer acts on). A rule adds a finding where it makes a window's strongest absence
        finding stronger (none to a pause or an asystole, a pause to an asystole); counted once per gap (the windows
        overlap) and set against the labelled beats: none inside the gap, a true pause; any, beats the detector
        missed (false). Findings, not alerts: alerts per 24 h are for the evaluation of a change.

Expected (written before looking): CinC, a gap read again in 2 to 6 of the true alarms and 20 to 50 of the false; in
the true ones "the T wave" in 1 or 2 (a203l among them: its T end 0.50 to 0.65 s after R, its T wave 1.2 to 1.6 mV,
the RR before it over 1.2 s), the rest "more than the T wave"; t_end raises 1 or 2 more true alarms (a203l) and 0 to
2 more false ones; the cap 1 to 3 more true and 1 to 4 more false. Icentia11k, 100 to 600 gaps read again, over nine
in ten "more than the T wave", "the T wave" in 0 to 10; t_end adds a finding on 0 to 5 gaps, the cap on 0 to 15, most
with labelled beats inside. The T ends measured: median 0.30 to 0.40 s after R; under one in ten past 0.45 s.

Reported: CinC, raised and pause sent under each rule, true and false apart; the gaps read again by category; every
alarm a rule changes, every true alarm with a gap read again, and a203l, each gap with its T end, T peak, T wave size
from the baseline, RR before, trim, gap and where what is left is loudest. Icentia11k: the hours read, the gaps read
again by category with and without labelled beats inside, the findings each rule adds (pause, asystole; true, false),
per 24 h. Both: the T ends measured (median, 90th percentile, largest; how many past 0.45 s and past the cap). Drawn:
every gap of categories 1 to 3 (MAX_DRAWN at most, CinC first): the beat, its baseline, T peak, tangent and end, the
three trims.

Reads the CinC 2015 training records (--cinc) and the new patients (--extra); writes
checkpoints/t_wave_count/t_wave_count.json and its pictures (--out).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import beat_check_eval as BC  # noqa: E402
import beat_check_more as BM  # noqa: E402
import carry_fix_eval as CF  # noqa: E402
import cinc_asystole_why as CAW  # noqa: E402
import detector_compare as D  # noqa: E402
import gap_search_eval as GSE  # noqa: E402
import template_guard_eval as TG  # noqa: E402

from munji_ai import config as C  # noqa: E402
from munji_ai.eval import eval_rules_challenge2015 as CE  # noqa: E402
from munji_ai.rules import rate_engine as R  # noqa: E402

FS = C.TARGET_FS
WIN, STEP = int(C.RULES_WINDOW_SEC * FS), int(C.RULES_STRIDE_SEC * FS)
OURS, CHECK = BC.OURS, BC.CHECK
VERSION = TG.BASE                                          # now_p, the app today
NOW, T_END, CAP = "now", "t_end", "cap"
RULES = (NOW, T_END, CAP)
FLOOR_SEC = C.GAP_TRIM_AFTER_SEC                           # 0.45 s, today's trim: t_end never trims less
CAP_SEC = 0.9                                              # Kurita 1992, Cho 2015: mean + 2 SD (docstring)
MARGIN_SEC = 0.0306                                        # CSE Working Party 1985: the T end's tolerance, 2 SD
ONSET_FROM_SEC, ONSET_TO_SEC = 0.100, 0.020                # QRS onset searched this long before R (Hermans 2017)
BASE_SEC = 0.030                                           # the baseline: the 30 ms before the onset (Hermans 2017)
SMOOTH = 13                                                # Savitzky-Golay, samples: the paper's 50 ms at 250 Hz
T_FROM_SEC = 0.100                                         # ours: the T peak searched from here (the paper: 50 ms)
T_PEAK_RR, T_SLOPE_RR = 0.7, 0.3                           # the paper's spans: the peak, then the slope (shares of RR)
MIN_T_MV = 0.05                                            # the paper: a T wave under 50 uV is not measured
DEFAULT_RR_SEC = 1.0                                       # ours: no interval in the window
CATEGORIES = ("the T wave", "past the T wave's end", "T end not measured", "more than the T wave")
ABSENCE = {"pause": 1, "asystole": 2}                      # the absence findings, the stronger higher
N_ICENTIA = 100                                            # ours: a count, not a judgment; about 110 hours
AFTER = GSE.AFTER + (GSE.SELECTION_FILE,)                  # the patients already used: ten runs
SELECTION_FILE = "selection_t_wave_count.json"
SAME_BEAT_SEC = 0.15                                       # ours: one beat seen from two windows (one cut at its start)
PICTURE_SEC = (-0.3, 2.5)                                  # ours: the picture, from the beat before the gap
PER_PAGE = 6                                               # ours
MAX_DRAWN = 30                                             # ours
OUT = Path("checkpoints/t_wave_count")
OUT_FILE = "t_wave_count.json"
PIC_DIR = "pictures"

_ENGINE_GAPS = R.long_gaps                                 # the engine's rule as imported: every rule reads by it
_RULE = [NOW]


# ------------------------------------------------------------------ the T wave's end
def t_end(x, r: int, peaks=(), fs: int = FS) -> dict:
    """The T wave of the beat at sample r of x by the tangent method (docstring). end_sec, peak_sec: after r; amp_mv:
    the peak from the baseline, signed; base_mv; rr_sec: the RR used; tangent: (its point after r, s; its height from
    the baseline, mV; its slope, mV/s). end_sec None when not measured, why saying why."""
    from scipy.signal import savgol_filter

    x = np.asarray(x, float)
    p = np.sort(np.asarray(peaks, np.int64))
    before = p[p < r]
    if before.size:
        rr = (r - int(before[-1])) / fs
    elif p.size >= 2 and float(np.median(np.diff(p))) > 0:
        rr = float(np.median(np.diff(p))) / fs
    else:
        rr = DEFAULT_RR_SEC
    out = {"end_sec": None, "peak_sec": None, "amp_mv": None, "base_mv": None, "rr_sec": rr, "tangent": None,
           "why": ""}
    lo, hi = r - int(round(ONSET_FROM_SEC * fs)), r - int(round(ONSET_TO_SEC * fs))
    nb = int(round(BASE_SEC * fs))
    if lo - nb < 1 or r >= len(x):
        out["why"] = "no PQ segment in the window"
        return out
    d2 = np.abs(x[lo + 1:hi + 1] - 2.0 * x[lo:hi] + x[lo - 1:hi - 1])
    onset = lo + int(np.argmax(d2))
    base = float(np.median(x[onset - nb:onset]))
    out["base_mv"] = base
    y = savgol_filter(x, SMOOTH, 2) if len(x) >= SMOOTH else x
    a = r + int(round(T_FROM_SEC * fs))
    b = min(len(y), r + int(round(min(T_PEAK_RR * rr, CAP_SEC) * fs)) + 1)
    if b - a < 3:
        out["why"] = "no room for a T wave before the next beat or the window's end"
        return out
    seg = y[a:b] - base
    k = int(np.argmax(np.abs(seg)))
    tp, amp = a + k, float(seg[k])
    out["peak_sec"], out["amp_mv"] = (tp - r) / fs, amp
    if abs(amp) < MIN_T_MV:
        out["why"] = "a T wave under 50 uV"
        return out
    g = np.gradient(y) * fs                                  # mV/s, a central difference over two samples (8 ms)
    e = min(len(y), tp + int(round(T_SLOPE_RR * rr * fs)) + 1)
    sl = g[tp:e]
    j = int(np.argmin(sl) if amp > 0 else np.argmax(sl)) if sl.size else 0
    slope = float(sl[j]) if sl.size else 0.0
    if sl.size == 0 or (slope >= 0 if amp > 0 else slope <= 0):
        out["why"] = "no slope back toward the baseline"
        return out
    tm = tp + j
    ym = float(y[tm] - base)
    end = tm - ym * fs / slope                               # where the tangent meets the baseline, in samples
    out["tangent"] = ((tm - r) / fs, ym, slope)
    if end <= tp:
        out["why"] = "the tangent meets the baseline before the peak"
        return out
    out["end_sec"] = (end - r) / fs
    return out


def trim_for(m: dict) -> float:
    """t_end's trim for a measurement (docstring): the end plus MARGIN_SEC, from FLOOR_SEC to CAP_SEC; CAP_SEC when
    there is no end."""
    if m["end_sec"] is None:
        return CAP_SEC
    return float(np.clip(m["end_sec"] + MARGIN_SEC, FLOOR_SEC, CAP_SEC))


# ------------------------------------------------------------------ the rules
@contextmanager
def trimmed(sec: float):
    """The engine's trim after the beat before a gap, sec while inside (rate_engine.long_gaps reads it from its
    module); put back after, an error too."""
    keep = R.GAP_TRIM_AFTER_SEC
    R.GAP_TRIM_AFTER_SEC = sec
    try:
        yield
    finally:
        R.GAP_TRIM_AFTER_SEC = keep


def quiet_with(x, a: int, b: int, beat_after: bool, trim_sec: float, fs: int = FS) -> bool:
    """Whether the gap from the beat at sample a to b (the beat after it when beat_after, else the window's last
    sample) reads quiet by rate_engine.long_gaps with trim_sec after the beat: the engine's rule on that gap alone."""
    peaks = np.array([0, b - a] if beat_after else [0], np.int64)
    with trimmed(trim_sec):
        got = [q for s, _, q, before, _ in _ENGINE_GAPS(np.asarray(x, float)[a:b + 1], peaks, fs) if s == 0 and before]
    if not got:
        raise ValueError(f"no gap over {C.PAUSE_WARNING_SEC} s from sample {a} to {b}")
    return bool(got[0])


def gaps_by_rule(x, peaks, fs):
    """rate_engine.long_gaps as the rule running reads gaps (docstring): a gap not quiet with a beat before it read
    again with the rule's trim; every other gap as the engine reads it."""
    out = []
    for a, b, quiet, before, after in _ENGINE_GAPS(x, peaks, fs):
        if before and not quiet and _RULE[0] != NOW:
            trim = CAP_SEC if _RULE[0] == CAP else trim_for(t_end(x, a, peaks, fs))
            quiet = quiet_with(x, a, b, after, trim, fs)
        out.append((a, b, quiet, before, after))
    return out


@contextmanager
def rule(name: str):
    """rate_engine.long_gaps as the rule reads gaps while inside (now: the engine's own); put back after, an error
    too. analyse, and the second search when it runs, read gaps through it."""
    if name not in RULES:
        raise ValueError(f"no rule {name}")
    _RULE[0] = name
    R.long_gaps = _ENGINE_GAPS if name == NOW else gaps_by_rule
    try:
        yield
    finally:
        _RULE[0] = NOW
        R.long_gaps = _ENGINE_GAPS


def category_of(measured: bool, quiet_end: bool, quiet_cap: bool) -> str:
    """The first category that holds (docstring)."""
    if measured and quiet_end:
        return CATEGORIES[0]
    if measured and quiet_cap:
        return CATEGORIES[1]
    if quiet_cap:
        return CATEGORIES[2]
    return CATEGORIES[3]


def gap_row(x, a: int, b: int, after: bool, peaks, fs: int = FS) -> dict:
    """One gap read again (a window's samples, the gap from the beat at a to b): its T wave measured, its category,
    t_end's trim, what is left peak to valley at each rule's trim, where the loudest of it is (s after the beat), and
    the picture."""
    m = t_end(x, a, peaks, fs)
    trim = trim_for(m)
    q_end = quiet_with(x, a, b, after, trim, fs)
    q_cap = q_end if trim == CAP_SEC else quiet_with(x, a, b, after, CAP_SEC, fs)
    hi = b - (int(C.GAP_TRIM_BEFORE_SEC * fs) if after else 0)
    left = {r_: float(np.ptp(x[a + int(t * fs):hi])) for r_, t in ((NOW, FLOOR_SEC), (T_END, trim), (CAP, CAP_SEC))}
    lo = a + int(FLOOR_SEC * fs)
    seg = np.asarray(x[lo:hi], float)
    loud = (lo + int(np.argmax(np.abs(seg - np.median(seg)))) - a) / fs
    p0, p1 = max(0, a + int(PICTURE_SEC[0] * fs)), min(len(x), a + int(PICTURE_SEC[1] * fs))
    row = {"category": category_of(m["end_sec"] is not None, q_end, q_cap), "gap_sec": (b - a) / fs,
           "beat_after": bool(after), "trim_sec": trim, "left_mv": left, "loudest_at_sec": loud, **m}
    row["picture"] = {"from_sec": (p0 - a) / fs, "x": [round(float(v), 4) for v in x[p0:p1]]}
    return row


def key_of(rows: dict, at: int) -> int:
    """The key of the gap from the beat at sample at: a key already there within SAME_BEAT_SEC of it (the same beat,
    seen from another window), else at."""
    near = [k for k in rows if abs(k - at) <= SAME_BEAT_SEC * FS]
    return min(near, key=lambda k: abs(k - at)) if near else at


def longer(rows: dict, key: int, a: int, b: int) -> bool:
    """Whether the gap holds no row yet, or a shorter one: a gap is read once, from the beat before it, in the window
    that shows the most of it (the windows overlap; at a window's edge a gap is cut)."""
    return key not in rows or (b - a) / FS > rows[key]["gap_sec"]


def read_again(x, windows: list) -> list:
    """Every gap over 3 s, not quiet, with a beat before it, in now_p's windows (cinc_asystole_why.windows: their ends
    and the beats counted), once each (key_of, longer)."""
    rows = {}
    for w in windows:
        s = int(round(w["end"] * FS)) - WIN
        xw = np.asarray(x[s:s + WIN], float)
        pk = np.asarray(w["beats"], np.int64) - s
        for a, b, quiet, before, after in _ENGINE_GAPS(xw, pk, FS):
            if before and not quiet:
                key = key_of(rows, s + a)
                if longer(rows, key, a, b):
                    rows[key] = dict(gap_row(xw, a, b, after, pk), at_sec=(s + a) / FS)
    return [rows[k] for k in sorted(rows)]


# ------------------------------------------------------------------ CinC 2015
def cinc_job(args: tuple) -> tuple:
    """(cinc, record, its answers or None, why not): one CinC asystole alarm, true or false, now_p under each rule
    as cinc_asystole_why runs it, and its gaps read again."""
    import wfdb

    path, gate_ckpt, beat_ckpt = args
    path = Path(path)
    try:
        rec = wfdb.rdrecord(str(path.with_suffix("")))
        kind, label = CE._alarm(rec.comments or [])
        if kind != "asystole":
            return "cinc", path.stem, None, "not an asystole alarm"
        ch = CE._pick_lead(rec.sig_name)
        if ch is None:
            return "cinc", path.stem, None, "no ECG lead"
        got = CAW.lead_signal(rec, ch, D.CINC_BEFORE_SEC)
        if got is None:
            return "cinc", path.stem, None, "no signal in the 50 s before the alarm"
        x, valid = got
        tpl, wide, pw = CF.learnt(x)                         # learnt as cinc_job learns them, the switches as imported
        p5 = BC.RG.gate_blocks(gate_ckpt, x)
        bm, covered, errors = BC.beat_model_beats(x, p5, valid, BC.segmenter(beat_ckpt))
        runs = {}
        TG.set_version(VERSION)
        try:
            for r_ in RULES:
                with rule(r_):
                    runs[r_] = CAW.windows(x, bm, covered, pw, tpl)
        finally:
            TG.restore()
        summary = {r_: CAW.summary(w, None) for r_, w in runs.items()}
        out = {"true": bool(label), "lead": rec.sig_name[ch], "errors": len(list(errors)),
               "template": tpl is not None, "p_wave": pw is not None,
               "rules": {r_: {k: s[k] for k in ("raised", "pause_sent", "reason", "quiet_gap", "not_quiet")}
                         for r_, s in summary.items()},
               "gaps": read_again(x, runs[NOW])}
        return "cinc", path.stem, out, ""
    except Exception as e:                                       # named, the others go on
        return "cinc", path.stem, None, f"{type(e).__name__}: {e}"


# ------------------------------------------------------------------ the new Icentia11k patients
def select_new(extra: Path, n: int, raw: Path, seen: set, log=print, fetcher=None) -> dict:
    """template_guard_eval.select_new after the ten earlier runs, kept in this run's own SELECTION_FILE."""
    keep = TG.AFTER, TG.SELECTION_FILE
    TG.AFTER, TG.SELECTION_FILE = AFTER, SELECTION_FILE
    try:
        return TG.select_new(extra, n, raw, seen, log, fetcher)
    finally:
        TG.AFTER, TG.SELECTION_FILE = keep


def strongest(kinds) -> str | None:
    """The stronger absence finding among kinds (asystole over pause), None when neither."""
    got = [k for k in kinds if k in ABSENCE]
    return max(got, key=ABSENCE.get) if got else None


def record_job(args: tuple) -> tuple:
    """(tag, record, its answers or None, why not): one new patient's s00, now_p on every window with no unlabelled
    sample, read where the quality gate passes it; the gaps read again, each with the labelled beats inside it; and
    the findings each rule adds, once per gap (docstring)."""
    tag, ds, name, raw, gate_ckpt, beat_ckpt = args
    try:
        import gate_rule_eval as GR

        from munji_ai.data import template_pairs as TP
        from munji_ai.eval import eval_rules_holter as H

        sig, beats, skip = BC.W.load(name, raw, ds)
        beats = np.sort(np.asarray(beats, np.int64))
        valid = ~H.missing_mask(ds, name, raw, len(sig))
        tpl, wide, pw = CF.learnt(sig, TP.TEMPLATE_SEARCH_SEC)
        p5 = BC.RG.gate_blocks(gate_ckpt, sig)
        bm, covered, errors = BC.beat_model_beats(sig, p5, valid, BC.segmenter(beat_ckpt))
        bm = np.sort(np.asarray(bm, np.int64))
        cum = np.concatenate([[0], np.cumsum(skip)])
        cov = np.concatenate([[0], np.cumsum(~np.asarray(covered, bool))])
        rows, added, used, read = {}, {T_END: {}, CAP: {}}, 0, 0
        TG.set_version(VERSION)
        try:
            for s in range(0, len(sig) - WIN + 1, STEP):
                if cum[s + WIN] - cum[s]:
                    continue
                used += 1
                if p5 is not None and not GR.usable(p5, s, WIN)["mean"]:
                    continue
                read += 1
                whole = cov[s + WIN] - cov[s] == 0
                inside = bm[np.searchsorted(bm, s):np.searchsorted(bm, s + WIN)] - s
                xw = np.asarray(sig[s:s + WIN], float)
                reps, _ = CF.reports(xw, inside, whole, None, STEP, pw, tpl)
                pk = reps[OURS].peaks
                todo = [(a, b, after) for a, b, quiet, before, after in _ENGINE_GAPS(xw, pk, FS)
                        if before and not quiet]
                if not todo:
                    continue
                for a, b, after in todo:
                    key = key_of(rows, s + a)
                    if longer(rows, key, a, b):
                        rows[key] = dict(gap_row(xw, a, b, after, pk), at_sec=(s + a) / FS,
                                         labelled_inside=int(((beats > s + a) & (beats < s + b)).sum()))
                now = strongest(reps[CHECK].kinds())
                for r_ in (T_END, CAP):
                    with rule(r_):
                        got, _ = CF.reports(xw, inside, whole, None, STEP, pw, tpl)
                    k, at = strongest(got[CHECK].kinds()), got[CHECK].gap_at
                    if k and ABSENCE[k] > ABSENCE.get(now, 0) and at is not None:
                        g0, g1 = s + int(at[0]), s + int(at[1])
                        key = key_of(added[r_], g0)              # once per gap: by the beat before it
                        prev = added[r_].get(key)
                        if prev is None or (ABSENCE[k], g1 - g0) > (ABSENCE[prev["kind"]], prev["gap_sec"] * FS):
                            added[r_][key] = {"kind": k, "at_sec": g0 / FS, "gap_sec": (g1 - g0) / FS,
                                              "labelled_inside": int(((beats > g0) & (beats < g1)).sum())}
        finally:
            TG.restore()
        out = {"hours": used * C.RULES_STRIDE_SEC / 3600.0, "hours_read": read * C.RULES_STRIDE_SEC / 3600.0,
               "gaps": [rows[k] for k in sorted(rows)], "added": {r_: list(v.values()) for r_, v in added.items()},
               "errors": len(list(errors)), "template": tpl is not None, "p_wave": pw is not None}
        return tag, name, out, ""
    except Exception as e:                                       # report, do not stop the run
        return tag, name, None, f"{type(e).__name__}: {e}"


def run_jobs(fn_name: str, jobs: list, workers: int, per: dict, notes: list, t0: float) -> None:
    import t_wave_count as M                                 # by module name, so spawned workers find it

    fn = getattr(M, fn_name)
    if workers <= 1:
        results = map(fn, jobs)
    else:
        import multiprocessing
        from concurrent.futures import ProcessPoolExecutor, as_completed

        ex = ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"))
        results = (f.result() for f in as_completed([ex.submit(fn, j) for j in jobs]))
    for i, (tag, name, r, note) in enumerate(results):
        if r is None:
            notes.append(f"{tag}/{name}: {note}")
        else:
            per[name] = r
        print(f"  {i + 1}/{len(jobs)}  {tag}/{name}  {time.time() - t0:.0f} s" + (f"  ({note})" if note else ""),
              flush=True)
    if workers > 1:
        ex.shutdown()


# ------------------------------------------------------------------ reported
def gap_text(g: dict) -> str:
    """A gap read again on one line."""
    if g["peak_sec"] is None or g["amp_mv"] is None:
        t = f"no T wave measured ({g['why']})"
    else:
        t = (f"T end {g['end_sec']:.2f} s" if g["end_sec"] is not None else f"T end not measured ({g['why']})")
        t += f", peak {g['peak_sec']:.2f} s, {g['amp_mv']:+.2f} mV"
    return (f"{g['category']}: {t}; RR before {g['rr_sec']:.2f} s; trim {g['trim_sec']:.2f} s; gap "
            f"{g['gap_sec']:.1f} s; left {g['left_mv'][NOW]:.2f} / {g['left_mv'][T_END]:.2f} / "
            f"{g['left_mv'][CAP]:.2f} mV (now / t_end / cap), loudest at {g['loudest_at_sec']:.2f} s")


def ends_line(gaps: list) -> str:
    """The T ends measured: how many, median, 90th percentile, largest; past 0.45 s; past the cap."""
    e = np.array([g["end_sec"] for g in gaps if g["end_sec"] is not None], float)
    if e.size == 0:
        return "none measured"
    return (f"{e.size} measured of {len(gaps)}: median {np.median(e):.2f} s, 90th percentile "
            f"{np.percentile(e, 90):.2f} s, largest {e.max():.2f} s; past {FLOOR_SEC} s: {(e > FLOOR_SEC).sum()}; "
            f"past the cap ({CAP_SEC} s): {(e > CAP_SEC).sum()}")


def cinc_lines(per: dict, notes: list) -> list:
    """CinC 2015's lines (docstring)."""
    rows = sorted(per.items())
    true = [(n, r) for n, r in rows if r["true"]]
    false = [(n, r) for n, r in rows if not r["true"]]
    left = [n for n in notes if n.startswith("cinc/")]
    lines = [f"CinC 2015 asystole alarms run on: {len(true)} true, {len(false)} false"
             + (f"; left out, as the evaluations leave them out: {len(left)} ({'; '.join(left)})" if left else "")]
    for what in ("raised", "pause_sent"):
        lines.append(f"  {'raised' if what == 'raised' else 'a pause sent'}: " + "; ".join(
            f"{r_} {sum(r['rules'][r_][what] for _, r in true)} true, {sum(r['rules'][r_][what] for _, r in false)} "
            "false" for r_ in RULES))
    for side, part in (("true", true), ("false", false)):
        gaps = [g for _, r in part for g in r["gaps"]]
        cats = Counter(g["category"] for g in gaps)
        lines.append(f"  gaps read again in the {side} alarms: {len(gaps)} in {sum(bool(r['gaps']) for _, r in part)} "
                     "alarms; " + ", ".join(f"{c}: {cats[c]}" for c in CATEGORIES))
    for r_ in (T_END, CAP):
        for what in ("raised", "pause_sent"):
            got = [f"{n} ({'true' if r['true'] else 'false'})" for n, r in rows
                   if r["rules"][r_][what] and not r["rules"][NOW][what]]
            lost = [n for n, r in rows if r["rules"][NOW][what] and not r["rules"][r_][what]]
            lines.append(f"  {r_}, {'raised' if what == 'raised' else 'a pause sent'} where now_p is not: "
                         f"{', '.join(got) or 'none'}" + (f"; NOT where now_p is: {', '.join(lost)}" if lost else ""))
    shown = [n for n, r in rows if (r["true"] and r["gaps"]) or n == "a203l"
             or any(r["rules"][r_][w] != r["rules"][NOW][w] for r_ in (T_END, CAP) for w in ("raised", "pause_sent"))]
    lines.append("  each true alarm with a gap read again, every alarm a rule changes, and a203l (lead; raised now / "
                 "t_end / cap; its gaps):")
    for n in shown:
        r = per[n]
        lines.append(f"    {n} ({'true' if r['true'] else 'false'}, {r['lead']}; "
                     + " / ".join("raised" if r["rules"][r_]["raised"] else "not" for r_ in RULES) + ")"
                     + ("" if r["gaps"] else ": no gap read again; reason now: " + str(r["rules"][NOW]["reason"])))
        lines += [f"      at {g['at_sec']:.1f} s: {gap_text(g)}" for g in r["gaps"]]
    lines.append("  T ends, CinC: " + ends_line([g for _, r in rows for g in r["gaps"]]))
    return lines


def icentia_lines(per: dict, notes: list) -> list:
    """The new Icentia11k patients' lines (docstring)."""
    if not per and not any(n.startswith("icentia") for n in notes):
        return ["Icentia11k: not run"]
    hours = sum(r["hours"] for r in per.values())
    gaps = [g for r in per.values() for g in r["gaps"]]
    left = [n for n in notes if n.startswith("icentia")]
    lines = [f"Icentia11k, new patients run on: {len(per)} ({hours:.1f} h; read where the gate passes: "
             f"{sum(r['hours_read'] for r in per.values()):.1f} h)" + (f"; not run: {'; '.join(left)}" if left else "")]
    lines.append(f"  gaps read again: {len(gaps)}, by category (with labelled beats inside / none):")
    for c in CATEGORIES:
        got = [g for g in gaps if g["category"] == c]
        lines.append(f"    {c}: {len(got)} ({sum(g['labelled_inside'] > 0 for g in got)} / "
                     f"{sum(g['labelled_inside'] == 0 for g in got)})")
    for r_ in (T_END, CAP):
        add = [a for r in per.values() for a in r["added"][r_]]
        kinds = Counter(a["kind"] for a in add)
        false = sum(a["labelled_inside"] > 0 for a in add)
        rate = 24.0 * len(add) / hours if hours else float("nan")
        lines.append(f"  {r_} adds an absence finding on {len(add)} gaps (pause {kinds['pause']}, asystole "
                     f"{kinds['asystole']}): {false} with labelled beats inside (false), {len(add) - false} without "
                     f"(true); {rate:.2f} per 24 h")
    lines.append("  T ends, Icentia11k: " + ends_line(gaps))
    return lines


def draw(rows: list, out: Path) -> list:
    """PER_PAGE gaps to a page: the beat before the gap, its baseline, T peak, tangent and end, the three trims."""
    if not rows:
        return []
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out.mkdir(parents=True, exist_ok=True)
    files = []
    colours = {NOW: "#CC0000", T_END: "#0072B2", CAP: "#999999"}
    for page in range(0, len(rows), PER_PAGE):
        part = rows[page:page + PER_PAGE]
        fig, axes = plt.subplots(len(part), 1, figsize=(11, 2.4 * len(part) + 0.4), squeeze=False)
        for ax, (name, g) in zip(axes[:, 0], part):
            p = g["picture"]
            x = np.asarray(p["x"], float)
            t = p["from_sec"] + np.arange(len(x)) / FS
            ax.plot(t, x, color="#333333", lw=0.8)
            if g["base_mv"] is not None:
                ax.axhline(g["base_mv"], color="#BBBBBB", lw=0.6)
            if g["peak_sec"] is not None and g["amp_mv"] is not None:
                ax.plot([g["peak_sec"]], [g["base_mv"] + g["amp_mv"]], "o", color="#E69F00", ms=4)
            if g["tangent"] is not None and g["end_sec"] is not None:
                tm, ym, sl = g["tangent"]
                ax.plot([tm, g["end_sec"]], [g["base_mv"] + ym, g["base_mv"]], color="#E69F00", lw=1)
            for r_, sec in ((NOW, FLOOR_SEC), (T_END, g["trim_sec"]), (CAP, CAP_SEC)):
                ax.axvline(sec, color=colours[r_], lw=0.9, ls="--")
            ax.set_xlim(t[0], t[-1])
            ax.tick_params(labelsize=7)
            ax.set_ylabel("mV", fontsize=7)
            ax.set_title(f"{name}: {gap_text(g)}", fontsize=7, loc="left")
        axes[-1, 0].set_xlabel("s after the beat before the gap; dashed: now 0.45 s (red), t_end's trim (blue), "
                               "the cap 0.9 s (grey); orange: the T peak and the tangent to the T wave's end",
                               fontsize=7)
        fig.tight_layout()
        f = out / f"page_{page // PER_PAGE + 1}.png"
        fig.savefig(f, dpi=110)
        plt.close(fig)
        files.append(str(f))
    return files


def drawn(per_c: dict, per_i: dict) -> list:
    """The gaps drawn: categories 1 to 3, CinC first, MAX_DRAWN at most."""
    rows = [(f"{n} ({'true' if r['true'] else 'false'}) at {g['at_sec']:.1f} s", g) for n, r in sorted(per_c.items())
            for g in r["gaps"] if g["category"] != CATEGORIES[3]]
    rows += [(f"{n} at {g['at_sec']:.1f} s", g) for n, r in sorted(per_i.items()) for g in r["gaps"]
             if g["category"] != CATEGORIES[3]]
    return rows[:MAX_DRAWN]


def kept(per: dict) -> dict:
    """The answers as kept, the pictures left out."""
    return {n: {k: ([{kk: vv for kk, vv in g.items() if kk != "picture"} for g in v] if k == "gaps" else v)
                for k, v in r.items()} for n, r in per.items()}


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
    ap.add_argument("--icentia", type=int, default=N_ICENTIA,
                    help=f"new Icentia11k patients (default {N_ICENTIA}; 0: CinC only)")
    ap.add_argument("--download-only", action="store_true", help="fetch the new Icentia11k patients and stop")
    ap.add_argument("--workers", type=int, default=max(1, min(4, (os.cpu_count() or 2) - 1)))
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args(argv)

    t0 = time.time()
    sel = {"accepted": [], "split": {}, "skipped": {}, "left_out": 0}
    if a.icentia > 0:
        seen, _ = BM.cached_patients(a.cache_dir)
        try:
            sel = select_new(a.extra, a.icentia, a.raw, seen)
        except FileNotFoundError as e:
            print(f"no {e}: the selections of the ten earlier runs say which patients are not new. Run their "
                  "--download-only first (beat_check_more, memory_trust_eval, memory_carry_eval, p_wave_eval, "
                  "carry_fix_eval, template_guard_eval, real_check_eval, carry_recheck_eval, carry_final_eval, "
                  "gap_search_eval).")
            return 1
        except BM.Transient as e:
            print(f"PhysioNet could not be reached ({e}). What was fetched is kept; run the same command again.")
            return 1
        print(f"  new Icentia11k patients: {len(sel['accepted'])} of {a.icentia}, after the {sel['left_out']} the ten "
              f"earlier runs took or skipped; by split {sel['split']}; skipped "
              f"{dict(Counter(sel['skipped'].values()))}", flush=True)
        if len(sel["accepted"]) < a.icentia:
            print("not enough new patients")
            return 1
    if a.download_only:
        return 0
    cinc = [p for p in D.cinc_records(a.cinc) if p.stem[:1].lower() == "a"]
    if not cinc:
        print(f"no CinC 2015 asystole records in {a.cinc}. Once:\n  mkdir -p {a.cinc} && curl -L -o "
              f"{a.cinc / 'training.zip'} {D.CINC_URL}\n  unzip -q {a.cinc / 'training.zip'} -d {a.cinc}")
        return 1
    for p, what in ((a.gate_ckpt, "quality gate"), (a.beat_ckpt, "beat model")):
        if not p.exists():
            print(f"no {what} at {p}")
            return 1
    if a.workers > 1:
        os.environ.setdefault("OMP_NUM_THREADS", "1")
    print(f"  CinC 2015 asystole records: {len(cinc)}; {a.workers} workers", flush=True)
    per_c, per_i, notes = {}, {}, []
    run_jobs("cinc_job", [(str(p), a.gate_ckpt, a.beat_ckpt) for p in cinc], a.workers, per_c, notes, t0)
    run_jobs("record_job", [("icentia_new", "icentia11k", f"{p}_s00", a.extra, a.gate_ckpt, a.beat_ckpt)
                            for p in sel["accepted"]], a.workers, per_i, notes, t0)
    notes = [n for n in notes if not n.endswith("not an asystole alarm")]
    lines = cinc_lines(per_c, notes) + icentia_lines(per_i, notes)
    print("\nGAPS UNREADABLE BECAUSE OF THE T WAVE: HOW MANY, AND WHAT ITS MEASURED END WOULD CHANGE\n"
          + "\n".join(lines))
    a.out.mkdir(parents=True, exist_ok=True)
    path = a.out / OUT_FILE
    result = {"lines": lines, "rules": {"floor_sec": FLOOR_SEC, "cap_sec": CAP_SEC, "margin_sec": MARGIN_SEC},
              "cinc": kept(per_c), "icentia": kept(per_i), "icentia_new": sel["accepted"],
              "icentia_split": sel["split"], "icentia_skipped": sel["skipped"], "notes": notes, "pictures": []}
    path.write_text(json.dumps(result, indent=1, default=float))           # kept even if the drawing fails
    result["pictures"] = draw(drawn(per_c, per_i), a.out / PIC_DIR)
    path.write_text(json.dumps(result, indent=1, default=float))
    print(f"\n{time.time() - t0:.0f} s; results in {path}; pictures: {', '.join(result['pictures']) or 'none'}",
          flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
