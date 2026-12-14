"""QRS detection with the decision rules of Pan and Tompkins (1985).

    from munji_ai.rules.qrs_detect import detect_qrs
    r_peaks = detect_qrs(window_mv, fs)

Why not features.sqi.detect_r_pantompkins
-----------------------------------------
That function keeps Pan-Tompkins' filtering but replaces its decision rules
with one fixed threshold per window (mean + 0.5 SD of the integrated signal).
It is fine for the signal-quality baseline, which only needs it to agree or
disagree with a second detector, and it stays as it is so that baseline does
not change. For counting beats it fails in a specific, documented way: one
burst of artifact raises the threshold for the whole window and every real
beat under it is lost. On NSRDB record 16272 that turned an hour of motion
artifact into false asystole and false sustained bradycardia, with the missed
beats normal-sized (median 1.9 mV). Pan-Tompkins++ (arXiv 2211.03171)
documents the same failure after exceptionally large signal components.

The decision rules are those of Pan-Tompkins++ (Imtiaz and Khan, arXiv
2211.03171), which keeps the 1985 structure and fixes its documented failures,
including "no R-peak after an exceptionally high R-peak":

    adaptive levels   signal and noise peak levels update with every peak
                      (1/8 new); threshold 1 = noise + 1/4 (signal - noise)
    threshold 2       0.4 x threshold 1 (PT: 0.5, which skipped low beats)
    search-back       no QRS for 1 s or 166% of the mean of the last 8 RR:
                      the largest peak since 360 ms after the last R is a QRS
                      if above threshold 3 = 1/2 threshold 2 + 1/2 the mean of
                      the last 3 QRS and the next 3 peaks; levels then update
                      fast (3/4 new)
    stall rule        no QRS for 1.4 s: the largest such peak above 20% of
                      threshold 2 is a QRS (fast update). This is what brings
                      the threshold back down after a burst of artifact.
    refractory        231 ms (up to 260 bpm)
    T-wave check      a peak within 360 ms whose mean slope over 70 ms is
                      under 60% of the last QRS's (the paper: within 360 ms
                      OR half the mean RR; here AND, see below). OFF: see
                      the end of this docstring.
    learning phase    the first 2 s: threshold 1 = max / 3, threshold 2 =
                      mean / 2

Added here, not in either paper, and labelled as ours:
  - a peak is accepted only if its QRS exceeds the EC13 floor (0.15 mV peak
    to valley);
  - re-learning: when nothing has been accepted for the stall time plus 2 s,
    the original learning phase is re-run on the last 2 s. Measured need: an
    artifact burst 840x a QRS in the integrated signal leaves even the stall
    rule's threshold 17x too high, and the levels never come down otherwise;
  - the patient's QRS size: the median of the last 8 beats accepted the normal
    way that look like the patient's beat (half to 1.5 times the usual size,
    at a plausible interval). A recovered beat (search-back, stall rule,
    re-learning) must be at least half of it. This is what keeps the stall
    rule and re-learning, both permissive by design, from turning noise or P
    waves into beats during a real pause.
  - the size known from patch-on (ref_amp_mv, 30 Nov 2026): the size memory
    starts from the patient's own QRS, read on the patch-on template, instead
    of from whatever beat comes first in the window; and a beat under EC13's
    must-count size (0.5 mV) is accepted the normal way only if it is at least
    half of that size too. Measured need (docs/patient_qrs_size.md): one large
    beat at a window's start made every smaller paced beat after it
    unrecoverable (PTB-XL paced records), and a window holding only the P waves
    of ventricular standstill (0.20-0.30 mV) read as a normal rate, because
    the window learned the P waves as its beats. Without ref_amp_mv the
    detector is unchanged.
  - a memory that must earn its say (MEMORY_TRUST, 5 Dec 2026; off until
    experiments/memory_trust_eval.py passes its bars): the size rule judges a
    recovered beat only once the memory holds MEMORY_MIN_BEATS beats spanning
    MEMORY_MIN_SEC; before that, a beat accepted the normal way that is not
    like the memory starts it again instead of being left out. Measured need
    (experiments/missed_beats_why.py, 5 Dec 2026): behind the false brady and
    pause alerts the beat model check leaves, the size rule turned down 59% of
    the missed labelled beats; at 73% of those turn-downs the memory held one
    or two beats, and at 87% what it held was over twice the size of the
    labelled beats around it when it went in (an artifact, noise or an odd
    beat first in the window). The first beat entered with no check, and real
    beats under half of it could never enter after it. Three is the fewest
    beats whose median outvotes one bad one; 2 s is Pan-Tompkins' own learning
    phase (LEARN_SEC). Once the memory has its say, nothing changes: P waves
    of a standstill that comes after the patient's beats are still turned down.
  - a memory that goes on from one window to the next (MEMORY_CARRY, 5 Dec
    2026; off until experiments/memory_carry_eval.py passes its bars): the
    caller hands each window the memory as it stood where that window starts
    (carry, carry_at, carry_out; rate_engine.sliding_reports does), so the
    window's first beat is judged by the patient's recent beats instead of
    starting an empty memory. A remembered beat leaves the memory
    MEMORY_AGE_SEC after its R, so a memory that has gone wrong (an artifact
    that went in, a QRS that has really changed size) is put right no later
    than the per-window restart put it right. Why: missed_beats_why.py, as
    above; and every published detector and monitor we read learns once and
    then goes on (Pan and Tompkins 1985; Hamilton and Tompkins 1986; Philips'
    ST/AR arrhythmia note, which relearns only at set events such as the
    leads coming back after more than 60 s off). Only the memory goes on: the
    levels still learn in each window, as before.
  - the patient's own P wave is not counted (P_WAVE_CHECK, on since 6 Dec
    2026, when experiments/p_wave_eval.py's step 1 passed): with the P wave learnt
    at patch-on (p_wave, rules/p_wave.py), a candidate that is alike it and
    more like it than like the patient's QRS template is not taken as a beat,
    by any of the three ways a beat is accepted. Measured need: on a synthetic
    complete heart block with P waves about 40% of the QRS or more, the P waves
    were counted and the bradycardia missed, the memory restarted or carried;
    CinC 2015 b187l's true bradycardia was lost by MEMORY_CARRY this way. The
    sources (Philips' ST/AR, which rejects candidates like the P waves it has
    learnt) and the limits are in rules/p_wave.py. Without a P wave the
    detector is unchanged. The run (6 Dec 2026): on 300 new Icentia11k
    patients, EDB, Fantasia and CinC 2015, no real alert was lost, the rate
    within EC13 held, and false alerts per 24 h on Icentia11k went from 60.24
    to 60.31 (inside the 0.1 margin); every synthetic heart block after sinus
    rhythm was read at the ventricles' rate. A P wave was learnt for 125 of
    the 300 Icentia11k patients; for the rest the check does nothing. The app
    learns the P wave at patch-on with the beat template, keeps it
    (PWave.to_dict) and hands it to every window (rate_engine.analyse,
    p_wave=).
  - two fixes for the memory that goes on (SHAPE_CHECK and GAP_ANCHOR, 6 Dec
    2026; off until experiments/carry_fix_eval.py passes its bars). Measured
    need (experiments/p_wave_lost_why.py): MEMORY_CARRY lost CinC 2015
    b187l's true bradycardia and a labelled pause in Icentia11k p02161_s00 the
    same way. The memory handed on had sunk under the patient's beats, a
    search-back took a smaller wave that the window's own memory turned down,
    the levels fell, and more small waves came in the normal way. No P wave
    had been learnt in either. The memory takes any wave near its median at a
    steady interval, and P waves are steady.
    SHAPE_CHECK, with the patient's QRS template from patch-on (template,
    beat_match.Template): a recovered beat (search-back, stall rule,
    re-learning), and a beat entering the size memory, must look like it:
    its best correlation over the alignment lag beat_match.ALIKE_C (0.90) or
    more. Philips' ST/AR groups beats into template families and turns down
    candidates like the P waves it has learnt; a wearable defibrillator
    (US 11,717,687) keeps QRS and P-wave templates from fitting and, after a
    drop of over half, calls waves unlike the QRS template a heart block.
    Beats accepted the normal way are not checked, so a ventricular beat
    still counts. Its limit: in a complete heart block from patch-on with the
    P waves at 40 to 100 bpm, they are most of the patch-on stretch's beats,
    the template learnt is their shape, and the check lets them in
    (tests/test_carry_fix.py).
    GAP_ANCHOR: a beat found by search-back (or the stall rule) must also be
    at least AMP_RECOVER_FRACTION of the last beat accepted the normal way
    (the beat before the gap; a recovered beat does not move it). Medtronic's
    channel that confirms a pause sets its threshold from the R wave before
    the pause, about 30 to 65% of it, and does not let it decay
    (US 2021/0267528). Not in re-learning, which is there to recover after a
    large artifact taken as a beat: anchored to it, it never would; so a
    memory that has sunk still judges what re-learning finds (SHAPE_CHECK
    covers that). Its cost: after such an artifact, smaller real beats wait
    for re-learning (STALL_SEC + LEARN_SEC, 3.4 s).
    Without a template SHAPE_CHECK changes nothing; with both off, nothing
    changes.
  - the template only while it still stands for the patient (TEMPLATE_GUARD,
    7 Dec 2026; off until experiments/template_guard_eval.py passes its bars).
    Measured need: carry_fix_eval.py (6 Dec 2026) failed bar D, SHAPE_CHECK
    losing real pauses in three patients; experiments/carry_fix_lost_why.py
    (7 Dec) found it had counted nothing inside them but had missed the
    patient's real beats just before each, after a burst of artifact, so the
    gap took the artifact in and was unreadable. It turned them down because
    the template no longer stood for them: 18 to 45% of the three patients'
    normal labelled beats were alike it, against a median of 97% (patch-on QRS
    under 0.5 mV) and 99% (over) in that run's 300 new patients.
    beat_match.TemplateGuard checks the patient's beats against the template
    the way an ICD does before re-making its own (Medtronic): more than 30 of
    the last 100 not alike, and the template is stale. While it is, and
    with no template at all, the caller runs each window without the
    template and without the memory handed on, as the app today; the memory
    starts again empty once the template stands again. The guard checks each
    window's newest beats (rate_engine.guard_span), each beat once.
    rate_engine.sliding_reports does all this with the switch on; the app
    does the same, keeping the guard with the template. Off: nothing changes.
  - EC13's must-count size in the size rule (MUST_COUNT, 13 Dec 2026; off:
    it failed its bars on 14 Dec 2026, docs/must_count.md): a recovered beat
    (search-back, stall rule, re-learning) of QRS_MUST_COUNT_MV (0.5 mV) or
    more is never turned down by the size rule. ANSI/AAMI EC13:2002 (4.2.6.1)
    asks a rate meter to count QRS complexes of 0.5 to 5 mV and not to respond
    to 0.15 mV or less; it asks nothing of P waves (its only wave to reject is
    the tall T wave, 4.1.2.1 c). The size rule is ours, there to keep P waves
    out of a real pause, and a peaked P wave of 0.25 mV or more in II, III or
    V1 is already the sign of right atrial enlargement (J Am Coll Cardiol
    2009;53:992-1002, as quoted in ECG teaching tables), so under 0.5 mV the
    rule stays as it is. Measured need (experiments/ltstdb_miss_why.py and
    experiments/ltstdb_beat_why.py, 13 Dec 2026): the one true labelled pause
    the app missed on LTSTDB (s30771, patch-on QRS 2.54 mV, 3.5 s) began with
    a labelled beat of 0.73 mV that the size rule turned down (under half the
    2.67 mV remembered) in 15 of the 16 windows holding it, threshold 1 in the
    other; the gap the detector measured then began at the beat before and
    held that beat, 0.99 mV peak to peak, so it was not quiet and no alert was
    sent. The patient-size path (ref_amp_mv) already counts 0.5 mV or more
    (sized_ok); this brings the same line to the path the app uses.
    The run (experiments/must_count_eval.py, 14 Dec 2026) failed bars B, D,
    F and J: one more false asystole alarm on CinC 2015 (14 to 15 of 88), a
    REAL bradycardia alert lost on Icentia11k (p02915_s00), LTSTDB's false
    alerts 2.10 to 2.23 per 24 h, and 3 of 168 synthetic sinus bradycardia
    streams each losing an alert. s30771's pause was missed with it on too.
    Off: nothing changes.

The T-wave check is off (T_WAVE_CHECK = False). From 31 October a test line
(`is_t = False`) left in by mistake turned it off while this page said it was
on. Turning it back on was tested on 30 November against bars fixed
beforehand (docs/patient_qrs_size.md, run 1): the rate within EC13 rose on
Icentia11k (0.946 to 0.956) and 2 more alerts were caught, but false alerts
rose too (NSRDB 2.44 to 2.57, Icentia11k 110.6 to 112.7 per 24 h), so it
stays off. Every rate result since 31 October was measured with it off.
The patient's size (ref_amp_mv) failed its bar in the same run (alerts lost
on Icentia11k) and is not used by the app; without it the detector is as
before.

Processing is offline and zero-phase (sosfiltfilt) like the rest of the
model path; the decisions run in time order. The paper's 60 ms flattop
smoothing before integration is not used: the 0.5-40 Hz model path already
removes most of what it targets.
"""

from __future__ import annotations

import numpy as np
from scipy import signal as sig

from ..config import QRS_MUST_COUNT_MV, RULES_WINDOW_SEC
from . import beat_match as _bm
from . import p_wave as _pw

BAND_HZ = (5.0, 18.0)          # Pan-Tompkins++ (PT: 5-15 Hz)
INTEGRATION_MS = 150.0         # moving-window integration
REFRACTORY_MS = 231.0          # Pan-Tompkins++: up to 260 bpm (PT: 200 ms)
T_WAVE_MS = 360.0
T_SLOPE = 0.6                  # Pan-Tompkins++ (PT: 0.5)
SEARCHBACK_RR = 1.66           # x mean of the last 8 RR intervals
SEARCHBACK_SEC = 1.0           # Pan-Tompkins++: or 1 s, whichever comes first
STALL_SEC = 1.4                # Pan-Tompkins++: no QRS for 1.4 s after a huge peak
LEARN_SEC = 2.0
T_WAVE_CHECK = False           # off: kept off by the 30 Nov 2026 test (module docstring)
LOCATE_MS = 75.0               # R located at the band-passed maximum within this
AMP_HALF_MS = 60.0             # amplitude read over +/- this (as the rate engine)
AMP_RECOVER_FRACTION = 0.5     # ours: recovered beats >= half the usual QRS
AMP_MEMORY_RANGE = (0.5, 1.5)  # ours: only beats this close to the usual size are remembered
RR_MEMORY_RANGE = (0.6, 1.6)   # ours: ... and arriving at this fraction of the mean RR
MEMORY_TRUST = False           # ours, under test: the memory earns its say first (module docstring)
MEMORY_MIN_BEATS = 3           # ... the fewest beats whose median outvotes one bad beat
MEMORY_MIN_SEC = LEARN_SEC     # ... over Pan-Tompkins' learning phase, 2 s
MEMORY_LEN = 8                 # the memory keeps the last 8 beats
MEMORY_CARRY = False           # ours, under test: the memory goes on from one window to the next (module docstring)
MEMORY_AGE_SEC = RULES_WINDOW_SEC  # ... and a beat leaves it one rate window after its R, as the restart allowed
P_WAVE_CHECK = True            # ours, on since 6 Dec 2026: the patient's own P wave is not counted (module docstring)
SHAPE_CHECK = False            # ours, under test: recovered and remembered beats look like the QRS template (docstring)
GAP_ANCHOR = False             # ours, under test: a recovered beat is half the beat before the gap or more (docstring)
TEMPLATE_GUARD = False         # ours, under test: the template only while it still stands for the patient (docstring)
MUST_COUNT = False             # ours, off: failed its bars on 14 Dec 2026 (docs/must_count.md)

# What detect_qrs(trace=...) records for a candidate, and the line behind each:
#   accepted: normal / search-back / relearn      taken as a beat
#   floor, search-back: floor, relearn: floor     under the EC13 floor (big_enough)
#   size rule, search-back: size rule,            under half the remembered size (like_this_patient;
#     relearn: size rule                            "size rule" alone: sized_ok, with ref_amp_mv only)
#   threshold, search-back: threshold,            under threshold 1, or under the recovery's threshold
#     relearn: threshold
#   search-back took another beat                 a search-back took an earlier candidate instead
#   refractory, relearn: refractory               within REFRACTORY_MS of the beat before
#   T wave                                        the T-wave check (off)
#   P wave, search-back: P wave, relearn: P wave  the patient's own P wave (P_WAVE_CHECK, with p_wave)
#   search-back: anchor                           under half the beat before the gap (GAP_ANCHOR)
#   search-back: shape, relearn: shape            unlike the patient's QRS template (SHAPE_CHECK, with template)
#   relearn: undone                               a re-learning found nothing and the old levels came back
#   memory: first, memory: added                  a beat accepted the normal way enters the size memory
#                                                   (first: the memory was empty; remember)
#   memory: not added, size / interval            ... or stays out: its size, or its RR, unlike the usual
#   memory: not added, shape                      ... or unlike the QRS template (SHAPE_CHECK, with template)
#   memory: restarted                             ... or, its size unlike a memory that has no say yet
#                                                   (MEMORY_TRUST), starts the memory again
#   memory: carried                               a beat handed on from the window before (carry); its
#                                                   candidate and R are its R, before this window's start
#   memory: aged out                              a remembered beat MEMORY_AGE_SEC old leaves the memory
#                                                   (with carry only); its R is the beat's, the candidate the
#                                                   one being judged
TRACE_EVENTS = ("accepted: normal", "accepted: search-back", "accepted: relearn",
                "floor", "search-back: floor", "relearn: floor",
                "size rule", "search-back: size rule", "relearn: size rule",
                "P wave", "search-back: P wave", "relearn: P wave",
                "search-back: anchor", "search-back: shape", "relearn: shape",
                "threshold", "search-back: threshold", "relearn: threshold",
                "search-back took another beat", "refractory", "relearn: refractory", "T wave",
                "relearn: undone",
                "memory: first", "memory: added", "memory: not added, size", "memory: not added, interval",
                "memory: not added, shape",
                "memory: restarted", "memory: carried", "memory: aged out")


def _held(carry) -> list:
    """A carried memory as [(R, size)], oldest first: finite positive sizes, the last MEMORY_LEN."""
    return [(int(p), float(s)) for p, s in (carry or []) if np.isfinite(s) and s > 0][-MEMORY_LEN:]


def _hand_on(held: list, at: int, age_n: int, out: list | None) -> None:
    """Fill out (when a list) with the memory for a window starting at sample `at`: the beats held [(R, size)]
    whose R is less than age_n before it, the last MEMORY_LEN, positions counted from it."""
    if out is not None:
        out[:] = [(int(p) - int(at), float(s)) for p, s in held if int(p) >= int(at) - age_n][-MEMORY_LEN:]


def carry_on(carry, at: int, fs: int) -> list:
    """A carried memory handed on to a window starting `at` samples later with no beat remembered in between
    (a window that was not analysed, or a flat one): the beats still under MEMORY_AGE_SEC old at its start,
    positions counted from it."""
    out: list = []
    _hand_on(_held(carry), int(at), int(MEMORY_AGE_SEC * fs), out)
    return out


def _preprocess(x: np.ndarray, fs: int):
    nyq = fs / 2.0
    sos = sig.butter(2, [BAND_HZ[0] / nyq, min(BAND_HZ[1], nyq * 0.99) / nyq],
                     btype="band", output="sos")
    bp = sig.sosfiltfilt(sos, x)
    d = np.diff(bp, prepend=bp[0])
    w = max(int(INTEGRATION_MS / 1000.0 * fs), 1)
    integ = np.convolve(d * d, np.ones(w) / w, mode="same")
    return bp, d, integ


def detect_qrs(x: np.ndarray, fs: int, min_amp_mv: float | None = None,
               count_rejected: bool = False, ref_amp_mv: float | None = None,
               trace: list | None = None, carry: list | None = None,
               carry_at: int | None = None, carry_out: list | None = None,
               p_wave=None, template=None):
    """R-peak sample indices.

    min_amp_mv: a peak is accepted as a QRS only if the signal around it is
    larger than this, peak to valley (ANSI/AAMI EC13, 0.15 mV). Applied inside
    the decisions, so a sub-floor peak counts as noise and never resets the
    signal level. With count_rejected=True, also returns how many otherwise
    accepted peaks the floor turned down.

    ref_amp_mv: the patient's own QRS size, peak to valley in mV, read on the
    patch-on template (rate_engine.patient_qrs_mv). The size memory starts
    from it, and a beat under QRS_MUST_COUNT_MV (0.5 mV, EC13) is accepted
    only if it is at least half the remembered size. None: as before.

    trace: a list, for experiments/missed_beats_why.py. Every decision on
    every candidate is appended to it, in the order taken, as (candidate,
    its R, what happened, its size in mV, the size memory's median in mV or
    None when empty); what is one of TRACE_EVENTS. For a memory event the
    median is the one before the beat went in. The beats returned are the
    same with or without it (tests/test_qrs_trace.py).

    carry: the size memory handed on from the window before (MEMORY_CARRY):
    its beats, oldest first, as (R, size in mV), R counted from this window's
    start (negative: before it). The memory starts from them instead of
    empty, and with carry a beat leaves the memory MEMORY_AGE_SEC after its R.
    An empty list: nothing to hand on yet (the first window). None: the
    memory starts empty in every window, as before, and nothing ages.

    carry_out: a list, filled with the memory as it stood where the next
    window starts (carry_at, samples from this window's start; default its
    end), R counted from there: the next window's carry.

    Neither is used with ref_amp_mv (ValueError): the patch-on size was not
    adopted (docs/patient_qrs_size.md).

    p_wave: the patient's P wave and QRS from patch-on (rules/p_wave.PWave).
    With P_WAVE_CHECK on, a candidate that is the patient's own P wave
    (p_wave.is_p) is not taken as a beat. None, or the switch off: as before.

    template: the patient's QRS template from patch-on (beat_match.Template,
    or its waveform at fs). With SHAPE_CHECK on, a recovered beat and a beat
    entering the size memory must look like it. None, or the switch off: as
    before. GAP_ANCHOR needs nothing given.
    """
    x = np.asarray(x, dtype=np.float64)
    empty = np.array([], dtype=np.int64)
    known = ref_amp_mv is not None and np.isfinite(ref_amp_mv) and (
        min_amp_mv is None or ref_amp_mv > min_amp_mv)
    if known and (carry is not None or carry_out is not None):
        raise ValueError("a carried size memory is not used with a patch-on size (ref_amp_mv)")
    held = _held(carry)
    hand_at = x.size if carry_at is None else int(carry_at)
    age_n = int(MEMORY_AGE_SEC * fs)
    if x.size < int(0.5 * fs):
        _hand_on(held, hand_at, age_n, carry_out)
        return (empty, 0) if count_rejected else empty
    bp, d, integ = _preprocess(x, fs)
    refractory = int(REFRACTORY_MS / 1000.0 * fs)
    cand, _ = sig.find_peaks(integ, distance=max(refractory, 1))
    if cand.size == 0:
        _hand_on(held, hand_at, age_n, carry_out)
        return (empty, 0) if count_rejected else empty

    learn = integ[:max(int(LEARN_SEC * fs), 1)]
    thr1 = float(learn.max()) / 3.0
    thr2 = 0.5 * float(learn.mean())
    spk, npk = thr1, thr2
    locate = int(LOCATE_MS / 1000.0 * fs)
    amp_half = int(AMP_HALF_MS / 1000.0 * fs)
    slope_win = int(0.070 * fs)
    rejected = 0

    def r_at(c):
        a, b = max(0, c - locate), min(x.size, c + locate + 1)
        return a + int(np.argmax(np.abs(bp[a:b])))

    def amp(c):
        r = r_at(c)
        seg = x[max(0, r - amp_half):min(x.size, r + amp_half + 1)]
        return float(np.ptp(seg)) if seg.size else 0.0

    def big_enough(c):
        return min_amp_mv is None or amp(c) > min_amp_mv

    checking_p = P_WAVE_CHECK and p_wave is not None

    def p_like(c):
        """The patient's own P wave (P_WAVE_CHECK, with p_wave): not a beat, however it was found."""
        return checking_p and _pw.is_p(x, r_at(c), p_wave, fs)

    checking_shape = SHAPE_CHECK and template is not None
    if checking_shape:
        if getattr(template, "fs", fs) != fs:
            raise ValueError(f"template at {template.fs} Hz, signal at {fs} Hz")
        tpl_w = np.asarray(getattr(template, "waveform", template), dtype=np.float64)
        tpl_pre, tpl_len, tpl_lag = _bm.sizes(fs)
        if tpl_w.shape != (tpl_len,):
            raise ValueError(f"template of {tpl_w.size} samples, {tpl_len} expected at {fs} Hz")

    def qrs_like(c):
        """Looks like the patient's QRS template (SHAPE_CHECK, with template): its best correlation over the
        alignment lag beat_match.ALIKE_C or more. True with the switch off, with no template, and where the template
        does not fit inside x (as p_wave.is_p)."""
        if not checking_shape:
            return True
        corr, _ = _pw.fit(x, r_at(c), tpl_w, tpl_pre, tpl_lag)
        return not np.isfinite(corr) or corr >= _bm.ALIKE_C

    before_gap: list[float] = []         # the size of the last beat accepted the normal way (GAP_ANCHOR)

    def anchored(c):
        """At least AMP_RECOVER_FRACTION of the beat before the gap (GAP_ANCHOR), for search-back: the last beat
        accepted the normal way, which a recovered beat does not replace. True with the switch off or before such a
        beat."""
        return not GAP_ANCHOR or not before_gap or amp(c) >= AMP_RECOVER_FRACTION * before_gap[0]

    def note(c, what):
        """Record one decision when tracing; it changes nothing."""
        if trace is not None:
            trace.append((int(c), r_at(c), what, amp(c),
                          float(np.median(amp_mem)) if amp_mem else None))

    # The patient's own QRS size: median of the last 8 beats accepted the
    # normal way that look like the patient's beat (remember below), so a
    # burst of artifact cannot enter it. Ours, not in the papers; see module
    # docstring. With the size known from patch-on, the memory starts from it;
    # with a carried memory, from the beats the window before handed on.
    carrying = carry is not None
    amp_mem: list[float] = [float(ref_amp_mv)] if known else [s for _, s in held]
    mem_at: list[int] = [p for p, _ in held]     # where each remembered beat is (the patch-on size has no place)
    learning = MEMORY_TRUST and not known        # the memory earns its say first; the patch-on size has it
    if trace is not None:
        for i, (p, s) in enumerate(held):
            trace.append((p, p, "memory: carried", s, float(np.median(amp_mem[:i])) if i else None))

    def forget(c):
        """With a carried memory: a beat leaves it MEMORY_AGE_SEC after its R."""
        while mem_at and mem_at[0] < c - age_n:
            if trace is not None:
                trace.append((int(c), int(mem_at[0]), "memory: aged out", float(amp_mem[0]),
                              float(np.median(amp_mem))))
            del mem_at[0], amp_mem[0]

    def has_say():
        """The memory may judge a recovered beat: as soon as it holds a size; under MEMORY_TRUST (no patch-on
        size), once it holds MEMORY_MIN_BEATS beats spanning MEMORY_MIN_SEC."""
        if not learning:
            return bool(amp_mem)
        return len(mem_at) >= MEMORY_MIN_BEATS and mem_at[-1] - mem_at[0] >= MEMORY_MIN_SEC * fs

    def remember(c):
        """Add a beat to the size memory only if it looks like a sinus beat:
        its size near the usual one, and arriving at a plausible interval.
        Artifact peaks are neither, so they cannot teach the memory a false
        size. Under MEMORY_TRUST, a beat whose size is unlike a memory that has
        no say yet starts the memory again: one odd beat first in the window
        does not lock it."""
        if not qrs_like(c):
            note(c, "memory: not added, shape")
            return
        a = amp(c)
        if amp_mem:
            med = float(np.median(amp_mem))
            if not (AMP_MEMORY_RANGE[0] * med <= a <= AMP_MEMORY_RANGE[1] * med):
                if learning and not has_say():
                    note(c, "memory: restarted")
                    amp_mem[:], mem_at[:] = [a], [r_at(c)]
                    return
                note(c, "memory: not added, size")
                return
            if len(qrs) >= 3:
                rr = qrs[-1] - qrs[-2]
                mrr = float(np.mean(np.diff(qrs[-9:-1]))) if len(qrs) >= 3 else rr
                if not (RR_MEMORY_RANGE[0] * mrr <= rr <= RR_MEMORY_RANGE[1] * mrr):
                    note(c, "memory: not added, interval")
                    return
        note(c, "memory: added" if amp_mem else "memory: first")
        amp_mem.append(a)
        mem_at.append(r_at(c))
        del amp_mem[:-MEMORY_LEN], mem_at[:-MEMORY_LEN]

    def like_this_patient(c):
        """A recovered beat must be at least half the patient's usual QRS, once the memory has its say; with
        MUST_COUNT, one of EC13's must-count size (QRS_MUST_COUNT_MV) or more always is."""
        if not has_say():
            return True
        if MUST_COUNT and amp(c) >= QRS_MUST_COUNT_MV:
            return True
        return amp(c) >= AMP_RECOVER_FRACTION * float(np.median(amp_mem))

    def sized_ok(c):
        """With the patient's size known: a beat under EC13's must-count size
        must also be at least half the patient's usual QRS."""
        return not known or amp(c) >= QRS_MUST_COUNT_MV or like_this_patient(c)

    def slope(c):
        return float(np.mean(np.abs(d[max(0, c - slope_win):c + 1])))

    qrs: list[int] = []
    last_slope = None

    def mean_rr():
        return float(np.mean(np.diff(qrs[-9:]))) if len(qrs) >= 2 else None

    def accept(c, fast: bool):
        nonlocal spk, last_slope
        qrs.append(c)
        v = float(integ[c])
        spk = (0.75 * v + 0.25 * spk) if fast else (0.125 * v + 0.875 * spk)
        last_slope = slope(c)

    learn_n = int(LEARN_SEC * fs)
    stall_n = int(STALL_SEC * fs)

    def relearn(c):
        """Re-run the learning phase on the 2 s before c (our extension).

        After a burst of artifact hundreds of times a QRS, even the stall rule's
        20% of threshold 2 stays far above every real beat, and the levels only
        fall when something is accepted. Re-applying the paper's own start-up
        rule to the last 2 s brings them back once the signal is clean, and
        candidates in those 2 s are reconsidered with the new threshold.
        """
        nonlocal spk, npk, thr1, thr2
        saved = (spk, npk, thr1, thr2)
        seg = integ[max(0, c - learn_n):c + 1]
        thr1 = float(seg.max()) / 3.0
        thr2 = 0.5 * float(seg.mean())
        spk, npk = thr1, thr2
        start = (qrs[-1] + refractory) if qrs else 0
        found = 0
        for r in cand[(cand >= max(start, c - learn_n)) & (cand < c)]:
            r = int(r)
            if qrs and r - qrs[-1] < refractory:
                note(r, "relearn: refractory")
                continue
            if integ[r] > thr1 and big_enough(r) and like_this_patient(r) and qrs_like(r) and not p_like(r):
                accept(r, fast=False)
                found += 1
                note(r, "accepted: relearn")
            elif trace is not None:
                note(r, "relearn: threshold" if integ[r] <= thr1 else
                     "relearn: floor" if not big_enough(r) else
                     "relearn: size rule" if not like_this_patient(r) else
                     "relearn: shape" if not qrs_like(r) else "relearn: P wave")
        if not found:
            # Nothing of the patient's usual size: this was not lost beats
            # under a raised threshold, it is a real absence (or P waves only).
            # Keep the old levels, so the threshold never drops to P-wave size.
            note(c, "relearn: undone")
            spk, npk, thr1, thr2 = saved

    handed = False
    for idx, c in enumerate(cand):
        c = int(c)
        if not handed and c >= hand_at:
            _hand_on(list(zip(mem_at, amp_mem)), hand_at, age_n, carry_out)
            handed = True
        if carrying:
            forget(c)
        if qrs and c - qrs[-1] < refractory:
            note(c, "refractory")
            continue
        since = c - (qrs[-1] if qrs else 0)
        if since > stall_n + learn_n and integ[c] <= thr1:
            relearn(c)
            thr1 = npk + 0.25 * (spk - npk)
            thr2 = 0.4 * thr1
            if qrs and c - qrs[-1] < refractory:
                note(c, "refractory")
                continue
        v = float(integ[c])
        rr = (c - qrs[-1]) if qrs else None
        mrr = mean_rr()
        if v > thr1:
            # A T wave comes mid-cycle: under 360 ms AND under half the
            # running RR. Pan-Tompkins++ uses OR, which above 167 bpm (every RR
            # under 360 ms) sends every beat to the slope test and, with normal
            # beat-to-beat variation, drops every other one (ours: AND).
            mid_cycle = rr is not None and rr < T_WAVE_MS / 1000.0 * fs and (
                mrr is None or rr < 0.5 * mrr)
            is_t = (T_WAVE_CHECK and mid_cycle and last_slope is not None
                    and slope(c) < T_SLOPE * last_slope)
            if not is_t and big_enough(c) and sized_ok(c) and not p_like(c):
                accept(c, fast=False)
                remember(c)
                before_gap[:] = [amp(c)]
                note(c, "accepted: normal")
            else:
                rejected += int(not is_t and not big_enough(c))
                npk = 0.125 * v + 0.875 * npk
                if trace is not None:
                    note(c, "T wave" if is_t else "floor" if not big_enough(c) else
                         "size rule" if not sized_ok(c) else "P wave")
        else:
            found = False
            long_gap = rr is not None and (rr > SEARCHBACK_SEC * fs
                                           or (mrr and rr > SEARCHBACK_RR * mrr))
            if long_gap:
                lo = qrs[-1] + int(T_WAVE_MS / 1000.0 * fs)
                win = cand[(cand > lo) & (cand <= c)]
                if win.size:
                    best = int(win[np.argmax(integ[win])])
                    nxt = cand[idx + 1:idx + 4]
                    ref = np.concatenate([integ[np.asarray(qrs[-3:])], integ[nxt]])
                    thr3 = 0.5 * thr2 + 0.5 * float(ref.mean())
                    stalled = rr > STALL_SEC * fs
                    over = integ[best] > thr3 or (stalled and integ[best] > 0.2 * thr2)
                    if (over and big_enough(best) and like_this_patient(best) and anchored(best)
                            and qrs_like(best) and not p_like(best)):
                        accept(best, fast=True)
                        found = True
                        note(best, "accepted: search-back")
                        if best != c:
                            note(c, "search-back took another beat")
                    elif trace is not None:
                        note(best, "search-back: threshold" if not over else
                             "search-back: floor" if not big_enough(best) else
                             "search-back: size rule" if not like_this_patient(best) else
                             "search-back: anchor" if not anchored(best) else
                             "search-back: shape" if not qrs_like(best) else "search-back: P wave")
                        if best != c:
                            note(c, "threshold")
                else:
                    note(c, "threshold")
            else:
                note(c, "threshold")
            if not found:
                npk = 0.125 * v + 0.875 * npk
        thr1 = npk + 0.25 * (spk - npk)
        thr2 = 0.4 * thr1

    if not handed:
        _hand_on(list(zip(mem_at, amp_mem)), hand_at, age_n, carry_out)
    peaks = np.unique(np.asarray([r_at(c) for c in qrs], dtype=np.int64))
    return (peaks, rejected) if count_rejected else peaks
