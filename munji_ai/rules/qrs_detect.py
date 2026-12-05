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

from ..config import QRS_MUST_COUNT_MV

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
#   relearn: undone                               a re-learning found nothing and the old levels came back
#   memory: first, memory: added                  a beat accepted the normal way enters the size memory
#                                                   (first: the memory was empty; remember)
#   memory: not added, size / interval            ... or stays out: its size, or its RR, unlike the usual
TRACE_EVENTS = ("accepted: normal", "accepted: search-back", "accepted: relearn",
                "floor", "search-back: floor", "relearn: floor",
                "size rule", "search-back: size rule", "relearn: size rule",
                "threshold", "search-back: threshold", "relearn: threshold",
                "search-back took another beat", "refractory", "relearn: refractory", "T wave",
                "relearn: undone",
                "memory: first", "memory: added", "memory: not added, size", "memory: not added, interval")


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
               trace: list | None = None):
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
    """
    x = np.asarray(x, dtype=np.float64)
    empty = np.array([], dtype=np.int64)
    if x.size < int(0.5 * fs):
        return (empty, 0) if count_rejected else empty
    bp, d, integ = _preprocess(x, fs)
    refractory = int(REFRACTORY_MS / 1000.0 * fs)
    cand, _ = sig.find_peaks(integ, distance=max(refractory, 1))
    if cand.size == 0:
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

    def note(c, what):
        """Record one decision when tracing; it changes nothing."""
        if trace is not None:
            trace.append((int(c), r_at(c), what, amp(c),
                          float(np.median(amp_mem)) if amp_mem else None))

    # The patient's own QRS size: median of the last 8 beats accepted the
    # normal way that look like the patient's beat (remember below), so a
    # burst of artifact cannot enter it. Ours, not in the papers; see module
    # docstring. With the size known from patch-on, the memory starts from it.
    known = ref_amp_mv is not None and np.isfinite(ref_amp_mv) and (
        min_amp_mv is None or ref_amp_mv > min_amp_mv)
    amp_mem: list[float] = [float(ref_amp_mv)] if known else []

    def remember(c):
        """Add a beat to the size memory only if it looks like a sinus beat:
        its size near the usual one, and arriving at a plausible interval.
        Artifact peaks are neither, so they cannot teach the memory a false
        size."""
        a = amp(c)
        if amp_mem:
            med = float(np.median(amp_mem))
            if not (AMP_MEMORY_RANGE[0] * med <= a <= AMP_MEMORY_RANGE[1] * med):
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
        del amp_mem[:-8]

    def like_this_patient(c):
        """A recovered beat must be at least half the patient's usual QRS."""
        if not amp_mem:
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
            if integ[r] > thr1 and big_enough(r) and like_this_patient(r):
                accept(r, fast=False)
                found += 1
                note(r, "accepted: relearn")
            elif trace is not None:
                note(r, "relearn: threshold" if integ[r] <= thr1 else
                     "relearn: floor" if not big_enough(r) else "relearn: size rule")
        if not found:
            # Nothing of the patient's usual size: this was not lost beats
            # under a raised threshold, it is a real absence (or P waves only).
            # Keep the old levels, so the threshold never drops to P-wave size.
            note(c, "relearn: undone")
            spk, npk, thr1, thr2 = saved

    for idx, c in enumerate(cand):
        c = int(c)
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
            if not is_t and big_enough(c) and sized_ok(c):
                accept(c, fast=False)
                remember(c)
                note(c, "accepted: normal")
            else:
                rejected += int(not is_t and not big_enough(c))
                npk = 0.125 * v + 0.875 * npk
                if trace is not None:
                    note(c, "T wave" if is_t else "floor" if not big_enough(c) else "size rule")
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
                    if over and big_enough(best) and like_this_patient(best):
                        accept(best, fast=True)
                        found = True
                        note(best, "accepted: search-back")
                        if best != c:
                            note(c, "search-back took another beat")
                    elif trace is not None:
                        note(best, "search-back: threshold" if not over else
                             "search-back: floor" if not big_enough(best) else "search-back: size rule")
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

    peaks = np.unique(np.asarray([r_at(c) for c in qrs], dtype=np.int64))
    return (peaks, rejected) if count_rejected else peaks
