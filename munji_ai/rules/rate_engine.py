"""Rate engine: the conditions that are arithmetic, not learning.

    from munji_ai.rules.rate_engine import analyse, sliding_reports
    report = analyse(window_mv)                    # one window
    for t_end, report in sliding_reports(signal_mv):
        alerts = decision_layer.on_rate(t_end, report, usable=..., lead_off=...)

What it reports
---------------
Every number comes from config, where each one sits beside its published
source (2018 ACC/AHA/HRS, 2018 ESC syncope, AHA ACLS, NEWS2, CinC 2015,
ANSI/AAMI EC13, ambulatory telemetry (MCOT) notification criteria).

Two layers, kept apart:

    for the report (graded, never sent to anyone on their own)
    bradycardia           rate held below 60 / 50   for 5 beats   info / warning
    extreme bradycardia   rate held below 40        for 5 beats   critical
    tachycardia           rate held above 100 / 110 for 17 beats  info / warning
    extreme tachycardia   rate held at 150 or more  for 17 beats  critical

    for notification (Finding.notify; MCOT and ARIC patch-monitoring criteria)
    sustained bradycardia rate below 40, held 30 s                urgent
    profound bradycardia  rate at or below 30, held 30 s          emergent
    sustained tachycardia rate at or above 180, held 30 s         urgent
    pause                 no beat for more than 3 s               urgent
    asystole              no beat for more than 6 s               emergent

"Held for N beats" (or for 30 s) means the rate over that run meets the
condition somewhere in the window. The rate of a run is averaged the way
bedside monitors do it: drop the longest and shortest intervals, average the
rest. One missed beat or one pause cannot make or break a run, an irregular
fast rhythm still counts, and a burst shorter than half the run does not.
Persistence lives here, in the finding, so the decision layer acts on a
single window (config.CONFIRMATION, (1, 1)).

Wide-complex tachycardia is not reported: on real VT this engine called only
14% of windows wide. The "fast narrow" (SVT) label is off as well
(config.FAST_NARROW_LABEL): the width estimate failed against hand-measured
QRS on the QT Database. Width is still measured and reported as narrow,
uncertain or wide, for information only. The SVT label now comes from the
patient's own beat shape instead: rules/fast_narrow.py.

Input
-----
One window of the model path (0.5-40 Hz, notch) in MILLIVOLTS, never
normalised: the beat amplitude floor (QRS_MIN_AMP_MV, from EC13) is an
absolute voltage. Windows are RULES_WINDOW_SEC long every RULES_STRIDE_SEC;
sliding_reports() produces them. A window with missing samples must not be
analysed at all: a filled gap is a flat stretch, and a flat stretch reads as
asystole.

Who judges a finding (the decision layer applies this)
------------------------------------------------------
Each finding carries a basis:

    "rate"     brady, tachy (all tiers). Counted only in windows the
               quality gate accepted, because noise invents beats.
    "absence"  pause, asystole. Judged by the electrodes, not the gate: a
               real stopped heart can look like poor signal, and ACLS asks
               for the leads to be checked before a flat line is called
               asystole. Counted when the leads are reported on; when lead
               status is unknown (public recordings), the gate decides.

A second search for missed beats (rules/gap_search.py, gap_search.GAP_SEARCH)
------------------------------------------------------------------------------
With the switch on (off until its evaluation passes and the team approves),
a window whose findings hold a pause or a sustained or profound bradycardia
is searched again for the patient's own beat inside its long intervals, as
loop recorders confirm a pause before they keep it. It can only take such a
finding away or lower profound to sustained; report.gap_search says what it
did. Off, nothing changes.

What it does not do
-------------------
It does not diagnose. Sinus bradycardia and complete heart block can produce
the same rate. The findings are rate observations.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..config import (ABSENCE_MAX_PTP_MV, ASYSTOLE_CRITICAL_SEC, FAST_NARROW_BPM,
                      FAST_NARROW_LABEL, GAP_TRIM_AFTER_SEC, GAP_TRIM_BEFORE_SEC,
                      HR_BRADY, HR_TACHY, NARROW_QRS_MS,
                      NOTIFY_BRADY_EMERGENT_BPM, NOTIFY_BRADY_URGENT_BPM,
                      NOTIFY_SUSTAIN_SEC, NOTIFY_TACHY_URGENT_BPM,
                      PAUSE_WARNING_SEC, QRS_AMP_HALF_MS, QRS_MIN_AMP_MV,
                      QRS_SEARCH_HALF_MS, QRS_UNCERTAIN_MS, RATE_RUN_BEATS,
                      RATE_RUN_TRIM, RULES_STRIDE_SEC, RULES_WINDOW_SEC,
                      TARGET_FS)
from ..features.sqi import MIN_DYNAMIC_RANGE
from . import qrs_detect
from .qrs_detect import detect_qrs

# Ordered, so max() means "the most urgent".
SEVERITY = ("info", "warning", "critical")

# kind -> (family, basis). A family is one phenomenon at several severities;
# the decision layer confirms per family, so a rate wobbling between two
# severities still adds up to one episode.
KINDS = {
    "bradycardia":           ("brady", "rate"),
    "extreme_bradycardia":   ("brady", "rate"),
    "sustained_bradycardia": ("brady", "rate"),
    "profound_bradycardia":  ("brady", "rate"),
    "tachycardia":           ("tachy", "rate"),
    "extreme_tachycardia":   ("tachy", "rate"),
    "sustained_tachycardia": ("tachy", "rate"),
    "fast_narrow":           ("fast_narrow", "rate"),
    "pause":                 ("absence", "absence"),
    "asystole":              ("absence", "absence"),
}

# kind -> notification level (MCOT practice). Kinds not listed are for the
# report only and are never sent to anyone.
NOTIFY = {
    "sustained_bradycardia": "urgent",
    "profound_bradycardia":  "emergent",
    "sustained_tachycardia": "urgent",
    "pause":                 "urgent",
    "asystole":              "emergent",
}
NOTIFY_LEVELS = ("urgent", "emergent")       # ordered, mildest first


@dataclass
class Finding:
    """One observation about one window."""
    kind: str
    severity: str
    value: float = float("nan")      # the measurement that triggered it
    detail: str = ""

    @property
    def family(self) -> str:
        return KINDS[self.kind][0]

    @property
    def basis(self) -> str:
        """'rate': needs a gate-accepted window. 'absence': needs leads on."""
        return KINDS[self.kind][1]

    @property
    def notify(self) -> str:
        """'urgent' or 'emergent' if this finding is sent; '' if report only."""
        return NOTIFY.get(self.kind, "")

    def __repr__(self) -> str:
        v = "" if np.isnan(self.value) else f" {self.value:.1f}"
        return f"{self.kind}({self.severity}{v})"


@dataclass
class RateReport:
    """Everything the engine measured on one window."""
    bpm: float = float("nan")               # median rate, for display
    rr_sec: np.ndarray = field(default_factory=lambda: np.array([]))
    slow_run_bpm: float = float("nan")      # slowest rate held for the brady run
    fast_run_bpm: float = float("nan")      # fastest rate held for the tachy run
    slow_sustained_bpm: float = float("nan")  # slowest rate held for 30 s
    fast_sustained_bpm: float = float("nan")  # fastest rate held for 30 s
    qrs_ms: float = float("nan")
    qrs_class: str = ""                     # "narrow" / "uncertain" / "wide" / ""
    n_beats: int = 0
    n_rejected: int = 0                     # detector peaks below the EC13 floor
    longest_gap_sec: float = float("nan")     # longest quiet gap
    unreadable_gap_sec: float = 0.0          # longest gap with activity inside
    gap_at: tuple = ()                       # where the longest quiet gap is: (beat before, beat after), samples
    flat: bool = False
    findings: list = field(default_factory=list)
    carry: list | None = None                # the size memory for the next window (qrs_detect.MEMORY_CARRY)
    peaks: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int64), compare=False,
                              repr=False)    # the beats found, samples from the window's start
    gap_search: object = field(default=None, compare=False,
                               repr=False)   # what the second search did (gap_search.GapSearch); None: none ran

    @property
    def severity(self) -> str:
        if not self.findings:
            return ""
        return max((f.severity for f in self.findings), key=SEVERITY.index)

    def kinds(self) -> set:
        return {f.kind for f in self.findings}


# ---------------------------------------------------------------- classify
# Pure functions: numbers in, findings out. Every threshold boundary is tested
# on these directly, because a synthetic signal cannot land on an exact rate
# (250 Hz quantises RR) or an exact width (4 ms steps).

def classify_rate(slow_bpm: float, fast_bpm: float) -> list:
    """Brady and tachy findings from the rates held over each family's run."""
    out = []
    if not np.isnan(slow_bpm):
        if slow_bpm < HR_BRADY["critical"]:
            out.append(Finding("extreme_bradycardia", "critical", slow_bpm))
        elif slow_bpm < HR_BRADY["warning"]:
            out.append(Finding("bradycardia", "warning", slow_bpm))
        elif slow_bpm < HR_BRADY["info"]:
            out.append(Finding("bradycardia", "info", slow_bpm))
    if not np.isnan(fast_bpm):
        if fast_bpm >= HR_TACHY["critical"]:
            out.append(Finding("extreme_tachycardia", "critical", fast_bpm))
        elif fast_bpm > HR_TACHY["warning"]:
            out.append(Finding("tachycardia", "warning", fast_bpm))
        elif fast_bpm > HR_TACHY["info"]:
            out.append(Finding("tachycardia", "info", fast_bpm))
    return out


def classify_sustained(slow_bpm: float, fast_bpm: float) -> list:
    """Notification findings from the rates held for NOTIFY_SUSTAIN_SEC."""
    out = []
    held = f"held {NOTIFY_SUSTAIN_SEC:.0f} s"
    if not np.isnan(slow_bpm):
        if slow_bpm <= NOTIFY_BRADY_EMERGENT_BPM:
            out.append(Finding("profound_bradycardia", "critical", slow_bpm,
                               detail=f"heart rate {slow_bpm:.0f}, {held}"))
        elif slow_bpm < NOTIFY_BRADY_URGENT_BPM:
            out.append(Finding("sustained_bradycardia", "critical", slow_bpm,
                               detail=f"heart rate {slow_bpm:.0f}, {held}"))
    if not np.isnan(fast_bpm) and fast_bpm >= NOTIFY_TACHY_URGENT_BPM:
        out.append(Finding("sustained_tachycardia", "critical", fast_bpm,
                           detail=f"heart rate {fast_bpm:.0f}, {held}"))
    return out


def classify_width(qrs_ms: float, band_ms=QRS_UNCERTAIN_MS) -> str:
    """'narrow', 'uncertain' or 'wide' against NARROW_QRS_MS; '' if unmeasured."""
    if np.isnan(qrs_ms):
        return ""
    if band_ms is not None and abs(qrs_ms - NARROW_QRS_MS) < band_ms:
        return "uncertain"
    return "wide" if qrs_ms >= NARROW_QRS_MS else "narrow"


def classify_gap(gap_sec: float) -> Finding | None:
    """Pause or asystole for the longest beat-free stretch in a window."""
    if np.isnan(gap_sec):
        return None
    if gap_sec > ASYSTOLE_CRITICAL_SEC:
        return Finding("asystole", "critical", gap_sec,
                       detail=f"no beat for {gap_sec:.1f} s")
    if gap_sec > PAUSE_WARNING_SEC:
        return Finding("pause", "warning", gap_sec,
                       detail=f"no beat for {gap_sec:.1f} s")
    return None


def _trimmed_mean(sorted_rr: np.ndarray, trim: float) -> float:
    n = sorted_rr.size
    k = int(round(n * trim))
    if n - 2 * k < 1:
        k = (n - 1) // 2
    return float(sorted_rr[k:n - k].mean())


def held_rates(rr_sec: np.ndarray, n_beats: int,
               trim: float = RATE_RUN_TRIM) -> tuple[float, float]:
    """(slowest, fastest) rate held over any n consecutive beats.

    The rate of a run is 60 / the mean of its n RR intervals after dropping
    the longest and the shortest round(n * trim) of them: monitor-style
    averaging. NaN when the window holds fewer than n intervals: a run that
    was not seen is not reported, rather than guessed from fewer beats.
    """
    rr = np.asarray(rr_sec, dtype=np.float64)
    if n_beats < 1 or rr.size < n_beats:
        return float("nan"), float("nan")
    runs = np.sort(np.lib.stride_tricks.sliding_window_view(rr, n_beats), axis=1)
    k = int(round(n_beats * trim))
    if n_beats - 2 * k < 1:
        k = (n_beats - 1) // 2
    mean_rr = runs[:, k:n_beats - k].mean(axis=1)
    mean_rr = mean_rr[mean_rr > 0]
    if mean_rr.size == 0:
        return float("nan"), float("nan")
    return float(60.0 / mean_rr.max()), float(60.0 / mean_rr.min())


def held_rates_for(rr_sec: np.ndarray, seconds: float,
                   trim: float = RATE_RUN_TRIM) -> tuple[float, float]:
    """(slowest, fastest) rate held over any run of beats lasting `seconds`.

    For each beat, the run is the fewest following intervals that add up to
    at least `seconds`; its rate is the same monitor-style trimmed mean. NaN
    when no run that long fits in the window.
    """
    rr = np.asarray(rr_sec, dtype=np.float64)
    if rr.size == 0:
        return float("nan"), float("nan")
    cs = np.concatenate([[0.0], np.cumsum(rr)])
    slow = fast = float("nan")
    for i in range(rr.size):
        j = int(np.searchsorted(cs, cs[i] + seconds, side="left"))
        if j > rr.size:
            break
        m = _trimmed_mean(np.sort(rr[i:j]), trim)
        if m <= 0:
            continue
        r = 60.0 / m
        slow = r if np.isnan(slow) else min(slow, r)
        fast = r if np.isnan(fast) else max(fast, r)
    return slow, fast


def rate_findings(rr_sec: np.ndarray) -> tuple[list, dict]:
    """All rate findings for one window's RR intervals, and the held rates.

    Shared by analyse() and by the evaluation's reference, so both sides of
    every comparison run exactly the same rules.
    """
    slow, _ = held_rates(rr_sec, RATE_RUN_BEATS["brady"])
    _, fast = held_rates(rr_sec, RATE_RUN_BEATS["tachy"])
    s_slow, s_fast = held_rates_for(rr_sec, NOTIFY_SUSTAIN_SEC)
    findings = classify_rate(slow, fast) + classify_sustained(s_slow, s_fast)
    return findings, {"slow_run_bpm": slow, "fast_run_bpm": fast,
                      "slow_sustained_bpm": s_slow, "fast_sustained_bpm": s_fast}


# ----------------------------------------------------------------- measure

def long_gaps(x: np.ndarray, peaks, fs: int) -> list:
    """[(start, end, quiet, beat_before, beat_after)] for every gap between the beats longer than PAUSE_WARNING_SEC,
    the window's edges counting, in order: its ends (samples: a beat, or the window's first or last sample), whether it
    is quiet, and whether each end is a beat.

    Only a QUIET gap is a pause: one with ABSENCE_MAX_PTP_MV or more inside it (after trimming GAP_TRIM_AFTER_SEC
    after the beat before, for its T wave, and GAP_TRIM_BEFORE_SEC before the beat after, for its P wave; nothing at a
    window's edge) holds a beat the detector missed or artifact, and is unreadable. analyse and the second search
    (rules/gap_search.py) both read a gap by this one rule.
    """
    edges = np.concatenate([[0], np.asarray(peaks, np.int64), [len(x) - 1]])
    after, before = int(GAP_TRIM_AFTER_SEC * fs), int(GAP_TRIM_BEFORE_SEC * fs)
    out = []
    for i in range(len(edges) - 1):
        g = (edges[i + 1] - edges[i]) / fs
        if g <= PAUSE_WARNING_SEC:
            continue
        a = edges[i] + (after if i > 0 else 0)
        b = edges[i + 1] - (before if i + 1 < len(edges) - 1 else 0)
        inner = x[a:b] if b > a else x[edges[i]:edges[i + 1]]
        quiet = not (inner.size and float(np.ptp(inner)) >= ABSENCE_MAX_PTP_MV)
        out.append((int(edges[i]), int(edges[i + 1]), quiet, i > 0, i + 1 < len(edges) - 1))
    return out


def qrs_amplitudes_mv(x: np.ndarray, peaks: np.ndarray, fs: int) -> np.ndarray:
    """Peak-to-valley amplitude around each detected peak (EC13 definition).

    Noise inside the window adds to the reading, so in a noisy window the
    floor is effectively a little lower than 0.15 mV. The error is towards
    counting a beat, not towards a false asystole.
    """
    half = max(1, int(QRS_AMP_HALF_MS / 1000.0 * fs))
    amps = np.empty(len(peaks))
    for i, p in enumerate(peaks):
        seg = x[max(0, p - half):min(len(x), p + half + 1)]
        amps[i] = float(np.ptp(seg)) if seg.size else 0.0
    return amps


def qrs_widths_ms(x: np.ndarray, peaks: np.ndarray, fs: int) -> np.ndarray:
    """Per-beat QRS width estimate: width of the derivative burst.

    Not a caliper measurement. The slope envelope rises and falls with the
    complex; its width at 30% of its own peak tracks QRS duration. The slope
    passes through zero at the R apex, so a complex shows as two lobes; lobes
    closer than 40 ms are joined, anything further (a noise spike, the T wave)
    is not.

    0.3 and 40 ms have no clinical source and cannot have one. What makes them
    acceptable is agreement with expert measurement within IEC 60601-2-25
    limits, which eval_qrs_width_qtdb measures. On synthetic complexes the
    estimate reads about a quarter short.
    """
    d = np.abs(np.diff(x, prepend=x[0]))
    half = max(1, int(QRS_SEARCH_HALF_MS / 1000.0 * fs))
    bridge = max(1, int(0.040 * fs))
    widths = np.full(len(peaks), np.nan)
    for i, p in enumerate(peaks):
        seg = d[max(0, p - half):min(len(d), p + half + 1)]
        if seg.size < 3:
            continue
        top = int(np.argmax(seg))
        thr = 0.3 * float(seg[top])
        if thr <= 0:
            continue
        above = np.flatnonzero(seg >= thr)
        lo = hi = top
        for j in above[above < top][::-1]:
            if lo - j > bridge:
                break
            lo = j
        for j in above[above > top]:
            if j - hi > bridge:
                break
            hi = j
        widths[i] = (hi - lo + 1) / fs * 1000.0
    return widths


def _median_width(x: np.ndarray, peaks: np.ndarray, fs: int) -> float:
    if len(peaks) < 2:
        return float("nan")
    w = qrs_widths_ms(x, peaks, fs)
    w = w[~np.isnan(w)]
    return float(np.median(w)) if w.size else float("nan")


def detect_beats(x: np.ndarray, fs: int, ref_amp_mv: float | None = None, carry: list | None = None,
                 carry_at: int | None = None, carry_out: list | None = None,
                 p_wave=None, template=None) -> tuple[np.ndarray, int]:
    """R peaks that pass the EC13 amplitude floor, and how many did not.

    ref_amp_mv: the patient's QRS size from the patch-on template
    (template_pairs.patient_qrs_mv), or None before there is one.
    carry, carry_at, carry_out: the size memory going on between windows
    (qrs_detect.detect_qrs).
    p_wave: the patient's P wave from patch-on (rules/p_wave.py), for
    qrs_detect.P_WAVE_CHECK; None before there is one.
    template: the patient's QRS template from patch-on (beat_match.Template),
    for qrs_detect.SHAPE_CHECK; None before there is one.

    Peaks come from the Pan-Tompkins++ decision rules (qrs_detect) with the
    floor applied inside them, not the single-threshold variant in
    features.sqi, which loses every beat in a window that contains one burst
    of large artifact.
    """
    return detect_qrs(x, fs, min_amp_mv=QRS_MIN_AMP_MV, count_rejected=True, ref_amp_mv=ref_amp_mv,
                      carry=carry, carry_at=carry_at, carry_out=carry_out, p_wave=p_wave, template=template)


def analyse(x: np.ndarray, fs: int = TARGET_FS, ref_amp_mv: float | None = None, carry: list | None = None,
            carry_at: int | None = None, p_wave=None, template=None) -> RateReport:
    """Measure one window (model path, millivolts) and return its findings.

    ref_amp_mv: the patient's QRS size from the patch-on template, once the
    app has one (template_pairs.patient_qrs_mv); None before.
    carry: the size memory the window before handed on (its report's carry;
    [] for the first window), or None for none (qrs_detect.MEMORY_CARRY off).
    With it, the report's carry is the memory for the window starting
    carry_at samples into this one (default: the app's stride).
    p_wave: the patient's P wave from patch-on (rules/p_wave.py), used with
    qrs_detect.P_WAVE_CHECK on; None before there is one.
    template: the patient's QRS template from patch-on (beat_match.Template),
    used with qrs_detect.SHAPE_CHECK on; None before there is one.
    With gap_search.GAP_SEARCH on, the second search for missed beats then
    runs on the window (rules/gap_search.py), with the template and the P wave.
    """
    x = np.asarray(x, dtype=np.float64)
    rep = RateReport()
    dur = len(x) / fs
    if carry is not None and carry_at is None:
        carry_at = int(RULES_STRIDE_SEC * fs)

    # Digitally flat: below one step of the converter. A real asystole drifts
    # and carries sensor noise; a constant stream points at the equipment,
    # which ACLS also lists among the causes of a flat line. It is reported as
    # asystole and flagged, so the decision layer can say to check the device.
    if np.ptp(x) < MIN_DYNAMIC_RANGE or np.std(x) < MIN_DYNAMIC_RANGE:
        rep.flat = True
        rep.longest_gap_sec = dur
        if carry is not None:
            rep.carry = qrs_detect.carry_on(carry, carry_at, fs)
        f = classify_gap(dur)
        if f:
            f.detail = "flat trace; check the patch and the device"
            rep.findings.append(f)
        return rep

    more = {} if p_wave is None else {"p_wave": p_wave}    # only when given: the stand-ins take neither
    if template is not None:
        more["template"] = template
    if carry is None:                    # the call as before, so the experiments' stand-in detectors still fit it
        peaks, rep.n_rejected = detect_beats(x, fs, ref_amp_mv, **more)
    else:
        rep.carry = []
        peaks, rep.n_rejected = detect_beats(x, fs, ref_amp_mv, carry=carry, carry_at=carry_at,
                                             carry_out=rep.carry, **more)
    rep.n_beats = len(peaks)
    rep.peaks = np.asarray(peaks, np.int64)

    # Gaps include the window edges: a pause that started before the window
    # is still a pause, measured as at least what the window shows.
    # Known bias, pinned by a test: the R location is not exactly on the apex,
    # so a gap reads a few tens of ms off, in either direction.
    #
    # Only a QUIET gap is a pause (long_gaps): one with 0.5 mV or more inside
    # it (after trimming the T wave of the beat before and the P wave of the
    # beat after) holds a beat the detector missed or artifact, and is
    # unreadable.
    edges = np.concatenate([[0], peaks, [len(x) - 1]])
    quiet, unreadable = 0.0, 0.0
    for a, b, is_quiet, _, _ in long_gaps(x, peaks, fs):
        g = (b - a) / fs
        if not is_quiet:
            unreadable = max(unreadable, g)
        elif g > quiet:
            quiet, rep.gap_at = g, (a, b)
    rep.longest_gap_sec = quiet if quiet else float(np.diff(edges).max() / fs)
    rep.unreadable_gap_sec = unreadable
    f = classify_gap(quiet) if quiet else None
    if f:
        rep.findings.append(f)

    if len(peaks) < 2:
        return _searched(x, fs, rep, template, p_wave)
    rr = np.diff(peaks) / fs
    rr = rr[rr > 0]
    if rr.size == 0:
        return _searched(x, fs, rep, template, p_wave)
    rep.rr_sec = rr
    rep.bpm = float(60.0 / np.median(rr))
    findings, held = rate_findings(rr)
    for k, v in held.items():
        setattr(rep, k, v)
    rep.qrs_ms = _median_width(x, peaks, fs)
    rep.qrs_class = classify_width(rep.qrs_ms)
    rep.findings.extend(findings)
    if (FAST_NARROW_LABEL and not np.isnan(rep.fast_run_bpm)
            and rep.fast_run_bpm >= FAST_NARROW_BPM and rep.qrs_class == "narrow"):
        rep.findings.append(Finding("fast_narrow", "warning", rep.fast_run_bpm,
                                    detail=f"QRS {rep.qrs_ms:.0f} ms"))
    return _searched(x, fs, rep, template, p_wave)


def _searched(x: np.ndarray, fs: int, rep: RateReport, template, p_wave) -> RateReport:
    """rep after the second search for missed beats (rules/gap_search.py) with gap_search.GAP_SEARCH on; rep as it
    is with the switch off."""
    from . import gap_search                      # here, not at the top: gap_search calls this module's rules

    if gap_search.GAP_SEARCH:
        gap_search.search(x, fs, rep, template, p_wave)
    return rep


GUARD_EDGE_SEC = 1.0   # ours: the template guard checks each window's newest stride of beats this far from its end,
                       # where a beat has its whole template window and the beats around it were seen (as
                       # template_pairs.detect_all keeps the middle of each window)


def guard_span(win: int, step: int, fs: int) -> tuple:
    """(lo, hi): the samples of a window whose beats the template guard checks, its newest stride ending
    GUARD_EDGE_SEC before its end. The spans of windows a stride apart follow one another, so every beat is
    checked once."""
    e = int(round(GUARD_EDGE_SEC * fs))
    return max(0, win - step - e), win - e


def template_guard(template, fs: int):
    """A beat_match.TemplateGuard for the patient's QRS template with qrs_detect.TEMPLATE_GUARD on; None with the
    switch off or with no template."""
    if not qrs_detect.TEMPLATE_GUARD or template is None:
        return None
    from .beat_match import TemplateGuard

    return TemplateGuard(template, fs)


def template_stands(guard) -> bool:
    """Whether a window may use the template and the memory handed on: always with qrs_detect.TEMPLATE_GUARD off;
    with it on, only with a template (guard from template_guard) that the guard does not call stale."""
    return not qrs_detect.TEMPLATE_GUARD or (guard is not None and not guard.stale)


def sliding_reports(signal: np.ndarray, fs: int = TARGET_FS,
                    window_sec: float = RULES_WINDOW_SEC,
                    stride_sec: float = RULES_STRIDE_SEC, ref_amp_mv: float | None = None, p_wave=None,
                    template=None):
    """Yield (t_end, report) over a recording at the deployment window/stride.

    t_end is the time in seconds at the end of the window, which is when the
    device would have the data to decide. With qrs_detect.MEMORY_CARRY on,
    each window gets the size memory the window before handed on. p_wave: the
    patient's P wave from patch-on, for qrs_detect.P_WAVE_CHECK; template:
    the patient's QRS template from patch-on, for qrs_detect.SHAPE_CHECK.
    With qrs_detect.TEMPLATE_GUARD on, while the guard says the template no
    longer stands for the patient's beats, or with no template, a window
    runs without the template and without the memory handed on (as the app
    today); the memory starts again empty once the template stands again.
    Each window's newest beats are checked against the template (guard_span).
    """
    win, step = int(window_sec * fs), int(stride_sec * fs)
    guard = template_guard(template, fs)
    lo, hi = guard_span(win, step, fs)
    carry = [] if qrs_detect.MEMORY_CARRY else None
    for start in range(0, len(signal) - win + 1, step):
        on = template_stands(guard)
        x = signal[start:start + win]
        rep = analyse(x, fs, ref_amp_mv, carry=carry if on else None, carry_at=step, p_wave=p_wave,
                      template=template if on else None)
        if qrs_detect.MEMORY_CARRY:
            carry = rep.carry if on else []
        if guard is not None:
            guard.feed(x, rep.peaks, start, lo, hi)
        yield (start + win) / fs, rep


if __name__ == "__main__":
    # Every branch on a signal built for it. Amplitudes in millivolts.
    from ..data.preprocess import bandpass
    from ..config import MODEL_BAND

    fs = TARGET_FS
    rng = np.random.default_rng(0)

    def beats(bpm, seconds=RULES_WINDOW_SEC, qrs_ms=80, r_mv=1.0, gap=None):
        n = int(seconds * fs)
        k = np.arange(n)
        x = np.zeros(n)
        sd = qrs_ms / 1000.0 * fs / 6.0
        t, times = 0.4, []
        while t < seconds - 0.4:
            times.append(t)
            t += 60.0 / bpm
        if gap:
            g0, glen = gap
            times = [s for s in times if s <= g0] + [g0 + glen] + \
                    [s for s in times if s >= g0 + glen + 60.0 / bpm]
        for s in times:
            c = int(round(s * fs))
            x += r_mv * np.exp(-0.5 * ((k - c) / sd) ** 2)
            x += 0.25 * np.exp(-0.5 * ((k - c - 0.22 * fs) / (0.045 * fs)) ** 2)
        return bandpass(x + rng.normal(0, 0.02, n), MODEL_BAND)

    cases = [
        ("normal 70", beats(70)),
        ("bradycardia 55", beats(55)),
        ("bradycardia 45", beats(45)),
        ("extreme brady 35", beats(35)),
        ("sustained brady 28", beats(28)),
        ("tachycardia 105", beats(105)),
        ("tachycardia 115", beats(115)),
        ("extreme tachy 160 narrow", beats(160, qrs_ms=70)),
        ("extreme tachy 160 wide", beats(160, qrs_ms=220)),
        ("sustained tachy 190", beats(190)),
        ("pause 4 s", beats(70, gap=(5.0, 4.0))),
        ("asystole 7 s", beats(70, gap=(5.0, 7.0))),
        ("quiet line (real asystole)",
         bandpass(rng.normal(0, 0.02, int(RULES_WINDOW_SEC * fs)), MODEL_BAND)),
        ("digitally flat", np.zeros(int(RULES_WINDOW_SEC * fs))),
    ]
    for name, s in cases:
        r = analyse(s, fs)
        bpm = "   n/a" if np.isnan(r.bpm) else f"{r.bpm:6.1f}"
        sent = [f.kind for f in r.findings if f.notify]
        print(f"{name:<28} bpm {bpm}  {r.findings or '-'}  notify: {sent or '-'}")
