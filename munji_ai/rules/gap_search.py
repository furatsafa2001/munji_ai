"""A second search for the patient's own beats before a pause or bradycardia alert (switch GAP_SEARCH, off).

    from munji_ai.rules import gap_search as GS
    GS.GAP_SEARCH = True                       # rate_engine.analyse then runs search() on each window
    rep = rate_engine.analyse(x, template=tpl, p_wave=pw)
    rep.gap_search                             # what it did (GapSearch); None when there was nothing to search
    rep.gap_search.withheld                    # each finding it took away or lowered (Withheld), for the doctor

Why
---
Most false brady and pause alerts come from beats the rate engine's detector missed (86% of them:
experiments/rate_alert_why.py), most in patients whose QRS is under 0.5 mV (config.SMALL_QRS_MV). Five changes to the
detector's size memory failed their bars (MEMORY_TRUST, MEMORY_CARRY, SHAPE_CHECK, GAP_ANCHOR, TEMPLATE_GUARD). Loop
recorders leave their first detector alone and search a long interval again before they keep the alert:
  - Medtronic: a second, more sensitive sense, its threshold a share of the R wave before the gap, blanked after a
    beat (its T wave) and before the next (its P wave); beats it finds that leave the gap shorter than the pause line
    reject the pause (US 2021/0267528 A1, read as a summary). False pauses 47% fewer and false bradycardias 95% fewer,
    0.6% and 1.7% of the true ones lost (Passman et al., Heart Rhythm 2017, doi:10.1016/j.hrthm.2017.03.037;
    abstract only).
  - Boston Scientific: the R waves just before a pause checked against the baseline; false pauses 48.6% fewer, every
    true pause kept (Richards et al., PACE 2025, doi:10.1111/pace.70043).
  - Abbott: pauses from undersensed R waves or P waves rejected; false pauses 74.4% fewer, 99.3% of the true kept
    (Gopinathannair et al., J Cardiovasc Electrophysiol 2023, doi:10.1111/jce.16007; abstract only).
experiments/real_check.py's local check (judge_local) searches a gap this way for the evaluations, and called none of
1,471 quiet built pauses and none of CinC 2015's 20 true asystoles no pause (8 Dec 2026). Its search lives here,
moved unchanged (found, wide_of, whole_of, local_beats, local_templates and their constants); real_check imports it,
so the evaluations and the app run one copy.

What it does (search)
---------------------
Only with GAP_SEARCH on, only in a window whose findings hold a pause or a sustained or profound bradycardia (the brady
findings sent: rate_engine.NOTIFY), and only to take such a finding away or to lower it. Every other finding (asystole
among them) and every other field of the report stay as the detector gave them. It runs inside rate_engine.analyse
on the window the engine holds, so nothing waits.
  1. The long intervals: every quiet gap longer than the pause line, window edges counting, for the pause (the
     engine's own rule, rate_engine.long_gaps); every interval between two beats longer than config.GAP_BRADY_RR_SEC
     (1.5 s, under 40 bpm), for the brady finding.
  2. The patient's beat at each one, from the detector's beats within LOCAL_SEC (10 s) before it and after it that
     are alike the patch-on template (beat_match.alike: shape 0.90 or more, size half to twice), learnt as
     judge_local learns (local_templates): both sides together, else the side before, else the side after; 6 beats
     or more with one main shape held by 60% of them (beat_match.dominant_template); its wide span (R - 100 ms to R +
     config.GAP_WIDE_AFTER_SEC, the T wave in) and whole beat from 3 of them.
  3. Inside the interval, trimmed as the engine trims a gap (config.GAP_TRIM_AFTER_SEC after the beat before,
     config.GAP_TRIM_BEFORE_SEC before the beat after): every position compared with that beat (found: the shape and
     the wide span both at beat_match.ALIKE_C or more, half to twice its size, the best one within each refractory
     period of the detector). The threshold is lower than the detector's in two ways: half the beat next to the
     interval, not half the detector's size memory (which held something over twice the beats around it in 87% of
     the size rule's turn-downs: experiments/missed_beats_why.py), and no energy level (the detector weighs squared
     slopes against its running level, so a beat half the size brings about a quarter of the energy).
  4. Guards on every beat found: larger than the EC13 floor (config.QRS_MIN_AMP_MV, peak to valley over +/- 60 ms,
     rate_engine.qrs_amplitudes_mv); not the patient's P wave from patch-on (p_wave.is_p); not the P wave learnt
     here, from the beats of step 2 with p_wave.learn's own rules (team decision, 8 Dec 2026). The last one is for
     the blocked P waves of a 2:1 or paroxysmal AV block: the same P wave stands before each conducted beat.
  5. The same rules again on the detector's beats and the beats kept: the quiet-gap rule and classify_gap for the
     pause, rate_findings for the brady finding.
  6. The verdict. A pause: withheld when the re-run has no quiet gap longer than the pause line. A brady finding:
     withheld when the re-run gives no sustained or profound bradycardia; a profound one the re-run calls sustained
     (31 to 39 bpm) is lowered to the re-run's sustained one (team decision, 8 Dec 2026). A finding that still holds
     is sent as the detector gave it, never raised and never with a shorter gap or a faster rate: if the search took
     a P wave for a beat, the doctor still sees what the detector measured.
UNSURE in any form sends. No template, a template or signal at another rate than TARGET_FS, an asystole in the window
(asystole is out of scope, and the search must not argue with a finding it keeps), an interval where no beat could be
learnt (too few beats alike the template, no main shape, no wide span), or an error: the finding, or every finding
when the cause is the window's, stays as the detector gave it, and the record says why. A brady finding with one
such interval keeps the whole finding (team decision, 8 Dec 2026).

What is kept
------------
RateReport.gap_search (a GapSearch, None when there was nothing to search): every interval looked in, where its beat
came from, every beat found and why any was turned down, the beats added, the re-run's gap and rate, what became of
each finding. Each finding taken away or lowered is also a Withheld: the finding, what was sent instead, the
re-run's gap or rate and the beats found. The decision layer keeps those of windows that counted for the doctor's
report data (DecisionLayer.gap_search_withheld; team decision, 8 Dec 2026); none of it is sent.

Known limits
------------
  - A P wave as narrow as the R wave and at least half its size passes, as in judge_local (real_check.py,
    tests/test_real_check.py: with a QRS of 0.3 mV, of P waves of 0.1 to 0.3 mV and Gaussian widths of 12 to 30 ms
    only the 0.3 mV, 12 ms ones passed both spans). In a complete heart block no P wave stands before the beats, so
    none is learnt here; only a P wave learnt at patch-on can turn such waves down.
  - A beat smaller than half the beats next to the interval is not found, and the alert goes out.
  - A template that no longer fits the patient: few beats alike it, nothing learnt, the alert goes out (less help in
    those patients, never less safety).
  - Not tried: a tall narrow T wave (hyperkalaemia); pacing spikes (the pacemaker limit stays as documented).

The Dart port must match
------------------------
  - The call: in analyse, after the findings, with the switch on; the steps in the order above; the template and
    the P wave as the app holds them (the app passes template= to every rate window; with SHAPE_CHECK off the
    detector does not read it, qrs_detect.detect_qrs).
  - local_beats, local_templates (the side order both, before, after; the median interval within RR_RANGE), wide_of,
    whole_of and found: every position; the Pearson correlation of beat_match.best_corr; size as peak to peak over
    the template's; candidates in order of correlation by a stable sort, then the REFRACTORY rule; float64 throughout.
  - The alike filter (beat_match.match, alike), the guards (rate_engine.qrs_amplitudes_mv, p_wave.learn and is_p), the
    re-run (rate_engine.long_gaps, classify_gap, rate_findings) and the verdicts with their outcome names.
  - tests/test_gap_search.py is the behaviour both must match.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..config import (GAP_BRADY_RR_SEC, GAP_TAPER_SEC, GAP_TRIM_AFTER_SEC, GAP_TRIM_BEFORE_SEC,
                      GAP_WIDE_AFTER_SEC, GAP_WIDE_MIN_BEATS, QRS_MIN_AMP_MV, TARGET_FS)
from . import beat_match as BMT
from . import p_wave as PW
from . import qrs_detect as Q
from . import rate_engine as RE

GAP_SEARCH = False             # ours, under test: off until experiments/gap_search_eval.py passes and the team approves

# ------------------------------------------------------------------ the search, moved from experiments/real_check.py
FS = TARGET_FS                                     # the search works at this rate only
REFRACTORY = int(Q.REFRACTORY_MS / 1000.0 * FS)    # two beats found closer than this: the better one
WIDE_AFTER = int(round(GAP_WIDE_AFTER_SEC * FS))   # the wide span: this far after R
WIDE_MIN_BEATS = GAP_WIDE_MIN_BEATS                # template_wct.wide_template's floor
LOCAL_SEC = BMT.CAL_SEC                            # the beats this close to the gap: the patient's beat now
RR_RANGE = (60.0 / BMT.CAL_BPM[1], 60.0 / BMT.CAL_BPM[0])   # the local interval is kept within this: 0.6 to 1.5 s
WHOLE_AFTER = int(GAP_TRIM_AFTER_SEC * FS)         # the whole beat: to 0.45 s after R, the T wave in
TAPER_SEC = GAP_TAPER_SEC                          # its ends taken to zero over this


def wide_of(x: np.ndarray, beats, tpl) -> np.ndarray | None:
    """The wide template (template_wct.wide_template's): the median wide span of the beats that match the shape
    template at beat_match.CAL_MATCH, each shifted as the shape match shifted it; None from fewer than
    WIDE_MIN_BEATS."""
    x = np.asarray(x, float)
    pre, L, lag = BMT.sizes(FS)
    Lw = pre + WIDE_AFTER + 1
    p, ext = BMT.beat_windows(x, np.asarray(beats, np.int64), FS)
    fits = p - pre - lag + Lw + 2 * lag <= len(x)
    p, ext = p[fits], ext[fits]
    if len(p) == 0:
        return None
    r, k = BMT.best_corr(ext, np.asarray(tpl, float), with_shift=True)
    good = r >= BMT.CAL_MATCH
    if good.sum() < WIDE_MIN_BEATS:
        return None
    wext = x[(p[good] - pre - lag)[:, None] + np.arange(Lw + 2 * lag)[None, :]]
    w = np.lib.stride_tricks.sliding_window_view(wext, Lw, axis=1)[np.arange(int(good.sum())), k[good]]
    return np.median(w, axis=0)


def found(x: np.ndarray, tpl, tplw, a: int, b: int) -> list:
    """[{at, shape, size, wide}] for the beats with their R in [a, b) alike the patient's (shape and size by
    beat_match.alike, and the wide span at beat_match.ALIKE_C or more): every position compared, the best shape
    kept within each REFRACTORY."""
    if tpl is None or tplw is None:
        return []
    x = np.asarray(x, float)
    pre, L, _ = BMT.sizes(FS)
    Lw = len(tplw)
    lo, hi = max(int(a), pre), min(int(b), len(x) - Lw + pre + 1)
    if hi <= lo:
        return []
    pos = np.arange(lo, hi)
    span = (pos - pre)[:, None]
    w, ww = x[span + np.arange(L)[None, :]], x[span + np.arange(Lw)[None, :]]
    r = BMT.best_corr(w, np.asarray(tpl, float))
    rw = BMT.best_corr(ww, np.asarray(tplw, float))
    size = np.ptp(w, axis=1) / max(float(np.ptp(tpl)), 1e-9)
    ok = BMT.alike(r, size) & (rw >= BMT.ALIKE_C)
    out = []
    for i in np.argsort(-np.where(ok, r, -np.inf), kind="stable"):
        if not ok[i]:
            break
        if all(abs(int(pos[i]) - e["at"]) >= REFRACTORY for e in out):
            out.append({"at": int(pos[i]), "shape": float(r[i]), "size": float(size[i]), "wide": float(rw[i])})
    return sorted(out, key=lambda e: e["at"])


def local_beats(ann, g0: int, g1: int, before: bool, after: bool) -> tuple:
    """(before, after): the labelled beats within LOCAL_SEC before the gap's first edge (that beat with them) and
    after its second (that beat with them); empty on a side where the gap reaches the window's edge."""
    ann = np.sort(np.asarray(ann, np.int64))
    w = int(round(LOCAL_SEC * FS))
    b = ann[(ann >= g0 - w) & (ann <= g0)] if before else ann[:0]
    a = ann[(ann >= g1) & (ann <= g1 + w)] if after else ann[:0]
    return b, a


def whole_of(x: np.ndarray, beats, tpl) -> np.ndarray | None:
    """The patient's whole beat, from the shape window's start to WHOLE_AFTER after R: the median of the beats that
    match the shape template at beat_match.CAL_MATCH, aligned as the match aligned them (as wide_of), with the
    straight line between its ends taken away and its ends tapered over TAPER_SEC, so adding it to a signal leaves no
    step; None from fewer than WIDE_MIN_BEATS."""
    x = np.asarray(x, float)
    pre, L, lag = BMT.sizes(FS)
    Lb = pre + WHOLE_AFTER + 1
    p, ext = BMT.beat_windows(x, np.asarray(beats, np.int64), FS)
    fits = p - pre - lag + Lb + 2 * lag <= len(x)
    p, ext = p[fits], ext[fits]
    if len(p) == 0:
        return None
    r, k = BMT.best_corr(ext, np.asarray(tpl, float), with_shift=True)
    good = r >= BMT.CAL_MATCH
    if good.sum() < WIDE_MIN_BEATS:
        return None
    bext = x[(p[good] - pre - lag)[:, None] + np.arange(Lb + 2 * lag)[None, :]]
    w = np.median(np.lib.stride_tricks.sliding_window_view(bext, Lb, axis=1)[np.arange(int(good.sum())), k[good]],
                  axis=0)
    w = w - np.linspace(w[0], w[-1], Lb)
    t = max(1, int(round(TAPER_SEC * FS)))
    ramp = 0.5 - 0.5 * np.cos(np.pi * np.arange(t) / t)
    w[:t] *= ramp
    w[-t:] *= ramp[::-1]
    return w


def local_templates(sig: np.ndarray, beats_all, g0: int, g1: int, before: bool, after: bool) -> dict | None:
    """The patient's beat at the gap [g0, g1] of sig (labelled beats beats_all, positions in sig): {template, wide,
    whole, side, beats, step}: the shape template (beat_match.dominant_template), the wide one (wide_of) and the whole
    beat (whole_of) from the labelled beats within LOCAL_SEC of the gap, both sides together first (when each has
    beats), then the side before, then the side after; the side, the labelled beats used, and their median interval
    (samples, within RR_RANGE; on each side apart, never across the gap). None when no side gives all three."""
    _, L, lag = BMT.sizes(FS)
    b, a = local_beats(beats_all, g0, g1, before, after)
    lo, hi = (int(round(v * FS)) for v in RR_RANGE)
    for side, parts in (("both", (b, a)), ("before", (b,)), ("after", (a,))):
        beats = np.concatenate(parts)
        if len(beats) < BMT.CAL_MIN_BEATS or (side == "both" and not (b.size and a.size)):
            continue
        _, ext = BMT.beat_windows(sig, beats, FS)
        tpl = BMT.dominant_template(ext, L, lag)
        if tpl is None:
            continue
        tplw = wide_of(sig, beats, tpl)
        whole = whole_of(sig, beats, tpl)
        if tplw is None or whole is None:
            continue
        rr = np.concatenate([np.diff(p) for p in parts if len(p) > 1])
        return {"template": np.asarray(tpl, float), "wide": tplw, "whole": whole, "side": side, "beats": beats,
                "step": int(np.clip(np.median(rr), lo, hi))}
    return None


# ------------------------------------------------------------------ its use in the app
AFTER = int(GAP_TRIM_AFTER_SEC * FS)               # searched from this far after the beat before (as long_gaps)
BEFORE = int(GAP_TRIM_BEFORE_SEC * FS)             # ... to this far before the beat after
BRADY_ALERTS = ("sustained_bradycardia", "profound_bradycardia")   # the brady findings sent (rate_engine.NOTIFY)

# What became of a finding searched (GapSearch.outcome).
WITHHELD = "withheld"                    # taken away: nothing is sent for it
LOWERED = "lowered"                      # profound bradycardia sent as the re-run's sustained one
KEPT = "kept"                            # judged, and it still holds: sent as the detector gave it
NOT_JUDGED = "kept: not judged"          # UNSURE in any form: sent as the detector gave it

# Why nothing could be judged (GapSearch.why for the window, Interval.unsure for one interval).
NO_TEMPLATE = "no patch-on template"
OTHER_RATE = "the signal or the template is not at TARGET_FS"
ASYSTOLE_HERE = "an asystole in the window: not searched"
NO_LOCAL = "no beat of the patient's learnt next to it"

# Why a beat found was turned down (its "why"; "" when kept).
UNDER_FLOOR = "EC13 floor"
P_PATCH_ON = "P wave (patch-on)"
P_HERE = "P wave (learnt here)"


@dataclass
class Interval:
    """One long interval the search looked in: its ends (samples of the window: a beat, or the window's first or last
    sample), what it was searched for, the part searched [lo, hi), where its beat was learnt, and every beat alike it
    found there ({at, shape, size, wide, amp_mv, kept, why}: why it was turned down, "" when kept)."""
    start: int
    end: int
    beat_before: bool
    beat_after: bool
    pause: bool = False                  # a quiet gap longer than the pause line
    brady: bool = False                  # between two beats, longer than config.GAP_BRADY_RR_SEC
    lo: int = 0
    hi: int = 0
    side: str = ""                       # "both", "before" or "after" (local_templates); "" when none
    unsure: str = ""                     # why nothing could be judged here; "" when the beat was learnt
    p_here: bool = False                 # a P wave was learnt from the beats next to it
    found: list = field(default_factory=list)


@dataclass
class Withheld:
    """A finding the search took away (sent: None) or lowered (sent: the finding sent instead), for the doctor's report
    data. rerun: the re-run's longest quiet gap (s) for a pause, its slowest rate held 30 s (bpm) for a brady finding.
    beats_sec: the beats found that changed it, seconds from the window's start; a beat found at s was at
    t - window_sec + s, t the window's end."""
    finding: object
    sent: object
    rerun: float
    beats_sec: tuple
    window_sec: float

    def as_dict(self) -> dict:
        """A JSON-ready form for the doctor's report data."""
        return {"kind": self.finding.kind, "value": float(self.finding.value),
                "sent": None if self.sent is None else self.sent.kind,
                "sent_value": None if self.sent is None else float(self.sent.value), "rerun": float(self.rerun),
                "beats_sec": [float(s) for s in self.beats_sec], "window_sec": float(self.window_sec)}


@dataclass
class GapSearch:
    """What the search did to one window (rate_engine.RateReport.gap_search)."""
    why: str = ""                        # why nothing was searched; "" when it searched
    outcome: dict = field(default_factory=dict)        # kind searched -> WITHHELD, LOWERED, KEPT or NOT_JUDGED
    intervals: list = field(default_factory=list)      # Interval, in order
    added: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int64))   # the beats kept, samples
    rerun_gap_sec: float = float("nan")  # the re-run's longest quiet gap (0.0: none longer than the pause line)
    rerun_slow_bpm: float = float("nan")  # the re-run's slowest rate held 30 s
    withheld: list = field(default_factory=list)       # Withheld, one per finding taken away or lowered


def _as_template(template, fs: int):
    """The patch-on template as a beat_match.Template (qrs_detect takes the same, or its waveform at fs)."""
    if template is None or hasattr(template, "waveform"):
        return template
    return BMT.Template(np.asarray(template, np.float64), int(fs), 0.0, 0.0)


def _intervals(x: np.ndarray, peaks: np.ndarray, fs: int, pause: bool, brady: bool) -> list:
    """The long intervals to search, in order: the quiet gaps longer than the pause line (with a pause finding) and the
    intervals between two beats longer than GAP_BRADY_RR_SEC (with a brady finding); one Interval for both when the
    same."""
    out: dict = {}
    if pause:
        for a, b, quiet, before, after in RE.long_gaps(x, peaks, fs):
            if quiet:
                out[(a, b)] = Interval(a, b, before, after, pause=True)
    if brady:
        for a, b in zip(peaks[:-1].tolist(), peaks[1:].tolist()):
            if (b - a) / fs > GAP_BRADY_RR_SEC:
                out.setdefault((a, b), Interval(a, b, True, True)).brady = True
    for iv in out.values():
        iv.lo = iv.start + (AFTER if iv.beat_before else 0)
        iv.hi = iv.end - (BEFORE if iv.beat_after else 0)
    return [out[k] for k in sorted(out)]


def _look(x: np.ndarray, fs: int, iv: Interval, alike_beats: np.ndarray, p_wave) -> None:
    """Fill iv: the patient's beat next to it (local_templates), the beats alike it inside [lo, hi) (found), and the
    guards on each (the EC13 floor, the patch-on P wave, the P wave learnt here)."""
    loc = local_templates(x, alike_beats, iv.start, iv.end, iv.beat_before, iv.beat_after)
    if loc is None:
        iv.unsure = NO_LOCAL
        return
    iv.side = loc["side"]
    here = BMT.Template(loc["template"], int(fs), 0.0, len(x) / fs + 1.0)   # every beat it was learnt from
    p_here = PW.learn(x, fs, loc["beats"], here)
    iv.p_here = p_here is not None
    for e in found(x, loc["template"], loc["wide"], iv.lo, iv.hi):
        e["amp_mv"] = float(RE.qrs_amplitudes_mv(x, np.array([e["at"]]), fs)[0])
        if e["amp_mv"] <= QRS_MIN_AMP_MV:
            e["why"] = UNDER_FLOOR
        elif PW.is_p(x, e["at"], p_wave, fs):
            e["why"] = P_PATCH_ON
        elif PW.is_p(x, e["at"], p_here, fs):
            e["why"] = P_HERE
        else:
            e["why"] = ""
        e["kept"] = not e["why"]
        iv.found.append(e)


def _longest_quiet(x: np.ndarray, beats: np.ndarray, fs: int) -> float:
    """The longest quiet gap longer than the pause line by the engine's rule (rate_engine.long_gaps); 0.0 when none."""
    return max([(b - a) / fs for a, b, quiet, _, _ in RE.long_gaps(x, beats, fs) if quiet], default=0.0)


def _judge(x: np.ndarray, fs: int, rep, template, p_wave, gs: GapSearch) -> list:
    """Steps 1 to 6 (module docstring) on one window; gs filled in. The window's findings after the search."""
    peaks = np.sort(np.asarray(rep.peaks, np.int64))
    pause = next((f for f in rep.findings if f.kind == "pause"), None)
    brady = next((f for f in rep.findings if f.kind in BRADY_ALERTS), None)
    p, ext = BMT.beat_windows(x, peaks, fs)
    shape, size = BMT.match(ext, template, fs)
    alike_beats = p[BMT.alike(shape, size)]
    gs.intervals = _intervals(x, peaks, fs, pause is not None, brady is not None)
    for iv in gs.intervals:
        _look(x, fs, iv, alike_beats, p_wave)
    gs.added = np.asarray(sorted(e["at"] for iv in gs.intervals for e in iv.found if e["kept"]), np.int64)
    beats = np.union1d(peaks, gs.added)
    gs.rerun_gap_sec = _longest_quiet(x, beats, fs)
    rr = np.diff(beats) / fs
    found_again, held = RE.rate_findings(rr[rr > 0])
    gs.rerun_slow_bpm = float(held["slow_sustained_bpm"])
    window_sec = len(x) / fs

    def beats_in(which: str) -> tuple:
        return tuple(e["at"] / fs for iv in gs.intervals if getattr(iv, which) for e in iv.found if e["kept"])

    out = list(rep.findings)
    if pause is not None:
        if any(iv.unsure for iv in gs.intervals if iv.pause):
            gs.outcome[pause.kind] = NOT_JUDGED
        elif RE.classify_gap(gs.rerun_gap_sec) is None:
            gs.outcome[pause.kind] = WITHHELD
            out = [f for f in out if f is not pause]
            gs.withheld.append(Withheld(pause, None, gs.rerun_gap_sec, beats_in("pause"), window_sec))
        else:
            gs.outcome[pause.kind] = KEPT
    if brady is not None:
        now = next((f for f in found_again if f.kind in BRADY_ALERTS), None)
        if any(iv.unsure for iv in gs.intervals if iv.brady):
            gs.outcome[brady.kind] = NOT_JUDGED
        elif now is None:
            gs.outcome[brady.kind] = WITHHELD
            out = [f for f in out if f is not brady]
            gs.withheld.append(Withheld(brady, None, gs.rerun_slow_bpm, beats_in("brady"), window_sec))
        elif BRADY_ALERTS.index(now.kind) < BRADY_ALERTS.index(brady.kind):
            gs.outcome[brady.kind] = LOWERED
            out = [now if f is brady else f for f in out]
            gs.withheld.append(Withheld(brady, now, gs.rerun_slow_bpm, beats_in("brady"), window_sec))
        else:
            gs.outcome[brady.kind] = KEPT
    return out


def search(x: np.ndarray, fs: int, rep, template=None, p_wave=None) -> None:
    """The second search on one window, in place (module docstring): rep.findings after it, rep.gap_search what it did.
    x: the window the report was measured on (model path, mV); rep: rate_engine.analyse's report for it (its peaks
    and findings); template: the patient's QRS template from patch-on (beat_match.Template, or its waveform at fs);
    p_wave: the patient's P wave from patch-on (p_wave.PWave) or None. A window with no pause and no sustained or
    profound bradycardia is left alone (rep.gap_search stays None). The findings change only once every step has
    run: an error leaves all of them as the detector gave them, and says so in rep.gap_search.why."""
    searched = [f.kind for f in rep.findings if f.kind == "pause" or f.kind in BRADY_ALERTS]
    if not searched:
        return
    gs = GapSearch(outcome={k: NOT_JUDGED for k in searched})
    rep.gap_search = gs
    try:
        template = _as_template(template, fs)
        if template is None:
            gs.why = NO_TEMPLATE
            return
        if int(fs) != FS or int(template.fs) != FS:
            gs.why = OTHER_RATE
            return
        if any(f.kind == "asystole" for f in rep.findings):
            gs.why = ASYSTOLE_HERE
            return
        findings = _judge(np.asarray(x, np.float64), int(fs), rep, template, p_wave, gs)
    except Exception as e:                         # UNSURE in any form sends: every finding as the detector gave it
        rep.gap_search = GapSearch(why=f"error: {type(e).__name__}: {e}", outcome={k: NOT_JUDGED for k in searched})
        return
    rep.findings = findings
