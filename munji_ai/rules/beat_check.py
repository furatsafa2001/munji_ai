"""The beat model's second look before a brady or tachycardia alert (and a pause, with its switch on).

    from munji_ai.rules.beat_check import BeatTrack
    track = BeatTrack()
    # every beat window (20 s every 10 s), in order, analysed or not:
    update = track.add_window(signal, start, analysed, centres)
    alerts = decision_layer.on_beat_check(update)
    # the end of a session:
    alerts = decision_layer.on_beat_check(track.flush(signal)) + decision_layer.flush()

Why
---
Most false rate alerts come from beats the rate engine's detector missed
(experiments/rate_alert_why.py). The beat model is a second detector that
already runs on every beat window. Before a brady finding becomes an alert,
the beat model's beats in the same 40 s rate window go through the rate
engine's own rules (report_from_beats): it is kept only if those beats give a
brady finding too (check_findings). Asystole and the rest are never held. A
rate window the beat model did not cover whole keeps every finding: no
evidence against them. Nothing here is new: the windows, the gate line, the dedup, the EC13
floor and the rules are the app's. The rule passed its bars twice
(experiments/beat_check_eval.py, experiments/beat_check_more.py).

Pauses (check_findings with pause=True, config.BEAT_CHECK_PAUSE): a pause was
kept only if the beat model's beats give a pause or an asystole, until 15
December 2026, when the team switched it off (docs/beat_check_pause.md): the
beat model can count a P wave or noise inside a real pause as a beat, and the
check then held the pause. The decision layer then decides pauses at once.

The same check before a tachycardia finding (check_findings with tachy=True,
config.BEAT_CHECK_TACHY): kept only if the beat model's beats give a
tachycardia finding too, any of the family. Every false tachycardia alert on
the new Icentia11k patients was beats counted on top of the real ones, T waves
and noise (experiments/tachy_false_why.py); the beat model marks QRS
complexes. It passed its bars (experiments/tachy_check_eval.py).

The beats, exactly as the evaluation made them
---------------------------------------------
    1. Every beat window the beat model analysed: the device had signal all
       through it (no missing samples) and the gate passed it at the
       morphology line (config.GATE_MIN_P["morphology"]: the mean P(usable)
       of its four 5 s blocks), the same window the app sends on_beats with
       usable=True. Its beats: the centre of each region of the cleaned mask,
       any class (beats_from_mask, train_beat.mask_to_events), as samples.
    2. All windows' beats in time order; a beat within BEAT_DEDUP_SEC of the
       one kept before it is dropped.
    3. R at the largest 5-18 Hz band-passed value within 75 ms (the
       detector's own band and search), and only beats over the EC13 floor
       (0.15 mV peak to valley over +-60 ms): place_and_floor.
A beat is final once no later window can add one before it: beat windows
come every 10 s, so after the window starting at s, every beat before
s + 10 s. A rate window ending at t is checked once its beats are final, 10
to 17.5 s after t (DecisionLayer.on_beat_check).

Portable on purpose (numpy and the detector's own band-pass): the app runs
this in Dart. tests/test_beat_check.py is the behaviour both must match.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..config import (BEAT_CHECK_PAD_SEC, BEAT_DEDUP_SEC, QRS_MIN_AMP_MV, TARGET_FS,
                      WINDOW_SEC, WINDOW_STRIDE_SEC)
from .qrs_detect import LOCATE_MS, _preprocess
from .rate_engine import RateReport, classify_gap, qrs_amplitudes_mv, rate_findings


# ------------------------------------------------------------------ the rule
def report_from_beats(beats, start: int, end: int, fs: int = TARGET_FS) -> RateReport:
    """The rate engine's own rules on given beats (sample indices) in the window [start, end): the longest gap
    (window edges included) and the rate runs. The same as eval_rules_holter.reference_report, which the
    evaluation runs on the labelled beats."""
    beats = np.asarray(beats, np.int64)
    rep = RateReport()
    b = beats[(beats >= start) & (beats < end)] - start
    edges = np.concatenate([[0], b, [end - start - 1]])
    rep.longest_gap_sec = float(np.diff(edges).max() / fs)
    f = classify_gap(rep.longest_gap_sec)
    if f:
        rep.findings.append(f)
    if len(b) >= 2:
        rr = np.diff(b) / fs
        rep.bpm = float(60.0 / np.median(rr))
        findings, held = rate_findings(rr)
        for k, v in held.items():
            setattr(rep, k, v)
        rep.findings.extend(findings)
    return rep


def check_findings(findings, bm_rep: RateReport, tachy: bool = False, pause: bool = True) -> tuple:
    """(kept, held): each brady finding the beat model's report gives no brady finding for is held; with pause,
    also each pause it gives no pause or asystole for; with tachy, also each tachycardia finding (tachycardia,
    extreme or sustained) it gives no tachycardia finding for. Every other finding is kept, an asystole always.
    pause defaults to the rule as measured (True); the app's setting is config.BEAT_CHECK_PAUSE (off), passed by
    the decision layer, which with it off sends no pause here."""
    have = {f.family for f in bm_rep.findings}
    kept, held = [], []
    for f in findings:
        if ((f.family == "brady" and "brady" not in have)
                or (pause and f.kind == "pause" and "absence" not in have)
                or (tachy and f.family == "tachy" and "tachy" not in have)):
            held.append(f)
        else:
            kept.append(f)
    return kept, held


# ------------------------------------------------------------------ the beats
def place_and_floor(x, centres, fs: int = TARGET_FS, x_start: int = 0,
                    pad_sec: float = BEAT_CHECK_PAD_SEC) -> np.ndarray:
    """R at the largest 5-18 Hz band-passed value within 75 ms of each centre, then only beats over the EC13
    floor. x: the signal (model path, millivolts) whose first sample is sample x_start of the recording;
    centres and the result: sample indices of the recording. The band-pass runs over the stretch from pad_sec
    before the first centre to pad_sec after the last, which gives the same values as over the whole
    recording (experiments/detector_compare.place_and_floor), so the app needs only the signal around them."""
    x = np.asarray(x, float)
    c = np.asarray(centres, np.int64) - int(x_start)
    c = c[(c >= 0) & (c < len(x))]
    if not c.size:
        return np.array([], np.int64)
    pad = int(round(pad_sec * fs))
    lo, hi = max(0, int(c.min()) - pad), min(len(x), int(c.max()) + pad + 1)
    bp = np.abs(_preprocess(x[lo:hi], fs)[0])
    half = int(LOCATE_MS / 1000.0 * fs)
    r = np.unique([lo + max(0, k - half) + int(np.argmax(bp[max(0, k - half):min(len(bp), k + half + 1)]))
                   for k in c - lo])
    return (r[qrs_amplitudes_mv(x, r, fs) > QRS_MIN_AMP_MV] + int(x_start)).astype(np.int64)


@dataclass
class BeatUpdate:
    """What one beat window adds to the rate check (DecisionLayer.on_beat_check)."""
    t: float                                                # seconds: when the window ended
    beats: np.ndarray = field(default_factory=lambda: np.array([], np.int64))   # samples that became final
    spans: list = field(default_factory=list)              # (start, end) samples of the window, if analysed
    final: int = -1                                         # beats and spans are final before this sample


class BeatTrack:
    """The beat model's beats for the rate check, kept as the beat windows arrive (signal side)."""

    def __init__(self, fs: int = TARGET_FS):
        self.fs = fs
        self.win = int(round(WINDOW_SEC["beat"] * fs))
        self.stride = int(round(WINDOW_STRIDE_SEC["beat"] * fs))
        self._waiting: list = []                            # beat centres not final yet, sorted
        self._last_kept = -np.inf                           # the last centre kept (dedup)
        self._last_start = None

    def add_window(self, x, start: int, analysed: bool, centres, x_start: int = 0) -> BeatUpdate:
        """One beat window, every one in order on the 10 s grid, analysed or not. x: the signal so far (its
        first sample is sample x_start of the recording; it must reach past the window's end); start: the
        window's first sample; analysed: the beat model ran on it (the device had signal all through and the
        gate passed it at the morphology line); centres: its beats (sample indices of the recording)."""
        start = int(start)
        if self._last_start is not None and start < self._last_start + self.stride:
            raise ValueError(f"beat windows must come in order, {self.stride} samples apart: "
                             f"{start} after {self._last_start}")
        self._last_start = start
        spans = []
        if analysed:
            c = np.asarray(centres, np.int64)
            if c.size and (c.min() < start or c.max() >= start + self.win):
                raise ValueError("a beat centre outside its window")
            spans.append((start, start + self.win))
            self._waiting = sorted(self._waiting + c.tolist())
        final = start + self.stride                         # later windows start here or after
        return BeatUpdate((start + self.win) / self.fs, self._finalise(x, final, x_start), spans, final)

    def flush(self, x, x_start: int = 0) -> BeatUpdate:
        """The end of the session: every beat left is final."""
        end = int(x_start) + len(x)
        return BeatUpdate(end / self.fs, self._finalise(x, None, x_start), [], end)

    def _finalise(self, x, until, x_start: int) -> np.ndarray:
        n = len(self._waiting) if until is None else int(np.searchsorted(self._waiting, until))
        ready, self._waiting = self._waiting[:n], self._waiting[n:]
        kept = []
        for c in ready:
            if c > self._last_kept + BEAT_DEDUP_SEC * self.fs:
                kept.append(c)
                self._last_kept = c
        return place_and_floor(x, kept, self.fs, x_start)
