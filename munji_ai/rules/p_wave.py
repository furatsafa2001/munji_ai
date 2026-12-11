"""The patient's own P wave, learnt at patch-on, and the P-wave check (qrs_detect.P_WAVE_CHECK).

    from munji_ai.rules import p_wave as pw
    p = pw.from_signal(x, fs)            # patch-on: the P wave of the first qualifying 10 s, or None
    pw.is_p(x, r, p, fs)                 # the wave at sample r: the patient's P wave rather than their QRS?
    stored = p.to_dict(); p = pw.PWave.from_dict(stored)     # kept on the phone with the beat template

Why
---
In a heart block the P waves go on at their own rate while the ventricles beat slower, or not at all. The
detector counts P waves as beats once they are big enough next to the QRS: on a synthetic complete heart block
(QRS of 1.0 mV at 21 bpm, P waves at 75 bpm), with P waves of 0.5 mV the rate read 75 bpm whether the size memory
restarts in every window or goes on (6 Dec 2026), so the bradycardia or the standstill is missed; and the memory
that goes on (MEMORY_CARRY) lost CinC 2015 b187l's true bradycardia this way. Monitors meet the same: Philips warns
that in complete heart block P waves taller than 1/5 of the R can be counted and cardiac arrest missed (IntelliVue
manual), and a LINQ II missed the pauses of a paroxysmal AV block by sensing its P waves (Kasai et al. 2025,
PMC11837877). How devices keep P waves out: Philips' ST/AR checks each candidate against the P waves it has learnt
and rejects one that is like them (ST/AR arrhythmia monitoring application note); a wearable defibrillator patent
keeps a QRS template and a P-wave template (US 11,717,687); Medtronic compares suspected oversensed events with the
R-wave template (US 10,328,274). A first try here, the share of a wave's size left at 15 to 40 Hz, failed on
synthetic heart block (a memory that starts on a P wave, wide escape beats, P waves over half the QRS) and was
dropped.

The P wave (learn)
------------------
At patch-on, from the beats of the patch-on stretch (beat_match.first_template) that match its template at 0.90,
their R aligned on it as template_pairs.templates_from_signal aligns them:
  1. each beat's 200 ms that end 120 ms before its R: Philips' P-wave search area;
  2. their median; where it is furthest from its own median level is the P wave, seen from R;
  3. each beat's 120 ms centred there (a normal P wave lasts under 120 ms: Chen et al., Circ Arrhythm
     Electrophysiol 2022), with room to shift 40 ms either way (beat_match.LAG_SEC);
  4. the template: beat_match.stretch_template on them, the median when 80% of 6 or more beats match it at 0.90;
  5. kept only if its size (peak to peak) is at least 1/32 of the QRS template's (Philips: a P wave is at least
     1/32 of the R-wave height).
No P wave (None) when none is that steady before the beats (atrial fibrillation, noise) or there is none at all.

The check (is_p)
----------------
The wave where the detector found it (its R): its 120 ms against the P template and its 200 ms against the QRS
template, each the best correlation over shifts of 40 ms either way, with its size at that shift (beat_match.match's
measures). It is a P wave when it is alike the P template (0.90, half to twice its size: beat_match.alike) and more
like it than like the QRS template. Every constant is from the sources above or from beat_match: nothing is tuned.

Known limits: with no normal rhythm at patch-on there is no P wave to learn (a heart block from the start); a P wave
that changes shape (posture, lead) is no longer known; a wide beat about the P wave's size and as smooth may be
taken for it (synthetic: wide escape beats of 0.4 mV under P waves of 0.5 mV, both taken out, the windows read no
rate; experiments/p_wave_eval.py reports it apart).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import beat_match as bm

SEARCH_FROM_SEC = 0.32         # Philips' P-wave search area: 200 ms wide ...
SEARCH_TO_SEC = 0.12           # ... ending 120 ms before R
P_HALF_SEC = 0.06              # 120 ms in all: a normal P wave lasts under 120 ms (Chen 2022)
MIN_SHARE_OF_R = 1.0 / 32.0    # Philips: a P wave is at least 1/32 of the R-wave height
P_VERSION = 1                  # bump when the stored form changes


@dataclass
class PWave:
    """The patient's P wave and QRS from patch-on, at fs: p is 2 * half + 1 samples centred on the P wave's peak,
    qrs is beat_match's template (100 ms either side of R); the P peak comes before_r_sec before R."""
    p: np.ndarray
    qrs: np.ndarray
    fs: int
    before_r_sec: float
    start: float
    end: float

    def to_dict(self) -> dict:
        """A JSON-ready form to keep on the phone."""
        return {"version": P_VERSION, "fs": int(self.fs), "before_r_sec": float(self.before_r_sec),
                "start": float(self.start), "end": float(self.end), "p": [float(v) for v in self.p],
                "qrs": [float(v) for v in self.qrs]}

    @classmethod
    def from_dict(cls, d: dict) -> "PWave":
        """Back from to_dict. Refuses another version, or lengths that do not fit fs."""
        if d.get("version") != P_VERSION:
            raise ValueError(f"P wave version {d.get('version')}, expected {P_VERSION}")
        fs = int(d["fs"])
        p, q = np.asarray(d["p"], np.float64), np.asarray(d["qrs"], np.float64)
        if p.size != p_len(fs) or q.size != bm.sizes(fs)[1] or not (np.all(np.isfinite(p)) and np.all(np.isfinite(q))):
            raise ValueError(f"a P wave of {p.size} and a QRS of {q.size} samples do not fit fs {fs}")
        return cls(p=p, qrs=q, fs=fs, before_r_sec=float(d["before_r_sec"]), start=float(d["start"]),
                   end=float(d["end"]))


def p_len(fs: int) -> int:
    """The P template's length in samples at fs."""
    return 2 * int(round(P_HALF_SEC * fs)) + 1


def learn(x: np.ndarray, fs: int, peaks: np.ndarray, tpl) -> PWave | None:
    """The P wave of the patch-on stretch (module docstring): peaks, the R peaks the template was learnt from
    (samples of x); tpl, the beat_match.Template. None when there is no steady P wave of 1/32 of the QRS."""
    if tpl is None:
        return None
    x = np.asarray(x, np.float64)
    _, _, lag = bm.sizes(fs)
    p, ext = bm.beat_windows(x, peaks, fs)
    t = p / fs
    idx = np.flatnonzero((t >= tpl.start) & (t < tpl.end))
    if idx.size < bm.CAL_MIN_BEATS:
        return None
    r, k = bm.best_corr(ext[idx], tpl.waveform, with_shift=True)
    good = r >= bm.CAL_MATCH
    centres = p[idx][good] + (k[good] - lag)                 # R, aligned on the template
    a, b = int(round(SEARCH_FROM_SEC * fs)), int(round(SEARCH_TO_SEC * fs))
    centres = centres[centres - a >= 0]
    if centres.size < bm.CAL_MIN_BEATS:
        return None
    area = np.median(x[(centres - a)[:, None] + np.arange(a - b + 1)[None, :]], axis=0)
    before = a - int(np.argmax(np.abs(area - np.median(area))))  # samples from the P wave's peak to R
    half, L = int(round(P_HALF_SEC * fs)), p_len(fs)
    starts = centres - before - half - lag
    starts = starts[(starts >= 0) & (starts + L + 2 * lag <= len(x))]
    if starts.size < bm.CAL_MIN_BEATS:
        return None
    ptpl = bm.stretch_template(x[starts[:, None] + np.arange(L + 2 * lag)[None, :]], L, lag)
    if ptpl is None or np.ptp(ptpl) < MIN_SHARE_OF_R * np.ptp(tpl.waveform):
        return None
    return PWave(p=np.asarray(ptpl, np.float64), qrs=np.asarray(tpl.waveform, np.float64), fs=int(fs),
                 before_r_sec=before / fs, start=float(tpl.start), end=float(tpl.end))


def from_signal(x: np.ndarray, fs: int, blocked=(), search_sec: float | None = None) -> PWave | None:
    """The P wave as the app would learn it at patch-on: template_pairs.templates_from_signal's beats and patch-on
    stretch (the first qualifying 10 s within search_sec, outside the blocked (start, end) spans in seconds)."""
    from ..data import template_pairs as TP

    x = np.asarray(x, np.float64)
    peaks = TP.detect_all(x, fs, end=None if search_sec is None else int(search_sec * fs))
    p, ext = bm.beat_windows(x, peaks, fs)
    if len(p) < bm.CAL_MIN_BEATS:
        return None
    return learn(x, fs, p, bm.first_template(p / fs, ext, fs, blocked=list(blocked)))


def fit(x: np.ndarray, r: int, tpl: np.ndarray, pre: int, lag: int) -> tuple:
    """(correlation, size) of x around sample r against tpl: tpl's length starting pre samples before r, the best
    Pearson correlation over shifts of up to lag either way, and the peak-to-peak size at that shift over tpl's.
    (nan, nan) when it does not fit inside x."""
    L = int(tpl.size)
    a = int(r) - int(pre) - int(lag)
    if a < 0 or a + L + 2 * lag > len(x):
        return float("nan"), float("nan")
    ext = np.asarray(x[a:a + L + 2 * lag], np.float64)[None, :]
    c, k = bm.best_corr(ext, tpl, with_shift=True)
    seg = ext[0, int(k[0]):int(k[0]) + L]
    return float(c[0]), float(np.ptp(seg)) / max(float(np.ptp(tpl)), 1e-12)


def is_p(x: np.ndarray, r: int, pw: PWave | None, fs: int) -> bool:
    """The wave at sample r is the patient's P wave: alike the P template and more like it than like the QRS
    template (module docstring). False with no P wave, or where either does not fit inside x."""
    if pw is None:
        return False
    if int(pw.fs) != int(fs):
        raise ValueError(f"P wave at {pw.fs} Hz, signal at {fs} Hz")
    pre_q, _, lag = bm.sizes(fs)
    cp, sp = fit(x, r, pw.p, (pw.p.size - 1) // 2, lag)
    if not bool(bm.alike(np.array([cp]), np.array([sp]))[0]):
        return False
    cq, _ = fit(x, r, pw.qrs, pre_q, lag)
    return bool(np.isfinite(cq)) and cp > cq
