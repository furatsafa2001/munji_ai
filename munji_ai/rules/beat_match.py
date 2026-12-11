"""The patient's own beat (the template) and how much every beat looks like it.

    from munji_ai.rules import beat_match as bm
    peaks, ext = bm.beat_windows(x, peaks, fs)       # samples around every R peak
    tpl = bm.first_template(peaks / fs, ext, fs)     # patch-on: the first qualifying 10 s
    shape, size = bm.match(ext, tpl, fs)             # every beat against it
    bm.alike(shape, size), bm.unlike(shape, size)
    stored = tpl.to_dict(); tpl = bm.Template.from_dict(stored)   # kept on the phone

Used by the fast narrow rhythm (SVT) rules, docs/fast_narrow_rhythm.md.

Where it comes from
-------------------
Moved unchanged from experiments/template_wct.py: the "dominant" calibration
and the shape and size match that produced every SVT result. Nothing was
retuned in the move; tests/test_beat_match.py checks that both give the same
numbers. The wide (T-wave) match of that file is not moved: the SVT rules do
not use it.

Not the same as rules/beat_template.py. That one is the VF veto's baseline
(the first clear minute, 120 ms before to 200 ms after R) and is left as it is.

The template
------------
Learnt once at patch-on, from the first 10 s stretch (counted from the start
of the wear) with:

- a rate of 40 to 100 bpm, from 6 beats or more;
- one main shape: the beat that most of the stretch's beats match at a
  correlation of 0.90 or more, holding 60% of them. When 80% of the beats
  already match the stretch's median beat, that median is taken as it is.

The template is the median of those beats, so ectopic beats in the stretch are
left out instead of spoiling it.

It stays fixed for the whole wear and is stored on the phone (to_dict /
from_dict), so a restarted app does not learn a new one, perhaps during an
arrhythmia. A new patch learns a new one. Re-learning during a wear was tried
and dropped: it learnt a VT's own shape (VFDB 420).

The match
---------
Every beat is the signal 100 ms either side of its R peak. Its shape is the
best Pearson correlation with the template over shifts of up to 40 ms either
way; its size is its peak-to-peak range, at that shift, over the template's.

    alike    shape 0.90 or more, and size from half to twice the template's
    unlike   shape under 0.60, or size under half or over twice

A beat with no template is neither (NaN).

These are measurement constants, chosen in experiments/template_wct.py, not
clinical thresholds.

Keeping it up to date (TemplateUpdater)
---------------------------------------
A day into a wear the patch-on template no longer fits some patients: on
Icentia11k the rule called 9 to 12% of normal beats unlike it, up to 77% for
one patient. TemplateUpdater keeps the patch-on template and adds a current
one, re-made the way Medtronic ICDs re-make theirs (US 6,745,068, US 7,561,911):
- a beat is used only when its own interval is over 600 ms and within 100 ms
  of the last (not under 40 bpm);
- 1 such beat in 10 is checked against the current template; when over 30 of
  the last 100 checks do not match (alike), the current template is made
  again from such beats of a 10 s stretch (dominant_template);
- never within 5 minutes after 3 or more consecutive beats over 100 bpm (the
  VT definition), whatever they looked like;
- never a shape that matches (0.90) one of the patient's PVCs: a beat unlike
  both templates, premature (under 85% of the interval before) and followed
  by a pause (over 115%).
A beat is unlike only when unlike both templates, alike when alike either
(match_either). Measured in experiments/template_update.py (28 November
2026): normal beats called unlike 9.2% -> 4.3% (train), 11.3% -> 4.6% (val);
PVCs called unlike 78.8% -> 76.7% (val); on VFDB and CUDB no template made, VT
beats unlike unchanged (75.1%). Open: a ventricular rhythm under 100 bpm in a
patient with no earlier PVC passes every guard after about 15 minutes.

Whether the template still stands (TemplateGuard)
-------------------------------------------------
qrs_detect's shape check (SHAPE_CHECK) trusts the patch-on template; where the
template no longer stands for the patient's beats, the check turns real beats
down. TemplateGuard says when: it judges the template the way an ICD judges
its own before re-making it (Medtronic, as above, with TemplateUpdater's
numbers): a usable beat (its interval over 600 ms, under 1.5 s and within
100 ms of the one before) is checked against the template, and when more than
30 of the last 100 checks are not alike, the template is stale. Not alike is
the shape check's own line: the best correlation over the alignment lag under
ALIKE_C (size left out, as the shape check leaves it out). Ours: every usable
beat is checked (an implant checks 1 in 10 to spare its battery), so a change
shows within about 100 beats; the verdict does not wait for 100 checks (more
than 30 not alike among those so far is stale already: falling back sooner
only gives up the fix for a while); and nothing is re-made: while the
template is stale, the caller runs the detector as without it
(qrs_detect.TEMPLATE_GUARD, rate_engine.sliding_reports).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from math import inf

import numpy as np

PRE_SEC = POST_SEC = 0.10      # beat window either side of R
LAG_SEC = 0.04                 # alignment search either side
CAL_SEC = 10.0                 # calibration stretch
CAL_BPM = (40.0, 100.0)        # its rate
CAL_MIN_BEATS = 6
CAL_MATCH = 0.90               # "one shape": a correlation of 0.90 or more ...
CAL_SHARE = 0.80               # ... for 80% of the beats with the median beat (taken at once)
CAL_DOMINANT = 0.60            # ... or for 60% of them with the main shape
ALIKE_C = 0.90                 # alike: keeps the template's shape
UNLIKE_C = 0.60                # unlike: has lost it
SIZE_FACTOR = 2.0              # size outside half to twice: not the same beat
TEMPLATE_VERSION = 1           # bump when the stored form changes


def sizes(fs: int) -> tuple:
    """(samples before R, beat length L, alignment lag) at fs."""
    pre, post, lag = (int(round(v * fs)) for v in (PRE_SEC, POST_SEC, LAG_SEC))
    return pre, pre + post + 1, lag


def beat_windows(x: np.ndarray, peaks: np.ndarray, fs: int) -> tuple:
    """(peaks kept, (n, L + 2 lag) samples around each): the beat window plus
    room to shift it. Beats too close to either end of x are dropped."""
    pre, L, lag = sizes(fs)
    peaks = np.asarray(peaks, np.int64)
    ok = (peaks - pre - lag >= 0) & (peaks - pre + L + lag <= len(x))
    p = peaks[ok]
    if p.size == 0:
        return p, np.zeros((0, L + 2 * lag))
    return p, np.asarray(x)[(p - pre - lag)[:, None] + np.arange(L + 2 * lag)[None, :]]


def _z(a: np.ndarray) -> np.ndarray:
    a = a - a.mean(axis=-1, keepdims=True)
    n = np.sqrt((a * a).sum(axis=-1, keepdims=True))
    return a / np.where(n > 0, n, np.inf)


def best_corr(ext: np.ndarray, tpl: np.ndarray, with_shift: bool = False):
    """Best Pearson correlation of each beat with tpl over the shifts; with
    with_shift, also the shift (0 to 2 lag) where it was found."""
    L = tpl.size
    t = _z(np.asarray(tpl, np.float64)[None, :])[0]
    r, k = np.empty(len(ext)), np.empty(len(ext), np.int64)
    for i in range(0, len(ext), 4096):
        w = _z(np.lib.stride_tricks.sliding_window_view(ext[i:i + 4096], L, axis=1))
        c = w @ t
        r[i:i + 4096], k[i:i + 4096] = c.max(axis=1), c.argmax(axis=1)
    return (r, k) if with_shift else r


def stretch_template(ext: np.ndarray, L: int, lag: int):
    """The stretch's median beat if 80% of its beats match it, else None."""
    if len(ext) < CAL_MIN_BEATS:
        return None
    med = np.median(ext[:, lag:lag + L], axis=0)
    r, k = best_corr(ext, med, with_shift=True)
    good = r >= CAL_MATCH
    if good.mean() < CAL_SHARE:
        return None
    w = np.lib.stride_tricks.sliding_window_view(ext[good], L, axis=1)
    return np.median(w[np.arange(int(good.sum())), k[good]], axis=0)


def dominant_template(ext: np.ndarray, L: int, lag: int):
    """The median of the stretch's main shape if it holds 60% of the beats,
    else None. The main shape is the beat that most beats match at 0.90 or
    more (ties: the one they match best). A stretch that stretch_template
    accepts is taken as it would be."""
    if len(ext) < CAL_MIN_BEATS:
        return None
    quick = stretch_template(ext, L, lag)
    if quick is not None:
        return quick
    R = np.stack([best_corr(ext, ext[i, lag:lag + L]) for i in range(len(ext))])
    m = int(np.argmax((R >= CAL_MATCH).sum(axis=1) + 1e-3 * R.mean(axis=1)))
    good = R[m] >= CAL_MATCH
    if good.sum() < CAL_MIN_BEATS or good.mean() < CAL_DOMINANT:
        return None
    _, k = best_corr(ext[good], ext[m, lag:lag + L], with_shift=True)
    w = np.lib.stride_tricks.sliding_window_view(ext[good], L, axis=1)
    return np.median(w[np.arange(int(good.sum())), k], axis=0)


def calibrations(t: np.ndarray, ext: np.ndarray, fs: int) -> tuple:
    """(stretches, counts): (start s, end s, template) of every CAL_SEC
    stretch, counted from t = 0, that qualifies by rate and shape; and how
    many stretches there were, how many had the rate, how many also one shape.
    t: each beat's time in seconds; ext: beat_windows' samples for those beats."""
    _, L, lag = sizes(fs)
    out, n = [], {"stretches": 0, "rate": 0, "shape": 0}
    if len(t) < CAL_MIN_BEATS:
        return out, n
    edges = np.arange(0.0, t[-1] + CAL_SEC, CAL_SEC)
    idx = np.searchsorted(t, edges)
    n["stretches"] = len(edges) - 1
    for k in range(len(edges) - 1):
        i, j = int(idx[k]), int(idx[k + 1])
        if j - i < CAL_MIN_BEATS or t[j - 1] <= t[i]:
            continue
        bpm = 60.0 * (j - i - 1) / (t[j - 1] - t[i])
        if not CAL_BPM[0] <= bpm <= CAL_BPM[1]:
            continue
        n["rate"] += 1
        tpl = dominant_template(ext[i:j], L, lag)
        if tpl is not None:
            n["shape"] += 1
            out.append((float(edges[k]), float(edges[k + 1]), tpl))
    return out, n


@dataclass
class Template:
    """The patient's own beat: L samples at fs, learnt from start to end
    seconds after the patch went on."""
    waveform: np.ndarray
    fs: int
    start: float
    end: float

    def to_dict(self) -> dict:
        """A JSON-ready form to keep on the phone."""
        return {"version": TEMPLATE_VERSION, "fs": int(self.fs), "start": float(self.start),
                "end": float(self.end), "waveform": [float(v) for v in self.waveform]}

    @classmethod
    def from_dict(cls, d: dict) -> "Template":
        """Back from to_dict. Refuses another version, or a length that does
        not fit its fs: a stored template the code cannot read is not used."""
        if d.get("version") != TEMPLATE_VERSION:
            raise ValueError(f"template version {d.get('version')}, expected {TEMPLATE_VERSION}")
        fs = int(d["fs"])
        w = np.asarray(d["waveform"], np.float64)
        if w.ndim != 1 or w.size != sizes(fs)[1] or not np.all(np.isfinite(w)):
            raise ValueError(f"template of {w.size} samples does not fit fs {fs}")
        return cls(waveform=w, fs=fs, start=float(d["start"]), end=float(d["end"]))


def first_template(t: np.ndarray, ext: np.ndarray, fs: int, blocked=()) -> Template | None:
    """The patch-on template: the first stretch that qualifies and does not
    overlap any (start s, end s) in blocked. In the app nothing is blocked;
    on annotated recordings, stretches touching a ventricular, paced, noisy
    or unknown rhythm are (as the experiments did)."""
    cal, _ = calibrations(t, ext, fs)
    for s, e, w in cal:
        if not any(bs < e and s < be for bs, be in blocked):
            return Template(waveform=np.asarray(w, np.float64), fs=int(fs), start=s, end=e)
    return None


def match(ext: np.ndarray, tpl: Template | None, fs: int) -> tuple:
    """(shape, size) for every beat against the template: the best
    correlation over the shifts, and the peak-to-peak size at that shift over
    the template's. NaN for every beat when there is no template."""
    n = len(ext)
    if tpl is None or n == 0:
        return np.full(n, np.nan), np.full(n, np.nan)
    if int(tpl.fs) != int(fs):
        raise ValueError(f"template at {tpl.fs} Hz, beats at {fs} Hz")
    _, L, _ = sizes(fs)
    r, k = best_corr(ext, tpl.waveform, with_shift=True)
    aligned = np.lib.stride_tricks.sliding_window_view(ext, L, axis=1)[np.arange(n), k]
    size = np.ptp(aligned, axis=1) / max(float(np.ptp(tpl.waveform)), 1e-9)
    return r, size


def alike(shape: np.ndarray, size: np.ndarray, c: float = ALIKE_C) -> np.ndarray:
    """Keeps the template's shape (c or more) and size (half to twice). No
    template (NaN): never alike."""
    with np.errstate(invalid="ignore"):
        return (shape >= c) & (size >= 1.0 / SIZE_FACTOR) & (size <= SIZE_FACTOR)


def unlike(shape: np.ndarray, size: np.ndarray, c: float = UNLIKE_C) -> np.ndarray:
    """Has lost the template's shape (under c) or size (outside half to
    twice). No template (NaN): never unlike."""
    with np.errstate(invalid="ignore"):
        return (shape < c) | (size < 1.0 / SIZE_FACTOR) | (size > SIZE_FACTOR)


# ---------------------------------------------------------------- keeping it up to date
UPD_VERSION = 1
UPD_CHECK_EVERY = 10           # 1 usable beat in 10 is checked
UPD_MONITOR_N = 100            # the last 100 checks ...
UPD_MONITOR_BAD = 30           # ... more than 30 not alike: make it again (Medtronic)
UPD_GUARD_SEC = 300.0          # no learning this long after a fast run
UPD_FAST_RR = 0.60             # an interval under 600 ms: over 100 bpm
UPD_FAST_RUN = 3               # 3 consecutive beats over 100: the VT definition
UPD_SLOW_RR = 60.0 / CAL_BPM[0]
UPD_STEADY_RR = 0.10           # within 100 ms of the last interval (Medtronic)
UPD_PREMATURE = 0.85           # a PVC: premature ...
UPD_PAUSE = 1.15               # ... then a pause
UPD_ECTOPIC_MATCH = 0.90
UPD_ECTOPIC_KEEP = 20


def _rank(shape: np.ndarray, size: np.ndarray) -> np.ndarray:
    """2 alike, 1 neither, 0 unlike."""
    return np.where(alike(shape, size), 2, np.where(unlike(shape, size), 0, 1))


def match_either(ext: np.ndarray, templates: list, fs: int) -> tuple:
    """(shape, size) of every beat against the template it fits best (a
    Template or a waveform each): alike when alike any, unlike only when
    unlike all."""
    best = None
    for tp in templates:
        tpl = tp if isinstance(tp, Template) else Template(np.asarray(tp, float), int(fs), 0.0, 0.0)
        sh, sz = match(ext, tpl, fs)
        if best is None:
            best = (sh, sz)
            continue
        r_new, r_old = _rank(sh, sz), _rank(*best)
        take = (r_new > r_old) | ((r_new == r_old) & (np.nan_to_num(sh, nan=-2) > np.nan_to_num(best[0], nan=-2)))
        best = (np.where(take, sh, best[0]), np.where(take, sz, best[1]))
    n = len(ext)
    return best if best is not None else (np.full(n, np.nan), np.full(n, np.nan))


def _corr0(a: np.ndarray, b: np.ndarray) -> float:
    a, b = _z(np.asarray(a, float)[None])[0], _z(np.asarray(b, float)[None])[0]
    return float(a @ b)


class TemplateUpdater:
    """The patch-on template and a current one, kept up to date (module
    docstring). Feed it the beats of each 10 s stretch, in time order, with
    block(); ask match() for every beat's verdict against both."""

    def __init__(self, template: Template, check_every: int = UPD_CHECK_EVERY):
        self.template = template
        self.fs = int(template.fs)
        _, self.L, self.lag = sizes(self.fs)
        self.current = np.asarray(template.waveform, float).copy()
        self.every = int(check_every)
        self.monitor: deque = deque(maxlen=UPD_MONITOR_N)
        self.n_checked = 0
        self.last_fast = -inf
        self.ectopic: deque = deque(maxlen=UPD_ECTOPIC_KEEP)
        self.log: list = []               # (t_end, t_start, correlation with the patch-on template, bpm)
        self.refused = 0
        self.history: list = [(-inf, self.current.copy())]   # (from t, current waveform)
        self.t_seen = -inf                # the newest beat handed in
        self.new_stream()

    def new_stream(self) -> None:
        """A gap in the signal: intervals do not run across it."""
        self.prev_t = None
        self.prev_rr = None
        self.fast_run = 0

    def match(self, ext: np.ndarray) -> tuple:
        """Against the patch-on and the current template as they stand now."""
        return match_either(ext, [self.template, self.current], self.fs)

    def match_at(self, ext: np.ndarray, t: np.ndarray) -> tuple:
        """Each beat against the patch-on template and the current one as it
        stood at the beat's time t: a beat's verdict does not depend on when
        it is asked for."""
        t = np.asarray(t, float)
        n = len(t)
        sh, sz = np.full(n, np.nan), np.full(n, np.nan)
        if n == 0:
            return sh, sz
        k = np.searchsorted(np.array([h[0] for h in self.history]), t, side="right") - 1
        for j in np.unique(k):
            g = np.flatnonzero(k == j)
            if j == 0 and np.array_equal(self.history[0][1], self.template.waveform):
                sh[g], sz[g] = match(ext[g], self.template, self.fs)
            else:
                sh[g], sz[g] = match_either(ext[g], [self.template, self.history[max(j, 0)][1]], self.fs)
        return sh, sz

    def current_at(self, t: float) -> np.ndarray:
        """The current template as it stood at time t."""
        w = self.history[0][1]
        for t0, wave in self.history:
            if t0 <= t:
                w = wave
        return w

    def forget_before(self, t: float) -> None:
        """Keep only what match_at needs for beats from time t on."""
        k = max(i for i, h in enumerate(self.history) if h[0] <= t) if self.history[0][0] <= t else 0
        if k:
            self.history = [(-inf, self.history[k][1])] + self.history[k + 1:]

    def block(self, t: np.ndarray, ext: np.ndarray, t0: float, t1: float) -> tuple:
        """One stretch's beats (times t in s, windows ext), with the
        stretch's start and end: verdicts with the templates as they stood
        (unlike both, alike either); then the templates are updated."""
        t = np.asarray(t, float)
        n = len(t)
        if n == 0:
            return np.zeros(0, bool), np.zeros(0, bool)
        sh, sz = self.match(ext)
        unlike_all, alike_any = unlike(sh, sz), alike(sh, sz)
        sc, zc = match(ext, Template(self.current, self.fs, 0.0, 0.0), self.fs)
        alc = alike(sc, zc)
        rr_prev = np.diff(np.r_[t[0] if self.prev_t is None else self.prev_t, t])
        if self.prev_t is None:
            rr_prev[0] = np.nan
        before = np.r_[np.nan if self.prev_rr is None else self.prev_rr, rr_prev[:-1]]
        rr_next = np.r_[np.diff(t), np.nan]
        for r in rr_prev:
            self.fast_run = self.fast_run + 1 if r < UPD_FAST_RR else 0
            if self.fast_run >= UPD_FAST_RUN:
                self.last_fast = t1
        with np.errstate(invalid="ignore"):
            pvc_timing = (rr_prev < UPD_PREMATURE * before) & (rr_next > UPD_PAUSE * before)
            usable = (rr_prev > UPD_FAST_RR) & (rr_prev < UPD_SLOW_RR) & (np.abs(rr_prev - before) < UPD_STEADY_RR)
        for k in np.flatnonzero(pvc_timing & unlike_all):
            self.ectopic.append(np.asarray(ext[k], float).copy())
        self.prev_t = float(t[-1])
        self.t_seen = max(self.t_seen, self.prev_t)
        if np.isfinite(rr_prev[-1]):
            self.prev_rr = float(rr_prev[-1])
        for a in alc[usable]:
            if self.n_checked % self.every == 0:
                self.monitor.append(bool(a))
            self.n_checked += 1
        bad = len(self.monitor) - sum(self.monitor)
        if (len(self.monitor) == UPD_MONITOR_N and bad > UPD_MONITOR_BAD and t0 - self.last_fast >= UPD_GUARD_SEC
                and int(usable.sum()) >= CAL_MIN_BEATS):
            cand = dominant_template(np.asarray(ext)[usable], self.L, self.lag)
            if cand is not None:
                if self.ectopic and float(best_corr(np.stack(self.ectopic), cand).max()) >= UPD_ECTOPIC_MATCH:
                    self.refused += 1
                else:
                    self.current = np.asarray(cand, float)
                    self.monitor.clear()
                    self.history.append((float(t1), self.current.copy()))
                    self.log.append((float(t1), float(t0), _corr0(self.current, self.template.waveform),
                                     60.0 / float(np.median(rr_prev[usable]))))
        return unlike_all, alike_any

    def to_dict(self) -> dict:
        """What the phone keeps, so a restarted app goes on where it was.
        Times are not kept (a restarted tracker starts its clock again): the
        guard is kept as the seconds of it left at the newest beat, and a
        restart does not count as time passed."""
        left = 0.0 if self.last_fast == -inf else max(0.0, self.last_fast + UPD_GUARD_SEC - self.t_seen)
        return {"version": UPD_VERSION, "template": self.template.to_dict(), "every": self.every,
                "current": [float(v) for v in self.current], "monitor": [bool(v) for v in self.monitor],
                "n_checked": int(self.n_checked), "guard_left": float(left),
                "ectopic": [[float(v) for v in e] for e in self.ectopic]}

    @classmethod
    def from_dict(cls, d: dict) -> "TemplateUpdater":
        if d.get("version") != UPD_VERSION:
            raise ValueError(f"updater version {d.get('version')}, expected {UPD_VERSION}")
        u = cls(Template.from_dict(d["template"]), int(d["every"]))
        cur = np.asarray(d["current"], float)
        if cur.size != u.L or not np.all(np.isfinite(cur)):
            raise ValueError("stored current template does not fit")
        u.current = cur
        u.history = [(-inf, cur.copy())]
        u.monitor.extend(bool(v) for v in d["monitor"])
        u.n_checked = int(d["n_checked"])
        left = float(d["guard_left"])
        u.last_fast = -inf if left <= 0 else left - UPD_GUARD_SEC     # the new clock starts at 0
        for e in d["ectopic"]:
            e = np.asarray(e, float)
            if e.size == u.L + 2 * u.lag:
                u.ectopic.append(e)
        return u


class TemplateGuard:
    """Whether the patch-on template still stands for the patient's beats (module docstring, "Whether the template
    still stands"). Feed it the beats of each window as they come, each once and in time order, with feed();
    new_stream() after a gap in the signal; stale says whether the shape check should go without it."""

    def __init__(self, template, fs: int | None = None):
        tfs = getattr(template, "fs", None)
        if tfs is not None and fs is not None and int(tfs) != int(fs):
            raise ValueError(f"template at {tfs} Hz, signal at {fs} Hz")
        self.fs = int(tfs or fs)
        self.waveform = np.asarray(getattr(template, "waveform", template), np.float64)
        if self.waveform.shape != (sizes(self.fs)[1],):
            raise ValueError(f"template of {self.waveform.size} samples does not fit fs {self.fs}")
        self.monitor: deque = deque(maxlen=UPD_MONITOR_N)
        self.new_stream()

    def new_stream(self) -> None:
        """A gap in the signal: intervals do not run across it."""
        self.prev_t = None
        self.prev_rr = None

    @property
    def bad(self) -> int:
        """Checks not alike among the last UPD_MONITOR_N."""
        return len(self.monitor) - sum(self.monitor)

    @property
    def stale(self) -> bool:
        """More than UPD_MONITOR_BAD of the last UPD_MONITOR_N checks not alike (of the checks so far, before there
        are that many)."""
        return self.bad > UPD_MONITOR_BAD

    def feed(self, x: np.ndarray, peaks, start: int, lo: int, hi: int) -> int:
        """The beats in peaks from sample lo up to hi of x, a window that starts at sample `start` of the recording,
        each a beat not fed before and later than every one fed before: the usable ones are checked. How many were."""
        pre, L, lag = sizes(self.fs)
        x = np.asarray(x, np.float64)
        p = np.sort(np.asarray(peaks, np.int64))
        n = 0
        for r in p[(p >= lo) & (p < hi)]:
            t = (int(start) + int(r)) / self.fs
            rr = None if self.prev_t is None else t - self.prev_t
            a = int(r) - pre - lag
            if (rr is not None and self.prev_rr is not None and UPD_FAST_RR < rr < UPD_SLOW_RR
                    and abs(rr - self.prev_rr) < UPD_STEADY_RR and a >= 0 and a + L + 2 * lag <= len(x)):
                self.monitor.append(bool(best_corr(x[a:a + L + 2 * lag][None, :], self.waveform)[0] >= ALIKE_C))
                n += 1
            if rr is not None:
                self.prev_rr = rr
            self.prev_t = t
        return n
