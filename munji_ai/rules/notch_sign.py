"""The notch sign: the patient's own QRS complexes, found under artifact.

    from munji_ai.rules.notch_sign import hf_template, notch_beats, notch_windows
    tpl = hf_template(wide_template, fs)            # once, from the patch-on template
    beats = notch_beats(window_mv, fs, tpl, t0)     # [(time_s, unlike, plausible)] per window

Why
---
Tremor at 4 to 9 Hz makes ShockableNet call VF/VT while the heart is beating
normally underneath (docs/tremor_stress.md). Clinicians tell tremor
pseudo-VT from real VT by the patient's own QRS complexes showing through
the artifact: as spikes among the artifact waves ("Spike" sign) or as notches
on them ("Notch" sign), marching at the sinus rate (Huang et al., Int J
Cardiol 2006; 111:163-5; Knight et al., NEJM 1999; CMAJ 2015). VF has no
organised QRS complexes.

The first try (docs/own_beat_check.md) looked for them with the template
comparator on the whole signal and failed bar S: it called VF waves the
patient's own beats. VF waves and tremor are slow (VF's dominant frequency on
the surface ECG is about 4 to 7 Hz: 5.25 +/- 0.64 Hz in humans, Clayton
et al. 1995 4.1 to 5.2 Hz; tremor 4 to 12 Hz, MDS 2018 consensus), and a QRS
complex is sharp. So this looks only at the sharp part of the signal, where
VF and tremor have little energy and the QRS has most of its signal-to-noise
(Thakor, Webster and Tompkins 1984: a QRS filter is best centred at 17 Hz).

Steps (all values in config.py, NOTCH_*)
----------------------------------------
1. Band-pass 15 to 40 Hz (Butterworth, zero phase). 15 Hz: above the tremor
   and VF bands, at the QRS's best band (Thakor 1984). 40 Hz: the top of the
   model path (config.MODEL_BAND) and of the ECG monitoring bandwidth.
2. Square and integrate over 150 ms (Pan and Tompkins 1985: the width of the
   widest QRS).
3. Candidates: peaks of the integrated signal at least 231 ms apart (the
   refractory period of rules/qrs_detect.py, Pan-Tompkins++).
4. A candidate is a sharp peak if above Pan-Tompkins' threshold
   NPK + 0.25 (SPK - NPK), where SPK, the signal level, is the patient's own
   QRS in this band, from the patch-on template (ours: fixed, so VF cannot
   teach it a lower level), and NPK, the noise level, is the median of this
   window's candidates under 0.25 SPK (ours: the window's own, two passes).
5. Pan-Tompkins' T-wave rule (as rules/qrs_detect.py): a sharp peak within
   360 ms after the last beat, with a mean slope over 70 ms under 0.6 of
   that beat's, is its T wave and dropped (the development check found most
   false own beats about 0.35 s after a real beat).
6. Its shape in the band is compared with the template's over 120 ms (the
   upper limit of a normal QRS), allowing +/- 12 ms of alignment: Pearson
   correlation 0.90 or more is the patient's own (alike): the project's own
   "alike" (beat_match.ALIKE_C). The first runs used 0.70, Medtronic
   Wavelet's nominal match (Klein et al. 2006); the development check
   replaced it by a rule fixed before it ran (docs/notch_sign.md).

The output is the decision layer's beat format, (time, unlike, plausible),
one per sharp peak, plausible always True. The decision layer then holds a
VF/VT alert only if, through the 17.5 s that confirmed it, the patient's own
beats kept coming (no gap over 3 s), every interval between them was over
0.4 s (under 150 bpm), and they were more than half of the sharp peaks
(decision_layer._own_beat_hold).

Processing is per ShockableNet window (5 s), zero phase, like the rest of
the model path; peaks within NOTCH_EDGE_SEC of the window's edges are left to
the overlapping window, where they sit in the middle.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import signal as sig

from munji_ai import config as C


@dataclass
class HFTemplate:
    """The patient's own QRS in the notch band, from the patch-on template."""
    wave: np.ndarray        # the band-passed QRS, NOTCH_HALF_MS either side of its anchor
    sign: int               # +1 or -1: the polarity of its largest swing (the anchor)
    spk: float              # its peak in the integrated signal (Pan-Tompkins' signal level)
    fs: int


def _sos(fs: int):
    nyq = fs / 2.0
    lo, hi = C.NOTCH_BAND_HZ
    return sig.butter(C.NOTCH_FILTER_ORDER, [lo / nyq, min(hi, nyq * 0.99) / nyq], btype="band", output="sos")


def _sizes(fs: int) -> dict:
    ms = lambda v: max(int(round(v / 1000.0 * fs)), 1)      # noqa: E731
    return {"integ": ms(C.NOTCH_INTEGRATION_MS), "refr": ms(C.NOTCH_REFRACTORY_MS),
            "half": ms(C.NOTCH_HALF_MS), "lag": ms(C.NOTCH_ALIGN_MS), "locate": ms(C.NOTCH_LOCATE_MS),
            "edge": ms(C.NOTCH_EDGE_SEC * 1000.0), "twave": ms(C.NOTCH_T_WAVE_MS),
            "slope": ms(C.NOTCH_SLOPE_MS / 2.0)}


def band(X: np.ndarray, fs: int) -> np.ndarray:
    """The notch band of each row (or of one signal), zero phase."""
    return sig.sosfiltfilt(_sos(fs), np.asarray(X, np.float64), axis=-1)


def integrate(bp: np.ndarray, fs: int) -> np.ndarray:
    """Squared and averaged over the integration window, centred (no delay)."""
    w = _sizes(fs)["integ"]
    k = np.ones(w) / w
    sq = np.asarray(bp, np.float64) ** 2
    if sq.ndim == 1:
        return np.convolve(sq, k, mode="same")
    return np.stack([np.convolve(r, k, mode="same") for r in sq])


def _z(v: np.ndarray) -> np.ndarray:
    v = v - v.mean(axis=-1, keepdims=True)
    n = np.sqrt((v * v).sum(axis=-1, keepdims=True))
    return v / np.where(n > 0, n, 1.0)


def hf_template(wide: np.ndarray, fs: int, r_index: int | None = None) -> HFTemplate | None:
    """From the patch-on wide template (template_pairs.templates_from_signal:
    the median beat, R at WIDE_PRE_SEC). None if it has no usable QRS."""
    from munji_ai.data.template_pairs import wide_sizes

    w = np.asarray(wide, np.float64)
    r = wide_sizes(fs)[0] if r_index is None else int(r_index)
    s = _sizes(fs)
    bp = band(w, fs)
    lo, hi = max(0, r - s["locate"]), min(len(w), r + s["locate"] + 1)
    a = lo + int(np.argmax(np.abs(bp[lo:hi])))
    if a - s["half"] < 0 or a + s["half"] + 1 > len(w):
        return None
    spk = float(np.max(integrate(bp, fs)[lo:hi]))
    if not np.isfinite(spk) or spk <= 0:
        return None
    return HFTemplate(wave=bp[a - s["half"]:a + s["half"] + 1].copy(), sign=1 if bp[a] >= 0 else -1,
                      spk=spk, fs=fs)


def _row_beats(bp: np.ndarray, e: np.ndarray, tpl: HFTemplate, t0: float, fs: int,
               match: float = C.NOTCH_MATCH, t_wave: bool = C.NOTCH_T_WAVE) -> list:
    """The sharp peaks of one window: [(time_s, unlike, True)].

    With t_wave, Pan-Tompkins' T-wave rule: a peak within NOTCH_T_WAVE_MS
    after the last beat, with a mean slope under NOTCH_T_SLOPE of that
    beat's, is dropped. The rule looks back, so a peak is reported only once
    a full T-wave span of this window lies before it (NOTCH_EDGE_SEC +
    NOTCH_T_WAVE_MS from the start); the overlapping window, where it sits
    later, reports the ones before."""
    s = _sizes(fs)
    n = len(bp)
    cand, _ = sig.find_peaks(e, distance=s["refr"])
    if cand.size == 0:
        return []
    h = e[cand]
    lowf = C.NOTCH_THRESHOLD_FRACTION
    noise = h[h <= lowf * tpl.spk]
    npk = float(np.median(noise)) if noise.size else 0.0
    thr = npk + lowf * (tpl.spk - npk)
    keep = cand[h > thr]
    t_ref = _z(tpl.wave)
    span = s["half"] + s["lag"]
    d = np.abs(np.diff(bp, prepend=bp[0]))
    peaks = []                                              # (anchor, corr, slope), in time order
    for c in keep:
        lo, hi = max(0, c - s["locate"]), min(n, c + s["locate"] + 1)
        a = lo + int(np.argmax(tpl.sign * bp[lo:hi]))
        if a - span < 0 or a + span + 1 > n:
            continue
        segs = np.stack([bp[a + k - s["half"]:a + k + s["half"] + 1] for k in range(-s["lag"], s["lag"] + 1)])
        corr = float(np.max(_z(segs) @ t_ref))
        slope = float(np.mean(d[max(0, a - s["slope"]):a + s["slope"] + 1]))
        peaks.append((a, corr, slope))
    beats = []
    for a, corr, slope in sorted(peaks):
        if t_wave and beats and a - beats[-1][0] <= s["twave"] and slope < C.NOTCH_T_SLOPE * beats[-1][2]:
            continue                                        # the last beat's T wave
        beats.append((a, corr, slope))
    first = s["edge"] + (s["twave"] if t_wave else 0)
    return [(t0 + a / fs, corr < match, True) for a, corr, _ in beats
            if first <= a < n - s["edge"]]                  # the overlapping window has the others


def notch_windows(x: np.ndarray, fs: int, tpl: HFTemplate | None, ends: np.ndarray,
                  win_sec: float | None = None, match: float | None = None,
                  t_wave: bool | None = None) -> list:
    """For each window ending at ends[i] (seconds), its sharp peaks, each
    window processed on its own as the app does. None for every window when
    there is no template. match: the shape threshold (default NOTCH_MATCH;
    other values for experiments only)."""
    match = C.NOTCH_MATCH if match is None else float(match)
    t_wave = C.NOTCH_T_WAVE if t_wave is None else bool(t_wave)
    ends = np.asarray(ends, float)
    if tpl is None:
        return [None] * len(ends)
    win = int(round((C.WINDOW_SEC["shockable"] if win_sec is None else win_sec) * fs))
    x = np.asarray(x, np.float64)
    stops = np.round(ends * fs).astype(np.int64)
    ok = (stops - win >= 0) & (stops <= len(x))
    out = [[] for _ in ends]
    idx = np.flatnonzero(ok)
    for i0 in range(0, len(idx), 4096):
        part = idx[i0:i0 + 4096]
        W = x[(stops[part] - win)[:, None] + np.arange(win)[None, :]]
        BP = band(W, fs)
        E = integrate(BP, fs)
        for j, i in enumerate(part):
            out[i] = _row_beats(BP[j], E[j], tpl, (stops[i] - win) / fs, fs, match, t_wave)
    return out


def sent_beats(per_window: list) -> list:
    """The beats of overlapping windows as the decision layer keeps them: in
    window order, a beat only if over BEAT_DEDUP_SEC after the last one kept
    (the same beat seen by two windows can differ by a sample)."""
    out, last = [], -np.inf
    for w in per_window:
        for b in sorted((float(b[0]), bool(b[1]), bool(b[2])) for b in (w or [])):
            if b[0] > last + C.BEAT_DEDUP_SEC:
                out.append(b)
                last = b[0]
    return out


def notch_beats(x_window: np.ndarray, fs: int, tpl: HFTemplate | None, t0: float = 0.0) -> list | None:
    """One window's sharp peaks [(time_s, unlike, True)], t0 its start time;
    None without a template."""
    if tpl is None:
        return None
    xw = np.asarray(x_window, np.float64)
    got = notch_windows(xw, fs, tpl, np.array([len(xw) / fs]), win_sec=len(xw) / fs)[0]
    return [(t0 + b[0], b[1], b[2]) for b in got]
