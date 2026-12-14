"""Raw ECG in, structured findings out.

    from munji_ai.inference.pipeline import BeatPipeline

    pipe = BeatPipeline()                  # loads both checkpoints
    result = pipe.process(signal, fs=250)  # the patch records at 250 Hz

    result.quality      per 5 s window: P(usable) and the pass decision
    result.beats        (sample, class) for every beat in a passed window
    result.burden       PVC share over the configured window, with its tier
    result.rejected     how many windows the gate refused, and why

Or from the command line, against a cached window:

    python -m munji_ai.inference.pipeline --cache data/cache --split val --n 20


WHAT THIS IS FOR
----------------
The models are trained and the evaluation tools report on cached windows, but
nothing took a raw signal end to end. The app and the backend need one entry
point with a fixed contract, and the decision layer needs model output in a
shape it can consume.

This is that entry point for the two models in this half of the project: the
quality gate and the beat segmenter. It returns findings, not alerts. Deciding
what to tell a caregiver means weighing these against the rhythm classifier,
the shockable detector and the rate rules, and that arbitration belongs in one
place, not four.


THE ORDER IS THE ARCHITECTURE
-----------------------------
    resample to 250 Hz (the patch already records at 250; the public data
                        these models learnt from comes at 128 to 360 Hz)
    filter 0.5 - 40 Hz, notch (50 Hz zero-phase as in training; the app's
                        path, app=True, the same zero-phase response on the
                        stream with the notch at config.DEVICE_MAINS_HZ, 60 Hz:
                        app_model_path)
    normalise (median and IQR)
    window into 5 s for the gate
    gate every window
    run the beat segmenter only on 20 s spans the gate passed
    read beats off the mask, drop regions under 60 ms
    accumulate PVC burden

This reference reads back-to-back 20 s spans. The app runs the beat model on
20 s windows every 10 s, so each beat is seen twice, and keeps one of any two
beats closer than config.BEAT_DEDUP_SEC (decision_layer.on_beats,
rules/beat_check.py). The models and the post-processing are the same; the
app's input, outputs and post-processing are in exports/beat_segmenter.json
and exports/quality_gate.json.

The gate runs first and the segmenter never sees what it refused. Evaluating
the segmenter on windows the gate would have dropped charges its mistakes to
the wrong model, which is why gated_beat.py exists and why this follows the
same order.

Sub-window decisions combine by config.GATE_COMBINER, which is "mean" because
it was measured that way: under "min" the rejected windows scored better than
the kept ones, meaning the gate was discarding windows the segmenter handled.


A KNOWN MISMATCH, MEASURED HERE RATHER THAN ASSUMED
---------------------------------------------------
Training used filtfilt, which runs the filter forwards and backwards and so
has no phase delay. Measured R-peak drift against annotations was 0 samples.

A device cannot do that on the whole recording: filtering backwards needs the
future. The first device path filtered forward only (causal_model_path,
`causal=True`), which shifts peaks and bends the wave's shape. Measured on
22 Nov 2026 (this file's CLI, 487 matched peaks): R peaks median +8.0 ms,
p10 to p90 +8.0 to +12.0 ms, inside the 50 ms mask half-width of N and PAC.
But on 14 Dec 2026 (experiments/filter_path_eval.py) it changed RhythmNet's
and ShockableNet's alerts: ShockableNet's false alarms on whole days 0.144 to
0.360 per patient-day, RhythmNet's false AF alerts on nsrdb 2 to 14.

So the app now runs the training filter's own zero-phase response on the
stream (app_model_path, `app=True`): forward over the samples as they come,
then back to front over each config.APP_FILTER_BLOCK_SEC once
config.APP_FILTER_LOOKAHEAD_SEC (4 s) more has arrived. With it both models'
alerts were the training filter's exactly (experiments/filter_window_eval.py,
14 Dec 2026), and it adds no phase delay. The cost is that a sample is final
4 to 4.5 s after it arrives. `measure_filter_drift()` reports either device
path's R-peak shift against the training one.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from scipy import signal as sig

from ..config import (APP_FILTER_BLOCK_SEC, APP_FILTER_LOOKAHEAD_SEC, BEAT_CLASSES, CACHE_DIR,
                      DEVICE_FS, DEVICE_MAINS_HZ, GATE_COMBINER, GATE_MIN_P, MODEL_BAND, NOTCH_Q,
                      PVC_BURDEN, PVC_BURDEN_MIN_BEATS,
                      QUALITY_CLASSES, TARGET_FS, window_samples)
from ..data import preprocess as pp


@dataclass
class QualityWindow:
    start: int          # sample index into the resampled signal
    p_usable: float
    passed: bool


@dataclass
class Beat:
    sample: int         # centre of the mask region
    cls: str            # "N" | "PAC" | "PVC"
    second: float       # position in seconds, for readability


@dataclass
class Burden:
    pvc: int
    total: int
    fraction: float
    tier: str           # "" | "info" | "warning" | "critical"
    reliable: bool      # False when too few beats to divide by


@dataclass
class PipelineResult:
    fs: int
    duration_sec: float
    quality: list[QualityWindow] = field(default_factory=list)
    beats: list[Beat] = field(default_factory=list)
    burden: Burden | None = None
    rejected_windows: int = 0
    analysed_spans: int = 0
    skipped_spans: int = 0

    @property
    def coverage(self) -> float:
        """Share of 5 s windows the gate passed. The blind spot is 1 - this."""
        return (sum(q.passed for q in self.quality) / len(self.quality)
                if self.quality else 0.0)

    def counts(self) -> dict[str, int]:
        out = {c: 0 for c in BEAT_CLASSES if c != "background"}
        for b in self.beats:
            out[b.cls] = out.get(b.cls, 0) + 1
        return out


# --------------------------------------------------------------- filtering


def causal_model_path(x: np.ndarray, fs_in: int) -> np.ndarray:
    """The first device path: forward only. Kept to compare; the app runs app_model_path.

    `pp.model_path` uses filtfilt, which is zero-phase and needs the whole
    signal. Filtering forward only sees only the past, so it introduces a delay
    that shifts every peak later in time and bends the wave's shape: it changed
    RhythmNet's and ShockableNet's alerts (experiments/filter_path_eval.py).
    """
    x = pp.resample_to(x, fs_in)
    nyq = TARGET_FS / 2.0
    lo, hi = MODEL_BAND
    sos = sig.butter(4, [lo / nyq, min(hi, nyq * 0.99) / nyq],
                     btype="band", output="sos")
    y = sig.sosfilt(sos, x)
    if DEVICE_MAINS_HZ < nyq:
        b, a = sig.iirnotch(DEVICE_MAINS_HZ, NOTCH_Q, TARGET_FS)
        y = sig.lfilter(b, a, y)
    return y


# The app's filter. causal_model_path changed RhythmNet's and ShockableNet's alerts
# (experiments/filter_path_eval.py, 14 Dec 2026: ShockableNet's false alarms on whole days 0.144 -> 0.360 per
# patient-day, RhythmNet's false AF alerts on nsrdb 2 -> 14). windowed_model_path gives the training filter's own
# zero-phase response on a stream instead: forward over the samples as they come, then back to front over each
# block once a few seconds more have arrived, the way real-time ECG systems remove phase distortion (Reichl,
# US 5,479,922, Del Mar Avionics, 1996; delays of 2 to 4 s there). At 4 s of look-ahead both models' alerts were
# the training filter's exactly (experiments/filter_window_eval.py, 14 Dec 2026), so the app runs app_model_path.
APP_BLOCK_SEC = APP_FILTER_BLOCK_SEC     # back-to-front step; a sample waits at most this plus the look-ahead


def app_sos(notch_hz: float | None = None) -> np.ndarray:
    """The model path's band-pass and the device's notch as one cascade of second-order sections.

    The band-pass is the training one (preprocess.model_path: Butterworth, config.FILTER_ORDER, config.MODEL_BAND);
    the notch is at notch_hz (default config.DEVICE_MAINS_HZ, 60 Hz), Q config.NOTCH_Q. Run both ways, the cascade
    is the training path's band-pass then notch: both are linear and time-invariant, so the order does not matter.
    """
    notch_hz = DEVICE_MAINS_HZ if notch_hz is None else float(notch_hz)
    sos = pp._sos_bandpass(*MODEL_BAND, TARGET_FS)
    if notch_hz < TARGET_FS / 2.0:
        b, a = sig.iirnotch(notch_hz, NOTCH_Q, TARGET_FS)
        sos = np.vstack([sos, sig.tf2sos(b, a)])
    return sos


def windowed_model_path(x: np.ndarray, fs_in: int, lookahead_s: float, block_s: float = APP_BLOCK_SEC,
                        notch_hz: float | None = None, chunk: int = 4096) -> np.ndarray:
    """The training filter's zero-phase response, as the app can run it on a stream.

    Forward: app_sos runs over the samples as they come, from the steady state of the first one. Back to front:
    for each block of block_s, once lookahead_s more has arrived, app_sos runs from the newest sample back to the
    block's start, from the steady state of that newest sample, and the block is final. A sample is therefore
    final lookahead_s to block_s + lookahead_s after it arrives. At a recording's end the last blocks use what
    there is, as filtfilt does.

    With the whole recording ahead (lookahead_s at least its length) this is exactly
    scipy.signal.sosfiltfilt(app_sos(notch_hz), x, padlen=0). Cut short, the backward pass's start fades as the
    band-pass's slowest pole, about 0.8 s at the 0.5 Hz edge. `chunk` blocks are filtered at a time (memory only).
    """
    x = pp.resample_to(x, fs_in)
    n = len(x)
    if n == 0:
        return x
    sos = app_sos(notch_hz)
    zi = sig.sosfilt_zi(sos)
    fwd, _ = sig.sosfilt(sos, x, zi=zi * x[0])
    b = max(1, int(round(block_s * TARGET_FS)))
    span = b + max(0, int(round(lookahead_s * TARGET_FS)))
    out = np.empty(n)
    starts = np.arange(0, n, b)
    whole = starts[starts + span <= n]                 # blocks with all their look-ahead inside the signal
    newest_first = np.arange(span)[::-1]
    step = max(1, int(chunk))
    for c in range(0, len(whole), step):
        st = whole[c:c + step]
        seg = fwd[st[:, None] + newest_first[None, :]]    # each row: its block and look-ahead, newest first
        back, _ = sig.sosfilt(sos, seg, axis=1, zi=zi[:, None, :] * seg[:, 0][None, :, None])
        out[st[:, None] + np.arange(b)[None, :]] = back[:, ::-1][:, :b]
    for s0 in starts[starts + span > n]:              # the end: what there is
        seg = fwd[s0:][::-1]
        back, _ = sig.sosfilt(sos, seg, zi=zi * seg[0])
        e = min(s0 + b, n)
        out[s0:e] = back[::-1][:e - s0]
    return out


def app_model_path(x: np.ndarray, fs_in: int) -> np.ndarray:
    """The app's filter: windowed_model_path at config.APP_FILTER_LOOKAHEAD_SEC and APP_FILTER_BLOCK_SEC."""
    return windowed_model_path(x, fs_in, APP_FILTER_LOOKAHEAD_SEC, APP_FILTER_BLOCK_SEC)


def measure_filter_drift(x: np.ndarray, fs_in: int = DEVICE_FS, path=None) -> dict:
    """How far a device filter moves R peaks relative to the trained one.

    Both filters run on the same signal and their peak positions are matched
    one to one. The median shift is the systematic delay; the spread tells you
    whether it is a constant offset that could be corrected or a smear that
    could not. `path`: the device filter, causal_model_path by default (the
    22 Nov 2026 measurement); app_model_path for the app's.
    """
    from ..features.sqi import detect_r_pantompkins

    zero = pp.model_path(x, fs_in)
    caus = (path or causal_model_path)(x, fs_in)
    pz = detect_r_pantompkins(zero)
    pc = detect_r_pantompkins(caus)
    if len(pz) < 3 or len(pc) < 3:
        return {"n": 0}

    used = np.zeros(len(pc), dtype=bool)
    shifts = []
    tol = int(0.20 * TARGET_FS)
    for p in pz:
        d = np.abs(pc.astype(float) - float(p))
        d[used] = np.inf
        j = int(np.argmin(d))
        if d[j] <= tol:
            used[j] = True
            shifts.append(pc[j] - p)
    if not shifts:
        return {"n": 0}

    s = np.array(shifts, dtype=float)
    to_ms = 1000.0 / TARGET_FS
    return {
        "n": len(s),
        "median_ms": float(np.median(s) * to_ms),
        "p10_ms": float(np.percentile(s, 10) * to_ms),
        "p90_ms": float(np.percentile(s, 90) * to_ms),
        "spread_ms": float((np.percentile(s, 90) - np.percentile(s, 10)) * to_ms),
    }


# ---------------------------------------------------------------- pipeline


class BeatPipeline:
    """Quality gate and beat segmenter behind one call.

    Both checkpoints load once. `process` is stateless, so the same instance
    serves many signals.
    """

    def __init__(self, gate_ckpt: Path = Path("checkpoints/quality_gate.pt"),
                 beat_ckpt: Path = Path("checkpoints/beat_segmenter.pt"),
                 device: str = "cpu", causal: bool = False, app: bool = False):
        from ..models.beat_segmenter import build as build_beat
        from ..models.quality_gate import build as build_gate

        if causal and app:
            raise ValueError("causal (the first device path) or app (the app's path), not both")
        self.device = torch.device(device)
        self.causal = causal
        self.app = app
        self.qlen = window_samples("quality")
        self.blen = window_samples("beat")
        self.usable_idx = QUALITY_CLASSES.index("usable")

        for p, what in ((gate_ckpt, "quality gate"), (beat_ckpt, "beat segmenter")):
            if not Path(p).exists():
                raise FileNotFoundError(f"no {what} checkpoint at {p}")

        g = torch.load(gate_ckpt, map_location=self.device, weights_only=False)
        self.gate = build_gate().to(self.device)
        self.gate.load_state_dict(g["state_dict"])
        self.gate.eval()

        b = torch.load(beat_ckpt, map_location=self.device, weights_only=False)
        self.beat = build_beat().to(self.device)
        self.beat.load_state_dict(b["state_dict"])
        self.beat.eval()

        self.gate_epoch = g.get("epoch")
        self.beat_epoch = b.get("epoch")

    # ------------------------------------------------------------- stages
    def _prepare(self, x: np.ndarray, fs: int) -> np.ndarray:
        fn = app_model_path if self.app else causal_model_path if self.causal else pp.model_path
        return fn(np.asarray(x, dtype=np.float64), fs)

    @torch.no_grad()
    def _gate(self, sigal: np.ndarray) -> list[QualityWindow]:
        n = len(sigal) // self.qlen
        if n == 0:
            return []
        frames = sigal[: n * self.qlen].reshape(n, self.qlen)
        frames = np.stack([pp.normalize(f) for f in frames])
        xb = torch.from_numpy(frames.astype(np.float32)).to(self.device)

        probs = []
        for i in range(0, len(xb), 256):
            p = torch.softmax(self.gate(xb[i:i + 256]), dim=-1)[:, self.usable_idx]
            probs.append(p.cpu().numpy())
        p_usable = np.concatenate(probs)

        thr = GATE_MIN_P["morphology"]
        return [QualityWindow(i * self.qlen, float(p), bool(p >= thr))
                for i, p in enumerate(p_usable)]

    def _span_passes(self, quality: list[QualityWindow], start: int) -> bool:
        """Does the gate pass the 20 s span beginning at `start`?

        A beat span covers several gate windows. They combine by
        config.GATE_COMBINER rather than by whichever rule seems reasonable at
        the call site, so evaluation and deployment agree.
        """
        n_sub = self.blen // self.qlen
        idx = start // self.qlen
        sub = quality[idx: idx + n_sub]
        if len(sub) < n_sub:
            return False
        ps = np.array([q.p_usable for q in sub])
        thr = GATE_MIN_P["morphology"]
        return bool((ps.mean() if GATE_COMBINER == "mean" else ps.min()) >= thr)

    @torch.no_grad()
    def _beats(self, sigal: np.ndarray, quality: list[QualityWindow],
               result: PipelineResult) -> list[Beat]:
        from ..models.beat_segmenter import clean_mask
        from ..train.train_beat import mask_to_events

        beats = []
        for start in range(0, len(sigal) - self.blen + 1, self.blen):
            if not self._span_passes(quality, start):
                result.skipped_spans += 1
                continue
            result.analysed_spans += 1

            w = pp.normalize(sigal[start:start + self.blen])
            xb = torch.from_numpy(w.astype(np.float32)[None, :]).to(self.device)
            mask = clean_mask(self.beat(xb).argmax(dim=1).cpu().numpy())[0]

            for pos, cls in mask_to_events(mask):
                s = start + pos
                beats.append(Beat(s, cls, round(s / TARGET_FS, 2)))
        return beats

    def _burden(self, beats: list[Beat], duration: float) -> Burden:
        """PVC share, with a floor on how few beats the fraction may rest on.

        Burden is defined clinically over 24 hours. Over a short span the same
        percentage means something else entirely: twenty seconds of bigeminy
        is 50% and is not a finding. The reliability flag carries that, and
        the tier is withheld when it is not met.
        """
        total = len(beats)
        pvc = sum(1 for b in beats if b.cls == "PVC")
        frac = pvc / total if total else 0.0
        reliable = total >= PVC_BURDEN_MIN_BEATS and duration >= 60.0

        tier = ""
        if reliable:
            for name in ("critical", "warning", "info"):
                if frac >= PVC_BURDEN[name]:
                    tier = name
                    break
        return Burden(pvc, total, float(frac), tier, reliable)

    # -------------------------------------------------------------- public
    def process(self, x: np.ndarray, fs: int = DEVICE_FS) -> PipelineResult:
        sigal = self._prepare(x, fs)
        res = PipelineResult(fs=TARGET_FS,
                             duration_sec=len(sigal) / TARGET_FS)
        res.quality = self._gate(sigal)
        res.rejected_windows = sum(1 for q in res.quality if not q.passed)
        res.beats = self._beats(sigal, res.quality, res)
        res.burden = self._burden(res.beats, res.duration_sec)
        return res


# ------------------------------------------------------------------- CLI


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache", type=Path, default=CACHE_DIR)
    ap.add_argument("--split", default="val", choices=("val", "test"))
    ap.add_argument("--n", type=int, default=20,
                    help="how many cached windows to stitch into one signal")
    path = ap.add_mutually_exclusive_group()
    path.add_argument("--app", action="store_true",
                      help="use the app's filter (zero-phase on the stream, 4 s look-ahead)")
    path.add_argument("--causal", action="store_true",
                      help="use the first device filter, forward only (to compare)")
    ap.add_argument("--gate-ckpt", type=Path,
                    default=Path("checkpoints/quality_gate.pt"))
    ap.add_argument("--beat-ckpt", type=Path,
                    default=Path("checkpoints/beat_segmenter.pt"))
    a = ap.parse_args(argv)

    from ..data.windows import load_cache

    d = load_cache("beat", a.split, a.cache)
    X = np.asarray(d["X"][: a.n], dtype=np.float64)
    raw = X.reshape(-1)

    pipe = BeatPipeline(a.gate_ckpt, a.beat_ckpt, causal=a.causal, app=a.app)
    print(f"gate ckpt epoch {pipe.gate_epoch} | beat ckpt epoch {pipe.beat_epoch}")
    print("filter    " + ("the app's (zero-phase on the stream)" if a.app
                          else "forward only (first device path)" if a.causal else "zero-phase (training)"))

    res = pipe.process(raw, fs=TARGET_FS)

    print(f"\nsignal    {res.duration_sec:.0f} s at {res.fs} Hz")
    print(f"quality   {len(res.quality)} windows, "
          f"{res.rejected_windows} rejected, coverage {res.coverage:.1%}")
    print(f"spans     {res.analysed_spans} analysed, {res.skipped_spans} skipped")

    c = res.counts()
    print(f"\nbeats     {len(res.beats):,}   " +
          "  ".join(f"{k} {v:,}" for k, v in c.items()))

    b = res.burden
    print(f"burden    {b.pvc}/{b.total} = {b.fraction:.1%}"
          f"   tier: {b.tier or 'none'}"
          f"   {'' if b.reliable else '(too few beats to be reliable)'}")

    for title, fn in (("THE APP'S FILTER: R-PEAK SHIFT", app_model_path),
                      ("FORWARD-ONLY FILTER (FIRST DEVICE PATH): R-PEAK SHIFT", causal_model_path)):
        print("\n" + "=" * 62)
        print(title)
        print("=" * 62)
        drift = measure_filter_drift(raw, TARGET_FS, fn)
        if drift["n"]:
            print(f"  matched peaks   {drift['n']:,}")
            print(f"  median shift    {drift['median_ms']:+.1f} ms")
            print(f"  p10 to p90      {drift['p10_ms']:+.1f} to {drift['p90_ms']:+.1f} ms"
                  f"   (spread {drift['spread_ms']:.1f} ms)")
        else:
            print("  not enough matched peaks to measure")
    print("""
  A constant median shift is correctable by offsetting the mask; a wide spread
  is not, because then the delay depends on the beat and no single offset
  fixes it. Mask half-widths are 50 ms for N and PAC, 70 ms for PVC, so a
  shift beyond roughly 50 ms moves a predicted beat clear of the region it was
  trained on. The app's filter is zero-phase, so it should move none.
""".rstrip())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
