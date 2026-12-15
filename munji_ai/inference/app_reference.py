"""The app's whole path in Python, from the raw samples to the alerts: the one reference.

    from munji_ai.inference.app_reference import AppReference, load_models
    models = load_models()                 # the PyTorch checkpoints (checkpoints/), as the golden files are made
    models = load_models("tflite")         # or the files the app ships (exports/*.tflite; pip install ai-edge-litert)
    ref = AppReference(models)
    for chunk in chunks:                   # raw mV at 250 Hz from patch-on, chunks of any size
        ref.push(chunk, lead_off=flags)    # flags: one bool per sample (True: leads off), one bool, or None (unknown)
    ref.finish()                           # the end of the wear
    ref.alerts                             # what the person is told: AppAlert(t, kind, severity, ..., at)
    ref.recordings                         # the ECG strips the app keeps: (at, decision_layer.RecordingRequest)
    ref.report()                           # the doctor's report (DecisionLayer.report) and how the reference ran

    python -m munji_ai.inference.app_reference --npy raw.npy              # a raw signal at 250 Hz, in mV
    python -m munji_ai.inference.app_reference --npy raw.npy --models tflite

Why
---
Every part of the app has been tested on its own: the filter (export/raw_golden.py), each model (exports/*.json
and their golden files), the rate engine, the beat check (experiments/beat_check_app.py), the SVT tracker
(tests/test_fast_narrow_tracker.py) and the decision layer (tests/test_decision_layer.py). Nothing ran the whole
path, raw samples in and alerts out, the way the app runs it: as the samples come, each model on its own grid,
everything handed to the decision layer in one order. This module is that run. The Dart port is checked against
it, and the one end-to-end test on the test split runs it. No model, threshold or rule is new here: each step
calls the code the evaluations measured, and where the app has to choose how to do something on a stream that
an evaluation did offline, the choice is written down below.

What runs, and when
-------------------
Times are seconds since the patch went on (the first sample pushed). Every window ends on a 2.5 s grid
(config.RULES_STRIDE_SEC), so the work is done in ticks: a tick at T runs once the filtered signal reaches T.

    filter        raw_golden.StreamFilter: the training band-pass and the 60 Hz notch, forward over the samples as
                  they come, then back to front over each 0.5 s block once 4 s more have arrived
                  (pipeline.app_model_path; config.APP_FILTER_*). Every later step reads its output, in mV.
    gate          5 s blocks on a grid from sample 0, each normalised by itself (preprocess.normalize):
                  P(usable). A longer window is usable when the mean P(usable) of the blocks from the one it starts
                  in to the last whole one before its end reaches the line of the stage that reads it
                  (config.GATE_MIN_P, GATE_COMBINER "mean"; the rule eval_rules_holter and
                  experiments/gate_rule_eval.usable call deployed): morphology (0.90) for the beat windows,
                  rhythm (0.60) for the rate and RhythmNet windows (docs/model_card_rhythm_en.md, section 3).
    patch-on      the patient's templates, learnt once per wear as every evaluation learnt them:
                  template_pairs.templates_from_signal (the QRS template and the wide template) and
                  p_wave.from_signal (the P wave), the first qualifying 10 s stretch within the first
                  TEMPLATE_SEARCH_SEC (30 min). On a stream: at the end of each of detect_all's 40 s detection
                  windows (40, 78, 116 ... s), on the signal so far, with the last DETECT_EDGE_SEC (1 s) blocked,
                  because a beat there is not final yet. So the template, the wide template and the P wave are the
                  ones the evaluations learnt from the whole recording, as soon as the signal that decides them
                  has come (tests/test_app_reference.py checks they are identical). Then
                  on_patch_template(T, its QRS size), set_baseline from the wide-baseline model, the P wave for the
                  rate engine, and the wide template for the comparator, from that tick on.
    beat window   20 s every 10 s: the beat model on windows the gate passes at the morphology line, the mask
                  read as exports/beat_segmenter.json says (argmax, runs under 60 ms dropped, one beat per run at
                  its centre) -> on_beats; the comparator -> on_template_beats; rules.beat_check.BeatTrack ->
                  on_beat_check.
    comparator    the rate engine detector's beats (each rate window hands on the beats of its newest 2.5 s, the
                  first window all of its own, a beat within BEAT_DEDUP_SEC of the one before dropped: the stream
                  FastNarrowTracker keeps), those inside the beat window whose cut (85 samples before the peak to
                  135 after, exports/template_comparator.json) fits in the signal so far: unlike = P(ventricular)
                  over the threshold, plausible = the size check. A beat near the window's end goes with the next
                  window; the decision layer keeps one of two (BEAT_DEDUP_SEC). Not called before the patch-on
                  template exists. These are the rate engine's own beats, so with its P-wave check; bar C
                  (experiments/comparator_alert.py) read data/template_pairs.detect_all, the same detector before
                  the P-wave check existed.
    ShockableNet  5 s every 2.5 s, normalised -> P(shockable); the VF/VT namer on the windows at or over the
                  threshold (models/vfvt_namer.py; the decision layer reads no other) -> on_shockable, with the
                  rate report of the rate window ending at the same time (for its evidence), before on_rate.
                  No beats for the own-beat check: it is off (config.OWN_BEAT_CHECK).
    rate          40 s every 2.5 s: rate_engine.analyse with the patch-on P wave (qrs_detect.P_WAVE_CHECK)
                  -> on_rate, with complete=True (below).
    SVT           FastNarrowTracker, pushed the filtered samples up to T, learning its own template at patch-on as
                  its code does -> on_fast_narrow, each "alert" and "report" event with the gate's verdict and the
                  lead status of the rate window ending at the event's time. Its "template" event is for the
                  phone to store (the decision layer does not read it): kept in patch_on["tracker_template"].
    RhythmNet     30 s every 15 s, normalised -> P(NSR, AF, OTHER) -> on_rhythm.

The order inside a tick (tests/test_app_reference.py pins it): the gate's new blocks; the patch-on search; the
beat window (on_beats, on_template_beats, on_beat_check: the beat window first when it ends with a rate window,
as experiments/beat_check_app.py replays it); on_shockable; on_rate; the SVT tracker's events; on_rhythm; then
the recording requests are taken. At the end of the wear (finish): the filter's last blocks and their ticks, the
tracker's last events (FastNarrowTracker.finish), on_beat_check(BeatTrack.flush), then DecisionLayer.flush, as
the decision layer asks.

Lead status. The patch reports whether the leads are on; a window's lead_off is True when any of its samples was
reported off, False when all were reported on, None when the device said nothing (public recordings). True is the
safe reading: a window with a lead off cannot show asystole (the decision layer counts nothing cardiac in it).

When each alert could reach the phone (AppAlert.at): a sample is final once its 0.5 s block has 4 s more after
it (the filter), so a decision at T is made when the raw signal reaches T + 4 s; an alert that waited for the
beat check comes with the beat window that released it (its evidence delay_s); an SVT event one stride after
its window, as the tracker decides. At the end of a wear, when the last sample came. `at` is the same whatever
the chunk size.

Not covered (open, for the app side)
------------------------------------
- Missing samples: how the app fills and flags a lost Bluetooth packet is not written down, so every window is
  complete here (on_rate's complete=False is covered by tests/test_decision_layer.py).
- One wear per run: a moved patch (a new patch-on, every template made again), and a restarted app that gets
  its stored templates back, are not run here.
- Switches that are off stay off: the own-beat check, VF/VT naming (the namer runs in shadow mode), the template
  update, window agreement, the second search for missed beats, the size memory, the beat check before a pause
  (config.BEAT_CHECK_PAUSE, off since 15 December 2026).
- A recording shorter than 30 min whose first qualifying stretch is in its last 39 s: the evaluations found that
  template (they read the whole recording first); the stream finds it only at the end, when nothing is left to
  use it.

Every number above is from config or the module it names; nothing is tuned here.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from .. import config as C
from ..data import preprocess as pp
from ..data import template_pairs as TP
from ..decision.decision_layer import DecisionConfig, DecisionLayer
from ..export.raw_golden import StreamFilter
from ..models import template_comparator as TC
from ..models import wide_baseline as WB
from ..rules import p_wave as PW
from ..rules import rate_engine as R
from ..rules.beat_check import BeatTrack
from ..rules.fast_narrow import FastNarrowTracker

FS = C.TARGET_FS
TICK = int(round(C.RULES_STRIDE_SEC * FS))                 # 625: every window ends on this grid
QLEN = C.window_samples("quality")                          # 1250: the gate's 5 s blocks
SHOCK_LEN, SHOCK_STRIDE = C.window_samples("shockable"), C.stride_samples("shockable")
RATE_LEN = int(round(C.RULES_WINDOW_SEC * FS))              # 10000
BEAT_LEN, BEAT_STRIDE = C.window_samples("beat"), C.stride_samples("beat")
RHYTHM_LEN, RHYTHM_STRIDE = C.window_samples("rhythm"), C.stride_samples("rhythm")
BLOCK = int(round(C.APP_FILTER_BLOCK_SEC * FS))             # 125: the filter makes samples final in these
LOOKAHEAD = int(round(C.APP_FILTER_LOOKAHEAD_SEC * FS))     # 1000
DEDUP = int(C.BEAT_DEDUP_SEC * FS)                          # as FastNarrowTracker keeps its stream
# patch-on: detect_all's 40 s windows, each keeping its middle 38 s (data/template_pairs.py)
TILE_LEN = int(round(TP.DETECT_WIN_SEC * FS))
TILE_STEP = TILE_LEN - 2 * int(round(TP.DETECT_EDGE_SEC * FS))
SEARCH_END = int(round(TP.TEMPLATE_SEARCH_SEC * FS))
EDGE_SEC = TP.DETECT_EDGE_SEC
# the comparator's cut around a detected peak: (W + 2 lag) samples, the peak at pre + lag
_PRE, _W, _LAG, _ = TC.sizes(FS)
CUT_BEFORE, CUT_AFTER = _PRE + _LAG, _W - _PRE + _LAG       # 85 and 136 (the peak and 135 after it)

for _name, _n in (("quality", QLEN), ("shockable", SHOCK_LEN), ("shockable stride", SHOCK_STRIDE),
                  ("rate", RATE_LEN), ("beat", BEAT_LEN), ("beat stride", BEAT_STRIDE),
                  ("rhythm", RHYTHM_LEN), ("rhythm stride", RHYTHM_STRIDE)):
    if _n % TICK:
        raise ValueError(f"{_name} ({_n} samples) is not on the {TICK}-sample grid every window must end on")
if TICK % BLOCK:
    raise ValueError("the filter's block must divide the tick")


# ------------------------------------------------------------------ the models
@dataclass
class Models:
    """The six networks and the namer, as plain functions of arrays. `at`: each row's first sample since
    patch-on (for a comparator row, its peak). The models do not read it; the tests' stand-ins do."""
    gate: Callable                    # (frames (n, 1250) float32, normalised, at) -> (n,) P(usable)
    beat: Callable                    # (windows (n, 5000) float32, normalised, at) -> (n, 5000, 4) P(class)
    rhythm: Callable                  # (windows (n, 7500) float32, normalised, at) -> (n, 3) P(NSR, AF, OTHER)
    shockable: Callable               # (windows (n, 1250) float32, normalised, at) -> (n,) P(shockable)
    comparator: Callable              # (inputs (n, 2, 201) float32, at) -> (n,) P(ventricular)
    wide: Callable                    # (inputs (n, 1, 201) float32) -> (n,) P(wide)
    comparator_threshold: float       # unlike: P(ventricular) strictly above
    comparator_size_limits: tuple | None
    wide_threshold: float             # wide: P(wide) strictly above
    namer: object | None = None       # models.vfvt_namer.VFVTNamer; None: no P(VT)
    backend: str = "custom"


# The app's ShockableNet is shockable_final_aha (epoch 14, AHA labels, threshold 0.56; docs/tremor_stress.md, run 4);
# shockable_final holds an older one (epoch 8).
CHECKPOINTS = {"gate": "quality_gate.pt", "beat": "beat_segmenter.pt",
               "rhythm": "rhythm_final/rhythm_net.pt", "shockable": "shockable_final_aha/shockable_net.pt",
               "comparator": "template_comparator/template_comparator.pt",
               "wide": "wide_baseline/wide_baseline.pt"}
EXPORT_NAMES = {"gate": "quality_gate", "beat": "beat_segmenter", "rhythm": "rhythm_net", "shockable": "shockable_net",
                "comparator": "template_comparator", "wide": "wide_baseline"}
TFLITE = {"gate": "quality_gate.tflite", "beat": "beat_segmenter.tflite", "rhythm": "rhythm_net.tflite",
          "shockable": "shockable_net.tflite", "comparator": "template_comparator.tflite",
          "wide": "wide_baseline.tflite"}


def checkpoint_check(key: str, checkpoints: Path = Path("checkpoints"), exports: Path = Path("exports")) -> tuple:
    """Is the local checkpoint the one the app's TFLite file was made from? (ok, what was compared): its SHA-256
    where the export records one (exports/<model>.json "checkpoint"), else the epoch of the export's "training"
    record and, where the checkpoint keeps one, the threshold of its "decision" record (RhythmNet, ShockableNet).
    ok None: the export records neither."""
    import hashlib

    exp = json.loads((Path(exports) / f"{EXPORT_NAMES[key]}.json").read_text())
    path = Path(checkpoints) / CHECKPOINTS[key]
    rec = exp.get("checkpoint") if isinstance(exp.get("checkpoint"), dict) else {}
    if rec.get("sha256"):
        got = hashlib.sha256(path.read_bytes()).hexdigest()
        return got == rec["sha256"], f"SHA-256 {got[:12]}, the export's {rec['sha256'][:12]}"
    want = (exp.get("training") or {}).get("epoch")
    if want is None:
        return None, "the export records no checkpoint"
    import torch

    ck = torch.load(path, map_location="cpu", weights_only=False)
    ok, what = ck.get("epoch") == want, [f"epoch {ck.get('epoch')}, the export's {want}"]
    thr = (exp.get("decision") or {}).get("threshold")
    if ck.get("threshold") is not None and thr is not None:
        ok = ok and abs(float(ck["threshold"]) - float(thr)) < 1e-9
        what.append(f"threshold {ck['threshold']}, the export's {thr}")
    return ok, "; ".join(what)


def load_models(backend: str = "torch", checkpoints: Path = Path("checkpoints"),
                exports: Path = Path("exports"), check: bool = True) -> Models:
    """The adopted models. torch: the checkpoints export/export_tflite.py and export_template_models.py convert
    (CHECKPOINTS, under `checkpoints`), with the comparator's threshold and size limits and the wide model's
    threshold from their checkpoints. tflite: the files in `exports` with the same numbers from their json. The
    namer is exports/vfvt_namer.json either way (it is numpy, not a network).

    check (torch): refuse checkpoints that are not the ones the app's files were made from (checkpoint_check). On
    14 December the golden file was made with beat model v2 and this reference loaded an older ShockableNet; both
    ran without a word. check=False runs them anyway, for a comparison that wants them; the results are then not
    the app's."""
    from ..models.vfvt_namer import VFVTNamer

    exports = Path(exports)
    namer = VFVTNamer.load(exports / "vfvt_namer.json")
    if backend == "torch":
        root = Path(checkpoints)
        for k, p in CHECKPOINTS.items():
            if not (root / p).exists():
                raise FileNotFoundError(f"no {k} checkpoint at {root / p}")
        bad = [f"{k} ({what})" for k in CHECKPOINTS for ok, what in [checkpoint_check(k, root, exports)]
               if ok is False]
        if check and bad:
            raise ValueError("not the checkpoints the app's TFLite files were made from: " + "; ".join(bad)
                             + ". Put those in place (exports/<model>.json says which), or pass check=False.")
        return _torch_models(root, namer)
    if backend == "tflite":
        return _tflite_models(exports, namer)
    raise ValueError(f"backend: 'torch' or 'tflite', not {backend!r}")


def _torch_models(root: Path, namer) -> Models:
    import torch

    from ..export.export_tflite import load_model
    from ..train import train_template_comparator as TT
    from ..train import train_wide_baseline as TW

    nets = {k: load_model(k, root / CHECKPOINTS[k])[0] for k in ("gate", "beat", "rhythm", "shockable")}
    comp, cck = TT.load_model(root / CHECKPOINTS["comparator"], "cpu")
    wide, wck = TW.load_model(root / CHECKPOINTS["wide"], "cpu")
    limits = (cck.get("info") or {}).get("size_limits")

    def run(net, sigmoid=False):
        @torch.no_grad()
        def f(X, at=None):
            y = net(torch.from_numpy(np.ascontiguousarray(X, np.float32)))
            return (torch.sigmoid(y) if sigmoid else y).numpy()
        return f

    return Models(gate=run(nets["gate"]), beat=run(nets["beat"]), rhythm=run(nets["rhythm"]),
                  shockable=run(nets["shockable"]), comparator=run(comp, True), wide=run(wide, True),
                  comparator_threshold=float(cck["threshold"]),
                  comparator_size_limits=None if limits is None else tuple(float(v) for v in limits),
                  wide_threshold=float(wck["threshold"]), namer=namer, backend="torch")


def _tflite_models(root: Path, namer) -> Models:
    try:
        from ai_edge_litert.interpreter import Interpreter
    except ImportError:
        raise SystemExit("No TFLite interpreter: pip install ai-edge-litert==2.3.0 (the version export_tflite names)")

    def run(name):
        it = Interpreter(model_path=str(root / name))
        it.allocate_tensors()
        inp, out = it.get_input_details()[0], it.get_output_details()[0]

        def f(X, at=None):
            rows = []
            for x in np.asarray(X, np.float32):
                it.set_tensor(inp["index"], x[None])
                it.invoke()
                rows.append(it.get_tensor(out["index"])[0].copy())
            return np.stack(rows) if rows else np.zeros((0,) + tuple(out["shape"][1:]), np.float32)
        return f

    comp = json.loads((root / "template_comparator.json").read_text())
    wide = json.loads((root / "wide_baseline.json").read_text())
    return Models(gate=run(TFLITE["gate"]), beat=run(TFLITE["beat"]), rhythm=run(TFLITE["rhythm"]),
                  shockable=run(TFLITE["shockable"]), comparator=run(TFLITE["comparator"]),
                  wide=run(TFLITE["wide"]), comparator_threshold=float(comp["decision"]["threshold"]),
                  comparator_size_limits=tuple(float(v) for v in comp["size_check"]["limits"]),
                  wide_threshold=float(wide["decision"]["threshold"]), namer=namer, backend="tflite")


# ------------------------------------------------------------------ what comes out
@dataclass
class AppAlert:
    """decision_layer.Alert, and when the app could have sent it (seconds since patch-on)."""
    t: float
    kind: str
    severity: str
    source: str
    detail: str
    evidence: dict
    at: float


class _Grow:
    """A growing 1-D array: append in chunks, read a[:n]."""

    def __init__(self, dtype):
        self.a = np.zeros(1 << 16, dtype)
        self.n = 0

    def append(self, x) -> None:
        x = np.asarray(x, self.a.dtype)
        need = self.n + x.size
        if need > self.a.size:
            b = np.zeros(max(need, 2 * self.a.size), self.a.dtype)
            b[:self.n] = self.a[:self.n]
            self.a = b
        self.a[self.n:need] = x
        self.n = need


# ------------------------------------------------------------------ the reference
class AppReference:
    """One wear, as the app runs it. See the module docstring."""

    def __init__(self, models: Models, decision: DecisionConfig | None = None, trace: bool = False,
                 use_p_wave: bool = True):
        """use_p_wave False: the rate engine without the patient's P wave, as the evaluations before the P-wave
        check (6 December 2026) ran it; for comparing with them (experiments/app_reference_match.py)."""
        self.models = models
        self.use_p_wave = use_p_wave
        self.dl = DecisionLayer(decision)
        self._filter = StreamFilter()
        self._x = _Grow(np.float64)                 # the filtered signal, final samples only
        self._lead = _Grow(np.int8)                 # per raw sample: 1 off, 0 on, -1 not reported
        self._n_raw = 0
        self._next_tick = TICK
        self._finished = False
        self._p5: list = []                          # P(usable) of each 5 s block
        self._track = BeatTrack(FS)
        self._tracker = FastNarrowTracker(FS, C.RULES_STRIDE_SEC)
        self._fn_pushed = 0
        self._rate_win: dict = {}                    # rate window end (sample) -> (usable, lead_off)
        # patch-on
        self._tile = 0                               # the next detect_all window to wait for
        self._searching = True
        self.p_wave = None
        self.tpl_wide = None
        self.patch_on: dict = {"found": False, "searches": 0}
        # the detector's beats for the comparator
        self._stream: list = []
        self._last_peak = None
        self._first_rate = True
        self._cmp: dict = {}                         # peak -> (P(ventricular), plausible)
        # outputs
        self.alerts: list[AppAlert] = []
        self.recordings: list = []                   # (at, RecordingRequest)
        self.calls: list = []                        # (time, decision-layer method), in order
        self.counts = {k: 0 for k in ("gate", "beat", "beat_analysed", "comparator", "shockable", "namer",
                                      "rate", "rhythm", "fast_narrow_events")}
        self.trace: list | None = [] if trace else None

    # ------------------------------------------------------------------ input
    def push(self, raw, lead_off=None) -> list[AppAlert]:
        """Raw samples (mV at 250 Hz) as they come; lead_off: one bool per sample, one bool for all, or None.
        Returns the alerts decided by them."""
        if self._finished:
            raise RuntimeError("this wear is over (finish was called)")
        raw = np.asarray(raw, np.float64).ravel()
        if raw.size == 0:
            return []
        self._lead.append(_flags(lead_off, raw.size))
        self._n_raw += raw.size
        self._x.append(self._filter.push(raw))
        return self._run_ticks()

    def finish(self) -> list[AppAlert]:
        """The end of the wear: the filter's last samples, the tracker's last events, the waiting windows."""
        if self._finished:
            return []
        self._x.append(self._filter.flush())
        out = self._run_ticks()
        self._finished = True
        at = self._n_raw / FS
        n = self._x.n
        events = self._tracker.push(self._x.a[self._fn_pushed:n]) + self._tracker.finish()
        self._fn_pushed = n
        out += self._fast_narrow_events(events, at)
        out += self._call("on_beat_check", n / FS, at, self._track.flush(self._x.a[:n]))
        out += self._call("flush", n / FS, at)
        self._take_recordings(at)
        return out

    def report(self) -> dict:
        r = self.dl.report()
        r["reference"] = {"backend": self.models.backend, "patch_on": dict(self.patch_on),
                          "windows": dict(self.counts), "seconds": self._n_raw / FS}
        return r

    # ------------------------------------------------------------------ ticks
    def _run_ticks(self) -> list[AppAlert]:
        out = []
        while self._next_tick <= self._x.n:
            out += self._tick(self._next_tick)
            self._next_tick += TICK
        return out

    def _at(self, end: int) -> float:
        """When the raw signal let sample end - 1 be final: its block's end plus the look-ahead, or the end of the
        wear for the filter's last blocks."""
        block_end = ((end - 1) // BLOCK + 1) * BLOCK
        return min(block_end + LOOKAHEAD, self._n_raw) / FS

    def _tick(self, E: int) -> list[AppAlert]:
        T, at = E / FS, self._at(E)
        self._gate_blocks(E)
        out = self._patch_on(E, T, at)
        if E >= BEAT_LEN and (E - BEAT_LEN) % BEAT_STRIDE == 0:
            out += self._beat_window(E - BEAT_LEN, E, T, at)
        pw = self.p_wave if self.use_p_wave else None
        rep = R.analyse(self._x.a[E - RATE_LEN:E], FS, p_wave=pw) if E >= RATE_LEN else None
        if E >= SHOCK_LEN and (E - SHOCK_LEN) % SHOCK_STRIDE == 0:
            out += self._shockable(E, T, at, rep)
        if rep is not None:
            out += self._rate(E, T, at, rep)
        events = self._tracker.push(self._x.a[self._fn_pushed:E])
        self._fn_pushed = E
        out += self._fast_narrow_events(events, at)
        if E >= RHYTHM_LEN and (E - RHYTHM_LEN) % RHYTHM_STRIDE == 0:
            out += self._rhythm(E, T, at)
        self._take_recordings(at)
        self._trim(E)
        return out

    # ------------------------------------------------------------------ the gate
    def _gate_blocks(self, E: int) -> None:
        k = E // QLEN
        if k <= len(self._p5):
            return
        starts = np.arange(len(self._p5), k, dtype=np.int64) * QLEN
        frames = np.stack([pp.normalize(self._x.a[s:s + QLEN]) for s in starts]).astype(np.float32)
        p = np.asarray(self.models.gate(frames, starts), np.float64).reshape(-1)
        self._p5.extend(float(v) for v in p)
        self.counts["gate"] += len(starts)
        if self.trace is not None:
            self.trace += [{"stage": "gate", "start": int(s), "p": float(v)} for s, v in zip(starts, p)]

    def _usable(self, start: int, end: int, line: float) -> bool:
        seg = self._p5[start // QLEN:end // QLEN]
        return bool(seg) and float(np.mean(seg)) >= line

    def _lead_off(self, start: int, end: int):
        f = self._lead.a[start:end]
        if (f == 1).any():
            return True
        return False if f.size and (f == 0).all() else None

    # ------------------------------------------------------------------ patch-on
    def _patch_on(self, E: int, T: float, at: float) -> list[AppAlert]:
        """At the end of each detect_all window, the patch-on search on the signal so far (module docstring)."""
        if not self._searching:
            return []
        L = min(TILE_LEN + self._tile * TILE_STEP, SEARCH_END)
        if L > E:
            return []
        self._tile += 1
        final = L >= SEARCH_END
        blocked = [] if final else [(L / FS - EDGE_SEC, np.inf)]
        x = self._x.a[:L]
        tpl, wide = TP.templates_from_signal(x, FS, blocked, None)
        self.patch_on["searches"] += 1
        self.patch_on["searched_to"] = L / FS
        if tpl is None or wide is None:
            if final:
                self._searching = False
            return []
        self._searching = False
        self.tpl_wide = np.asarray(wide, np.float64)
        self.p_wave = PW.from_signal(x, FS, blocked, None)
        qrs = TP.patient_qrs_mv(self.tpl_wide, FS)
        p_wide = float(np.asarray(self.models.wide(WB.prep(self.tpl_wide))).reshape(-1)[0])
        is_wide = p_wide > self.models.wide_threshold
        self.patch_on.update(found=True, t=T, stretch=(float(tpl.start), float(tpl.end)), qrs_mv=qrs,
                             p_wide=p_wide, wide=bool(is_wide), p_wave=self.p_wave is not None)
        if self.trace is not None:
            self.trace.append({"stage": "patch_on", **{k: _plain(v) for k, v in self.patch_on.items()}})
        out = self._call("on_patch_template", T, at, T, qrs)
        self._call("set_baseline", T, at, bool(is_wide), p_wide)
        return out

    # ------------------------------------------------------------------ the beat window
    def _beat_window(self, s: int, E: int, T: float, at: float) -> list[AppAlert]:
        from ..models.beat_segmenter import clean_mask
        from ..train.train_beat import mask_to_events

        usable = self._usable(s, E, C.GATE_MIN_P["morphology"])
        self.counts["beat"] += 1
        centres, beats = np.zeros(0, np.int64), []
        if usable:
            self.counts["beat_analysed"] += 1
            z = pp.normalize(self._x.a[s:E]).astype(np.float32)
            probs = np.asarray(self.models.beat(z[None], np.array([s], np.int64)))[0]
            ev = mask_to_events(clean_mask(np.argmax(probs, axis=-1)))
            centres = np.array([s + int(p) for p, _ in ev], np.int64)
            beats = [((s + int(p)) / FS, str(c)) for p, c in ev]
        if self.trace is not None:
            self.trace.append({"stage": "beat", "t": T, "usable": usable,
                               "beats": [[int(c), b[1]] for c, b in zip(centres, beats)]})
        out = self._call("on_beats", T, at, T, beats, usable=usable)
        if self.tpl_wide is not None:
            out += self._call("on_template_beats", T, at, T, self._comparator(s, E, T), usable=usable,
                              lead_off=self._lead_off(s, E))
        out += self._call("on_beat_check", T, at, self._track.add_window(self._x.a[:E], s, usable, centres))
        return out

    def _comparator(self, s: int, E: int, T: float) -> list:
        """(time, unlike, plausible) for the detector's beats in [s, E) whose cut fits in the signal so far."""
        beats = [b for b in self._stream if s <= b < E and b - CUT_BEFORE >= 0 and b + CUT_AFTER <= E]
        new = [b for b in beats if b not in self._cmp]
        if new:
            cuts = np.stack([self._x.a[b - CUT_BEFORE:b + CUT_AFTER] for b in new])
            p = np.asarray(self.models.comparator(TC.pair_inputs(cuts, self.tpl_wide, FS),
                                                  np.array(new, np.int64)), np.float64).reshape(-1)
            ok = TC.plausible(TC.size_ratio(cuts, self.tpl_wide, FS), self.models.comparator_size_limits)
            self._cmp.update({b: (float(v), bool(k)) for b, v, k in zip(new, p, ok)})
            self.counts["comparator"] += len(new)
        thr = self.models.comparator_threshold
        out = [(b / FS, self._cmp[b][0] > thr, self._cmp[b][1]) for b in beats]
        if self.trace is not None:
            self.trace.append({"stage": "comparator", "t": T,
                               "beats": [[int(b), self._cmp[b][0], u, k] for b, (_, u, k) in zip(beats, out)]})
        return out

    # ------------------------------------------------------------------ ShockableNet, rate, SVT, RhythmNet
    def _shockable(self, E: int, T: float, at: float, rep) -> list[AppAlert]:
        s = E - SHOCK_LEN
        z = pp.normalize(self._x.a[s:E])
        p = float(np.asarray(self.models.shockable(z.astype(np.float32)[None], np.array([s], np.int64)))
                  .reshape(-1)[0])
        self.counts["shockable"] += 1
        p_vt = None
        if self.models.namer is not None and p >= self.dl.cfg.shock_threshold:
            p_vt = float(self.models.namer.p_vt(z))
            self.counts["namer"] += 1
        usable, lead = self._usable(s, E, C.GATE_MIN_P["rhythm"]), self._lead_off(s, E)
        if self.trace is not None:
            self.trace.append({"stage": "shockable", "t": T, "p": p, "p_vt": p_vt, "usable": usable,
                               "lead_off": lead})
        return self._call("on_shockable", T, at, T, p, rep, usable=usable, lead_off=lead, beats=None, p_vt=p_vt)

    def _rate(self, E: int, T: float, at: float, rep) -> list[AppAlert]:
        s = E - RATE_LEN
        usable, lead = self._usable(s, E, C.GATE_MIN_P["rhythm"]), self._lead_off(s, E)
        self._rate_win[E] = (usable, lead)
        self.counts["rate"] += 1
        peaks = np.asarray(rep.peaks, np.int64) + s
        new = peaks if self._first_rate else peaks[peaks >= E - TICK]
        self._first_rate = False
        for p in new:
            dup = self._last_peak is not None and int(p) - self._last_peak <= DEDUP
            self._last_peak = int(p)
            if not dup:
                self._stream.append(int(p))
        if self.trace is not None:
            self.trace.append({"stage": "rate", "t": T, "usable": usable, "lead_off": lead,
                               "findings": [f.kind for f in rep.findings], "beats": int(rep.n_beats),
                               "p_wave": self.p_wave is not None})
        return self._call("on_rate", T, at, T, rep, usable=usable, lead_off=lead, complete=True)

    def _fast_narrow_events(self, events, at: float) -> list[AppAlert]:
        """The tracker's events to on_fast_narrow, each with its decision window's gate verdict and lead status.
        A "template" event is the tracker's own patch-on template, which the app stores and the decision layer
        does not read: it is kept here (patch_on["tracker_template"]), not passed on."""
        out = []
        for e in events:
            self.counts["fast_narrow_events"] += 1
            if e.kind == "template":
                tpl = e.info.get("template")
                self.patch_on["tracker_template"] = (float(tpl.start), float(tpl.end), float(e.t))
                continue
            usable, lead = self._rate_win[int(round(float(e.t) * FS))]
            if self.trace is not None:
                self.trace.append({"stage": "fast_narrow", "t": float(e.t), "kind": e.kind, "usable": usable,
                                   "lead_off": lead})
            out += self._call("on_fast_narrow", float(e.t), at, [e], usable=usable, lead_off=lead)
        return out

    def _rhythm(self, E: int, T: float, at: float) -> list[AppAlert]:
        s = E - RHYTHM_LEN
        z = pp.normalize(self._x.a[s:E]).astype(np.float32)
        probs = tuple(float(v) for v in np.asarray(self.models.rhythm(z[None], np.array([s], np.int64)))[0])
        self.counts["rhythm"] += 1
        usable, lead = self._usable(s, E, C.GATE_MIN_P["rhythm"]), self._lead_off(s, E)
        if self.trace is not None:
            self.trace.append({"stage": "rhythm", "t": T, "p": list(probs), "usable": usable, "lead_off": lead})
        return self._call("on_rhythm", T, at, T, probs, usable=usable, lead_off=lead)

    # ------------------------------------------------------------------ helpers
    def _call(self, name: str, t: float, at: float, *args, **kw) -> list[AppAlert]:
        self.calls.append((round(float(t), 6), name))
        if self.trace is not None and name in ("on_rate", "on_beat_check", "flush"):
            # the decision layer's priority hold as it stands before the call: while a VF/VT alert or a WCT
            # episode is open, a rate warning that starts is not sent (DecisionLayer._rate_step)
            self.trace.append({"stage": "call", "t": round(float(t), 6), "name": name,
                               "held": bool(self.dl._shock_alert_open() or self.dl._vt_active)})
        got = getattr(self.dl, name)(*args, **kw) or []
        new = [AppAlert(float(a.t), a.kind, a.severity, a.source, a.detail, a.evidence, float(at)) for a in got]
        self.alerts += new
        return new

    def _take_recordings(self, at: float) -> None:
        self.recordings += [(float(at), r) for r in self.dl.take_recording_requests()]

    def _trim(self, E: int) -> None:
        """Forget detector beats no later beat window can need."""
        lo = E - BEAT_LEN - TICK
        if self._stream and self._stream[0] < lo:
            self._stream = [b for b in self._stream if b >= lo]
            self._cmp = {b: v for b, v in self._cmp.items() if b >= lo}


def _flags(lead_off, n: int) -> np.ndarray:
    """Per-sample lead status: 1 off, 0 on, -1 not reported."""
    if lead_off is None:
        return np.full(n, -1, np.int8)
    f = np.asarray(lead_off, bool)
    if f.ndim == 0:
        return np.full(n, int(f), np.int8)
    if f.size != n:
        raise ValueError(f"lead_off: {f.size} flags for {n} samples")
    return f.astype(np.int8)


def _plain(v):
    if isinstance(v, (np.floating, np.integer)):
        return v.item()
    if isinstance(v, tuple):
        return [_plain(u) for u in v]
    return v


def run(raw, models: Models, lead_off=None, chunk: int = FS, decision: DecisionConfig | None = None,
        trace: bool = False, use_p_wave: bool = True) -> AppReference:
    """A whole signal through the reference, `chunk` samples at a time (the result does not depend on it)."""
    raw = np.asarray(raw, np.float64)
    flags = None if lead_off is None else _flags(lead_off, raw.size)
    ref = AppReference(models, decision, trace, use_p_wave)
    for i in range(0, raw.size, max(1, int(chunk))):
        ref.push(raw[i:i + chunk], None if flags is None else flags[i:i + chunk] == 1)
    ref.finish()
    return ref


def alert_rows(alerts) -> list:
    """Plain rows to print or keep: [t, kind, severity, source, at, delay_s]."""
    return [[round(a.t, 3), a.kind, a.severity, a.source, round(a.at, 3), a.evidence.get("delay_s")]
            for a in alerts]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--npy", type=Path, required=True, help="raw signal, mV, 250 Hz (one channel)")
    ap.add_argument("--models", choices=("torch", "tflite"), default="torch")
    ap.add_argument("--checkpoints", type=Path, default=Path("checkpoints"))
    ap.add_argument("--exports", type=Path, default=Path("exports"))
    ap.add_argument("--chunk", type=int, default=FS, help="samples per push")
    a = ap.parse_args(argv)
    raw = np.load(a.npy).astype(np.float64).ravel()
    ref = run(raw, load_models(a.models, a.checkpoints, a.exports), chunk=a.chunk)
    print(f"{raw.size / FS:.0f} s, models: {a.models}, patch-on: {ref.patch_on}")
    for row in alert_rows(ref.alerts):
        print("  t {:>9.3f}  {:<24} {:<8} {:<14} at {:>9.3f}  delay {}".format(*row))
    print(f"{len(ref.alerts)} alerts, {len(ref.recordings)} recording requests")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
