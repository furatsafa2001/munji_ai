"""Export MUNJI's models to TFLite for the Flutter app, and prove they still agree.

    python -m munji_ai.export.export_tflite --model shockable \
        --checkpoint checkpoints/shockable_final/shockable_net.pt
    python -m munji_ai.export.export_tflite --model rhythm \
        --checkpoint checkpoints/rhythm_final/rhythm_net.pt
    python -m munji_ai.export.export_tflite --model gate \
        --checkpoint checkpoints/quality_gate.pt
    python -m munji_ai.export.export_tflite --model beat \
        --checkpoint checkpoints/beat_segmenter.pt

Converting needs litert-torch, which installs on Linux and macOS only (Google
Colab works). Its jax dependency is not pinned, and jax 0.12 lowers GELU to an
operation the converter cannot write ("failed to legalize vhlo.fma_v1"). Tested
to work (6 Dec 2026):

    pip install litert-torch==0.10.0 jax==0.11.2 jaxlib==0.11.2

Checking a converted file needs only the TFLite interpreter, which has Windows
wheels. So a file converted elsewhere is verified on the machine that holds the
validation cache:

    pip install ai-edge-litert==2.3.0
    python -m munji_ai.export.export_tflite --model beat \
        --checkpoint checkpoints/beat_segmenter.pt \
        --tflite path/to/beat_segmenter.tflite \
        --converted-with "litert-torch 0.10.0, torch 2.14.1, jax 0.11.2"

What it writes, in --out (default exports/)
-------------------------------------------
    <name>.tflite        float32 model with softmax folded in
                           shockable  [1, 1250] -> [1]  P(shockable)
                           rhythm     [1, 7500] -> [1, 3]  P(NSR), P(AF), P(OTHER)
                           gate       [1, 1250] -> [1]  P(usable)
                           beat       [1, 5000] -> [1, 5000, 4]  P(background, N, PAC, PVC)
                                                                   for every sample
    <name>.json          what the app needs to call it correctly: input spec,
                         preprocessing, classes, the decision rule (threshold
                         and confirmation, the gate's lines, or the beat
                         model's post-processing), training provenance,
                         verification results, SHA-256
    <name>_golden.json   validation windows with the expected outputs, for a
                         Dart unit test of the app's inference. The beat
                         model's file also holds the expected beats and
                         hand-made masks that test the post-processing alone.

Why verify
----------
Every reported number belongs to the PyTorch model. A converted model can
differ: operators are lowered, fused, sometimes approximated. So the TFLite
file is scored on the same validation windows and must agree before it ships.
The bars, the same for every model and fixed before any run:
    - the largest probability difference is 1e-4 or less (--max-diff);
    - classifiers: no window crosses the alert threshold differently;
    - gate: no window crosses either of its lines (config.GATE_MIN_P)
      differently;
    - beat model: every window gives the same beats after the post-processing
      the app runs (argmax, regions under 60 ms dropped, one beat per region at
      its centre): the same number, classes and sample positions.
The test split is not used; it is kept for the one end-to-end test after every
model is converted.

The decision settings come from config (CONFIRMATION, GATE_MIN_P,
BEAT_MIN_REGION_MS), the single source of truth, not from the checkpoint: a
checkpoint records the rule in force when it was trained, which can be older
than the adopted one.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import time
from datetime import date
from pathlib import Path

import numpy as np
import torch

from .. import config as C
from ..config import CACHE_DIR
from ..data.windows import load_cache

SPECS = {
    "shockable": {"name": "shockable_net", "stage": "shockable", "kind": "classifier", "rule_key": "vf",
                  "classes": ["not_shockable", "shockable"], "positive": "shockable",
                  "threshold": C.SHOCKABLE_THRESHOLD},
    "rhythm": {"name": "rhythm_net", "stage": "rhythm", "kind": "classifier", "rule_key": "af",
               "classes": list(C.RHYTHM_CLASSES), "positive": "AF", "threshold": 0.60},
    "gate": {"name": "quality_gate", "stage": "quality", "kind": "gate",
             "classes": list(C.QUALITY_CLASSES), "positive": "usable"},
    "beat": {"name": "beat_segmenter", "stage": "beat", "kind": "segmenter",
             "classes": list(C.BEAT_CLASSES)},
}

CONVERTER_PINS = "litert-torch==0.10.0 jax==0.11.2 jaxlib==0.11.2"
APP_PATH_NOTE = ("Training filtered whole recordings with zero-phase filters. The app runs the same "
                 "zero-phase response on the stream (inference.pipeline.app_model_path): the band-pass "
                 "and the notch at device_notch_hz as one cascade of second-order sections, forward over "
                 "the samples as they come from the steady state of the first, then back to front over "
                 "each app_block_s block once app_lookahead_s more has arrived, from the steady state of "
                 "the newest sample. A sample is final app_lookahead_s to app_lookahead_s + app_block_s "
                 "after it arrives. With it, RhythmNet's and ShockableNet's alerts were the training "
                 "filter's (experiments/filter_window_eval.py, 14 Dec 2026); the forward-only filter had "
                 "changed them (experiments/filter_path_eval.py). exports/beat_path_raw_golden.json gives "
                 "the filter's coefficients and its output from the raw signal, with the gate frames, "
                 "beat windows and beats (export/raw_golden.py, whose StreamFilter runs it on a stream). "
                 "notch_hz is the training notch; the app notches at device_notch_hz, the local grid "
                 "(60 Hz in Saudi Arabia), which differs inside the model band by under 0.06 dB "
                 "(tests/test_device_notch.py).")
CHUNK = 64          # beat windows per verification step: memory stays flat on 19,000 windows


def preprocessing_section() -> dict:
    """The "preprocessing" every model's json carries: the training filter, and the app's."""
    return {
        "resample_hz": C.TARGET_FS,
        "bandpass_hz": list(C.MODEL_BAND), "bandpass": f"Butterworth, order {C.FILTER_ORDER}, zero-phase",
        "notch_hz": C.MAINS_HZ, "notch_q": C.NOTCH_Q, "notch": "IIR notch, zero-phase",
        "device_notch_hz": C.DEVICE_MAINS_HZ,
        "app_filter": "zero-phase on the stream (inference.pipeline.app_model_path)",
        "app_lookahead_s": C.APP_FILTER_LOOKAHEAD_SEC, "app_block_s": C.APP_FILTER_BLOCK_SEC,
        "normalise": "(x - median(x)) / ((q75 - q25) / 1.349 + 1e-8), per window",
        "note": APP_PATH_NOTE,
    }


class Probabilities(torch.nn.Module):
    """The network with softmax folded in, so the app reads probabilities."""

    def __init__(self, net, index: int | None):
        super().__init__()
        self.net, self.index = net, index

    def forward(self, x):
        p = torch.softmax(self.net(x), dim=-1)
        return p[:, self.index] if self.index is not None else p


class SampleProbabilities(torch.nn.Module):
    """The beat segmenter with softmax folded in: (N, L) -> (N, L, classes).

    The class axis goes last, so the app reads one sample's four probabilities
    side by side."""

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        return torch.softmax(self.net(x), dim=1).permute(0, 2, 1)


def load_model(kind: str, checkpoint: Path):
    ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if kind == "shockable":
        from ..models.shockable_net import SHOCKABLE_IDX, build
        net, index = build(), SHOCKABLE_IDX
    elif kind == "rhythm":
        from ..models.rhythm_net import build
        net, index = build(), None
    elif kind == "gate":
        from ..models.quality_gate import build
        net, index = build(), C.QUALITY_CLASSES.index("usable")
    elif kind == "beat":
        from ..models.beat_segmenter import build
        net = build()
        net.load_state_dict(ck["state_dict"])
        return SampleProbabilities(net.eval()).eval(), ck
    else:
        raise ValueError(f"unknown model {kind!r}")
    net.load_state_dict(ck["state_dict"])
    return Probabilities(net.eval(), index).eval(), ck


def convert(model, n_samples: int, out_path: Path) -> None:
    try:
        import litert_torch as conv
    except ImportError:
        try:
            import ai_edge_torch as conv          # the package's former name
        except ImportError:
            raise SystemExit("litert-torch is not installed. In Colab, Linux or macOS:\n"
                             f"  pip install {CONVERTER_PINS}\n"
                             "It has no Windows wheels: convert there, then verify here with\n"
                             "--tflite (needs only: pip install ai-edge-litert==2.3.0).")
    conv.convert(model, (torch.zeros(1, n_samples),)).export(str(out_path))


def converter_versions() -> str:
    from importlib.metadata import PackageNotFoundError, version
    out = []
    for pkg in ("litert-torch", "torch", "jax"):
        try:
            out.append(f"{pkg} {version(pkg)}")
        except PackageNotFoundError:
            pass
    return ", ".join(out)


def interpreter(path: Path):
    try:
        from ai_edge_litert.interpreter import Interpreter
    except ImportError:
        try:
            import tensorflow as tf
            Interpreter = tf.lite.Interpreter
        except ImportError:
            raise SystemExit("No TFLite interpreter: pip install ai-edge-litert==2.3.0")
    it = Interpreter(model_path=str(path))
    it.allocate_tensors()
    return it


def run_one(it, x: np.ndarray) -> np.ndarray:
    """One window through a ready interpreter, output with its batch axis dropped."""
    inp, out = it.get_input_details()[0], it.get_output_details()[0]
    it.set_tensor(inp["index"], np.asarray(x, np.float32)[None])
    it.invoke()
    return it.get_tensor(out["index"])[0].copy()


def score_tflite(path: Path, X: np.ndarray) -> np.ndarray:
    it = interpreter(path)
    inp, out = it.get_input_details()[0], it.get_output_details()[0]
    rows = []
    for x in X:
        it.set_tensor(inp["index"], x[None].astype(np.float32))
        it.invoke()
        rows.append(it.get_tensor(out["index"]).reshape(-1).copy())
    return np.stack(rows).astype(np.float32)


@torch.no_grad()
def score_torch(model, X: np.ndarray) -> np.ndarray:
    out = [model(torch.from_numpy(X[i:i + 256].astype(np.float32))).numpy()
           for i in range(0, len(X), 256)]
    return np.concatenate(out).reshape(len(X), -1).astype(np.float32)


def rates(y: np.ndarray, pos: np.ndarray, positive: str) -> dict:
    t = y == positive
    return {"sensitivity": float((t & pos).sum() / max(t.sum(), 1)),
            "specificity": float((~t & ~pos).sum() / max((~t).sum(), 1))}


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ------------------------------------------------------------ beat helpers
def beats_of(mask) -> list[list]:
    """The app's post-processing on one argmax mask: regions under
    config.BEAT_MIN_REGION_MS become background, then one beat per remaining
    region at its centre. [[sample, class], ...]."""
    from ..models.beat_segmenter import clean_mask
    from ..train.train_beat import mask_to_events
    return [[int(s), str(c)] for s, c in mask_to_events(clean_mask(np.asarray(mask)))]


def postprocess_cases() -> list[dict]:
    """Hand-made masks that test the post-processing alone, for the Dart port.

    Each mask is given as runs [[class id, length], ...]; the expected beats
    come from the Python functions the app must match. 60 ms at 250 Hz is 15
    samples: a run of 14 is dropped, a run of 15 is kept."""
    cases = [
        ("a 14-sample PVC run is dropped, a 15-sample N run is kept",
         [[0, 30], [3, 14], [0, 40], [1, 15], [0, 30]]),
        ("touching runs of two classes are judged one by one: N kept, the 10-sample PVC dropped",
         [[0, 20], [1, 20], [3, 10], [0, 30]]),
        ("one background sample splits a class into two runs, both too short",
         [[0, 20], [2, 10], [0, 1], [2, 10], [0, 20]]),
        ("runs touching both window edges are beats; the centre is (first + end) // 2, end exclusive",
         [[1, 16], [0, 50], [3, 20], [0, 50], [2, 17]]),
        ("an even-length run: samples 100 to 119 give the beat at 110",
         [[0, 100], [1, 20], [0, 80]]),
        ("background only: no beats", [[0, 120]]),
    ]
    out = []
    for why, runs in cases:
        mask = np.concatenate([np.full(n, c, np.int64) for c, n in runs])
        out.append({"why": why, "runs": runs, "length": int(mask.size),
                    "expected_beats": beats_of(mask)})
    return out


def pick_beat_golden(Y: np.ndarray, n: int, seed: int = 0) -> np.ndarray:
    """Up to n windows with a PVC, n with a PAC and no PVC, n with only normal
    beats, by the expert masks."""
    ids = {name: C.BEAT_CLASSES.index(name) for name in ("N", "PAC", "PVC")}
    has = {k: (Y == v).any(axis=1) for k, v in ids.items()}
    groups = [np.flatnonzero(has["PVC"]),
              np.flatnonzero(has["PAC"] & ~has["PVC"]),
              np.flatnonzero(has["N"] & ~has["PAC"] & ~has["PVC"])]
    rng = np.random.default_rng(seed)
    pick = [rng.choice(g, min(n, len(g)), replace=False) for g in groups if len(g)]
    return np.sort(np.concatenate(pick)) if pick else np.array([], int)


# ------------------------------------------------------------ verification
def verify_classifier(model, tfl, val, spec, a, ck):
    X, y = val["X"].astype(np.float32), np.asarray(val["y"], dtype=str)
    thr = float(a.threshold if a.threshold is not None else ck.get("threshold", spec["threshold"]))
    rule = list(C.CONFIRMATION[spec["rule_key"]])
    ck_rule = ck.get("confirmation")
    print(f"decision    threshold {thr} on P({spec['positive']}), confirmation {rule[0]} of {rule[1]}"
          + (f"  (checkpoint recorded {tuple(ck_rule)}; config wins)"
             if ck_rule and tuple(ck_rule) != tuple(rule) else ""))
    p_t, p_l = score_torch(model, X), score_tflite(tfl, X)
    k = spec["classes"].index(spec["positive"]) if p_t.shape[1] > 1 else 0
    diff = np.abs(p_t - p_l)
    flips = int(((p_t[:, k] >= thr) != (p_l[:, k] >= thr)).sum())
    r_t = rates(y, p_t[:, k] >= thr, spec["positive"])
    r_l = rates(y, p_l[:, k] >= thr, spec["positive"])
    ok = float(diff.max()) <= a.max_diff and flips == 0
    print(f"\nverified on the validation split ({len(X):,} windows)")
    print(f"  largest probability difference   {diff.max():.2e}  (mean {diff.mean():.2e})")
    print(f"  windows crossing {thr:.2f} differently  {flips}")
    print(f"  sensitivity  PyTorch {r_t['sensitivity']:.4f}   TFLite {r_l['sensitivity']:.4f}")
    print(f"  specificity  PyTorch {r_t['specificity']:.4f}   TFLite {r_l['specificity']:.4f}")

    rng = np.random.default_rng(0)
    pos_i, neg_i = np.flatnonzero(y == spec["positive"]), np.flatnonzero(y != spec["positive"])
    pick = np.concatenate([rng.choice(pos_i, min(a.golden, len(pos_i)), replace=False),
                           rng.choice(neg_i, min(a.golden, len(neg_i)), replace=False)])
    out_names = (spec["classes"] if p_l.shape[1] > 1 else [f"p_{spec['positive']}"])
    golden = {"model": tfl.name, "output_order": out_names, "threshold": thr,
              "note": "inputs are already preprocessed and normalised windows",
              "cases": [{"label": str(y[i]), "input": [round(float(v), 6) for v in X[i]],
                         "expected": [round(float(v), 6) for v in p_l[i]]} for i in pick]}
    meta = {
        "output": {"order": out_names, "shape": list(p_l.shape[1:]) or [1], "range": [0, 1]},
        "decision": {"positive_class": spec["positive"], "threshold": thr,
                     "confirmation_n_of_m": rule,
                     "meaning": "alert when n of the last m windows reach the threshold"},
        "verification": {"split": "val", "windows": int(len(X)),
                         "max_abs_diff": float(diff.max()), "mean_abs_diff": float(diff.mean()),
                         "threshold_flips": flips, "pytorch": r_t, "tflite": r_l,
                         "passed": bool(ok)},
    }
    return meta, golden, ok


def verify_gate(model, tfl, val, spec, a, ck):
    X, y = val["X"].astype(np.float32), np.asarray(val["y"], dtype=str)
    lines = dict(C.GATE_MIN_P)
    print(f"decision    P(usable) per 5 s window; lines {lines}, combined by {C.GATE_COMBINER}")
    p_t, p_l = score_torch(model, X)[:, 0], score_tflite(tfl, X)[:, 0]
    diff = np.abs(p_t - p_l)
    flips = {k: int(((p_t >= v) != (p_l >= v)).sum()) for k, v in lines.items()}
    r = {k: {"pytorch": rates(y, p_t >= v, "usable"), "tflite": rates(y, p_l >= v, "usable")}
         for k, v in lines.items()}
    ok = float(diff.max()) <= a.max_diff and not any(flips.values())
    print(f"\nverified on the validation split ({len(X):,} windows)")
    print(f"  largest probability difference   {diff.max():.2e}  (mean {diff.mean():.2e})")
    for k, v in lines.items():
        print(f"  windows crossing {k} ({v:.2f}) differently  {flips[k]}")
        print(f"    usable kept      PyTorch {r[k]['pytorch']['sensitivity']:.4f}   "
              f"TFLite {r[k]['tflite']['sensitivity']:.4f}")
        print(f"    unusable refused PyTorch {r[k]['pytorch']['specificity']:.4f}   "
              f"TFLite {r[k]['tflite']['specificity']:.4f}")

    # Expected outputs on the rounded inputs the golden file holds, so a near
    # tie cannot flip between the file and the app's test.
    rng = np.random.default_rng(0)
    pos_i, neg_i = np.flatnonzero(y == "usable"), np.flatnonzero(y != "usable")
    pick = np.concatenate([rng.choice(pos_i, min(a.golden, len(pos_i)), replace=False),
                           rng.choice(neg_i, min(a.golden, len(neg_i)), replace=False)])
    it = interpreter(tfl)
    cases = []
    for i in pick:
        xr = np.round(X[i].astype(np.float64), 6).astype(np.float32)
        cases.append({"label": str(y[i]), "input": [round(float(v), 6) for v in xr],
                      "expected": [round(float(run_one(it, xr).reshape(-1)[0]), 6)]})
    golden = {"model": tfl.name, "output_order": ["p_usable"], "lines": lines,
              "note": "inputs are already preprocessed 5 s windows, each normalised on its own",
              "cases": cases}
    meta = {
        "output": {"order": ["p_usable"], "shape": [1], "range": [0, 1]},
        "decision": {
            "positive_class": "usable", "lines": lines, "combiner": C.GATE_COMBINER,
            "meaning": ("P(usable) for each 5 s window. A longer window is usable when the "
                        f"{C.GATE_COMBINER} P(usable) of the 5 s windows inside it reaches the line "
                        "of the stage that reads it: morphology for the beat model's 20 s windows "
                        "(four 5 s windows), rhythm for the rate rules' 40 s windows (eight). "
                        "ShockableNet is not silenced by the gate.")},
        "verification": {"split": "val", "windows": int(len(X)),
                         "max_abs_diff": float(diff.max()), "mean_abs_diff": float(diff.mean()),
                         "line_flips": flips, "rates": r, "passed": bool(ok)},
    }
    return meta, golden, ok


def verify_beat(model, tfl, val, spec, a, ck):
    from ..models.beat_segmenter import clean_mask
    from ..train.train_beat import beat_scores, mask_to_events

    X, Y = val["X"], np.asarray(val["y"])
    n, L = X.shape
    min_w = int(round(C.BEAT_MIN_REGION_MS * C.TARGET_FS / 1000.0))
    print(f"decision    argmax per sample; regions under {C.BEAT_MIN_REGION_MS:.0f} ms "
          f"({min_w} samples) dropped; one beat per region at its centre")
    it = interpreter(tfl)
    m_t = np.zeros((n, L), np.uint8)
    m_l = np.zeros((n, L), np.uint8)
    largest, total, count, flips, differ, n_beats = 0.0, 0.0, 0, 0, [], 0
    t0 = time.time()
    for s in range(0, n, CHUNK):
        xb = X[s:s + CHUNK].astype(np.float32)
        with torch.no_grad():
            p_t = model(torch.from_numpy(xb)).numpy()
        p_l = np.stack([run_one(it, x) for x in xb])
        d = np.abs(p_t - p_l)
        largest, total, count = max(largest, float(d.max())), total + float(d.sum()), count + d.size
        a_t, a_l = p_t.argmax(-1), p_l.argmax(-1)
        flips += int((a_t != a_l).sum())
        c_t, c_l = clean_mask(a_t), clean_mask(a_l)
        for i in range(len(xb)):
            e_t = mask_to_events(c_t[i])
            n_beats += len(e_t)
            if e_t != mask_to_events(c_l[i]):
                differ.append(s + i)
        m_t[s:s + len(xb)], m_l[s:s + len(xb)] = c_t, c_l
        if (s // CHUNK) % 50 == 0:
            print(f"  {s + len(xb):,} of {n:,} windows  ({time.time() - t0:.0f} s)", flush=True)
    s_t, s_l = beat_scores(Y, m_t), beat_scores(Y, m_l)
    ok = largest <= a.max_diff and not differ
    print(f"\nverified on the validation split ({n:,} windows, {n_beats:,} beats)")
    print(f"  largest probability difference   {largest:.2e}  (mean {total / max(count, 1):.2e})")
    print(f"  samples whose class differs      {flips:,} of {n * L:,}")
    print(f"  windows whose beats differ       {len(differ)}"
          + (f"  (first: {differ[:5]})" if differ else ""))
    print(f"  macro F1 against the experts     PyTorch {s_t['macro_f1']:.4f}   TFLite {s_l['macro_f1']:.4f}")
    for c in ("N", "PAC", "PVC", "QRS (any beat)"):
        pt, pl = s_t["per_class"][c], s_l["per_class"][c]
        print(f"    {c:<15} sens {pt['sensitivity']:.4f} / {pl['sensitivity']:.4f}   "
              f"prec {pt['precision']:.4f} / {pl['precision']:.4f}")

    pick = pick_beat_golden(Y, a.golden)
    cases = []
    for i in pick:
        xr = np.round(X[i].astype(np.float64), 6).astype(np.float32)
        am = run_one(it, xr).argmax(-1)
        cases.append({"window": int(i), "input": [round(float(v), 6) for v in xr],
                      "expected_mask": am.astype(int).tolist(),
                      "expected_beats": beats_of(am)})
    golden = {"model": tfl.name, "output_order": spec["classes"],
              "min_region_samples": min_w,
              "note": ("inputs are already preprocessed 20 s windows, each normalised on its own. "
                       "expected_mask: the argmax of the TFLite output per sample, before "
                       "post-processing. expected_beats: [sample, class] after it. "
                       "postprocess_cases test the post-processing alone: a mask given as runs "
                       "[[class id, length], ...]."),
              "cases": cases, "postprocess_cases": postprocess_cases()}

    def brief(sc):
        return {"macro_f1": sc["macro_f1"],
                **{c: {k: sc["per_class"][c][k] for k in ("sensitivity", "precision")}
                   for c in ("N", "PAC", "PVC", "QRS (any beat)")}}

    meta = {
        "output": {"order": spec["classes"], "shape": [L, len(spec["classes"])], "range": [0, 1],
                   "meaning": "P(class) for every sample of the window"},
        "postprocessing": {
            "steps": ["argmax over the classes, per sample",
                      f"a run of one class shorter than {min_w} samples "
                      f"({C.BEAT_MIN_REGION_MS:.0f} ms) becomes background",
                      "each remaining run of one non-background class is one beat, at sample "
                      "(first + end) // 2, end exclusive, with that class"],
            "min_region_ms": C.BEAT_MIN_REGION_MS, "min_region_samples": min_w,
            "python": "models.beat_segmenter.clean_mask, then train.train_beat.mask_to_events"},
        "decision": {
            "gate": (f"run only on a 20 s window whose four 5 s gate windows have a "
                     f"{C.GATE_COMBINER} P(usable) of {C.GATE_MIN_P['morphology']} or more "
                     "(GATE_MIN_P['morphology'])"),
            "overlap": (f"windows overlap by half; a beat within {C.BEAT_DEDUP_SEC} s of the one "
                        "kept before it is the same beat (config.BEAT_DEDUP_SEC)"),
            "consumers": "decision_layer.on_beats, rules.beat_check.BeatTrack"},
        "verification": {"split": "val", "windows": int(n), "beats": int(n_beats),
                         "max_abs_diff": largest, "mean_abs_diff": total / max(count, 1),
                         "sample_class_flips": flips, "windows_beats_differ": len(differ),
                         "pytorch": brief(s_t), "tflite": brief(s_l), "passed": bool(ok)},
    }
    return meta, golden, ok


VERIFY = {"classifier": verify_classifier, "gate": verify_gate, "segmenter": verify_beat}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=sorted(SPECS), required=True)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--tflite", type=Path, default=None,
                    help="verify this already converted file instead of converting (for Windows)")
    ap.add_argument("--converted-with", default="",
                    help="with --tflite: the converter versions that made the file, for the record")
    ap.add_argument("--threshold", type=float, default=None,
                    help="classifiers: alert threshold on the positive class (default: the adopted one)")
    ap.add_argument("--out", type=Path, default=Path("exports"))
    ap.add_argument("--cache", type=Path, default=CACHE_DIR)
    ap.add_argument("--golden", type=int, default=10,
                    help="windows per class (beat model: per group) in the golden file")
    ap.add_argument("--max-diff", type=float, default=1e-4)
    ap.add_argument("--max-windows", type=int, default=0,
                    help="verify on the first N validation windows only (0: all); a trial, not a release")
    a = ap.parse_args(argv)

    spec = SPECS[a.model]
    stage, name = spec["stage"], spec["name"]
    model, ck = load_model(a.model, a.checkpoint)
    n = C.window_samples(stage)
    a.out.mkdir(parents=True, exist_ok=True)
    tfl = a.out / f"{name}.tflite"

    print(f"model       {a.model}: {a.checkpoint} (epoch {ck.get('epoch')})")
    if a.tflite is not None:
        if not a.tflite.exists():
            raise SystemExit(f"no file at {a.tflite}")
        if a.tflite.resolve() != tfl.resolve():
            shutil.copyfile(a.tflite, tfl)
        made = {"converted_here": False, "converted_with": a.converted_with or "not given"}
        print(f"tflite      {a.tflite} (converted elsewhere; verified here)")
    else:
        t0 = time.time()
        convert(model, n, tfl)
        made = {"converted_here": True, "converted_with": converter_versions()}
        print(f"converted   {tfl}  ({tfl.stat().st_size / 1e3:.0f} kB, {time.time() - t0:.0f} s)")

    val = load_cache(stage, "val", a.cache)
    if a.max_windows:
        val = {k: (v[:a.max_windows] if k in ("X", "y") else v) for k, v in val.items()}
        print(f"trial       first {len(val['X']):,} validation windows only")
    meta_k, golden, ok = VERIFY[spec["kind"]](model, tfl, val, spec, a, ck)
    if a.max_windows:
        ok = False
        meta_k["verification"].update(trial_only=True, passed=False)
    (a.out / f"{name}_golden.json").write_text(json.dumps(golden))

    meta = {
        "model": name, "file": tfl.name, "exported": date.today().isoformat(),
        "sha256": sha256(tfl),
        "checkpoint": {"file": Path(a.checkpoint).name, "epoch": ck.get("epoch"),
                       "sha256": sha256(a.checkpoint)},
        "conversion": made,
        "input": {"shape": [1, n], "dtype": "float32", "sample_rate_hz": C.TARGET_FS,
                  "window_s": C.WINDOW_SEC[stage], "stride_s": C.WINDOW_STRIDE_SEC[stage],
                  "leads": 1},
        "preprocessing": preprocessing_section(),
        **{k: v for k, v in meta_k.items() if k != "verification"},
        "training": {k2: ck.get(k2) for k2 in ("epoch", "augment", "gamma", "extra_negatives",
                                                "val_beat_f1", "val_macro_f1", "cache_hash")
                     if k2 in ck},
        "verification": meta_k["verification"],
    }
    (a.out / f"{name}.json").write_text(json.dumps(meta, indent=2))
    print(f"\nwrote {tfl.name}, {name}.json, {name}_golden.json in {a.out}")
    if a.max_windows:
        print("TRIAL: not every validation window was checked; run without --max-windows to release")
    else:
        print("PASSED: the TFLite model agrees with PyTorch" if ok
              else "FAILED: the TFLite model disagrees; do not ship it")
    return 0 if ok or a.max_windows else 1


if __name__ == "__main__":
    raise SystemExit(main())
