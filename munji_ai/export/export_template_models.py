"""Export the template comparator and the wide-baseline model to TFLite, and prove they still agree.

    python -m munji_ai.export.export_template_models                      # both
    python -m munji_ai.export.export_template_models --model comparator
    python -m munji_ai.export.export_template_models --model wide

Each takes the adopted checkpoint unless --checkpoint names another:
checkpoints/template_comparator/template_comparator.pt and
checkpoints/wide_baseline/wide_baseline.pt. Run where litert-torch installs,
as export_tflite (Linux or macOS; it has no Windows wheels). Pin jax and
jaxlib (0.12.0.1 here): 0.12.1 and later write an operator (vhlo.fma_v1) that
litert-torch 0.10.0 rejects.

What it writes, in --out (default exports/)
-------------------------------------------
    template_comparator.tflite   [1, 2, 201] -> [1]  P(ventricular), sigmoid folded in
    wide_baseline.tflite         [1, 1, 201] -> [1]  P(wide), sigmoid folded in
    <name>.json                  what the app needs to call it correctly: the
                                 raw inputs and how the model input is made
                                 from them, step by step with every number;
                                 the decision (strictly above the threshold);
                                 the comparator's size check; what goes to the
                                 decision layer; training provenance;
                                 verification; the converter's versions; SHA-256
    <name>_golden.json           validation cases from the raw inputs the app
                                 holds (the beat as cut, the patient's wide
                                 template) to the model input, the TFLite
                                 output and the decision: one Dart test covers
                                 the preprocessing and the inference

Why verify
----------
As export_tflite: every reported number belongs to the PyTorch model, so the
TFLite file is scored on validation inputs and must agree before it ships:
the largest probability difference at most 1e-4, and no input called
differently at the threshold. The call is strictly above the threshold, as
the training scripts, the bars and the decision layer make it.

The comparator is checked on the Icentia11k val patients' template pairs, the
wide model on PTB-XL fold 9 and the Chapman val patients. None of them holds a
test patient (the pairs have none, PTB-XL fold 10 is never built, Chapman is
val only), so the test split stays for the one end-to-end test.

The converter and the scorer are local copies of export_tflite's, so the two
exports can change apart.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import time
from datetime import date
from importlib import metadata
from pathlib import Path

import numpy as np
import torch

from ..config import CACHE_DIR, TARGET_FS, VT_MIN_BPM
from ..models import template_comparator as TC
from ..models import wide_baseline as WB
from ..train import train_template_comparator as TT
from ..train import train_wide_baseline as TW

MAX_DIFF = 1e-4
NAMES = {"comparator": "template_comparator", "wide": "wide_baseline"}
CHECKPOINTS = {"comparator": TT.OUT / "template_comparator.pt", "wide": TW.OUT / "wide_baseline.pt"}
PACKAGES = ("torch", "litert-torch", "ai-edge-torch", "ai-edge-litert", "jax", "jaxlib", "tensorflow", "numpy")
GOLDEN_COMPARATOR = (("normal beat", 3), ("normal beat at 100 bpm or more", 3), ("supraventricular beat", 4),
                     ("ventricular beat", 6))
GOLDEN_WIDE = (("wide: global QRS 120 ms or more", 6), ("narrow: global QRS under 110 ms", 6),
               ("between: global QRS 110 to 119 ms, or not measured", 2), ("Chapman val, normal ECG", 2))
GROUP_NAMES = {"N": "normal", "N_fast": "normal, 100 bpm or more", "S": "supraventricular",
               "V": "ventricular (caught)"}
WIDE_NAMES = {"ptbxl_wide_called_wide": "PTB-XL fold 9, wide called wide",
              "ptbxl_narrow_called_narrow": "PTB-XL fold 9, narrow called narrow",
              "chapman_normal_called_narrow": "Chapman val, normal called narrow"}


class Probability(torch.nn.Module):
    """The network with the sigmoid folded in, so the app reads a probability."""

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        return torch.sigmoid(self.net(x))


# ------------------------------------------------------------------ convert and score
def convert(model, shape: tuple, out_path: Path) -> None:
    """The model to a TFLite file, for an input of this fixed shape."""
    try:
        import litert_torch as conv
    except ImportError:
        try:
            import ai_edge_torch as conv          # the package's former name
        except ImportError:
            raise SystemExit("litert-torch is not installed. On Linux or macOS:\n"
                             "  pip install torch==2.14.1 litert-torch==0.10.0 jax==0.12.0.1 jaxlib==0.12.0.1\n"
                             "It has no Windows wheels.")
    conv.convert(model.eval(), (torch.zeros(*shape),)).export(str(out_path))


def score_tflite(path: Path, X: np.ndarray) -> np.ndarray:
    """P for each input, one at a time, as the app calls the model. Stops if
    the file's input is not (1, *X.shape[1:]) float32, the shape the metadata
    states."""
    try:
        from ai_edge_litert.interpreter import Interpreter
    except ImportError:
        import tensorflow as tf
        Interpreter = tf.lite.Interpreter
    it = Interpreter(model_path=str(path))
    it.allocate_tensors()
    inp, out = it.get_input_details()[0], it.get_output_details()[0]
    want = [1, *X.shape[1:]]
    if [int(v) for v in inp["shape"]] != want or np.dtype(inp["dtype"]) != np.float32:
        raise SystemExit(f"{path.name}: input {list(inp['shape'])} {np.dtype(inp['dtype'])}, expected {want} float32")
    p = np.zeros(len(X), np.float32)
    for i, x in enumerate(X):
        it.set_tensor(inp["index"], x[None].astype(np.float32))
        it.invoke()
        p[i] = it.get_tensor(out["index"]).reshape(-1)[0]
    return p


@torch.no_grad()
def score_torch(model, X: np.ndarray, batch: int = 1024) -> np.ndarray:
    out = [model(torch.from_numpy(X[i:i + batch].astype(np.float32))).numpy().reshape(-1)
           for i in range(0, len(X), batch)]
    return np.concatenate(out).astype(np.float32) if out else np.zeros(0, np.float32)


def compare(p_torch: np.ndarray, p_tflite: np.ndarray, thr: float, max_diff: float = MAX_DIFF) -> dict:
    """The largest and mean probability difference, and how many inputs the two
    call differently, strictly above thr. Passed only with something compared."""
    a, b = np.asarray(p_torch, np.float64), np.asarray(p_tflite, np.float64)
    diff = np.abs(a - b)
    flips = int(((a > thr) != (b > thr)).sum())
    big = float(diff.max()) if len(diff) else float("nan")
    return {"max_abs_diff": big, "mean_abs_diff": float(diff.mean()) if len(diff) else float("nan"),
            "threshold_flips": flips, "passed": bool(len(diff) > 0 and big <= max_diff and flips == 0)}


# ------------------------------------------------------------------ data (validation only)
def comparator_val(cache: Path, fs: int = TARGET_FS) -> dict:
    """The val pairs as bar A reads them (X from train_template_comparator.load),
    with the raw beats and templates the golden file starts from, and each
    beat's alignment shift and size ratio."""
    path = cache / "template_pairs_val.npz"
    if not path.exists():
        raise SystemExit(f"missing {path}: build it with  python -m munji_ai.data.template_pairs --workers 4")
    d = TT.load(path, fs)
    with np.load(path, allow_pickle=False) as z:
        d["beat"] = z["beat"].astype(np.float64)
        d["tpl_wide"] = z["tpl_wide"].astype(np.float64)
        d["pidx"] = z["pidx"].astype(int)
    d["shift"] = np.zeros(len(d["beat"]), int)
    d["ratio"] = np.zeros(len(d["beat"]))
    for k in np.unique(d["pidx"]):
        rows = np.flatnonzero(d["pidx"] == k)
        d["shift"][rows] = TC.align(d["beat"][rows], d["tpl_wide"][k], fs)[1]
        d["ratio"][rows] = TC.size_ratio(d["beat"][rows], d["tpl_wide"][k], fs)
    return d


def wide_val(cache: Path) -> dict:
    """PTB-XL fold 9 (split "val") and, when built, the Chapman val patients:
    the raw templates, the model input (wide_baseline.prep) and the truth."""
    path = cache / "wide_templates_ptbxl.npz"
    if not path.exists():
        raise SystemExit(f"missing {path}: build it with  python -m munji_ai.data.wide_templates --workers 4")
    d = TW.load(path)
    va = d["split"] == "val"
    n = int(va.sum())
    parts = {"raw": [d["X"][va]], "source": [np.array(["ptbxl"] * n)], "qrs": [d["qrs"][va].astype(float)],
             "normal": [np.zeros(n, bool)]}
    ch = cache / "wide_templates_chapman.npz"
    if ch.exists():
        c = TW.load(ch)
        cv = c["split"] == "val"
        m = int(cv.sum())
        parts["raw"].append(c["X"][cv])
        parts["source"].append(np.array(["chapman"] * m))
        parts["qrs"].append(np.full(m, np.nan))
        parts["normal"].append(c["normal"][cv].astype(bool))
    out = {k: np.concatenate(v) for k, v in parts.items()}
    out["raw"] = out["raw"].astype(np.float64)
    out["X"] = WB.prep(out["raw"])
    out["truth"] = np.where(out["source"] == "ptbxl", TW.truth(out["qrs"]), -2)   # 1 wide, 0 narrow, -1 between
    return out


def comparator_rates(called: np.ndarray, d: dict) -> dict:
    return {g: {"share": r, "n": n} for g, (r, n) in TT.rates(called, d["cls"], d["bpm"]).items()}


def wide_rates(called: np.ndarray, d: dict) -> dict:
    ptb, ch = d["source"] == "ptbxl", d["source"] == "chapman"

    def share(mask, want):
        return {"share": float((called[mask] == want).mean()) if mask.any() else None, "n": int(mask.sum())}
    out = {"ptbxl_wide_called_wide": share(ptb & (d["truth"] == 1), True),
           "ptbxl_narrow_called_narrow": share(ptb & (d["truth"] == 0), False)}
    if ch.any():
        out["chapman_normal_called_narrow"] = share(ch & d["normal"], False)
    return out


# ------------------------------------------------------------------ golden cases
def pick(groups, extra, rng) -> list:
    """(row, why) for the golden file: k rows at random from each (why, mask, k),
    then one row from each (why, mask) of extra, the cases where a port most
    easily goes wrong. A row is taken once: when every row of an extra is
    already taken, its why is added to the first of them."""
    whys: dict = {}
    for why, mask, k in groups:
        idx = [int(i) for i in np.flatnonzero(mask) if int(i) not in whys]
        for i in (rng.choice(idx, min(k, len(idx)), replace=False) if idx else []):
            whys[int(i)] = [why]
    for why, mask in extra:
        rows = [int(i) for i in np.flatnonzero(mask)]
        idx = [i for i in rows if i not in whys]
        if idx:
            whys[int(rng.choice(idx))] = [why]
        elif rows:
            whys[rows[0]].append(why)
    return [(i, "; ".join(w)) for i, w in whys.items()]


def nearest(p: np.ndarray, thr: float) -> np.ndarray:
    m = np.zeros(len(p), bool)
    if len(p):
        m[int(np.argmin(np.abs(np.asarray(p, np.float64) - thr)))] = True
    return m


def comparator_cases(d: dict, p: np.ndarray, thr: float, limits, fs: int = TARGET_FS,
                     golden=GOLDEN_COMPARATOR, seed: int = 0) -> tuple:
    """(cases, largest difference between the input made one beat at a time and
    the batch input the model was scored on)."""
    _, _, lag, _ = TC.sizes(fs)
    cls, bpm = d["cls"], d["bpm"]
    masks = {"normal beat": (cls == "N") & (bpm < VT_MIN_BPM), "normal beat at 100 bpm or more":
             (cls == "N") & (bpm >= VT_MIN_BPM), "supraventricular beat": cls == "S", "ventricular beat": cls == "V"}
    extra = [(f"alignment at the start of its band (shift -{lag})", d["shift"] == -lag),
             (f"alignment at the end of its band (shift +{lag})", d["shift"] == lag),
             (f"input clipped at -{TC.CLIP:g} or {TC.CLIP:g}", (np.abs(d["X"]) >= TC.CLIP).any(axis=(1, 2))),
             ("the size check rejects it (not a heartbeat)", ~TC.plausible(d["ratio"], limits)),
             ("score nearest the threshold", nearest(p, thr))]
    rows = pick([(w, masks[w], k) for w, k in golden], extra, np.random.default_rng(seed))
    cases, worst = [], 0.0
    for i, why in rows:
        beat, tpl = d["beat"][i], d["tpl_wide"][d["pidx"][i]]
        x = TC.pair_inputs(beat[None], tpl, fs)[0]            # one beat at a time, as the app will
        worst = max(worst, float(np.abs(x - d["X"][i]).max()))
        cases.append({"why": why, "label": str(cls[i]), "bpm": _num(bpm[i], 1),
                      "beat": _exact(beat), "template_wide": _exact(tpl), "shift": int(d["shift"][i]),
                      "size_ratio": float(d["ratio"][i]), "plausible": bool(TC.plausible(d["ratio"][i], limits)),
                      "input": [_f32(row) for row in x], "expected": _f32([p[i]]), "unlike": bool(p[i] > thr)})
    return cases, worst


def wide_cases(d: dict, p: np.ndarray, thr: float, golden=GOLDEN_WIDE, seed: int = 0) -> list:
    ptb = d["source"] == "ptbxl"
    masks = {golden[0][0]: ptb & (d["truth"] == 1), golden[1][0]: ptb & (d["truth"] == 0),
             golden[2][0]: ptb & (d["truth"] == -1), golden[3][0]: (d["source"] == "chapman") & d["normal"]}
    rows = pick([(w, masks[w], k) for w, k in golden], [("score nearest the threshold", nearest(p, thr))],
                np.random.default_rng(seed))
    cases = []
    for i, why in rows:
        if d["source"][i] == "ptbxl":
            src, label = "PTB-XL fold 9", {1: "wide", 0: "narrow", -1: "between"}[int(d["truth"][i])]
        else:
            src, label = "Chapman val", "normal" if d["normal"][i] else "other"
        cases.append({"why": why, "source": src, "label": label, "qrs_ms": _num(d["qrs"][i], 1),
                      "template_wide": _exact(d["raw"][i]), "input": [_f32(d["X"][i][0])],
                      "expected": _f32([p[i]]), "wide": bool(p[i] > thr)})
    return cases


# ------------------------------------------------------------------ what the app needs
def raw_inputs(fs: int = TARGET_FS) -> dict:
    pre, W, lag, _ = TC.sizes(fs)
    after = W - pre - 1
    return {
        "signal": "the model-path signal the beat detector reads (resampled to 250 Hz, band-pass 0.5 to 40 Hz, "
                  "notch 50 Hz), in mV",
        "beat": f"{W + 2 * lag} samples: {pre + lag} ({(pre + lag) / fs:.2f} s) before the detected peak to "
                f"{after + lag} ({(after + lag) / fs:.2f} s) after it; the peak at index {pre + lag}",
        "template_wide": f"{W} samples: {pre} ({pre / fs:.2f} s) before R to {after} ({after / fs:.2f} s) after it, "
                         f"R at index {pre}; the median of the beats of the patch-on template's 10 s stretch that "
                         "match it, each aligned on it (data/template_pairs.templates_from_signal); kept with the "
                         "patch-on template and made again when the patch moves"}


def comparator_steps(fs: int = TARGET_FS) -> list:
    pre, W, lag, q = TC.sizes(fs)
    lim = f"{TC.CLIP:g}"
    return [
        {"step": "align", "how": f"t = template_wide[{pre - q}:{pre + q + 1}] (R +-{q} samples). For k = 0 to "
                                 f"{2 * lag}: s_k = beat[{pre - q} + k : {pre + q + 1} + k]. z(a) = (a - mean(a)) / "
                                 "(sqrt(sum((a - mean(a))^2)) + 1e-9). k* = the k with the largest "
                                 f"sum(z(s_k) * z(t)), the first if tied. aligned = beat[k* : k* + {W}]; the "
                                 f"shift is k* - {lag} samples"},
        {"step": "centre", "how": "a = aligned - median(aligned); c = template_wide - median(template_wide). "
                                  f"With {W} values the median is the {W // 2 + 1}st smallest"},
        {"step": "scale and clip", "how": f"s = max(max(c[{pre - q}:{pre + q + 1}]) - min(c[{pre - q}:{pre + q + 1}]),"
                                          f" 1e-3), the template's QRS peak to peak. Channel 0 = clip(a / s, -{lim}, "
                                          f"{lim}); channel 1 = clip(c / s, -{lim}, {lim})"}]


def wide_steps() -> list:
    return [
        {"step": "centre", "how": f"c = template_wide - median(template_wide); with {WB.W} values the median is "
                                  f"the {WB.W // 2 + 1}st smallest"},
        {"step": "scale and clip", "how": f"x = clip(c / max(max(c) - min(c), 1e-9), -{WB.CLIP:g}, {WB.CLIP:g}). "
                                          "Every value is then within -1 to 1, so the clip never acts; it is kept "
                                          "as in training"}]


def converter_versions() -> dict:
    out = {"python": platform.python_version()}
    for name in PACKAGES:
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            pass
    return out


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _num(v, nd: int):
    v = float(v)
    return round(v, nd) if math.isfinite(v) else None


def _exact(a) -> list:
    """Raw inputs exactly as stored (float16 or float32 values, exact in float64)."""
    return [float(v) for v in np.asarray(a, np.float64).reshape(-1)]


def _f32(a) -> list:
    """float32 values in 9 significant digits: they read back as the same float32."""
    return [float(f"{float(v):.9g}") for v in np.asarray(a, np.float32).reshape(-1)]


def _plain(v):
    """JSON-safe: numpy to Python, tuples to lists, NaN and infinity to null,
    a path to its file name (no local path in a public repository)."""
    if isinstance(v, dict):
        return {str(k): _plain(x) for k, x in v.items()}
    if isinstance(v, (list, tuple, np.ndarray)):
        return [_plain(x) for x in v]
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, (int, np.integer)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        return float(v) if math.isfinite(float(v)) else None
    if isinstance(v, Path):
        return v.name
    return v


def _pct(v) -> str:
    return "   -   " if v is None or not math.isfinite(v) else f"{100 * v:6.2f}%"


# ------------------------------------------------------------------ export
def export_model(kind: str, checkpoint: Path | None = None, cache: Path = CACHE_DIR, out: Path = Path("exports"),
                 max_diff: float = MAX_DIFF, convert_fn=None, score_fn=None, log=print) -> bool:
    """Convert, verify and write the three files for one model. True when the
    TFLite model agrees with PyTorch."""
    convert_fn, score_fn = convert_fn or convert, score_fn or score_tflite
    name, fs = NAMES[kind], TARGET_FS
    ck_path = Path(checkpoint) if checkpoint else CHECKPOINTS[kind]
    if not ck_path.exists():
        raise SystemExit(f"missing {ck_path}: train the model first, or give --checkpoint")
    if kind == "comparator":
        net, ck = TT.load_model(ck_path, "cpu")
        if int(ck.get("fs", fs)) != fs:
            raise SystemExit(f"{ck_path.name} was trained at {ck.get('fs')} Hz, the app runs at {fs} Hz")
        limits = (ck.get("info") or {}).get("size_limits")
        if limits is None:
            raise SystemExit(f"{ck_path.name} has no size limits (info.size_limits): the adopted run has them")
        limits = [float(v) for v in limits]
        d = comparator_val(cache, fs)
    else:
        net, ck = TW.load_model(ck_path, "cpu")
        limits, d = None, wide_val(cache)
    thr = float(ck["threshold"])
    model = Probability(net).eval()
    X = d["X"]
    shape = (1, *X.shape[1:])
    out.mkdir(parents=True, exist_ok=True)
    tfl = out / f"{name}.tflite"

    log(f"\nmodel       {kind}: {ck_path} (epoch {ck.get('epoch')}, width {ck.get('width')})")
    if kind == "comparator":
        log(f"decision    unlike = P(ventricular) > {thr:.4f}; size check {limits[0]:.3f} to {limits[1]:.2f} times "
            "the template")
        log(f"data        Icentia11k val: {len(np.unique(d['pid']))} patients, {len(X):,} beats")
    else:
        log(f"decision    wide = P(wide) > {thr:.4f}")
        log(f"data        PTB-XL fold 9: {int((d['source'] == 'ptbxl').sum()):,} templates; Chapman val: "
            f"{int((d['source'] == 'chapman').sum()):,}")
    t0 = time.time()
    convert_fn(model, shape, tfl)
    log(f"converted   {tfl}  ({tfl.stat().st_size / 1e3:.0f} kB, {time.time() - t0:.0f} s)")

    p_t, p_l = score_torch(model, X), score_fn(tfl, X)
    cmp = compare(p_t, p_l, thr, max_diff)
    log(f"\nverified on the validation split ({len(X):,} inputs)")
    log(f"  largest probability difference   {cmp['max_abs_diff']:.2e}  (mean {cmp['mean_abs_diff']:.2e})")
    log(f"  inputs crossing {thr:.4f} differently  {cmp['threshold_flips']}")

    common = {"model": name, "file": tfl.name, "exported": date.today().isoformat(), "sha256": sha256(tfl),
              "checkpoint": {"file": ck_path.name, "sha256": sha256(ck_path)}}
    if kind == "comparator":
        r_t, r_l = comparator_rates(p_t > thr, d), comparator_rates(p_l > thr, d)
        log("  called ventricular              PyTorch    TFLite        n")
        for g, label in GROUP_NAMES.items():
            log(f"    {label:<28}{_pct(r_t[g]['share'])}   {_pct(r_l[g]['share'])} {r_t[g]['n']:>8}")
        cases, worst = comparator_cases(d, p_l, thr, limits, fs)
        same = worst <= 1e-6
        log(f"  golden inputs made one beat at a time = the batch input: {'yes' if same else 'NO'} "
            f"(largest difference {worst:.1e})")
        ok = cmp["passed"] and same
        pre, W, lag, _ = TC.sizes(fs)
        info = ck.get("info") or {}
        meta = {**common,
                "what": "P(ventricular) for one beat, judged against the patient's own beat (the wide template)",
                "input": {"shape": list(shape), "dtype": "float32", "layout": "batch, channel, sample",
                          "sample_rate_hz": fs,
                          "channels": ["the beat, aligned on the template", "the patient's wide template"]},
                "raw_inputs": raw_inputs(fs),
                "preprocessing": comparator_steps(fs),
                "preprocessing_note": "Slices as in Python: start included, end excluded. Computed in float64 "
                                      "(models/template_comparator.pair_inputs), given to the model as float32. Each "
                                      "beat on its own; the golden file holds raw beats and templates with the "
                                      "input they give.",
                "output": {"name": "p_ventricular", "shape": [1], "range": [0, 1]},
                "decision": {"threshold": thr, "comparison": ">", "unlike": "P(ventricular) > threshold, strictly "
                             "above", "threshold_source": "the checkpoint, set on the tune patients before val "
                             "was seen"},
                "size_check": {"limits": limits, "ratio": f"(max - min of beat[{lag}:{lag + W}]) / max(max - min of "
                               "template_wide, 1e-9): the raw beat, not aligned, over the whole template",
                               "plausible": "limits[0] <= ratio <= limits[1]",
                               "source": "the checkpoint (info.size_limits): the 0.1% and 99.9% points of the size "
                                         "of the training patients' labelled beats"},
                "decision_layer": "on_template_beats(t, [(beat time in s, unlike, plausible), ...]) for the "
                                  "detector's beats in each beat window; the 30 s rule is in the decision layer "
                                  "(docs/alerts.md)",
                "training": {"epoch": ck.get("epoch"), "width": ck.get("width"), "fs": ck.get("fs"),
                             "tune_auroc": ck.get("tune_auroc"), "tune_called_at_threshold": ck.get("tune"),
                             **{k: info[k] for k in ("fit_patients", "tune_patients", "fit_beats", "tune_beats",
                                                     "seed", "limits", "target", "floor") if k in info},
                             "vtac_patients": len(info.get("vtac_patients") or [])},
                "verification": {"split": "val", "data": "Icentia11k val patients' template pairs "
                                                         "(template_pairs_val.npz)",
                                 "patients": len(np.unique(d["pid"])), "beats": len(X),
                                 **{k: v for k, v in cmp.items() if k != "passed"},
                                 "called_ventricular": {"pytorch": r_t, "tflite": r_l},
                                 "golden_input_matches_batch": same, "passed": ok},
                "converter": converter_versions()}
        golden = {"model": tfl.name, "output_order": ["p_ventricular"], "input_shape": list(shape),
                  "threshold": thr, "size_limits": limits, "sample_rate_hz": fs,
                  "note": f"beat: {W + 2 * lag} samples of the model-path signal in mV around a detected peak (the "
                          f"peak at index {pre + lag}); template_wide: the patient's wide template ({W} samples, R at "
                          f"index {pre}); both exactly as stored. input: what template_comparator.pair_inputs makes "
                          "of them in float64 (channel 0 the aligned beat, channel 1 the template), as float32. "
                          "shift: the alignment, in samples. expected: the TFLite output, P(ventricular); unlike = "
                          "expected > threshold. size_ratio and plausible: the size check "
                          f"({name}.json). A port matches shift, unlike and plausible exactly, and input and "
                          "expected to float32 rounding.",
                  "cases": cases}
    else:
        r_t, r_l = wide_rates(p_t > thr, d), wide_rates(p_l > thr, d)
        log("                                      PyTorch    TFLite        n")
        for k in r_t:
            log(f"  {WIDE_NAMES[k]:<36}{_pct(r_t[k]['share'])}   {_pct(r_l[k]['share'])} {r_t[k]['n']:>8}")
        cases = wide_cases(d, p_l, thr)
        ok = cmp["passed"]
        data = ["PTB-XL fold 9"] + (["Chapman val"] if (d["source"] == "chapman").any() else [])
        meta = {**common,
                "what": "P(wide) for the patient's own beat: global QRS 120 ms or more (complete BBB, paced)",
                "input": {"shape": list(shape), "dtype": "float32", "layout": "batch, channel, sample",
                          "sample_rate_hz": fs, "channels": ["the patient's wide template"]},
                "raw_inputs": {"template_wide": raw_inputs(fs)["template_wide"],
                               "note": "the same wide template the comparator takes"},
                "preprocessing": wide_steps(),
                "preprocessing_note": "Computed in float64 (models/wide_baseline.prep), given to the model as "
                                      "float32.",
                "output": {"name": "p_wide", "shape": [1], "range": [0, 1]},
                "decision": {"threshold": thr, "comparison": ">", "wide": "P(wide) > threshold, strictly above",
                             "threshold_source": "the checkpoint, set on tune (PTB-XL folds 1 to 8) before fold 9 "
                                                 "was seen"},
                "decision_layer": "set_baseline(wide=P(wide) > threshold, p_wide=P(wide)) once per patch-on "
                                  "template (a moved patch is a new patch-on)",
                "training": {"epoch": ck.get("epoch"), "width": ck.get("width"), "tune_auroc": ck.get("tune_auroc"),
                             "tune_loss": ck.get("tune_loss"), "tune_narrow_called_narrow": ck.get("tune_spec"),
                             **{f"{k}_templates": v for k, v in (ck.get("info") or {}).items()}},
                "verification": {"split": "val", "data": data,
                                 "templates": {"ptbxl_fold9": int((d["source"] == "ptbxl").sum()),
                                               "chapman_val": int((d["source"] == "chapman").sum())},
                                 **{k: v for k, v in cmp.items() if k != "passed"},
                                 "called": {"pytorch": r_t, "tflite": r_l}, "passed": ok},
                "converter": converter_versions()}
        golden = {"model": tfl.name, "output_order": ["p_wide"], "input_shape": list(shape), "threshold": thr,
                  "sample_rate_hz": fs,
                  "note": f"template_wide: the patient's wide template ({WB.W} samples, R at index "
                          f"{TC.sizes(fs)[0]}), exactly as stored. input: wide_baseline.prep of it in float64, as "
                          "float32. expected: the TFLite output, P(wide); wide = expected > threshold. label: PTB-XL's "
                          "global QRS (GE 12SL) wide at 120 ms or more, narrow under 110, between otherwise or not "
                          "measured; Chapman: normal ECG or other. A port matches wide exactly, and input and "
                          "expected to float32 rounding.",
                  "cases": cases}
    (out / f"{name}.json").write_text(json.dumps(_plain(meta), indent=2, allow_nan=False))
    (out / f"{name}_golden.json").write_text(json.dumps(_plain(golden), allow_nan=False))
    log(f"\nwrote {tfl.name}, {name}.json, {name}_golden.json ({len(golden['cases'])} cases) in {out}")
    log("PASSED: the TFLite model agrees with PyTorch" if ok else "FAILED: the TFLite model disagrees; do not ship it")
    return ok


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=("both", *NAMES), default="both")
    ap.add_argument("--checkpoint", type=Path, default=None,
                    help="with one --model: a checkpoint other than the adopted one")
    ap.add_argument("--out", type=Path, default=Path("exports"))
    ap.add_argument("--cache", type=Path, default=CACHE_DIR)
    ap.add_argument("--max-diff", type=float, default=MAX_DIFF)
    a = ap.parse_args(argv)
    if a.checkpoint is not None and a.model == "both":
        ap.error("--checkpoint needs one --model")
    kinds = list(NAMES) if a.model == "both" else [a.model]
    done = {k: export_model(k, a.checkpoint, a.cache, a.out, a.max_diff) for k in kinds}
    if len(done) > 1:
        print("\n" + "; ".join(f"{NAMES[k]} {'PASSED' if ok else 'FAILED'}" for k, ok in done.items()))
    return 0 if all(done.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
