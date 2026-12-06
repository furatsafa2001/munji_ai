"""The TFLite export of the template comparator and the wide-baseline model (synthetic, no downloads).

    python tests/test_export_template_models.py

  compare   the largest difference, and the inputs called differently
            strictly above the threshold, as the training scripts and the
            decision layer call them (a score on the threshold is not
            called); the sigmoid folded into the model
  export    end to end on synthetic validation data with a stand-in
            converter (the PyTorch model itself): the three files, PASSED,
            and the metadata (shape, the checkpoint's threshold, the strict
            comparison, the size limits, the preprocessing numbers, SHA-256,
            no local path, strict JSON); training templates are not used; a
            TFLite model that moves one score 1e-6 across the threshold FAILS
  golden    each case's raw beat and template give its stored input one beat
            at a time, and its shift, size check and decision are the model
            module's; the raw inputs are the stored rows exactly; every class
            and the edge cases are there; the same for the wide model
  missing   no data, no checkpoint, no size limits: says what is needed
  litert    with litert-torch installed: a real conversion of both models,
            their TFLite shapes, PASSED (skipped without it)
"""

from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from munji_ai.export import export_template_models as E  # noqa: E402
from munji_ai.models import template_comparator as TC  # noqa: E402
from munji_ai.models import wide_baseline as WB  # noqa: E402
from munji_ai.train import train_template_comparator as TT  # noqa: E402
from munji_ai.train import train_wide_baseline as TW  # noqa: E402

FS = 250
LIMITS = [0.2, 5.0]
FAILS = []
STORE = {}


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"  {'PASS' if ok else 'FAIL'}  {name}" + (f"  ({detail})" if detail and not ok else ""))
    if not ok:
        FAILS.append(name)


def quiet(*_a, **_k) -> None:
    pass


def sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def strict_json(path: Path) -> dict:
    def no_nan(s):
        raise ValueError(f"{s} is not JSON")
    return json.loads(Path(path).read_text(), parse_constant=no_nan)


# ------------------------------------------------------------------ stand-ins for the converter
def stand_in_convert(model, shape, path) -> None:
    """No converter: the file holds the weights (something to hash); scoring runs the PyTorch model."""
    torch.save(model.state_dict(), path)
    STORE[str(path)] = (copy.deepcopy(model).eval(), tuple(shape))


def stand_in_score(path, X) -> np.ndarray:
    model, shape = STORE[str(path)]
    if shape != (1, *X.shape[1:]):
        raise AssertionError(f"converted for {shape}, scored on {X.shape}")
    return E.score_torch(model, X)


def nudging_score(thr: float):
    """The stand-in, with the score nearest the threshold moved 1e-6 to its other side."""
    def score(path, X):
        p = stand_in_score(path, X).astype(np.float64)
        i = int(np.argmin(np.abs(p - thr)))
        p[i] += -1e-6 if p[i] > thr else 1e-6
        return p.astype(np.float32)
    return score


def gap_threshold(p: np.ndarray) -> float:
    """Mid-way across the widest gap between neighbouring scores of the middle
    half: no real conversion moves a score across it."""
    s = np.sort(np.asarray(p, np.float64))
    lo, hi = len(s) // 4, 3 * len(s) // 4
    k = lo + int(np.argmax(np.diff(s[lo:hi + 1])))
    return float((s[k] + s[k + 1]) / 2)


# ------------------------------------------------------------------ synthetic data and checkpoints
def own_beat(t: np.ndarray, a: float, w: float) -> np.ndarray:
    """A patient's normal beat at t (s, R at 0): a narrow QRS and a T wave."""
    return a * (np.exp(-0.5 * (t / w) ** 2) - 0.3 * np.exp(-0.5 * ((t - 2.5 * w) / w) ** 2)
                + 0.2 * np.exp(-0.5 * ((t - 0.26) / 0.045) ** 2))


def comparator_data(cache: Path) -> None:
    """template_pairs_val.npz with what the export reads, as data/template_pairs writes it."""
    rng = np.random.default_rng(3)
    pre, W, lag, _ = TC.sizes(FS)
    t = (np.arange(W + 2 * lag) - (pre + lag)) / FS          # the detected peak at 0
    beats, cls, pidx, bpm, tws = [], [], [], [], []
    for k in range(4):
        a, w = rng.uniform(0.6, 1.4), rng.uniform(0.008, 0.015)
        tws.append(own_beat(t[lag:lag + W], a, w))
        for j, c in enumerate(["N"] * 10 + ["S"] * 4 + ["V"] * 6):
            s = (-lag, lag)[j] if j < 2 else int(rng.integers(-4, 5))      # R this many samples off the peak
            tt = t - s / FS
            if c == "V":
                y = a * (1.6 * np.exp(-0.5 * (tt / 0.035) ** 2) - 0.6 * np.exp(-0.5 * ((tt - 0.3) / 0.06) ** 2))
            else:
                y = own_beat(tt, a * rng.uniform(0.9, 1.1), w * (1.2 if c == "S" else 1.0))
            beats.append(y + rng.normal(0, 0.01, len(t)))
            cls.append(c)
            pidx.append(k)
            bpm.append(120.0 if c == "N" and j % 2 else 70.0)
    beats[-1] = 60 * beats[-1]           # noise the gate let through: clipped, and not a heartbeat by size
    n = len(cls)
    np.savez(cache / "template_pairs_val.npz", beat=np.array(beats, np.float16), cls=np.array(cls),
             label=(np.array(cls) == "V").astype(np.int8), pidx=np.array(pidx, np.int32), bpm=np.array(bpm),
             shape=np.zeros(n), size=np.ones(n), patient=np.array([f"syn_{k:03d}" for k in range(4)]),
             tpl_wide=np.array(tws, np.float32))


def save_comparator(path: Path, thr: float, limits=LIMITS) -> None:
    """A random comparator, saved as train_template_comparator saves one."""
    torch.manual_seed(0)
    net = TC.TemplateComparator(8).eval()
    with torch.no_grad():
        net.head.weight.mul_(10.0)                     # spread the scores
    info = {"fit_patients": 10, "tune_patients": 3, "seed": 0, "vtac_patients": []}
    if limits is not None:
        info["size_limits"] = list(limits)
    TT.save(path, net, {"threshold": thr, "epoch": 3, "tune": {"N": 0.01, "N_fast": 0.02, "S": 0.05, "V": 0.8},
                        "tune_auroc": 0.9}, 8, FS, info)


def comparator_scores(path: Path, X: np.ndarray) -> np.ndarray:
    net, _ = TT.load_model(path)
    return E.score_torch(E.Probability(net).eval(), X)


def wide_data(cache: Path) -> None:
    rng = np.random.default_rng(4)
    t = (np.arange(WB.W) - 75) / FS

    def tpl(qrs_ms):
        s = qrs_ms / 1000.0 / 5.0
        return (rng.uniform(0.5, 2.0) * (np.exp(-0.5 * (t / s) ** 2) + 0.25 * np.exp(-0.5 * ((t - 0.28) / 0.05) ** 2))
                + rng.normal(0, 0.01, len(t)))
    qrs = np.array([140.0, 150.0, 90.0, 95.0, 100.0, 115.0, np.nan] * 4 + [130.0, 85.0] * 5)
    n, n_val = len(qrs), 28
    X = np.array([tpl(q if np.isfinite(q) else 100.0) for q in qrs], np.float32)
    np.savez(cache / "wide_templates_ptbxl.npz", X=X, patient=np.array([f"ptbxl:{i}" for i in range(n)]),
             split=np.array(["val"] * n_val + ["train"] * (n - n_val)), method=np.array(["app"] * n), qrs=qrs,
             fold=np.array([9] * n_val + [3] * (n - n_val)))
    normal = np.array([True, False] * 4)
    np.savez(cache / "wide_templates_chapman.npz", X=np.array([tpl(90.0 if m else 140.0) for m in normal], np.float32),
             patient=np.array([f"chapman:JS{i:05d}" for i in range(8)]), split=np.array(["val"] * 8),
             method=np.array(["app"] * 8), record=np.array([f"JS{i:05d}" for i in range(8)]), normal=normal)


def save_wide(path: Path, thr: float) -> None:
    torch.manual_seed(1)
    net = WB.WideBaseline(4).eval()
    with torch.no_grad():
        net.head.weight.mul_(20.0)
    TW.save(path, net, {"epoch": 2, "threshold": thr, "tune_auroc": 0.9, "tune_loss": 0.3, "tune_spec": 0.95}, 4,
            {"fit": 30, "tune": 8})


def wide_scores(path: Path, X: np.ndarray) -> np.ndarray:
    net, _ = TW.load_model(path, "cpu")
    return E.score_torch(E.Probability(net).eval(), X)


# ------------------------------------------------------------------ tests
def test_compare() -> None:
    print("compare")
    p = np.array([0.2, 0.5, 0.9], np.float32)
    r = E.compare(p, p, 0.5)
    check("the same scores: no difference, no flip, passed", r["max_abs_diff"] == 0 and r["threshold_flips"] == 0
          and r["passed"])
    r = E.compare(np.array([0.5]), np.array([0.5 + 1e-6]), 0.5)
    check("on the threshold is not called, 1e-6 over it is: a flip, and a fail", r["threshold_flips"] == 1
          and not r["passed"])
    r = E.compare(np.array([0.5]), np.array([0.5 - 1e-7]), 0.5)
    check("strictly above: on the threshold and just under it are both not called", r["threshold_flips"] == 0
          and r["passed"])
    r = E.compare(np.array([0.1]), np.array([0.1 + 2e-4]), 0.5)
    check("a difference over 1e-4 fails without a flip", r["threshold_flips"] == 0 and not r["passed"])
    check("nothing compared is not a pass", not E.compare(np.zeros(0), np.zeros(0), 0.5)["passed"])
    net = TC.TemplateComparator(8).eval()
    x = torch.randn(3, 2, 201)
    with torch.no_grad():
        check("the sigmoid is folded in: P = sigmoid(logit)", torch.allclose(E.Probability(net)(x),
                                                                             torch.sigmoid(net(x))))


def test_comparator(tmp: Path) -> tuple:
    print("export and golden: template comparator (stand-in converter)")
    cache, out = tmp / "cache_c", tmp / "out"
    cache.mkdir()
    comparator_data(cache)
    d = E.comparator_val(cache)
    ck = tmp / "ck_c" / "template_comparator.pt"
    save_comparator(ck, 0.5)
    thr = gap_threshold(comparator_scores(ck, d["X"]))
    save_comparator(ck, thr)
    ok = E.export_model("comparator", ck, cache, out, convert_fn=stand_in_convert, score_fn=stand_in_score, log=quiet)
    names = ("template_comparator.tflite", "template_comparator.json", "template_comparator_golden.json")
    check("writes the three files and passes", ok and all((out / n).exists() for n in names))
    text = (out / names[1]).read_text()
    meta = strict_json(out / names[1])
    check("input [1, 2, 201] float32 (beat, template), output P(ventricular)", meta["input"]["shape"] == [1, 2, 201]
          and meta["input"]["dtype"] == "float32" and meta["output"]["name"] == "p_ventricular")
    check("the checkpoint's threshold, called strictly above", meta["decision"]["threshold"] == thr
          and meta["decision"]["comparison"] == ">")
    check("the checkpoint's size limits", meta["size_check"]["limits"] == LIMITS)
    words = json.dumps(meta["preprocessing"]) + meta["size_check"]["ratio"] + json.dumps(meta["raw_inputs"])
    want = ("template_wide[50:101]", "k = 0 to 20", "beat[50 + k : 101 + k]", "beat[k* : k* + 201]",
            "the first if tied", "k* - 10", "101st smallest", "1e-3", "-8, 8", "221 samples", "index 85",
            "R at index 75", "beat[10:211]")
    check("the preprocessing numbers (QRS part 50:101, 21 shifts, beat 221 with the peak at 85, clip 8, size over "
          "beat[10:211])", all(s in words for s in want), str([s for s in want if s not in words]))
    check("SHA-256 of the file written, and of the checkpoint", meta["sha256"] == sha(out / names[0])
          and meta["checkpoint"]["sha256"] == sha(ck))
    check("no local path in the metadata (the repository is public)", str(tmp) not in text
          and all(s not in text for s in ("/home/", "/Users/", "C:\\")))
    v = meta["verification"]
    check("verified on every val beat: no flip, golden inputs as the batch's, passed", v["beats"] == len(d["X"])
          and v["threshold_flips"] == 0 and v["golden_input_matches_batch"] and v["passed"])
    check("converter versions recorded", "python" in meta["converter"] and "torch" in meta["converter"])

    golden = strict_json(out / names[2])
    cases = golden["cases"]
    with np.load(cache / "template_pairs_val.npz") as z:
        rows = {tuple(r) for r in z["beat"].astype(np.float64)}
        tpls = {tuple(r) for r in z["tpl_wide"].astype(np.float64)}
    check("raw beats and templates are the stored rows exactly", all(tuple(c["beat"]) in rows for c in cases)
          and all(tuple(c["template_wide"]) in tpls for c in cases))
    b = [np.array(c["beat"]) for c in cases]
    tw = [np.array(c["template_wide"]) for c in cases]
    x = np.array([c["input"] for c in cases], np.float32)
    check("the input, one beat at a time, is pair_inputs' (float32)",
          all(np.allclose(TC.pair_inputs(bi[None], ti, FS)[0], xi, atol=1e-6) for bi, ti, xi in zip(b, tw, x)))
    check("the shift is align's", all(int(TC.align(bi[None], ti, FS)[1][0]) == c["shift"]
                                      for bi, ti, c in zip(b, tw, cases)))
    check("size ratio and plausible as the model module computes them",
          all(abs(float(TC.size_ratio(bi, ti, FS)[0]) - c["size_ratio"]) < 1e-12
              and c["plausible"] == bool(TC.plausible(c["size_ratio"], LIMITS)) for bi, ti, c in zip(b, tw, cases)))
    p = comparator_scores(ck, x)
    check("expected is the model's P on the stored input; unlike = expected > threshold",
          np.allclose(p, [c["expected"][0] for c in cases], atol=1e-6)
          and all(c["unlike"] == (c["expected"][0] > golden["threshold"]) for c in cases))
    whys = [c["why"] for c in cases]
    edges = ("alignment at the start", "alignment at the end", "input clipped", "the size check rejects",
             "score nearest the threshold")
    check("every class, fast normal beats, and the edge cases", {"N", "S", "V"} <= {c["label"] for c in cases}
          and any(w.startswith("normal beat at 100 bpm or more") for w in whys)
          and all(any(e in w for w in whys) for e in edges),
          str(whys))
    check("both decisions are in the golden file", {c["unlike"] for c in cases} == {True, False})

    ck_edge = tmp / "ck_c" / "edge.pt"
    p_all = comparator_scores(ck, d["X"])
    save_comparator(ck_edge, float(np.sort(p_all)[len(p_all) // 2]) - 5e-7)
    thr_edge = float(torch.load(ck_edge, weights_only=False)["threshold"])
    bad = tmp / "bad"
    ok2 = E.export_model("comparator", ck_edge, cache, bad, convert_fn=stand_in_convert,
                         score_fn=nudging_score(thr_edge), log=quiet)
    v2 = strict_json(bad / names[1])["verification"]
    check("one score moved 1e-6 across the threshold: FAILED on the flip alone", not ok2
          and v2["threshold_flips"] == 1 and v2["max_abs_diff"] < 1e-4 and not v2["passed"])

    said = {}
    for name, args in (("no val pairs", ("comparator", ck, tmp / "none", out)),
                       ("no checkpoint", ("comparator", tmp / "none.pt", cache, out))):
        try:
            E.export_model(*args, convert_fn=stand_in_convert, score_fn=stand_in_score, log=quiet)
            said[name] = ""
        except SystemExit as e:
            said[name] = str(e)
    no_lim = tmp / "ck_c" / "no_limits.pt"
    save_comparator(no_lim, thr, limits=None)
    try:
        E.export_model("comparator", no_lim, cache, out, convert_fn=stand_in_convert, score_fn=stand_in_score,
                       log=quiet)
        said["no size limits"] = ""
    except SystemExit as e:
        said["no size limits"] = str(e)
    check("missing: says how to build the pairs, that the checkpoint is missing, that the size limits are",
          "template_pairs" in said["no val pairs"] and "none.pt" in said["no checkpoint"]
          and "size limits" in said["no size limits"], str(said))
    try:
        code = E.main(["--checkpoint", str(ck)])
    except SystemExit as e:
        code = e.code
    check("--checkpoint needs one --model", code == 2)
    return cache, ck


def test_wide(tmp: Path) -> tuple:
    print("export and golden: wide baseline (stand-in converter)")
    cache, out = tmp / "cache_w", tmp / "out"
    cache.mkdir()
    wide_data(cache)
    d = E.wide_val(cache)
    check("val only: PTB-XL fold 9 and Chapman val, no training template", int((d["source"] == "ptbxl").sum()) == 28
          and int((d["source"] == "chapman").sum()) == 8)
    ck = tmp / "ck_w" / "wide_baseline.pt"
    save_wide(ck, 0.5)
    thr = gap_threshold(wide_scores(ck, d["X"]))
    save_wide(ck, thr)
    ok = E.export_model("wide", ck, cache, out, convert_fn=stand_in_convert, score_fn=stand_in_score, log=quiet)
    names = ("wide_baseline.tflite", "wide_baseline.json", "wide_baseline_golden.json")
    check("writes the three files and passes", ok and all((out / n).exists() for n in names))
    text = (out / names[1]).read_text()
    meta = strict_json(out / names[1])
    check("input [1, 1, 201] float32, output P(wide), strictly above the checkpoint's threshold",
          meta["input"]["shape"] == [1, 1, 201] and meta["output"]["name"] == "p_wide"
          and meta["decision"]["threshold"] == thr and meta["decision"]["comparison"] == ">")
    words = json.dumps(meta["preprocessing"]) + json.dumps(meta["raw_inputs"]) + meta["decision_layer"]
    want = ("101st smallest", "1e-9", "-4, 4", "never acts", "R at index 75", "set_baseline")
    check("the preprocessing numbers and the decision layer call", all(s in words for s in want),
          str([s for s in want if s not in words]))
    v = meta["verification"]
    check("verified on fold 9 and Chapman val: no flip, passed", v["templates"] == {"ptbxl_fold9": 28, "chapman_val": 8}
          and v["threshold_flips"] == 0 and v["passed"] and "chapman_normal_called_narrow" in v["called"]["tflite"])
    check("SHA-256, no local path", meta["sha256"] == sha(out / names[0]) and str(tmp) not in text)
    golden = strict_json(out / names[2])
    cases = golden["cases"]
    stored = set()
    for f in ("wide_templates_ptbxl.npz", "wide_templates_chapman.npz"):
        with np.load(cache / f) as z:
            stored |= {tuple(r) for r in z["X"].astype(np.float64)}
    check("raw templates are the stored rows exactly", all(tuple(c["template_wide"]) in stored for c in cases))
    check("the input is prep's, one template at a time",
          all(np.allclose(WB.prep(np.array(c["template_wide"]))[0], np.array(c["input"]), atol=1e-6) for c in cases))
    p = wide_scores(ck, np.array([c["input"] for c in cases], np.float32))
    check("expected is the model's P; wide = expected > threshold",
          np.allclose(p, [c["expected"][0] for c in cases], atol=1e-6)
          and all(c["wide"] == (c["expected"][0] > golden["threshold"]) for c in cases))
    check("wide, narrow, between and Chapman cases, and the one nearest the threshold",
          {"wide", "narrow", "between", "normal"} <= {c["label"] for c in cases}
          and {"PTB-XL fold 9", "Chapman val"} == {c["source"] for c in cases}
          and any("score nearest the threshold" in c["why"] for c in cases),
          str([(c["label"], c["source"], c["why"]) for c in cases]))
    try:
        E.export_model("wide", ck, tmp / "none", out, convert_fn=stand_in_convert, score_fn=stand_in_score,
                       log=quiet)
        said = ""
    except SystemExit as e:
        said = str(e)
    check("no templates: says how to build them", "wide_templates" in said, said)
    return cache, ck


def test_litert(tmp: Path, comp: tuple, wide: tuple) -> None:
    print("litert: a real conversion")
    if importlib.util.find_spec("litert_torch") is None and importlib.util.find_spec("ai_edge_torch") is None:
        print("  SKIP  a real conversion (litert-torch is not installed here; it has no Windows wheels)")
        return
    out = tmp / "real"
    ok_c = E.export_model("comparator", comp[1], comp[0], out, log=quiet)
    ok_w = E.export_model("wide", wide[1], wide[0], out, log=quiet)
    check("both convert, and agree with PyTorch within 1e-4 with no flip (PASSED)", ok_c and ok_w)
    try:
        from ai_edge_litert.interpreter import Interpreter
    except ImportError:
        import tensorflow as tf
        Interpreter = tf.lite.Interpreter
    shapes = []
    for name in ("template_comparator", "wide_baseline"):
        it = Interpreter(model_path=str(out / f"{name}.tflite"))
        shapes.append((list(it.get_input_details()[0]["shape"]), list(it.get_output_details()[0]["shape"])))
    check("TFLite shapes [1, 2, 201] -> [1] and [1, 1, 201] -> [1]",
          shapes == [([1, 2, 201], [1]), ([1, 1, 201], [1])], str(shapes))
    g = strict_json(out / "template_comparator_golden.json")
    it = Interpreter(model_path=str(out / "template_comparator.tflite"))
    it.allocate_tensors()
    i, o = it.get_input_details()[0], it.get_output_details()[0]
    got = []
    for c in g["cases"]:
        it.set_tensor(i["index"], np.array(c["input"], np.float32)[None])
        it.invoke()
        got.append(float(it.get_tensor(o["index"]).reshape(-1)[0]))
    check("the golden file's inputs give its expected outputs from the TFLite file",
          np.allclose(got, [c["expected"][0] for c in g["cases"]], atol=1e-6))


def main() -> int:
    test_compare()
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        comp = test_comparator(tmp)
        wide = test_wide(tmp)
        test_litert(tmp, comp, wide)
    print("\nALL CHECKS PASSED" if not FAILS else f"\nSOME CHECKS FAILED: {FAILS}")
    return 0 if not FAILS else 1


if __name__ == "__main__":
    raise SystemExit(main())
