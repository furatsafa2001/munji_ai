"""The template comparator (Model 5) on synthetic data: input, model, training, bar A and bar B.

No Icentia, VFDB or VTaC here: synthetic patients, each with its own normal
beat (some of them wide, as in BBB), fast normal beats, supraventricular beats
and wide ventricular beats of other shapes. Checks:
  input     the window sizes match data/template_pairs; the alignment finds a
            known shift; the scaling keeps a beat's size relative to the
            template and drops the patient's gain
  model     its size, its output, augmentation leaves the input alone, and
            changes made to beat and template together keep a normal beat
            close to its template
  scoring   the threshold keeps each group at or under its limit; AUROC;
            the tune split is by patient, fixed, and has ventricular patients
  bar C     the alert rule as the app runs it: holds after 30 s at 80%
            unlike over 100 bpm, broken by the gate, one alert per event; a
            synthetic record's VT alerts, its sinus tachycardia does not
  timing    a beat alone between normal beats is judged by the beat model,
            any other by shape; neighbours, windows and labels found as the
            evaluation reads them (experiments/comparator_timing.py)
  tune      the diagnostic names the group that sets the threshold and the
            patients whose supraventricular beats score high, and saves them
  vtac      VTaC pairs: real-VT beats from the training patients' confirmed
            alarms only, normal beats from their baseline, none from val
  training  end to end on synthetic pairs (with the VTaC pairs): trains,
            saves, remembers the VTaC patients it saw, bar A runs and passes
            on this easy data; --eval-only gives the same verdict
  bar B     runs are found as defined (10+ beats, every RR under 0.6 s,
            median 150 or less, inside the marked span); a synthetic record
            with a slow VT run of a new shape is called ventricular by the
            trained model; VTaC patients the model trained on are skipped

    python tests/test_template_comparator.py
"""

import importlib.util
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

from munji_ai.data import template_pairs as TP  # noqa: E402
from munji_ai.data import vtac_pairs as VP  # noqa: E402
import comparator_timing as CT  # noqa: E402
import comparator_alert as CA  # noqa: E402
from munji_ai.models import template_comparator as M  # noqa: E402
from munji_ai.rules import beat_match as bm  # noqa: E402
from munji_ai.train import train_template_comparator as T  # noqa: E402

spec = importlib.util.spec_from_file_location("template_comparator_vt", ROOT / "experiments" / "template_comparator_vt.py")
B = importlib.util.module_from_spec(spec)
spec.loader.exec_module(B)

FS = 250
ok = True


def check(name, cond, detail=""):
    global ok
    ok = ok and bool(cond)
    print(f"  {'PASS' if cond else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))


def g(t, c, w, a):
    return a * np.exp(-0.5 * ((t - c) / w) ** 2)


def wave(t, kind, p, rng, fast=False):
    """One beat at t=0 (R). p: the patient's own beat."""
    if kind == "V":
        w = rng.uniform(0.026, 0.045)
        s = rng.choice([-1.0, 1.0])
        a = rng.uniform(1.0, 2.0)
        return (s * g(t, rng.uniform(-0.01, 0.01), w, a) - s * g(t, 0.06, w * 1.1, 0.5 * a)
                - s * g(t, 0.32, 0.06, 0.35 * a))
    amp = p["a"] * rng.uniform(0.9, 1.1)
    w = p["w"] * rng.uniform(0.95, 1.05) * (1.3 if kind == "S" and rng.random() < 0.15 else 1.0)
    tt = 0.22 if fast else 0.26
    y = p["sign"] * (g(t, 0.0, w, amp) - g(t, 0.025 + w, w, p["s"] * amp))
    y += g(t, tt, 0.045, p["T"] * amp * (0.8 if fast else 1.0))
    pw = (-0.06 if kind == "S" else 0.1) * amp
    y += g(t, -0.16 if kind != "S" else -0.12, 0.022, pw)
    return y


def patient(rng, wide_normal=False):
    return {"a": rng.uniform(0.6, 1.4), "w": rng.uniform(0.026, 0.034) if wide_normal else rng.uniform(0.008, 0.015),
            "s": rng.uniform(0.0, 0.4), "T": rng.choice([0.3, 0.2, -0.15]), "sign": rng.choice([1.0, 1.0, -1.0])}


def make_split(path: Path, n_pat: int, n_v: int, seed: int) -> None:
    rng = np.random.default_rng(seed)
    wpre, W, lag = TP.wide_sizes(FS)
    pre, L, blag = bm.sizes(FS)
    tb = (np.arange(W + 2 * lag) - (wpre + lag)) / FS
    rows = {k: [] for k in ("beat", "cls", "pidx", "bpm", "shape", "size")}
    pats, tpls, tws = [], [], []
    for k in range(n_pat):
        p = patient(rng, wide_normal=(k % 6 == 5))
        norm = np.stack([wave(tb, "N", p, rng) for _ in range(30)])
        tw = np.median(norm, axis=0)[lag:lag + W]
        tpl = bm.Template(tw[wpre - pre:wpre - pre + L].copy(), FS, 0.0, 10.0)
        kinds = ["N"] * 60 + ["Nf"] * 60 + ["S"] * 30 + (["V"] * 40 if k < n_v else [])
        for kind in kinds:
            jit = rng.integers(-2, 3) / FS
            fast = kind == "Nf"
            x = wave(tb - jit, "N" if fast else kind, p, rng, fast=fast) + rng.normal(0, 0.015, len(tb))
            rows["beat"].append(x)
            rows["cls"].append("N" if fast else kind)
            rows["pidx"].append(k)
            rows["bpm"].append(rng.uniform(100, 140) if fast else rng.uniform(55, 90))
            ext = x[wpre + lag - pre - blag: wpre + lag - pre + L + blag]
            sh, sz = bm.match(ext[None], tpl, FS)
            rows["shape"].append(sh[0])
            rows["size"].append(sz[0])
        pats.append(f"syn{seed}_{k:03d}")
        tpls.append(tpl.waveform)
        tws.append(tw)
    n = len(rows["cls"])
    np.savez(path, beat=np.array(rows["beat"], np.float16), cls=np.array(rows["cls"]),
             label=(np.array(rows["cls"]) == "V").astype(np.int8), pidx=np.array(rows["pidx"], np.int32),
             record=np.array(["r"] * n), peak=np.zeros(n, np.int64), label_offset=np.zeros(n, np.int64),
             bpm=np.array(rows["bpm"]), rr_prev=np.ones(n), rr_next=np.ones(n), hours=np.ones(n),
             shape=np.array(rows["shape"]), size=np.array(rows["size"]), patient=np.array(pats),
             dataset=np.array(["synthetic"] * n_pat), tpl=np.array(tpls, np.float32),
             tpl_wide=np.array(tws, np.float32), tpl_start=np.zeros(n_pat), tpl_end=np.full(n_pat, 10.0))


def test_input():
    print("input")
    check("window sizes match data/template_pairs and beat_match", M.sizes(FS)[:3] == TP.wide_sizes(FS)
          and M.LAG_SEC == bm.LAG_SEC and (M.WIDE_PRE_SEC, M.WIDE_POST_SEC) == (TP.WIDE_PRE_SEC, TP.WIDE_POST_SEC))
    wpre, W, lag, q = M.sizes(FS)
    t = (np.arange(W + 2 * lag) - (wpre + lag)) / FS
    rng = np.random.default_rng(0)
    p = patient(rng)
    tw = wave(t, "N", p, rng)[lag:lag + W]
    for s in (-6, 0, 4):
        _, k = M.align(wave(t - s / FS, "N", p, np.random.default_rng(0))[None], tw, FS)
        check(f"alignment finds a shift of {s} samples", int(k[0]) == s, str(k))
    b = wave(t, "N", p, np.random.default_rng(1))
    x1 = M.pair_inputs(b[None], tw, FS)
    x3 = M.pair_inputs(3 * b[None], 3 * tw, FS)
    x2 = M.pair_inputs(2 * b[None], tw, FS)
    check("the patient's gain drops out (beat and template x3: same input)", np.allclose(x1, x3, atol=1e-5))
    check("a beat twice the template's size stays twice its size", np.allclose(x2[0, 0], 2 * x1[0, 0], atol=1e-4)
          and np.allclose(x2[0, 1], x1[0, 1]))
    check("several templates, one per beat", M.pair_inputs(np.stack([b, b]), np.stack([tw, 2 * tw]), FS).shape == (2, 2, W))


def test_size():
    print("size check")
    _, W, lag, _ = M.sizes(FS)
    tpl = np.sin(np.linspace(0, 6, W))
    beats = np.stack([np.r_[np.zeros(lag), k * tpl, np.zeros(lag)] for k in (1.0, 3.0, 100.0, 0.01)])
    r = M.size_ratio(beats, tpl, FS)
    check("size against the template's", np.allclose(r, [1.0, 3.0, 100.0, 0.01], rtol=1e-6), str(r))
    lim = M.size_limits(np.r_[np.linspace(0.3, 4.0, 10000), 1e4, 1e-5])
    check("limits at the 0.1% and 99.9% points of real beats", 0.29 < lim[0] < 0.31 and 3.99 < lim[1] < 4.01,
          str(lim))
    check("noise 100 times the template is not a beat; a 3x VT beat is", list(M.plausible(r, (0.2, 5.0)))
          == [True, True, False, False] and M.plausible(r, None).all())


def test_model():
    print("model")
    m = M.TemplateComparator()
    n = M.n_params(m)
    check("under 100k parameters (four models share one phone)", n < 100_000, f"{n}")
    x = torch.randn(5, 2, M.sizes(FS)[1])
    check("one logit per beat", tuple(m(x).shape) == (5,))
    x0 = x.clone()
    a = M.augment(x, torch.Generator().manual_seed(0))
    check("augmentation keeps the shape and leaves its input alone", a.shape == x.shape and torch.equal(x, x0))
    wpre, W, lag, q = M.sizes(FS)
    t = (np.arange(W + 2 * lag) - (wpre + lag)) / FS
    rng = np.random.default_rng(5)
    p = patient(rng)
    tw = wave(t, "N", p, rng)[lag:lag + W]
    same = torch.from_numpy(M.pair_inputs(np.stack([wave(t, "N", p, rng) for _ in range(200)]), tw, FS))
    vent = torch.from_numpy(M.pair_inputs(np.stack([wave(t, "V", p, rng) for _ in range(200)]), tw, FS))
    da = [(lambda z: (z[:, 0] - z[:, 1]).abs().mean().item())(M.augment(v, torch.Generator().manual_seed(1)))
          for v in (same, vent)]
    check("joint changes keep a normal beat close to its template and a ventricular one far from it",
          da[1] > 3 * da[0], f"mean |beat - template|: normal {da[0]:.3f}, ventricular {da[1]:.3f}")


def test_scoring():
    print("scoring")
    rng = np.random.default_rng(3)
    cls = np.array(["N"] * 1000 + ["S"] * 200 + ["V"] * 100)
    bpm = np.r_[np.full(500, 70.0), np.full(500, 120.0), np.full(300, 80.0)]
    p = np.r_[rng.uniform(0, 0.6, 1000), rng.uniform(0, 0.8, 200), rng.uniform(0.5, 1, 100)]
    thr = T.bar_threshold(p, cls, bpm, T.LIMITS)
    r = T.rates(p > thr, cls, bpm)
    check("at the threshold every group is at or under its limit",
          r["N"][0] <= 0.01 and r["N_fast"][0] <= 0.02 and r["S"][0] <= 0.05, str({k: round(v[0], 4) for k, v in r.items()}))
    check("and the threshold is the lowest such", any((p > np.nextafter(thr, -1))[m].mean() > lim for m, lim in
          ((cls == "N", 0.01), ((cls == "N") & (bpm >= 100), 0.02), (cls == "S", 0.05))))
    r2 = T.rates(p > T.bar_threshold(p, cls, bpm), cls, bpm)
    check("the training threshold is set at bar A's limits themselves (no margin of ours)",
          T.TARGET == T.LIMITS and r2["N"][0] <= 0.01 and r2["N_fast"][0] <= 0.02 and r2["S"][0] <= 0.05)
    y = np.r_[np.zeros(50), np.ones(50)]
    check("AUROC: 1 when perfect, 0 when reversed, 0.5 when tied",
          T.auroc(y, np.r_[np.zeros(50), np.ones(50)]) == 1.0 and T.auroc(y, np.r_[np.ones(50), np.zeros(50)]) == 0.0
          and T.auroc(y, np.full(100, 0.3)) == 0.5)
    pid = np.repeat([f"p{i}" for i in range(20)], 10)
    yv = np.isin(pid, [f"p{i}" for i in range(10)]).astype(float)
    tune = T.split_patients(pid, yv)
    tp = set(pid[tune])
    check("tune split: whole patients, 20% of each kind, the same every time",
          not (tp & set(pid[~tune])) and len(tp) == 4 and len(tp & {f"p{i}" for i in range(10)}) == 2
          and np.array_equal(tune, T.split_patients(pid, yv)))


def vtac_signal(p, rng, vt: bool, vshape) -> np.ndarray:
    """40 s at 250 Hz: the patient's beats at 75 bpm; with vt, a run of a wide
    beat at 130 bpm from 12 s to 24 s (the alarm at 20 s)."""
    n = 40 * FS
    tt = np.arange(n) / FS
    x = np.zeros(n)
    times = list(np.arange(0.6, 12.0, 0.8)) + (list(12.0 + np.arange(0, 12, 60 / 130)) + list(np.arange(24.6, 39.5, 0.8))
                                              if vt else list(np.arange(12.4, 39.5, 0.8)))
    vw = wave(np.arange(-0.4, 0.7, 1 / FS), "V", p, vshape) if vt else None
    for c in times:
        lo, hi = int((c - 0.4) * FS), min(n, int((c + 0.7) * FS))
        seg = tt[lo:hi] - c
        x[lo:hi] += vw[:len(seg)] if vt and 12.0 <= c < 24.0 else wave(seg, "N", p, rng)
    return (x + rng.normal(0, 0.01, n)).astype(np.float32)


def make_vtac(cache: Path) -> dict:
    """A tiny VTaC cache: 6 patients, 4 in VTaC's train split and 2 in val,
    one confirmed alarm each and one false alarm for the first."""
    rng = np.random.default_rng(11)
    W, B = {k: [] for k in ("X", "record", "event", "decision", "split", "lead")}, \
        {k: [] for k in ("X", "record", "event", "decision", "split", "lead")}
    for k in range(6):
        p = patient(rng)
        rec, split = f"v{k:03d}", ("train" if k < 4 else "val")
        for ev, true in ((f"e{k}a", True),) + (((f"e{k}b", False),) if k == 0 else ()):
            W["X"].append(vtac_signal(p, rng, true, np.random.default_rng(100 + k)))
            for key, val in (("record", rec), ("event", ev), ("decision", true), ("split", split), ("lead", "V")):
                W[key].append(val)
        B["X"].append(vtac_signal(p, rng, False, None))
        for key, val in (("record", rec), ("event", f"e{k}a"), ("decision", True), ("split", split), ("lead", "V")):
            B[key].append(val)
    for name, d in (("vtac_windows.npz", W), ("vtac_baseline.npz", B)):
        np.savez(cache / name, X=np.stack(d["X"]), record=np.array(d["record"]), event=np.array(d["event"]),
                 decision=np.array(d["decision"]), split=np.array(d["split"]), lead=np.array(d["lead"]))
    return {"train": [f"v{k:03d}" for k in range(4)], "val": ["v004", "v005"]}


def test_vtac(tmp: Path):
    print("vtac pairs")
    pats = make_vtac(tmp)
    code = VP.main(["--cache", str(tmp)])
    d = dict(np.load(tmp / "vtac_pairs_train.npz"))
    names = {str(q).split(":", 1)[1] for q in d["patient"]}
    nv, nn = int((d["cls"] == "V").sum()), int((d["cls"] == "N").sum())
    check("built: VT beats from the confirmed alarms, normal beats from the baseline",
          code == 0 and nv >= 4 * 10 and nn > 0, f"V {nv}, N {nn}")
    check("only VTaC training patients; val patients left for bar B", names == set(pats["train"]), str(sorted(names)))
    check("in the template pairs' format", d["beat"].shape[1] == sum(TP.wide_sizes(FS)[1:3]) + TP.wide_sizes(FS)[2]
          and d["tpl_wide"].shape[1] == TP.wide_sizes(FS)[1] and set(d["cls"]) <= {"N", "V"})
    return pats


def test_tune_report(tmp: Path):
    print("tune diagnostic")
    rng = np.random.default_rng(3)
    n = 400
    cls = np.array(["N"] * 200 + ["S"] * 100 + ["V"] * 100)
    pid = np.array([f"icentia11k:p{k % 10:05d}" for k in range(300)] + [f"icentia11k:p{k % 10:05d}" for k in range(100)])
    pid[200:220] = "icentia11k:p00099"                       # one patient's S beats look ventricular
    p = np.r_[rng.uniform(0, 0.3, 200), rng.uniform(0.95, 1.0, 20), rng.uniform(0, 0.3, 80), rng.uniform(0.6, 1.0, 100)]
    d = {"X": rng.normal(0, 1, (n, 2, TP.wide_sizes(FS)[1])).astype(np.float32), "cls": cls,
         "bpm": np.full(n, 80.0), "pid": pid}
    lines = T.tune_report(p, d, tmp / "diag")
    text = "\n".join(lines)
    check("names the group that sets the threshold (S here)", "from S alone" in text and
          [ln for ln in lines if "sets the threshold" in ln][0].strip().startswith("threshold from S"), text)
    check("lists the patient whose S beats score high", "p00099 20 of 20" in text, text)
    check("saves those beats for a look", (tmp / "diag" / "tune_s_high.npz").exists()
          and len(np.load(tmp / "diag" / "tune_s_high.npz")["score"]) == 20)


def test_timing():
    print("timing for lone beats")
    thr = 0.77
    score = np.array([0.95, 0.95, 0.95, 0.10, 0.95, 0.95])
    prev = np.array([0.10, 0.10, 0.90, 0.10, np.nan, 0.10])
    nxt = np.array([0.20, 0.20, 0.90, 0.10, 0.10, 0.90])
    lab = np.array(["PAC", "PVC", "N", "PVC", "N", "N"])
    v, alone = CT.combined_call(score, prev, nxt, lab, thr)
    check("a wide beat alone between normal beats: the beat model decides (PAC -> not, PVC -> ventricular)",
          not v[0] and v[1] and alone[0] and alone[1])
    check("a beat in a run (neighbours unlike): its shape decides, whatever the beat model says",
          v[2] and not alone[2])
    check("timing decides for lone beats even when the shape looks normal (PVC like the template)", v[3])
    check("a missing or unlike neighbour: shape decides", v[4] and v[5] and not alone[4] and not alone[5])
    peaks = np.array([100, 300, 500, 700])
    check("neighbours: the detector's peak at the beat is skipped",
          CT.neighbours(peaks, 302) == (100, 500) and CT.neighbours(peaks, 400) == (300, 500)
          and CT.neighbours(peaks, 100) == (-1, 300) and CT.neighbours(peaks, 700) == (500, -1))
    x = np.arange(2000.0)
    w, ok = CT.wide_windows(x, [10, 1000, 1990, -1])
    wpre, W, lag = TP.wide_sizes(FS)
    check("beat windows cut as the pairs are; ones off the edge are left out",
          list(ok) == [False, True, False, False] and w[1, 0] == 1000 - wpre - lag and w.shape[1] == W + 2 * lag)
    m = np.zeros(CT.WIN, int)
    m[1240:1260] = 3                                        # a PVC centred at 4.996 s
    m[1490:1510] = 2                                        # a PAC at 6.0 s
    check("the beat model's label at the peak, or none", CT.label_at(m, 5.0) == "PVC"
          and CT.label_at(m, 6.05) == "PAC" and CT.label_at(m, 8.0) == "none")
    cls = np.array(["N"] * 200 + ["S"] * 40 + ["V"] * 40)
    bpm = np.r_[np.full(100, 120.0), np.full(180, 80.0)]
    pid = np.array([f"p{k % 8}" for k in range(280)])
    rule = np.r_[np.zeros(180, bool), np.ones(20, bool), np.zeros(40, bool), np.ones(20, bool), np.zeros(20, bool)]
    good = np.r_[np.zeros(200, bool), np.zeros(39, bool), True, np.ones(36, bool), np.zeros(4, bool)]
    bad_s = good.copy()
    bad_s[200:210] = True
    lines, ok = CT.report({"combined": good}, cls, bpm, pid, rule)
    _, ok2 = CT.report({"combined": bad_s}, cls, bpm, pid, rule)
    check("bar A for the combined: passes within the limits and above the rule, fails on 25% of S",
          ok and not ok2, "\n".join(lines))
    check("no data: says what is missing", CT.main(["--cache", "/nonexistent", "--ckpt", "/nonexistent/x.pt"]) == 1)


def test_timing_run(tmp: Path):
    print("timing evaluation, synthetic")
    rng = np.random.default_rng(5)
    p = patient(rng)
    n = 60 * FS
    tt = np.arange(n) / FS
    x = np.zeros(n)
    times = np.arange(0.8, 59.0, 0.8)
    kinds = ["N"] * len(times)
    for k in (20, 40):
        kinds[k] = "V"                                       # lone PVCs
    for k in range(55, 60):
        kinds[k] = "V"                                       # a run
    vshape = np.random.default_rng(9)
    for c, kd in zip(times, kinds):
        lo, hi = int((c - 0.4) * FS), min(n, int((c + 0.7) * FS))
        x[lo:hi] += wave(tt[lo:hi] - c, kd, p, vshape if kd == "V" else rng)
    pk = (times * FS).round().astype(int)
    wpre, W, lag = TP.wide_sizes(FS)
    tw = np.mean([x[q - wpre:q - wpre + W] for q, kd in zip(pk[:15], kinds[:15]) if kd == "N"], axis=0)
    pick = [20, 40, 57, 15]
    pairs = {"peak": pk[pick], "record": np.array(["r0"] * 4), "pidx": np.zeros(4, int),
             "dataset": np.array(["syn"]), "tpl_wide": tw[None]}
    seen = {}

    def score_fn(beats, tpl):
        al, _ = M.align(beats, tpl, FS)
        d = np.abs(al - tpl).mean(1) / (np.ptp(tpl) + 1e-9)
        return (d > 0.08).astype(float) * 0.9 + 0.05

    def mask_fn(X):
        seen["n"] = len(X)
        out = np.zeros((len(X), CT.WIN), int)
        out[:, CT.WIN // 2 - 10:CT.WIN // 2 + 10] = 3      # says PVC at every centre
        return out
    ev = CT.evaluate(pairs, lambda ds, rec: x, score_fn, mask_fn, log=lambda s: None)
    check("one beat-model window per beat", seen["n"] == 4)
    check("lone PVCs: both neighbours like the template", (ev["prev_score"][:2] < 0.77).all()
          and (ev["next_score"][:2] < 0.77).all(), str(ev))
    check("a beat inside the run: its neighbours unlike", ev["prev_score"][2] > 0.77 and ev["next_score"][2] > 0.77)
    check("the label read at each beat", list(ev["label"]) == ["PVC"] * 4)


def test_alert_rule():
    print("bar C: the alert rule")
    t = np.arange(0, 60, 0.5)                                # 120 bpm for a minute
    unlike = np.zeros(len(t), bool)
    unlike[40:] = True                                       # unlike from 20 s on
    on = CA.rule_on(t, unlike, np.ones(len(t), bool))
    first = t[on][0] if on.any() else None
    check("holds once the last 30 s are 80% unlike (from 44 s here), over 100 bpm, all usable",
          first is not None and 43.5 <= first <= 44.5, str(first))
    on_slow = CA.rule_on(np.arange(0, 60, 0.7), np.ones(86, bool), np.ones(86, bool))
    check("not at 100 bpm or less (86 bpm here)", not on_slow.any())
    us = np.ones(len(t), bool)
    us[100] = False
    on_gap = CA.rule_on(t, unlike, us)
    check("a beat the gate held back breaks the 30 s", not on_gap[100:160].any() and on_gap[99])
    t2 = np.arange(0, 90, 0.5)
    pl = np.ones(len(t2), bool)
    pl[40:80] = False                                        # 20 s of "beats" of impossible size
    on2 = CA.rule_on(t2, np.ones(len(t2), bool), np.ones(len(t2), bool), pl)
    check("beats of impossible size never count, and 30 s mostly of them are not judged",
          not on2[59:120].any() and on2[-1], str(np.flatnonzero(on2)[:5]))
    ep = CA.episodes(np.arange(0, 200, 1.0), np.r_[np.zeros(50), np.ones(20), np.zeros(10), np.ones(5),
                                                  np.zeros(115)].astype(bool))
    check("one alert per event: a break under 30 s keeps it, a longer one ends it", ep == [(50.0, 84.0)], str(ep))
    check("rhythm groups: NSR sinus, AF and AFL af, the rest other", CA.rhythm_group("NSR") == "sinus"
          and CA.rhythm_group("AFL") == "af" and CA.rhythm_group(None) == "other")


def test_alert_record():
    print("bar C: one synthetic record")
    rng = np.random.default_rng(21)
    p = patient(rng)
    n = 300 * FS
    tt = np.arange(n) / FS
    x = np.zeros(n)
    times, kinds = [], []
    c = 0.8
    while c < 299.0:
        vt = 150.0 <= c < 200.0
        times.append(c)
        kinds.append("V" if vt else "N")
        c += 60 / 130 if vt else (0.5 if 60.0 <= c < 150.0 else 0.8)
    vshape = np.random.default_rng(4)
    for c, kd in zip(times, kinds):
        lo, hi = int((c - 0.4) * FS), min(n, int((c + 0.7) * FS))
        x[lo:hi] += wave(tt[lo:hi] - c, kd, p, vshape if kd == "V" else rng)
    x += rng.normal(0, 0.01, n)
    wpre, W, lag = TP.wide_sizes(FS)
    pk = (np.array(times[:15]) * FS).round().astype(int)
    tpl = np.mean([x[q - wpre:q - wpre + W] for q in pk], axis=0)

    def score_fn(beats, tw):
        al, _ = M.align(beats, tw, FS)
        d = np.abs(al - tw).mean(1) / (np.ptp(tw) + 1e-9)
        return (d > 0.08).astype(float) * 0.9 + 0.05
    lab_t, lab_cls = np.array(times), np.array(["PVC" if k == "V" else "N" for k in kinds])
    r = CA.record_rule(x, lab_t, lab_cls, lambda s: "NSR", tpl, score_fn,
                       lambda X: np.ones(len(X), bool), 0.5)
    check("the VT run raises one alert, and it is true", len(r["episodes"]) == 1 and r["true"] == [True]
          and 170.0 <= r["episodes"][0][0] <= 185.0, str(r["episodes"]))
    fast = [s_ for s_ in r["stretches"] if s_["bpm"] > 100 and not s_["vt"]]
    check("sinus at 120 bpm: stretches found, none alerting", len(fast) >= 2 and not any(s_["alert"] for s_ in fast),
          str([(s_["start"], round(s_["bpm"]), s_["alert"]) for s_ in r["stretches"]]))
    check("a VT stretch found by the labels, with its alert", any(s_["vt"] and s_["alert"] for s_ in r["stretches"]))
    lines, ok = CA.summarise({"p1": [r]})
    check("bar C passes when no stretch alerts falsely", ok, "\n".join(lines))
    bad = dict(r)
    bad["stretches"] = [dict(s_, alert=True) if s_["bpm"] > 100 and not s_["vt"] else s_ for s_ in r["stretches"]]
    bad["true"] = [False]
    lines2, ok2 = CA.summarise({"p1": [bad]})
    check("and fails when sinus stretches alert; the false alert is counted",
          not ok2 and any(": false 1 (" in ln for ln in lines2), "\n".join(lines2))
    nolab = dict(r)
    nolab["stretches"] = [dict(s_, labelled=False) for s_ in r["stretches"]]
    nolab["true"], nolab["judged"] = [False], [False]
    lines3, ok3 = CA.summarise({"p1": [nolab]})
    check("signal the experts left unlabelled: not judged, its alert counted on its own line",
          ok3 and any("left unlabelled 1 (" in ln for ln in lines3) and any(": false 0 (" in ln for ln in lines3),
          "\n".join(lines3))
    ntpl, _ = TP.templates_from_signal(x, FS)
    r2 = CA.record_rule(x, lab_t, lab_cls, lambda s: "NSR", tpl, score_fn,
                        lambda X: np.ones(len(X), bool), 0.5, rule_tpl=ntpl, keep=True)
    check("--look: the current rule runs on the same beats; its results sit under 'rule'",
          "rule" in r2 and set(r2["rule"]) >= {"episodes", "true", "stretches"} and r2["episodes"] == r["episodes"])
    _, _ = CA.summarise({"p1": [r2]}, "rule")
    ev = r2["events"]
    check("--look: the VT stretch is kept to look at, with its signal and beats",
          any(e["kind"] == "VT stretch" for e in ev) and all(len(e["x"]) > 0 and len(e["t"]) == len(e["score"]) for e in ev))
    for e in ev:
        e.update(pid="p1", record="r0")
    with tempfile.TemporaryDirectory() as d:
        png = Path(d) / "ev.png"
        check("--look: the picture is drawn", CA.plot_events(ev, png, 0.5) and png.exists())
    check("no checkpoint: says what is missing", CA.main(["--ckpt", "/nonexistent/x.pt"]) == 1)


def test_training(tmp: Path):
    print("training (synthetic, a few epochs)")
    make_split(tmp / "template_pairs_train.npz", 36, 24, seed=1)
    make_split(tmp / "template_pairs_val.npz", 12, 8, seed=2)
    out = tmp / "ck"
    code = T.main(["--cache", str(tmp), "--out", str(out), "--epochs", "10", "--patience", "10",
                   "--device", "cpu", "--batch", "128", "--vtac"])
    check("trains, saves the model and the threshold", (out / "template_comparator.pt").exists())
    _, saved = T.load_model(out / "template_comparator.pt")
    check("with --vtac, the checkpoint names the VTaC patients it trained on", sorted(saved["info"]["vtac_patients"])
          == ["v000", "v001", "v002", "v003"], str(saved["info"]["vtac_patients"]))
    lo, hi = saved["info"]["size_limits"]
    check("the size limits come from the training beats and hold the real beats' sizes", 0 < lo < 1 < hi < 20,
          f"{lo:.3f} to {hi:.2f}")
    check("bar A passes on this easy synthetic data", code == 0, f"exit {code}")
    code2 = T.main(["--cache", str(tmp), "--out", str(out), "--eval-only", "--device", "cpu"])
    check("--eval-only: the same verdict from the saved model", code2 == code)
    return out / "template_comparator.pt"


def test_bar_b(ck: Path):
    print("bar B")
    t = np.r_[np.arange(0, 10, 0.5), np.arange(10, 10.35 * 1, 0.7)]
    spans = [(0, 9.9)]
    check("a run: 10+ beats inside the span, every RR under 0.6 s",
          B.runs_in(np.arange(0, 10, 0.5), spans) == [(0, 19)] and B.runs_in(t, [(20, 30)]) == [])
    check("an RR of 0.6 s or more splits a run; short pieces do not count",
          B.runs_in(np.r_[np.arange(0, 3, 0.5), 3.7 + np.arange(0, 6, 0.5)], [(0, 20)]) == [(6, 17)])
    check("over 150 bpm is not a slow run", B.runs_in(np.arange(0, 10, 0.35), [(0, 10)]) == [])
    lines, passed = B.verdict([{"source": "x", "record": "r", "start": 0.0, "beats": 12, "bpm": 120.0,
                                "model": m, "rule": 0.5} for m in (0.9, 0.95, 0.85, 0.6)])
    check("verdict: median 87%, 3 of 4 runs at 80%, above the rule -> pass", passed, lines[-2])
    lv, okv = B.verdict([{"source": "vtac", "record": "r", "start": 0.0, "beats": 12, "bpm": 120.0,
                          "model": 0.0, "rule": 0.0}])
    check("VTaC runs are shown but left out of the verdict (no beat-level truth)",
          not okv and any("not in the verdict" in ln for ln in lv) and any("cannot be judged" in ln for ln in lv))
    _, failed = B.verdict([{"source": "x", "record": "r", "start": 0.0, "beats": 12, "bpm": 120.0,
                            "model": m, "rule": 0.5} for m in (0.9, 0.5, 0.6, 0.7)])
    check("verdict: too few runs at 80% -> fail", not failed)
    # a record: the patient's beat, then a slow VT of a new shape
    model, saved = T.load_model(ck)
    rng = np.random.default_rng(9)
    p = patient(rng)
    n = int(150 * FS)
    x = np.zeros(n)
    tt = np.arange(n) / FS
    beats_t = list(np.arange(1.0, 90.0, 0.8)) + list(90.0 + np.arange(0, 40, 0.5)) + list(130.4 + np.arange(0, 18, 0.8))
    vshape = np.random.default_rng(4)
    vw = wave(np.arange(-0.4, 0.7, 1 / FS), "V", p, vshape)
    for c in beats_t:
        lo, hi = int((c - 0.4) * FS), int((c + 0.7) * FS)
        seg = tt[lo:hi] - c
        x[lo:hi] += vw[:len(seg)] if 90.0 <= c < 130.0 else wave(seg, "N", p, rng)
    x += rng.normal(0, 0.01, n)
    tpl, wide = TP.templates_from_signal(x, FS, [(90.0, 130.0)])
    rows = B.judge(x, FS, tpl, wide, [(90.0, 130.0)], model, float(saved["threshold"]), torch.device("cpu"))
    check("a slow VT run of a new shape: found, and called ventricular by the model",
          len(rows) == 1 and rows[0]["model"] >= 0.8 and 100 < rows[0]["bpm"] <= 150,
          str([{k: (round(v, 2) if isinstance(v, float) else v) for k, v in r.items()} for r in rows]))
    B.KEEP = True
    kept = B.judge(x, FS, tpl, wide, [(90.0, 130.0)], model, float(saved["threshold"]), torch.device("cpu"))
    B.KEEP = False
    kept[0].update(source="syn", record="r0")
    png = ck.parent / "bar_b_lowest.png"
    check("--plot: each run keeps its signal and the picture is drawn", "_detail" in kept[0]
          and len(kept[0]["_detail"]["p"]) == kept[0]["beats"] and B.plot_runs(kept, png, 0.5) and png.exists())
    vrows = B.from_vtac(ck.parent.parent, model, float(saved["threshold"]), torch.device("cpu"),
                        set(saved["info"]["vtac_patients"]))
    check("VTaC in bar B: only patients the model never trained on", {r["record"].split("/")[0] for r in vrows}
          <= {"v004", "v005"} and len(vrows) >= 1, str(sorted({r["record"] for r in vrows})))


def main() -> int:
    test_input()
    test_model()
    test_scoring()
    with tempfile.TemporaryDirectory() as d:
        test_vtac(Path(d))
        test_tune_report(Path(d))
        test_size()
        test_timing()
        test_timing_run(Path(d))
        test_alert_rule()
        test_alert_record()
        ck = test_training(Path(d))
        test_bar_b(ck)
    print("\nALL CHECKS PASSED" if ok else "\nSOME CHECKS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
