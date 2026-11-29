"""Checks for the wide-baseline model, its data and its bars (synthetic, no downloads).

    python tests/test_wide_baseline.py

  template  a 10 s V5 signal gives a template, narrow or wide as drawn
  ptbxl     fold 10 is never read; the 12SL width and the statements come
            through; a record that cannot be read does not stop the run
  chapman   only val patients; normal means sinus rhythms and nothing else
  model     input scaled by its own size; augmentation never changes width
  training  truth from the width (120 / 110 ms), fit and tune by patient,
            threshold keeps 95% of tune's wide, bars W and X pass on easy
            data; --eval-only gives the same verdict
"""

from __future__ import annotations

import csv
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from munji_ai.data import wide_templates as WT  # noqa: E402
from munji_ai.data.chapman_fetch import patient_id  # noqa: E402
from munji_ai.data.splits import assign  # noqa: E402
from munji_ai.models import wide_baseline as M  # noqa: E402
from munji_ai.train import train_wide_baseline as T  # noqa: E402

FAILS = []
LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"  {'PASS' if ok else 'FAIL'}  {name}" + (f"  ({detail})" if detail and not ok else ""))
    if not ok:
        FAILS.append(name)


def beat(t: np.ndarray, qrs_ms: float, rng, pol: float = 1.0) -> np.ndarray:
    """One beat at t (s, R at 0): a QRS whose base lasts about qrs_ms, a T wave."""
    s = qrs_ms / 1000.0 / 5.0
    q = np.exp(-0.5 * (t / s) ** 2) - 0.25 * np.exp(-0.5 * ((t + 2.2 * s) / (0.6 * s)) ** 2)
    if qrs_ms >= 120:
        q += 0.5 * np.exp(-0.5 * ((t - 1.8 * s) / s) ** 2)          # a notch, as in BBB
    tw = 0.25 * pol * np.exp(-0.5 * ((t - 0.28) / 0.05) ** 2)
    return rng.uniform(0.6, 1.5) * pol * q + tw


def signal(qrs_ms: float, rng, fs: int = 500, sec: float = 10.0) -> np.ndarray:
    n = int(sec * fs)
    t = np.arange(n) / fs
    x = np.zeros(n)
    pol = 1.0 if rng.random() < 0.7 else -1.0
    for c in np.arange(0.5, sec - 0.5, 60.0 / rng.uniform(60, 90)):
        m = (t > c - 0.4) & (t < c + 0.6)
        x[m] += beat(t[m] - c, qrs_ms, rng, pol)
    return x + rng.normal(0, 0.01, n)


def template(qrs_ms: float, rng) -> np.ndarray:
    t = (np.arange(201) - 75) / 250.0
    return (beat(t, qrs_ms, rng, 1.0 if rng.random() < 0.7 else -1.0) + rng.normal(0, 0.01, 201)).astype(np.float32)


def test_template():
    print("template")
    rng = np.random.default_rng(1)
    tn, hn = WT.template_of(signal(80, rng), 500)
    tw, hw = WT.template_of(signal(150, rng), 500)
    check("a template from a 10 s V5 signal, narrow and wide", tn is not None and tw is not None
          and tn.shape == (201,) and hn in ("app", "median") and hw in ("app", "median"), f"{hn} {hw}")

    def base_width(t):
        a = np.abs(t - np.median(t))
        return int((a[60:120] > 0.2 * a[60:120].max()).sum())
    check("the wide one is wider", base_width(tw) > base_width(tn) + 5, f"{base_width(tn)} {base_width(tw)}")
    check("too few beats: no template, said so", WT.template_of(np.zeros(5000), 500) == (None, "none"))


def make_ptbxl(root: Path, plus: Path, n: int = 60) -> dict:
    import wfdb
    rng = np.random.default_rng(2)
    (root / "records500" / "00000").mkdir(parents=True, exist_ok=True)
    (plus / "features").mkdir(parents=True, exist_ok=True)
    rows, feats, fold_of = [], [], {}
    for k in range(1, n + 1):
        fold = 1 + (k % 10)
        wide = k % 4 == 0
        qrs = 140.0 if wide else (115.0 if k % 7 == 0 else 90.0)
        codes = {"CLBBB": 100.0} if wide and k % 8 == 0 else ({"CRBBB": 100.0} if wide else {"NORM": 100.0})
        name = f"records500/00000/{k:05d}_hr"
        if fold != WT.TEST_FOLD:
            sig = np.tile(signal(qrs, rng)[:, None], (1, 12))
            if k != 3:                                  # record 3: listed, but its file is missing
                wfdb.wrsamp(f"{k:05d}_hr", fs=500, units=["mV"] * 12, sig_name=LEADS, p_signal=sig,
                            fmt=["16"] * 12, write_dir=str(root / "records500" / "00000"))
        rows.append({"ecg_id": k, "patient_id": 1000 + k, "scp_codes": repr(codes), "strat_fold": fold,
                     "filename_hr": name, "pacemaker": ""})
        feats.append({"ecg_id": k, "QRS_Dur_Global": qrs})
        fold_of[k] = fold
    with open(root / "ptbxl_database.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with open(plus / "features" / "12sl_features.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["ecg_id", "QRS_Dur_Global"])
        w.writeheader()
        w.writerows(feats)
    return fold_of


def test_ptbxl(tmp: Path):
    print("ptbxl")
    root, plus = tmp / "ptbxl", tmp / "plus"
    fold_of = make_ptbxl(root, plus)
    rows = WT.ptbxl_rows(root, plus)
    check("fold 10 is never read, not even listed", all(fold_of[r["ecg_id"]] != 10 for r in rows)
          and len(rows) == sum(f != 10 for f in fold_of.values()))
    check("fold 9 is val, the rest train", all((r["split"] == "val") == (r["fold"] == 9) for r in rows))
    r8 = next(r for r in rows if r["ecg_id"] == 8)
    check("the 12SL width and the statements come through", r8["qrs"] == 140.0 and r8["CLBBB"] and not r8["CRBBB"])
    code = WT.main(["--ptbxl", str(root), "--plus", str(plus), "--chapman", str(tmp / "none"), "--cache",
                    str(tmp / "cache"), "--workers", "1"])
    d = dict(np.load(tmp / "cache" / "wide_templates_ptbxl.npz"))
    check("built: templates for the readable records; the missing file did not stop it",
          code == 0 and len(d["X"]) >= len(rows) - 3 and 3 not in set(d["ecg_id"]), f"{len(d['X'])} of {len(rows)}")
    check("no fold 10 template", not (np.isin(d["ecg_id"], [k for k, f in fold_of.items() if f == 10])).any())


def test_chapman(tmp: Path):
    print("chapman")
    root = tmp / "chapman"
    names = []
    for k in range(300):
        name = f"JS{k:05d}"
        d = root / "WFDBRecords" / "01" / "010"
        d.mkdir(parents=True, exist_ok=True)
        dx = "426783006" if k % 3 else "426783006,59118001"
        (d / f"{name}.hea").write_text(f"{name} 12 500 5000\n#Age: 70\n#Dx: {dx}\n")
        (d / f"{name}.mat").write_bytes(b"x")
        names.append(name)
    rows = WT.chapman_rows(root)
    check("only val patients", {r["record"] for r in rows} == {n for n in names if assign(patient_id(n)) == "val"}
          and len(rows) > 0)
    check("normal: sinus rhythm and no other code; the RBBB code read",
          all(r["normal"] == (not r["RBBB_code"]) for r in rows) and any(r["RBBB_code"] for r in rows))


def easy_split(n_tr: int, n_va: int, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    X, qrs, pid, split, flags = [], [], [], [], {k: [] for k in WT.SCP}
    for i in range(n_tr + n_va):
        kind = i % 6
        q = {0: 140.0, 1: 150.0, 2: 115.0}.get(kind, 85.0)
        X.append(template(q, rng))
        qrs.append(q)
        pid.append(f"ptbxl:{seed}{i}")
        split.append("train" if i < n_tr else "val")
        for k in WT.SCP:
            flags[k].append((k == "CLBBB" and kind == 0) or (k == "CRBBB" and kind == 1))
    return {"X": np.array(X), "qrs": np.array(qrs), "patient": np.array(pid), "split": np.array(split),
            "method": np.array(["app"] * len(X)), "ecg_id": np.arange(len(X)), "fold": np.ones(len(X), int),
            "pacemaker": np.zeros(len(X), bool), **{k: np.array(v) for k, v in flags.items()}}


def test_model():
    print("model")
    rng = np.random.default_rng(3)
    t = np.stack([template(90, rng), 5 * template(90, rng)])
    x = M.prep(t)
    check("input (n, 1, 201), scaled by its own size", x.shape == (2, 1, 201)
          and np.allclose(np.ptp(x[:, 0], axis=1), 1.0, atol=1e-5))
    a = M.augment(M.prep(np.stack([template(140, rng)] * 20)), rng)

    def width(v):
        v = np.abs(v - np.median(v))
        return int((v[60:130] > 0.3 * v[60:130].max()).sum())
    w0 = width(M.prep(template(140, np.random.default_rng(3)))[0, 0])
    check("augmentation keeps the width (no time stretch)", all(abs(width(r[0]) - w0) <= 6 for r in a),
          f"{w0} {[width(r[0]) for r in a]}")
    check("the model is small", M.n_params(M.WideBaseline()) < 100_000, str(M.n_params(M.WideBaseline())))
    check("truth: 120 ms wide, under 110 narrow, between not used", list(T.truth([125, 120, 119, 110, 109, np.nan]))
          == [1, 1, -1, -1, 0, -1])
    check("threshold keeps 95% of wide called wide", (np.linspace(0, 1, 101) > T.threshold_for(
        np.linspace(0, 1, 101))).mean() >= 0.94)
    pats = np.array([f"p{i}" for i in range(200)])
    tune = T.split_fit_tune(pats, np.arange(200) % 5 == 0)
    check("fit and tune by patient, wide ones in both", 0.15 < tune.mean() < 0.25
          and (tune & (np.arange(200) % 5 == 0)).any() and (~tune & (np.arange(200) % 5 == 0)).any())


def test_training(tmp: Path):
    print("training (synthetic, a few epochs)")
    cache = tmp / "cache2"
    cache.mkdir()
    np.savez(cache / "wide_templates_ptbxl.npz", **easy_split(600, 180, 4))
    rng = np.random.default_rng(5)
    n = 120
    c = {"X": np.array([template(140 if i % 4 == 0 else 85, rng) for i in range(n)]),
         "patient": np.array([f"chapman:JS{i:05d}" for i in range(n)]), "split": np.array(["val"] * n),
         "method": np.array(["app"] * n), "record": np.array([f"JS{i:05d}" for i in range(n)]),
         "normal": np.array([i % 4 != 0 for i in range(n)]),
         **{k: np.array([k == "RBBB_code" and i % 4 == 0 for i in range(n)]) for k in WT.SNOMED}}
    np.savez(cache / "wide_templates_chapman.npz", **c)
    out = tmp / "ck"
    code = T.main(["--cache", str(cache), "--out", str(out), "--epochs", "8", "--patience", "8", "--device", "cpu"])
    check("trains, saves, bars W and X pass on easy data", code == 0 and (out / "wide_baseline.pt").exists(),
          f"exit {code}")
    code2 = T.main(["--cache", str(cache), "--out", str(out), "--eval-only", "--device", "cpu"])
    check("--eval-only: the same verdict", code2 == code)
    check("no data: says what to build", T.main(["--cache", str(tmp / "none")]) == 1)


def main() -> int:
    test_template()
    test_model()
    with tempfile.TemporaryDirectory() as d:
        test_ptbxl(Path(d))
        test_chapman(Path(d))
        test_training(Path(d))
    print("\nALL CHECKS PASSED" if not FAILS else f"\nSOME CHECKS FAILED: {FAILS}")
    return 0 if not FAILS else 1


if __name__ == "__main__":
    raise SystemExit(main())
