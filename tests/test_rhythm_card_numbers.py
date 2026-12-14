"""RhythmNet's card numbers from the out-of-fold file (experiments/rhythm_card_numbers.py), on a built file.

    python tests/test_rhythm_card_numbers.py
"""

import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))

import rhythm_card_numbers as R  # noqa: E402
from munji_ai.train.cross_validate import binary_scores, macro_f1_of, roc_auc  # noqa: E402

ok = True


def check(name, cond, detail=""):
    global ok
    ok = ok and bool(cond)
    print(f"  {'PASS' if cond else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))


def built(noise=False) -> dict:
    """Two folds; patient icentia11k:1 has 6 windows, 2 of them wrong; ltafdb:2 has 6, 1 wrong; others small."""
    y = np.array(["AF", "AF", "NSR", "NSR", "OTHER", "AF", "NSR", "OTHER", "AF", "NSR", "NSR", "AF",
                  "AF", "NSR", "OTHER", "AF"])
    pred = np.array(["AF", "NSR", "NSR", "NSR", "NSR", "AF", "NSR", "OTHER", "AF", "AF", "NSR", "AF",
                     "AF", "NSR", "OTHER", "AF"])
    score = np.array([0.9, 0.4, 0.1, 0.2, 0.3, 0.65, 0.05, 0.2, 0.95, 0.7, 0.1, 0.55,
                      0.8, 0.1, 0.3, 0.99])
    patient = np.array(["icentia11k:1"] * 6 + ["ltafdb:2"] * 6 + ["cinc2017:3", "cinc2017:3", "nsrdb:4", "nsrdb:4"])
    fold = np.array([0] * 6 + [1] * 6 + [0, 0, 1, 1])
    d = {"y": y, "pred": pred, "score": score, "patient": patient, "fold": fold,
         "record": patient, "offset": np.arange(len(y))}
    if noise:
        d["pred_noisy"] = np.where(y == "AF", "NSR", pred)
        d["score_noisy"] = score / 2
        d["noisy_snr_db"] = np.array(6.0)
    return d


print("The numbers")
d = built()
n = R.numbers(d)
check("windows, patients and the class counts", (n["windows"], n["patients"], n["counts"])
      == (16, 4, {"NSR": 6, "AF": 7, "OTHER": 3}), str((n["windows"], n["patients"], n["counts"])))
f0 = d["fold"] == 0
s0 = binary_scores(d["y"][f0], d["pred"][f0], "AF")
r0 = n["folds"][0]
check("a fold's figures are cross_validate's own helpers", (r0["windows"], r0["patients"]) == (8, 2)
      and abs(r0["sensitivity"] - s0["sensitivity"]) < 1e-12
      and abs(r0["macro_f1"] - macro_f1_of(d["y"][f0], d["pred"][f0], ["NSR", "AF"])) < 1e-12
      and abs(r0["roc_auc"] - roc_auc(d["y"][f0] == "AF", d["score"][f0])) < 1e-12, str(r0))
v = np.array([r["sensitivity"] for r in n["folds"]])
check("across folds: the mean and the sd as cross_validate takes it (ddof 0)",
      abs(n["across_folds"]["sensitivity"]["mean"] - v.mean()) < 1e-12
      and abs(n["across_folds"]["sensitivity"]["sd"] - v.std()) < 1e-12)
check("average precision: the mean precision at each true positive",
      abs(R.average_precision(np.array([1, 0, 1]), np.array([0.9, 0.8, 0.7])) - (1 + 2 / 3) / 2) < 1e-12)
t = n["at_threshold"]
af = d["y"] == "AF"
check("at 0.60: 5 of the 7 AF windows reach it, 1 of the 9 others does",
      abs(t["sensitivity"] - 5 / 7) < 1e-12 and abs(t["specificity"] - 8 / 9) < 1e-12,
      f"{(d['score'][af] >= 0.6).sum()} and {(d['score'][~af] >= 0.6).sum()}")
check("the confusion matrix, rows true", n["confusion"] == [[5, 1, 0], [1, 6, 0], [1, 0, 2]], str(n["confusion"]))
c = n["per_class"]["OTHER"]
check("per class: OTHER sensitivity 2/3, precision 1, F1 0.8", abs(c["sensitivity"] - 2 / 3) < 1e-12
      and abs(c["precision"] - 1.0) < 1e-12 and abs(c["f1"] - 0.8) < 1e-12 and c["support"] == 3, str(c))
pp = n["per_patient"]
check("per patient: two with 5 windows or more, one over a 0.20 error rate, from icentia11k",
      (pp["with_min_windows"], pp["fewer"], pp["error_over_line"], pp["error_over_line_by_dataset"])
      == (2, 2, 1, {"icentia11k": 1}), str(pp))
check("no noise in the file: none reported", "noise" not in n
      and any("under noise: not in this file" in s for s in R.report(n)))

print("\nNoise, and the verdict")
nn = R.numbers(built(noise=True))
check("noise in the file: every AF window called NSR, at 6 dB", nn["noise"]["sensitivity"] == 0.0
      and nn["noise"]["snr_db"] == 6.0, str(nn["noise"]))
lines = R.report(n)
check("the expected answer is printed beside the result",
      any(s.startswith("expected (before it ran)") for s in lines))
check("numbers unlike the 4 Nov results: said so", lines[-1].startswith("-> not all as the 4 Nov results"))
keep = R.EXPECTED
R.EXPECTED = {"windows": 16, "patients": 4, "counts": n["counts"],
              "sensitivity": round(n["pooled"]["sensitivity"], 3), "specificity": round(n["pooled"]["specificity"], 3),
              "macro_f1_3": round(n["pooled"]["macro_f1_3"], 3),
              "folds": {k: (round(v["mean"], 3), round(v["sd"], 3)) for k, v in n["across_folds"].items()}}
check("numbers as expected: the card's numbers", R.report(n)[-1].startswith("-> the same as the 4 Nov results"))
R.EXPECTED = keep

print("\nThe command")
with tempfile.TemporaryDirectory() as tmp:
    p = Path(tmp) / "rhythm_oof.npz"
    np.savez_compressed(p, **built(noise=True))
    out = Path(tmp) / "numbers.json"
    check("a file: returns 0 and writes the numbers", R.main(["--oof", str(p), "--out", str(out)]) == 0
          and out.exists())
    check("no file: says so and returns 1", R.main(["--oof", str(Path(tmp) / "none.npz"), "--out", str(out)]) == 1)
    q = Path(tmp) / "objects.npz"
    b = built()
    np.savez_compressed(q, **{**b, "y": b["y"].astype(object), "record": b["record"].astype(object)})
    out2 = Path(tmp) / "objects.json"
    check("labels kept as Python objects: read all the same", R.main(["--oof", str(q), "--out", str(out2)]) == 0
          and '"windows": 16' in out2.read_text())

print("\nALL CHECKS PASSED" if ok else "\nFAILURES ABOVE")
sys.exit(0 if ok else 1)
