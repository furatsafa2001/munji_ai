"""RhythmNet's cross-validation numbers for its model card, from the fold models' out-of-fold file.

    python experiments/rhythm_card_numbers.py

It reads checkpoints/rhythm_cv/rhythm_oof.npz (train and val patients only; the test split is not in it) and runs
no model. Writes runs/rhythm_card_numbers.json.

Why
---
The model card's section 6 was written from the cross-validation of 17 Oct 2026 (17,421 windows from 6,617
patients), before the rhythm-token fix of 24 Oct and the checkpoint-selection fix of 25 Oct. The folds behind the
app's numbers since are those of 25 Oct (16,263 windows; experiments/af_episodes_why.py, 14 Dec 2026). This prints,
from that file, every number section 6 gives, computed as munji_ai/train/cross_validate.py computes them (its
helpers are imported): per fold and across folds, pooled, the confusion matrix, per class, per patient, and under
noise when the file holds it; and the AF figures at the operating point (P(AF) 0.60 or more) beside
cross_validate's own, which take the most probable class.

Expected (written before it runs): 16,263 windows from 6,564 patients (NSR 8,675, AF 4,975, OTHER 2,613); pooled AF
sensitivity 0.927 and specificity 0.970; across folds 0.930 +- 0.027, 0.970 +- 0.006, macro F1 (NSR, AF)
0.916 +- 0.012, ROC AUC 0.987 +- 0.007; three-class macro F1 0.837 (the team's evaluation results of 4 Nov 2026).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from munji_ai.train.cross_validate import binary_scores, macro_f1_of, roc_auc  # noqa: E402

OOF = ROOT / "checkpoints" / "rhythm_cv" / "rhythm_oof.npz"
OUT = ROOT / "runs" / "rhythm_card_numbers.json"
CLASSES = ("NSR", "AF", "OTHER")
POSITIVE = "AF"
THRESHOLD = 0.60                    # config / the decision layer's af_threshold
MIN_WINDOWS = 5                     # the card's per-patient view
ERROR_LINE = 0.20
EXPECTED = {"windows": 16263, "patients": 6564, "counts": {"NSR": 8675, "AF": 4975, "OTHER": 2613},
            "sensitivity": 0.927, "specificity": 0.970, "macro_f1_3": 0.837,
            "folds": {"sensitivity": (0.930, 0.027), "specificity": (0.970, 0.006), "macro_f1": (0.916, 0.012),
                      "roc_auc": (0.987, 0.007)}}


def average_precision(y_bin: np.ndarray, score: np.ndarray) -> float:
    """Area under the precision-recall steps: the mean precision at each true positive, best score first."""
    order = np.argsort(-score, kind="stable")
    y = y_bin[order].astype(float)
    if y.sum() == 0:
        return 0.0
    hits = np.cumsum(y)
    precision = hits / np.arange(1, len(y) + 1)
    return float((precision * y).sum() / y.sum())


def per_class(y: np.ndarray, pred: np.ndarray) -> dict:
    out = {}
    for c in CLASSES:
        s = binary_scores(y, pred, c)
        prec, rec = s["ppv"], s["sensitivity"]
        out[c] = {"sensitivity": rec, "specificity": s["specificity"], "precision": prec,
                  "f1": 0.0 if prec + rec == 0 else 2 * prec * rec / (prec + rec), "support": int((y == c).sum())}
    return out


def confusion(y: np.ndarray, pred: np.ndarray) -> list:
    return [[int(((y == t) & (pred == p)).sum()) for p in CLASSES] for t in CLASSES]


def fold_rows(y, pred, score, fold, patient) -> list:
    rows = []
    for f in sorted(set(fold.tolist())):
        te = fold == f
        s = binary_scores(y[te], pred[te], POSITIVE)
        rows.append({"fold": int(f), "patients": len(set(patient[te].tolist())), "windows": int(te.sum()),
                     "sensitivity": s["sensitivity"], "specificity": s["specificity"],
                     "macro_f1": macro_f1_of(y[te], pred[te], ["NSR", "AF"]),
                     "roc_auc": roc_auc(y[te] == POSITIVE, score[te])})
    return rows


def across(rows: list) -> dict:
    out = {}
    for k in ("sensitivity", "specificity", "macro_f1", "roc_auc"):
        v = np.array([r[k] for r in rows])
        out[k] = {"mean": float(v.mean()), "sd": float(v.std()), "min": float(v.min()), "max": float(v.max())}
    return out


def at_threshold(y, score, thr=THRESHOLD) -> dict:
    t, p = y == POSITIVE, score >= thr
    tp, fn, fp, tn = int((t & p).sum()), int((t & ~p).sum()), int((~t & p).sum()), int((~t & ~p).sum())
    return {"threshold": thr, "sensitivity": tp / max(tp + fn, 1), "specificity": tn / max(tn + fp, 1),
            "ppv": tp / max(tp + fp, 1)}


def per_patient(y, pred, patient) -> dict:
    by = {}
    for p in sorted(set(patient.tolist())):
        m = patient == p
        by[p] = (int(m.sum()), float((pred[m] != y[m]).mean()))
    big = {p: v for p, v in by.items() if v[0] >= MIN_WINDOWS}
    bad = [p for p, (_, e) in big.items() if e > ERROR_LINE]
    return {"patients": len(by), "with_min_windows": len(big), "fewer": len(by) - len(big),
            "error_over_line": len(bad), "error_over_line_by_dataset": dict(Counter(p.split(":", 1)[0] for p in bad))}


def numbers(d: dict) -> dict:
    y, pred = d["y"].astype(str), d["pred"].astype(str)
    score, fold, patient = d["score"].astype(float), d["fold"].astype(int), d["patient"].astype(str)
    rows = fold_rows(y, pred, score, fold, patient)
    s = binary_scores(y, pred, POSITIVE)
    out = {"windows": int(len(y)), "patients": len(set(patient.tolist())),
           "counts": {c: int((y == c).sum()) for c in CLASSES},
           "folds": rows, "across_folds": across(rows),
           "pooled": {"sensitivity": s["sensitivity"], "specificity": s["specificity"], "ppv": s["ppv"],
                      "macro_f1_nsr_af": macro_f1_of(y, pred, ["NSR", "AF"]),
                      "macro_f1_3": macro_f1_of(y, pred, list(CLASSES)),
                      "roc_auc": roc_auc(y == POSITIVE, score),
                      "average_precision": average_precision(y == POSITIVE, score),
                      "accuracy_3": float((pred == y).mean()),
                      "accuracy_af_vs_rest": float(((pred == POSITIVE) == (y == POSITIVE)).mean())},
           "at_threshold": at_threshold(y, score),
           "confusion": confusion(y, pred), "per_class": per_class(y, pred),
           "per_patient": per_patient(y, pred, patient)}
    if "pred_noisy" in d and "score_noisy" in d:
        yn, sn = d["pred_noisy"].astype(str), d["score_noisy"].astype(float)
        sb = binary_scores(y, yn, POSITIVE)
        out["noise"] = {"snr_db": float(np.asarray(d["noisy_snr_db"]).reshape(-1)[0]) if "noisy_snr_db" in d else None,
                        "sensitivity": sb["sensitivity"], "specificity": sb["specificity"],
                        "at_threshold": at_threshold(y, sn)}
    return out


def report(n: dict) -> list:
    a, p, t = n["across_folds"], n["pooled"], n["at_threshold"]
    L = ["RHYTHMNET'S CROSS-VALIDATION, FOR THE MODEL CARD (the folds of the app's numbers)",
         f"  windows {n['windows']:,} from {n['patients']:,} patients: "
         + ", ".join(f"{c} {v:,}" for c, v in n["counts"].items()),
         "  per fold (most probable class): fold, patients, windows, AF sensitivity, specificity, "
         "macro F1 (NSR, AF), ROC AUC"]
    for r in n["folds"]:
        L.append(f"    {r['fold']}  {r['patients']:>6,} {r['windows']:>7,}  {r['sensitivity']:.3f}  "
                 f"{r['specificity']:.3f}  {r['macro_f1']:.3f}  {r['roc_auc']:.3f}")
    L.append("  across folds, mean +- sd (min to max): " + "; ".join(
        f"{k} {v['mean']:.3f} +- {v['sd']:.3f} ({v['min']:.3f} to {v['max']:.3f})" for k, v in a.items()))
    L.append(f"  pooled: AF sensitivity {p['sensitivity']:.3f}, specificity {p['specificity']:.3f}, "
             f"PPV {p['ppv']:.3f}, macro F1 (NSR, AF) {p['macro_f1_nsr_af']:.3f}, macro F1 (3) {p['macro_f1_3']:.3f}, "
             f"ROC AUC {p['roc_auc']:.3f}, average precision {p['average_precision']:.3f}, accuracy (3) "
             f"{p['accuracy_3']:.3f}, AF vs rest {p['accuracy_af_vs_rest']:.3f}")
    L.append(f"  at P(AF) {t['threshold']:.2f} or more: AF sensitivity {t['sensitivity']:.3f}, specificity "
             f"{t['specificity']:.3f}, PPV {t['ppv']:.3f}")
    L.append("  confusion (rows true, columns predicted; NSR, AF, OTHER): "
             + " | ".join(f"{c} " + " ".join(f"{v:,}" for v in row) for c, row in zip(CLASSES, n["confusion"])))
    L.append("  per class (sensitivity, specificity, precision, F1, support): " + "; ".join(
        f"{c} {v['sensitivity']:.3f} {v['specificity']:.3f} {v['precision']:.3f} {v['f1']:.3f} {v['support']:,}"
        for c, v in n["per_class"].items()))
    pp = n["per_patient"]
    L.append(f"  per patient: {pp['with_min_windows']:,} of {pp['patients']:,} with {MIN_WINDOWS} windows or more "
             f"({pp['fewer']:,} fewer); error rate over {ERROR_LINE:.2f} in {pp['error_over_line']} of them "
             f"{pp['error_over_line_by_dataset']}")
    if "noise" in n:
        z = n["noise"]
        L.append(f"  under noise ({z['snr_db']} dB): AF sensitivity {z['sensitivity']:.3f}, specificity "
                 f"{z['specificity']:.3f}; at {THRESHOLD:.2f}: {z['at_threshold']['sensitivity']:.3f} and "
                 f"{z['at_threshold']['specificity']:.3f}")
    else:
        L.append("  under noise: not in this file")
    e = EXPECTED
    L.append(f"expected (before it ran): {e['windows']:,} windows from {e['patients']:,} patients; pooled AF "
             f"sensitivity {e['sensitivity']:.3f}, specificity {e['specificity']:.3f}; across folds "
             + ", ".join(f"{k} {m:.3f} +- {s:.3f}" for k, (m, s) in e["folds"].items())
             + f"; macro F1 (3) {e['macro_f1_3']:.3f}")
    same = (n["windows"] == e["windows"] and n["patients"] == e["patients"] and n["counts"] == e["counts"]
            and round(p["sensitivity"], 3) == e["sensitivity"] and round(p["specificity"], 3) == e["specificity"]
            and round(p["macro_f1_3"], 3) == e["macro_f1_3"]
            and all(round(a[k]["mean"], 3) == m and round(a[k]["sd"], 3) == s for k, (m, s) in e["folds"].items()))
    L.append("-> the same as the 4 Nov results: these are the card's numbers" if same
             else "-> not all as the 4 Nov results: the card takes these, and the differences are looked at first")
    return L


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--oof", type=Path, default=OOF)
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args(argv)
    keys = ("y", "pred", "score", "patient", "fold", "pred_noisy", "score_noisy", "noisy_snr_db")
    try:
        try:
            with np.load(a.oof, allow_pickle=False) as f:
                d = {k: f[k] for k in keys if k in f.files}
        except ValueError:                       # labels kept as Python objects: our own file, read them as such
            with np.load(a.oof, allow_pickle=True) as f:
                d = {k: f[k] for k in keys if k in f.files}
    except OSError:
        print(f"no out-of-fold file at {a.oof}")
        return 1
    n = numbers(d)
    print("\n".join(report(n)))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(n, indent=2), encoding="utf-8")
    print(f"\nwritten to {a.out.relative_to(ROOT) if a.out.is_relative_to(ROOT) else a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
