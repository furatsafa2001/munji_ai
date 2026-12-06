"""The numbers the quality gate's and the beat model's model cards quote.

    python -m munji_ai.eval.model_card_facts
    python -m munji_ai.eval.model_card_facts --part gate
    python -m munji_ai.eval.model_card_facts --part beat

Reads the train and val caches only. The test split is never opened: it is
kept for the one end-to-end test.

gate   what the gate was trained and judged on (windows, patients, sources,
       usable / unusable), then the trained gate on the val split at the three
       lines that matter: 0.50 (training's argmax), 0.60 (rate rules) and 0.90
       (beat model). For each: usable windows kept and unusable windows
       refused, overall, per source and per patient. Per source answers the
       question the gate was built around: does it refuse clean arrhythmic
       signal (AF, VT, VF) more often than clean sinus rhythm?
beat   what the beat model was trained and judged on: windows and patients per
       source, and how many windows hold a PVC, a PAC or a run of three or
       more PVCs. No model is run; its scores come from eval/compare_beat.py,
       beat_fit.py, ectopy_patterns.py and run_lengths.py.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from .. import config as C
from ..config import CACHE_DIR

LINES = (0.50, C.GATE_MIN_P["rhythm"], C.GATE_MIN_P["morphology"])
MIN_PER_PATIENT = 10        # windows of a class before a patient's rate is shown


def load(stage: str, split: str, cache: Path, keys: tuple) -> dict:
    """The named arrays of one cache, with the same fingerprint check as
    windows.load_cache, without loading the rest."""
    from ..data.windows import config_hash
    p = Path(cache) / f"{stage}_{split}.npz"
    if not p.exists():
        raise FileNotFoundError(f"{p} missing")
    d = np.load(p, allow_pickle=False)
    stored = str(d["cfg_hash"])
    if stored not in (config_hash(stage), config_hash()):
        raise RuntimeError(f"{p.name} was built under config {stored}; rebuild it")
    return {k: d[k] for k in keys}


def composition(ds, pat, label_counts: dict) -> list[tuple]:
    """[(source, windows, patients, {label: count})] sorted by source, then a total row."""
    ds, pat = np.asarray(ds, str), np.asarray(pat, str)
    rows = []
    for k in sorted(set(ds.tolist())):
        m = ds == k
        rows.append((k, int(m.sum()), len(set(pat[m].tolist())),
                     {c: int(v[m].sum()) for c, v in label_counts.items()}))
    rows.append(("all", int(ds.size), len(set(pat.tolist())),
                 {c: int(v.sum()) for c, v in label_counts.items()}))
    return rows


def rates(usable: np.ndarray, p: np.ndarray, line: float) -> tuple[float, float, int, int]:
    """(usable kept, unusable refused, n usable, n unusable)."""
    keep = p >= line
    nu, nb = int(usable.sum()), int((~usable).sum())
    kept = float((keep & usable).sum() / nu) if nu else float("nan")
    refused = float((~keep & ~usable).sum() / nb) if nb else float("nan")
    return kept, refused, nu, nb


def per_patient(usable, p, pat, line, which: str, min_n: int = MIN_PER_PATIENT) -> list[tuple]:
    """[(patient, rate, n)] for patients with min_n windows of the class:
    which="kept" is usable windows passed, "refused" unusable windows refused."""
    pat = np.asarray(pat, str)
    out = []
    for q in sorted(set(pat.tolist())):
        m = pat == q
        cls = usable[m] if which == "kept" else ~usable[m]
        if cls.sum() < min_n:
            continue
        ok = (p[m] >= line) if which == "kept" else (p[m] < line)
        out.append((q, float((ok & cls).sum() / cls.sum()), int(cls.sum())))
    return out


def longest_run(mask_row: np.ndarray, cls_id: int) -> int:
    """Longest number of consecutive beats of one class in a mask row.

    Beats are read as train_beat.mask_to_events reads them: each run of one
    non-background id is a beat, ignore-marked samples count as background.
    Background between beats does not break a sequence; a beat of another
    class does (an ignore-marked beat, such as a fusion, does not)."""
    r = np.asarray(mask_row).astype(np.int64)
    r[r == C.BEAT_IGNORE_ID] = 0
    starts = np.r_[0, np.flatnonzero(np.diff(r)) + 1]
    beats = r[starts]
    beats = beats[beats != 0]
    if beats.size == 0:
        return 0
    hit = np.r_[0, (beats == cls_id).astype(np.int64), 0]
    edges = np.flatnonzero(np.diff(hit))
    return int((edges[1::2] - edges[0::2]).max()) if edges.size else 0


def gate_part(cache: Path, ckpt: Path) -> None:
    print("=" * 72 + "\nQUALITY GATE\n" + "=" * 72)
    for split in ("train", "val"):
        d = load("quality", split, cache, ("y", "dataset", "patient"))
        y = np.asarray(d["y"], str)
        rows = composition(d["dataset"], d["patient"],
                           {c: y == c for c in C.QUALITY_CLASSES})
        print(f"\n{split}")
        print(f"  {'source':<14}{'windows':>9}{'patients':>10}{'usable':>9}{'unusable':>10}")
        for k, n, np_, c in rows:
            print(f"  {k:<14}{n:>9,}{np_:>10}{c['usable']:>9,}{c['unusable']:>10,}")

    import torch
    from ..models.quality_gate import build
    from ..data.windows import load_cache
    blob = torch.load(ckpt, map_location="cpu", weights_only=False)
    net = build()
    net.load_state_dict(blob["state_dict"])
    net.eval()
    val = load_cache("quality", "val", cache)
    X = np.asarray(val["X"], np.float32)
    with torch.no_grad():
        p = np.concatenate([torch.softmax(net(torch.from_numpy(X[i:i + 512])), -1)[:, 0].numpy()
                            for i in range(0, len(X), 512)])
    usable = np.asarray(val["y"], str) == "usable"
    ds, pat = np.asarray(val["dataset"], str), np.asarray(val["patient"], str)
    print(f"\ncheckpoint {ckpt} (epoch {blob.get('epoch')}, val macro F1 {blob.get('val_macro_f1')})")
    print(f"P(usable) on val: median {np.median(p):.3f}; usable windows median "
          f"{np.median(p[usable]):.3f}, unusable median {np.median(p[~usable]):.3f}")
    for line in LINES:
        kept, refused, nu, nb = rates(usable, p, line)
        print(f"\nline {line:.2f}: usable kept {kept:.4f} (of {nu:,}), unusable refused {refused:.4f} (of {nb:,})")
        print(f"  {'source':<14}{'usable kept':>13}{'unusable refused':>18}")
        for k in sorted(set(ds.tolist())):
            m = ds == k
            kk, rr, a, b = rates(usable[m], p[m], line)
            print(f"  {k:<14}{kk:>9.4f} ({a:>4}){rr:>12.4f} ({b:>4})")
        for which in ("kept", "refused"):
            pp = per_patient(usable, p, pat, line, which)
            if not pp:
                continue
            r = np.array([x[1] for x in pp])
            worst = sorted(pp, key=lambda x: x[1])[:3]
            print(f"  per patient, {which} ({len(pp)} patients with {MIN_PER_PATIENT}+): median {np.median(r):.3f}, "
                  f"p10 {np.percentile(r, 10):.3f}; lowest " +
                  ", ".join(f"{q} {v:.2f} (n {n})" for q, v, n in worst))


def beat_part(cache: Path) -> None:
    print("=" * 72 + "\nBEAT MODEL\n" + "=" * 72)
    pvc, pac = C.BEAT_CLASS_ID["PVC"], C.BEAT_CLASS_ID["PAC"]
    for split in ("train", "val"):
        d = load("beat", split, cache, ("y", "dataset", "patient"))
        Y = d["y"]
        has_pvc, has_pac = (Y == pvc).any(1), (Y == pac).any(1)
        run3 = np.zeros(len(Y), bool)
        for i in np.flatnonzero(has_pvc):
            run3[i] = longest_run(Y[i], pvc) >= 3
        rows = composition(d["dataset"], d["patient"],
                           {"PVC": has_pvc, "PAC": has_pac, "run3": run3})
        print(f"\n{split}  (windows holding at least one PVC, one PAC, a run of 3+ PVCs)")
        print(f"  {'source':<14}{'windows':>9}{'patients':>10}{'PVC':>8}{'PAC':>8}{'run 3+':>8}")
        for k, n, np_, c in rows:
            print(f"  {k:<14}{n:>9,}{np_:>10}{c['PVC']:>8,}{c['PAC']:>8,}{c['run3']:>8,}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--part", choices=("gate", "beat", "both"), default="both")
    ap.add_argument("--cache", type=Path, default=CACHE_DIR)
    ap.add_argument("--gate-ckpt", type=Path, default=Path("checkpoints/quality_gate.pt"))
    a = ap.parse_args(argv)
    if a.part in ("gate", "both"):
        gate_part(a.cache, a.gate_ckpt)
    if a.part in ("beat", "both"):
        beat_part(a.cache)
    print("\nThe test split was not opened.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
