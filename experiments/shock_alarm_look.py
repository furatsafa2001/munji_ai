"""Pictures of ShockableNet's false alarms, two models side by side.

    python experiments/shock_alarm_look.py                   # NSRDB 19140, 16420, 16786

Each record is scored by the fold model that held it out, for both models
(--models, --compare), every 2.5 s. An alarm starts where 4 of the last 6
windows reach the threshold; the first alarms of each record (at least 60 s
apart, up to --per-record) are drawn: 30 s before to 5 s after, the signal
on top and P(shockable) of both models below. Reads only; writes
checkpoints/tremor/shock_false_alarms.png.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from munji_ai import config as C  # noqa: E402

FS = C.TARGET_FS
WIN = C.window_samples("shockable")
STRIDE = C.stride_samples("shockable")
OUT = Path("checkpoints/tremor")


def alarm_starts(scores: np.ndarray, thr: float, rule=C.CONFIRMATION["vf"], gap_s: float = 60.0) -> list:
    """Window indices where an alarm starts (n of the last m windows at or
    over thr, not so the window before), kept at least gap_s apart."""
    n, m = rule
    pos = np.asarray(scores) >= thr
    c = np.convolve(pos.astype(int), np.ones(m, int))[:len(pos)]
    on = c >= n
    starts = np.flatnonzero(on & ~np.r_[False, on[:-1]])
    out, last = [], -np.inf
    step = STRIDE / FS
    for i in starts:
        if (i - last) * step >= gap_s:
            out.append(int(i))
            last = i
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", type=Path, default=Path("checkpoints/shock_cv_tremor"))
    ap.add_argument("--compare", type=Path, default=Path("checkpoints/shock_cv_aha"))
    ap.add_argument("--records", nargs="+", default=["nsrdb:19140", "nsrdb:16420", "nsrdb:16786"])
    ap.add_argument("--threshold", type=float, default=C.SHOCKABLE_THRESHOLD)
    ap.add_argument("--per-record", type=int, default=3)
    ap.add_argument("--raw", type=Path, default=C.RAW_DIR)
    a = ap.parse_args(argv)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import torch
    from own_beat_safety import folds_from_oof

    from munji_ai.data.loader import list_records, load_record
    from munji_ai.eval.false_alarm_rate import load_fold_models, window_scores

    device = torch.device("cpu")
    sets = []
    for d in (a.models, a.compare):
        ds = sorted({r.split(":")[0] for r in a.records})
        folds, _ = folds_from_oof(d / "shockable_oof.npz", ds, lambda x: list_records(x, a.raw))
        sets.append((d.name, folds, load_fold_models(d, device)))

    looks = []
    for rec_id in a.records:
        ds, name = rec_id.split(":")
        rec = load_record(ds, name, a.raw, with_annotations=False)
        x = np.asarray(rec.signal, float)
        scores = []
        for label, folds, models in sets:
            f = folds.get((ds, name))
            scores.append(window_scores(models[f], x, device) if f in models else None)
        if scores[0] is None:
            print(f"  {rec_id}: not in {a.models.name}'s out-of-fold file")
            continue
        starts = alarm_starts(scores[0], a.threshold)
        print(f"  {rec_id}: {len(starts)} alarms with {sets[0][0]}"
              + (f", {len(alarm_starts(scores[1], a.threshold))} with {sets[1][0]}" if scores[1] is not None else ""))
        for i in starts[:a.per_record]:
            t = (i * STRIDE + WIN) / FS
            looks.append((rec_id, t, x, scores))
    if not looks:
        print("no alarms to draw")
        return 0

    fig, axes = plt.subplots(len(looks), 1, figsize=(14, 2.3 * len(looks)), squeeze=False)
    ts_all = None
    for ax, (rec_id, t, x, scores) in zip(axes[:, 0], looks):
        lo, hi = max(0, int((t - 30) * FS)), min(len(x), int((t + 5) * FS))
        tt = np.arange(lo, hi) / FS - t
        y = x[lo:hi]
        ax.plot(tt, y, color="k", lw=0.5)
        span = float(np.ptp(y)) or 1.0
        base = float(np.min(y)) - 0.15 * span
        ts_all = (np.arange(len(scores[0])) * STRIDE + WIN) / FS - t
        for s, col, lab in zip(scores, ("C3", "C0"), (sets[0][0], sets[1][0])):
            if s is None:
                continue
            m = (ts_all >= -30) & (ts_all <= 5)
            ax.plot(ts_all[m], base - 0.5 * span + 0.5 * span * np.asarray(s)[m], color=col, lw=1.2, label=lab)
        ax.axhline(base - 0.5 * span + 0.5 * span * a.threshold, color="0.6", lw=0.6, ls="--")
        ax.axvline(0, color="C3", lw=0.8)
        ax.set_title(f"{rec_id}  alarm at {t:.0f} s ({t / 3600:.2f} h)", fontsize=8, loc="left")
        ax.set_yticks([])
        ax.legend(loc="upper left", fontsize=7)
    axes[-1, 0].set_xlabel("seconds from the alarm; below the ECG: P(shockable), dashed = threshold")
    fig.tight_layout()
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "shock_false_alarms.png"
    fig.savefig(path, dpi=90)
    print(f"  picture: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
