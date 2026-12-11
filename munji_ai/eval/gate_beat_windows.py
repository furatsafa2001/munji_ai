"""Does the quality gate refuse the beat windows where the beat model misses beats?

    python -m munji_ai.eval.gate_beat_windows
    python -m munji_ai.eval.gate_beat_windows --patient ltafdb:56 --record 56 --start 40860 --end 40940

Validation split of the beat cache only; the test split is never opened.
Reads only. Needs checkpoints/beat_segmenter.pt and checkpoints/quality_gate.pt.

Why
---
The beat model card (docs/model_card_beat_en.md, section 8) lists as open:
"in noisy signal the model misses beats; whether the gate refuses those
windows was not checked yet". The case that raised it is ltafdb:56 from
40,880 s (beat v3 evaluation, section 9): after 9 s of a 20 s window the
signal turns wavy and noisy, and the model misses 6 beats there.

Reading the code for this found a second question. The app normalises each
5 s window by itself before the gate (inference/pipeline.py,
exports/quality_gate.json), as the gate learnt. The beat-path evaluations
(eval/gated_beat.py, eval/eval_beats_model.py, and the comparator experiments)
cut the 20 s beat window, normalised as a whole, into four 5 s pieces and do
not normalise them again. So the gate there saw pieces at the 20 s window's
scale, not at their own. Section 1 measures how much that changes.

What it reports
---------------
1. The gate scored both ways on every validation beat window: P(usable) of
   the 5 s pieces, the share of 20 s windows passed at the morphology line
   (0.90) and the rhythm line (0.60), mean of the four pieces
   (config.GATE_COMBINER), and how many windows the two ways decide
   differently.
2. The beat model on the windows the gate passes and refuses, the app's way:
   expert beats, missed beats (no model beat within 150 ms, as
   train_beat.beat_scores), QRS sensitivity, PVC, PAC and beat F1; the share of
   all beats and of the missed beats that sit in refused windows; and of the
   windows with 3 or more missed beats, how many the gate refuses. Per source
   too. The same for the evaluations' way, for comparison.
3. One stretch (default ltafdb:56, record 56, 40,860 to 40,940 s): every cached
   window in it, with the four pieces' P(usable), the means both ways, the
   decision, expert beats and missed beats; then the whole patient.

No bar: this measures. A gate that refuses the windows where the model misses
beats shows a lower QRS sensitivity in the refused group and a share of
missed beats in refused windows well above their share of all beats.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from .. import config as C
from ..data.windows import load_cache
from ..train.train_beat import MATCH_TOLERANCE_MS, beat_scores, mask_to_events

FS = C.TARGET_FS
MANY_MISSED = 3
WAYS = ("evaluations", "app")


def window_misses(y_mask, p_mask, fs: int = FS) -> tuple[int, int]:
    """(expert beats, expert beats with no model beat within 150 ms).

    The same greedy one-to-one matching as train_beat.beat_scores: each expert
    beat takes the nearest unused model beat; a model beat centred on an
    ignore-marked sample is dropped first.
    """
    y = np.asarray(y_mask)
    te = mask_to_events(y)
    pe = [p for p, _ in mask_to_events(np.asarray(p_mask)) if int(y[p]) != C.BEAT_IGNORE_ID]
    tol = MATCH_TOLERANCE_MS * fs / 1000.0
    used = [False] * len(pe)
    missed = 0
    for pos, _ in te:
        best, best_d = -1, tol + 1
        for k, pp_ in enumerate(pe):
            if not used[k]:
                d = abs(pp_ - pos)
                if d <= tol and d < best_d:
                    best, best_d = k, d
        if best < 0:
            missed += 1
        else:
            used[best] = True
    return len(te), missed


def misses_all(Y, P) -> tuple[np.ndarray, np.ndarray]:
    n = np.zeros(len(Y), int)
    m = np.zeros(len(Y), int)
    for i, (y, p) in enumerate(zip(Y, P)):
        n[i], m[i] = window_misses(y, p)
    return n, m


def concentration(keep, beats, missed, many: int = MANY_MISSED) -> dict:
    """Where the beats and the missed beats sit, refused against passed."""
    keep = np.asarray(keep, bool)
    beats, missed = np.asarray(beats), np.asarray(missed)
    ref = ~keep
    heavy = missed >= many
    tb, tm = beats.sum(), missed.sum()
    return {"windows_refused": float(ref.mean()) if len(ref) else 0.0,
            "beats_in_refused": float(beats[ref].sum() / tb) if tb else 0.0,
            "missed_in_refused": float(missed[ref].sum() / tm) if tm else 0.0,
            "heavy": int(heavy.sum()),
            "heavy_refused": int((heavy & ref).sum()),
            "sens_passed": _sens(beats[keep], missed[keep]),
            "sens_refused": _sens(beats[ref], missed[ref])}


def _sens(beats, missed) -> float:
    """QRS sensitivity, NaN when there is no beat to find."""
    n = int(np.sum(beats))
    return 1 - float(np.sum(missed)) / n if n else float("nan")


def _f3(v) -> str:
    return "-" if not np.isfinite(v) else f"{v:.3f}"


def in_stretch(record, offset, rec: str, start_s: float, end_s: float, win_s: float) -> np.ndarray:
    """Indices of windows of record `rec` that overlap [start_s, end_s]."""
    record = np.asarray(record).astype(str)
    t0 = np.asarray(offset, dtype=np.float64) / FS
    sel = (record == rec) & (t0 < end_s) & (t0 + win_s > start_s)
    idx = np.flatnonzero(sel)
    return idx[np.argsort(t0[idx], kind="stable")]


def _pct(v) -> str:
    return f"{v:.1%}"


def scores_row(tag: str, Y, P, beats, missed, n_total: int) -> None:
    if len(Y) == 0:
        print(f"  {tag:<24}{0:>8}")
        return
    s = beat_scores(Y, P)
    pc = s["per_class"]
    print(f"  {tag:<24}{len(Y):>8,}{int(beats.sum()):>10,}{int(missed.sum()):>8,}"
          f"{pc['QRS (any beat)']['sensitivity']:>9.3f}{pc['PVC']['f1']:>8.3f}"
          f"{pc['PAC']['f1']:>8.3f}{s['macro_f1']:>9.3f}{len(Y) / n_total:>8.1%}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", type=Path, default=C.CACHE_DIR)
    ap.add_argument("--beat-ckpt", type=Path, default=Path("checkpoints/beat_segmenter.pt"))
    ap.add_argument("--gate-ckpt", type=Path, default=Path("checkpoints/quality_gate.pt"))
    ap.add_argument("--patient", default="ltafdb:56")
    ap.add_argument("--record", default="56")
    ap.add_argument("--start", type=float, default=40860.0, help="seconds into the record")
    ap.add_argument("--end", type=float, default=40940.0)
    ap.add_argument("--limit", type=int, default=0, help="first N windows only (a quick trial)")
    a = ap.parse_args(argv)

    for p, what in ((a.beat_ckpt, "beat model"), (a.gate_ckpt, "quality gate")):
        if not p.exists():
            print(f"no {what} at {p}")
            return 1

    from .compare_beat import Model
    from .gated_beat import gate_scores

    d = load_cache("beat", "val", a.cache)
    X = np.asarray(d["X"], dtype=np.float32)
    Y = np.asarray(d["y"])
    ds = np.asarray(d["dataset"]).astype(str)
    pat = np.asarray(d["patient"]).astype(str)
    rec = np.asarray(d["record"]).astype(str)
    off = np.asarray(d["offset"])
    if a.limit:
        X, Y, ds, pat, rec, off = (v[:a.limit] for v in (X, Y, ds, pat, rec, off))
    n = len(X)
    win_s = X.shape[1] / FS
    line_m, line_r = C.GATE_MIN_P["morphology"], C.GATE_MIN_P["rhythm"]

    model = Model("v3", a.beat_ckpt)
    print(f"beat model  {a.beat_ckpt}  epoch {model.epoch}")
    print(f"validation  {n:,} beat windows, {len(set(pat.tolist()))} patients")
    print("predicting ...", flush=True)
    P = model.masks(X)
    print("scoring the gate both ways ...", flush=True)
    p_sub = {"evaluations": gate_scores(X, a.gate_ckpt, renormalize=False),
             "app": gate_scores(X, a.gate_ckpt, renormalize=True)}
    mean = {w: p_sub[w].mean(axis=1) for w in WAYS}
    keep = {w: mean[w] >= line_m for w in WAYS}
    print("matching beats ...", flush=True)
    beats, missed = misses_all(Y, P)

    # ---------------------------------------------------------------- 1
    print("\n" + "=" * 78)
    print("1. THE GATE: AS THE EVALUATIONS SCORED IT, AND AS THE APP RUNS IT")
    print("=" * 78)
    print("evaluations: 5 s pieces of the 20 s window, at the 20 s window's scale")
    print("app:         each 5 s piece normalised by itself, as the gate learnt\n")
    def two(label, e, a_):
        print(f"  {label:<42}{e:>13}{a_:>9}")

    two("", "evaluations", "app")
    two("P(usable) of the 5 s pieces, median", *(f"{np.median(p_sub[w]):.3f}" for w in WAYS))
    two("P(usable) of the 5 s pieces, 10th pct", *(f"{np.percentile(p_sub[w], 10):.3f}" for w in WAYS))
    for line, name in ((line_m, "morphology"), (line_r, "rhythm")):
        two(f"20 s windows passed at {line:.2f} ({name})", *(_pct((mean[w] >= line).mean()) for w in WAYS))
    print()
    for line, name in ((line_m, "morphology"), (line_r, "rhythm")):
        ke, ka = mean["evaluations"] >= line, mean["app"] >= line
        diff = ke != ka
        print(f"  decided differently at {line:.2f} ({name}): {int(diff.sum()):,} windows ({diff.mean():.1%});"
              f" passed by the evaluations' way only {int((ke & ~ka).sum()):,},"
              f" by the app's way only {int((ka & ~ke).sum()):,}")
    dm = np.abs(mean["app"] - mean["evaluations"])
    print(f"  difference in a window's mean P(usable): median {np.median(dm):.3f}, "
          f"95th pct {np.percentile(dm, 95):.3f}, largest {dm.max():.3f}")

    # ---------------------------------------------------------------- 2
    print("\n" + "=" * 78)
    print(f"2. MISSED BEATS BEHIND THE GATE, at {line_m:.2f} ({C.GATE_COMBINER} of four 5 s pieces)")
    print("=" * 78)
    hdr = (f"  {'group':<24}{'windows':>8}{'beats':>10}{'missed':>8}{'QRS sens':>9}"
           f"{'PVC F1':>8}{'PAC F1':>8}{'beat F1':>9}{'share':>8}")
    for w in ("app", "evaluations"):
        k = keep[w]
        print("\nthe gate the app's way" if w == "app" else "\nthe gate the evaluations' way")
        print(hdr)
        scores_row("all windows", Y, P, beats, missed, n)
        scores_row("passed", Y[k], P[k], beats[k], missed[k], n)
        scores_row("refused", Y[~k], P[~k], beats[~k], missed[~k], n)
        c = concentration(k, beats, missed)
        print(f"  beats in refused windows {_pct(c['beats_in_refused'])}; "
              f"missed beats in refused windows {_pct(c['missed_in_refused'])}")
        print(f"  windows with {MANY_MISSED}+ missed beats: {c['heavy']:,}; "
              f"the gate refuses {c['heavy_refused']:,}"
              + (f" ({c['heavy_refused'] / c['heavy']:.1%})" if c["heavy"] else ""))
    print("\nby source, the app's way")
    print(f"  {'source':<14}{'windows':>8}{'refused':>9}{'beats in refused':>18}"
          f"{'missed in refused':>19}{'QRS sens passed':>17}{'refused':>9}")
    for s in sorted(set(ds.tolist())):
        m = ds == s
        c = concentration(keep["app"][m], beats[m], missed[m])
        print(f"  {s:<14}{int(m.sum()):>8,}{_pct(c['windows_refused']):>9}{_pct(c['beats_in_refused']):>18}"
              f"{_pct(c['missed_in_refused']):>19}{_f3(c['sens_passed']):>17}{_f3(c['sens_refused']):>9}")

    # ---------------------------------------------------------------- 3
    print("\n" + "=" * 78)
    print(f"3. {a.patient}, record {a.record}, {a.start:,.0f} to {a.end:,.0f} s")
    print("=" * 78)
    idx = in_stretch(rec, off, a.record, a.start, a.end, win_s)
    idx = idx[pat[idx] == a.patient]
    if len(idx) == 0:
        print("  no cached validation window there")
    else:
        print(f"  {'start s':>9}  {'P(usable) of the 5 s pieces, app':<34}{'mean app':>9}"
              f"{'mean eval':>10}{'0.90 app':>9}{'beats':>7}{'missed':>8}")
        for i in idx:
            pieces = " ".join(f"{v:.2f}" for v in p_sub["app"][i])
            print(f"  {off[i] / FS:>9,.0f}  {pieces:<34}{mean['app'][i]:>9.3f}{mean['evaluations'][i]:>10.3f}"
                  f"{('passed' if keep['app'][i] else 'refused'):>9}{beats[i]:>7}{missed[i]:>8}")
    m = pat == a.patient
    if m.any():
        c = concentration(keep["app"][m], beats[m], missed[m])
        print(f"\n  {a.patient}, all {int(m.sum()):,} cached windows, the app's way: "
              f"refused {_pct(c['windows_refused'])}; QRS sensitivity passed {_f3(c['sens_passed'])}, "
              f"refused {_f3(c['sens_refused'])}; missed beats in refused windows {_pct(c['missed_in_refused'])}")
    print("\nThe test split was not opened.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
