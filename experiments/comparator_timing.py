"""Bar A for the comparator with timing for lone beats (29 November; not adopted).

Result (29 November): bar A failed again. Supraventricular beats called
ventricular 12.79% (the comparator alone 9.16%, the beat model alone 12.29%),
so timing did not separate them; ventricular beats caught 91.6%. Kept as the
record of what was tried; the comparator alone goes on to bars B and C.

    python experiments/comparator_timing.py                 # Icentia11k val, after training
    python experiments/comparator_timing.py --patients 20   # a quick look

Why
---
Run 3 of the comparator (threshold at bar A's limits) caught 88.6% of
ventricular beats on val but called 9.2% of supraventricular beats
ventricular (bar A allows 5%). The ones seen on tune are wide, with the T wave
turned the other way: aberrant beats. By shape alone an aberrant beat and a
PVC can look the same; what tells them apart is timing (a premature P wave
before an atrial beat, the full compensatory pause after a PVC, the long-short
cycle of aberrancy). Timing exists only when the beat has normal beats around
it. In sustained VT it does not, and that is where the comparator is needed.

The rule (fixed before this run; combined_call below)
-----------------------------------------------------
A beat whose two neighbours are both like the patient's own (comparator score
at or under the threshold) is judged by the beat model, which reads timing
from its 20 s window: ventricular only when it says PVC. Every other beat is
judged by the comparator, as before. Neighbours are the beats before and after
it found by the app's detector (data/template_pairs.detect_all); the beat
model sees a 20 s window centred on the beat.

Bar A is unchanged (docs/template_comparator.md): normal beats called
ventricular 1% or less, at 100 bpm or more 2% or less, supraventricular 5% or
less, and ventricular beats caught above the current rule. The rule's line,
for a yes/no output: more ventricular beats caught than the current rule, with
no more normal beats called ventricular than it. This is the third look at
this val set (runs 2 and 3 were the first two), and it is written down as such.

Reads only; writes checkpoints/template_comparator/bar_a_timing.json.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from munji_ai import config as C  # noqa: E402
from munji_ai.data import preprocess as pp  # noqa: E402
from munji_ai.data import template_pairs as TP  # noqa: E402
from munji_ai.decision.decision_layer import beats_from_mask  # noqa: E402
from munji_ai.models import template_comparator as M  # noqa: E402
from munji_ai.rules import beat_match as bm  # noqa: E402

FS = C.TARGET_FS
WIN = C.window_samples("beat")          # the beat model's 20 s
SAME_BEAT_SEC = 0.05                    # a detected peak this close is the pair's own beat
LABEL_SEC = 0.15                        # the beat model's beat this close to the peak is its label
OUT = Path("checkpoints/template_comparator")


# ------------------------------------------------------------------ pieces
def combined_call(score, prev_score, next_score, beat_label, thr: float) -> tuple:
    """Ventricular or not, beat by beat, by where the beat stands (tried 29
    November, not adopted: see the docs).

    A beat alone between two beats like the patient's own (both neighbours'
    scores at or under thr) is judged by timing: the premature P wave before a
    supraventricular beat, the full pause after a PVC, the long-short cycle of
    aberrancy (Ashman). The beat model reads these from its 20 s window, so
    the beat is ventricular when the beat model says PVC. Any other beat, in a
    run or next to one, is judged by shape against the template (score over
    thr): in sustained VT no beat has normal neighbours, and timing tells
    nothing there. A missing neighbour (nan) is not "like the patient's own",
    so shape decides.

    score, prev_score, next_score: comparator scores; beat_label: the beat
    model's class for the beat ("N", "PAC", "PVC", or anything else when it
    found none). Returns (ventricular, alone), both bool arrays."""
    sc = np.asarray(score, float)
    pv = np.asarray(prev_score, float)
    nx = np.asarray(next_score, float)
    alone = (pv <= thr) & (nx <= thr)
    return np.where(alone, np.asarray(beat_label).astype(str) == "PVC", sc > thr), alone


def neighbours(peaks: np.ndarray, pk: int, fs: int = FS) -> tuple:
    """(previous peak, next peak) around pk among the detector's peaks, or -1
    where there is none. pk itself is skipped if the detector found it."""
    peaks = np.asarray(peaks, np.int64)
    if peaks.size == 0:
        return -1, -1
    i = int(np.searchsorted(peaks, pk))
    j = min(range(max(0, i - 1), min(len(peaks), i + 1)), key=lambda k: abs(peaks[k] - pk))
    if abs(int(peaks[j]) - pk) <= SAME_BEAT_SEC * fs:
        prev_i, next_i = j - 1, j + 1
    else:
        prev_i, next_i = i - 1, i
    prev = int(peaks[prev_i]) if 0 <= prev_i < len(peaks) else -1
    nxt = int(peaks[next_i]) if 0 <= next_i < len(peaks) else -1
    return prev, nxt


def wide_windows(x: np.ndarray, positions, fs: int = FS) -> tuple:
    """(windows (n, W + 2 lag), ok (n,)): the comparator's beat window around
    each position, as data/template_pairs cuts it; rows that do not fit are zero
    and not ok."""
    wpre, W, lag = TP.wide_sizes(fs)
    pos = np.asarray(positions, np.int64)
    out = np.zeros((len(pos), W + 2 * lag))
    ok = np.zeros(len(pos), bool)
    for k, p in enumerate(pos):
        lo, hi = p - wpre - lag, p - wpre + W + lag
        if p >= 0 and lo >= 0 and hi <= len(x):
            out[k] = x[lo:hi]
            ok[k] = True
    return out, ok


def label_at(mask: np.ndarray, centre_s: float, fs: int = FS) -> str:
    """The beat model's class for the beat nearest centre_s (seconds into the
    window), or "none" when it found no beat that close."""
    beats = beats_from_mask(mask, 0.0, fs)
    if not beats:
        return "none"
    t, c = min(beats, key=lambda b: abs(b[0] - centre_s))
    return c if abs(t - centre_s) <= LABEL_SEC else "none"


def beat_window_start(pk: int, n: int) -> int:
    return int(np.clip(pk - WIN // 2, 0, max(0, n - WIN)))


# ------------------------------------------------------------------ the run
def evaluate(pairs: dict, load_fn, score_fn, mask_fn, log=print) -> dict:
    """For each pair beat: its neighbours' comparator scores and the beat
    model's label. pairs: the template_pairs arrays (record, peak, pidx,
    dataset, tpl_wide); load_fn(dataset, record) -> signal; score_fn(beats,
    tpl_wide) -> scores; mask_fn(windows (n, WIN)) -> masks (n, WIN)."""
    n = len(pairs["peak"])
    prev_s, next_s = np.full(n, np.nan), np.full(n, np.nan)
    label = np.full(n, "none", dtype=object)
    by_rec = defaultdict(list)
    for i in range(n):
        by_rec[(str(pairs["dataset"][pairs["pidx"][i]]), str(pairs["record"][i]))].append(i)
    t0 = time.time()
    for k, ((ds, rec), rows) in enumerate(sorted(by_rec.items())):
        x = np.asarray(load_fn(ds, rec), float)
        peaks = TP.detect_all(x, FS)
        tpl = pairs["tpl_wide"][pairs["pidx"][rows[0]]]
        nb = np.array([neighbours(peaks, int(pairs["peak"][i])) for i in rows])
        for col, dest in ((0, prev_s), (1, next_s)):
            w, ok = wide_windows(x, nb[:, col])
            if ok.any():
                sc = np.asarray(score_fn(w[ok], tpl), float)
                dest[np.asarray(rows)[ok]] = sc
        starts = [beat_window_start(int(pairs["peak"][i]), len(x)) for i in rows]
        if len(x) >= WIN:
            X = np.stack([pp.normalize(x[s:s + WIN]) for s in starts]).astype(np.float32)
            masks = mask_fn(X)
            for r, s, m in zip(rows, starts, masks):
                label[r] = label_at(m, (int(pairs["peak"][r]) - s) / FS)
        if (k + 1) % 50 == 0 or k + 1 == len(by_rec):
            log(f"  {k + 1}/{len(by_rec)} records, {time.time() - t0:.0f} s")
    return {"prev_score": prev_s, "next_score": next_s, "label": label.astype(str)}


def report(called: dict, cls, bpm, pid, rule_called) -> tuple:
    """(lines, passed): bar A for each way of calling, the verdict for the combined."""
    from munji_ai.train import train_template_comparator as T
    g = T.groups(cls, bpm)
    rr = T.rates(rule_called, cls, bpm)
    names = {"N": "normal beats called ventricular", "N_fast": "normal beats at 100 bpm or more",
             "S": "supraventricular beats called ventricular", "V": "ventricular beats caught"}
    lines = [f"  {'':<44}" + "".join(f"{k:>22}" for k in called) + f"{'current rule':>14}"]
    for k in ("N", "N_fast", "S", "V"):
        cells = []
        for c in called.values():
            r = T.rates(c, cls, bpm)[k][0]
            lo, hi = T.boot_ci(c, g[k], pid)
            cells.append(f"{100 * r:6.2f}% ({100 * lo:.1f}-{100 * hi:.1f})")
        lines.append(f"  {names[k]:<44}" + "".join(f"{c:>22}" for c in cells) + f"{100 * rr[k][0]:>13.2f}%")
    comb = list(called.values())[-1]
    r = T.rates(comb, cls, bpm)
    ok = True
    for k, lim in T.LIMITS.items():
        good = not np.isnan(r[k][0]) and r[k][0] <= lim
        ok &= good
        lines.append(f"  combined, {names[k]}: {100 * r[k][0]:.2f}% (at most {100 * lim:.0f}%)  ->  "
                     f"{'PASS' if good else 'FAIL'}")
    better = r["V"][0] > rr["V"][0] and r["N"][0] <= rr["N"][0]
    ok &= better
    lines.append(f"  combined against the current rule: {100 * r['V'][0]:.1f}% of ventricular beats caught "
                 f"against {100 * rr['V'][0]:.1f}%, normal beats {100 * r['N'][0]:.2f}% against "
                 f"{100 * rr['N'][0]:.2f}%  ->  {'PASS' if better else 'FAIL'}")
    return lines, ok


def main(argv=None) -> int:
    import torch

    from munji_ai.data.loader import load_record
    from munji_ai.models.beat_segmenter import build, clean_mask
    from munji_ai.train import train_template_comparator as T

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", type=Path, default=C.CACHE_DIR)
    ap.add_argument("--raw", type=Path, default=C.RAW_DIR)
    ap.add_argument("--ckpt", type=Path, default=OUT / "template_comparator.pt")
    ap.add_argument("--beat-ckpt", type=Path, default=Path("checkpoints/beat_segmenter.pt"))
    ap.add_argument("--patients", type=int, default=None, help="only the first N val patients (a quick look)")
    ap.add_argument("--device", default="auto")
    a = ap.parse_args(argv)
    for p in (a.ckpt, a.beat_ckpt, a.cache / "template_pairs_val.npz"):
        if not p.exists():
            print(f"missing {p}")
            return 1
    device = T.pick_device(a.device)
    model, ck = T.load_model(a.ckpt, device)
    thr = float(ck["threshold"])
    blob = torch.load(a.beat_ckpt, map_location="cpu", weights_only=False)
    beat = build()
    beat.load_state_dict(blob["state_dict"])
    beat.to(device).eval()
    print(f"comparator {a.ckpt} (epoch {ck['epoch']}, threshold {thr:.3f}); beat model {a.beat_ckpt} "
          f"(epoch {blob.get('epoch')}); device {device}")

    raw = dict(np.load(a.cache / "template_pairs_val.npz", allow_pickle=False))
    val = T.load(a.cache / "template_pairs_val.npz")
    if a.patients:
        keep = raw["pidx"] < a.patients
        raw = {k: (v[keep] if len(v) == len(keep) else v) for k, v in raw.items()}
        val = T.take(val, keep)

    @torch.no_grad()
    def mask_fn(X):
        out = []
        for i in range(0, len(X), 64):
            out.append(clean_mask(beat(torch.from_numpy(X[i:i + 64]).to(device)).argmax(dim=1).cpu().numpy()))
        return np.concatenate(out)

    def score_fn(beats, tpl):
        return T.predict(model, M.pair_inputs(beats, tpl, FS), device)

    def load_fn(ds, rec):
        return load_record(ds, rec, a.raw).signal

    t0 = time.time()
    print(f"val: {len(np.unique(val['pid']))} patients, {len(val['y'])} beats")
    ev = evaluate(raw, load_fn, score_fn, mask_fn)
    score = T.predict(model, val["X"], device)
    combined, alone = combined_call(score, ev["prev_score"], ev["next_score"], ev["label"], thr)
    called = {"comparator": score > thr, "beat model": ev["label"] == "PVC", "combined": combined}
    rule = bm.unlike(val["shape"], val["size"])
    lines, ok = report(called, val["cls"], val["bpm"], val["pid"], rule)
    g = T.groups(val["cls"], val["bpm"])
    lines.append("  beats judged by timing (both neighbours like the patient's own): " + ", ".join(
        f"{k} {100 * alone[m].mean():.0f}%" for k, m in g.items() if m.any()))
    lines.append(f"  beat model found no beat at the peak: {100 * (ev['label'] == 'none').mean():.1f}%")
    print(f"\nBAR A WITH TIMING, Icentia11k val (threshold {thr:.3f}; third look at this val set)")
    print("\n".join(lines))
    print(f"  BAR A (combined)  ->  {'PASS' if ok else 'FAIL'}")
    (a.ckpt.parent / "bar_a_timing.json").write_text(json.dumps(
        {"passed": bool(ok), "threshold": thr, "lines": lines}, indent=1))
    print(f"\n{time.time() - t0:.0f} s")
    return 0 if ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
