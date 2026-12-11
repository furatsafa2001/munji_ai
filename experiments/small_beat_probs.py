"""Does the beat model see the beats it misses? (item 4, parts A and B, 11 Dec 2026)

    python experiments/small_beat_probs.py             # parts A and B
    python experiments/small_beat_probs.py --part a    # A only
    python experiments/small_beat_probs.py --part b    # B only

Why
---
Most false brady and pause alerts come from beats nobody counted, many of them
small. Two fixes are possible and they need different work:
- the model sees these beats but its argmax or the 60 ms rule throws them away:
  then post-processing and the probability search (Safa's Step 1) can reach
  them, with no retraining;
- the model does not see them at all: then only a new model (v4) helps.
This measures which, before anything is changed. It trains nothing and
changes nothing in the app.

Part A: beat model v3 on its own validation data
------------------------------------------------
Data: the beat cache's validation split (data/cache/beat_val.npz: patients the
model never trained on; the test split is never read), the windows exactly as
the evaluations feed them. Each labelled beat is judged once, in the window
that owns its position (the window whose centre is nearest, among the
record's windows that cover it); beats whose region touches a window edge are
left out, as in eval/hard_patients.py. Labelled beats are N, PAC and PVC
(the mask's beat regions); beats marked ignore (Q and the like) count as
labelled when the cost is measured, never as missed.

Per labelled beat:
- missed: no model beat within 150 ms (EC57), after the app's post-processing
  (argmax, runs under 15 samples dropped, one beat per run);
- peak QRS probability: the highest 1 - P(background) within the training
  mask's half-width (50 ms for N and PAC, 70 ms for PVC);
- deleted run: argmax made a non-background run shorter than 15 samples (60 ms)
  whose centre is within 150 ms of the beat, which post-processing deleted;
- size: peak to valley over +-60 ms on the model-path signal in mV, before
  normalisation (rate_engine.qrs_amplitudes_mv), read from the record.

Per patient: the patch-on QRS (template_pairs.patient_qrs_mv on the patch-on
template of the patient's first record), in two groups: under 0.5 mV, and
0.5 mV or more (config.SMALL_QRS_MV).

Printed, overall and per patient group:
- for missed beats by size (under 0.3 mV, 0.3 to 0.5 mV, 0.5 mV and over), the
  share whose peak QRS probability is 0.5 or more, 0.3 to 0.5, 0.2 to 0.3, 0.1
  to 0.2, and under 0.1, and the share with a deleted run;
- the cost of a lower threshold: for 0.5, 0.3, 0.2 and 0.1, the extra peaks
  per hour (one per run of 1 - P(background) at or over the threshold, at its
  highest sample) that lie 150 ms or more from every labelled beat and every
  model beat. Some of these may be real beats Icentia11k left unlabelled.

Part B: EDB e0112 near 59 s
---------------------------
The beat check counted a 1.27 mV movement there as a beat. The record is read
as the beat check reads it (model path, mV); the beat windows are the app's
grid (20 s every 10 s from sample 0), so 40 s and 50 s cover 59 s. Printed:
the gate's P(usable) of those windows (the app's way), the model's beats in
57 to 61 s after post-processing and after beat_check.place_and_floor with
their size and nearest label, the argmax runs there (kept or deleted), and
the per-sample probabilities around the movement. Skipped with a message when
EDB is not on the disk.

Expected answer (written 11 Dec 2026, before any run)
------------------------------------------------------
Part A:
- About 0.4% of labelled beats are missed (QRS sensitivity 0.996 on this
  split), so roughly 1,000 to 1,500 beats.
- About a third of the missed beats are under 0.5 mV, and more of them in the
  small-QRS patients.
- Of the missed beats under 0.5 mV, about half have a clear peak (peak QRS
  probability 0.2 or more, or a deleted run), and about a third are under 0.1.
- Deleted runs: 10 to 20% of the missed beats.
- Cost, extra peaks per hour: under 5 at 0.5; 10 to 30 at 0.2; over 50 at 0.1;
  higher in the small-QRS group at every threshold.
Part B:
- The movement gets a high QRS probability (over 0.5) in a run of 15 samples or
  more, so post-processing keeps it. Its probabilities look like a real
  beat's, so no probability threshold can drop it; only a check that the beat
  is alike the patient's beats can.

How the answer is read (fixed before the run)
---------------------------------------------
A missed beat has a clear peak when its peak QRS probability is 0.2 or more,
or a deleted run lies within 150 ms of it. Of the missed beats under 0.5 mV:
- half or more with a clear peak: the model sees them; the fix is
  post-processing and the probability search, no retraining (Part C measures
  benefit and risk on the false alerts and the safety cases);
- under a quarter: the model does not see them; v4 is the way (not started
  without the team's approval);
- in between: mixed, and Part C decides.

Reads only; writes checkpoints/small_beat/small_beat_probs.json.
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

FS = C.TARGET_FS
WIN = C.window_samples("beat")
STRIDE = int(round(C.WINDOW_STRIDE_SEC["beat"] * FS))
ID = C.BEAT_CLASS_ID
N, PAC, PVC, IGN = ID["N"], ID["PAC"], ID["PVC"], C.BEAT_IGNORE_ID
HALF = {c: int(round(C.QRS_HALFWIDTH_MS[k] * FS / 1000.0)) for k, c in (("N", N), ("PAC", PAC), ("PVC", PVC))}
TOL = int(0.150 * FS)                       # 150 ms (EC57): 37 samples, |d| <= 37
MIN_RUN = int(round(C.BEAT_MIN_REGION_MS * FS / 1000.0))
THRESHOLDS = (0.5, 0.3, 0.2, 0.1)
PROB_BINS = ((0.5, 9.0, "0.5 or more"), (0.3, 0.5, "0.3 to 0.5"), (0.2, 0.3, "0.2 to 0.3"),
             (0.1, 0.2, "0.1 to 0.2"), (-1.0, 0.1, "under 0.1"))
SIZE_BINS = ((0.0, 0.3, "under 0.3 mV"), (0.3, 0.5, "0.3 to 0.5 mV"), (0.5, 1e9, "0.5 mV and over"))
CLEAR = 0.2
SMALL = C.SMALL_QRS_MV
GROUPS = ("all", f"patch-on QRS under {SMALL} mV", f"patch-on QRS {SMALL} mV or more", "no patch-on template")
OUT = Path("checkpoints/small_beat")


# ------------------------------------------------------------------ pieces
def runs(mask) -> list:
    """Non-background runs [(start, end, class)] of one mask, end exclusive."""
    m = np.asarray(mask).astype(int)
    out, i, n = [], 0, len(m)
    while i < n:
        c = m[i]
        if c == 0:
            i += 1
            continue
        j = i
        while j < n and m[j] == c:
            j += 1
        out.append((i, j, c))
        i = j
    return out


def owned_spans(offsets) -> list:
    """For windows of one record at these offsets: the part of each window (in its
    own samples, [lo, hi)) whose nearest window centre is its own."""
    off = np.asarray(offsets, np.int64)
    order = np.argsort(off, kind="stable")
    cen = off[order] + WIN / 2.0
    out = [None] * len(off)
    for k, i in enumerate(order):
        lo = 0.0 if k == 0 else max(0.0, (cen[k - 1] + cen[k]) / 2.0 - off[i])
        hi = float(WIN) if k == len(order) - 1 else min(float(WIN), (cen[k] + cen[k + 1]) / 2.0 - off[i])
        out[i] = (int(np.ceil(lo)), int(np.ceil(hi)))
    return out


def peaks_over(q: np.ndarray, thr: float) -> list:
    """One peak per run of q at or over thr, at the run's highest sample."""
    over = np.asarray(q) >= thr
    out, i, n = [], 0, len(over)
    while i < n:
        if not over[i]:
            i += 1
            continue
        j = i
        while j < n and over[j]:
            j += 1
        out.append(i + int(np.argmax(q[i:j])))
        i = j
    return out


def near(pos: int, others, tol: int = TOL) -> bool:
    o = np.asarray(others, np.int64)
    return bool(o.size) and bool(np.min(np.abs(o - int(pos))) <= tol)


def window_rows(P: np.ndarray, y: np.ndarray, lo: int, hi: int) -> tuple:
    """One window: (rows for its owned labelled beats, extra peaks per threshold,
    model beats far from every label). P: (WIN, classes) probabilities."""
    from munji_ai.models.beat_segmenter import clean_mask
    from munji_ai.train.train_beat import mask_to_events

    P = np.asarray(P, float)
    q = 1.0 - P[:, 0]
    raw = P.argmax(axis=1)
    model = [int(c) for c, _ in mask_to_events(clean_mask(raw))]
    deleted = [(s + e) // 2 for s, e, _ in runs(raw) if e - s < MIN_RUN]
    regs = runs(y)
    labels = [(s + e) // 2 for s, e, _ in regs]                 # ignore-marked included
    rows = []
    for s, e, c in regs:
        cen = (s + e) // 2
        if c == IGN or s == 0 or e >= len(y) or not (lo <= cen < hi):
            continue
        h = HALF.get(int(c), HALF[N])
        rows.append({"cls": int(c), "centre": int(cen), "missed": not near(cen, model),
                     "peak": float(q[max(0, cen - h):cen + h + 1].max()),
                     "deleted": near(cen, deleted)})
    extra = {}
    for thr in THRESHOLDS:
        extra[thr] = [p for p in peaks_over(q, thr)
                      if lo <= p < hi and TOL <= p < len(q) - TOL
                      and not near(p, labels) and not near(p, model)]
    false_model = [b for b in model if lo <= b < hi and TOL <= b < len(q) - TOL and not near(b, labels)]
    return rows, extra, false_model


def prob_bin(p: float) -> str:
    for a, b, name in PROB_BINS:
        if a <= p < b:
            return name
    return PROB_BINS[-1][2]


def size_bin(mv: float) -> str:
    for a, b, name in SIZE_BINS:
        if a <= mv < b:
            return name
    return SIZE_BINS[-1][2]


def clear(r: dict) -> bool:
    return r["peak"] >= CLEAR or r["deleted"]


def group_of(qrs_mv) -> str:
    if qrs_mv is None or not np.isfinite(qrs_mv):
        return GROUPS[3]
    return GROUPS[1] if qrs_mv < SMALL else GROUPS[2]


def table(missed: list) -> list:
    """Lines: missed beats by size, the share in each probability bin, deleted and clear."""
    head = f"    {'size':<17}{'missed':>8}" + "".join(f"{n:>13}" for _, _, n in PROB_BINS) + f"{'deleted':>10}{'clear':>8}"
    out = [head]
    for _, _, sname in SIZE_BINS + ((None, None, "all sizes"),):
        rs = [r for r in missed if sname == "all sizes" or size_bin(r["size_mv"]) == sname]
        n = len(rs)
        cells = "".join(f"{(100 * sum(prob_bin(r['peak']) == b for r in rs) / n if n else float('nan')):>12.1f}%"
                        for _, _, b in PROB_BINS)
        dl = 100 * sum(r["deleted"] for r in rs) / n if n else float("nan")
        cl = 100 * sum(clear(r) for r in rs) / n if n else float("nan")
        out.append(f"    {sname:<17}{n:>8}{cells}{dl:>9.1f}%{cl:>7.1f}%")
    return out


def reading(missed: list) -> str:
    small = [r for r in missed if r["size_mv"] < 0.5]
    if not small:
        return "no missed beat under 0.5 mV: nothing to read"
    share = sum(clear(r) for r in small) / len(small)
    pct = f"{100 * share:.1f}% of {len(small)} missed beats under 0.5 mV have a clear peak"
    if share >= 0.5:
        return f"{pct} -> the model sees them: post-processing and the probability search, no retraining"
    if share < 0.25:
        return f"{pct} -> the model does not see them: v4 is the way (not started without approval)"
    return f"{pct} -> mixed: Part C decides"


# ------------------------------------------------------------------ models
def beat_probs(ckpt: Path):
    """(windows (n, WIN) float32) -> probabilities (n, WIN, classes), softmax folded in."""
    import torch

    from munji_ai.export.export_tflite import load_model
    model, ck = load_model("beat", ckpt)

    @torch.no_grad()
    def run(X):
        X = np.asarray(X, np.float32)
        return np.concatenate([model(torch.from_numpy(X[i:i + 16])).numpy() for i in range(0, len(X), 16)]) \
            if len(X) else np.zeros((0, WIN, len(C.BEAT_CLASSES)), np.float32)
    return run, ck


# ------------------------------------------------------------------ part A
def part_a(a, run) -> dict:
    from munji_ai.data import template_pairs as TP
    from munji_ai.data.loader import _patient_id, list_records, load_record
    from munji_ai.data.registry import get
    from munji_ai.data.windows import load_cache
    from munji_ai.rules.rate_engine import qrs_amplitudes_mv

    t0 = time.time()
    d = load_cache("beat", "val", a.cache)
    X, Y = d["X"], np.asarray(d["y"])
    ds = np.asarray(d["dataset"]).astype(str)
    pat = np.asarray(d["patient"]).astype(str)
    rec = np.asarray(d["record"]).astype(str)
    off = np.asarray(d["offset"]).astype(np.int64)
    print(f"PART A: beat model on its validation windows: {len(X):,} windows, {len(set(pat))} patients")

    by_rec = defaultdict(list)
    for i in range(len(X)):
        by_rec[(ds[i], rec[i])].append(i)
    rows, hours = [], defaultdict(float)
    extra = defaultdict(lambda: defaultdict(int))
    false_model = defaultdict(int)
    for k_rec, ((dk, rk), idx) in enumerate(by_rec.items()):
        spans = owned_spans(off[idx])
        P = run(X[idx])
        for j, i in enumerate(idx):
            lo, hi = spans[j]
            r_, ex, fm = window_rows(P[j], Y[i], lo, hi)
            for r in r_:
                r.update(ds=dk, rec=rk, patient=pat[i], pos=int(off[i]) + r["centre"], window=int(i))
            rows += r_
            hours[pat[i]] += (hi - lo) / FS / 3600.0
            for thr, ps in ex.items():
                extra[pat[i]][thr] += len(ps)
            false_model[pat[i]] += len(fm)
        if (k_rec + 1) % 25 == 0 or k_rec + 1 == len(by_rec):
            print(f"  {k_rec + 1}/{len(by_rec)} records, {time.time() - t0:.0f} s", flush=True)

    missed = [r for r in rows if r["missed"]]
    print(f"  labelled beats judged once: {len(rows):,}; missed (no model beat within 150 ms): "
          f"{len(missed):,} ({100 * len(missed) / max(len(rows), 1):.2f}%)", flush=True)

    # sizes from the records, and each patient's patch-on QRS from its first record
    need = sorted({(r["ds"], r["rec"]) for r in missed})
    names_of = {}
    first_of = {}
    for p in sorted(set(pat)):
        dk = ds[pat == p][0]
        if dk not in names_of:
            try:
                names_of[dk] = list_records(dk, a.raw)
            except FileNotFoundError:
                names_of[dk] = []
        own = sorted(n for n in names_of[dk] if _patient_id(get(dk), n) == p)
        first_of[p] = (dk, own[0]) if own else None
    to_read = sorted(set(need) | {v for v in first_of.values() if v})
    print(f"  reading {len(to_read)} records for sizes and patch-on templates ...", flush=True)
    size_at, qrs_of, unread, misaligned = {}, {}, [], []
    firsts = {v: p for p, v in first_of.items() if v}
    for k, (dk, rk) in enumerate(to_read):
        try:
            r = load_record(dk, rk, a.raw)
        except (FileNotFoundError, OSError) as e:
            unread.append(f"{dk}/{rk}")
            print(f"  {dk}/{rk}: NOT READ ({type(e).__name__})")
            continue
        x = np.asarray(r.signal, float)
        if (dk, rk) in need:
            w0 = by_rec[(dk, rk)][0]
            seg = x[off[w0]:off[w0] + WIN]
            if len(seg) != WIN or np.max(np.abs(pp.normalize(seg) - X[w0].astype(float))) > 0.05:
                misaligned.append(f"{dk}/{rk}")
            else:
                pos = [m["pos"] for m in missed if m["ds"] == dk and m["rec"] == rk]
                for p_, v in zip(pos, qrs_amplitudes_mv(x, np.asarray(pos, np.int64), FS)):
                    size_at[(dk, rk, p_)] = float(v)
        if (dk, rk) in firsts:
            _, wide = TP.make_template(r, FS)
            qrs_of[firsts[(dk, rk)]] = TP.patient_qrs_mv(wide, FS)
        if (k + 1) % 25 == 0:
            print(f"  {k + 1}/{len(to_read)} records, {time.time() - t0:.0f} s", flush=True)
    for m in missed:
        m["size_mv"] = size_at.get((m["ds"], m["rec"], m["pos"]), float("nan"))
        m["group"] = group_of(qrs_of.get(m["patient"]))
    sized = [m for m in missed if np.isfinite(m["size_mv"])]
    group_p = {p: group_of(qrs_of.get(p)) for p in set(pat)}

    out = {"windows": int(len(X)), "judged": len(rows), "missed": len(missed), "sized": len(sized),
           "unread": unread, "misaligned": misaligned, "groups": {}}
    for g in GROUPS:
        pats = [p for p in set(pat) if g == "all" or group_p[p] == g]
        if not pats:
            continue
        ms = [m for m in sized if g == "all" or m["group"] == g]
        judged = sum(1 for r in rows if g == "all" or group_p[r["patient"]] == g)
        h = sum(hours[p] for p in pats)
        print(f"\n  {g.upper()}: {len(pats)} patients, {h:.1f} h, {judged:,} labelled beats, "
              f"{sum(1 for m in missed if g == 'all' or m['group'] == g):,} missed")
        print("  missed beats by size: share of each by peak QRS probability (1 - P(background)) "
              "within the mask half-width")
        lines = table(ms)
        print("\n".join(lines))
        cost = {thr: sum(extra[p][thr] for p in pats) / h if h else float("nan") for thr in THRESHOLDS}
        fm = sum(false_model[p] for p in pats) / h if h else float("nan")
        print("  cost: extra peaks per hour, 150 ms or more from every labelled beat and every model beat "
              "(some may be real beats left unlabelled)")
        print("    " + "   ".join(f"at {thr}: {cost[thr]:.1f}" for thr in THRESHOLDS)
              + f"   (the model's own beats far from labels today: {fm:.1f} per hour)")
        rd = reading(ms)
        print(f"  reading: {rd}")
        out["groups"][g] = {"patients": len(pats), "hours": h, "judged": judged, "missed_sized": len(ms),
                            "table": lines, "extra_per_hour": {str(k): v for k, v in cost.items()},
                            "model_far_per_hour": fm, "reading": rd}
    if unread:
        print(f"\nWARNING: {len(unread)} records not read. Check the data drive is connected.")
    if misaligned:
        print(f"WARNING: {len(misaligned)} records did not match the cache's windows; their beats have no size: "
              + ", ".join(misaligned[:10]))
    out["missed_beats"] = [{k: m[k] for k in ("ds", "rec", "patient", "pos", "cls", "peak", "deleted",
                                               "size_mv", "group")} for m in missed]
    print(f"  part A: {time.time() - t0:.0f} s")
    return out


# ------------------------------------------------------------------ part B
def part_b(a, run) -> dict:
    from munji_ai.data.loader import dataset_dir, load_record
    from munji_ai.data.registry import get
    from munji_ai.eval.gated_beat import gate_scores
    from munji_ai.models.beat_segmenter import clean_mask
    from munji_ai.rules.beat_check import place_and_floor
    from munji_ai.rules.rate_engine import qrs_amplitudes_mv
    from munji_ai.train.train_beat import mask_to_events

    print("\nPART B: EDB e0112 near 59 s")
    d = dataset_dir(get("edb"), a.raw)
    if not d.exists() or not list(d.rglob("e0112.hea")):
        print(f"  EDB e0112 is not on the disk ({d}): part B skipped")
        return {"skipped": "EDB e0112 not on disk"}
    r = load_record("edb", "e0112", a.raw)
    x = np.asarray(r.signal, float)
    lab = np.sort(np.concatenate([np.asarray(r.beat_samples, np.int64),
                                  np.asarray(r.ignore_samples, np.int64)]))
    shown = np.asarray(r.beat_samples, np.int64)
    sym = np.asarray(r.beat_symbols)
    starts = [s for s in range(0, len(x) - WIN + 1, STRIDE) if s <= int(59 * FS) < s + WIN]
    W = np.stack([pp.normalize(x[s:s + WIN]) for s in starts]).astype(np.float32)
    P = run(W)
    p_use = gate_scores(W, a.gate_ckpt, renormalize=True) if a.gate_ckpt.exists() else None
    lo_t, hi_t = int(57 * FS), int(61 * FS)
    near_lab = (shown >= int(55 * FS)) & (shown < int(63 * FS))
    print("  labels 55 to 63 s: " + ", ".join(f"{s / FS:.2f} {y}" for s, y in zip(shown[near_lab], sym[near_lab])))
    out = {"windows": []}
    target = None
    for s, Pw, k in zip(starts, P, range(len(starts))):
        raw = Pw.argmax(axis=1)
        ev = [(s + int(c), str(cl)) for c, cl in mask_to_events(clean_mask(raw))]
        ev = [e for e in ev if lo_t <= e[0] < hi_t]
        placed = place_and_floor(x, [e[0] for e in ev], FS)
        amps = qrs_amplitudes_mv(x, placed, FS) if len(placed) else np.zeros(0)
        gate = "no gate checkpoint" if p_use is None else \
            f"P(usable) {', '.join(f'{v:.3f}' for v in p_use[k])}, mean {p_use[k].mean():.3f} " \
            f"({'passed' if p_use[k].mean() >= C.GATE_MIN_P['morphology'] else 'refused'})"
        print(f"\n  window {s / FS:.0f} to {(s + WIN) / FS:.0f} s: {gate}")
        print("    model beats 57 to 61 s (centre, class):  " + ", ".join(f"{c / FS:.3f} {cl}" for c, cl in ev))
        print("    after place_and_floor (R, size mV, nearest label ms):  "
              + ", ".join(f"{p / FS:.3f} {v:.2f} {int(np.min(np.abs(lab - p)) * 1000 / FS) if lab.size else -1}"
                          for p, v in zip(placed, amps)))
        rr = [(s + a_, s + b_, int(c)) for a_, b_, c in runs(raw) if lo_t <= s + (a_ + b_) // 2 < hi_t]
        print("    argmax runs 57 to 61 s (start s, samples, class, kept):  "
              + ", ".join(f"{a_ / FS:.3f} {b_ - a_} {C.BEAT_CLASSES[c]} {'kept' if b_ - a_ >= MIN_RUN else 'DELETED'}"
                          for a_, b_, c in rr))
        far = [(p, v) for p, v in zip(placed, amps) if not lab.size or np.min(np.abs(lab - p)) > TOL]
        cand = far or list(zip(placed, amps))
        if cand and target is None:
            target = max(cand, key=lambda t: t[1])
        out["windows"].append({"start_s": s / FS, "beats": [[c / FS, cl] for c, cl in ev],
                               "placed": [[int(p), float(v)] for p, v in zip(placed, amps)],
                               "runs": [[a_ / FS, b_ - a_, C.BEAT_CLASSES[c]] for a_, b_, c in rr],
                               "p_usable": None if p_use is None else [float(v) for v in p_use[k]]})
    if target is None:
        seg = x[lo_t:hi_t]
        t_p = lo_t + int(np.argmax(np.abs(seg - np.median(seg))))
        t_v = float(qrs_amplitudes_mv(x, np.array([t_p]), FS)[0])
        print(f"\n  no model beat in 57 to 61 s; the largest deflection there is used: {t_p / FS:.3f} s")
    else:
        t_p, t_v = int(target[0]), float(target[1])
    print(f"\n  the movement: R at {t_p / FS:.3f} s, {t_v:.2f} mV peak to valley "
          f"({'no label within 150 ms' if not lab.size or np.min(np.abs(lab - t_p)) > TOL else 'a label within 150 ms'})")
    out["movement"] = {"r_s": t_p / FS, "size_mv": t_v}
    for s, Pw in zip(starts, P):
        lo, hi = max(0, t_p - s - 50), min(WIN, t_p - s + 51)
        if lo >= hi:
            continue
        print(f"\n  window {s / FS:.0f} s, per sample around it (every 2 samples):")
        print(f"    {'time s':>8}{'mV':>8}{'P(bg)':>8}{'P(N)':>8}{'P(PAC)':>8}{'P(PVC)':>8}{'QRS':>7}  argmax")
        for i in range(lo, hi, 2):
            p = Pw[i]
            print(f"    {(s + i) / FS:>8.3f}{x[s + i]:>8.3f}{p[0]:>8.3f}{p[1]:>8.3f}{p[2]:>8.3f}{p[3]:>8.3f}"
                  f"{1 - p[0]:>7.3f}  {C.BEAT_CLASSES[int(p.argmax())]}")
    return out


# ------------------------------------------------------------------ main
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--part", choices=("a", "b", "all"), default="all")
    ap.add_argument("--cache", type=Path, default=C.CACHE_DIR)
    ap.add_argument("--raw", type=Path, default=C.RAW_DIR)
    ap.add_argument("--ckpt", type=Path, default=Path("checkpoints/beat_segmenter.pt"))
    ap.add_argument("--gate-ckpt", type=Path, default=Path("checkpoints/quality_gate.pt"))
    a = ap.parse_args(argv)
    t0 = time.time()
    if not a.ckpt.exists():
        print(f"no beat model at {a.ckpt}")
        return 1
    run, ck = beat_probs(a.ckpt)
    print(f"beat model {a.ckpt} (epoch {ck.get('epoch')}, val beat F1 {ck.get('val_beat_f1')})")
    out = {"checkpoint": str(a.ckpt), "epoch": ck.get("epoch")}
    if a.part in ("a", "all"):
        out["part_a"] = part_a(a, run)
    if a.part in ("b", "all"):
        out["part_b"] = part_b(a, run)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "small_beat_probs.json").write_text(json.dumps(out, indent=1, default=float))
    print(f"\nwrote {OUT / 'small_beat_probs.json'}. {time.time() - t0:.0f} s. The test split was not opened.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
