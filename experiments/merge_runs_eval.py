"""Beat extraction: join touching beat classes before the 60 ms rule? (11 Dec 2026, before Part C)

    python experiments/merge_runs_eval.py

Why
---
experiments/small_beat_probs.py (11 Dec) found that 50.3% of the beats the model misses on its validation data,
and 69.3% of the missed beats of 0.5 mV or more, had a short argmax run within 150 ms that post-processing deleted:
the model found them, and the extraction threw them away. Today's extraction (models/beat_segmenter.clean_mask,
then train_beat.mask_to_events) cuts the argmax into runs of ONE class and drops every run under 15 samples (60 ms).
A QRS whose argmax flips between two classes (N then PAC, say) becomes two short runs, both dropped, though the
model called every sample of it a beat. Hypothesis, measured here, not assumed.

The 60 ms rule is there for a reason: it raised the beat F1 from 0.793 to 0.846 and PVC precision from 0.798 to
0.934 (beat model work, Nov 2026). The candidate keeps it, applied to the joined run:

    now    argmax per sample; runs of one class; runs under 15 samples dropped; one beat per run at
           (first + end) // 2, of the run's class (v3 as deployed)
    merge  argmax per sample; runs of touching non-background samples, whatever their class; runs under 15
           samples dropped; one beat per run at (first + end) // 2, of the class whose probability summed over
           the run is highest

Data: the beat cache's validation split (patients the model never trained on; the test split is never read), the
windows exactly as the evaluations feed them, the model run once and both extractions read from the same
probabilities.

Two questions
-------------
  benefit  of the beats today's extraction misses (judged once each, in the window that owns it, as
           small_beat_probs.py: no model beat within 150 ms), how many merge brings back (a merge beat within
           150 ms), and how many of those were one beat split between classes (the joined run holds two classes
           or more). By size and by patch-on QRS group, read from small_beat_probs.py's output when it is there.
  cost     model beats 150 ms or more from every labelled beat (ignore-marked ones included), counted once in the
           part of each window that owns them, per hour: today and with merge.

Pass bars (fixed before the run), merge against now on the whole validation split
--------------------------------------------------------------------------------
  A. QRS sensitivity higher (train_beat.beat_scores, 150 ms, one to one, as v3's numbers were measured).
  B. Beats far from every label not more per hour (the cost above, all patients).
  C. PVC and PAC within v3: sensitivity and precision of each not lower than now's by more than 0.005, and the
     beat macro F1 not lower.
  All three pass: merge goes into Part C's run as a version (team decision, 11 Dec); it does not go into the app
  until that run passes and the team agrees. If it goes in later: regenerate exports/beat_segmenter_golden.json
  and exports/beat_path_raw_golden.json, change step 3 in the beat model card, and port the beat extraction to
  Dart only then. Any bar fails: merge stays off, and Part C runs without it.

Expected answer (written 11 Dec 2026, before any run)
------------------------------------------------------
  - now reproduces v3's validation numbers (macro F1 0.897, QRS sensitivity 0.996).
  - benefit: about 40% of the 1,075 missed beats come back, most of them split between classes; more of the
    beats of 0.5 mV or more (about 60%) than of the small ones (about 25%).
  - cost: beats far from labels within 1 per hour of now overall; 1 to 5 per hour more in the small-QRS
    patients.
  - A passes (QRS sensitivity about 0.997); C passes; B is the one in doubt.

Result (run 11 Dec 2026 on Furat's machine, 440 s; the test split was not opened)
--------------------------------------------------------------------------------
  - now reproduced v3: macro F1 0.8968, QRS 0.9960 / 0.9953, PVC 0.8335 / 0.9504, PAC 0.8059 / 0.8313.
  - benefit: 290 of the 1,075 missed beats came back (27.0%), every one a beat split between classes.
    0.5 mV or more: 256 of 472 (54.2%); 0.3 to 0.5 mV: 23 of 256 (9.0%); under 0.3 mV: 11 of 347 (3.2%).
    Patients with patch-on QRS under 0.5 mV: 28 of 577 (4.9%); 0.5 mV or more: 246 of 424 (58.0%).
  - cost: beats far from every label per hour 16.15 -> 16.23 overall (about 6 beats in 79.3 h);
    53.12 -> 53.39 in the small-QRS patients; 5.75 -> 5.82 in the others.
  - A PASS (QRS sensitivity 0.9960 -> 0.9970). B FAIL (16.15 -> 16.23). C PASS (PAC sens 0.8059 -> 0.8047,
    prec 0.8313 -> 0.8345; PVC sens 0.8335 -> 0.8394, prec 0.9504 -> 0.9467; macro F1 0.8968 -> 0.8977).
    PVC: 124 more found, 80 more false (912 -> 992).
  - Verdict by the rule above: merge stays off; Part C runs without it. Nothing in the app changed: today's
    extraction, the goldens and the model cards are as they were.
  - Reading: merge fixes split beats, which are mostly large ones in large-QRS patients (who miss 0.16% of
    beats). It does not reach the small beats of the small-QRS patients behind the false pauses: their deleted
    runs are of one class, or stay under 60 ms when joined.
  - Going back to merge later is a new decision, with a new bar written first (for example the extra beats
    judged by judge_local or by eye) and a run on new data. Not now.

Reads only; writes checkpoints/small_beat/merge_runs_eval.json.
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
sys.path.insert(0, str(Path(__file__).resolve().parent))

from munji_ai import config as C  # noqa: E402

import small_beat_probs as S  # noqa: E402

FS = C.TARGET_FS
WIN = S.WIN
MIN_RUN = S.MIN_RUN
TOL = S.TOL
IGN = C.BEAT_IGNORE_ID
CLASS_TOL = 0.005                                  # bar C
OUT = Path("checkpoints/small_beat")
PART_A = OUT / "small_beat_probs.json"
STATS = (("QRS (any beat)", "sensitivity"), ("QRS (any beat)", "precision"), ("N", "sensitivity"),
         ("N", "precision"), ("PAC", "sensitivity"), ("PAC", "precision"), ("PVC", "sensitivity"),
         ("PVC", "precision"))


# ------------------------------------------------------------------ the two extractions
def now_mask(P: np.ndarray) -> np.ndarray:
    """v3 as deployed: argmax, then clean_mask (runs of one class under 15 samples dropped)."""
    from munji_ai.models.beat_segmenter import clean_mask
    return np.asarray(clean_mask(np.asarray(P).argmax(axis=-1))).astype(np.uint8)


def merge_mask(P: np.ndarray) -> np.ndarray:
    """The candidate: touching non-background samples form one run whatever their class; runs under MIN_RUN
    dropped; the run painted with the class whose probability summed over it is highest. P: (WIN, classes)."""
    P = np.asarray(P, float)
    raw = P.argmax(axis=-1)
    out = np.zeros(len(raw), np.uint8)
    on = raw != 0
    i, n = 0, len(raw)
    while i < n:
        if not on[i]:
            i += 1
            continue
        j = i
        while j < n and on[j]:
            j += 1
        if j - i >= MIN_RUN:
            out[i:j] = 1 + int(np.argmax(P[i:j, 1:].sum(axis=0)))
        i = j
    return out


def joined_runs(P: np.ndarray) -> list:
    """Runs of touching non-background argmax samples: (start, end, number of classes in it)."""
    raw = np.asarray(P).argmax(axis=-1)
    out, i, n = [], 0, len(raw)
    while i < n:
        if raw[i] == 0:
            i += 1
            continue
        j = i
        while j < n and raw[j] != 0:
            j += 1
        out.append((i, j, len(set(raw[i:j].tolist()))))
        i = j
    return out


def centres(mask) -> list:
    from munji_ai.train.train_beat import mask_to_events
    return [int(c) for c, _ in mask_to_events(np.asarray(mask))]


def far_beats(beats, labels, lo: int, hi: int) -> int:
    """Beats in the owned part [lo, hi), away from the window edges, 150 ms or more from every label."""
    return sum(1 for b in beats if lo <= b < hi and TOL <= b < WIN - TOL and not S.near(b, labels))


def patient_groups(pat, ds, raw: Path) -> tuple:
    """Each patient's group by the patch-on QRS (small_beat_probs.group_of), from the template of its first record,
    as small_beat_probs.py makes it; and the records not read."""
    from munji_ai.data import template_pairs as TP
    from munji_ai.data.loader import _patient_id, list_records, load_record
    from munji_ai.data.registry import get

    names_of, out, unread = {}, {}, []
    for p in sorted(set(pat)):
        dk = str(ds[pat == p][0])
        if dk not in names_of:
            try:
                names_of[dk] = list_records(dk, raw)
            except FileNotFoundError:
                names_of[dk] = []
        own = sorted(n for n in names_of[dk] if _patient_id(get(dk), n) == p)
        if not own:
            out[p] = S.group_of(None)
            unread.append(f"{dk}/{p}")
            continue
        try:
            _, wide = TP.make_template(load_record(dk, own[0], raw), FS)
            out[p] = S.group_of(TP.patient_qrs_mv(wide, FS))
        except (FileNotFoundError, OSError):
            out[p] = S.group_of(None)
            unread.append(f"{dk}/{own[0]}")
    return out, unread


def counts(score: dict, key: str) -> tuple:
    """(tp, fn, fp) of one row of train_beat.beat_scores, from its sensitivity, precision and support."""
    r = score["per_class"][key]
    sup = int(r["support"])
    tp = int(round(r["sensitivity"] * sup)) if sup else 0
    fp = int(round(tp / r["precision"] - tp)) if r["precision"] and not np.isnan(r["precision"]) else 0
    return tp, sup - tp, fp


def bars(s_now: dict, s_merge: dict, far_now: float, far_merge: float) -> dict:
    """A, B and C (docstring) -> {bar: (passed, line)}."""
    q0 = s_now["per_class"]["QRS (any beat)"]["sensitivity"]
    q1 = s_merge["per_class"]["QRS (any beat)"]["sensitivity"]
    out = {"A": (q1 > q0, f"QRS sensitivity {q0:.4f} -> {q1:.4f}"),
           "B": (far_merge <= far_now, f"beats far from every label per hour {far_now:.2f} -> {far_merge:.2f}")}
    worst, lines = True, []
    for cls in ("PAC", "PVC"):
        for stat in ("sensitivity", "precision"):
            a, b = s_now["per_class"][cls][stat], s_merge["per_class"][cls][stat]
            ok = b >= a - CLASS_TOL
            worst &= ok
            lines.append(f"{cls} {stat[:4]} {a:.4f} -> {b:.4f}{'' if ok else ' (lower by more than 0.005)'}")
    f0, f1 = s_now["macro_f1"], s_merge["macro_f1"]
    worst &= f1 >= f0
    lines.append(f"macro F1 {f0:.4f} -> {f1:.4f}")
    out["C"] = (worst, "; ".join(lines))
    return out


# ------------------------------------------------------------------ main
def main(argv=None) -> int:
    from munji_ai.data.windows import load_cache
    from munji_ai.train.train_beat import beat_scores

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", type=Path, default=C.CACHE_DIR)
    ap.add_argument("--ckpt", type=Path, default=Path("checkpoints/beat_segmenter.pt"))
    ap.add_argument("--raw", type=Path, default=C.RAW_DIR)
    a = ap.parse_args(argv)
    t0 = time.time()
    if not a.ckpt.exists():
        print(f"no beat model at {a.ckpt}")
        return 1
    run, ck = S.beat_probs(a.ckpt)
    print("BEAT EXTRACTION: JOIN TOUCHING CLASSES BEFORE THE 60 ms RULE (now against merge)")
    print(f"beat model {a.ckpt} (epoch {ck.get('epoch')}, val beat F1 {ck.get('val_beat_f1')})")

    d = load_cache("beat", "val", a.cache)
    X, Y = d["X"], np.asarray(d["y"])
    ds = np.asarray(d["dataset"]).astype(str)
    pat = np.asarray(d["patient"]).astype(str)
    rec = np.asarray(d["record"]).astype(str)
    off = np.asarray(d["offset"]).astype(np.int64)
    print(f"validation windows {len(X):,}, {len(set(pat))} patients")

    prior = {}
    if PART_A.exists():
        js = json.loads(PART_A.read_text())
        for m in js.get("part_a", {}).get("missed_beats", []):
            prior[(m["ds"], m["rec"], int(m["pos"]))] = m
    print(f"small_beat_probs.py's missed beats, for their sizes: {len(prior) if prior else 'not found'}")
    print("patch-on QRS of every patient (first record's template) ...", flush=True)
    group_of, unread = patient_groups(pat, ds, a.raw)
    if unread:
        print(f"WARNING: {len(unread)} first records not read, those patients have no group: "
              + ", ".join(unread[:8]) + ". Check the data drive is connected.")

    by_rec = defaultdict(list)
    for i in range(len(X)):
        by_rec[(ds[i], rec[i])].append(i)
    M_now = np.zeros(Y.shape, np.uint8)
    M_merge = np.zeros(Y.shape, np.uint8)
    missed, hours = [], defaultdict(float)
    far = {"now": defaultdict(int), "merge": defaultdict(int)}
    for k, ((dk, rk), idx) in enumerate(by_rec.items()):
        spans = S.owned_spans(off[idx])
        P = run(X[idx])
        for j, i in enumerate(idx):
            lo, hi = spans[j]
            mn, mm = now_mask(P[j]), merge_mask(P[j])
            M_now[i], M_merge[i] = mn, mm
            cn, cm = centres(mn), centres(mm)
            regs = S.runs(Y[i])
            labels = [(s + e) // 2 for s, e, _ in regs]
            hours[pat[i]] += (hi - lo) / FS / 3600.0
            far["now"][pat[i]] += far_beats(cn, labels, lo, hi)
            far["merge"][pat[i]] += far_beats(cm, labels, lo, hi)
            jr = joined_runs(P[j])
            for s, e, c in regs:
                cen = (s + e) // 2
                if c == IGN or s == 0 or e >= WIN or not (lo <= cen < hi) or S.near(cen, cn):
                    continue
                back = S.near(cen, cm)
                split = any(rs <= cen + TOL and re_ > cen - TOL and n_cls >= 2 and re_ - rs >= MIN_RUN
                            for rs, re_, n_cls in jr)
                info = prior.get((dk, rk, int(off[i]) + cen), {})
                missed.append({"patient": pat[i], "back": back, "split": bool(back and split),
                               "size_mv": float(info.get("size_mv", float("nan"))),
                               "group": group_of[pat[i]]})
        if (k + 1) % 50 == 0 or k + 1 == len(by_rec):
            print(f"  {k + 1}/{len(by_rec)} records, {time.time() - t0:.0f} s", flush=True)

    s_now, s_merge = beat_scores(Y, M_now), beat_scores(Y, M_merge)
    h_all = sum(hours.values())
    f_now = sum(far["now"].values()) / h_all
    f_merge = sum(far["merge"].values()) / h_all

    print("\nSCORES (train_beat.beat_scores: every window, 150 ms, one to one; v3 reported macro F1 0.897)")
    print(f"  {'':<28}{'now':>10}{'merge':>10}")
    for key, stat in STATS:
        print(f"  {key + ' ' + stat[:4]:<28}{s_now['per_class'][key][stat]:>10.4f}{s_merge['per_class'][key][stat]:>10.4f}")
    print(f"  {'macro F1 (beats)':<28}{s_now['macro_f1']:>10.4f}{s_merge['macro_f1']:>10.4f}")
    for key in ("QRS (any beat)", "PVC", "PAC"):
        tp0, fn0, fp0 = counts(s_now, key)
        tp1, fn1, fp1 = counts(s_merge, key)
        print(f"  {key:<28} found {tp0:,} -> {tp1:,}, missed {fn0:,} -> {fn1:,}, false {fp0:,} -> {fp1:,}")

    print(f"\nBENEFIT: today's missed beats (each once, owned window): {len(missed):,}"
          + (f" (small_beat_probs.py: {len(prior):,})" if prior else ""))
    print(f"  {'':<22}{'missed':>8}{'back':>8}{'share':>8}{'split':>8}")

    def row(name, ms):
        n = len(ms)
        b = sum(m["back"] for m in ms)
        sp = sum(m["split"] for m in ms)
        print(f"  {name:<22}{n:>8}{b:>8}{(100 * b / n if n else float('nan')):>7.1f}%{sp:>8}")
        return {"missed": n, "back": b, "split": sp}
    benefit = {"all": row("all", missed)}
    for _, _, name in S.SIZE_BINS:
        benefit[name] = row(name, [m for m in missed if np.isfinite(m["size_mv"]) and S.size_bin(m["size_mv"]) == name])
    benefit["size unknown"] = row("size unknown", [m for m in missed if not np.isfinite(m["size_mv"])])
    for g in S.GROUPS[1:]:
        benefit[g] = row(g.replace("patch-on QRS ", "QRS "), [m for m in missed if m["group"] == g])

    print("\nCOST: model beats 150 ms or more from every labelled beat, per hour")
    cost = {"all": (f_now, f_merge)}
    print(f"  {'all patients':<36}{f_now:>8.2f} -> {f_merge:.2f}   ({h_all:.1f} h)")
    for g in S.GROUPS[1:]:
        ps = [p for p in hours if group_of.get(p) == g]
        h = sum(hours[p] for p in ps)
        if h:
            a0 = sum(far["now"][p] for p in ps) / h
            a1 = sum(far["merge"][p] for p in ps) / h
            cost[g] = (a0, a1)
            print(f"  {g:<36}{a0:>8.2f} -> {a1:.2f}   ({len(ps)} patients, {h:.1f} h)")

    b = bars(s_now, s_merge, f_now, f_merge)
    print("\nBARS (fixed before the run)")
    for k2, (ok, line) in b.items():
        print(f"  {k2}. {'PASS' if ok else 'FAIL'}  {line}")
    passed = all(ok for ok, _ in b.values())
    print("  -> merge goes into Part C's run as a version (not into the app)" if passed
          else "  -> merge stays off; Part C runs without it")

    OUT.mkdir(parents=True, exist_ok=True)
    out = {"scores": {"now": s_now, "merge": s_merge}, "benefit": benefit,
           "cost_per_hour": {k2: list(v) for k2, v in cost.items()}, "hours": h_all,
           "bars": {k2: {"passed": bool(ok), "line": line} for k2, (ok, line) in b.items()}, "passed": passed}
    (OUT / "merge_runs_eval.json").write_text(json.dumps(out, indent=1, default=float))
    print(f"\nwrote {OUT / 'merge_runs_eval.json'}. {time.time() - t0:.0f} s. The test split was not opened.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
