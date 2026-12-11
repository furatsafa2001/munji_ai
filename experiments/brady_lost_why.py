"""Why the alert-level beat check lost labelled brady alerts: is each one real, and why did the beat model not give it?
It reads only: it changes nothing in the app and judges nothing in it.

    caffeinate -i python experiments/brady_lost_why.py
    python experiments/brady_lost_why.py --records p04085_s00          # a quick look, not judged

Why. beat_check_level.py (run 4 to 5 Dec 2026) failed on its bar D: the alert-level check lost 11 labelled brady
alerts that ours alone matched, 10 on the new Icentia11k patients (p04085_s00, p05337_s00, p05867_s00, p06651_s00,
p07613_s00, p10834_s00) and 1 on EDB (e0112). They were judged by the labels only, and about 90% of Icentia11k's
labelled rate alerts are not events (rate_alert_why.py). If the 11 are label errors, the check lost nothing real
while it halved the false brady alerts on the new Icentia11k patients (603 to 279); if any is a real brady, the
check is unsafe as it stands.

The records. Those of checkpoints/beat_check/beat_check_level.json where the check matched fewer labelled brady
alerts than ours alone. Each runs exactly as beat_check_level.py ran it, with its own code (the gate as deployed,
leads on, the same windows, the same beat model), and its counts must equal the stored ones (bar A). A record whose
patient is in the test split is refused before anything is read.

What is measured for each lost alert (a labelled brady alert ours matches and the check does not), in its 40 s
window:
  - the slowest rate held 30 s (the alert's measure) by the labels, by ours, and by the beat model's beats;
  - the beat model's extra beats (no labelled beat within 150 ms, EC57), each sorted, in this order:
      T wave   after a labelled beat by no more than the longest normal QT at that interval, 0.46 s + 0.154 (RR - 1) s,
               RR the labelled interval it falls in: the Framingham linear QT correction (Sagie 1992,
               doi:10.1016/0002-9149(92)90562-d) with QTc 460 ms, the upper limit of normal for women in the
               AHA/ACCF/HRS 2009 statement (doi:10.1161/CIRCULATIONAHA.108.191096). The longer of the two sexes'
               limits, so a late T wave is not taken for a beat.
      beat     otherwise, when its shape is alike the labelled beats': a correlation of 0.90 or more with their median
               beat (beat_match.ALIKE_C), size left out, so a small beat nobody labelled still counts
      unlike   otherwise (a P wave, noise, or a beat of another shape)
      edge     too near the window's edge to measure its shape
  - size05_real_eval.is_real, the real-alert test of earlier runs. It looks for beats ours found and nobody
    labelled; here ours sent the alert, so ours missed the same beats as the labels and the test cannot see them.
    Reported, not used.
  - the windows ending within 30 s of it where ours had an alerting brady finding the gate let count, and how many
    of them the check dropped.

The sort of each lost alert, fixed before running, in this order:
  other: not covered              the beat model did not cover the window whole
  other: the beat model gives it  its beats give an alerting brady in this window
  other: no shared shape          fewer than 6 labelled beats measured (beat_match.CAL_MIN_BEATS), or their median
                                  correlation with their median beat under 0.90: the shape test cannot be trusted
  labels missed beats             the labels and the extra beats sorted "beat" give no alerting brady: beats nobody
                                  labelled lift the rate to 40 or more, the brady is not real
  non-beats counted               otherwise, when the labels and every extra beat give no alerting brady: T waves,
                                  P waves or noise lifted the beat model's rate, a real brady may be lost
  other: the beat model missed beats   otherwise
The pictures (one per lost alert) are then looked at by eye; where the eye and the sort disagree, both are reported.

Expected (written before the run):
  - Icentia11k (10): at least 7 "labels missed beats". About 90% of its labelled rate alerts are not events, and 13
    of the 14 labelled brady alerts ours missed on the new patients had beats nobody labelled (alerts_left.py).
  - e0112 (EDB, beats reviewed by experts): "non-beats counted", T waves most likely (EDB is the ST-T database).
  - So the check stays rejected, because of e0112.

What follows (fixed before running):
  - every lost alert "labels missed beats", or all but one with that one "other": the check lost only label errors.
    Next, to be proposed and not run here: a new evaluation of the alert-level check judged on real alerts only, with
    built true bradycardias with tall T waves.
  - any "non-beats counted": a real brady may be lost and the check stays rejected. Next: why the beat model counts
    non-beats in slow rhythms, before any new rule.
  - otherwise: undecided; the pictures are read together.

Bars on the run itself (the sort is printed either way, marked when one fails):
  A. reproduced: each record's counts equal those in beat_check_level.json;
  B. the beat model ran on every record without an error.

Writes checkpoints/beat_check/brady_lost_why/ (brady_lost_why.json and one picture per lost alert).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import beat_check_eval as BC  # noqa: E402
import beat_check_level as LV  # noqa: E402  (its import sets beat_check_eval's candidates, as in its run)
import beat_check_more as BM  # noqa: E402
import size05_real_eval as S5  # noqa: E402

from munji_ai import config as C  # noqa: E402
from munji_ai.rules import beat_match as MT  # noqa: E402

FS = C.TARGET_FS
WIN = int(C.RULES_WINDOW_SEC * FS)
OURS, CHECK, LEVEL = LV.OURS, LV.CHECK, LV.LEVEL
FAMILY = "brady"
OUT = BC.OUT / "brady_lost_why"
OUT_FILE = "brady_lost_why.json"
RESULTS = BC.OUT / LV.OUT_FILE
TAGS = {"icentia_new": "icentia11k", "edb": "edb", "fantasia": "fantasia"}
QT_AT_1S = 0.46                  # s: QTc upper limit of normal, women (AHA/ACCF/HRS 2009)
QT_SLOPE = 0.154                 # Framingham linear QT correction: QT = QTc - 0.154 (1 - RR) (Sagie 1992)
MIN_SHAPED = MT.CAL_MIN_BEATS    # labelled beats needed for their median beat
SORTS = ("beat", "T wave", "unlike", "edge")
LETTER = {"beat": "B", "T wave": "T", "unlike": "U", "edge": "E"}
MISSED, NON_BEATS = "labels missed beats", "non-beats counted"
SAME_KEYS = ("windows", "whole", "held", "labelled", "cand")
ROW_SEC = 10.0


# ------------------------------------------------------------------ the sorting (pure, so it can be tested)
def qt_max(rr_sec: float) -> float:
    """The longest normal QT (s) at an RR interval of rr_sec: QTc 460 ms by the Framingham linear correction."""
    return QT_AT_1S + QT_SLOPE * (float(rr_sec) - 1.0)


def t_wave_position(extra, ann, fs: int = FS) -> np.ndarray:
    """For every extra beat (samples), whether it follows a labelled beat by no more than qt_max of the labelled
    interval it falls in (to the next labelled beat; with none after it, the window's median labelled interval)."""
    extra = np.asarray(extra, np.int64)
    ann = np.sort(np.asarray(ann, np.int64))
    out = np.zeros(extra.size, bool)
    if ann.size == 0:
        return out
    med = float(np.median(np.diff(ann))) / fs if ann.size >= 2 else 1.0
    for i, e in enumerate(extra):
        k = int(np.searchsorted(ann, e, side="right")) - 1
        if k < 0:
            continue
        rr = (ann[k + 1] - ann[k]) / fs if k + 1 < ann.size else med
        out[i] = (e - ann[k]) / fs <= qt_max(rr)
    return out


def shapes(x: np.ndarray, ann, extra) -> tuple:
    """(each labelled beat's correlation with the labelled beats' median beat, each extra beat's), NaN for a beat too
    near the window's edge; every value NaN when fewer than MIN_SHAPED labelled beats can be measured."""
    ann, extra = np.asarray(ann, np.int64), np.asarray(extra, np.int64)
    lab, ext_r = np.full(ann.size, np.nan), np.full(extra.size, np.nan)
    p, ext = MT.beat_windows(x, ann, FS)
    if len(p) < MIN_SHAPED:
        return lab, ext_r
    _, length, lag = MT.sizes(FS)
    tpl = MT.Template(waveform=np.median(ext[:, lag:lag + length], axis=0), fs=FS, start=0.0, end=0.0)
    lab[np.isin(ann, p)] = MT.match(ext, tpl, FS)[0]
    pe, ee = MT.beat_windows(x, extra, FS)
    if len(pe):
        ext_r[np.isin(extra, pe)] = MT.match(ee, tpl, FS)[0]
    return lab, ext_r


def sort_extras(t_pos, shape) -> list:
    out = []
    for tp, r in zip(t_pos, shape):
        if tp:
            out.append("T wave")
        elif not np.isfinite(r):
            out.append("edge")
        else:
            out.append("beat" if r >= MT.ALIKE_C else "unlike")
    return out


def alerting(rep) -> bool:
    """The report holds a brady finding that is sent (urgent or emergent)."""
    return any(f.family == FAMILY and f.notify in LV.ALERTING for f in rep.findings)


def category(whole: bool, bm_alerting: bool, lab_shape, with_beats_alerting: bool, with_all_alerting: bool) -> str:
    """The sort of one lost alert (the docstring's, in its order)."""
    if not whole:
        return "other: not covered"
    if bm_alerting:
        return "other: the beat model gives it"
    r = np.asarray(lab_shape, float)
    r = r[np.isfinite(r)]
    if r.size < MIN_SHAPED or float(np.median(r)) < MT.ALIKE_C:
        return "other: no shared shape"
    if not with_beats_alerting:
        return MISSED
    if not with_all_alerting:
        return NON_BEATS
    return "other: the beat model missed beats"


def explain(x: np.ndarray, ann, bm, whole: bool) -> dict:
    """One lost alert's 40 s window: the rates, the beat model's extra beats sorted, and the alert's sort. ann, bm:
    the labelled beats and the beat model's, samples from the window's start."""
    from munji_ai.eval.eval_rules_holter import reference_report
    from munji_ai.rules import rate_engine as R

    x = np.asarray(x, float)
    n = len(x)
    ann, bm = np.sort(np.asarray(ann, np.int64)), np.sort(np.asarray(bm, np.int64))
    lab_rep, bm_rep, ours = reference_report(ann, 0, n), reference_report(bm, 0, n), R.analyse(x, FS)
    extra = bm[~BC.W.near(bm, ann)]
    t_pos = t_wave_position(extra, ann)
    lab_shape, ext_shape = shapes(x, ann, extra)
    sorts = sort_extras(t_pos, ext_shape)
    is_beat = np.array([s == "beat" for s in sorts], bool)
    with_beats = reference_report(np.sort(np.concatenate([ann, extra[is_beat]])), 0, n)
    with_all = reference_report(np.sort(np.concatenate([ann, extra])), 0, n)
    amp = R.qrs_amplitudes_mv(x, extra, FS) if extra.size else np.zeros(0)
    k = np.searchsorted(ann, extra, side="right") - 1
    after = [float((e - ann[i]) * 1000.0 / FS) if i >= 0 else float("nan") for e, i in zip(extra, k)]
    shaped = lab_shape[np.isfinite(lab_shape)]
    return {"category": category(whole, alerting(bm_rep), lab_shape, alerting(with_beats), alerting(with_all)),
            "whole": bool(whole), "slow_labels": float(lab_rep.slow_sustained_bpm),
            "slow_ours": float(ours.slow_sustained_bpm), "slow_bm": float(bm_rep.slow_sustained_bpm),
            "slow_with_beats": float(with_beats.slow_sustained_bpm), "ours_alerting": alerting(ours),
            "sorts": {s: sorts.count(s) for s in SORTS}, "labelled_shaped": int(shaped.size),
            "labelled_shape": float(np.median(shaped)) if shaped.size else float("nan"),
            "bm_missed": int(np.sum(~BC.W.near(ann, bm))),
            "extra": [{"at": int(e), "sort": s, "shape": float(r), "mv": float(a), "after_label_ms": d}
                      for e, s, r, a, d in zip(extra, sorts, ext_shape, amp, after)],
            "labels": [int(v) for v in ann], "ours": [int(v) for v in ours.peaks], "bm": [int(v) for v in bm]}


def verdict(cats: list) -> str:
    """What follows, by the docstring's rule."""
    if not cats:
        return "nothing lost: nothing to explain"
    if NON_BEATS in cats:
        return ("a real brady may be lost: the alert-level check stays rejected. Next: why the beat model counts "
                "non-beats in slow rhythms, before any new rule")
    if sum(c != MISSED for c in cats) <= 1:
        return ("only label errors lost. Next, to be proposed: a new evaluation of the alert-level check judged on "
                "real alerts only")
    return "undecided: read the pictures together"


def same_counts(now: dict, stored: dict) -> list:
    """The keys whose counts differ from the stored ones (empty: reproduced)."""
    a = json.loads(json.dumps({k: now.get(k) for k in SAME_KEYS}, default=float))
    return [k for k in SAME_KEYS if a[k] != stored.get(k)]


# ------------------------------------------------------------------ one record
def counts(run: dict, errors: list) -> dict:
    """The record's counts exactly as beat_check_level.holter_job stores them."""
    ref = run["ref"]
    out = {"hours": run["used"] * C.RULES_STRIDE_SEC / 3600.0, "windows": run["used"], "whole": run["whole"],
           "held": run["held"], "labelled": dict(Counter(f for _, f in ref)), "errors": list(errors), "cand": {}}
    for c in LV.CANDS:
        eng = run["eng"][c]
        out["cand"][c] = {"false": dict(Counter(f for t, f in eng if not BC.W.matched(t, f, ref))),
                          "caught": dict(Counter(f for t, f in ref if BC.W.matched(t, f, eng))), "eng": len(eng)}
    return out


def near_windows(t: float, sig, cum, cov, p5, bm) -> dict:
    """The windows ending within MATCH_SEC of t where ours had an alerting brady finding the gate let count: how many,
    how many the check dropped, and the beat model's slowest 30 s rate in those it covered whole."""
    from munji_ai.eval.eval_rules_holter import MATCH_SEC, reference_report

    import gate_rule_eval as G

    step = int(C.RULES_STRIDE_SEC * FS)
    k0 = max(0, int(np.ceil((t * FS - MATCH_SEC * FS - WIN) / step)))
    k1 = int(np.floor((t * FS + MATCH_SEC * FS - WIN) / step))
    sent = dropped = 0
    slow = []
    for k in range(k0, k1 + 1):
        s, e = k * step, k * step + WIN
        if e > len(sig) or cum[e] - cum[s]:
            continue
        if p5 is not None and not G.usable(p5, s, WIN)["mean"]:
            continue
        whole = bool(cov[e] - cov[s] == 0)
        inside = bm[(bm >= s) & (bm < e)] - s
        reps = BC.reports(sig[s:e], inside, whole)
        if not alerting(reps[OURS]):
            continue
        sent += 1
        dropped += int(not alerting(reps[LEVEL]))
        if whole:
            slow.append(reference_report(inside, 0, WIN).slow_sustained_bpm)
    slow = [v for v in slow if np.isfinite(v)]
    return {"ours": sent, "dropped": dropped, "bm_slow_min": float(min(slow)) if slow else float("nan")}


def record_job(args: tuple) -> tuple:
    """One record, as beat_check_level.holter_job runs it: its counts, and each lost alert explained (and drawn into
    pics, unless None)."""
    tag, ds, name, raw, gate_ckpt, beat_ckpt, pics = args
    try:
        from munji_ai.data import template_pairs as TP
        from munji_ai.eval import eval_rules_holter as H

        sig, beats, skip = BC.W.load(name, raw, ds)
        beats = np.sort(np.asarray(beats, np.int64))
        valid = ~H.missing_mask(ds, name, raw, len(sig))
        _, wide = TP.templates_from_signal(sig, FS, (), TP.TEMPLATE_SEARCH_SEC)
        size = TP.patient_qrs_mv(wide, FS)
        p5 = BC.RG.gate_blocks(gate_ckpt, sig)
        bm, covered, errors = BC.beat_model_beats(sig, p5, valid, BC.segmenter(beat_ckpt))
        run = BC.alert_run(sig, beats, skip, p5, bm, covered)
        bm = np.sort(np.asarray(bm, np.int64))
        cov = np.concatenate([[0], np.cumsum(~np.asarray(covered, bool))])
        cum = np.concatenate([[0], np.cumsum(skip)])
        lost = []
        for t, fam in run["ref"]:
            if fam != FAMILY or not BC.W.matched(t, fam, run["eng"][OURS]) or BC.W.matched(t, fam, run["eng"][LEVEL]):
                continue
            e = int(round(t * FS))
            s = max(0, e - WIN)
            ann = beats[(beats >= s) & (beats < e)] - s
            item = {"t": float(t), "start": int(s),
                    **explain(sig[s:e], ann, bm[(bm >= s) & (bm < e)] - s, bool(cov[e] - cov[s] == 0))}
            real, why = S5.is_real(FAMILY, sig[s:e], ann, size)
            item.update(real=bool(real), real_why=why, near=near_windows(t, sig, cum, cov, p5, bm))
            if pics is not None:
                item["picture"] = picture(item, sig[s:e], f"{tag}/{name}", size, Path(pics))
            lost.append(item)
        return tag, name, {"counts": counts(run, errors), "size_mv": size, "lost": lost}, ""
    except Exception as e:                                       # report, do not stop the run
        return tag, name, None, f"{type(e).__name__}: {e}"


def picture(item: dict, x: np.ndarray, key: str, size, out: Path) -> str:
    """The 40 s window in rows of ROW_SEC: the ECG; the labels in green below it; ours's beats in red and the beat
    model's in blue above it, each extra one marked B (beat), T (T wave), U (unlike) or E (edge)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    x = np.asarray(x, float)
    rows = int(np.ceil(len(x) / (ROW_SEC * FS)))
    top, bot = float(np.max(x)), float(np.min(x))
    h = max(top - bot, 0.1)
    fig, axes = plt.subplots(rows, 1, figsize=(16, 2.2 * rows + 1.0), squeeze=False)
    marks = ((item["labels"], bot - 0.14 * h, bot - 0.04 * h, "green", "labels"),
             (item["ours"], top + 0.04 * h, top + 0.14 * h, "red", "ours"),
             (item["bm"], top + 0.18 * h, top + 0.28 * h, "blue", "beat model"))
    for i, ax in enumerate(axes[:, 0]):
        a, b = int(i * ROW_SEC * FS), int(min(len(x), (i + 1) * ROW_SEC * FS))
        ax.plot(np.arange(a, b) / FS, x[a:b], lw=0.7, color="0.15")
        for pos, lo, hi, color, label in marks:
            p = np.asarray(pos, np.int64)
            ax.vlines(p[(p >= a) & (p < b)] / FS, lo, hi, color=color, lw=1.4, label=label)
        for ex in item["extra"]:
            if a <= ex["at"] < b:
                ax.text(ex["at"] / FS, top + 0.30 * h, LETTER[ex["sort"]], color="blue", fontsize=9, ha="center",
                        va="bottom")
        ax.set_xlim(a / FS, a / FS + ROW_SEC)
        ax.set_ylim(bot - 0.2 * h, top + 0.45 * h)
        ax.set_ylabel("mV", fontsize=8)
        ax.tick_params(labelsize=8)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper right", ncol=3, fontsize=8, frameon=False)
    axes[-1, 0].set_xlabel("s into the 40 s window ending at the labelled alert", fontsize=9)

    def bpm(v):
        return "-" if not np.isfinite(v) else f"{v:.0f}"

    sorts = ", ".join(f"{LETTER[s]} ({s}) {item['sorts'][s]}" for s in SORTS)
    fig.suptitle(f"{key} at {item['t']:.0f} s ({time.strftime('%H:%M:%S', time.gmtime(item['t']))}): "
                 f"{item['category']}\nslowest 30 s rate, bpm: labels {bpm(item['slow_labels'])}, ours "
                 f"{bpm(item['slow_ours'])}, beat model {bpm(item['slow_bm'])}, labels with the B beats "
                 f"{bpm(item['slow_with_beats'])}.  Extra beat-model beats: {sorts}.  Patient QRS "
                 f"{'-' if size is None else format(size, '.2f')} mV", fontsize=9, x=0.01, ha="left")
    out.mkdir(parents=True, exist_ok=True)
    f = out / f"{key.replace('/', '_')}_{int(round(item['t']))}s.png"
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.45 / fig.get_figheight()))
    fig.savefig(f, dpi=110)
    plt.close(fig)
    return str(f)


def run_jobs(jobs: list, workers: int, per: dict, notes: list, t0: float) -> None:
    import brady_lost_why as M                               # by module name, so spawned workers find it

    if workers <= 1:
        results = map(M.record_job, jobs)
    else:
        import multiprocessing

        ex = ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"))
        results = (f.result() for f in as_completed([ex.submit(M.record_job, j) for j in jobs]))
    for i, (tag, name, r, note) in enumerate(results):
        if r is None:
            notes.append(f"{tag}/{name}: {note}")
        else:
            per[f"{tag}/{name}"] = r
        print(f"  {i + 1}/{len(jobs)}  {tag}/{name}  {time.time() - t0:.0f} s" + (f"  ({note})" if note else ""),
              flush=True)
    if workers > 1:
        ex.shutdown()


# ------------------------------------------------------------------ which records
def lost_records(stored: dict) -> list:
    """The stored records where the check matched fewer labelled brady alerts than ours alone."""
    out = []
    for key, r in stored.items():
        if key.split("/", 1)[0] not in TAGS:
            continue
        caught = {c: r["cand"][c]["caught"].get(FAMILY, 0) for c in (OURS, LEVEL)}
        if caught[LEVEL] < caught[OURS]:
            out.append(key)
    return sorted(out)


def split_of(key: str) -> str:
    """The record's split, as munji_ai.data.splits.build assigns it."""
    from munji_ai.data import splits as S
    from munji_ai.data.loader import _patient_id
    from munji_ai.data.registry import get

    tag, name = key.split("/", 1)
    ds = get(TAGS[tag])
    return "test" if ds.role == "val" else S.assign(_patient_id(ds, name))


# ------------------------------------------------------------------ what it shows
def summary(per: dict, stored: dict, chosen: list, notes: list, judged: bool) -> tuple:
    """(lines, reproduced, verdict)."""
    diff = {k: same_counts(per[k]["counts"], stored[k]) for k in chosen if k in per}
    reproduced = len(diff) == len(chosen) and not any(diff.values())
    errors = sum(len(per[k]["counts"]["errors"]) for k in per)
    lost = [(k, it) for k in sorted(per) for it in per[k]["lost"]]
    implied = sum(stored[k]["cand"][OURS]["caught"].get(FAMILY, 0) - stored[k]["cand"][LEVEL]["caught"].get(FAMILY, 0)
                  for k in chosen)
    bad = [f"{k} ({', '.join(v)})" for k, v in diff.items() if v] + [n.split(":", 1)[0] + " (not run)" for n in notes]
    lines = ["A. reproduced beat_check_level.json: " + ("yes" if reproduced else "NO, these differ: " + "; ".join(bad)),
             f"B. beat model errors: {errors}",
             f"lost labelled brady alerts: {len(lost)} (beat_check_level.json: {implied})"]
    cats = [it["category"] for _, it in lost]
    lines.append("  " + ", ".join(f"{c} {n}" for c, n in Counter(cats).most_common()) if cats else "  none")

    def bpm(v):
        return "-" if not np.isfinite(v) else f"{v:.0f}"

    for k, it in lost:
        nb = it["near"]
        lines.append(f"  {k} at {it['t']:.0f} s: {it['category']}. 30 s rate: labels {bpm(it['slow_labels'])}, ours "
                     f"{bpm(it['slow_ours'])}, beat model {bpm(it['slow_bm'])}, labels with the extra beats "
                     f"{bpm(it['slow_with_beats'])}; extra: " + ", ".join(f"{s} {it['sorts'][s]}" for s in SORTS)
                     + f"; is_real: {'real' if it['real'] else 'not real'} ({it['real_why']}); within 30 s ours "
                     f"sent in {nb['ours']} windows, the check dropped {nb['dropped']}")
    by = {}
    for k, it in lost:
        by.setdefault(k.split("/", 1)[0], []).append(it["category"])
    lines.append("expected (before the run): Icentia11k at least 7 of 10 '" + MISSED + "'; e0112 '" + NON_BEATS
                 + "'; the check stays rejected")
    got = [f"{tag} {sum(c == MISSED for c in cs)} of {len(cs)} '{MISSED}', {sum(c == NON_BEATS for c in cs)} "
           f"'{NON_BEATS}'" for tag, cs in sorted(by.items())]
    lines.append("got: " + ("; ".join(got) if got else "nothing lost"))
    v = verdict(cats)
    mark = "" if judged and reproduced and not errors and not notes else " (not judged: " + (
        "a quick look" if not judged else "a bar on the run failed") + ")"
    lines.append("-> " + v + mark)
    return lines, reproduced, v


# ------------------------------------------------------------------ running
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=Path, default=RESULTS, help="beat_check_level.py's results file")
    ap.add_argument("--raw", type=Path, default=C.RAW_DIR)
    ap.add_argument("--extra", type=Path, default=BM.EXTRA)
    ap.add_argument("--gate-ckpt", type=Path, default=Path("checkpoints/quality_gate.pt"))
    ap.add_argument("--beat-ckpt", type=Path, default=BC.BEAT_CKPT)
    ap.add_argument("--records", default="", help="record names, comma-separated: a quick look at some of them")
    ap.add_argument("--no-pictures", action="store_true")
    ap.add_argument("--workers", type=int, default=max(1, min(4, (os.cpu_count() or 2) - 1)))
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args(argv)

    if not a.results.exists():
        print(f"no {a.results}. It comes from:\n  python experiments/beat_check_level.py")
        return 1
    for p, what in ((a.gate_ckpt, "quality gate"), (a.beat_ckpt, "beat model")):
        if not p.exists():
            print(f"no {what} at {p}")
            return 1
    stored = json.loads(a.results.read_text()).get("records", {})
    chosen = lost_records(stored)
    names = {n.strip() for n in a.records.split(",") if n.strip()}
    if names:
        chosen = [k for k in chosen if k.split("/", 1)[1] in names]
    if not chosen:
        print(f"no record in {a.results} lost a labelled brady alert" + (" among " + a.records if names else ""))
        return 1
    test = [k for k in chosen if split_of(k) == "test"]
    if test:
        print("refused, in the test split: " + ", ".join(test))
        return 1
    raws = {"icentia_new": a.extra, "edb": a.raw, "fantasia": a.raw}
    pics = None if a.no_pictures else str(a.out)
    jobs = [(k.split("/", 1)[0], TAGS[k.split("/", 1)[0]], k.split("/", 1)[1], raws[k.split("/", 1)[0]], a.gate_ckpt,
             a.beat_ckpt, pics) for k in chosen]
    if a.workers > 1:
        os.environ.setdefault("OMP_NUM_THREADS", "1")
    print(f"  {len(jobs)} records: " + ", ".join(chosen) + f"; {a.workers} workers", flush=True)
    t0 = time.time()
    per, notes = {}, []
    run_jobs(jobs, a.workers, per, notes, t0)
    lines, reproduced, v = summary(per, stored, chosen, notes, not names)
    print("\nWHY THE ALERT-LEVEL CHECK LOST LABELLED BRADY ALERTS\n" + "\n".join(lines))
    a.out.mkdir(parents=True, exist_ok=True)
    files = [it["picture"] for r in per.values() for it in r["lost"] if "picture" in it]
    (a.out / OUT_FILE).write_text(json.dumps(
        {"lines": lines, "reproduced": reproduced, "verdict": v, "judged": not names, "chosen": chosen,
         "records": per, "notes": notes, "pictures": files}, indent=1, default=float))
    print(f"\n{time.time() - t0:.0f} s; {len(files)} pictures; results in {a.out / OUT_FILE}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
