"""Why the second search still sends most pause and bradycardia findings: where it learnt no beat because the beats
near the interval were not alike the patch-on beat (B), is the gap real, and are those beats the patient's or noise;
and where it learnt a beat and still kept the finding, did it miss labelled beats inside the gap, and why?

    python experiments/gap_search_kept_why.py              # after gap_search_eval.py, on its new patients
    python experiments/gap_search_kept_why.py --limit 10   # a quick look: its first 10

Why. experiments/gap_search_unlearnt_why.py (9 Dec 2026, gap_search_eval.py's 300 new Icentia11k patients): of the
6442 intervals where the search learnt no beat (a window each 2.5 s, an interval counted in each window it is in),
5359 (83%) were B: enough of the detector's beats near the interval, too few of them alike the patch-on template, 96%
of those not alike by shape. A fall-back to the patch-on template would not help them (that script's rule, set before
its run). The search's tally there also says what it did with the findings it looked at: of 2574 pause findings it
withheld 191, kept 813 after judging them and kept 1570 unjudged; of 2497 bradycardia findings it withheld 8. Two
things stand between the search and fewer false alerts, and each calls for something different:
  1. B. A real gap (no labelled beat inside): sending is right, nothing to fix. A false gap whose near beats are the
     patient's (at labels) with one shape of their own: the search could learn from them without the likeness to the
     patch-on beat, worth an evaluation. Near beats that are not at labels (noise): nothing to learn from.
  2. The findings kept after judging. Labelled beats inside their gaps that the search did not take: why it turned
     each down says which of its rules keeps the finding.
Six windows drawn by gap_search_unlearnt_why.py were looked at before this was written: of its two B windows, one
held the patient's beats of a second shape around a real gap (p02098_s00), the other noise around a false gap
(p02132_s00).

What it does. The same patients and windows as gap_search_unlearnt_why.py (carry_fix_eval.version_run's reading, in
gap_p, tallied by gap_search_eval.reports and set against the tally gap_search_eval.py kept: the same, or this answer
does not stand; a record with no window read in either run counts as the same). In each window the search looked in:
  - A labelled beat is inside an interval when it lies between its ends, SAME_SEC (0.15 s, the beat-matching window of
    WFDB's bxb, ANSI/AAMI EC57) clear of an end that is a beat (that beat's own label). A false gap holds one or more,
    a real gap none. The labels are eval_rules_holter.annotated_beats' (label_symbols reads them with their symbols);
    the ignore symbols (config.BEAT_IGNORE_SYMBOLS: in Icentia11k, Q, WFDB's unclassifiable beat) count as labels and
    are counted by symbol.
  - Each interval marked NO_LOCAL: its cause (gap_search_unlearnt_why.cause_of), real or false gap.
  - Each B interval: the detector's beats near it (gap_search.local_beats on the peaks beat_match.beat_windows keeps,
    as gap_search._judge), how many are at a label (within SAME_SEC) and their symbols, and whether
    gap_search.local_templates learns a beat from all of them (no likeness to the patch-on template asked). Its kind:
    real gap; false gap with the near beats the patient's (MOSTLY, half or more, at a label: ours) and a beat learnt
    from them; the same with no beat learnt; false gap with the near beats mostly not at a label.
  - Each interval the search judged (a beat learnt) of a finding it kept (gap_search.KEPT; a pause by its pause
    intervals, a bradycardia by its bradycardia ones, as gap_search._judge): real or false gap; the beat it learnt,
    learnt again by gap_search.local_templates as gap_search._look learns it; and for each labelled beat inside, in
    the search's own order: taken (a beat it kept within SAME_SEC); found and turned down (the search's why: the EC13
    floor, a P wave); in the trimmed ends (not searched: config.GAP_TRIM_AFTER_SEC after the beat before,
    config.GAP_TRIM_BEFORE_SEC before the beat after); too close to the window's end to compare; not alike the beat
    learnt (beat_match.match against it, the alike filter's own measure: shape under beat_match.ALIKE_C, else under
    half the size, else over twice); else alike in shape and size and still not found: a better beat close by when
    gap_search.found finds one within SAME_SEC of it, else its wide span (the T wave in) under ALIKE_C. For each one
    not taken: its size against the beat learnt and whether it is under the EC13 floor too (config.QRS_MIN_AMP_MV,
    rate_engine.qrs_amplitudes_mv).
  - Each finding kept after judging: whether one of its intervals is a false gap.
DRAWN_EACH windows of each B kind and of the kept intervals (false gap, real gap) are drawn.

Expected (written before looking): every record's tally as gap_search_eval.py kept it. False gaps: A over 90% of its
intervals; B 60 to 90%. In most B false gaps (over 60%) half or more of the detector's beats near them are at a label,
a third or more of those at Q; a beat learnt from all of them in under 40% of the B false gaps (noise on small beats
makes them unlike each other too, not one new shape). The judged intervals of the findings kept: false gaps over 60%;
of the labelled beats inside them the search took under 20%; of those not taken, not alike the beat learnt the most,
under half its size the most common reason (over 40%), then the shape; in the trimmed ends under 10%; turned down by a
guard under 10%. Each kind of finding kept after judging: a false gap in over 60% of them.

What would follow (set before the run): learning without the likeness is worth an evaluation only if, in half or more
of the B false gaps, the near beats are the patient's and a beat is learnt from them. If under half the size leads
among the labelled beats not taken, the half-size rule (beat_match.alike, beat_match.SIZE_FACTOR) is what keeps those
findings; it is a threshold, so changing it is a team decision with its own safety evaluation, not this task. If the
shape leads, no change in the search would find them safely.

Reads checkpoints/gap_search/gap_search_eval.json (--results) and the new patients (--extra); writes
checkpoints/gap_search_kept_why/gap_search_kept_why.json and its pictures (--out).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import beat_check_eval as BC  # noqa: E402
import beat_check_more as BM  # noqa: E402
import carry_fix_eval as CF  # noqa: E402
import gap_search_eval as GSE  # noqa: E402
import gap_search_unlearnt_why as UW  # noqa: E402

from munji_ai import config as C  # noqa: E402
from munji_ai.rules import beat_match as BMT  # noqa: E402
from munji_ai.rules import gap_search as GS  # noqa: E402
from munji_ai.rules import qrs_detect as Q  # noqa: E402
from munji_ai.rules import rate_engine as RE  # noqa: E402

FS = C.TARGET_FS
WIN, STEP = UW.WIN, UW.STEP
TAG, DS = UW.TAG, UW.DS                                    # gap_search_eval.py's new patients
RESULTS = UW.RESULTS
OUT = Path("checkpoints/gap_search_kept_why")
OUT_FILE = "gap_search_kept_why.json"
SAME_SEC = UW.SAME_SEC                                     # 0.15 s: bxb's match window (ANSI/AAMI EC57)
TOL = int(round(SAME_SEC * FS))
MOSTLY = 0.5                                       # ours: near beats the patient's when this share is at a label
REAL, FALSE = "real gap", "false gap"
B_REAL = "B, real gap (no labelled beat inside)"
B_LEARNT = "B, false gap; the beats near it the patient's, a beat learnt from them"
B_UNLEARNT = "B, false gap; the beats near it the patient's, no beat learnt from them"
B_NOISE = "B, false gap; the beats near it mostly not at a label"
B_KINDS = (B_REAL, B_LEARNT, B_UNLEARNT, B_NOISE)
SHORT = {B_REAL: "real gap", B_LEARNT: "false, the patient's, learnt", B_UNLEARNT: "false, the patient's, not learnt",
         B_NOISE: "false, mostly not at a label"}
TAKEN = "taken"
DOWN = {GS.UNDER_FLOOR: "found, turned down: the EC13 floor", GS.P_PATCH_ON: "found, turned down: P wave (patch-on)",
        GS.P_HERE: "found, turned down: P wave (learnt here)"}
TRIMMED = "in the trimmed ends (not searched)"
EDGE = "too close to the window's end to compare"
UNLIKE = {UW.SHAPE: "not alike: shape", UW.SMALL: "not alike: under half the size",
          UW.BIG: "not alike: over twice the size"}
BETTER = "alike, a better beat close by"
WIDE = "alike in shape and size, not found: the wide span"
REASONS = (TAKEN, *DOWN.values(), TRIMMED, EDGE, *UNLIKE.values(), BETTER, WIDE)
KEPT_FALSE, KEPT_REAL = "kept after judging, false gap", "kept after judging, real gap"
DRAWN = (*B_KINDS, KEPT_FALSE, KEPT_REAL)
DRAWN_EACH, PER_PAGE = 2, 6                                # windows drawn of each kind; strips a page


# ------------------------------------------------------------------ the labels
def label_symbols(ds: str, name: str, raw: Path, n_out: int) -> tuple:
    """(positions, symbols) of every labelled beat, read as eval_rules_holter.annotated_beats reads them (the same
    file, the same beat symbols, the same rescaling to n_out samples), each with its symbol."""
    import wfdb

    from munji_ai.eval import eval_rules_holter as H

    hea = next(H.dataset_dir(H.get(ds), raw).rglob(f"{name}.hea"))
    stem = str(hea.with_suffix(""))
    n_in = wfdb.rdheader(stem).sig_len
    for ext in ("atr", "ecg", "qrs"):
        try:
            ann = wfdb.rdann(stem, ext)
        except Exception:                                  # noqa: BLE001
            continue
        sym = np.asarray(ann.symbol)
        keep = np.isin(sym, list(H.BEAT_SYMBOLS))
        if keep.any():
            pos = np.round(np.asarray(ann.sample)[keep] * n_out / max(n_in, 1)).astype(np.int64)
            order = np.argsort(pos, kind="stable")
            return pos[order], sym[keep][order]
    return np.zeros(0, np.int64), np.zeros(0, dtype="<U1")


def nearest(lab: np.ndarray, pts) -> np.ndarray:
    """For each point, the index of the label within TOL of it (the nearest), -1 when none. lab sorted."""
    lab, pts = np.asarray(lab, np.int64), np.asarray(pts, np.int64)
    if lab.size == 0 or pts.size == 0:
        return np.full(pts.size, -1, np.int64)
    j = np.searchsorted(lab, pts)
    lo, hi = np.clip(j - 1, 0, lab.size - 1), np.clip(j, 0, lab.size - 1)
    pick = np.where(np.abs(lab[lo] - pts) <= np.abs(lab[hi] - pts), lo, hi)
    return np.where(np.abs(lab[pick] - pts) <= TOL, pick, -1)


def inside(lab: np.ndarray, iv) -> np.ndarray:
    """The indices of the labels inside an interval: between its ends, TOL clear of an end that is a beat."""
    lo = iv.start + TOL if iv.beat_before else iv.start - 1
    hi = iv.end - TOL if iv.beat_after else iv.end + 1
    return np.flatnonzero((lab > lo) & (lab < hi))


# ------------------------------------------------------------------ B, and the intervals of the findings kept
def b_kind(gap: str, near: int, at_label: int, learnt: bool) -> str:
    """The B kind (docstring) of an interval."""
    if gap == REAL:
        return B_REAL
    if near == 0 or at_label < MOSTLY * near:
        return B_NOISE
    return B_LEARNT if learnt else B_UNLEARNT


def reason_of(x: np.ndarray, at: int, iv, loc: dict) -> tuple:
    """(reason, size against the beat learnt, amplitude mV) for a labelled beat at sample at inside a judged interval
    iv whose beat the search learnt as loc (gap_search.local_templates), in the search's own order (docstring)."""
    amp = float(RE.qrs_amplitudes_mv(x, np.array([at], np.int64), FS)[0])
    p, ext = BMT.beat_windows(x, np.array([at], np.int64), FS)
    shape, size = (BMT.match(ext, GS._as_template(loc["template"], FS), FS) if len(p)
                   else (np.array([np.nan]), np.array([np.nan])))
    shape, size = float(shape[0]), float(size[0])
    near = sorted((abs(e["at"] - at), i) for i, e in enumerate(iv.found) if abs(e["at"] - at) <= TOL)
    if any(iv.found[i]["kept"] for _, i in near):
        return TAKEN, size, amp
    if near:
        return DOWN.get(iv.found[near[0][1]]["why"], iv.found[near[0][1]]["why"]), size, amp
    if not iv.lo <= at < iv.hi:
        return TRIMMED, size, amp
    if not len(p):
        return EDGE, size, amp
    why = UW.why_unlike([shape], [size])[0]
    if why:
        return UNLIKE[why], size, amp
    a, b = max(at - TOL, iv.lo), min(at + TOL + 1, iv.hi)
    return (BETTER if GS.found(x, loc["template"], loc["wide"], a, b) else WIDE), size, amp


def window_rows(x: np.ndarray, rep, tpl, lab: np.ndarray, sym: np.ndarray, s: int, gate_ok: bool) -> tuple:
    """(no-beat rows, kept rows, kept findings) of one window in gap_p (x, its report rep, the patch-on template tpl,
    the labelled beats as sorted positions in x with their symbols, the window's first sample s): every interval the
    search marked NO_LOCAL, with what was near the B ones; every judged interval of a finding the search kept, with why
    each labelled beat inside was not taken; and each finding kept after judging, with whether it has a false gap."""
    gs = rep.gap_search
    if gs is None or not gs.intervals:
        return [], [], []
    peaks = np.sort(np.asarray(rep.peaks, np.int64))
    p, ext = BMT.beat_windows(x, peaks, FS)
    shape, size = BMT.match(ext, GS._as_template(tpl, FS), FS)            # as gap_search._judge
    alike_beats = p[BMT.alike(shape, size)]
    lab, sym = np.asarray(lab, np.int64), np.asarray(sym)
    kept_kinds = [k for k, o in gs.outcome.items() if o == GS.KEPT]
    none_rows, kept_rows = [], []
    for iv in gs.intervals:
        ends = (iv.start, iv.end, iv.beat_before, iv.beat_after)
        ins = inside(lab, iv)
        base = {"at_sec": (s + iv.start) / FS, "gap_sec": (iv.end - iv.start) / FS, "pause": bool(iv.pause),
                "brady": bool(iv.brady), "gap": FALSE if ins.size else REAL, "inside": int(ins.size),
                "inside_symbols": dict(Counter(sym[ins].tolist())), "gate": bool(gate_ok), "window_sec": s / FS,
                "start": int(iv.start), "end": int(iv.end), "lo": int(iv.lo), "hi": int(iv.hi)}
        if iv.unsure == GS.NO_LOCAL:
            det, ali = (GS.local_beats(v, *ends) for v in (p, alike_beats))
            row = dict(base, cause=UW.cause_of(det, ali))
            if row["cause"] == UW.NOT_ALIKE:
                near = np.concatenate(det)
                j = nearest(lab, near)
                learnt = GS.local_templates(x, p, *ends) is not None
                row.update(near=int(near.size), at_label=int((j >= 0).sum()),
                           at_symbols=dict(Counter(sym[j[j >= 0]].tolist())), learnt=bool(learnt))
                row["kind"] = b_kind(row["gap"], row["near"], row["at_label"], learnt)
            none_rows.append(row)
        elif not iv.unsure:
            mine = [k for k in kept_kinds if (iv.pause if k == "pause" else iv.brady)]
            if not mine:
                continue
            loc = GS.local_templates(x, alike_beats, *ends)               # as gap_search._look learnt it
            row = dict(base, kinds=mine, learnt_again=loc is not None, reasons={}, not_taken=[],
                       found=[[int(e["at"]), bool(e["kept"])] for e in iv.found])
            if loc is not None:
                got = [reason_of(x, int(lab[i]), iv, loc) for i in ins]
                row["reasons"] = dict(Counter(r for r, _, _ in got))
                row["not_taken"] = [[r, sz, a] for r, sz, a in got if r != TAKEN]
            kept_rows.append(row)
    findings = [{"kind": k, "false_gap": any(r["gap"] == FALSE for r in kept_rows if k in r["kinds"]),
                 "gate": bool(gate_ok)} for k in kept_kinds]
    return none_rows, kept_rows, findings


def strip(x: np.ndarray, rep, tpl, lab: np.ndarray, sym: np.ndarray, row: dict) -> dict:
    """A window to draw: its signal, the detector's beats (alike the patch-on template or not), the labels (ignore
    symbols apart), the beats the search found, and the interval."""
    st = UW.strip(x, rep, tpl, lab, row)
    st["ignored"] = np.asarray(lab, np.int64)[np.isin(np.asarray(sym), C.BEAT_IGNORE_SYMBOLS)]
    return st


def record_job(args: tuple) -> tuple:
    """(tag, record, its answers or None, why not): one new patient's windows in gap_p, read as
    gap_search_unlearnt_why.record_job reads them (carry_fix_eval.version_run), tallied by gap_search_eval.reports;
    the rows of window_rows; the first window of each kind kept to draw."""
    tag, ds, name, raw, gate_ckpt, beat_ckpt = args
    try:
        import gate_rule_eval as GR

        from munji_ai.data import template_pairs as TP
        from munji_ai.eval import eval_rules_holter as H

        sig, beats, skip = BC.W.load(name, raw, ds)
        beats = np.sort(np.asarray(beats, np.int64))
        pos, sym_all = label_symbols(ds, name, raw, len(sig))
        same = pos.size == beats.size and bool(np.array_equal(pos, beats))
        sym = sym_all if same else np.full(beats.size, "?", dtype="<U1")
        valid = ~H.missing_mask(ds, name, raw, len(sig))
        tpl, wide, pw = CF.learnt(sig, TP.TEMPLATE_SEARCH_SEC)
        size = TP.patient_qrs_mv(wide, FS)
        p5 = BC.RG.gate_blocks(gate_ckpt, sig)
        bm, covered, errors = BC.beat_model_beats(sig, p5, valid, BC.segmenter(beat_ckpt))
        bm = np.sort(np.asarray(bm, np.int64))
        cum = np.concatenate([[0], np.cumsum(skip)])
        cov = np.concatenate([[0], np.cumsum(~np.asarray(covered, bool))])
        none_rows, kept_rows, findings, strips = [], [], [], {}
        GSE._TALLY.clear()
        GSE._WHERE[0] = "record"
        GSE.set_version(GSE.GAP)
        try:
            carry = [] if Q.MEMORY_CARRY else None
            for s in range(0, len(sig) - WIN + 1, STEP):
                if cum[s + WIN] - cum[s]:
                    if carry is not None:
                        carry = Q.carry_on(carry, STEP, FS)
                    continue
                gate_ok = GR.usable(p5, s, WIN)["mean"] if p5 is not None else True
                whole = cov[s + WIN] - cov[s] == 0
                inside_bm = bm[np.searchsorted(bm, s):np.searchsorted(bm, s + WIN)] - s
                xw = np.asarray(sig[s:s + WIN], float)
                reps, carry = GSE.reports(xw, inside_bm, whole, carry, STEP, pw, tpl)
                sel = (beats >= s) & (beats < s + WIN)
                lab, ls = beats[sel] - s, sym[sel]
                a, b, f = window_rows(xw, reps[CF.OURS], tpl, lab, ls, s, gate_ok)
                none_rows += a
                kept_rows += b
                findings += f
                for r in a + b:
                    k = r.get("kind") or (None if "kinds" not in r else KEPT_FALSE if r["gap"] == FALSE else KEPT_REAL)
                    if k and k not in strips:
                        strips[k] = strip(xw, reps[CF.OURS], tpl, lab, ls, r)
        finally:
            GSE.restore()
        out = {"size_mv": size, "template": tpl is not None, "labels": int(beats.size),
               "labels_by_symbol": dict(Counter(sym.tolist())), "symbols_read": same, "none_rows": none_rows,
               "kept_rows": kept_rows, "findings": findings, "tally": GSE.plain(GSE.tally()), "strips": strips,
               "errors": len(list(errors))}
        return tag, name, out, ""
    except Exception as e:                                       # report, do not stop the run
        return tag, name, None, f"{type(e).__name__}: {e}"


def run_jobs(jobs: list, workers: int, per: dict, notes: list, t0: float) -> None:
    import gap_search_kept_why as M                          # by module name, so spawned workers find it

    if workers <= 1:
        results = map(M.record_job, jobs)
    else:
        import multiprocessing
        from concurrent.futures import ProcessPoolExecutor, as_completed

        ex = ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"))
        results = (f.result() for f in as_completed([ex.submit(M.record_job, j) for j in jobs]))
    for i, (tag, name, r, note) in enumerate(results):
        if r is None:
            notes.append(f"{tag}/{name}: {note}")
        else:
            per[name] = r
        print(f"  {i + 1}/{len(jobs)}  {tag}/{name}  {time.time() - t0:.0f} s" + (f"  ({note})" if note else ""),
              flush=True)
    if workers > 1:
        ex.shutdown()


# ------------------------------------------------------------------ reported
def differences(mine: dict, kept: dict | None) -> list:
    """gap_search_unlearnt_why.differences, but a record with no window read in either run is the same."""
    if kept is None and not mine.get("windows", {}).get(GSE.GAP) and not mine.get("searched"):
        return []
    return UW.differences(mine, kept)


def symbols(rows: list, key: str) -> str:
    c = Counter()
    for r in rows:
        c.update(r.get(key, {}))
    n = sum(c.values())
    return ", ".join(f"{k} {UW.part(v, n)}" for k, v in c.most_common()) or "none"


def false_share(rows: list) -> str:
    return UW.part(sum(r["gap"] == FALSE for r in rows), len(rows))


def report_lines(per: dict, kept: dict, notes: list) -> list:
    lines = []
    diff = {n: differences(r["tally"], kept.get(f"{TAG}/{n}")) for n, r in sorted(per.items())}
    bad = {n: d for n, d in diff.items() if d}
    total = GSE.merged(r["tally"] for r in per.values())
    lines.append(f"reproduced: {len(diff) - len(bad)} of {len(diff)} records, the search's tally as "
                 f"gap_search_eval.py kept it (windows {total['windows'].get(GSE.GAP, 0)}, searched "
                 f"{total['searched']}; {dict(sorted(total['outcome'].items()))}; not judged: {dict(total['why'])}; "
                 f"intervals: {dict(total['unsure'])})")
    if bad:
        lines.append("  NOT REPRODUCED, this answer does not stand for: "
                     + "; ".join(f"{n} ({', '.join(d)})" for n, d in list(bad.items())[:10])
                     + (f" and {len(bad) - 10} more" if len(bad) > 10 else ""))
    if notes:
        lines.append(f"  not run: {'; '.join(notes)}")
    odd = [n for n, r in sorted(per.items()) if not r["symbols_read"]]
    lab = Counter()
    for r in per.values():
        lab.update(r["labels_by_symbol"])
    lines.append(f"labels read: {sum(lab.values())}; by symbol {dict(lab.most_common())}"
                 + (f"; symbols not read (drawn as ?) in {len(odd)}: {', '.join(odd[:5])}" if odd else ""))

    def tagged(key: str) -> list:
        return [dict(r, record=n, group=UW.group_of(rec["size_mv"])) for n, rec in sorted(per.items())
                for r in rec[key]]

    none, kept_iv = tagged("none_rows"), tagged("kept_rows")
    lines.append(f"intervals with no beat learnt (a window each 2.5 s, an interval counted in each window it is in): "
                 f"{len(none)}; a false gap (a labelled beat inside, {SAME_SEC:g} s clear of an end beat):")
    for c in UW.CAUSES:
        mine = [r for r in none if r["cause"] == c]
        lines.append(f"  {c}: {false_share(mine)} of {len(mine)}")
    b = [r for r in none if r["cause"] == UW.NOT_ALIKE]
    if b:
        bf = [r for r in b if r["gap"] == FALSE]
        lines.append(f"B: {len(b)} intervals, {UW.distinct_all(b)} distinct; of them, and of the false gaps:")
        for k in B_KINDS:
            n = sum(r["kind"] == k for r in b)
            lines.append(f"  {k}: {UW.part(n, len(b))}"
                         + ("" if k == B_REAL else f"; {100.0 * n / max(len(bf), 1):.0f}% of the false gaps"))
        for label, key in (("by kind", UW.kind_of), ("by patient", lambda r: r["group"])):
            lines.append(f"  {label}:")
            for g in sorted({key(r) for r in b}):
                mine = [r for r in b if key(r) == g]
                c = Counter(r["kind"] for r in mine)
                lines.append(f"    {g}: {len(mine)}; "
                             + ", ".join(f"{SHORT[k]} {UW.part(c.get(k, 0), len(mine))}" for k in B_KINDS))
        near, at = sum(r["near"] for r in bf), sum(r["at_label"] for r in bf)
        lines.append(f"  the false gaps: {len(bf)}; the detector's beats near them {near}, at a label "
                     f"{UW.part(at, near)}, by symbol: {symbols(bf, 'at_symbols')}; a beat learnt from all of them "
                     f"(no likeness asked) in {UW.part(sum(r['learnt'] for r in bf), len(bf))}")
        lines.append(f"  the labels inside the false gaps, by symbol: {symbols(bf, 'inside_symbols')}")
    lines.append(f"judged intervals of the findings kept after judging: {len(kept_iv)}, "
                 f"{UW.distinct_all(kept_iv) if kept_iv else 0} distinct; a false gap in {false_share(kept_iv)}"
                 + (f"; the beat not learnt again in {sum(not r['learnt_again'] for r in kept_iv)}"
                    if any(not r["learnt_again"] for r in kept_iv) else ""))
    for label, key in (("by kind", UW.kind_of), ("by patient", lambda r: r["group"])):
        lines.append(f"  {label}: " + "; ".join(
            f"{g} {false_share([r for r in kept_iv if key(r) == g])} of {sum(key(r) == g for r in kept_iv)}"
            for g in sorted({key(r) for r in kept_iv})))
    kf = [r for r in kept_iv if r["gap"] == FALSE]
    rs = Counter()
    for r in kf:
        rs.update(r["reasons"])
    n = sum(rs.values())
    nt = [e for r in kf for e in r["not_taken"]]
    lines.append(f"  the labelled beats inside their false gaps: {n}, by symbol: {symbols(kf, 'inside_symbols')}; "
                 f"taken by the search {UW.part(rs.get(TAKEN, 0), n)}")
    lines.append(f"  not taken: {len(nt)}, why (in the search's own order):")
    for k in REASONS[1:] + tuple(k for k in rs if k not in REASONS):
        lines.append(f"    {k}: {UW.part(rs.get(k, 0), len(nt))}")
    sz = np.array([e[1] for e in nt], float)
    fin = np.isfinite(sz)
    lines.append(f"  not taken, under the EC13 floor too: {UW.part(sum(e[2] <= C.QRS_MIN_AMP_MV for e in nt), len(nt))}"
                 f"; their size against the beat learnt: median "
                 f"{np.median(sz[fin]) if fin.any() else float('nan'):.2f}, under half "
                 f"{UW.part(int((sz[fin] < 1.0 / BMT.SIZE_FACTOR).sum()), int(fin.sum()))}")
    fins = [f for rec in per.values() for f in rec["findings"]]
    lines.append("findings kept after judging, with a false gap in one of their intervals:")
    for k in sorted({f["kind"] for f in fins}):
        mine = [f for f in fins if f["kind"] == k]
        lines.append(f"  {k}: {UW.part(sum(f['false_gap'] for f in mine), len(mine))} of {len(mine)}")
    return lines


def chosen(per: dict) -> list:
    """The windows drawn: DRAWN_EACH of each kind, by record."""
    out = []
    for k in DRAWN:
        out += [(n, k, rec["strips"][k]) for n, rec in sorted(per.items()) if k in rec["strips"]][:DRAWN_EACH]
    return out


def draw(items: list, out: Path) -> list:
    """PER_PAGE windows a page: the signal, the interval (shaded) and LOCAL_SEC either side of it (lighter), its
    searched part (outlined), the detector's beats (alike the patch-on template: filled; not: open), the beats the
    search found (kept: green; turned down: grey), the labels (ticks at the top; ignore symbols orange)."""
    if not items:
        return []
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out.mkdir(parents=True, exist_ok=True)
    files = []
    w = int(round(GS.LOCAL_SEC * FS))
    for page in range(0, len(items), PER_PAGE):
        part_ = items[page:page + PER_PAGE]
        fig, axes = plt.subplots(len(part_), 1, figsize=(13, 2.3 * len(part_) + 0.6), squeeze=False)
        for ax, (name, kind, st) in zip(axes[:, 0], part_):
            x, r = np.asarray(st["x"], float), st["row"]
            t = np.arange(len(x)) / FS
            ax.axvspan(max(0, r["start"] - w) / FS, min(len(x), r["end"] + w) / FS, color="#F4F4F4", lw=0)
            ax.axvspan(r["start"] / FS, r["end"] / FS, color="#DDDDDD", lw=0)
            ax.axvspan(r["lo"] / FS, r["hi"] / FS, fill=False, ec="#888888", lw=0.6, ls="--")
            ax.plot(t, x, color="#333333", lw=0.6)
            pk, al = np.asarray(st["peaks"], np.int64), set(np.asarray(st["alike"], np.int64).tolist())
            for q in pk:
                ax.plot(q / FS, x[q], "o", ms=4, color="#0072B2", mfc="#0072B2" if int(q) in al else "none")
            for at, kept in r.get("found", []):
                ax.plot(at / FS, x[at], "^" if kept else "x", ms=6, color="#009E73" if kept else "#888888")
            ign = set(np.asarray(st.get("ignored", []), np.int64).tolist())
            lo, hi = float(np.min(x)), float(np.max(x))
            span = max(hi - lo, 1e-6)
            ax.set_ylim(lo - 0.05 * span, hi + 0.2 * span)               # room above the beats for the label ticks
            for q in np.asarray(st["labels"], np.int64):
                ax.axvline(q / FS, ymin=0.9, ymax=1.0, color="#E69F00" if int(q) in ign else "#CC0000", lw=0.8)
            ax.set_xlim(0, len(x) / FS)
            ax.tick_params(labelsize=7)
            ax.set_ylabel("mV", fontsize=7)
            extra = (f"near it {r['near']}, at a label {r['at_label']} {r['at_symbols']}, beat learnt without the "
                     f"likeness: {r['learnt']}" if "near" in r else
                     f"kept: {', '.join(r.get('kinds', []))}; the labels inside: {r.get('reasons', {})}")
            ax.set_title(f"{name} at {r['at_sec']:.1f} s: {kind}; {UW.kind_of(r)}, {r['gap_sec']:.1f} s; labels "
                         f"inside {r['inside_symbols']}; {extra}", fontsize=6.5, loc="left")
        axes[-1, 0].set_xlabel("s in the 40 s window; dark grey: the interval (dashed: the part searched); light grey: "
                               "10 s either side; blue circles: the detector's beats (filled: alike the patch-on "
                               "beat)\ngreen triangles: beats the search took, grey crosses: turned down; ticks at the "
                               "top: the labels (orange: Q or another ignore symbol)", fontsize=7)
        fig.tight_layout()
        f = out / f"page_{page // PER_PAGE + 1}.png"
        fig.savefig(f, dpi=110)
        plt.close(fig)
        files.append(str(f))
    return files


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=Path, default=RESULTS, help="the results of experiments/gap_search_eval.py")
    ap.add_argument("--extra", type=Path, default=BM.EXTRA, help="where the new Icentia11k patients are")
    ap.add_argument("--gate-ckpt", type=Path, default=Path("checkpoints/quality_gate.pt"))
    ap.add_argument("--beat-ckpt", type=Path, default=BC.BEAT_CKPT)
    ap.add_argument("--limit", type=int, default=0, help="the first this many of its patients only (0: all)")
    ap.add_argument("--workers", type=int, default=max(1, min(4, (os.cpu_count() or 2) - 1)))
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args(argv)
    if not a.results.exists():
        print(f"no {a.results}: run experiments/gap_search_eval.py first")
        return 1
    for p, what in ((a.gate_ckpt, "quality gate"), (a.beat_ckpt, "beat model")):
        if not p.exists():
            print(f"no {what} at {p}")
            return 1
    res = json.loads(a.results.read_text())
    names = list(res.get("icentia_new", []))[:a.limit or None]
    kept = {k: r.get("gap_search", {}).get("record") for k, r in res.get("records", {}).items()}
    if not names:
        print(f"no new patients in {a.results}")
        return 1
    if a.workers > 1:
        os.environ.setdefault("OMP_NUM_THREADS", "1")
    t0 = time.time()
    print(f"  gap_search_eval.py's new patients: {len(names)}; {a.workers} workers", flush=True)
    per, notes = {}, []
    run_jobs([(TAG, DS, f"{p}_s00", a.extra, a.gate_ckpt, a.beat_ckpt) for p in names], a.workers, per, notes, t0)
    lines = report_lines(per, kept, notes)
    print("\nWHY THE SEARCH STILL SENDS: B (NO BEAT LEARNT, THE BEATS NEAR IT NOT ALIKE THE PATCH-ON BEAT) AND THE "
          "FINDINGS IT JUDGED AND KEPT\n" + "\n".join(lines))
    a.out.mkdir(parents=True, exist_ok=True)
    path = a.out / OUT_FILE
    keep = {n: {k: v for k, v in r.items() if k != "strips"} for n, r in per.items()}
    result = {"lines": lines, "records": keep, "notes": notes, "pictures": []}
    path.write_text(json.dumps(result, indent=1, default=float))           # kept even if the drawing fails
    result["pictures"] = draw(chosen(per), a.out)
    path.write_text(json.dumps(result, indent=1, default=float))
    print(f"\n{time.time() - t0:.0f} s; results in {path}; pictures: {', '.join(result['pictures']) or 'none'}",
          flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
