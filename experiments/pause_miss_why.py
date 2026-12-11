"""Why the app today missed true pauses built into the patients' own recordings: for each built pause now_p sent no
absence alert on in carry_recheck_eval.py, and each over 6 s it sent only a pause on, what stopped the alert.

    caffeinate -i python experiments/pause_miss_why.py
    python experiments/pause_miss_why.py --limit 20      # a quick look: the expected answer is not checked

Why. carry_recheck_eval.py (7 Dec 2026) built true pauses into the recordings of 410 records (new Icentia11k patients,
EDB, Fantasia): the labelled beats in the gap taken out by average beat subtraction, the patient's own noise and the
rest of the record kept. now_p, the app today with the beat model check, sent an absence alert on 887 of the 1,304
built: 326 of the 641 of 4.5 s, 561 of the 663 of 8 s; on 56 of the 8 s ones its alert was a pause, not an asystole.
The pictures of that run (the fixes' misses) showed waves inside a gap counted as beats, read by eye and not counted.
This counts, for each pause now_p missed, what stopped the alert. It changes nothing and judges nothing: any change it
suggests is judged again on patients nobody has looked at.

The first run (8 Dec 2026) found every pause again. Of the 417 with no alert: the beat model check 246 (202 of the
212 judge_local calls real), unreadable 112, cut 43, the decision layer 16 (an episode already open, each one); of the
56 alerted as a pause only: cut 43, unreadable 13. E1, E2 and E4 below not as expected, E3 and E5 as expected. Of the
655 beats the beat model counted inside those gaps, 624 lay at a QRS or T place of a beat taken out, a wide place
(from 60 ms before an R to 450 ms after it). In its 12 pictures, read by eye: the beat model's beats inside a gap sat
where beats were taken out, small leftovers showing there; in three unreadable ones, leftovers of the beats taken out
at their places. One picture showed a window holding 0.2 s of its gap, its unreadable piece 38 s long and its
artifact 40 s before the gap: from the second run, longer gap, unreadable and cut are decided on the windows holding
the gap whole, and unreadable says when the 0.5 mV lies outside the gap; and what the build left of the beats taken
out is measured (step 6).

The expected answer, set before the first run:
  E1. the 4.5 s pauses missed: more than half cut (the waves now_p counted inside left no piece over 3 s);
  E2. the waves that cut them, in each one's best window: more than half taken by the search-back;
  E3. the 8 s pauses missed: more than half unreadable (every piece over 3 s held 0.5 mV or more);
  E4. the beat model check and the decision layer together: under a tenth of the pauses missed;
  E5. the 8 s pauses alerted as a pause only: more than half cut (no piece over 6 s).
And, set after the first run's pictures, before the second run, on the pauses the beat model check cancelled:
  E6. the beat model's beats inside their gaps: more than half within NEAR_MS (60 ms) of the R of a beat taken out;
  E7. of those, more than half over twice the gap's own noise (both measured as the EC13 floor measures a beat);
  E8. what the build left where the beat model counted a beat taken out: its median under a fifth of that beat's own
      size before it was taken out.
  E6 and E7 holding: the beat model counted what the build left of the beats taken out, not beats in the noise.

What it does:
  1. From carry_recheck_eval.json: the built pauses now_p sent no absence alert on (the line: a gap over
     config.PAUSE_WARNING_SEC), and those over config.ASYSTOLE_CRITICAL_SEC it sent only a pause on (the line: over
     ASYSTOLE_CRITICAL_SEC).
  2. Each one built again as carry_recheck_eval.pause_case built it (build_pause; built differently: not found
     again), and now_p run on its stretch as there: the gate and the beat model on the stretch, the record's P wave
     and QRS template, window by window, its decision layer with the beat model check as carry_recheck_eval's
     version_run runs it. Found again when its alert on the gap (carry_recheck_eval.on_gap) is the run's.
  3. In each window that overlaps the gap by more than real_recount.OVERLAP: the pieces the detector's beats and the
     window's edges cut the gap into, each measured by the quiet rule as rate_engine.analyse measures it (trimmed by
     TRIM_SEC, quiet under config.ABSENCE_MAX_PTP_MV), and whether analyse's own longest quiet gap is the one they
     give; the waves the detector counted inside the gap (more than EDGE_SEC from its edge beats); the absence ours
     and the check found on it; the beat model's beats inside it; whether the decision layer's absence episode was
     open.
  4. The cause, the first of CAUSES that holds:
       not found again   built differently, or now_p's alert on it not the run's;
       decision layer    in a window the check found the absence on the gap, as strong as the line, and no alert
                         that strong was sent on it;
       beat model check  in a window ours found it, and in none did the check keep it;
     and in the windows holding the gap whole:
       longer gap        in one, a quiet piece of the gap over the line, the window's finding on a longer quiet gap
                         elsewhere in it;
       unreadable        in one, a piece over the line, none quiet: 0.5 mV or more inside every one;
       cut               in none, a piece over the line: the waves counted inside cut it;
       other             none of these (a flat window).
  5. Its best window, the one the cause rests on that shows most (cut: holding the gap whole, its longest piece;
     unreadable: its longest piece over the line; ties: the one centred nearest the gap; the others: the first). In
     it, the waves counted inside the gap, each with how the detector took it (its trace: normal, search-back or
     relearn) and where it lies among the gap's beats (its edge beats and the beats taken out): at a QRS or T place
     (QRS_T_SEC from an R), at a P place (P_SEC before an R) or between; unreadable: where the 0.5 mV is, outside
     the gap's own inside (its edge beats' trim, TRIM_SEC), at the QRS and T places only, or off them too.
  6. What the build left (leftovers), each measured as the EC13 floor measures a beat (peak to valley within
     config.QRS_AMP_HALF_MS of it): each beat the beat model counted inside the gap, how far from the nearest R of a
     beat taken out and its size; each beat taken out, the size left at its R, its size before, and whether the beat
     model counted a beat within NEAR_MS of it; the gap's noise, the median size at points of it FAR_SEC or more from
     every R.
  7. Counted by kind and length, patch-on QRS group, judge_local's verdict and whether a P wave was learnt; the
     expected answer checked (the pauses found again); pictures, up to PER_CAUSE of each cause: the best window, the
     beats the detector counted coloured by how it took them, the beat model's beats, the labels, the beats taken out.

Reads checkpoints/carry_recheck/carry_recheck_eval.json and the same records; writes
checkpoints/carry_recheck/pause_miss_why.json and checkpoints/carry_recheck/pause_miss_why/page_N.png (an earlier
run's pages removed first).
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
import beat_check_more as BM  # noqa: E402
import carry_fix_eval as CF  # noqa: E402
import carry_recheck_eval as G  # noqa: E402
import real_recount as RR  # noqa: E402
import template_guard_eval as TG  # noqa: E402

from munji_ai import config as C  # noqa: E402
from munji_ai.rules import qrs_detect as Q  # noqa: E402

FS = C.TARGET_FS
OURS, CHECK = BC.OURS, BC.CHECK
BASE = G.BASE                                    # now_p, the app today
RANK = G.RANK
LINES = {"pause": C.PAUSE_WARNING_SEC, "asystole": C.ASYSTOLE_CRITICAL_SEC}   # the alert due: a gap over this
CAUSES = ("not found again", "decision layer", "beat model check", "longer gap", "unreadable", "cut", "other")
HOWS = ("accepted: normal", "accepted: search-back", "accepted: relearn")
PLACES = ("QRS or T", "P", "between")
EDGE_SEC = 0.10                                  # a beat counted this near an edge beat of the gap is that beat
TRIM_SEC = (0.45, 0.25)                          # the quiet rule's trim after the beat before, before the beat after
QRS_T_SEC = (-0.06, 0.45)                        # a beat's QRS and T wave, from its R
P_SEC = 0.30                                     # its P wave: within this before its R, before QRS_T_SEC's start
DS_OF = {"icentia_new": "icentia11k", "edb": "edb", "fantasia": "fantasia"}
NEAR_MS = 60                                     # a beat model beat this near the R of a beat taken out is at it
FAR_SEC = 0.15                                   # the gap's noise: measured this far from every R or more ...
NOISE_STEP_SEC = 0.02                            # ... every this often
PER_CAUSE = 2                                    # pictures of each cause, for each line
PER_PAGE = 4
OUT_FILE = "pause_miss_why.json"
PIC_DIR = "pause_miss_why"


# ------------------------------------------------------------------ the pauses to explain
def todo_of(js: dict) -> list:
    """The built pauses to explain, by record: [(record key, [(row, target)])], each pause now_p sent no absence alert
    on (target pause) and each over config.ASYSTOLE_CRITICAL_SEC it sent only a pause on (target asystole)."""
    out = []
    for key in sorted(js["records"]):
        todo = []
        for p in js["records"][key].get("pauses", []):
            if not p.get("built"):
                continue
            k = p["versions"][BASE]["kind"]
            if k is None:
                todo.append((p, "pause"))
            elif k == "pause" and p["gap_len_sec"] > C.ASYSTOLE_CRITICAL_SEC:
                todo.append((p, "asystole"))
        if todo:
            out.append((key, todo))
    return out


# ------------------------------------------------------------------ one window
def places(n: int, refs) -> np.ndarray:
    """Each of n samples' place among the beats refs (samples): 0 at a QRS or T place (QRS_T_SEC from an R), 1 at a P
    place (P_SEC before an R, before QRS_T_SEC's start), 2 between (PLACES' order); a QRS or T place wins."""
    out = np.full(n, 2, np.int8)
    q0, q1, p0 = int(round(QRS_T_SEC[0] * FS)), int(round(QRS_T_SEC[1] * FS)), int(round(P_SEC * FS))
    for r in np.asarray(refs, np.int64):
        out[max(0, r - p0):max(0, min(n, r + q0))] = np.minimum(out[max(0, r - p0):max(0, min(n, r + q0))], 1)
    for r in np.asarray(refs, np.int64):
        out[max(0, r + q0):max(0, min(n, r + q1 + 1))] = 0
    return out


def pieces_of(x: np.ndarray, peaks) -> list:
    """The stretches between the detector's beats in a window, its edges counting as beats, as rate_engine.analyse
    counts them: [{lo, hi, sec, a, b, ptp, quiet}] (window samples); the inner part [a, b), its peak to peak and
    whether it is quiet, the quiet rule's measure trimmed as analyse trims (TRIM_SEC), for those over
    config.PAUSE_WARNING_SEC only (None for the others)."""
    edges = np.concatenate([[0], np.asarray(peaks, np.int64), [len(x) - 1]])
    after, before = int(TRIM_SEC[0] * FS), int(TRIM_SEC[1] * FS)
    out = []
    for i in range(len(edges) - 1):
        lo, hi = int(edges[i]), int(edges[i + 1])
        sec = (hi - lo) / FS
        a = b = ptp = quiet = None
        if sec > C.PAUSE_WARNING_SEC:
            a = lo + (after if i > 0 else 0)
            b = hi - (before if i + 1 < len(edges) - 1 else 0)
            a, b = (a, b) if b > a else (lo, hi)
            inner = x[a:b]
            ptp = float(np.ptp(inner)) if inner.size else 0.0
            quiet = not (inner.size and ptp >= C.ABSENCE_MAX_PTP_MV)
        out.append({"lo": lo, "hi": hi, "sec": sec, "a": a, "b": b, "ptp": ptp, "quiet": quiet})
    return out


def on_report(rep, s: int, gap) -> str | None:
    """The absence (None, pause or asystole) a report found on the gap (stretch samples): its finding, when its gap
    (the longest quiet one) overlaps the gap by more than real_recount.OVERLAP."""
    kinds = [f.kind for f in rep.findings if f.kind in ("pause", "asystole")]
    if not kinds or not rep.gap_at or RR.overlap((s + rep.gap_at[0], s + rep.gap_at[1]), gap) <= RR.OVERLAP:
        return None
    return max(kinds, key=RANK.get)


def look(x: np.ndarray, s: int, reps: dict, bm_in, whole: bool, gap, was_open: bool, level, last) -> dict:
    """What one window, starting at sample s of the stretch, showed of the built gap (stretch samples): the pieces
    of the gap (pieces_of, overlapping it by more than OVERLAP; lo and hi in the stretch), whether analyse's longest
    quiet gap is the one the pieces give (agree), the detector's beats and the beat model's inside the gap, the
    absence ours and the check found on it, whether the beat model covered the window, the decision layer's
    absence episode before it (open, its level, its last absence alert), and the detector's beats in the window."""
    rep = reps[OURS]
    peaks = np.asarray(rep.peaks, np.int64)
    every = pieces_of(x, peaks)
    longest = max((p for p in every if p["quiet"]), key=lambda p: p["sec"], default=None)
    agree = bool(rep.flat) or (tuple(rep.gap_at) if rep.gap_at else None) == (
        (longest["lo"], longest["hi"]) if longest else None)
    edge = int(EDGE_SEC * FS)
    inside = peaks[(peaks + s > gap[0] + edge) & (peaks + s < gap[1] - edge)] + s
    bm_in = np.asarray(bm_in, np.int64)
    bmi = bm_in[(bm_in + s > gap[0] + edge) & (bm_in + s < gap[1] - edge)] + s
    pieces = [{**p, **{k: None if p[k] is None else p[k] + s for k in ("lo", "hi", "a", "b")}} for p in every
              if RR.overlap((s + p["lo"], s + p["hi"]), gap) > RR.OVERLAP]
    return {"start": int(s), "whole": bool(s <= gap[0] and gap[1] < s + len(x)), "pieces": pieces, "agree": agree,
            "flat": bool(rep.flat), "inside": [int(p) for p in inside], "bm_inside": [int(p) for p in bmi],
            "covered": bool(whole), "ours": on_report(rep, s, gap), "check": on_report(reps[CHECK], s, gap),
            "gap_at_sec": (rep.gap_at[1] - rep.gap_at[0]) / FS if rep.gap_at else None,
            "open": bool(was_open), "level": level, "last": last, "peaks": [int(p) for p in peaks]}


def watched(ys: np.ndarray, skip, p5, bm, covered, pw, tpl, gap) -> tuple:
    """now_p on a built pause's stretch as carry_recheck_eval.version_run runs it, the beat model check's decision
    layer only (set the version first): (its alerts [(t, family, gap)], what each window overlapping the gap by more
    than OVERLAP showed (look))."""
    from munji_ai.decision.decision_layer import DecisionLayer
    from munji_ai.eval.eval_rules_holter import FAMILY_OF
    from munji_ai.rules import rate_engine as R

    import gate_rule_eval as GR

    win, step = int(C.RULES_WINDOW_SEC * FS), int(C.RULES_STRIDE_SEC * FS)
    cum = np.concatenate([[0], np.cumsum(np.asarray(skip, bool))])
    cov = np.concatenate([[0], np.cumsum(~np.asarray(covered, bool))])
    bm = np.sort(np.asarray(bm, np.int64))
    dl = DecisionLayer()
    alerts, looks, last = [], [], None
    for s in range(0, len(ys) - win + 1, step):
        t = (s + win) / FS
        if cum[s + win] - cum[s]:
            dl.on_rate(t, R.RateReport(), usable=True, lead_off=False, complete=False)
            continue
        ok = GR.usable(p5, s, win)["mean"] if p5 is not None else True
        whole = cov[s + win] - cov[s] == 0
        inside = bm[np.searchsorted(bm, s):np.searchsorted(bm, s + win)] - s
        x = ys[s:s + win]
        reps, _ = CF.reports(x, inside, whole, None, step, pw, tpl)
        ep = dl._rate.get("absence")
        was_open, level = bool(ep is not None and ep.active), dl._rate_level.get("absence")
        rep = reps[CHECK]
        g = (s + rep.gap_at[0], s + rep.gap_at[1]) if rep.gap_at else None
        new = [(t, FAMILY_OF[a.kind], g) for a in dl.on_rate(t, rep, usable=ok, lead_off=False)
               if a.severity != "info"]
        if RR.overlap((s, s + win - 1), gap) > RR.OVERLAP:
            looks.append(look(x, s, reps, inside, whole, gap, was_open, level, last))
        alerts += new
        for a in new:
            if a[1] == "absence":
                last = {"t": a[0], "kind": G.kind_of(a[2]) if a[2] else None,
                        "gap": [int(a[2][0]), int(a[2][1])] if a[2] else None}
    return alerts, looks


# ------------------------------------------------------------------ one pause
def cause_of(looks: list, target: str, again: bool) -> tuple:
    """(the cause, the windows it rests on): the first of CAUSES that holds (docstring), for the alert due (target:
    pause or asystole, over LINES[target]); the decision layer and the beat model check in any window on the gap, the
    others in the windows holding it whole."""
    line, want = LINES[target], RANK[target]
    if not again:
        return "not found again", []
    for name, holds in (("decision layer", lambda w: RANK[w["check"]] >= want),
                        ("beat model check", lambda w: RANK[w["ours"]] >= want)):
        on = [w for w in looks if holds(w)]
        if on:
            return name, on
    whole = [w for w in looks if w["whole"]]
    for name, holds in (("longer gap", lambda w: any(p["sec"] > line and p["quiet"] for p in w["pieces"])),
                        ("unreadable", lambda w: any(p["sec"] > line for p in w["pieces"]))):
        on = [w for w in whole if holds(w)]
        if on:
            return name, on
    if whole and not any(w["flat"] for w in whole):
        return "cut", whole
    return "other", whole or looks


def best_of(cause: str, on: list, line: float, gap=(0, 0)) -> dict | None:
    """The window a cause rests on that shows most (docstring); of those that show as much, the one centred
    nearest the gap (stretch samples)."""
    if not on:
        return None
    half, mid = int(C.RULES_WINDOW_SEC * FS) // 2, (gap[0] + gap[1]) / 2

    def off(w):
        return -abs(w["start"] + half - mid)

    if cause == "cut":
        return max(on, key=lambda w: (w["whole"], max((p["sec"] for p in w["pieces"]), default=0.0), off(w)))
    if cause == "unreadable":
        return max(on, key=lambda w: (max(p["sec"] for p in w["pieces"] if p["sec"] > line), off(w)))
    return on[0]


def traced_window(x: np.ndarray, pw, tpl) -> tuple:
    """The detector on one window, its trace on, as the rate engine calls it for now_p (no memory): (its beats,
    {R: (how the first event that accepted that R took it, the candidate's size)})."""
    trace = []
    peaks, _ = Q.detect_qrs(x, FS, min_amp_mv=C.QRS_MIN_AMP_MV, count_rejected=True, trace=trace, p_wave=pw,
                            template=tpl)
    how = {}
    for e in trace:
        if str(e[2]).startswith("accepted") and int(e[1]) not in how:
            how[int(e[1])] = (str(e[2]), float(e[3]))
    return np.asarray(peaks, np.int64), how


def why_of(cause: str, best: dict | None, ys: np.ndarray, gap, codes: np.ndarray, line: float, s0: int,
           left: dict | None = None) -> tuple:
    """(a line saying why, more: what it rests on) for a cause, from its best window; the beat model check from the
    beat model's beats inside the gap (left, leftovers)."""
    if best is None:
        return "", {}
    if cause == "decision layer":
        last = best["last"]
        more = {"open": best["open"], "level": best["level"], "opened": None if last is None else {
            "kind": last["kind"], "t_from_gap_sec": last["t"] - gap[0] / FS,
            "gap": None if last["gap"] is None else [last["gap"][0] + s0, last["gap"][1] + s0]}}
        return ("an absence episode already open" if best["open"] else "not sent, no episode open"), more
    if cause == "beat model check":
        bms = (left or {}).get("bm", [])
        n = len(bms)
        k = sum(b["off_ms"] is not None and abs(b["off_ms"]) <= NEAR_MS for b in bms)
        return (f"the beat model counted {n} beat{'s' * (n != 1)} inside, {k} within {NEAR_MS} ms of a beat taken "
                "out" if n else "the beat model counted none inside"), {}
    if cause == "longer gap":
        return f"a quiet gap of {best['gap_at_sec']:.1f} s elsewhere in the window", {}
    if cause == "unreadable":
        p = max((p for p in best["pieces"] if p["sec"] > line), key=lambda p: p["sec"])
        after, before = int(TRIM_SEC[0] * FS), int(TRIM_SEC[1] * FS)
        a, b = max(p["a"], gap[0] + after), min(p["b"], gap[1] - before)
        inner = ys[a:b] if b > a else ys[:0]
        ptp_gap = float(np.ptp(inner)) if inner.size else 0.0
        ptp_off = None
        if ptp_gap < C.ABSENCE_MAX_PTP_MV:
            where = "outside the gap"
        else:
            off = inner[codes[a:b] != 0]
            ptp_off = float(np.ptp(off)) if off.size else 0.0
            where = "off them too" if ptp_off >= C.ABSENCE_MAX_PTP_MV else "at the QRS or T places only"
        more = {"ptp": p["ptp"], "ptp_gap": ptp_gap, "ptp_off": ptp_off, "where": where}
        return f"{p['ptp']:.2f} mV inside, {where}", more
    if cause == "cut":
        n = len(best["inside"])
        return f"{n} wave{'s' * (n != 1)} counted inside", {}
    return "a flat window" if best["flat"] else "", {}


def leftovers(ys: np.ndarray, orig: np.ndarray, gap, taken, bm) -> dict:
    """What the build left of the beats taken out, and the beat model's beats inside the gap (all samples of the
    stretch; orig, the stretch as recorded), each measured as the EC13 floor measures a beat
    (rate_engine.qrs_amplitudes_mv: peak to valley within config.QRS_AMP_HALF_MS): each beat model beat inside the gap
    (more than EDGE_SEC from its edge beats), how far from the nearest R of a beat taken out (ms) and its size; each
    beat taken out, the size left at its R, its own size before, and whether the beat model counted a beat within
    NEAR_MS of it; the gap's noise, the median size at points of it FAR_SEC from every R or more (its edge beats'
    too), every NOISE_STEP_SEC."""
    from munji_ai.rules import rate_engine as R

    taken, bm = np.asarray(taken, np.int64), np.asarray(bm, np.int64)
    edge, near, far = int(EDGE_SEC * FS), int(NEAR_MS / 1000.0 * FS), int(FAR_SEC * FS)
    inside = bm[(bm > gap[0] + edge) & (bm < gap[1] - edge)]
    refs = np.r_[gap[0], taken, gap[1]]
    pts = np.arange(gap[0] + far, gap[1] - far + 1, max(1, int(NOISE_STEP_SEC * FS)))
    if pts.size:
        pts = pts[np.min(np.abs(pts[:, None] - refs[None, :]), axis=1) >= far]
    noise = float(np.median(R.qrs_amplitudes_mv(ys, pts, FS))) if pts.size else None
    size = R.qrs_amplitudes_mv(ys, inside, FS)
    out_bm = [{"at": int(b), "off_ms": float(1000.0 * (b - taken[np.argmin(np.abs(taken - b))]) / FS)
               if taken.size else None, "size_mv": float(z)} for b, z in zip(inside, size)]
    left, was = R.qrs_amplitudes_mv(ys, taken, FS), R.qrs_amplitudes_mv(orig, taken, FS)
    out_taken = [{"at": int(t), "size_mv": float(z), "beat_mv": float(w),
                  "counted": bool(inside.size and np.min(np.abs(inside - t)) <= near)}
                 for t, z, w in zip(taken, left, was)]
    return {"noise_mv": noise, "bm": out_bm, "taken": out_taken}


def strip_of(row: dict, cause: str, why: str, x, b0: int, s0: int, kept, beats, gap, peaks, how: dict,
             bm_win) -> dict:
    """One picture's data: the best window x (b0 in the stretch, which starts at sample s0 of the record), the labels,
    the beats taken out and the gap in it, the detector's beats by how it took them, the beat model's beats."""
    start, n = b0 + s0, len(x)

    def within(v):
        v = np.asarray(v, np.int64) - start
        return v[(v >= 0) & (v < n)]

    marks = {h: [int(q) for q in peaks if how.get(int(q), ("",))[0] == h] for h in HOWS}
    marks["beat model"] = [int(q) for q in bm_win]
    title = (f"{row['record'].split('/')[-1]} at {row['start_sec']:.0f} s: built {row['kind']} of "
             f"{row['gap_len_sec']:.1f} s, judge_local {row['verdict']}; now_p sent {row['was'] or 'none'}, "
             f"{row['target']} due\n{cause}: {why}")
    return {"x": np.asarray(x, np.float32), "start": int(start), "ann": within(kept),
            "taken": within(beats[(beats > gap[0]) & (beats < gap[1])]),
            "gap": (int(gap[0] - start), int(gap[1] - start)), "marks": marks, "title": title,
            "record": row["record"], "at": row["start_sec"], "target": row["target"], "cause": cause}


def pause_why(key: str, p: dict, target: str, sig, beats, skip, valid, pw, tpl, gate_ckpt, model) -> tuple:
    """One built pause now_p missed, or sent too weak an alert on, built again and run again, with its cause
    (CAUSES): (its row, its picture's data or None)."""
    win = int(C.RULES_WINDOW_SEC * FS)
    c, kind, gap_sec = int(p["centre"]), p["kind"], p["gap_sec"]
    s = c - win // 2
    was, line = p["versions"][BASE]["kind"], LINES[target]
    row = {"record": key, "start_sec": s / FS, "centre": c, "kind": kind, "gap_sec": gap_sec,
           "gap_len_sec": p["gap_len_sec"], "gap": [int(v) for v in p["gap"]], "verdict": p["local"]["verdict"],
           "target": target, "was": was}
    y, kept, gap = G.build_pause(sig, beats, c, kind, gap_sec)
    if y is None or [int(gap[0]), int(gap[1])] != row["gap"]:
        row.update(now=None, cause="not found again", why="built differently", windows=0, waves=[], bm_inside=[],
                   more={})
        return row, None
    s0, s1 = s - int(G.HISTORY_SEC * FS), s + win + int(G.AFTER_SEC * FS)
    ys = y[s0:s1]
    p5 = BC.RG.gate_blocks(gate_ckpt, ys)
    bm, covered, errors = BC.beat_model_beats(ys, p5, np.asarray(valid[s0:s1], bool), model)
    bm = np.sort(np.asarray(bm, np.int64))
    g = (gap[0] - s0, gap[1] - s0)
    taken = beats[(beats > gap[0]) & (beats < gap[1])] - s0
    codes = places(len(ys), np.r_[g[0], taken, g[1]])
    left = leftovers(ys, sig[s0:s1], g, taken, bm)
    TG.set_version(BASE)
    try:
        alerts, looks = watched(ys, np.asarray(skip[s0:s1], bool), p5, bm, covered, pw, tpl, g)
        now = G.on_gap(alerts, g)["kind"]
        cause, on = cause_of(looks, target, now == was)
        best = best_of(cause, on, line, g)
        why, more = why_of(cause, best, ys, g, codes, line, s0, left)
        waves, strip = [], None
        if best is not None:
            b0 = best["start"]
            xb = ys[b0:b0 + win]
            peaks, how = traced_window(xb, pw, tpl)
            more["same_trace"] = bool(np.array_equal(peaks, np.asarray(best["peaks"], np.int64)))
            waves = [{"at": int(q + s0), "how": how.get(q - b0, ("not traced", None))[0],
                      "amp": how.get(q - b0, (None, None))[1], "place": PLACES[codes[q]]} for q in best["inside"]]
            strip = strip_of(row, cause, why, xb, b0, s0, kept, beats, gap, peaks, how,
                             bm[(bm >= b0) & (bm < b0 + win)] - b0)
    finally:
        TG.restore()
    row.update(now=now, cause=cause, why=why, errors=errors, windows=len(looks),
               with_piece_over=sum(any(q["sec"] > line for q in w["pieces"]) for w in looks),
               with_quiet_over=sum(any(q["sec"] > line and q["quiet"] for q in w["pieces"]) for w in looks),
               ours_on=sum(RANK[w["ours"]] >= RANK[target] for w in looks),
               check_on=sum(RANK[w["check"]] >= RANK[target] for w in looks),
               agree=all(w["agree"] for w in looks),
               best=None if best is None else {
                   "start_sec": (best["start"] + s0) / FS, "whole": best["whole"], "covered": best["covered"],
                   "pieces": [{"sec": q["sec"], "ptp": q["ptp"], "quiet": q["quiet"]} for q in best["pieces"]]},
               waves=waves, more=more, noise_mv=left["noise_mv"],
               bm_inside=[{**b, "at": b["at"] + s0, "place": PLACES[codes[b["at"]]]} for b in left["bm"]],
               taken=[{**t, "at": t["at"] + s0} for t in left["taken"]])
    return row, strip


# ------------------------------------------------------------------ one record
def record_job(args: tuple) -> tuple:
    """One record's pauses to explain (pause_why), the record loaded and learnt as carry_recheck_eval.record_job
    loads it: (record key, rows, pictures' data, note)."""
    key, ds, name, raw, gate_ckpt, beat_ckpt, todo = args
    try:
        from munji_ai.data import template_pairs as TP
        from munji_ai.eval import eval_rules_holter as H

        sig, beats, skip = BC.W.load(name, raw, ds)
        beats = np.sort(np.asarray(beats, np.int64))
        valid = ~H.missing_mask(ds, name, raw, len(sig))
        tpl, _, pw = CF.learnt(sig, TP.TEMPLATE_SEARCH_SEC)
        model = BC.segmenter(beat_ckpt)
        rows, strips = [], []
        for p, target in todo:
            try:
                row, st = pause_why(key, p, target, sig, beats, skip, valid, pw, tpl, gate_ckpt, model)
            except Exception as err:                     # one pause: named, left out of the counts
                row, st = {"record": key, "start_sec": (int(p["centre"]) - int(C.RULES_WINDOW_SEC * FS) // 2) / FS,
                           "kind": p["kind"], "gap_sec": p["gap_sec"], "target": target, "cause": "error",
                           "why": f"{type(err).__name__}: {err}"}, None
            rows.append(row)
            if st is not None:
                strips.append(st)
        return key, rows, strips, ""
    except Exception as e:                                       # report, do not stop the run
        return key, [], [], f"{type(e).__name__}: {e}"
    finally:
        TG.restore()


def run_jobs(jobs: list, workers: int, t0: float) -> tuple:
    """record_job over the jobs: (rows, pictures' data, notes)."""
    import pause_miss_why as M                               # by module name, so spawned workers find it

    rows, strips, notes = [], [], []
    if workers <= 1:
        results = map(M.record_job, jobs)
    else:
        import multiprocessing

        ex = ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"))
        results = (f.result() for f in as_completed([ex.submit(M.record_job, j) for j in jobs]))
    for i, (key, r, st, note) in enumerate(results):
        rows += r
        strips += st
        if note:
            notes.append(f"{key}: {note}")
        print(f"  {i + 1}/{len(jobs)}  {key}: {len(r)} pause{'s' * (len(r) != 1)}  {time.time() - t0:.0f} s"
              + (f"  ({note})" if note else ""), flush=True)
    if workers > 1:
        ex.shutdown()
    return rows, strips, notes


# ------------------------------------------------------------------ counted
def found(rows: list) -> list:
    """The pauses found again: their cause stands."""
    return [r for r in rows if r["cause"] not in ("not found again", "error")]


def med(v: list) -> float | None:
    """The median, None of nothing."""
    return float(np.median(v)) if len(v) else None


def leftover_rows(rs: list) -> tuple:
    """For the pauses the beat model check cancelled among rs: (the beat model's beats inside their gaps [(beat,
    row)], those within NEAR_MS of the R of a beat taken out, the beats taken out the beat model counted, those it did
    not)."""
    bmc = [r for r in rs if r["cause"] == "beat model check"]
    bms = [(b, r) for r in bmc for b in r.get("bm_inside", [])]
    near = [(b, r) for b, r in bms if b.get("off_ms") is not None and abs(b["off_ms"]) <= NEAR_MS]
    taken = [t for r in bmc for t in r.get("taken", [])]
    return bms, near, [t for t in taken if t["counted"]], [t for t in taken if not t["counted"]]


def tally(rows: list) -> dict:
    """For each alert due (target): the causes, all and by kind and length, patch-on QRS group, judge_local's verdict
    and whether a P wave was learnt; the waves that cut (how taken, where by kind), the unreadable (where the 0.5 mV
    is), the beat model's beats inside and what the build left (leftovers), the decision layer's open episodes; the
    windows that do not agree with analyse, the best windows whose trace does not give their beats."""
    out = {}
    for target in LINES:
        rs = [r for r in rows if r["target"] == target]

        def by(f):
            d = {}
            for r in rs:
                d.setdefault(str(f(r)), Counter())[r["cause"]] += 1
            return {k: dict(v) for k, v in sorted(d.items())}

        cut = [r for r in rs if r["cause"] == "cut"]
        waves = [w for r in cut for w in r["waves"]]
        unread = [r for r in rs if r["cause"] == "unreadable"]
        bmc = [r for r in rs if r["cause"] == "beat model check"]
        dlr = [r for r in rs if r["cause"] == "decision layer"]
        out[target] = {
            "pauses": len(rs), "found_again": len(found(rs)), "causes": dict(Counter(r["cause"] for r in rs)),
            "by_case": by(lambda r: f"{r['kind']} {r['gap_sec']}"), "by_group": by(lambda r: r.get("group")),
            "by_verdict": by(lambda r: r.get("verdict")),
            "by_p_wave": by(lambda r: "learnt" if r.get("p_wave") else "none"),
            "cut": {"pauses": len(cut), "waves": len(waves), "how": dict(Counter(w["how"] for w in waves)),
                    "place": {k: dict(Counter(w["place"] for r in cut if r["kind"] == k for w in r["waves"]))
                              for k in ("asystole", "block")},
                    "per_pause": float(np.median([len(r["waves"]) for r in cut])) if cut else None},
            "unreadable": {"pauses": len(unread), "where": dict(Counter(r["more"].get("where") for r in unread)),
                           "ptp_median": float(np.median([r["more"]["ptp"] for r in unread])) if unread else None},
            "beat_model": beat_model_tally(bmc),
            "decision_layer": {"pauses": len(dlr), "open": sum(bool(r["more"].get("open")) for r in dlr)},
            "disagree": sum(not r.get("agree", True) for r in found(rs)),
            "trace_differs": sum(not r.get("more", {}).get("same_trace", True) for r in found(rs))}
    return out


def beat_model_tally(bmc: list) -> dict:
    """The pauses the beat model check cancelled: how many with its beats inside, where they lie, how many within
    NEAR_MS of a beat taken out and of those how many over twice the gap's noise; the leftovers of the beats taken
    out, those it counted and those it did not (median sizes, and the counted ones' over the beat's own size)."""
    bms, near, counted, missed = leftover_rows(bmc)
    ratio = [b["size_mv"] / r["noise_mv"] for b, r in near if r.get("noise_mv")]
    return {"pauses": len(bmc), "with_beats_inside": sum(bool(r["bm_inside"]) for r in bmc),
            "place": dict(Counter(b["place"] for b, _ in bms)), "beats": len(bms), "near": len(near),
            "over_twice_noise": sum(x > 2 for x in ratio), "over_noise_median": med(ratio),
            "noise_median_mv": med([r["noise_mv"] for r in bmc if r.get("noise_mv") is not None]),
            "counted_median_mv": med([t["size_mv"] for t in counted]),
            "counted_share_median": med([t["size_mv"] / t["beat_mv"] for t in counted if t["beat_mv"] > 0]),
            "missed_median_mv": med([t["size_mv"] for t in missed]), "taken_counted": len(counted),
            "taken": len(counted) + len(missed)}


def expected(rows: list) -> list:
    """The expected answer (docstring), checked on the pauses found again: [{name, what, value, n, median,
    as_expected}], value a share (a median where median) and as_expected None with nothing to judge."""
    rs = found(rows)
    miss = [r for r in rs if r["target"] == "pause"]
    m45, m8 = [r for r in miss if r["gap_sec"] == 4.5], [r for r in miss if r["gap_sec"] == 8.0]
    weak = [r for r in rs if r["target"] == "asystole"]
    waves = [w for r in m45 if r["cause"] == "cut" for w in r["waves"]]
    tests = (("E1", "the 4.5 s pauses missed: more than half cut", [r["cause"] == "cut" for r in m45], 0.5, True),
             ("E2", "the waves that cut them: more than half taken by the search-back",
              [w["how"] == "accepted: search-back" for w in waves], 0.5, True),
             ("E3", "the 8 s pauses missed: more than half unreadable", [r["cause"] == "unreadable" for r in m8],
              0.5, True),
             ("E4", "the beat model check and the decision layer: under a tenth of the pauses missed",
              [r["cause"] in ("beat model check", "decision layer") for r in miss], 0.1, False),
             ("E5", "the 8 s pauses alerted as a pause only: more than half cut", [r["cause"] == "cut" for r in weak],
              0.5, True))
    bms, near, counted, _ = leftover_rows(miss)
    out = []
    for name, what, hits, at, more in tests:
        share = sum(hits) / len(hits) if hits else None
        ok = None if share is None else (share > at if more else share < at)
        out.append({"name": name, "what": what, "value": share, "n": len(hits), "median": False, "as_expected": ok})
    near_noise = [(b, r) for b, r in near if r.get("noise_mv") is not None]
    shares = [t["size_mv"] / t["beat_mv"] for t in counted if t["beat_mv"] > 0]
    for name, what, hits in (("E6", f"the beat model's beats inside the pauses its check cancelled: more than half "
                                    f"within {NEAR_MS} ms of the R of a beat taken out",
                              [abs(b["off_ms"]) <= NEAR_MS if b.get("off_ms") is not None else False for b, _ in bms]),
                             ("E7", "of those, more than half over twice the gap's noise",
                              [b["size_mv"] > 2 * r["noise_mv"] for b, r in near_noise])):
        share = sum(hits) / len(hits) if hits else None
        out.append({"name": name, "what": what, "value": share, "n": len(hits), "median": False,
                    "as_expected": None if share is None else share > 0.5})
    m = med(shares)
    out.append({"name": "E8", "what": "what the build left of the beats taken out where the beat model counted a "
                                      "beat: its median under a fifth of the beat's own size", "value": m,
                "n": len(shares), "median": True, "as_expected": None if m is None else m < 0.2})
    return out


def counts(d: dict, order=CAUSES) -> str:
    """'cut 3, unreadable 2' in order, the rest after."""
    keys = [k for k in order if k in d] + sorted(k for k in d if k not in order)
    return ", ".join(f"{k} {d[k]}" for k in keys) or "none"


def num(v, f: str, unit: str = "") -> str:
    """v formatted as f with its unit, or 'none'."""
    return "none" if v is None else format(v, f) + unit


def short(how: dict) -> str:
    """'normal 2, search-back 5' for counts by HOWS."""
    return counts({k.split(": ", 1)[-1]: v for k, v in how.items()}, [h.split(": ", 1)[-1] for h in HOWS])


def joined(by: dict, names: dict | None = None) -> str:
    """'a (5): cut 3, unreadable 2; b (1): cut 1' for counts by something."""
    return "; ".join(f"{(names or {}).get(k, k)} ({sum(d.values())}): {counts(d)}" for k, d in by.items())


def report(rows: list, t: dict, exp: list, judged: bool) -> list:
    """The lines printed and kept."""
    groups = {"under": f"patch-on QRS under {C.SMALL_QRS_MV} mV", "over": f"{C.SMALL_QRS_MV} mV or more",
              "none": "no patch-on QRS"}
    lines = []
    for target, what in (("pause", f"no absence alert (due: a gap over {LINES['pause']:.0f} s)"),
                         ("asystole", f"a pause only, over {LINES['asystole']:.0f} s (due: an asystole)")):
        tt = t[target]
        lines.append(f"  {what}: {tt['pauses']} built pauses, found again {tt['found_again']}")
        if not tt["pauses"]:
            continue
        lines.append(f"    causes: {counts(tt['causes'])}")
        for case, d in tt["by_case"].items():
            lines.append(f"    {case} s ({sum(d.values())}): {counts(d)}")
        lines.append("    " + joined(tt["by_group"], groups))
        lines.append("    judge_local " + joined(tt["by_verdict"]))
        lines.append("    P wave " + joined(tt["by_p_wave"]))
        cu = tt["cut"]
        if cu["pauses"]:
            lines.append(f"    the waves that cut, in each one's best window: {cu['waves']} in {cu['pauses']} pauses "
                         f"(median {cu['per_pause']:g} a pause); taken: {short(cu['how'])}")
            lines.append("      where: " + "; ".join(f"{k} builds {counts(d, PLACES)}" for k, d in cu["place"].items()
                                                     if d))
        un = tt["unreadable"]
        if un["pauses"]:
            lines.append(f"    unreadable: {counts(un['where'])}; median {un['ptp_median']:.2f} mV inside")
        bmc = tt["beat_model"]
        if bmc["pauses"]:
            lines.append(f"    beat model check: the beat model counted beats inside in {bmc['with_beats_inside']} of "
                         f"{bmc['pauses']}; where: {counts(bmc['place'], PLACES)}")
            lines.append(f"      its {bmc['beats']} beats inside: {bmc['near']} within {NEAR_MS} ms of the R of a beat "
                         f"taken out, {bmc['over_twice_noise']} of those over twice the gap's noise (the gap's noise: "
                         f"median {num(bmc['noise_median_mv'], '.3f', ' mV')})")
            lines.append(f"      left of the {bmc['taken']} beats taken out: the {bmc['taken_counted']} it counted, "
                         f"median {num(bmc['counted_median_mv'], '.2f', ' mV')} ("
                         f"{num(bmc['counted_share_median'], '.0%', ' of the beat')}); the others, median "
                         f"{num(bmc['missed_median_mv'], '.2f', ' mV')}")
        dl = tt["decision_layer"]
        if dl["pauses"]:
            lines.append(f"    decision layer: an absence episode already open in {dl['open']} of {dl['pauses']}")
        if tt["disagree"] or tt["trace_differs"]:
            lines.append(f"    note: {tt['disagree']} with a window measured otherwise than analyse; "
                         f"{tt['trace_differs']} with a best window whose trace gives other beats")
    lost = [r for r in rows if r["cause"] in ("not found again", "error")]
    if lost:
        lines.append("  not found again or failed: " + "; ".join(
            f"{r['record']} at {r['start_sec']:.0f} s ({r['why']})" for r in lost[:10])
            + (f" and {len(lost) - 10} more" if len(lost) > 10 else ""))
    lines.append("  the expected answer (E1 to E5 set before the first run, E6 to E8 before this one):")
    if not judged:
        lines.append("    not checked: a quick look")
    for e in exp:
        got = f"median {e['value']:.0%}, of {e['n']}" if e["median"] and e["value"] is not None else (
            f"{e['value']:.0%} of {e['n']}" if e["value"] is not None else "")
        word = ("nothing to judge" if e["as_expected"] is None else
                f"{got} -> " + ("as expected" if e["as_expected"] else "NOT as expected"))
        lines.append(f"    {e['name']}. {e['what']}: {word}")
    return lines


# ------------------------------------------------------------------ pictures
def chosen(strips: list) -> list:
    """Up to PER_CAUSE pictures of each cause for each alert due, spread through the records."""
    out = []
    for target in LINES:
        for cause in CAUSES:
            st = sorted((s for s in strips if s["target"] == target and s["cause"] == cause),
                        key=lambda s: (s["record"], s["at"]))
            if st:
                idx = sorted(set(np.linspace(0, len(st) - 1, min(PER_CAUSE, len(st))).round().astype(int).tolist()))
                out += [st[i] for i in idx]
    return out


def draw(strips: list, out: Path) -> list:
    """PER_PAGE pictures to a file: the best window and a close-up of its gap; under the trace the labels and the
    beats taken out, the gap shaded; above it the beat model's beats and the beats the detector counted, coloured by
    how it took them. An earlier run's pages in out are removed first."""
    if out.exists():
        for old in out.glob("page_*.png"):
            old.unlink()
    if not strips:
        return []
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    colours = {"trace": "#333333", "label": "#0072B2", "taken": "#999999", "gap": "#DDDDDD", "beat model": "#009E73",
               "accepted: normal": "#E69F00", "accepted: search-back": "#D55E00", "accepted: relearn": "#CC79A7"}
    above = ("beat model",) + HOWS
    names = ["labelled beats", "beats taken out", "the beat model's beats", "now_p, normal", "now_p, search-back",
             "now_p, relearn", "the gap"]
    handles = ([Line2D([], [], color=colours[k], lw=2) for k in ("label", "taken") + above]
               + [Patch(color=colours["gap"])])
    out.mkdir(parents=True, exist_ok=True)
    files = []
    for page in range(0, len(strips), PER_PAGE):
        part = strips[page:page + PER_PAGE]
        tall = 3.0 * len(part) + 0.7
        fig, axes = plt.subplots(len(part), 2, figsize=(15, tall), squeeze=False, gridspec_kw={"width_ratios": [3, 2]})
        for row, st in zip(axes, part):
            x = np.asarray(st["x"], float)
            t0 = st["start"] / FS
            g0, g1 = st["gap"]
            pad = int(2 * FS)
            for ax, (lo, hi) in zip(row, ((0, len(x)), (max(0, g0 - pad), min(len(x), g1 + pad)))):
                k = np.arange(lo, hi)
                ax.plot(t0 + k / FS, x[lo:hi], color=colours["trace"], lw=0.7)
                ax.axvspan(t0 + g0 / FS, t0 + g1 / FS, color=colours["gap"], zorder=0)
                top, bot = float(np.max(x[lo:hi])), float(np.min(x[lo:hi]))
                h = max(top - bot, 1e-6)
                for what, colour in (("ann", "label"), ("taken", "taken")):
                    p = np.asarray(st[what], float)
                    p = p[(p >= lo) & (p < hi)]
                    ax.vlines(t0 + p / FS, bot - 0.12 * h, bot - 0.04 * h, color=colours[colour], lw=1.4)
                for i, m in enumerate(above):
                    p = np.asarray(st["marks"].get(m, []), float)
                    p = p[(p >= lo) & (p < hi)]
                    y0 = top + (0.06 + 0.1 * i) * h
                    ax.vlines(t0 + p / FS, y0, y0 + 0.08 * h, color=colours[m], lw=1.4)
                ax.set_ylim(bot - 0.2 * h, top + (0.1 + 0.1 * len(above)) * h)
                ax.set_ylabel("mV", fontsize=8)
                ax.tick_params(labelsize=7)
            row[0].set_title(st["title"], fontsize=8, loc="left")
            row[1].set_title("close up", fontsize=8, loc="left")
        for ax in axes[-1]:
            ax.set_xlabel("s in the record", fontsize=8)
        fig.legend(handles, names, loc="upper center", ncol=len(names), frameon=False, fontsize=8)
        fig.tight_layout(rect=(0, 0, 1, 1 - 0.7 / tall))
        f = out / f"page_{page // PER_PAGE + 1}.png"
        fig.savefig(f, dpi=110)
        plt.close(fig)
        files.append(str(f))
    return files


# ------------------------------------------------------------------ running
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--results", type=Path, default=G.OUT / G.OUT_FILE, help="carry_recheck_eval.py's results")
    ap.add_argument("--raw", type=Path, default=C.RAW_DIR)
    ap.add_argument("--extra", type=Path, default=BM.EXTRA, help="where the new Icentia11k patients were fetched")
    ap.add_argument("--gate-ckpt", type=Path, default=Path("checkpoints/quality_gate.pt"))
    ap.add_argument("--beat-ckpt", type=Path, default=BC.BEAT_CKPT)
    ap.add_argument("--limit", type=int, default=None, help="this many pauses only: a quick look, not checked")
    ap.add_argument("--workers", type=int, default=max(1, min(4, (os.cpu_count() or 2) - 1)))
    ap.add_argument("--out", type=Path, default=G.OUT)
    a = ap.parse_args(argv)
    t0 = time.time()
    if not a.results.exists():
        print(f"no {a.results}: run experiments/carry_recheck_eval.py first")
        return 1
    for p, what in ((a.gate_ckpt, "quality gate"), (a.beat_ckpt, "beat model")):
        if not p.exists():
            print(f"no {what} at {p}")
            return 1
    js = json.loads(a.results.read_text())
    todo = todo_of(js)
    n = {t: sum(tt == t for _, ps in todo for _, tt in ps) for t in LINES}
    if a.limit is not None:
        left, cut = a.limit, []
        for key, ps in todo:
            if left > 0:
                cut.append((key, ps[:left]))
                left -= len(cut[-1][1])
        todo = cut
    print(f"from {a.results}: {n['pause']} built pauses now_p sent no absence alert on, {n['asystole']} over "
          f"{LINES['asystole']:.0f} s it sent a pause only on; in {len(todo)} records"
          + (f" (a quick look: {sum(len(ps) for _, ps in todo)} of them)" if a.limit is not None else ""), flush=True)
    jobs, notes = [], []
    for key, ps in todo:
        tag, name = key.split("/", 1)
        if tag not in DS_OF:
            notes.append(f"{key}: not a source with built pauses")
            continue
        jobs.append((key, DS_OF[tag], name, a.extra if tag.startswith("icentia") else a.raw, a.gate_ckpt,
                     a.beat_ckpt, ps))
    if a.workers > 1:
        os.environ.setdefault("OMP_NUM_THREADS", "1")
    rows, strips, more_notes = run_jobs(jobs, a.workers, t0)
    notes += more_notes
    for r in rows:
        rec = js["records"].get(r["record"], {})
        r.update(group=rec.get("group"), size_mv=rec.get("size_mv"),
                 p_wave=bool((rec.get("p_wave") or {}).get("found")), template=bool(rec.get("template")))
    rows.sort(key=lambda r: (r["record"], r["start_sec"]))
    judged = a.limit is None
    t = tally(rows)
    exp = expected(rows) if judged else []
    lines = report(rows, t, exp, judged)
    print("\nWHY THE APP TODAY MISSED BUILT TRUE PAUSES (now_p, with the beat model check)\n" + "\n".join(lines))
    if notes:
        print("  not run: " + "; ".join(notes))
    a.out.mkdir(parents=True, exist_ok=True)
    path = a.out / OUT_FILE
    result = {"lines": lines, "judged": judged, "expected": exp, "tally": t, "rows": rows, "notes": notes,
              "results": str(a.results), "pictures": []}
    path.write_text(json.dumps(result, indent=1, default=float))           # kept even if the drawing fails
    result["pictures"] = draw(chosen(strips), a.out / PIC_DIR)
    path.write_text(json.dumps(result, indent=1, default=float))
    print(f"\n{time.time() - t0:.0f} s; results in {path}; pictures: {', '.join(result['pictures']) or 'none'}",
          flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
