"""Probe windows for the rate engine port: exports/rate_engine_probe.json. Windows that reach every decision of the
detector that the app's switches allow, and the detector's decisions (how many of each) on every window, the probe's
and the rate engine golden's.

    python -B -m munji_ai.export.rate_engine_probe            # writes exports/rate_engine_probe.json
    python -B -m munji_ai.export.rate_engine_probe --check    # makes everything again and compares

Expected (task 7-6a.0, written 17 December 2026 before the first run; the task's reference run, Linux, numpy 2.3.2,
scipy 1.16.1; ours). The random and block signals use numpy's exp and random generator, whose last bits may differ
between systems, so B, C and E may differ slightly on the Mac: then the differences are reported and nothing is
changed. D must be exactly the same: the golden's signals are stored in its file.
  A. 24 cases and 264 windows: 5 edge and 16 random cases, one window each; 3 block cases, 81 windows each; 243
     windows with a P wave (the block ones); a P wave learnt in each of the 3 block cases.
  B. the random windows kept: [1, 2, 7, 12, 14, 15, 17, 21, 28, 30, 49, 52, 60, 62, 63, 69].
  C. every one of the 20 reachable decisions happens in the probe alone; totals and windows that hold each:
       accepted: normal 5,823 / 225; accepted: search-back 33 / 19; accepted: relearn 18 / 9; floor 165 / 9;
       search-back: floor 176 / 7; relearn: floor 1,145 / 10; search-back: size rule 1,604 / 83;
       relearn: size rule 2,082 / 23; P wave 3,070 / 139; search-back: P wave 1,853 / 29; relearn: P wave 12,307 / 70;
       threshold 22,239 / 262; search-back: threshold 3,999 / 177; relearn: threshold 14,749 / 85;
       search-back took another beat 11 / 8; relearn: undone 5,114 / 81; memory: first 225 / 225;
       memory: added 5,216 / 203; memory: not added, size 138 / 15; memory: not added, interval 244 / 45.
     None of the 11 that are not reachable happens.
  D. the golden's windows: report_row is the stored row in 1,783 of 1,783; their trace totals and windows:
       accepted: normal 94,010 / 1,783; accepted: search-back 168 / 45; floor 331 / 19; search-back: floor 29 / 24;
       relearn: floor 5,435 / 43; search-back: size rule 3 / 3; threshold 132,194 / 1,755;
       search-back: threshold 8,267 / 330; relearn: threshold 2,460 / 43; search-back took another beat 84 / 37;
       relearn: undone 1,334 / 43; memory: first 1,783 / 1,783; memory: added 88,533 / 1,758;
       memory: not added, size 2,042 / 119; memory: not added, interval 1,652 / 553.
     Every other decision 0.
  E. the probe's reports: 2 flat windows (edge/zeros, edge/tiny_noise), each with one asystole finding of detail
     "flat trace; check the patch and the device"; 61 windows with under two beats (bpm null), 13 with a quiet gap
     (gap_at not empty), 11 called wide; 5,874 beats in all; findings: asystole 10, pause 5, extreme_bradycardia 149,
     profound_bradycardia 63, sustained_bradycardia 65, bradycardia 6, extreme_tachycardia 3, tachycardia 4.
  F. the file about 4.5 MB (pass: 4.0 to 5.0 MB); over 8 MB it is not written, and the run says so and stops.
  G. --check says "same" for every case and for golden_trace.
  H. tests/test_rate_engine_probe.py ALL PASS; tests/test_rate_engine_golden.py, tests/test_qrs_trace.py and
     tests/test_p_wave.py still pass, unchanged; git status shows only the two new files and the new JSON (the
     untracked files that were there before stay as they are).

Result (17 December 2026, the Mac, numpy 2.3.2, scipy 1.16.1, 11 s a run): A to H as expected, every number the
same as the reference run on Linux.
  A. 24 cases (5 edge, 16 random, 3 block), 264 windows; the block cases 81 windows each; 243 with a P wave; a P
     wave learnt in 3 of 3 block cases.
  B. [1, 2, 7, 12, 14, 15, 17, 21, 28, 30, 49, 52, 60, 62, 63, 69].
  C. 20 of 20 reachable decisions happen; every total and window count as expected; none of the 11 not reachable.
  D. 1,783 of 1,783 rows the stored row; every trace total and window count as expected; every other decision 0.
  E. 2 flat (edge/zeros, edge/tiny_noise), one asystole each with the device detail; 61 with bpm null (61 with
     under two beats), 13 with a quiet gap, 11 wide; 5,874 beats; the findings as expected.
  F. 4.5 MB.
  G. --check: each of the 24 cases "same", golden_trace "same", the whole file "same".
  H. tests/test_rate_engine_probe.py ALL PASS; tests/test_rate_engine_golden.py, tests/test_qrs_trace.py and
     tests/test_p_wave.py pass, unchanged; git status: the two new files and the new JSON, besides the untracked
     files that were there before.

Why. exports/rate_engine_golden.json holds 1,783 windows, but they never reach some of the detector's decisions: no
candidate is ever turned down as the patient's P wave, no beat is ever found by re-learning, the size rule never acts
in re-learning, no window is flat and none has under two beats. A Dart port whose P-wave check never fires, or whose
re-learning never accepts a beat, would still match every golden window, and the P-wave check is what keeps a heart
block from reading as a normal rate. This file adds windows that reach every decision the app's switches allow, and
records the detector's decisions on every window, so the port can be checked decision by decision, not only on the
beats it returns.

How. One window is analysed as the app calls it: rate_engine.analyse(x[end - 10000:end], 250, p_wave=pw), pw the
case's P wave or None. While analyse runs, rate_engine.detect_qrs is wrapped (put back after): the wrapper passes
trace=list to the real detect_qrs and returns what it returns. The window's trace is the count of each decision in
that list (its third item): {decision: count}, only the decisions that happened, in qrs_detect.TRACE_EVENTS order. A
flat window gives {}, because analyse stops before the detector. No model is read and no data is opened: the signals
are synthetic (tests/test_qrs_trace.py's ecg and loop, experiments/p_wave_eval.py's heart_block) or the golden's own.
The switches must be the app's (rate_engine_golden.SWITCHES) or the run stops.

The cases, 24, in this order, each signal float64 and kept whole once:
  edge (5, 10,000 samples, one window, no P wave): zeros; normal noise of 0.0002 mV (default_rng(11)); one beat at
    20 s (default_rng(12)); two beats at 10 and 11 s (default_rng(13)); beats of 0.1 mV every second from 0.5 s, noise
    0.005 mV (default_rng(14)), under the EC13 floor. Beats from tests/test_qrs_trace.py's ecg(sec, times, amps, rng).
  random (16, 10,000 samples, one window, no P wave): the 300 windows of the first loop in tests/test_qrs_trace.py's
    main(), every draw in its order (the ref draw too, made and not used: the app passes no ref_amp_mv). A window is
    kept if its trace holds "accepted: relearn", "relearn: size rule" or "search-back: size rule"; the first 16, named
    random/NNN by their index in the loop.
  block (3, 60,000 samples, a window every 625 samples from end 10,000 to 60,000): experiments/p_wave_eval.py's
    heart_block(0.5) (complete), heart_block(0.5, block="2:1") and heart_block(0.5, escape="wide", escape_mv=0.4), the
    known limit in rules/p_wave.py (the wide escape beats are taken for P waves). The P wave is p_wave.from_signal on
    the whole signal, as tests/test_p_wave.py learns it.

What the file holds. At the top, as the golden's: format, made, by, reference, fs, window_samples, stride_samples,
switches, filter and constants (rate_engine_golden's switches(), detector_filter() and constants()). reachable: the
20 decisions the app's switches allow, in TRACE_EVENTS order; not_reachable: the other 11, each with why. cases: as
the golden's, {name, samples, seconds, signal_b64, p_wave, windows}, each window {end, p_wave, the report's fields
(rate_engine_golden.report_row), trace}. golden_trace: for each case of the golden, by name, the trace of each of its
windows, in order (analysed as above, with the case's P wave where the window says p_wave; its report_row is checked
against the golden's stored row, every field, and the file is not written if one differs). To check a port: give
analyse signal[end - 10000:end] with the case's P wave where p_wave is true and compare every field, the trace too.

Reads exports/rate_engine_golden.json; writes --out.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

from .. import config as C
from ..rules import p_wave as PW
from ..rules import qrs_detect as QD
from ..rules import rate_engine as R
from . import rate_engine_golden as G

ROOT = Path(__file__).resolve().parents[2]
FS = C.TARGET_FS
GOLDEN = Path("exports/rate_engine_golden.json")
OUT = Path("exports/rate_engine_probe.json")
MAX_MB = 8.0                                     # F: over this the file is not written (the task's limit)
WINDOW, STRIDE = G.WINDOW, G.STRIDE              # 10000 and 625, as the golden's
RANDOM_LOOP, RANDOM_KEPT = 300, 16
KEEP_IF = ("accepted: relearn", "relearn: size rule", "search-back: size rule")
NOT_REACHABLE = {
    "size rule": "only with ref_amp_mv, which the app does not pass",
    "refractory": "find_peaks keeps candidates 57 samples apart (the refractory period), so never "
                  "(tests/test_qrs_trace.py says the same)",
    "relearn: refractory": "find_peaks keeps candidates 57 samples apart (the refractory period), so never "
                           "(tests/test_qrs_trace.py says the same)",
    "T wave": "T_WAVE_CHECK is off",
    "memory: restarted": "MEMORY_TRUST is off",
    "memory: carried": "MEMORY_CARRY is off",
    "memory: aged out": "MEMORY_CARRY is off",
    "search-back: anchor": "GAP_ANCHOR is off",
    "search-back: shape": "SHAPE_CHECK is off",
    "relearn: shape": "SHAPE_CHECK is off",
    "memory: not added, shape": "SHAPE_CHECK is off",
}
REACHABLE = tuple(e for e in QD.TRACE_EVENTS if e not in NOT_REACHABLE)

EXPECT = {
    "cases": 24, "windows": 264, "edge": 5, "random": 16, "block": 3, "block_windows": 81, "p_windows": 243,
    "kept": [1, 2, 7, 12, 14, 15, 17, 21, 28, 30, 49, 52, 60, 62, 63, 69],
    "probe": {"accepted: normal": (5823, 225), "accepted: search-back": (33, 19), "accepted: relearn": (18, 9),
              "floor": (165, 9), "search-back: floor": (176, 7), "relearn: floor": (1145, 10),
              "search-back: size rule": (1604, 83), "relearn: size rule": (2082, 23), "P wave": (3070, 139),
              "search-back: P wave": (1853, 29), "relearn: P wave": (12307, 70), "threshold": (22239, 262),
              "search-back: threshold": (3999, 177), "relearn: threshold": (14749, 85),
              "search-back took another beat": (11, 8), "relearn: undone": (5114, 81), "memory: first": (225, 225),
              "memory: added": (5216, 203), "memory: not added, size": (138, 15),
              "memory: not added, interval": (244, 45)},
    "golden_rows": 1783,
    "golden": {"accepted: normal": (94010, 1783), "accepted: search-back": (168, 45), "floor": (331, 19),
               "search-back: floor": (29, 24), "relearn: floor": (5435, 43), "search-back: size rule": (3, 3),
               "threshold": (132194, 1755), "search-back: threshold": (8267, 330), "relearn: threshold": (2460, 43),
               "search-back took another beat": (84, 37), "relearn: undone": (1334, 43),
               "memory: first": (1783, 1783), "memory: added": (88533, 1758), "memory: not added, size": (2042, 119),
               "memory: not added, interval": (1652, 553)},
    "flat": ["edge/zeros", "edge/tiny_noise"], "flat_detail": "flat trace; check the patch and the device",
    "no_rate": 61, "gap": 13, "wide": 11, "beats": 5874,
    "findings": {"asystole": 10, "pause": 5, "extreme_bradycardia": 149, "profound_bradycardia": 63,
                 "sustained_bradycardia": 65, "bradycardia": 6, "extreme_tachycardia": 3, "tachycardia": 4},
    "mb": (4.0, 5.0),
}


# ------------------------------------------------------------------ one window
def analysed(x: np.ndarray, pw) -> tuple:
    """(report, trace): rate_engine.analyse(x, FS, p_wave=pw) as the app calls it, and the detector's decisions in
    that same call counted, {decision: count} in TRACE_EVENTS order, only those that happened ({} when analyse stops
    before the detector)."""
    real = R.detect_qrs
    events, calls = [], []

    def traced(*args, **kw):
        if kw.get("trace") is not None:
            raise RuntimeError("detect_qrs already given a trace: not the app's call")
        trace = []
        out = real(*args, **{**kw, "trace": trace})
        calls.append(1)
        events.extend(e[2] for e in trace)
        return out

    R.detect_qrs = traced
    try:
        rep = R.analyse(x, FS, p_wave=pw)
    finally:
        R.detect_qrs = real
    if len(calls) > 1 or (not calls and not rep.flat):
        raise RuntimeError(f"detect_qrs called {len(calls)} times in one analyse: not the app's path")
    n = Counter(events)
    if set(n) - set(QD.TRACE_EVENTS):
        raise RuntimeError(f"decisions not in TRACE_EVENTS: {sorted(set(n) - set(QD.TRACE_EVENTS))}")
    return rep, {e: int(n[e]) for e in QD.TRACE_EVENTS if n[e]}


def case_of(name: str, x: np.ndarray, pw) -> dict:
    """The case as the file keeps it: a window every STRIDE samples from end WINDOW to the signal's end."""
    x = np.array(x, np.float64, copy=True)
    if x.size < WINDOW or not np.isfinite(x).all():
        raise RuntimeError(f"{name}: shorter than a window, or a sample that is not a number")
    windows = []
    for end in range(WINDOW, x.size + 1, STRIDE):
        rep, trace = analysed(x[end - WINDOW:end], pw)
        windows.append({"end": end, "p_wave": pw is not None, **G.report_row(rep), "trace": trace})
    return {"name": name, "samples": int(x.size), "seconds": x.size / FS, "signal_b64": G.signal_b64(x),
            "p_wave": None if pw is None else json.loads(json.dumps(pw.to_dict(), sort_keys=True)),
            "windows": windows}


# ------------------------------------------------------------------ the cases
def helpers() -> tuple:
    """(tests/test_qrs_trace.py's ecg, experiments/p_wave_eval.py), imported as the tests import them."""
    for p in (ROOT / "experiments", ROOT / "tests"):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    import p_wave_eval as PE
    import test_qrs_trace as TQ
    return TQ.ecg, PE


def edge_signals(ecg) -> list:
    """[(name, signal)]: the 5 edge cases."""
    return [("edge/zeros", np.zeros(10000)),
            ("edge/tiny_noise", np.random.default_rng(11).normal(0, 0.0002, 10000)),
            ("edge/one_beat", ecg(40, [20.0], [1.0], np.random.default_rng(12))),
            ("edge/two_beats", ecg(40, [10.0, 11.0], [1.0, 1.0], np.random.default_rng(13))),
            ("edge/under_floor", ecg(40, np.arange(0.5, 40, 1.0), np.full(40, 0.1), np.random.default_rng(14),
                                     noise=0.005))]


def random_signals(ecg) -> list:
    """[(name, signal)]: the first RANDOM_KEPT windows of tests/test_qrs_trace.py's first loop whose trace (no P wave)
    holds one of KEEP_IF. The loop is copied draw for draw; only what is done with each window differs."""
    rng = np.random.default_rng(5)
    kept = []
    for case in range(RANDOM_LOOP):
        bpm = rng.uniform(25, 190)
        t = np.arange(rng.uniform(0.1, 1.0), 40, 60 / bpm)
        t = t[rng.random(len(t)) > rng.choice([0, 0.05, 0.3])]
        amps = rng.choice([1.0, 0.5, 0.3, 0.2, 0.12]) * rng.uniform(0.5, 1.5, len(t)) ** rng.choice([0, 1, 2])
        x = ecg(40, t, amps, rng, rng.choice([0.005, 0.02, 0.06]))
        if rng.random() < 0.5:
            a = int(rng.uniform(0, 38) * FS)
            b = a + int(rng.uniform(0.2, 3) * FS)
            x[a:b] += rng.uniform(0.5, 8) * np.sin(2 * np.pi * rng.uniform(1, 8) * np.arange(len(x[a:b])) / FS)
        rng.integers(0, 4)              # the ref draw: made, then not used (the app passes no ref_amp_mv)
        _, trace = analysed(x[len(x) - WINDOW:], None)
        if any(k in trace for k in KEEP_IF):
            kept.append((f"random/{case:03d}", x))
            if len(kept) == RANDOM_KEPT:
                break
    return kept


def block_signals(PE) -> list:
    """[(name, signal, its P wave)]: the 3 block cases, the P wave learnt on the whole signal."""
    out = []
    for name, kw in (("block/complete_p05", {}), ("block/2to1_p05", {"block": "2:1"}),
                     ("block/wide_escape_04", {"escape": "wide", "escape_mv": 0.4})):
        x, _ = PE.heart_block(0.5, **kw)
        x = np.asarray(x, np.float64)
        out.append((name, x, PW.from_signal(x, FS)))
    return out


# ------------------------------------------------------------------ the golden's windows
def golden_traces(golden: dict) -> tuple:
    """({case name: [the trace of each window, in order]}, how many rows were the stored row, [what differed])."""
    out, same, bad = {}, 0, []
    for case in golden["cases"]:
        x = G.signal_of(case["signal_b64"])
        pw = None if case["p_wave"] is None else PW.PWave.from_dict(case["p_wave"])
        traces = []
        for w in case["windows"]:
            if w["p_wave"] and pw is None:
                raise RuntimeError(f"{case['name']} end {w['end']}: p_wave true and no P wave")
            rep, trace = analysed(x[w["end"] - WINDOW:w["end"]], pw if w["p_wave"] else None)
            row = G.report_row(rep)
            diff = [f for f in G.FIELDS if row[f] != w[f]]
            same += not diff
            if diff:
                bad.append(f"{case['name']} end {w['end']}: " + ", ".join(diff))
            traces.append(trace)
        out[case["name"]] = traces
    return out, same, bad


# ------------------------------------------------------------------ the whole file
def make(golden: dict) -> tuple:
    """(the file's dict without made, what the results need)."""
    ecg, PE = helpers()
    rnd = random_signals(ecg)
    blocks = block_signals(PE)
    cases = [case_of(n, x, None) for n, x in edge_signals(ecg)]
    cases += [case_of(n, x, None) for n, x in rnd]
    cases += [case_of(n, x, pw) for n, x, pw in blocks]
    gt, same, bad = golden_traces(golden)
    doc = {"format": "MUNJI rate engine probe, version 1", "by": "munji_ai/export/rate_engine_probe.py",
           "reference": "munji_ai/rules/rate_engine.py analyse, as munji_ai/inference/app_reference.py calls it",
           "fs": FS, "window_samples": WINDOW, "stride_samples": STRIDE, "switches": G.switches(),
           "filter": G.detector_filter(), "constants": G.constants(), "reachable": list(REACHABLE),
           "not_reachable": {e: NOT_REACHABLE[e] for e in QD.TRACE_EVENTS if e in NOT_REACHABLE},
           "cases": cases, "golden_trace": gt}
    info = {"kept": [int(n.split("/")[1]) for n, _ in rnd], "learnt": [n for n, _, pw in blocks if pw is not None],
            "golden_same": same, "golden_bad": bad, "golden_windows": sum(len(c["windows"]) for c in golden["cases"])}
    return doc, info


def totals(traces: list) -> dict:
    """{decision: (total, windows that hold it)} over traces, for every decision in TRACE_EVENTS."""
    return {e: (sum(t.get(e, 0) for t in traces), sum(e in t for t in traces)) for e in QD.TRACE_EVENTS}


def against(got: dict, want: dict) -> list:
    """The decisions whose (total, windows) differ from want (absent from want: 0 expected), with by how much."""
    out = []
    for e, (n, w) in got.items():
        en, ew = want.get(e, (0, 0))
        if (n, w) != (en, ew):
            out.append(f"{e}: {n:,} / {w:,}, expected {en:,} / {ew:,} ({n - en:+,} / {w - ew:+,})")
    return out


def counted(got, want) -> str:
    return "as expected" if got == want else f"NOT as expected (expected {want})"


def result_lines(doc: dict, info: dict, mb: float) -> list:
    """A to F as written before the run (G by --check, H by hand)."""
    cases = doc["cases"]
    group = Counter(c["name"].split("/")[0] for c in cases)
    rows = [w for c in cases for w in c["windows"]]
    pwin = sum(w["p_wave"] for w in rows)
    blocks = [c for c in cases if c["name"].startswith("block/")]
    bw = [len(c["windows"]) for c in blocks]
    one = all(len(c["windows"]) == 1 for c in cases if not c["name"].startswith("block/"))
    a = (len(cases) == EXPECT["cases"] and len(rows) == EXPECT["windows"] and group["edge"] == EXPECT["edge"]
         and group["random"] == EXPECT["random"] and group["block"] == EXPECT["block"] and one
         and bw == [EXPECT["block_windows"]] * EXPECT["block"] and pwin == EXPECT["p_windows"]
         and len(info["learnt"]) == EXPECT["block"])
    lines = [f"A. {len(cases)} cases ({group['edge']} edge, {group['random']} random, {group['block']} block), "
             f"{len(rows)} windows; edge and random one window each: {one}; block windows {bw}; {pwin} with a P wave; "
             f"a P wave learnt in {len(info['learnt'])} of {len(blocks)} block cases -> "
             + ("as expected" if a else "NOT as expected")]
    lines.append(f"B. random kept {info['kept']} -> {counted(info['kept'], EXPECT['kept'])}")

    probe = totals([w["trace"] for w in rows])
    missing = [e for e in REACHABLE if probe[e][1] == 0]
    seen_not = [e for e in NOT_REACHABLE if probe[e][0]]
    off = against(probe, EXPECT["probe"])
    lines.append(f"C. reachable decisions that happen in the probe: {len(REACHABLE) - len(missing)} of {len(REACHABLE)}"
                 + (f" (never: {', '.join(missing)})" if missing else "")
                 + f"; not reachable that happen: {len(seen_not)}"
                 + (f" ({', '.join(seen_not)})" if seen_not else "")
                 + "; totals and windows -> " + ("as expected" if not off and not missing and not seen_not
                                                 else "NOT as expected"))
    lines += [f"   {e}: {probe[e][0]:,} / {probe[e][1]:,}" for e in REACHABLE]
    lines += [f"   differs: {d}" for d in off]

    gt = totals([t for ts in doc["golden_trace"].values() for t in ts])
    goff = against(gt, EXPECT["golden"])
    lines.append(f"D. golden rows the stored row: {info['golden_same']:,} of {info['golden_windows']:,}; trace totals "
                 "-> " + ("as expected" if not goff and info["golden_same"] == info["golden_windows"]
                          == EXPECT["golden_rows"] else "NOT as expected"))
    lines += [f"   {e}: {n:,} / {w:,}" for e, (n, w) in gt.items() if n]
    lines += [f"   differs: {d}" for d in goff]
    lines += [f"   row differs: {d}" for d in info["golden_bad"][:5]]

    flat = [(c["name"], w) for c in cases for w in c["windows"] if w["flat"]]
    flat_ok = ([n for n, _ in flat] == EXPECT["flat"]
               and all([f[0] for f in w["findings"]] == ["asystole"] and w["findings"][0][3] == EXPECT["flat_detail"]
                       for _, w in flat))
    no_rate = sum(w["bpm"] is None for w in rows)
    under_two = sum(w["n_beats"] < 2 for w in rows)
    gap = sum(bool(w["gap_at"]) for w in rows)
    wide = sum(w["qrs_class"] == "wide" for w in rows)
    beats = sum(w["n_beats"] for w in rows)
    kinds = Counter(f[0] for w in rows for f in w["findings"])
    order = list(EXPECT["findings"]) + sorted(k for k in kinds if k not in EXPECT["findings"])
    kinds = {k: kinds[k] for k in order if kinds[k]}
    e_off = []
    if not flat_ok:
        e_off.append(f"flat windows {[n for n, _ in flat]}, findings {[w['findings'] for _, w in flat]}")
    for name, got, want in (("bpm null", no_rate, EXPECT["no_rate"]), ("quiet gap", gap, EXPECT["gap"]),
                            ("wide", wide, EXPECT["wide"]), ("beats", beats, EXPECT["beats"])):
        if got != want:
            e_off.append(f"{name}: {got:,}, expected {want:,} ({got - want:+,})")
    for k in sorted(set(kinds) | set(EXPECT["findings"])):
        if kinds.get(k, 0) != EXPECT["findings"].get(k, 0):
            e_off.append(f"{k}: {kinds.get(k, 0)}, expected {EXPECT['findings'].get(k, 0)} "
                         f"({kinds.get(k, 0) - EXPECT['findings'].get(k, 0):+})")
    lines.append(f"E. {len(flat)} flat ({', '.join(n for n, _ in flat)}), one asystole each with the device detail: "
                 f"{flat_ok}; {no_rate} with bpm null ({under_two} with under two beats), {gap} with a quiet gap, "
                 f"{wide} wide; {beats:,} beats; findings "
                 + ", ".join(f"{k} {v}" for k, v in kinds.items()) + " -> "
                 + ("as expected" if not e_off else "NOT as expected"))
    lines += [f"   differs: {d}" for d in e_off]
    lo, hi = EXPECT["mb"]
    lines.append(f"F. the file: {mb:.1f} MB -> " + ("as expected" if lo <= mb <= hi else
                                                    "NOT as expected" + (" (not written)" if mb > MAX_MB else "")))
    lines.append("G. by --check")
    return lines


def compare(old: dict, new: dict) -> list:
    """What differs between the file and a new make: every key but made; each case window by window; golden_trace
    case by case."""
    out = [f"{k}: differs" for k in sorted((set(old) | set(new)) - {"made", "cases", "golden_trace"})
           if old.get(k) != new.get(k)]
    oc, nc = {c["name"]: c for c in old.get("cases", [])}, {c["name"]: c for c in new.get("cases", [])}
    if list(oc) != list(nc):
        out.append("cases: not the same names in the same order")
    for name in oc:
        a, b = oc[name], nc.get(name)
        if b is None:
            continue
        bad = [k for k in a if k != "windows" and a[k] != b.get(k)]
        if len(a["windows"]) != len(b["windows"]):
            bad.append("number of windows")
        else:
            bad += [f"window end {u['end']}" for u, v in zip(a["windows"], b["windows"]) if u != v][:3]
        out.append(f"{name}: " + ("same" if not bad else "DIFFERS (" + ", ".join(bad) + ")"))
    og, ng = old.get("golden_trace", {}), new.get("golden_trace", {})
    gbad = [k for k in list(og) + [k for k in ng if k not in og] if og.get(k) != ng.get(k)]
    out.append("golden_trace: " + ("same" if not gbad and list(og) == list(ng)
                                   else "DIFFERS (" + ", ".join(gbad[:3] or ["order"]) + ")"))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="make everything again and compare with --out")
    ap.add_argument("--golden", type=Path, default=GOLDEN, help="the rate engine golden file")
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args(argv)

    now = G.switches()
    if now != G.SWITCHES:
        print("the switches are not the app's: " + ", ".join(f"{k} {v}" for k, v in now.items()
                                                             if G.SWITCHES[k] != v))
        return 1
    if len(REACHABLE) != 20 or len(NOT_REACHABLE) != 11 or set(NOT_REACHABLE) - set(QD.TRACE_EVENTS):
        print("TRACE_EVENTS is not the 20 reachable and 11 not reachable decisions this file is made for")
        return 1
    if not a.golden.exists() or (a.check and not a.out.exists()):
        print(f"no {a.golden if not a.golden.exists() else a.out}")
        return 1

    t0 = time.time()
    golden = json.loads(a.golden.read_text())
    doc, info = make(golden)
    doc = {"format": doc.pop("format"), "made": time.strftime("%Y-%m-%d"), **doc}
    mb = G.size_mb(doc)
    print("\n".join(result_lines(doc, info, mb)))
    if a.check:
        old = json.loads(a.out.read_text())
        diff = compare(old, doc)
        same = all(d.endswith(": same") for d in diff)
        print("\n" + "\n".join(diff))
        print(f"\nthe whole file: {'same' if same else 'DIFFERS'}  ({time.time() - t0:.0f} s)")
        return 0 if same else 1
    if info["golden_bad"]:
        print(f"\nthe golden's windows do not all give their stored row ({len(info['golden_bad'])}): not written "
              f"({time.time() - t0:.0f} s)")
        return 1
    if mb > MAX_MB:
        print(f"\n{mb:.1f} MB, over {MAX_MB:g} MB: not written ({time.time() - t0:.0f} s)")
        return 1
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(doc, separators=(",", ":"), allow_nan=False))
    print(f"\n{time.time() - t0:.0f} s; wrote {a.out} ({mb:.1f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
