"""The SVT tracker decision by decision, for the Dart port: exports/fast_narrow_golden.json.

    python -B -m munji_ai.export.fast_narrow_golden            # make the file
    python -B -m munji_ai.export.fast_narrow_golden --check    # make everything again and compare with the file

Why. The Dart port of rules/fast_narrow.py (FastNarrowTracker, task 7-7) needs the tracker's answers decision by
decision. The app's golden files hold only its events: 3 in all of golden v2. This file holds every step the tracker
takes (its trace: FastNarrowTracker(..., trace=[]), the module docstring of rules/fast_narrow.py) on 31 cases, so a
port can be checked step by step.

The cases (31, fixed before the first run):
  tracker/<name>  the 14 records of tests/test_fast_narrow_tracker.py's synthetic(), made by
                  tests/test_fast_narrow_template.py's ecg and ecg_beats, imported as that test imports them, with
                  the same parts and seeds, in this order: svt, ramp, af_irregular, vt_new_shape, svt_130,
                  svt_hover_150, exercise, irregular_170, svt_with_run, gradual_start_abrupt_end,
                  atrial_variable_conduction, three_svts, svt_calm_svt and svt_5s_stride (the svt record at a 5.0 s
                  stride; every other case runs at 2.5 s). Stored as int16 microvolts: q = round(x * 1000),
                  little-endian, base64; the tracker gets q / 1000, in this run and in a port alike. A value that does
                  not fit int16 stops the run.
  the 17 app cases  each case of exports/rate_engine_golden.json, under its own name, with its whole signal as stored
                  there (float64 mV). The signal is read from that file and not copied into this one; its sha256 is
                  kept here, so a port knows it read the right one.

The runs, for each case:
  learnt  FastNarrowTracker(250, step, trace=[]), pushed 625 samples at a time (one app tick), then finish().
  given   only where the learnt run learnt a template: the same run, with template= that template, from sample 0.
Each run keeps its events, [kind, t, info] (a template event's info: {start, end, waveform}), and its trace. NaN is
stored as null. The file's top holds the constants the tracker reads, each with where it is set; how a port reads
the signals; and the margins (F).

CLAUDE.md rule 8. The trace changes no output of the tracker (C and E below), so the app's golden files stay as they
are. This file reads no model, so --tflite would have nothing to run: the script takes no such flag.

Expected (written 18 December 2026, before the first run; the task's numbers, from its run on Linux):
  A. 31 cases. The learnt runs: 3,715 decisions, 486 of them fast, and 5,027 beats matched; events: 29 template,
     8 alert and 13 report. 29 given runs: 3,505 decisions, 486 fast; their events are the learnt run's without its
     template event, in 29 of 29. Each case's learnt run as EXPECT_CASES (samples, decisions, fast decisions,
     template, the events other than the template).
  B. The 17 app cases against exports/app_reference_golden.json (version 1): the events (kind and t) are its
     fast_narrow events, and [template start, template end, the template event's t] is its
     patch_on.tracker_template, in 17 of 17; the two cases with no template there (cinc/a142s, cinc/a103l) learn
     none here.
  C. The trace changes nothing: the learnt run without a trace gives the same events, in 31 of 31.
  D. Chunks: tracker/svt pushed 250, 37 and 2,500 samples in turn gives the same events and the same trace.
  E. python -B tests/test_fast_narrow_tracker.py: ALL CHECKS PASSED, with the same PASS lines as on main before the
     change. Run with --records and no record: the three real records it reads by default are on disk on the Mac,
     and this task opens no dataset; that is the task's Linux run (64 there, with the real records not on disk).
  F. Margins, over every beat matched in the learnt runs, within 1e-12 (the last digits can differ between machines):
     shape nearest 0.90 0.0832046406232001 (synthetic/svt_jitter); shape nearest 0.60 0.15410867083107027
     (tracker/vt_new_shape); size nearest 0.5 0.12185610665756108 (synthetic/vf); size nearest 2.0
     0.4945490584737362 (tracker/svt_with_run).
  G. --check: everything made again, "same" for each case and for the whole file.
  H. About 5.3 MB. Over 10 MB it is not written, and the run says so and stops.
  Time: about a minute for the whole file (54 s on Linux, with C's second run of each case).

Result (18 December 2026, the Mac, numpy 2.3.2, scipy 1.16.1; 22 s for the whole file, C's second run of each case
included): A to H as expected.
  A. 31 cases; the learnt runs 3,715 decisions, 486 fast, 5,027 beats matched; events 29 template, 8 alert, 13
     report; 29 given runs, 3,505 decisions, 486 fast, their events the learnt run's without the template in 29 of
     29; every case as EXPECT_CASES, 31 of 31.
  B. 17 of 17; cinc/a142s and cinc/a103l learn no template.
  C. 31 of 31.
  D. The same events and trace, pushed 250, 37 and 2,500 samples in turn, and each size alone.
  E. ALL CHECKS PASSED; its whole output the same as on main before the change: 63 PASS lines and the closing
     ALL CHECKS PASSED (64 lines with PASS in them).
  F. Every margin as expected, to the last digit.
  G. --check: each of the 31 cases "same", the whole file "same" (23 s).
  H. 5.1 MB (the task's estimate: about 5.3; the limit 10).

Reads tests/test_fast_narrow_template.py (to make the tracker records), exports/rate_engine_golden.json and
exports/app_reference_golden.json; no model and no dataset. Writes --out.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import importlib.util
import json
import math
import time
from pathlib import Path

import numpy as np

from .. import config as C
from ..rules import beat_match as BM
from ..rules import fast_narrow as FN
from ..rules.fast_narrow import FastNarrowTracker
from . import rate_engine_golden as RG

ROOT = Path(__file__).resolve().parents[2]
FS = C.TARGET_FS
TICK = int(round(C.RULES_STRIDE_SEC * FS))        # 625: one app tick a push
STEP = 2.5                                        # every case but svt_5s_stride (synthetic()'s POS_STEP)
IN = Path("exports/rate_engine_golden.json")
V1 = Path("exports/app_reference_golden.json")
OUT = Path("exports/fast_narrow_golden.json")
MAX_MB = 10.0                                     # H: over this the file is not written
CHUNKS = (250, 37, 2500)                          # D: pushed in turn
TRACKER = ("svt", "ramp", "af_irregular", "vt_new_shape", "svt_130", "svt_hover_150", "exercise", "irregular_170",
           "svt_with_run", "gradual_start_abrupt_end", "atrial_variable_conduction", "three_svts", "svt_calm_svt",
           "svt_5s_stride")
EXPECT = {"cases": 31, "decisions": 3715, "fast": 486, "matched": 5027, "template": 29, "alert": 8, "report": 13,
          "given": 29, "given_decisions": 3505, "given_fast": 486}           # A
NO_TEMPLATE = ("cinc/a142s", "cinc/a103l")                                    # B
MARGIN_LINES = {"shape_near_alike": ("shape", BM.ALIKE_C), "shape_near_unlike": ("shape", BM.UNLIKE_C),
                "size_near_half": ("size", 1.0 / BM.SIZE_FACTOR), "size_near_twice": ("size", BM.SIZE_FACTOR)}
EXPECT_MARGINS = {"shape_near_alike": (0.0832046406232001, "synthetic/svt_jitter"),                     # F
                  "shape_near_unlike": (0.15410867083107027, "tracker/vt_new_shape"),
                  "size_near_half": (0.12185610665756108, "synthetic/vf"),
                  "size_near_twice": (0.4945490584737362, "tracker/svt_with_run")}
MARGIN_TOL = 1e-12
T10 = (0.0, 10.0)
# A, each case's learnt run: (samples, decisions, fast decisions, template (start, end) or None, other events)
EXPECT_CASES = {
    "tracker/svt": (75600, 105, 31, T10, [("alert", 167.5), ("report", 167.5)]),
    "tracker/ramp": (120732, 178, 43, T10, []),
    "tracker/af_irregular": (75635, 106, 25, T10, []),
    "tracker/vt_new_shape": (75600, 105, 30, T10, []),
    "tracker/svt_130": (75715, 106, 0, T10, []),
    "tracker/svt_hover_150": (74546, 104, 17, T10, [("report", 185.0)]),
    "tracker/exercise": (93298, 134, 32, T10, [("report", 225.0)]),
    "tracker/irregular_170": (75665, 106, 30, T10, []),
    "tracker/svt_with_run": (76016, 106, 31, T10, [("alert", 187.5), ("report", 187.5)]),
    "tracker/gradual_start_abrupt_end": (98158, 142, 40, T10, [("report", 237.5)]),
    "tracker/atrial_variable_conduction": (76723, 107, 23, T10, [("report", 172.5)]),
    "tracker/three_svts": (148383, 222, 61, T10, [("alert", 167.5), ("report", 167.5), ("alert", 492.5),
                                                  ("report", 492.5)]),
    "tracker/svt_calm_svt": (233499, 358, 38, T10, [("alert", 167.5), ("report", 167.5), ("alert", 830.0),
                                                    ("report", 830.0)]),
    "tracker/svt_5s_stride": (75600, 53, 16, T10, [("alert", 170.0), ("report", 170.0)]),
    "synthetic/clean": (75000, 105, 0, T10, []),
    "synthetic/vf": (75000, 105, 17, T10, []),
    "synthetic/af": (140000, 209, 0, T10, []),
    "synthetic/asystole": (50000, 65, 0, T10, []),
    "synthetic/brady": (80000, 113, 0, T10, []),
    "synthetic/profound": (80000, 113, 0, T10, []),
    "synthetic/svt": (82496, 116, 24, T10, [("alert", 170.0), ("report", 170.0)]),
    "synthetic/svt_jitter": (82496, 116, 28, T10, [("report", 177.5)]),
    "synthetic/pvc": (90000, 129, 0, T10, []),
    "synthetic/noise": (65000, 89, 0, T10, []),
    "synthetic/lead_off": (60000, 81, 0, T10, []),
    "synthetic/wct": (65000, 89, 0, T10, []),
    "synthetic/small": (30000, 33, 0, T10, []),
    "cinc/a142s": (75000, 105, 0, None, []),
    "cinc/b124s": (75000, 105, 0, T10, []),
    "cinc/a103l": (75000, 105, 0, None, []),
    "fantasia/f1o02": (75000, 105, 0, T10, []),
}

SIGNALS_HOW = (
    "tracker/<name>: signal.int16_uv_b64, int16 little-endian microvolts, base64; the tracker gets each value / 1000 "
    "(float64 mV). The app cases: signal.file and signal.case name the case of exports/rate_engine_golden.json whose "
    "signal_b64 (float64 little-endian mV, base64) is the signal, whole; signal.sha256 is the sha256 of its bytes. "
    "Each run pushes push_samples samples at a time from sample 0 (the last push shorter), then calls finish().")
EVENTS_HOW = (
    "[kind, t, info], in the order the tracker gave them: kind alert, report or template; t the decision's time "
    "(seconds since the first sample); a template event's info {start, end, waveform} (seconds, seconds, the L "
    "samples), an alert's or a report's the tracker's info (bpm, share, vt_run, regular_ms, lorenz, organized, "
    "start_drop, onset_drop, rate_before). NaN is null.")
TRACE_HOW = (
    "one dict a step, in the order they happen (rules/fast_narrow.py module docstring). Within one decision: learn "
    "{stretch, beats, bpm (null where not worked out), template}, for each 10 s stretch judged while learning; end "
    "{start, last, rise, abrupt} for each run over 100 whose end is decided (start and last: beat-stream indices, "
    "counted from 0 in the order beats enter the stream); match {beats: [[sample, shape, size], ...]} for the new "
    "beats matched against the template (samples counted from the first; no entry when none is new); then decide "
    "{t, ok, bpm, beats, use, fast}, and when fast also info, alert (the alert condition, before the 30 s episode "
    "rule) and base (the report condition). NaN is null.")
RUNS_HOW = (
    "learnt: FastNarrowTracker(250, step, trace=[]) with no template; given: only where the learnt run learnt one, "
    "FastNarrowTracker(250, step, template=Template(waveform, 250, start, end)) from the learnt run's template "
    "event, from sample 0. Every case at step 2.5 s but tracker/svt_5s_stride (5.0 s). The template update is off "
    "(config.TEMPLATE_UPDATE), as the app runs it.")


# ------------------------------------------------------------------ the cases
def _template_test():
    """tests/test_fast_narrow_template.py, loaded as tests/test_fast_narrow_tracker.py loads it."""
    spec = importlib.util.spec_from_file_location("svt_test", ROOT / "tests" / "test_fast_narrow_template.py")
    F = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(F)
    return F


def tracker_records() -> list:
    """(name, x in mV, step) of the 14 tracker records, as tests/test_fast_narrow_tracker.synthetic() makes them."""
    F = _template_test()
    if float(F.G.POS_STEP) != STEP:
        raise RuntimeError(f"synthetic()'s stride is {F.G.POS_STEP} s, not {STEP} s")
    rng = np.random.default_rng(21)                      # atrial tachycardia with variable conduction
    rest = list(np.arange(1.0, 150.0, 0.8))
    k = np.tile([1, 2], 130)
    flip = rng.random(k.size) < 0.1
    k[flip] = 3 - k[flip]
    at = list(rest[-1] + np.cumsum(k * 0.25 + rng.normal(0, 0.005, k.size)))
    bt = np.array(rest + at + list(at[-1] + np.arange(0.8, 60.0, 0.8)))
    two = [F.REST, (180, 180, 60, 12, 0), (75, 75, 20, 12, 0), (180, 180, 60, 12, 0), (75, 75, 180, 12, 0),
           (180, 180, 60, 12, 0), (75, 75, 60, 12, 0)]
    late = [F.REST, (180, 180, 60, 12, 0), (75, 75, 600, 12, 0), (180, 180, 60, 12, 0), (75, 75, 60, 12, 0)]
    made = {
        "svt": F.ecg(F.SVT, 3)[0],
        "ramp": F.ecg(F.RAMP, 1)[0],
        "af_irregular": F.ecg(F.AF_IRREG, 5)[0],
        "vt_new_shape": F.ecg(F.VT_NEW, 4)[0],
        "svt_130": F.ecg(F.SLOW, 2)[0],
        "svt_hover_150": F.ecg(F.HOVER, 8)[0],
        "exercise": F.ecg(F.EXER, 9)[0],
        "irregular_170": F.ecg(F.IRREG, 12)[0],
        "svt_with_run": F.ecg(F.WITH_RUN, 4)[0],
        "gradual_start_abrupt_end": F.ecg([F.REST, (75, 170, 90, 12, 0), (170, 170, 90, 12, 0), (75, 75, 60, 12, 0)],
                                          6)[0],
        "atrial_variable_conduction": F.ecg_beats(bt, bt[-1] + 1.0, seed=21),
        "three_svts": F.ecg(two, 11)[0],
        "svt_calm_svt": F.ecg(late, 13)[0],
        "svt_5s_stride": F.ecg(F.SVT, 3)[0],
    }
    return [(f"tracker/{n}", made[n], 5.0 if n == "svt_5s_stride" else STEP) for n in TRACKER]


def int16_b64(name: str, x: np.ndarray) -> str:
    """x in mV as int16 microvolts, little-endian, base64; a value that does not fit stops the run."""
    q = np.round(np.asarray(x, np.float64) * 1000.0)
    if q.min() < -32768 or q.max() > 32767:
        raise RuntimeError(f"{name}: a value does not fit int16 ({q.min():.0f} to {q.max():.0f} microvolts)")
    return base64.b64encode(q.astype("<i2").tobytes()).decode("ascii")


def int16_signal(b64: str) -> np.ndarray:
    """What the tracker gets from a stored tracker record: each int16 value / 1000, mV."""
    return np.frombuffer(base64.b64decode(b64), "<i2").astype(np.float64) / 1000.0


def sha256(x: np.ndarray) -> str:
    return hashlib.sha256(np.asarray(x, "<f8").tobytes()).hexdigest()


def records(golden: dict) -> list:
    """(name, the signal the tracker gets, step, the file's signal field) of every case, in the file's order."""
    out = []
    for name, x, step in tracker_records():
        b64 = int16_b64(name, x)
        out.append((name, int16_signal(b64), step, {"int16_uv_b64": b64}))
    for c in golden["cases"]:
        x = RG.signal_of(c["signal_b64"])
        out.append((c["name"], x, STEP, {"file": str(IN), "case": c["name"], "sha256": sha256(x)}))
    return out


def signal_of_case(case: dict, golden: dict) -> np.ndarray:
    """A stored case's signal, as a port reads it (SIGNALS_HOW)."""
    s = case["signal"]
    if "int16_uv_b64" in s:
        return int16_signal(s["int16_uv_b64"])
    c = next(g for g in golden["cases"] if g["name"] == s["case"])
    x = RG.signal_of(c["signal_b64"])
    if sha256(x) != s["sha256"]:
        raise RuntimeError(f"{case['name']}: the signal in {s['file']} is not the one this file was made on")
    return x


# ------------------------------------------------------------------ the runs
def run(x: np.ndarray, step: float, template=None, trace: bool = True, chunks=(TICK,)) -> tuple:
    """(events, trace or None): the tracker pushed chunks[0], chunks[1], ... samples in turn, then finish()."""
    steps = [] if trace else None
    tr = FastNarrowTracker(FS, step, template, trace=steps)
    ev, i, k = [], 0, 0
    while i < len(x):
        n = chunks[k % len(chunks)]
        ev += tr.push(x[i:i + n])
        i, k = i + n, k + 1
    ev += tr.finish()
    return ev, steps


def event_row(e) -> list:
    """[kind, t, info] as the file keeps it (EVENTS_HOW)."""
    if e.kind == "template":
        if set(e.info) != {"template"}:
            raise RuntimeError("a template event with more than its template: the template update is on")
        t = e.info["template"]
        info = {"start": float(t.start), "end": float(t.end), "waveform": [float(v) for v in t.waveform]}
    else:
        info = RG._plain(e.info)
    return [str(e.kind), float(e.t), info]


def the_run(x, step, template=None, chunks=(TICK,)) -> dict:
    ev, steps = run(x, step, template, chunks=chunks)
    return {"events": [event_row(e) for e in ev], "trace": RG._plain(steps)}


def template_of(events: list):
    """The learnt template, as a given run gets it: from the template event's info."""
    rows = [i for k, _, i in events if k == "template"]
    if not rows:
        return None
    return BM.Template(np.asarray(rows[0]["waveform"], np.float64), FS, rows[0]["start"], rows[0]["end"])


# ------------------------------------------------------------------ what is checked (also by the test)
def row_of(case: dict) -> tuple:
    """A case's learnt run as EXPECT_CASES writes it."""
    ev, tr = case["learnt"]["events"], case["learnt"]["trace"]
    tpl = [(i["start"], i["end"]) for k, _, i in ev if k == "template"]
    return (case["samples"], sum(s["stage"] == "decide" for s in tr),
            sum(bool(s["stage"] == "decide" and s["fast"]) for s in tr), tpl[0] if tpl else None,
            [(k, t) for k, t, _ in ev if k != "template"])


def counts(cases: list) -> dict:
    """A's totals."""
    n = {"cases": len(cases), "decisions": 0, "fast": 0, "matched": 0, "template": 0, "alert": 0, "report": 0,
         "given": 0, "given_decisions": 0, "given_fast": 0, "given_same_events": 0}
    for c in cases:
        for s in c["learnt"]["trace"]:
            n["decisions"] += s["stage"] == "decide"
            n["fast"] += bool(s["stage"] == "decide" and s["fast"])
            n["matched"] += len(s["beats"]) if s["stage"] == "match" else 0
        for k, _, _ in c["learnt"]["events"]:
            n[k] += 1
        g = c["given"]
        if g is None:
            continue
        n["given"] += 1
        n["given_decisions"] += sum(s["stage"] == "decide" for s in g["trace"])
        n["given_fast"] += sum(bool(s["stage"] == "decide" and s["fast"]) for s in g["trace"])
        n["given_same_events"] += g["events"] == [e for e in c["learnt"]["events"] if e[0] != "template"]
    return n


def against_v1(case: dict, v1case: dict) -> bool:
    """B: the events (kind, t) are version 1's fast_narrow events and the template its patch_on.tracker_template."""
    exp = v1case["expected"]
    ev = case["learnt"]["events"]
    tpl = [[i["start"], i["end"], t] for k, t, i in ev if k == "template"]
    return ([(k, t) for k, t, _ in ev if k != "template"] == [(f["kind"], f["t"]) for f in exp["fast_narrow"]]
            and len(tpl) <= 1 and (tpl[0] if tpl else None) == exp["patch_on"].get("tracker_template"))


def margins(cases: list) -> dict:
    """F: over every beat matched in the learnt runs, the one nearest each line of beat_match.alike and unlike."""
    best = {k: [math.inf, None, None] for k in MARGIN_LINES}
    for c in cases:
        for s in c["learnt"]["trace"]:
            if s["stage"] != "match":
                continue
            for p, shape, size in s["beats"]:
                for k, (what, line) in MARGIN_LINES.items():
                    v = shape if what == "shape" else size
                    if v is not None and abs(v - line) < best[k][0]:
                        best[k] = [abs(v - line), c["name"], p]
    return {k: {"of": MARGIN_LINES[k][0], "line": MARGIN_LINES[k][1], "margin": v, "case": name, "sample": p}
            for k, (v, name, p) in best.items()}


def margins_as_expected(m: dict) -> bool:
    return all(abs(m[k]["margin"] - v) <= MARGIN_TOL and m[k]["case"] == name
               for k, (v, name) in EXPECT_MARGINS.items())


# ------------------------------------------------------------------ the file's top
def constants() -> dict:
    """The constants the tracker reads, each with where it is set, and the sample counts the code makes of them."""
    def c(mod, name, src):
        return {"value": RG._plain(getattr(mod, name)), "source": f"{src}.{name}"}

    fn = {n: c(FN, n, "fast_narrow") for n in (
        "FAST_BPM", "SVT_BPM", "SUSTAIN", "SHARE", "VT_RUN", "STABILITY_MS", "ONSET_DROP", "RUN_RR", "ONSET_BEFORE",
        "LZ_SEC", "LZ_BIN", "LZ_RANGE", "LZ_ZERO", "LZ_MIN", "LZ_RR_MIN", "LZ_AF", "ORG_P", "ORG_STEP", "ORG_TOL",
        "ORG_KMAX", "ORG_COVER", "ORG_SHARE", "ORG_MIN_RR", "KEEP_SEC", "KEEP_BEATS")}
    fn["FAST_BPM"]["source"] = "fast_narrow.FAST_BPM = float(config.FAST_NARROW_BPM)"
    fn["SUSTAIN"]["source"] = "fast_narrow.SUSTAIN = float(config.VT_SUSTAINED_SEC)"
    cfg = {n: c(C, n, "config") for n in ("TARGET_FS", "RULES_WINDOW_SEC", "RULES_STRIDE_SEC", "BEAT_DEDUP_SEC",
                                          "VT_MIN_BPM", "RATE_RUN_TRIM", "TEMPLATE_UPDATE")}
    bmc = {n: c(BM, n, "beat_match") for n in ("PRE_SEC", "POST_SEC", "LAG_SEC", "CAL_SEC", "CAL_BPM",
                                               "CAL_MIN_BEATS", "CAL_MATCH", "CAL_SHARE", "CAL_DOMINANT", "ALIKE_C",
                                               "UNLIKE_C", "SIZE_FACTOR")}
    pre, L, lag = BM.sizes(FS)
    samples = {k: {"value": v, "how": h} for k, v, h in (
        ("window", int(C.RULES_WINDOW_SEC * FS), "int(RULES_WINDOW_SEC * fs): the beats are detected on the last "
                                                 "window of the signal"),
        ("stride", TICK, "int(round(step * fs)), at step 2.5 s (1250 at 5.0 s): a decision every stride"),
        ("beat_pre", pre, "beat_match.sizes(fs)[0]: int(round(PRE_SEC * fs))"),
        ("beat_len", L, "beat_match.sizes(fs)[1]: pre + int(round(POST_SEC * fs)) + 1"),
        ("beat_lag", lag, "beat_match.sizes(fs)[2]: int(round(LAG_SEC * fs))"),
        ("dedup", int(C.BEAT_DEDUP_SEC * FS), "int(BEAT_DEDUP_SEC * fs): a raw beat within this of the last is a "
                                               "duplicate"),
        ("sustain", int(FN.SUSTAIN * FS), "int(SUSTAIN * fs): the decision's beats are the last this many samples"),
        ("match_kept", int(2 * FN.SUSTAIN * FS), "int(2 * SUSTAIN * fs): a beat's (shape, size) is forgotten "
                                                    "this far before the window's end"))}
    in_code = [
        "beats: rate_engine.detect_beats(window, fs)[0] on each window as it ends (no P wave); its filter, constants "
        "and switches are in exports/rate_engine_golden.json; this file's switches must be the app's",
        "a beat is usable when sample - pre - lag >= 0 and sample - pre + beat_len + lag <= the samples received",
        "the first window adds all its beats to the stream, later ones only those in its last stride",
        "ok: at least 3 beats in the decision's last SUSTAIN s, spanning at least SUSTAIN - 60 / VT_MIN_BPM s, and "
        "3 of them usable; bpm: 60 / rate_engine._trimmed_mean(sorted intervals in s, RATE_RUN_TRIM) when ok",
        "fast: ok, bpm >= FAST_BPM and at least 4 beats",
        "the running rate at a stream beat: the median of its last RUN_RR intervals; a run is the beats whose running "
        "rate is over SVT_BPM (100), or over FAST_BPM - 1e-9 (150 and over); its drop: 1 - the running interval / "
        "the median of the ONSET_BEFORE intervals before them",
        "a run over 100's end: rise = 1 - median(first RUN_RR intervals) / median(the next ONSET_BEFORE), from its "
        "last beat - RUN_RR; abrupt when rise >= ONSET_DROP",
        "a new episode (alert or report): more than SUSTAIN + step + 1e-6 s after the last decision that met the "
        "condition",
        "learning: a 10 s stretch m (CAL_SEC) is judged once a beat at or after its end has come; its rate "
        "60 (beats - 1) / (last - first) when it has CAL_MIN_BEATS beats and last > first; a template when "
        "CAL_BPM[0] <= rate <= CAL_BPM[1] and beat_match.dominant_template gives one",
    ]
    return {"fast_narrow": fn, "config": cfg, "beat_match": bmc, "samples_at_fs": samples, "in_code": in_code}


# ------------------------------------------------------------------ the whole file
def make(golden: dict, v1: dict) -> tuple:
    """(the file's dict without made and results, the checks made on the way: C, D and B's per case)."""
    v1cases = {c["name"]: c for c in v1["cases"]}
    cases, chk = [], {"c": [], "d": {}, "b": [], "times": {}}
    for name, x, step, signal in records(golden):
        t0 = time.time()
        learnt = the_run(x, step)
        tpl = template_of(learnt["events"])
        given = the_run(x, step, tpl) if tpl is not None else None
        case = {"name": name, "step": step, "samples": int(x.size), "signal": signal, "learnt": learnt,
                "given": given}
        quiet, _ = run(x, step, trace=False)                                   # C
        if [event_row(e) for e in quiet] == learnt["events"]:
            chk["c"].append(name)
        if name == "tracker/svt":                                              # D
            for label, chunks in (("250, 37, 2500 in turn", CHUNKS), ("250", (250,)), ("37", (37,)),
                                  ("2500", (2500,))):
                chk["d"][label] = the_run(x, step, chunks=chunks) == learnt
        if name in v1cases and against_v1(case, v1cases[name]):                # B
            chk["b"].append(name)
        cases.append(case)
        chk["times"][name] = time.time() - t0
        r = row_of(case)
        print(f"  {name:<36} {r[0]:7d} samples  {r[1]:3d} decisions  {r[2]:3d} fast  template {r[3]}  "
              f"{r[4] or 'no other event'}  {chk['times'][name]:.1f} s", flush=True)
    doc = {"format": "MUNJI SVT tracker golden, version 1", "by": "munji_ai/export/fast_narrow_golden.py",
           "reference": "munji_ai/rules/fast_narrow.py FastNarrowTracker, as munji_ai/inference/app_reference.py "
                        "runs it (pushed one app tick at a time)",
           "cases_from": "tests/test_fast_narrow_tracker.py synthetic() (tracker/), exports/rate_engine_golden.json "
                         "(the app cases)",
           "expected_from": "the tracker itself (it reads no model)",
           "fs": FS, "push_samples": TICK, "signals": SIGNALS_HOW, "runs": RUNS_HOW, "events": EVENTS_HOW,
           "trace": TRACE_HOW, "switches": RG.switches(), "constants": constants(), "margins": margins(cases),
           "cases": cases}
    return doc, chk


def result_lines(doc: dict, chk: dict, mb: float) -> list:
    """A to D, F and H as written before the run (E by the tracker's test, G by --check)."""
    n = counts(doc["cases"])
    a_tot = all(n[k] == v for k, v in EXPECT.items()) and n["given_same_events"] == EXPECT["given"]
    rows = {c["name"]: row_of(c) for c in doc["cases"]}
    bad = [k for k in EXPECT_CASES if rows.get(k) != EXPECT_CASES[k]] + [k for k in rows if k not in EXPECT_CASES]
    app = [c["name"] for c in doc["cases"] if not c["name"].startswith("tracker/")]
    none_ok = all(rows[k][3] is None for k in NO_TEMPLATE)
    m = doc["margins"]
    lines = [
        f"A. {n['cases']} cases; learnt runs {n['decisions']} decisions, {n['fast']} fast, {n['matched']} beats "
        f"matched; events {n['template']} template, {n['alert']} alert, {n['report']} report; {n['given']} given runs "
        f"{n['given_decisions']} decisions, {n['given_fast']} fast, the learnt events without the template in "
        f"{n['given_same_events']} of {n['given']}; case rows as EXPECT_CASES: {len(EXPECT_CASES) - len(bad)} of "
        f"{len(EXPECT_CASES)}" + (f" (not: {', '.join(bad)})" if bad else "") + " -> "
        + ("as expected" if a_tot and not bad else "NOT as expected"),
        f"B. against app_reference_golden.json: {len(chk['b'])} of {len(app)}; "
        f"{', '.join(NO_TEMPLATE)} learn no template: {'yes' if none_ok else 'no'} -> "
        + ("as expected" if len(chk["b"]) == len(app) == 17 and none_ok else "NOT as expected"),
        f"C. without a trace, the same events: {len(chk['c'])} of {n['cases']} -> "
        + ("as expected" if len(chk["c"]) == n["cases"] == EXPECT["cases"] else "NOT as expected"),
        "D. tracker/svt in chunks, the same events and trace: "
        + ", ".join(f"{k} {'same' if v else 'DIFFERS'}" for k, v in chk["d"].items()) + " -> "
        + ("as expected" if chk["d"] and all(chk["d"].values()) else "NOT as expected"),
        "E. by tests/test_fast_narrow_tracker.py",
        "F. margins: " + "; ".join(f"{k} {v['margin']!r} ({v['case']})" for k, v in m.items()) + " -> "
        + ("as expected" if margins_as_expected(m) else "NOT as expected"),
        "G. by --check",
        f"H. {mb:.1f} MB -> " + ("as expected" if mb <= MAX_MB else "NOT as expected (not written)"),
    ]
    return lines


def compare(old: dict, new: dict) -> list:
    """What differs between the file and a new make: every key but made and results; each case field by field."""
    skip = {"made", "results"}
    out = [f"{k}: differs" for k in sorted((set(old) | set(new)) - skip - {"cases"}) if old.get(k) != new.get(k)]
    oc, nc = {c["name"]: c for c in old.get("cases", [])}, {c["name"]: c for c in new.get("cases", [])}
    if list(oc) != list(nc):
        out.append("cases: not the same names in the same order")
    for name, a in oc.items():
        b = nc.get(name)
        if b is None:
            continue
        bad = [k for k in sorted(set(a) | set(b)) if a.get(k) != b.get(k)]
        out.append(f"{name}: " + ("same" if not bad else "DIFFERS (" + ", ".join(bad) + ")"))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="make everything again and compare with --out")
    ap.add_argument("--golden", type=Path, default=IN, help="the rate engine's golden file the app cases come from")
    ap.add_argument("--v1", type=Path, default=V1, help="the app's golden file, version 1 (B)")
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args(argv)

    if RG.switches() != RG.SWITCHES:
        print("the detector's switches are not the app's: "
              + ", ".join(f"{k} {v}" for k, v in RG.switches().items() if RG.SWITCHES[k] != v))
        return 1
    for p in (a.golden, a.v1) + ((a.out,) if a.check else ()):
        if not p.exists():
            print(f"no {p}")
            return 1
    t0 = time.time()
    golden, v1 = json.loads(a.golden.read_text()), json.loads(a.v1.read_text())
    doc, chk = make(golden, v1)
    doc = {"format": doc.pop("format"), "made": time.strftime("%Y-%m-%d"), **doc}
    mb = RG.size_mb(doc)
    doc["results"] = result_lines(doc, chk, mb)
    print("\n" + "\n".join(doc["results"]))
    if a.check:
        diff = compare(json.loads(a.out.read_text()), doc)
        same = all(d.endswith(": same") for d in diff)
        print("\n" + "\n".join(diff))
        print(f"\nthe whole file: {'same' if same else 'DIFFERS'}  ({time.time() - t0:.0f} s)")
        return 0 if same else 1
    if mb > MAX_MB:
        print(f"\n{mb:.1f} MB, over {MAX_MB:g} MB: not written ({time.time() - t0:.0f} s)")
        return 1
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(doc, separators=(",", ":"), allow_nan=False))
    print(f"\n{time.time() - t0:.0f} s; wrote {a.out} ({mb:.1f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
