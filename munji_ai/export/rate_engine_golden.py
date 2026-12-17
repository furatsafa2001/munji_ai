"""The rate engine on every rate window of the app's golden cases, for the Dart port: exports/rate_engine_golden.json.

Expected (written 17 December 2026, before the first run; ours):
  A. 17 cases and 1,783 rate windows; 1,468 windows with the patient's P wave, from 14 cases (the 13 synthetic and
     fantasia/f1o02); the 3 cinc cases have no P wave.
  B. in every one of the 1,783 windows, n_beats and the findings' kinds, in order, are the case's rate row in
     exports/app_reference_golden.json: 1,783 of 1,783.
  C. every window's x is its slice [end - 10000, end) of the case's signal, bit for bit: 1,783 of 1,783.
  D. --check makes everything again and says "same" for the whole file.
  E. the file about 14 MB; over 20 MB it is not written, and the run says so and stops.
  With --tflite (CLAUDE.md, golden files; agreed 17 December 2026 before the run): the app's TFLite files give every
  case the same signal, P wave and windows, bit for bit. analyse reads no model, so nothing should move.

Result (17 December 2026, the Mac, 36 s a run): A to E as expected, and the TFLite check.
  A. 17 cases, 1,783 windows, 1,468 with a P wave from 14 cases (the 13 synthetic and fantasia/f1o02); the 3 cinc
     cases none.
  B. 1,783 of 1,783.  C. 1,783 of 1,783.
  D. --check --tflite: each of the 17 cases "same", the whole file "same". (The first --check stopped on a fault in
     this script's compare(), sorted() taken before the set difference; fixed, the making not touched, run again.)
  E. 14.8 MB.  TFLite: 17 of 17 cases the same.

    python -B -m munji_ai.export.rate_engine_golden --tflite           # make the file (and the TFLite check)
    python -B -m munji_ai.export.rate_engine_golden --check --tflite   # make everything again and compare

Why. The Dart port of the rate engine (rate_engine.analyse with qrs_detect.detect_qrs and p_wave.is_p) needs the
engine's answers on the windows the app really gives it. exports/app_reference_golden.json has only each rate
window's beat count and finding kinds; this file has what analyse got and what it gave back, so a port can be checked
window by window, beat by beat.

How. Each of the 17 cases of exports/app_reference_golden.json is run again through
munji_ai.inference.app_reference, as export/app_golden.py runs it: its packets read back as the app reads them
(ble_packets.unpack, to_mv), the lead status of lead_off_packets, one packet a push, trace on, the PyTorch models
(load_models, checked against the app's files). No other data is read: the cases' packets are in that file. While a
case runs, rate_engine.analyse is wrapped (put back after): each call keeps its x, its p_wave and the report it
returns, read at once, before anything else sees it. The app calls it with x, fs and p_wave only; any other argument,
a carried memory or a second search in the report stops the run. A window's end comes from the trace's rate rows,
one for each call in the same order, and C checks it. The switches must be as the app runs them (SWITCHES) or the
run stops.

What the file holds. At the top: fs, the window and stride, the detector's filter (sos and zi at full precision, and
how sosfiltfilt uses them), and every constant the engine reads, each with where it is set. Each case: its name, its
whole filtered signal once (float64, little-endian, base64; the samples app_reference keeps), its P wave
(PWave.to_dict, or null with none) and one row a rate window: end (samples from the case's first), p_wave (whether
analyse was given it), and the report: peaks (samples from the window's start), n_rejected, n_beats, flat,
longest_gap_sec, unreadable_gap_sec, gap_at ([beat before, beat after] in samples from the window's start, [] with
no quiet gap), bpm, slow_run_bpm, fast_run_bpm, slow_sustained_bpm, fast_sustained_bpm, qrs_ms, qrs_class and
findings ([kind, severity, value, detail]). A number that is not known (NaN) is null. To check a port: give analyse
signal[end - 10000:end] with the case's P wave where p_wave is true (none where false) and compare every field.

The filter's sos and zi in the file were made on the Mac (scipy 1.16.1). Their last digit can differ between systems:
on Linux, with the same scipy, sos differed by 4.4e-16 and zi by 2.4e-15 (17 December 2026), and every window gave the
stored report. A port copies the stored values as they are and does not compute them.

Reads exports/app_reference_golden.json and the models; writes --out.
"""

from __future__ import annotations

import argparse
import base64
import inspect
import json
import math
import time
from pathlib import Path

import numpy as np
import scipy
from scipy import signal as sig

from .. import config as C
from ..features import sqi
from ..inference import ble_packets as BLE
from ..rules import beat_match as BM
from ..rules import gap_search as GS
from ..rules import p_wave as PW
from ..rules import qrs_detect as QD
from ..rules import rate_engine as R

FS = C.TARGET_FS
IN = Path("exports/app_reference_golden.json")
OUT = Path("exports/rate_engine_golden.json")
MAX_MB = 20.0                                   # E: over this the file is not written (the task's limit)
WINDOW = int(round(C.RULES_WINDOW_SEC * FS))    # 10000, as app_reference.RATE_LEN
STRIDE = int(round(C.RULES_STRIDE_SEC * FS))    # 625, as app_reference.TICK
EXPECT = {"cases": 17, "windows": 1783, "p_windows": 1468, "p_cases": 14}     # A
# the switches as the app runs them (qrs_detect's and gap_search's module docstrings)
SWITCHES = {"qrs_detect.T_WAVE_CHECK": False, "qrs_detect.MEMORY_TRUST": False, "qrs_detect.MEMORY_CARRY": False,
            "qrs_detect.P_WAVE_CHECK": True, "qrs_detect.SHAPE_CHECK": False, "qrs_detect.GAP_ANCHOR": False,
            "qrs_detect.TEMPLATE_GUARD": False, "qrs_detect.MUST_COUNT": False, "gap_search.GAP_SEARCH": False}
FIELDS = ("peaks", "n_rejected", "n_beats", "flat", "longest_gap_sec", "unreadable_gap_sec", "gap_at", "bpm",
          "slow_run_bpm", "fast_run_bpm", "slow_sustained_bpm", "fast_sustained_bpm", "qrs_ms", "qrs_class",
          "findings")


# ------------------------------------------------------------------ the file's top
def switches() -> dict:
    """The switches as they are now."""
    mods = {"qrs_detect": QD, "gap_search": GS}
    return {k: bool(getattr(mods[k.split(".")[0]], k.split(".")[1])) for k in SWITCHES}


def detector_filter() -> dict:
    """qrs_detect._preprocess's filter: its sos as the task asks for it, the same as _preprocess makes it."""
    sos = sig.butter(2, [5 / 125, 18 / 125], "band", output="sos")
    nyq = FS / 2.0
    same = sig.butter(2, [QD.BAND_HZ[0] / nyq, min(QD.BAND_HZ[1], nyq * 0.99) / nyq], btype="band", output="sos")
    if not np.array_equal(sos, same):
        raise RuntimeError("butter(2, [5/125, 18/125]) is not the filter qrs_detect._preprocess makes")
    zi = sig.sosfilt_zi(sos)
    ntaps = 2 * len(sos) + 1 - min(int((sos[:, 2] == 0).sum()), int((sos[:, 5] == 0).sum()))
    w = max(int(QD.INTEGRATION_MS / 1000.0 * FS), 1)
    return {
        "design": "scipy.signal.butter(2, [5/125, 18/125], 'band', output='sos'): qrs_detect.BAND_HZ (5, 18) Hz "
                  "over fs/2, order 2 (qrs_detect._preprocess)",
        "scipy": f"scipy {scipy.__version__}",
        "sos": [[float(v) for v in row] for row in sos],
        "zi": [[float(v) for v in row] for row in zi],
        "filtfilt": {"padtype": "odd", "padlen": 3 * ntaps,
                     "how": "scipy.signal.sosfiltfilt with its defaults: e = the signal with padlen samples added "
                            "at each end, odd (left: 2 x[0] - x[padlen:0:-1]; right: 2 x[-1] - x[-2:-padlen-2:-1]); "
                            "y = sosfilt(sos, e, zi = zi * e[0]); then sosfilt(sos, y reversed, zi = zi * y[-1]), "
                            "reversed back; padlen samples cut from each end. zi * v: each section's two states "
                            "times v."},
        "then": "d = numpy.diff(bp, prepend=bp[0]); integ = numpy.convolve(d * d, ones(w) / w, mode='same')",
        "integration_samples": w,
        "integration_source": "int(qrs_detect.INTEGRATION_MS / 1000 * fs), at least 1",
    }


def constants() -> dict:
    """Every constant rate_engine.analyse reads on the app's path, with where it is set; and the sample counts the
    code makes of them at fs, with the expression."""
    def c(mod, name, src):
        return {"value": _plain(getattr(mod, name)), "source": f"{src}.{name}"}

    det = {n: c(QD, n, "qrs_detect") for n in (
        "BAND_HZ", "INTEGRATION_MS", "REFRACTORY_MS", "T_WAVE_MS", "T_SLOPE", "SEARCHBACK_RR", "SEARCHBACK_SEC",
        "STALL_SEC", "LEARN_SEC", "LOCATE_MS", "AMP_HALF_MS", "AMP_RECOVER_FRACTION", "AMP_MEMORY_RANGE",
        "RR_MEMORY_RANGE", "MEMORY_MIN_BEATS", "MEMORY_MIN_SEC", "MEMORY_LEN", "MEMORY_AGE_SEC")}
    det["QRS_MUST_COUNT_MV"] = c(C, "QRS_MUST_COUNT_MV", "config")
    det["min_amp_mv"] = {"value": _plain(C.QRS_MIN_AMP_MV),
                         "source": "config.QRS_MIN_AMP_MV (rate_engine.detect_beats passes it, count_rejected=True)"}
    eng = {n: c(C, n, "config") for n in (
        "ABSENCE_MAX_PTP_MV", "ASYSTOLE_CRITICAL_SEC", "FAST_NARROW_BPM", "FAST_NARROW_LABEL", "GAP_TRIM_AFTER_SEC",
        "GAP_TRIM_BEFORE_SEC", "HR_BRADY", "HR_TACHY", "NARROW_QRS_MS", "NOTIFY_BRADY_EMERGENT_BPM",
        "NOTIFY_BRADY_URGENT_BPM", "NOTIFY_SUSTAIN_SEC", "NOTIFY_TACHY_URGENT_BPM", "PAUSE_WARNING_SEC",
        "QRS_AMP_HALF_MS", "QRS_MIN_AMP_MV", "QRS_SEARCH_HALF_MS", "QRS_UNCERTAIN_MS", "RATE_RUN_BEATS",
        "RATE_RUN_TRIM", "RULES_STRIDE_SEC", "RULES_WINDOW_SEC", "TARGET_FS")}
    eng["MIN_DYNAMIC_RANGE"] = c(sqi, "MIN_DYNAMIC_RANGE", "features.sqi")
    pw = {n: c(PW, n, "p_wave") for n in ("P_HALF_SEC", "P_VERSION")}
    pw.update({n: c(BM, n, "beat_match") for n in ("PRE_SEC", "POST_SEC", "LAG_SEC", "ALIKE_C", "SIZE_FACTOR")})
    pre, L, lag = BM.sizes(FS)
    fs = FS
    samples = {k: {"value": v, "how": h} for k, v, h in (
        ("refractory", int(QD.REFRACTORY_MS / 1000.0 * fs), "int(REFRACTORY_MS / 1000 * fs); also find_peaks' "
                                                             "distance (at least 1)"),
        ("locate", int(QD.LOCATE_MS / 1000.0 * fs), "int(LOCATE_MS / 1000 * fs): R at max |bp| within +/- this"),
        ("amp_half", int(QD.AMP_HALF_MS / 1000.0 * fs), "int(AMP_HALF_MS / 1000 * fs): a candidate's size, ptp of x "
                                                         "within +/- this of its R"),
        ("learn", int(QD.LEARN_SEC * fs), "int(LEARN_SEC * fs)"),
        ("stall", int(QD.STALL_SEC * fs), "int(STALL_SEC * fs)"),
        ("t_wave", int(QD.T_WAVE_MS / 1000.0 * fs), "int(T_WAVE_MS / 1000 * fs): search-back looks after the last "
                                                     "QRS plus this"),
        ("slope_win", int(0.070 * fs), "int(0.070 * fs), in qrs_detect.detect_qrs (T-wave check, off)"),
        ("memory_age", int(QD.MEMORY_AGE_SEC * fs), "int(MEMORY_AGE_SEC * fs) (carry only, off)"),
        ("shortest_x", int(0.5 * fs), "int(0.5 * fs): a shorter x has no beats"),
        ("rate_amp_half", max(1, int(C.QRS_AMP_HALF_MS / 1000.0 * fs)), "max(1, int(QRS_AMP_HALF_MS / 1000 * fs)) "
                                                                         "(rate_engine.qrs_amplitudes_mv)"),
        ("width_half", max(1, int(C.QRS_SEARCH_HALF_MS / 1000.0 * fs)), "max(1, int(QRS_SEARCH_HALF_MS / 1000 * fs)) "
                                                                         "(rate_engine.qrs_widths_ms)"),
        ("width_bridge", max(1, int(0.040 * fs)), "max(1, int(0.040 * fs)) (rate_engine.qrs_widths_ms)"),
        ("gap_trim_after", int(C.GAP_TRIM_AFTER_SEC * fs), "int(GAP_TRIM_AFTER_SEC * fs) (rate_engine.long_gaps)"),
        ("gap_trim_before", int(C.GAP_TRIM_BEFORE_SEC * fs), "int(GAP_TRIM_BEFORE_SEC * fs) (rate_engine.long_gaps)"),
        ("qrs_pre", pre, "beat_match.sizes(fs)[0]: int(round(PRE_SEC * fs))"),
        ("qrs_len", L, "beat_match.sizes(fs)[1]: pre + int(round(POST_SEC * fs)) + 1"),
        ("lag", lag, "beat_match.sizes(fs)[2]: int(round(LAG_SEC * fs))"),
        ("p_len", PW.p_len(fs), "p_wave.p_len(fs): 2 int(round(P_HALF_SEC * fs)) + 1"))}
    in_code = [
        "qrs_detect.detect_qrs, Pan-Tompkins++ (its module docstring): learning, threshold 1 = max(integ[:learn]) / 3"
        " and threshold 2 = mean(integ[:learn]) / 2, the signal and noise levels starting at them; a level update "
        "1/8 new (0.125 v + 0.875 old), 3/4 new after search-back (0.75 v + 0.25 old); threshold 1 = noise + 0.25 "
        "(signal - noise), threshold 2 = 0.4 threshold 1; threshold 3 = 0.5 threshold 2 + 0.5 mean(integ of the "
        "last 3 QRS and the next 3 candidates); the stall rule: over 0.2 threshold 2; re-learning: the same start "
        "on integ[c - learn:c + 1]",
        "rate_engine.qrs_widths_ms: the slope envelope's width at 0.3 of its own peak (ours, its docstring)",
    ]
    return {"detector": det, "rate_engine": eng, "p_wave": pw, "samples_at_fs": samples, "in_code": in_code}


# ------------------------------------------------------------------ plain values
def _num(v):
    """A float, or None when it is not finite (JSON has no NaN)."""
    v = float(v)
    return v if math.isfinite(v) else None


def _plain(v):
    if isinstance(v, dict):
        return {str(k): _plain(u) for k, u in v.items()}
    if isinstance(v, (list, tuple)):
        return [_plain(u) for u in v]
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, (int, np.integer)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        return _num(v)
    return v


def report_row(rep) -> dict:
    """The report's fields as the file keeps them (module docstring)."""
    if rep.carry is not None or rep.gap_search is not None:
        raise RuntimeError("a report with a carried memory or a second search: not the app's path")
    gap = [int(v) for v in rep.gap_at] if len(rep.gap_at) else []
    return {"peaks": [int(p) for p in np.asarray(rep.peaks, np.int64)], "n_rejected": int(rep.n_rejected),
            "n_beats": int(rep.n_beats), "flat": bool(rep.flat), "longest_gap_sec": _num(rep.longest_gap_sec),
            "unreadable_gap_sec": _num(rep.unreadable_gap_sec), "gap_at": gap, "bpm": _num(rep.bpm),
            "slow_run_bpm": _num(rep.slow_run_bpm), "fast_run_bpm": _num(rep.fast_run_bpm),
            "slow_sustained_bpm": _num(rep.slow_sustained_bpm), "fast_sustained_bpm": _num(rep.fast_sustained_bpm),
            "qrs_ms": _num(rep.qrs_ms), "qrs_class": str(rep.qrs_class),
            "findings": [[str(f.kind), str(f.severity), _num(f.value), str(f.detail)] for f in rep.findings]}


def signal_b64(x: np.ndarray) -> str:
    return base64.b64encode(np.asarray(x, "<f8").tobytes()).decode("ascii")


def signal_of(b64: str) -> np.ndarray:
    return np.frombuffer(base64.b64decode(b64), "<f8").astype(np.float64)


# ------------------------------------------------------------------ one case
def case_input(case: dict) -> tuple:
    """(mV per sample, lead off per sample): the case's packets read as the app reads them, as app_golden.make
    gives them to the reference."""
    _, counts = BLE.unpack(base64.b64decode(case["packets_b64"]))
    mv = BLE.to_mv(counts)
    per_packet = np.zeros(int(case["packets"]), bool)
    for a, b in case["lead_off_packets"]:
        per_packet[a:b] = True
    if mv.size != case["expected"]["decoded"]["samples"] or not np.array_equal(
            mv[::50], np.asarray(case["expected"]["decoded"]["mv"], np.float64)):
        raise RuntimeError(f"{case['name']}: the packets do not read back as the file's decoded stage")
    return mv, np.repeat(per_packet, BLE.SAMPLES)


_ARGS = inspect.signature(R.analyse)


def replay(case: dict, models) -> tuple:
    """(the case as the file keeps it, how many windows' x were their slice bit for bit)."""
    from ..inference import app_reference as AR

    mv, lead = case_input(case)
    calls = []
    original = R.analyse

    def recorded(*args, **kw):
        a = _ARGS.bind(*args, **kw)
        a.apply_defaults()
        g = a.arguments
        if int(g["fs"]) != FS or any(g[k] is not None for k in ("ref_amp_mv", "carry", "carry_at", "template")):
            raise RuntimeError("analyse called with more than x, fs and p_wave: not the path this file is made for")
        x = np.array(g["x"], np.float64, copy=True)
        pw = g["p_wave"]
        rep = original(*args, **kw)
        calls.append((x, None if pw is None else pw.to_dict(), report_row(rep)))
        return rep

    R.analyse = recorded
    try:
        ref = AR.run(mv, models, lead_off=lead, chunk=BLE.SAMPLES, trace=True)
    finally:
        R.analyse = original
    sig_ = np.array(ref._x.a[:ref._x.n], np.float64, copy=True)
    if not np.isfinite(sig_).all():
        raise RuntimeError(f"{case['name']}: the filtered signal holds a sample that is not a number")
    ends = [int(round(e["t"] * FS)) for e in ref.trace if e["stage"] == "rate"]
    if len(ends) != len(calls):
        raise RuntimeError(f"{case['name']}: {len(calls)} analyse calls, {len(ends)} rate windows")
    kept = [json.dumps(p, sort_keys=True) for _, p, _ in calls if p is not None]
    if len(set(kept)) > 1:
        raise RuntimeError(f"{case['name']}: more than one P wave in one case")
    same_x, windows = 0, []
    for (x, p, row), end in zip(calls, ends):
        same_x += int(end >= WINDOW and x.tobytes() == sig_[end - WINDOW:end].tobytes())
        windows.append({"end": end, "p_wave": p is not None, **row})
    out = {"name": case["name"], "samples": int(sig_.size), "seconds": sig_.size / FS, "signal_b64": signal_b64(sig_),
           "p_wave": json.loads(kept[0]) if kept else None, "windows": windows}
    return out, same_x


def agrees(mine: dict, golden_case: dict) -> int:
    """B: how many windows give the golden rate row's end, beat count and finding kinds in order."""
    rows = golden_case["expected"]["rate"]
    if len(rows) != len(mine["windows"]):
        return 0
    return sum(int(w["end"] == int(round(r["t"] * FS)) and w["n_beats"] == r["beats"]
                   and [f[0] for f in w["findings"]] == list(r["findings"]))
               for w, r in zip(mine["windows"], rows))


# ------------------------------------------------------------------ the whole file
def make(golden: dict, models, tflite=None) -> tuple:
    """(the file's dict without made and the results, counts for A to C)."""
    cases, checks = [], {}
    n = {"windows": 0, "p_windows": 0, "p_cases": [], "b": 0, "c": 0}
    for gc in golden["cases"]:
        t0 = time.time()
        mine, same_x = replay(gc, models)
        cases.append(mine)
        n["windows"] += len(mine["windows"])
        pw = sum(w["p_wave"] for w in mine["windows"])
        n["p_windows"] += pw
        if pw:
            n["p_cases"].append(mine["name"])
        n["b"] += agrees(mine, gc)
        n["c"] += same_x
        note = ""
        if tflite is not None:
            other, _ = replay(gc, tflite)
            checks[mine["name"]] = "same" if other == mine else "DIFFERS"
            note = f"  TFLite: {checks[mine['name']]}"
        print(f"  {mine['name']:<22} {len(mine['windows']):4d} windows, P wave in {pw:4d}{note}  "
              f"{time.time() - t0:.0f} s", flush=True)
    doc = {"format": "MUNJI rate engine golden, version 1", "by": "munji_ai/export/rate_engine_golden.py",
           "reference": "munji_ai/rules/rate_engine.py analyse, as munji_ai/inference/app_reference.py calls it",
           "cases_from": "exports/app_reference_golden.json (its cases' packets, run again)",
           "expected_from": "PyTorch, as the other golden files (the rate engine reads no model)",
           "fs": FS, "window_samples": WINDOW, "stride_samples": STRIDE, "switches": switches(),
           "filter": detector_filter(), "constants": constants(),
           "signal": "the case's filtered signal (app_reference: raw_golden.StreamFilter's final samples, mV), "
                     "float64 little-endian, base64",
           "row": "end, p_wave, then the report: " + ", ".join(FIELDS) + " (module docstring)",
           "checks": {"tflite": checks}, "cases": cases}
    return doc, n


def size_mb(doc: dict) -> float:
    return len(json.dumps(doc, separators=(",", ":"), allow_nan=False).encode()) / 1e6


def result_lines(n: dict, mb: float, tflite: dict) -> list:
    """A to E (D by --check) as written before the run."""
    syn = [c for c in n["p_cases"] if c.startswith("synthetic/")]
    a = (n["cases"] == EXPECT["cases"] and n["windows"] == EXPECT["windows"] and n["p_windows"] == EXPECT["p_windows"]
         and len(n["p_cases"]) == EXPECT["p_cases"] and len(syn) == 13 and "fantasia/f1o02" in n["p_cases"])
    w = n["windows"]
    lines = [f"A. {n['cases']} cases, {w} windows, {n['p_windows']} with a P wave from {len(n['p_cases'])} cases "
             f"({len(syn)} synthetic, {', '.join(c for c in n['p_cases'] if c not in syn) or 'no other'}) -> "
             + ("as expected" if a else "NOT as expected"),
             f"B. n_beats and finding kinds as app_reference_golden.json: {n['b']} of {w} -> "
             + ("as expected" if n["b"] == w == EXPECT["windows"] else "NOT as expected"),
             f"C. x is its slice of the signal, bit for bit: {n['c']} of {w} -> "
             + ("as expected" if n["c"] == w == EXPECT["windows"] else "NOT as expected"),
             "D. by --check",
             f"E. the file: {mb:.1f} MB -> " + ("as expected" if mb <= MAX_MB else "NOT as expected (not written)")]
    if tflite:
        same = sum(v == "same" for v in tflite.values())
        lines.append(f"TFLite: {same} of {len(tflite)} cases the same -> "
                     + ("as expected" if same == len(tflite) else "NOT as expected"))
    else:
        lines.append("TFLite: not run (--tflite)")
    return lines


def compare(old: dict, new: dict, with_tflite: bool) -> list:
    """What differs between the file and a new make: every key but made and results (and checks without
    --tflite); each case field by field, each window by window."""
    skip = {"made", "results"} | (set() if with_tflite else {"checks"})
    out = [f"{k}: differs" for k in sorted((set(old) | set(new)) - skip - {"cases"}) if old.get(k) != new.get(k)]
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
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="make everything again and compare with --out")
    ap.add_argument("--tflite", action="store_true", help="also run the app's TFLite files: the same windows")
    ap.add_argument("--golden", type=Path, default=IN, help="the app's golden file the cases come from")
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--checkpoints", type=Path, default=Path("checkpoints"))
    ap.add_argument("--exports", type=Path, default=Path("exports"))
    a = ap.parse_args(argv)

    now = switches()
    if now != SWITCHES:
        print("the switches are not the app's: " + ", ".join(f"{k} {v}" for k, v in now.items() if SWITCHES[k] != v))
        return 1
    if not a.golden.exists() or (a.check and not a.out.exists()):
        print(f"no {a.golden if not a.golden.exists() else a.out}")
        return 1
    from ..inference.app_reference import load_models

    t0 = time.time()
    try:
        models = load_models("torch", a.checkpoints, a.exports)
        tfl = load_models("tflite", a.checkpoints, a.exports) if a.tflite else None
    except Exception as e:                                    # refused: not the app's checkpoints, or none
        print(f"models: {e}")
        return 1
    golden = json.loads(a.golden.read_text())
    doc, n = make(golden, models, tfl)
    n["cases"] = len(doc["cases"])
    doc = {"format": doc.pop("format"), "made": time.strftime("%Y-%m-%d"), **doc}
    mb = size_mb(doc)
    lines = result_lines(n, mb, doc["checks"]["tflite"])
    doc["results"] = lines
    print("\n" + "\n".join(lines))
    if a.check:
        old = json.loads(a.out.read_text())
        diff = compare(old, doc, a.tflite)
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
