"""Signal quality (bSQI) before brady and pause alerts: do false alerts drop without losing a true one?

    caffeinate -i python experiments/bsqi_check.py
    python experiments/bsqi_check.py --sel 3 --conf 3 --nsrdb 1      # a quick look, not judged

Why. 86% of the false rate alerts come from beats our detector missed (rate_alert_why.py), and the fourth
detector comparison (detector_compare.py) found no published detector that misses fewer without losing a
true alarm experts labelled. This tests the other way the literature takes: keep our detector, run a second
published one beside it, and call a window unreadable when the two disagree on the beats (bSQI). A beat
ours missed makes them disagree, so the brady or pause it would cause is not sent.

The rule (fixed before running)
    Second detector: gqrs, PhysioNet's QRS detector (G. Moody; the 2014 PhysioNet Challenge's sample entry),
    from wfdb-python (gqrs_detect: "a direct port of the GQRS algorithm from the original WFDB package"),
    as published, on the signal ours reads (model path, mV, 250 Hz), run once over each stretch the device
    would have had, as detector_compare.py runs the published detectors. It is built differently from ours
    (a QRS matched filter; ours is Pan-Tompkins based), as Behar advises for bSQI (thesis, arXiv
    1606.01093). The toolbox below pairs its detector with wqrs, which wfdb-python does not have (NeuroKit2's
    zong2003 is a short rewrite from py-ecg-detectors, not the WFDB program).
    bSQI as the PhysioNet Cardiovascular Signal Toolbox computes it (Vest et al., Physiol Meas 2018;
    bsqi.m, run_sqi.m and the defaults in InitializeHRVparams.m): the F1 of the two detectors' beats over a
    10 s window, one window every 1 s, the beats in the window's first and last 2 s left out, a match
    within 0.1 s. A value under 0.9 is low quality (Johnson et al., CinC 2014, also use the ECG only above
    0.9). Ours is the toolbox's first detector (refqrs).
        Where ours has no beat to compare there is no value (run_sqi gives none; Li et al., Physiol Meas
        2008, compute bSQI only where their first detector has a beat). Where nothing matches, F1 is 0 (Li
        et al.'s ratio of matched to all beats is 0 there too; run_sqi's code divides 0 by 0 there and
        gives no value).
    A 40 s alert window is unreadable when 20% or more of its bSQI values are low: the toolbox's rule for
    leaving a window out of analysis (RejectionThreshold 0.2; a window with no value counts in the total,
    as there). The toolbox applies it to HRV windows; applying it to alert windows is our choice. Only the 31
    values whose 10 s lie inside the window count: the device decides at the window's end.
    In an unreadable window the brady and absence (pause, asystole) findings are dropped. Tachycardia and
    fast-narrow findings stay as they are, and so does the heart rate (EC13 is unchanged by construction).
    Our choice, on measurements: the false alerts are brady and absence (run 3's patients: brady 184,
    absence 77, tachycardia 9), and extreme tachycardia is where ours raises true alarms that other
    detectors miss (the fourth comparison).
    Dropping a finding works as the quality gate already does for rate findings in a window it rejects: the
    window counts as one without the finding, so an alert in progress can end and a later one start.

The data (no test split), as detector_compare.py's fourth run
    CinC 2015: the asystole, extreme bradycardia and extreme tachycardia alarms that experts labelled true
    or false, run as there (the 40 s windows ending in the 50 s before the alarm, the preferred lead).
    Icentia11k: run 2's 60 patients and run 3's 60 patients (first record each), and NSRDB train and val,
    run as there (40 s windows every 2.5 s, the quality gate as deployed, leads on). A false alert is an
    engine alert no labelled alert of its family matches within 30 s.
    Synthetic, each as the 40 s window the engine gets, where the right answer is known: a clean ECG at 30
    and 35 bpm (brady), with a 4 s pause and with an 8 s gap (absence), sensor noise only (asystole),
    pacing pulses alone, 8 sizes x 4 widths (asystole: pacemaker pulse rejection, IEC 60601-2-27), and
    standstill P waves alone (asystole: EC13). Ours counts many of the last two as beats already; those
    windows give no finding to keep.

Pass (fixed before running), all must hold:
    gqrs ran on every record without an error;
    CinC 2015: with bSQI, not fewer true alarms raised than ours alone, for each type;
    synthetic: every brady or absence finding of the right family that ours gives is kept;
    run 2's patients and run 3's patients, each: fewer false alerts per 24 h than ours alone;
    NSRDB: false alerts per 24 h not higher by more than 0.1 (our margin, as in bar D1).
    Reported, not judged: how much of the monitored time brady and pause alerts would be off (no standard
    sets a limit for it).
    PASS: the rule is worth building into the app; that is a separate step (gqrs in Dart, and how the app
    tells the patient it is holding these alerts back). FAIL: the app stays as it is.

Reads only; writes checkpoints/bsqi_check/bsqi_check.json (--out).
"""

from __future__ import annotations

import argparse
import dataclasses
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

import detector_compare as D  # noqa: E402
import patient_size_eval as PS  # noqa: E402
import rate_alert_why as W  # noqa: E402
import rate_gate_eval as RG  # noqa: E402
import size05_real_eval as S5  # noqa: E402

from munji_ai import config as C  # noqa: E402

FS = C.TARGET_FS
OUT = Path("checkpoints/bsqi_check")
OUT_FILE = "bsqi_check.json"
OURS, BSQI = "ours", "ours_bsqi"

# PhysioNet Cardiovascular Signal Toolbox, InitializeHRVparams.m (HRVparams.sqi.* and RejectionThreshold)
SQI_WIN_SEC, SQI_STEP_SEC, SQI_MARGIN_SEC, SQI_MATCH_SEC = 10.0, 1.0, 2.0, 0.1
SQI_LOW = 0.9
REJECT_SHARE = 0.2
DROPPED = ("brady", "absence")          # the families held back in an unreadable window


# ------------------------------------------------------------------ the second detector
def gqrs_piece(x: np.ndarray) -> np.ndarray:
    """gqrs on one stretch, as published (wfdb.processing.gqrs_detect; x in mV)."""
    import warnings

    from wfdb.processing import gqrs_detect

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return np.asarray(gqrs_detect(sig=np.asarray(x, float), fs=FS), np.int64)


def second_beats(x: np.ndarray, valid=None) -> tuple:
    """(beats, errors): gqrs once over every stretch the device would have had (detector_compare.one_pass)."""
    return D.one_pass(np.asarray(x, float), gqrs_piece, valid)


# ------------------------------------------------------------------ bSQI
def sqi_f1(ref, test) -> float:
    """run_sqi on one 10 s window; beats in samples from the window's start, ours as ref.

    Both lists keep only the beats more than 2 s from either edge. Each test beat takes its nearest ref
    beat; it matches when they are less than 0.1 s apart; TP counts the ref beats matched (each once).
    No value when ref has no beat; otherwise F1 = 2 TP / (2 TP + FN + FP), 0 when nothing matches."""
    lo, hi = SQI_MARGIN_SEC * FS, (SQI_WIN_SEC - SQI_MARGIN_SEC) * FS
    ref = np.sort(np.asarray(ref, np.int64))
    test = np.sort(np.asarray(test, np.int64))
    ref, test = ref[(ref > lo) & (ref < hi)], test[(test > lo) & (test < hi)]
    if not ref.size:
        return float("nan")
    if not test.size:
        return 0.0
    j = np.searchsorted(ref, test)
    left = np.clip(j - 1, 0, ref.size - 1)
    right = np.clip(j, 0, ref.size - 1)
    d_left, d_right = np.abs(test - ref[left]), np.abs(test - ref[right])
    nearest = np.where(d_left <= d_right, left, right)
    dist = np.minimum(d_left, d_right)
    tp = int(np.unique(nearest[dist < SQI_MATCH_SEC * FS]).size)
    fn, fp = ref.size - tp, test.size - tp
    return 2.0 * tp / (2 * tp + fn + fp)


def sqi_values(ours, second, n: int) -> np.ndarray:
    """bSQI of every 10 s window, one every 1 s, that lies inside a window of n samples (beats from its start)."""
    ours = np.sort(np.asarray(ours, np.int64))
    second = np.sort(np.asarray(second, np.int64))
    w, step = int(SQI_WIN_SEC * FS), int(SQI_STEP_SEC * FS)
    out = []
    for st in range(0, n - w + 1, step):
        r = ours[np.searchsorted(ours, st):np.searchsorted(ours, st + w)] - st
        t = second[np.searchsorted(second, st):np.searchsorted(second, st + w)] - st
        out.append(sqi_f1(r, t))
    return np.asarray(out, float)


def unreadable(values) -> bool:
    """The toolbox's rule: 20% or more of the values are low (a missing value counts in the total only)."""
    v = np.asarray(values, float)
    return bool(v.size and np.sum(v < SQI_LOW) / v.size >= REJECT_SHARE)


def without_slow(rep):
    """The same report with its brady and absence findings dropped."""
    return dataclasses.replace(rep, findings=[f for f in rep.findings if f.family not in DROPPED])


class _Seen:
    """rate_engine.detect_beats as deployed, keeping the beats it gave."""

    def __init__(self, fn):
        self.fn, self.beats = fn, np.zeros(0, np.int64)

    def __call__(self, x, fs, ref_amp_mv=None):
        peaks, n = self.fn(x, fs, ref_amp_mv)
        self.beats = np.asarray(peaks, np.int64)
        return peaks, n


def analyse_pair(x: np.ndarray, second) -> tuple:
    """(ours's report, the report with bSQI, unreadable) for one window; second: gqrs's beats in it, from its
    start. Ours's beats are the ones its own analysis used (none when it found the trace flat)."""
    from munji_ai.rules import rate_engine as R

    seen = _Seen(R.detect_beats)
    R.detect_beats = seen
    try:
        rep = R.analyse(np.asarray(x, float), FS)
    finally:
        R.detect_beats = seen.fn
    low = unreadable(sqi_values(seen.beats, second, len(x)))
    return rep, (without_slow(rep) if low else rep), low


# ------------------------------------------------------------------ the alerts
def alert_pair(sig, beats, skip, p5, second) -> dict:
    """Labelled alerts once, and ours's alerts alone and with bSQI, window by window, as
    detector_compare.alert_run (the gate as deployed, leads on)."""
    from munji_ai.decision.decision_layer import DecisionLayer
    from munji_ai.eval.eval_rules_holter import FAMILY_OF, reference_report
    from munji_ai.rules import rate_engine as R

    import gate_rule_eval as G

    win, step = int(C.RULES_WINDOW_SEC * FS), int(C.RULES_STRIDE_SEC * FS)
    cum = np.concatenate([[0], np.cumsum(skip)])
    second = np.sort(np.asarray(second, np.int64))
    dl_ref, dls = DecisionLayer(), {OURS: DecisionLayer(), BSQI: DecisionLayer()}
    eng, ref = {OURS: [], BSQI: []}, []
    used = low_n = dropped = 0
    for s in range(0, len(sig) - win + 1, step):
        t = (s + win) / FS
        if cum[s + win] - cum[s]:
            for dl in (dl_ref, *dls.values()):
                dl.on_rate(t, R.RateReport(), usable=True, lead_off=False, complete=False)
            continue
        used += 1
        ok = G.usable(p5, s, win)["mean"] if p5 is not None else True
        r = reference_report(beats, s, s + win)
        ref += [(t, FAMILY_OF[a.kind]) for a in dl_ref.on_rate(t, r, usable=True, lead_off=False)
                if a.severity != "info"]
        inside = second[np.searchsorted(second, s):np.searchsorted(second, s + win)] - s
        rep, rep_b, low = analyse_pair(sig[s:s + win], inside)
        low_n += low
        dropped += int(len(rep_b.findings) < len(rep.findings))
        for c, e in ((OURS, rep), (BSQI, rep_b)):
            eng[c] += [(t, FAMILY_OF[a.kind]) for a in dls[c].on_rate(t, e, usable=ok, lead_off=False)
                       if a.severity != "info"]
    return {"ref": ref, "eng": eng, "used": used, "unreadable": low_n, "dropped": dropped}


def holter_job(args: tuple) -> tuple:
    """One Icentia11k or NSRDB record: false alerts, ours alone and with bSQI."""
    tag, ds, name, raw, gate_ckpt = args
    try:
        from munji_ai.eval import eval_rules_holter as H

        sig, beats, skip = W.load(name, raw, ds)
        valid = ~H.missing_mask(ds, name, raw, len(sig))
        p5 = RG.gate_blocks(gate_ckpt, sig)
        second, errors = second_beats(sig, valid)
        run = alert_pair(sig, beats, skip, p5, second)
        out = {"hours": run["used"] * C.RULES_STRIDE_SEC / 3600.0, "windows": run["used"],
               "unreadable": run["unreadable"], "dropped": run["dropped"], "labelled": len(run["ref"]),
               "errors": errors, "cand": {}}
        for c in (OURS, BSQI):
            eng = run["eng"][c]
            false = [f for t, f in eng if not W.matched(t, f, run["ref"])]
            out["cand"][c] = {"false": dict(Counter(false)), "eng": len(eng),
                              "caught": int(sum(W.matched(t, f, eng) for t, f in run["ref"]))}
        return tag, name, out, ""
    except Exception as e:                                   # report, do not stop the run
        return tag, name, None, f"{type(e).__name__}: {e}"


def cinc_job(path) -> tuple:
    """One CinC 2015 record: whether the alarm's finding is raised before it, ours alone and with bSQI
    (the signal and windows as detector_compare.cinc_job)."""
    path = Path(path)
    try:
        import wfdb

        from munji_ai.data.preprocess import model_path
        from munji_ai.eval import eval_rules_challenge2015 as E

        rec = wfdb.rdrecord(str(path.with_suffix("")))
        kind, label = E._alarm(rec.comments or [])
        if kind is None or label is None:
            return "cinc", path.stem, None, "no true or false label for a rate alarm"
        ch = E._pick_lead(rec.sig_name)
        if ch is None:
            return "cinc", path.stem, None, "no ECG lead"
        fs = int(round(rec.fs))
        raw = np.asarray(rec.p_signal[:int(D.CINC_BEFORE_SEC * fs), ch], float)
        last = raw[int((D.CINC_BEFORE_SEC - E.LOOKBACK_SEC) * fs):]
        if raw.size < int(D.CINC_BEFORE_SEC * fs) or np.isnan(last).any():
            return "cinc", path.stem, None, "no signal in the 50 s before the alarm"
        x = model_path(np.nan_to_num(raw), fs)
        valid = ~np.isnan(raw)
        if len(x) != len(raw):                                   # resampled: the gaps scaled with it
            valid = valid[np.minimum((np.arange(len(x)) * len(raw) // len(x)), len(raw) - 1)]
        second, errors = second_beats(x, valid)
        win, step = int(C.RULES_WINDOW_SEC * FS), int(C.RULES_STRIDE_SEC * FS)
        lo = int((D.CINC_BEFORE_SEC - E.LOOKBACK_SEC) * FS)
        raised, n, low_n = {OURS: False, BSQI: False}, 0, 0
        for s in range(lo, len(x) - win + 1, step):
            rep, rep_b, low = analyse_pair(x[s:s + win], second[(second >= s) & (second < s + win)] - s)
            n, low_n = n + 1, low_n + low
            raised[OURS] |= bool(rep.kinds() & E.ALARMS[kind])
            raised[BSQI] |= bool(rep_b.kinds() & E.ALARMS[kind])
        return "cinc", path.stem, {"kind": kind, "true": bool(label), "lead": rec.sig_name[ch], "raised": raised,
                                   "windows": n, "unreadable": low_n, "errors": errors}, ""
    except Exception as e:                                   # report, do not stop the run
        return "cinc", path.stem, None, f"{type(e).__name__}: {e}"


# ------------------------------------------------------------------ synthetic
def clean_at(times, sec: float = C.RULES_WINDOW_SEC, seed: int = 0) -> np.ndarray:
    """A clean narrow-QRS ECG in mV with beats at the given times (detector_compare.clean_ecg's beat)."""
    n = int(sec * FS)
    tt = np.arange(n) / FS
    x = np.random.default_rng(seed).normal(0, 0.01, n)
    for t in times:
        x += (np.exp(-0.5 * ((tt - t) / 0.012) ** 2) - 0.25 * np.exp(-0.5 * ((tt - t - 0.03) / 0.012) ** 2)
              + 0.25 * np.exp(-0.5 * ((tt - t - 0.28) / 0.06) ** 2))
    return x


def synthetic_cases() -> list:
    """(name, 40 s window, the family of the right answer)."""
    sec = C.RULES_WINDOW_SEC
    every = lambda bpm: np.arange(0.6, sec - 0.6, 60.0 / bpm)       # noqa: E731
    gap = lambda g: np.r_[np.arange(0.6, 16.0, 1.0), np.arange(15.6 + g, sec - 0.6, 1.0)]   # noqa: E731
    cases = [("clean ECG, 30 bpm", clean_at(every(30.0)), "brady"),
             ("clean ECG, 35 bpm", clean_at(every(35.0)), "brady"),
             ("clean ECG, a 4 s pause", clean_at(gap(4.0)), "absence"),
             ("clean ECG, an 8 s gap", clean_at(gap(8.0)), "absence"),
             ("sensor noise only", np.random.default_rng(1).normal(0, 0.01, int(sec * FS)), "absence")]
    cases += [(f"pacing pulses {a} mV {w} ms", PS.pulse_window(a, w), "absence")
              for a in PS.PULSE_MV for w in PS.PULSE_MS]
    cases += [(f"standstill P waves {p} mV", PS.p_waves_only(p), "absence") for p in PS.P_WAVE_MV]
    return cases


def synthetic() -> dict:
    """Each case: the findings of the right family ours gives, alone and with bSQI (gqrs on the window)."""
    from munji_ai.rules import rate_engine as R

    out = {}
    for name, x, right in synthetic_cases():
        rep, rep_b, low = analyse_pair(x, gqrs_piece(x))
        out[name] = {"right": right, "unreadable": bool(low),
                     "ours": sorted(k for k in rep.kinds() if R.KINDS[k][0] == right),
                     "bsqi": sorted(k for k in rep_b.kinds() if R.KINDS[k][0] == right)}
    return out


def lost_synthetic(syn: dict) -> list:
    return [n for n, r in syn.items() if r["ours"] and r["bsqi"] != r["ours"]]


# ------------------------------------------------------------------ pooled
def pooled_cinc(per: dict) -> dict:
    recs = {k.split("/", 1)[1]: r for k, r in per.items() if k.startswith("cinc/")}
    out = {"records": len(recs), "errors": sum(len(r["errors"]) for r in recs.values())}
    for kind in D.CINC_KINDS:
        mine = {n: r for n, r in recs.items() if r["kind"] == kind}
        out[kind] = {"true": sum(r["true"] for r in mine.values()), "false": sum(not r["true"] for r in mine.values())}
        for c in (OURS, BSQI):
            out[kind][c] = {"on_true": sum(r["raised"][c] for r in mine.values() if r["true"]),
                            "on_false": sum(r["raised"][c] for r in mine.values() if not r["true"])}
        out[kind]["lost_true"] = sorted(n for n, r in mine.items() if r["true"] and r["raised"][OURS]
                                        and not r["raised"][BSQI])
    return out


def pooled_alerts(per: dict, tag: str) -> dict:
    recs = [r for k, r in per.items() if k.startswith(tag + "/")]
    hours = sum(r["hours"] for r in recs)
    windows = sum(r["windows"] for r in recs)
    out = {"records": len(recs), "hours": hours, "labelled": sum(r["labelled"] for r in recs),
           "errors": sum(len(r["errors"]) for r in recs),
           "unreadable_share": sum(r["unreadable"] for r in recs) / windows if windows else float("nan"),
           "dropped_share": sum(r["dropped"] for r in recs) / windows if windows else float("nan")}
    for c in (OURS, BSQI):
        fam = sum((Counter(r["cand"][c]["false"]) for r in recs), Counter())
        false = sum(fam.values())
        out[c] = {"false": false, "false_24h": false * 24.0 / hours if hours else float("nan"),
                  "by_family": dict(fam), "caught": sum(r["cand"][c]["caught"] for r in recs)}
    return out


# ------------------------------------------------------------------ the verdict
def verdict(per: dict, syn: dict, full: bool) -> tuple:
    """(lines, passed): the rule fixed before running. passed is None when not judged."""
    lines, checks = [], []
    cinc = pooled_cinc(per)
    lines.append(f"CinC 2015, alarms experts labelled ({cinc['records']} records), raised: ours alone -> with bSQI")
    have_cinc = False
    for kind in D.CINC_KINDS:
        k = cinc[kind]
        if not (k["true"] or k["false"]):
            continue
        have_cinc = have_cinc or k["true"] > 0
        ok = k[BSQI]["on_true"] >= k[OURS]["on_true"]
        checks.append(ok)
        lines.append(f"  {kind:<12s} true {k[OURS]['on_true']:3d} -> {k[BSQI]['on_true']:3d} of {k['true']:3d}"
                     f"   false {k[OURS]['on_false']:3d} -> {k[BSQI]['on_false']:3d} of {k['false']:3d}   "
                     + ("ok" if ok else "TRUE ALARMS LOST: " + ", ".join(k["lost_true"])))
    if not have_cinc:
        lines.append("  no CinC 2015 true alarms: safety not checked")
    lost = lost_synthetic(syn)
    checked = sum(1 for r in syn.values() if r["ours"])
    checks.append(not lost)
    lines.append(f"Synthetic, right answers ours gives: {checked} windows, kept {checked - len(lost)}"
                 + ("   ok" if not lost else "   LOST: " + ", ".join(lost)))
    missing = []
    for tag, label in (("sel", "Icentia11k, run 2's patients"), ("conf", "Icentia11k, run 3's patients"),
                       ("nsrdb", "NSRDB train and val")):
        p = pooled_alerts(per, tag)
        if not p["records"]:
            missing.append(label)
            continue
        a, b = p[OURS], p[BSQI]
        ok = (b["false_24h"] <= a["false_24h"] + PS.FALSE_MARGIN if tag == "nsrdb" else b["false_24h"] < a["false_24h"])
        checks.append(ok)
        lines.append(f"{label}: {p['records']} records, {p['hours']:.0f} h")
        lines.append(f"  false per 24 h {a['false_24h']:.2f} -> {b['false_24h']:.2f}   "
                     + ("ok" if ok else ("HIGHER" if tag == "nsrdb" else "NOT LOWER"))
                     + f"   by family {a['by_family']} -> {b['by_family']}")
        lines.append(f"  (reported) brady and pause held back in {100 * p['unreadable_share']:.1f}% of the time, "
                     f"a finding dropped in {100 * p['dropped_share']:.1f}%; labelled alerts matched "
                     f"{a['caught']} -> {b['caught']} of {p['labelled']}")
    errors = cinc["errors"] + sum(pooled_alerts(per, t)["errors"] for t in ("sel", "conf", "nsrdb"))
    checks.append(errors == 0)
    lines.append(f"gqrs errors: {errors}")
    if not full or missing or not have_cinc:
        why = "a quick look" if not full else "missing: " + ", ".join(missing) if missing else "no CinC true alarms"
        lines.append(f"-> not judged ({why})")
        return lines, None
    passed = bool(all(checks))
    lines.append("-> " + ("PASS: bSQI cuts false alerts and loses no true alarm" if passed
                          else "FAIL: the app stays as it is"))
    return lines, passed


# ------------------------------------------------------------------ running
def run_jobs(fn_name: str, jobs: list, workers: int, per: dict, notes: list, t0: float) -> None:
    import bsqi_check as M                                   # by module name, so spawned workers find it

    fn = getattr(M, fn_name)
    if workers <= 1:
        results = map(fn, jobs)
    else:
        import multiprocessing

        ex = ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"))
        results = (f.result() for f in as_completed([ex.submit(fn, j) for j in jobs]))
    for i, (tag, name, r, note) in enumerate(results):
        if r is None:
            notes.append(f"{tag}/{name}: {note}")
        else:
            per[f"{tag}/{name}"] = r
        print(f"  {i + 1}/{len(jobs)}  {tag}/{name}  {time.time() - t0:.0f} s" + (f"  ({note})" if note else ""),
              flush=True)
    if workers > 1:
        ex.shutdown()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", type=Path, default=C.RAW_DIR)
    ap.add_argument("--splits-file", type=Path, default=None)
    ap.add_argument("--gate-ckpt", type=Path, default=Path("checkpoints/quality_gate.pt"))
    ap.add_argument("--cinc", type=Path, default=D.CINC_DIR,
                    help="the folder CinC 2015's training.zip is unpacked in (its .hea files are found inside)")
    ap.add_argument("--sel", type=int, default=-1, help="how many of run 2's patients (-1: all)")
    ap.add_argument("--conf", type=int, default=-1, help="how many of run 3's patients (-1: all)")
    ap.add_argument("--nsrdb", type=int, default=-1, help="how many NSRDB records (-1: all train and val)")
    ap.add_argument("--workers", type=int, default=max(1, min(4, (os.cpu_count() or 2) - 1)))
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args(argv)

    if not a.gate_ckpt.exists():
        print(f"no quality gate at {a.gate_ckpt} (--gate-ckpt)")
        return 1
    for need in (S5.RUN2_JSON, D.RUN3_JSON):
        if not Path(need).exists():
            print(f"no {need}: the patients of runs 2 and 3 are read from it")
            return 1
    cinc = D.cinc_records(a.cinc)
    if not cinc:
        print(f"no CinC 2015 records in {a.cinc}. Once:\n  mkdir -p {a.cinc} && curl -L -o "
              f"{a.cinc / 'training.zip'} {D.CINC_URL}\n  unzip -q {a.cinc / 'training.zip'} -d {a.cinc}")
        return 1
    if a.workers > 1:
        os.environ.setdefault("OMP_NUM_THREADS", "1")
    import wfdb

    t0 = time.time()
    nsrdb, sel, conf, left_out = D.holter_records(a.splits_file, a.sel, a.conf)
    nsrdb = nsrdb[:a.nsrdb] if a.nsrdb >= 0 else nsrdb
    full = (a.sel == -1 and a.conf == -1 and a.nsrdb == -1
            and len(sel) == D.SEL_FROM[2] and len(conf) == D.CONF_FROM[2])
    print(f"  wfdb {wfdb.__version__}; Icentia11k {len(sel)} (run 2) + {len(conf)} (run 3); NSRDB {len(nsrdb)}; "
          f"CinC 2015 {len(cinc)}; {a.workers} workers" + (f"; left out: {', '.join(left_out)}" if left_out else ""),
          flush=True)
    syn = synthetic()
    per, notes = {}, []
    run_jobs("cinc_job", [str(p) for p in cinc], a.workers, per, notes, t0)
    jobs = ([("sel", "icentia11k", n, a.raw, a.gate_ckpt) for n in sel]
            + [("conf", "icentia11k", n, a.raw, a.gate_ckpt) for n in conf]
            + [("nsrdb", "nsrdb", n, a.raw, a.gate_ckpt) for n in nsrdb])
    run_jobs("holter_job", jobs, a.workers, per, notes, t0)
    lines, passed = verdict(per, syn, full)
    print("\nbSQI (ours + gqrs) BEFORE BRADY AND PAUSE ALERTS\n" + "\n".join(lines))
    if notes:
        print("  records not run: " + "; ".join(notes))
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / OUT_FILE).write_text(json.dumps(
        {"lines": lines, "passed": passed, "full": full, "wfdb": wfdb.__version__, "selection": sel,
         "confirmation": conf, "nsrdb": nsrdb, "synthetic": syn, "records": per, "notes": notes},
        indent=1, default=float))
    print(f"\n{time.time() - t0:.0f} s; results in {a.out / OUT_FILE}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
