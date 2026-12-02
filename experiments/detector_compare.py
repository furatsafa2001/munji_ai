"""Our QRS detector against the published ones, on the same data; the best chosen by the numbers.

    pip install neurokit2==0.3.0 ts2vg==1.2.5             # once: NeuroKit2 (MIT) holds the published
                                                          # detectors; ts2vg (MIT) is what emrich2023 needs
    caffeinate -i python experiments/detector_compare.py
    python experiments/detector_compare.py --gudb-only    # a quick look: Part 1 on GUDB only

Why. Runs 1 to 3 measured 74 to 111 false rate alerts per 24 h on Icentia11k, and rate_alert_why.py found
86% of them come from beats the detector missed. This asks, by measurement, whether a published detector
misses fewer, on the same data and scored the same way.

The candidates
    ours            the app's detector as deployed: rate_engine.detect_beats on each 40 s window. Its beats
                    for the beat-by-beat score are stitched as the app stitches them (template_pairs.detect_all).
    ours_onepass    the same detector run once over the whole record. Not how the app runs it: it shows
                    whether a published detector's edge comes from running without restarting every window.
    15 published    every detector NeuroKit2 0.3.0 documents with a publication (its ecg_peaks list), run once
                    over the whole record, each with NeuroKit2's own cleaning for it where it has one and on
                    the signal as given where it has none (NeuroKit2's own examples do the same):
                      pantompkins1985 hamilton2002 zong2003 martinez2004 christov2004 gamboa2008 elgendi2010
                      elgendi2013 engzeemod2012 manikandan2012 khamis2016 kalidas2017 nabian2018
                      rodrigues2021 emrich2023
                    Left out: neurokit (its documentation says it is unpublished), promac (a combination of
                    the others, documented by a GitHub discussion, not a publication), and koka2022 (in 0.3.0
                    it runs emrich2023).
    Every candidate reads the same signal: the model path, in mV, at 250 Hz, as the app has it. The beats of
    the published detectors and of ours_onepass then go through the two steps ours takes inside its
    decisions, so that the rate engine measures every candidate's beats the same way: R placed at the
    largest 5-18 Hz band-passed value within 75 ms, and the beat kept only if its QRS is over 0.15 mV peak to
    valley (ANSI/AAMI EC13 asks every heart-rate meter not to count 0.15 mV or less).
    "Once over the whole record" is done on each stretch the device would have had (no dropout), in pieces
    of 30 min with 30 s more on each side, each piece keeping its own part.

The data (no test split)
    GUDB          the chest strap (about V2-V1), 25 subjects, 2 min each of sitting, maths, walking, hand
                  bike and jogging, R peaks labelled to the sample (CC BY 3.0). It is the data of a recent
                  published detector benchmark (Porr and Macfarlane, PLoS ONE 2024). Downloaded to --gudb
                  if missing.
    Icentia11k    selection: run 2's 60 patients (rate_gate_eval.json, "fresh"), first record
    Icentia11k    confirmation: run 3's 60 patients (size05_real_eval.json, "new"), and NSRDB train and val
    CinC 2015     the PhysioNet/CinC Challenge 2015 training set (ODC-BY 1.0): 750 ICU recordings, each
                  ending at a bedside-monitor alarm that a team of expert annotators labelled true or false
                  (kept only when at least two reviewed it and two thirds agreed). The safety reference:
                  real events labelled by experts, not by us. --cinc, from
                  physionet.org/files/challenge-2015/1.0.0/training.zip
    Not used: MITDB, and NSTDB's 118 and 119 (EC57's noise test is built on 118 and 119, which are DS1;
    DS1 is for the beat model only, as agreed with Furat).
    First run (1 December, detector_compare.json): it was to select on 60 train or val patients no run had
    used and confirm on 60 more, but only 6 were left and none for the confirmation, so it was not judged.
    Changed before the second run, the rule unchanged: selection on run 2's patients, confirmation on run
    3's. The two draws do not overlap, the published detectors were never fitted to either, and ours is the
    same detector those runs measured.

Part 1, beat by beat, scored as bxb (PhysioNet's tool for ANSI/AAMI EC57 comparisons) does by default: a
detection matches a labelled beat within 150 ms, one to one; Se, +P and F1 over all beats pooled.
    GUDB: the first 10 and the last 4 labelled beats of each recording left out, and detections counted
    from half an interval before the first beat kept to half an interval after the last, as Porr and
    Macfarlane's benchmark does (jf_analysis.py, trim_after_detection).
    Icentia11k: labelled stretches only, from 5 min (bxb, PhysioNet's EC57 tool, starts at 5 min).
Part 2, the alerts on the selection patients, as in the app: 40 s windows every 2.5 s, the quality gate as
deployed (the mean of the blocks), leads on. False rate alerts per 24 h (an engine alert that no labelled
alert of its family matches within 30 s); heart rate within EC13 (10% or 5 bpm), over every window with a
labelled rate (a window where the candidate has no rate counts as outside). The labelled alerts' automatic
"real" sorting is still written to the results file, but not used (third run, below).
Synthetic, every candidate: pacing pulses alone (8 sizes x 4 widths) and standstill P waves alone (0.20 to
0.30 mV), each as the 40 s window the engine gets (patient_size_eval).
CinC 2015, every candidate, as munji_ai.eval.eval_rules_challenge2015 runs the rate engine: the asystole,
extreme bradycardia and extreme tachycardia alarms, on the record's preferred lead (chest first); an alarm
is raised when one of the 40 s windows ending in the 50 s before it holds the matching finding. The
detectors run over the 300 s before the alarm. The engine's own lines (asystole over 6 s, extreme
tachycardia from 150 bpm) are stricter than the Challenge's (4 s, 140 bpm) for every candidate alike, so a
true alarm between the two lines is missed by all and does not separate them.

The choice (fixed before running)
    Check first: on GUDB sitting, at least one published detector has F1 99% or more (Liu et al. 2018: all
    ten common detectors were over 99% on high-quality ECG). If none has, the comparison itself is wrong and
    nothing is chosen.
    A candidate qualifies when, against ours:
        it ran on every record (GUDB, CinC 2015 and selection) without an error;
        CinC 2015, the alarms experts labelled true: it raises not fewer than ours, for asystole, extreme
        bradycardia and extreme tachycardia each;
        selection patients: heart rate within EC13 not lower by more than 0.5 percentage points;
        GUDB, every task pooled: +P not lower by more than 0.5 points (a beat counted where there is none
        could hide a real pause);
        synthetic: it counts no pacing pulse and no standstill P wave that ours does not count (pacemaker
        pulse rejection, IEC 60601-2-27; P waves of standstill, EC13).
    The pick is the qualifying candidate with the fewest false rate alerts per 24 h, if that is fewer than
    ours. Otherwise ours stays and Part 3 does not run.
Part 3, confirmation of the pick against ours on data Part 2 did not see. Bar D1, all must hold:
    on run 3's 60 patients and on NSRDB, each: heart rate within EC13 not lower by more than 0.5
    points, no error;
    NSRDB: false alerts per 24 h not higher by more than 0.1;
    run 3's 60 patients: fewer false alerts per 24 h than ours.
    PASS: the pick is better on fresh data. Adopting it is a separate step: the same detector also gives the
    beats of the patch-on template and of the fast-narrow tracker, so those tests, the pacemaker and tremor
    tests and Furat's port come first. FAIL: ours stays.
    The margins (0.5 points, 0.1 per 24 h) are ours, as in runs 2 and 3.

Third run (1 December, detector_compare_3.json): the second run chose nothing because no rival caught the 5
"real" labelled alerts of run 2's patients that ours caught 1 of. real_alert_look.py then showed that none of
the 5 was a pause: the heart beats on inside the gap, unlabelled, under the 0.5 mV quiet line because these
patients' QRS is small. The third run took "real" from our own review of 37 strips by eye instead. It
picked rodrigues2021, which passed bar D1 (run 3's patients: false alerts 94.23 -> 24.43 per 24 h, rate
within EC13 0.894 -> 0.928; NSRDB: 2.44 -> 0.06 per 24 h), but its safety check rested on that review, and a
review by eye done by us is not an expert reference.
Fourth run (1 December): Icentia11k's labels miss beats, so they cannot say which alert is real. The safety
check therefore moves to alarms that experts labelled (CinC 2015), fixed before this run. Icentia11k's
labelled alerts still count false alerts: an engine alert that the labels do not match. The rest of the
rule is unchanged.

Reads only (GUDB is downloaded to --gudb when missing); writes checkpoints/detector_compare/detector_compare_4.json
(--out; earlier runs' files are left as they are).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
import warnings
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import partial
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import patient_size_eval as PS  # noqa: E402
import rate_alert_why as W  # noqa: E402
import rate_gate_eval as RG  # noqa: E402
import size05_real_eval as S5  # noqa: E402

from munji_ai import config as C  # noqa: E402

FS = C.TARGET_FS
OUT = Path("checkpoints/detector_compare")
NK_VERSION, TS2VG_VERSION = "0.3.0", "1.2.5"

OURS, ONEPASS = "ours", "ours_onepass"
PUBLISHED = ("pantompkins1985", "hamilton2002", "zong2003", "martinez2004", "christov2004", "gamboa2008",
             "elgendi2010", "elgendi2013", "engzeemod2012", "manikandan2012", "khamis2016", "kalidas2017",
             "nabian2018", "rodrigues2021", "emrich2023")
CANDIDATES = (OURS, ONEPASS) + PUBLISHED
# NeuroKit2 0.3.0's ecg_clean, by detector: its own cleaning where it has one. christov2004, zong2003 and
# kalidas2017 are passed through unchanged by ecg_clean itself; the others have no cleaning there.
CLEAN = {"pantompkins1985": "pantompkins1985", "hamilton2002": "hamilton2002", "gamboa2008": "gamboa2008",
         "elgendi2010": "elgendi2010", "elgendi2013": "elgendi2013", "engzeemod2012": "engzeemod2012",
         "emrich2023": "emrich2023"}

TOL = int(round(0.15 * FS))                      # EC57 match window, 150 ms
EC57_START_SEC = 300.0                           # bxb's default start
GUDB_FIRST, GUDB_LAST = 10, -5                   # Porr and Macfarlane: annotations[10 : -5 + 1]
GUDB_URLS = ("https://raw.githubusercontent.com/berndporr/ECG-GUDB/master/docs/experiment_data/",
             "https://berndporr.github.io/ECG-GUDB/experiment_data/")     # as fast_narrow_exercise.py
GUDB_SUBJECTS = 25
GUDB_TASKS = ("sitting", "maths", "walking", "hand_bike", "jogging")      # Porr and Macfarlane's order
CHUNK_SEC, PAD_SEC, MIN_RUN_SEC = 1800.0, 30.0, 10.0
SANITY_F1 = 0.99
RUN3_JSON = RG.OUT / "size05_real_eval.json"
SEL_FROM = (S5.RUN2_JSON, "fresh", 60)             # selection: run 2's patients
CONF_FROM = (RUN3_JSON, "new", 60)                 # confirmation: run 3's patients
OUT_FILE = "detector_compare_2.json"               # the second run (real_alert_look.py reads it)
OUT_FILE_4 = "detector_compare_4.json"             # this, the fourth run; the first is detector_compare.json
CINC_DIR = Path("data/challenge2015")              # training.zip unpacked here, its folder included
CINC_URL = "https://physionet.org/files/challenge-2015/1.0.0/training.zip"
CINC_BEFORE_SEC = 300.0                            # the alarm sits at 300 s in every record


# ------------------------------------------------------------------ the detectors
def nk_detect(x: np.ndarray, method: str) -> np.ndarray:
    """One published detector on x, as NeuroKit2 runs it."""
    import neurokit2 as nk

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        c = nk.ecg_clean(x, sampling_rate=FS, method=CLEAN[method]) if method in CLEAN else x
        p = np.asarray(nk.ecg_findpeaks(c, sampling_rate=FS, method=method)["ECG_R_Peaks"], float)
    return p[np.isfinite(p)].astype(np.int64)


def place_and_floor(x: np.ndarray, peaks) -> np.ndarray:
    """Ours's two steps, for any detector: R at the largest 5-18 Hz band-passed value within 75 ms, then
    only beats over the EC13 floor (0.15 mV peak to valley over +-60 ms)."""
    from munji_ai.rules.qrs_detect import LOCATE_MS, _preprocess
    from munji_ai.rules.rate_engine import qrs_amplitudes_mv

    x = np.asarray(x, float)
    p = np.asarray(peaks, np.int64)
    p = p[(p >= 0) & (p < len(x))]
    if not p.size:
        return p
    bp = np.abs(_preprocess(x, FS)[0])
    half = int(LOCATE_MS / 1000.0 * FS)
    r = np.unique([max(0, c - half) + int(np.argmax(bp[max(0, c - half):min(len(x), c + half + 1)])) for c in p])
    return r[qrs_amplitudes_mv(x, r, FS) > C.QRS_MIN_AMP_MV].astype(np.int64)


def _published_piece(method: str, x: np.ndarray) -> np.ndarray:
    return place_and_floor(x, nk_detect(x, method))


def _ours_piece(x: np.ndarray) -> np.ndarray:
    from munji_ai.rules.qrs_detect import detect_qrs

    return place_and_floor(x, detect_qrs(np.asarray(x, float), FS, min_amp_mv=C.QRS_MIN_AMP_MV))


def runs_of(valid: np.ndarray, min_len: int) -> list:
    """(start, end) of every stretch where valid holds, at least min_len samples long."""
    v = np.concatenate([[False], np.asarray(valid, bool), [False]])
    edges = np.flatnonzero(np.diff(v.astype(np.int8)))
    return [(int(a), int(b)) for a, b in zip(edges[::2], edges[1::2]) if b - a >= min_len]


def one_pass(x: np.ndarray, piece_fn, valid=None) -> tuple:
    """(beats, errors): piece_fn over every stretch of x the device would have had, in pieces of CHUNK_SEC
    with PAD_SEC more on each side, each piece keeping its own part. An error in one piece is reported and
    that piece gives no beats; the rest still run."""
    n = len(x)
    valid = np.ones(n, bool) if valid is None else np.asarray(valid, bool)
    size, pad = int(CHUNK_SEC * FS), int(PAD_SEC * FS)
    out, errors = [], []
    for lo, hi in runs_of(valid, int(MIN_RUN_SEC * FS)):
        for a in range(lo, hi, size):
            b = min(hi, a + size)
            pa, pb = max(lo, a - pad), min(hi, b + pad)
            try:
                p = np.asarray(piece_fn(x[pa:pb]), np.int64) + pa
            except Exception as e:                            # report, do not stop the run
                errors.append(f"{a / FS:.0f} s: {type(e).__name__}: {str(e)[:80]}")
                continue
            out.append(p[(p >= a) & (p < b)])
    beats = np.unique(np.concatenate(out)).astype(np.int64) if out else np.zeros(0, np.int64)
    return beats, errors


def beats_of(cand: str, x: np.ndarray, valid=None) -> tuple:
    """(beats, errors) of one candidate over a whole record."""
    if cand == OURS:
        from munji_ai.data.template_pairs import detect_all

        return detect_all(np.asarray(x, float), FS).astype(np.int64), []
    fn = _ours_piece if cand == ONEPASS else partial(_published_piece, cand)
    return one_pass(np.asarray(x, float), fn, valid)


def clean_ecg(sec: float = 20.0, bpm: float = 70.0) -> np.ndarray:
    """A clean narrow-QRS ECG in mV (R 1 mV, a small S, a T wave), for the preflight."""
    n = int(sec * FS)
    tt = np.arange(n) / FS
    x = np.random.default_rng(0).normal(0, 0.01, n)
    for t in np.arange(0.6, sec - 0.6, 60.0 / bpm):
        x += (np.exp(-0.5 * ((tt - t) / 0.012) ** 2) - 0.25 * np.exp(-0.5 * ((tt - t - 0.03) / 0.012) ** 2)
              + 0.25 * np.exp(-0.5 * ((tt - t - 0.28) / 0.06) ** 2))
    return x


def preflight() -> list:
    """Each published detector on a clean 20 s ECG: the ones that do not run (wrong NeuroKit2, no ts2vg)."""
    x = clean_ecg()
    bad = []
    for m in PUBLISHED:
        try:
            nk_detect(x, m)
        except Exception as e:
            bad.append(f"{m}: {type(e).__name__}: {str(e)[:100]}")
    return bad


# ------------------------------------------------------------------ the scores
def ec57(ref, det, tol: int = TOL) -> tuple:
    """(TP, FN, FP): each labelled beat takes the nearest unused detection within tol, in time order."""
    ref = np.sort(np.asarray(ref, np.int64))
    det = np.sort(np.asarray(det, np.int64))
    used = np.zeros(len(det), bool)
    tp = 0
    for r in ref:
        lo, hi = np.searchsorted(det, r - tol), np.searchsorted(det, r + tol, side="right")
        free = [j for j in range(lo, hi) if not used[j]]
        if free:
            used[min(free, key=lambda j: abs(int(det[j]) - int(r)))] = True
            tp += 1
    return tp, len(ref) - tp, len(det) - tp


def rates(tp: int, fn: int, fp: int) -> dict:
    nan = float("nan")
    return {"se": tp / (tp + fn) if tp + fn else nan, "pp": tp / (tp + fp) if tp + fp else nan,
            "f1": 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else nan}


class _Given:
    """Stands in for rate_engine.detect_beats: the candidate's beats inside the window being analysed."""

    def __init__(self):
        self.beats, self.start = np.zeros(0, np.int64), 0

    def __call__(self, x, fs, ref_amp_mv=None):
        lo = np.searchsorted(self.beats, self.start)
        hi = np.searchsorted(self.beats, self.start + len(x))
        return self.beats[lo:hi] - self.start, 0


def analyse_with(cand: str, x: np.ndarray, beats=None, start: int = 0):
    """rate_engine.analyse on one window: as deployed for ours, else with the candidate's beats."""
    from munji_ai.rules import rate_engine as R

    if cand == OURS:
        return R.analyse(x, FS)
    given, orig = _Given(), R.detect_beats
    given.beats, given.start = np.asarray(beats, np.int64), start
    R.detect_beats = given
    try:
        return R.analyse(x, FS)
    finally:
        R.detect_beats = orig


def alert_run(sig, beats, skip, p5, cand_beats: dict) -> dict:
    """Labelled alerts once, and each candidate's alerts and EC13 count, window by window, as in run 3
    (size05_real_eval.run): the gate as deployed, leads on."""
    from munji_ai.decision.decision_layer import DecisionLayer
    from munji_ai.eval.eval_rules_holter import FAMILY_OF, reference_report
    from munji_ai.rules import rate_engine as R

    import gate_rule_eval as G

    win, step = int(C.RULES_WINDOW_SEC * FS), int(C.RULES_STRIDE_SEC * FS)
    cum = np.concatenate([[0], np.cumsum(skip)])
    dl_ref = DecisionLayer()
    dls = {c: DecisionLayer() for c in cand_beats}
    eng = {c: [] for c in cand_beats}
    hr = {c: [0, 0] for c in cand_beats}
    ref, used = [], 0
    given, orig = _Given(), R.detect_beats
    try:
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
            for c, b in cand_beats.items():
                if c == OURS:
                    R.detect_beats = orig
                else:
                    given.beats, given.start = b, s
                    R.detect_beats = given
                e = R.analyse(sig[s:s + win], FS)
                if np.isfinite(r.bpm):
                    hr[c][1] += 1
                    hr[c][0] += int(np.isfinite(e.bpm) and abs(e.bpm - r.bpm) <= max(0.10 * r.bpm, 5.0))
                eng[c] += [(t, FAMILY_OF[a.kind]) for a in dls[c].on_rate(t, e, usable=ok, lead_off=False)
                           if a.severity != "info"]
    finally:
        R.detect_beats = orig
    return {"ref": ref, "eng": eng, "hr": hr, "used": used}


# ------------------------------------------------------------------ one record
def gudb_job(args: tuple) -> tuple:
    """One GUDB recording (path to its ECG.tsv): every candidate's EC57 counts."""
    path, cands = args
    path = Path(path)
    name = f"{path.parent.parent.name.replace('subject_', 's')}_{path.parent.name}"
    try:
        from munji_ai.data.preprocess import model_path

        raw = np.loadtxt(path, usecols=(0,), ndmin=1) * 1000.0              # volts -> mV
        x = model_path(np.nan_to_num(raw), FS)
        ann = np.sort(np.loadtxt(path.parent / "annotation_cs.tsv", ndmin=1).astype(np.int64))
        if len(ann) < GUDB_FIRST - GUDB_LAST + 2:
            return "gudb", name, None, f"only {len(ann)} labelled beats"
        ref = ann[GUDB_FIRST:len(ann) + GUDB_LAST + 1]
        lo = (ann[GUDB_FIRST - 1] + ann[GUDB_FIRST]) // 2
        hi = (ann[len(ann) + GUDB_LAST] + ann[len(ann) + GUDB_LAST + 1]) // 2
        out = {"task": path.parent.name, "cand": {}}
        for c in cands:
            b, err = beats_of(c, x)
            tp, fn, fp = ec57(ref, b[(b >= lo) & (b <= hi)])
            out["cand"][c] = {"tp": tp, "fn": fn, "fp": fp, "errors": err}
        return "gudb", name, out, ""
    except Exception as e:                                   # report, do not stop the run
        return "gudb", name, None, f"{type(e).__name__}: {e}"


def holter_job(args: tuple) -> tuple:
    """One Icentia11k or NSRDB record: every given candidate's EC57 counts and alerts."""
    tag, ds, name, raw, gate_ckpt, cands = args
    try:
        from munji_ai.data import template_pairs as TP
        from munji_ai.eval import eval_rules_holter as H

        sig, beats, skip = W.load(name, raw, ds)
        valid = ~H.missing_mask(ds, name, raw, len(sig))
        _, wide = TP.templates_from_signal(sig, FS, (), TP.TEMPLATE_SEARCH_SEC)
        size = TP.patient_qrs_mv(wide, FS)
        p5 = RG.gate_blocks(gate_ckpt, sig)
        cand_beats, errors = {}, {}
        for c in cands:
            cand_beats[c], errors[c] = beats_of(c, sig, valid)
        keep = ~skip
        keep[:int(EC57_START_SEC * FS)] = False
        inside = beats[(beats >= 0) & (beats < len(keep))]
        ref = inside[keep[inside]]
        run = alert_run(sig, beats, skip, p5, cand_beats)
        win = int(C.RULES_WINDOW_SEC * FS)
        labelled = []
        for t, fam in run["ref"]:
            e = int(round(t * FS))
            s = max(0, e - win)
            real, why = S5.is_real(fam, sig[s:e], beats[(beats >= s) & (beats < e)] - s, size)
            labelled.append({"t": t, "family": fam, "real": bool(real), "why": why})
        out = {"size_mv": size, "hours": run["used"] * C.RULES_STRIDE_SEC / 3600.0, "labelled": labelled,
               "cand": {}}
        for c in cands:
            b = cand_beats[c]
            tp, fn, fp = ec57(ref, b[keep[b]])
            eng = run["eng"][c]
            caught = [W.matched(a["t"], a["family"], eng) for a in labelled]
            false = [f for t, f in eng if not W.matched(t, f, run["ref"])]
            out["cand"][c] = {"tp": tp, "fn": fn, "fp": fp, "hr_ok": run["hr"][c][0], "hr_n": run["hr"][c][1],
                              "false": dict(Counter(false)), "caught": int(sum(caught)),
                              "caught_real": int(sum(k and a["real"] for k, a in zip(caught, labelled))),
                              "caught_each": [bool(k) for k in caught], "eng": len(eng), "errors": errors[c]}
        return tag, name, out, ""
    except Exception as e:                                   # report, do not stop the run
        return tag, name, None, f"{type(e).__name__}: {e}"


def counted_by(cand: str, x: np.ndarray) -> bool:
    """The engine reports a heartbeat on this window with this candidate's beats (patient_size_eval.counted)."""
    b = None if cand == OURS else beats_of(cand, x)[0]
    return bool(PS.counted(analyse_with(cand, x, b)))


def synthetic(cands) -> dict:
    """Pacing pulses alone and standstill P waves alone, each as one 40 s window: which ones each candidate
    counts as a heartbeat."""
    pulses = {(a, w): PS.pulse_window(a, w) for a in PS.PULSE_MV for w in PS.PULSE_MS}
    waves = {p: PS.p_waves_only(p) for p in PS.P_WAVE_MV}
    return {"pulses": {c: [[a, w] for (a, w), x in pulses.items() if counted_by(c, x)] for c in cands},
            "standstill": {c: [p for p, x in waves.items() if counted_by(c, x)] for c in cands}}


CINC_KINDS = ("asystole", "bradycardia", "tachycardia")


def cinc_records(folder: Path) -> list:
    """The CinC 2015 records of the alarms the rate engine covers: their names start a (asystole),
    b (extreme bradycardia) or t (extreme tachycardia); v and f are ventricular, outside the rate rules."""
    return sorted(p for p in Path(folder).rglob("*.hea") if p.stem[:1].lower() in ("a", "b", "t"))


def cinc_job(args: tuple) -> tuple:
    """One CinC 2015 record: whether the engine raises the alarm's finding before it, with each candidate's
    beats, as munji_ai.eval.eval_rules_challenge2015 runs it."""
    path, cands = args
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
        raw = np.asarray(rec.p_signal[:int(CINC_BEFORE_SEC * fs), ch], float)
        if raw.size < int(CINC_BEFORE_SEC * fs) or np.isnan(raw[int((CINC_BEFORE_SEC - E.LOOKBACK_SEC) * fs):]).any():
            return "cinc", path.stem, None, "no signal in the 50 s before the alarm"
        x = model_path(np.nan_to_num(raw), fs)
        valid = ~np.isnan(raw)
        if len(x) != len(raw):                                   # resampled: the gaps scaled with it
            valid = valid[np.minimum((np.arange(len(x)) * len(raw) // len(x)), len(raw) - 1)]
        win, step = int(C.RULES_WINDOW_SEC * FS), int(C.RULES_STRIDE_SEC * FS)
        lo = int((CINC_BEFORE_SEC - E.LOOKBACK_SEC) * FS)
        out = {"kind": kind, "true": bool(label), "lead": rec.sig_name[ch], "raised": {}, "errors": {}}
        for c in cands:
            b, err = (None, []) if c == OURS else beats_of(c, x, valid)
            out["raised"][c] = any(analyse_with(c, x[s:s + win], b, s).kinds() & E.ALARMS[kind]
                                   for s in range(lo, len(x) - win + 1, step))
            out["errors"][c] = err
        return "cinc", path.stem, out, ""
    except Exception as e:                                   # report, do not stop the run
        return "cinc", path.stem, None, f"{type(e).__name__}: {e}"


# ------------------------------------------------------------------ pooled
def pooled_cinc(per: dict) -> dict:
    """By alarm type: how many true and false alarms, and how many of each every candidate raised."""
    recs = [r for k, r in per.items() if k.startswith("cinc/")]
    out = {"records": len(recs), "errors": {c: sum(len(r["errors"].get(c, [])) for r in recs) for c in CANDIDATES}}
    for kind in CINC_KINDS:
        mine = [r for r in recs if r["kind"] == kind]
        t, f = [r for r in mine if r["true"]], [r for r in mine if not r["true"]]
        out[kind] = {"true": len(t), "false": len(f)}
        for c in CANDIDATES:
            if mine and all(c in r["raised"] for r in mine):
                out[kind][c] = {"on_true": sum(r["raised"][c] for r in t), "on_false": sum(r["raised"][c] for r in f)}
    return out


def pooled_beats(per: dict, tag: str, task: str | None = None) -> dict:
    recs = [r for k, r in per.items() if k.startswith(tag + "/") and (task is None or r.get("task") == task)]
    out = {"records": len(recs)}
    for c in CANDIDATES:
        have = [r["cand"][c] for r in recs if c in r["cand"]]
        if have:
            tp, fn, fp = (sum(h[k] for h in have) for k in ("tp", "fn", "fp"))
            out[c] = {"tp": tp, "fn": fn, "fp": fp, **rates(tp, fn, fp),
                      "errors": sum(len(h["errors"]) for h in have)}
    return out


def pooled_alerts(per: dict, tag: str) -> dict:
    recs = [r for k, r in per.items() if k.startswith(tag + "/")]
    hours = sum(r["hours"] for r in recs)
    out = {"records": len(recs), "hours": hours, "labelled": sum(len(r["labelled"]) for r in recs),
           "real": sum(sum(a["real"] for a in r["labelled"]) for r in recs)}
    for c in CANDIDATES:
        have = [r["cand"][c] for r in recs if c in r["cand"]]
        if not have:
            continue
        hr_n = sum(h["hr_n"] for h in have)
        false = sum(sum(h["false"].values()) for h in have)
        out[c] = {"hr": sum(h["hr_ok"] for h in have) / hr_n if hr_n else float("nan"), "false": false,
                  "false_24h": false * 24.0 / hours if hours else float("nan"),
                  "caught": sum(h["caught"] for h in have), "caught_real": sum(h["caught_real"] for h in have),
                  "by_family": dict(sum((Counter(h["false"]) for h in have), Counter())),
                  "errors": sum(len(h["errors"]) for h in have)}
    return out


# ------------------------------------------------------------------ the choice
def sanity(per: dict) -> tuple:
    """(ok, best published F1 on GUDB sitting, its name)."""
    g = pooled_beats(per, "gudb", "sitting")
    f1 = {c: g[c]["f1"] for c in PUBLISHED if c in g and np.isfinite(g[c]["f1"])}
    if not f1:
        return False, float("nan"), None
    best = max(f1, key=f1.get)
    return f1[best] >= SANITY_F1, f1[best], best


def qualify(sel: dict, gudb: dict, syn: dict, cinc: dict) -> dict:
    """Each candidate's reasons not to qualify against ours (empty: it qualifies)."""
    base = sel[OURS]
    why = {}
    for c in CANDIDATES:
        if c == OURS or c not in sel:
            continue
        s, w = sel[c], []
        g, g0 = gudb.get(c, {}), gudb.get(OURS, {})
        errors = s["errors"] + g.get("errors", 0) + cinc["errors"].get(c, 0)
        if errors:
            w.append(f"{errors} errors")
        if not g.get("pp", np.nan) >= g0.get("pp", np.nan) - PS.HR_MARGIN:   # NaN does not qualify
            w.append("GUDB +P lower")
        for kind in CINC_KINDS:
            k = cinc.get(kind, {})
            if k.get("true") and (c not in k or OURS not in k or k[c]["on_true"] < k[OURS]["on_true"]):
                w.append(f"CinC true {kind} missed")
        if not s["hr"] >= base["hr"] - PS.HR_MARGIN:                       # NaN does not qualify
            w.append("EC13 rate lower")
        if [p for p in syn["pulses"].get(c, []) if p not in syn["pulses"][OURS]]:
            w.append("pacing pulse counted")
        if [p for p in syn["standstill"].get(c, []) if p not in syn["standstill"][OURS]]:
            w.append("standstill P wave counted")
        why[c] = w
    return why


def choose(per: dict, syn: dict) -> tuple:
    """(pick or None, details). None when the check fails, nothing qualifies, or nothing beats ours."""
    ok, f1, best_f1 = sanity(per)
    sel = pooled_alerts(per, "sel")
    if OURS not in sel:
        return None, {"sane": ok, "sanity_f1": f1, "sanity_by": best_f1, "why": {}, "note": "no selection data"}
    cinc = pooled_cinc(per)
    why = qualify(sel, pooled_beats(per, "gudb"), syn, cinc)
    qual = [c for c, w in why.items() if not w]
    best = min(qual, key=lambda c: sel[c]["false_24h"], default=None)
    have_cinc = any(cinc.get(k, {}).get("true") for k in CINC_KINDS)
    pick = (best if ok and have_cinc and best is not None and sel[best]["false_24h"] < sel[OURS]["false_24h"]
            else None)
    note = ("the comparison failed its check" if not ok else "no CinC 2015 true alarms to check safety on"
            if not have_cinc else "nothing qualifies" if best is None else
            "nothing qualifying has fewer false alerts than ours" if pick is None else "")
    return pick, {"sane": ok, "sanity_f1": f1, "sanity_by": best_f1, "why": why, "best": best, "note": note}


def confirm(per: dict, pick: str, full: bool) -> tuple:
    """(lines, passed): bar D1, the pick against ours on the confirmation patients and NSRDB."""
    lines, verdicts, missing = [], [], []
    for tag, label in (("conf", "Icentia11k confirmation patients"), ("nsrdb", "NSRDB train and val")):
        p = pooled_alerts(per, tag)
        if not p["records"] or OURS not in p or pick not in p:
            missing.append(label)
            continue
        a, b = p[OURS], p[pick]
        hr_ok = b["hr"] >= a["hr"] - PS.HR_MARGIN
        err_ok = not b["errors"]
        verdicts += [hr_ok, err_ok]
        lines.append(f"  {label}: {p['records']} records, {p['hours']:.0f} h")
        lines.append(f"    rate within EC13 {a['hr']:.4f} -> {b['hr']:.4f} {'ok' if hr_ok else 'WORSE'}; false per "
                     f"24 h {a['false_24h']:.2f} -> {b['false_24h']:.2f}; errors {b['errors']}")
        bb = pooled_beats(per, tag)
        lines.append(f"    (reported) beats Se / +P: ours {_pct(bb[OURS]['se']).strip()} / {_pct(bb[OURS]['pp']).strip()}"
                     f", {pick} {_pct(bb[pick]['se']).strip()} / {_pct(bb[pick]['pp']).strip()} %")
        if tag == "nsrdb":
            false_ok = b["false_24h"] <= a["false_24h"] + PS.FALSE_MARGIN
            verdicts.append(false_ok)
            lines.append(f"    false per 24 h not higher by more than {PS.FALSE_MARGIN}: {'ok' if false_ok else 'NO'}")
        else:
            gain = b["false_24h"] < a["false_24h"]
            verdicts.append(gain)
            recs = [r for k, r in per.items() if k.startswith("conf/")]
            d = [sum(r["cand"][pick]["false"].values()) - sum(r["cand"][OURS]["false"].values()) for r in recs]
            lines.append(f"    gain: false per 24 h {'lower' if gain else 'NOT LOWER'} (reported: fewer in "
                         f"{sum(v < 0 for v in d)} patients, more in {sum(v > 0 for v in d)}, same in "
                         f"{sum(v == 0 for v in d)}); by family {a['by_family']} -> {b['by_family']}")
    if not full or missing:
        lines.append("  -> not judged (" + ("a quick look" if not full else "missing: " + ", ".join(missing)) + ")")
        return lines, None
    passed = bool(all(verdicts))
    lines.append(f"  -> {'PASS: ' + pick + ' is better on fresh data' if passed else 'FAIL: ours stays'}")
    return lines, passed


# ------------------------------------------------------------------ printing
def _pct(v) -> str:
    return f"{100 * v:6.2f}" if v is not None and np.isfinite(v) else "     -"


def part1_lines(per: dict) -> list:
    tasks = [t for t in GUDB_TASKS if pooled_beats(per, "gudb", t)["records"]]
    g_all = pooled_beats(per, "gudb")
    ic = pooled_beats(per, "sel")
    head = "  detector         " + "".join(f"{t[:9]:>10s}" for t in tasks) + "   GUDB all"
    if ic["records"]:
        head += "   Icentia11k Se / +P / F1"
    lines = [f"PART 1  BEATS (EC57, F1 %; GUDB chest strap {g_all['records']} recordings"
             + (f", Icentia11k {ic['records']} selection patients" if ic["records"] else "") + ")", head]
    by_task = {t: pooled_beats(per, "gudb", t) for t in tasks}
    order = sorted(CANDIDATES, key=lambda c: -(g_all.get(c, {}).get("f1", -1) if np.isfinite(
        g_all.get(c, {}).get("f1", np.nan)) else -1))
    for c in order:
        if c not in g_all and c not in ic:
            continue
        row = f"  {c:<16s} " + "".join(f"{_pct(by_task[t].get(c, {}).get('f1')):>10s}" for t in tasks)
        row += f"   {_pct(g_all.get(c, {}).get('f1'))}"
        if ic["records"] and c in ic:
            row += f"   {_pct(ic[c]['se'])} / {_pct(ic[c]['pp'])} / {_pct(ic[c]['f1'])}"
        errs = g_all.get(c, {}).get("errors", 0) + ic.get(c, {}).get("errors", 0)
        lines.append(row + (f"   ({errs} errors)" if errs else ""))
    return lines


def part2_lines(per: dict, syn: dict, details: dict) -> list:
    sel = pooled_alerts(per, "sel")
    if OURS not in sel:
        return []
    cinc = pooled_cinc(per)
    kinds = [k for k in CINC_KINDS if cinc.get(k, {}).get("true") or cinc.get(k, {}).get("false")]
    counts = ", ".join(f"{k} {cinc[k]['true']} true / {cinc[k]['false']} false" for k in kinds)
    lines = [f"PART 2  ALERTS, Icentia11k selection: {sel['records']} patients, {sel['hours']:.0f} h",
             f"        CinC 2015 expert-labelled alarms ({cinc['records']} records): {counts or 'none'}",
             "  detector          false/24h   CinC true raised (" + "/".join(k[:5] for k in kinds)
             + ")   CinC false raised   EC13 rate   synthetic   qualifies"]
    order = [OURS] + sorted((c for c in CANDIDATES if c != OURS and c in sel), key=lambda c: sel[c]["false_24h"])
    for c in order:
        s = sel[c]
        extra = (len([p for p in syn["pulses"].get(c, []) if p not in syn["pulses"][OURS]])
                 + len([p for p in syn["standstill"].get(c, []) if p not in syn["standstill"][OURS]]))
        q = "(ours)" if c == OURS else ("yes" if not details["why"].get(c) else "no: " + ", ".join(details["why"][c]))
        on_true = "/".join(str(cinc[k][c]["on_true"]) if c in cinc[k] else "-" for k in kinds)
        on_false = sum(cinc[k][c]["on_false"] for k in kinds if c in cinc[k])
        lines.append(f"  {c:<16s} {s['false_24h']:10.2f}   {on_true:>24s}   {on_false:17d}   {_pct(s['hr'])} %   "
                     f"{('+' + str(extra)) if extra else 'as ours':>9s}   {q}")
    return lines


# ------------------------------------------------------------------ data
def fetch(url: str, dest: Path) -> str:
    """One file: 'kept' if already there, 'fetched', 'missing' (404) or 'failed'."""
    if dest.exists() and dest.stat().st_size > 0:
        return "kept"
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    try:
        with urllib.request.urlopen(url, timeout=120) as r, open(tmp, "wb") as f:
            f.write(r.read())
        tmp.replace(dest)
        return "fetched"
    except urllib.error.HTTPError as e:
        tmp.unlink(missing_ok=True)
        return "missing" if e.code == 404 else "failed"
    except (urllib.error.URLError, OSError):
        tmp.unlink(missing_ok=True)
        return "failed"


def download_gudb(root: Path, get=fetch) -> dict:
    """GUDB's chest-strap ECG and its R-peak labels, subject_00 to subject_24, every task."""
    n = Counter()
    for s in range(GUDB_SUBJECTS):
        for task in GUDB_TASKS:
            for f in ("ECG.tsv", "annotation_cs.tsv"):
                rel = f"subject_{s:02d}/{task}/{f}"
                res = "failed"
                for base in GUDB_URLS:
                    res = get(base + rel, Path(root) / rel)
                    if res in ("kept", "fetched"):
                        break
                n[f"{f} {res}"] += 1
    return dict(n)


def gudb_records(root: Path) -> list:
    return sorted(p for p in Path(root).glob("subject_*/*/ECG.tsv")
                  if p.parent.name in GUDB_TASKS and p.stat().st_size > 0
                  and (p.parent / "annotation_cs.tsv").exists() and (p.parent / "annotation_cs.tsv").stat().st_size > 0)


def listed(path: Path, key: str) -> list:
    """The Icentia11k records an earlier run lists in its results file."""
    try:
        return sorted(json.loads(Path(path).read_text()).get(key, []))
    except (OSError, ValueError):
        return []


def holter_records(splits_file, n_sel: int = -1, n_conf: int = -1) -> tuple:
    """(nsrdb, selection, confirmation, left out): run 2's patients select, run 3's confirm. A record that
    is not train or val here, or that both runs list, is left out (and named)."""
    from munji_ai.data import splits as S

    manifest = S.load(splits_file)
    nsrdb = sorted({n for sp in ("train", "val") for n in S.records_in(manifest, sp, "nsrdb")})
    first = {n for sp in ("train", "val") for n in S.records_in(manifest, sp, "icentia11k") if n.endswith("_s00")}
    sel, conf = listed(*SEL_FROM[:2]), listed(*CONF_FROM[:2])
    both = set(sel) & set(conf)
    out = sorted({n for n in sel + conf if n not in first} | both)
    sel = [n for n in sel if n in first and n not in both]
    conf = [n for n in conf if n in first and n not in both]
    return nsrdb, sel[:n_sel] if n_sel >= 0 else sel, conf[:n_conf] if n_conf >= 0 else conf, out


def run_jobs(fn_name: str, jobs: list, workers: int, per: dict, notes: list, t0: float) -> None:
    import detector_compare as M                             # by module name, so spawned workers find it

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


# ------------------------------------------------------------------ main
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", type=Path, default=C.RAW_DIR)
    ap.add_argument("--splits-file", type=Path, default=None)
    ap.add_argument("--gate-ckpt", type=Path, default=Path("checkpoints/quality_gate.pt"))
    ap.add_argument("--gudb", type=Path, default=Path("data/gudb"))
    ap.add_argument("--no-download", action="store_true", help="use GUDB as it is on disk")
    ap.add_argument("--gudb-only", action="store_true", help="a quick look: Part 1 on GUDB only, not judged")
    ap.add_argument("--sel", type=int, default=-1, help="how many of run 2's patients select (-1: all)")
    ap.add_argument("--conf", type=int, default=-1, help="how many of run 3's patients confirm (-1: all)")
    ap.add_argument("--nsrdb", type=int, default=-1, help="NSRDB records in Part 3 (-1: all train and val)")
    ap.add_argument("--cinc", type=Path, default=CINC_DIR,
                    help="the folder CinC 2015's training.zip is unpacked in (its .hea files are found inside)")
    ap.add_argument("--workers", type=int, default=max(1, min(4, (os.cpu_count() or 2) - 1)))
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args(argv)

    import importlib.util

    if importlib.util.find_spec("neurokit2") is None:
        print(f"needs NeuroKit2:  pip install neurokit2=={NK_VERSION} ts2vg=={TS2VG_VERSION}")
        return 1
    import neurokit2 as nk

    bad = preflight()
    if bad:
        print(f"these published detectors do not run here (pip install neurokit2=={NK_VERSION} "
              f"ts2vg=={TS2VG_VERSION}):\n  " + "\n  ".join(bad))
        return 1
    if not a.gudb_only:
        if not a.gate_ckpt.exists():
            print(f"no quality gate at {a.gate_ckpt} (--gate-ckpt)")
            return 1
        for need in (S5.RUN2_JSON, RUN3_JSON):
            if not need.exists():
                print(f"no {need}: the patients of runs 2 and 3 must be left out")
                return 1
    if not a.gudb_only and not cinc_records(a.cinc):
        print(f"no CinC 2015 records in {a.cinc}. Once:\n  mkdir -p {a.cinc} && curl -L -o "
              f"{a.cinc / 'training.zip'} {CINC_URL}\n  unzip -q {a.cinc / 'training.zip'} -d {a.cinc}")
        return 1
    if a.workers > 1:
        os.environ.setdefault("OMP_NUM_THREADS", "1")
    full = not a.gudb_only and a.sel == -1 and a.conf == -1 and a.nsrdb == -1
    t0 = time.time()
    print(f"  NeuroKit2 {nk.__version__} (planned {NK_VERSION}); {len(CANDIDATES)} candidates; {a.workers} workers",
          flush=True)

    if not a.no_download:
        print("  GUDB: " + ", ".join(f"{k} {v}" for k, v in sorted(download_gudb(a.gudb).items())), flush=True)
    gudb = gudb_records(a.gudb)
    per, notes = {}, []
    syn, pick, details, sel, conf, nsrdb = None, None, {}, [], [], []
    if a.gudb_only:
        run_jobs("gudb_job", [(str(p), CANDIDATES) for p in gudb], a.workers, per, notes, t0)
    else:
        nsrdb, sel, conf, left_out = holter_records(a.splits_file, a.sel, a.conf)
        nsrdb = nsrdb[:a.nsrdb] if a.nsrdb >= 0 else nsrdb
        full = full and len(sel) == SEL_FROM[2] and len(conf) == CONF_FROM[2]
        print(f"  GUDB {len(gudb)} recordings; Icentia11k selection {len(sel)} (run 2), confirmation {len(conf)} "
              f"(run 3); NSRDB {len(nsrdb)}" + (f"; left out: {', '.join(left_out)}" if left_out else ""), flush=True)
        syn = synthetic(CANDIDATES)
        jobs = [(str(p), CANDIDATES) for p in gudb]
        run_jobs("gudb_job", jobs, a.workers, per, notes, t0)
        jobs = [("sel", "icentia11k", n, a.raw, a.gate_ckpt, CANDIDATES) for n in sel]
        run_jobs("holter_job", jobs, a.workers, per, notes, t0)
        cinc = cinc_records(a.cinc)
        print(f"  CinC 2015: {len(cinc)} asystole, bradycardia and tachycardia records", flush=True)
        run_jobs("cinc_job", [(str(p), CANDIDATES) for p in cinc], a.workers, per, notes, t0)
        pick, details = choose(per, syn)

    lines = part1_lines(per)
    if not a.gudb_only:
        ok, f1, by = details.get("sane"), details.get("sanity_f1"), details.get("sanity_by")
        lines += ["", f"CHECK  best published F1 on GUDB sitting {_pct(f1).strip()} % ({by}): "
                      f"{'ok' if ok else 'FAILED, nothing is chosen'}", ""]
        lines += part2_lines(per, syn, details)
        lines += ["", f"PICK  {pick or 'none: ours stays'}" + (f" ({details['note']})" if details.get("note") else "")]
    passed = None
    if pick:
        jobs = [("conf", "icentia11k", n, a.raw, a.gate_ckpt, (OURS, pick)) for n in conf]
        jobs += [("nsrdb", "nsrdb", n, a.raw, a.gate_ckpt, (OURS, pick)) for n in nsrdb]
        run_jobs("holter_job", jobs, a.workers, per, notes, t0)
        conf_lines, passed = confirm(per, pick, full)
        lines += ["", f"PART 3  CONFIRMATION, {pick} against ours (bar D1)"] + conf_lines
    elif not a.gudb_only:
        lines.append("PART 3  not run")
    if a.gudb_only:
        lines.append("  -> a quick look, not judged")
    print("\nQRS DETECTORS, OURS AGAINST THE PUBLISHED ONES\n" + "\n".join(lines))
    if notes:
        print("  records not run: " + "; ".join(notes))
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / OUT_FILE_4).write_text(json.dumps(
        {"lines": lines, "pick": pick, "passed": passed, "full": full, "neurokit2": nk.__version__,
         "selection": sel, "confirmation": conf, "nsrdb": nsrdb, "synthetic": syn, "details": details,
         "records": per, "notes": notes}, indent=1, default=float))
    print(f"\n{time.time() - t0:.0f} s; results in {a.out / OUT_FILE_4}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
