"""The second search for missed beats before a pause or bradycardia alert (rules/gap_search.py, GAP_SEARCH) against the
app today (now_p): fewer false alerts with no real alert lost, on patients nobody has looked at.

    caffeinate -i python experiments/gap_search_eval.py --download-only      # fetch the new patients
    caffeinate -i python experiments/gap_search_eval.py                      # the run, judged
    python experiments/gap_search_eval.py --icentia 5 --edb 2 --fantasia 2   # a quick look, not judged

Why. 86% of the false bradycardia and pause alerts come from beats the detector missed (rate_alert_why.py). Every
fix to the detector's size memory failed its bars (MEMORY_TRUST, MEMORY_CARRY, SHAPE_CHECK, GAP_ANCHOR,
TEMPLATE_GUARD), the last in carry_final_eval.py (9 Dec 2026): carry_a and carry_g cut false alerts on its 300 new
patients (56.10 per 24 h to 42.20 and 45.43), but each lost a REAL labelled bradycardia (p08278_s00), so the app stays
as it is. Of now_p's 799 false alerts there, 538 came from the 70 patients with a patch-on QRS under 0.5 mV.
rules/gap_search.py (off) leaves the detector as it is: in a window with a pause or a sustained or profound
bradycardia finding it looks again, inside each long interval, for the patient's own beat learnt from the beats next
to it (real_check.judge_local's search, one copy), and withholds the finding when the beats found leave no pause and no
such bradycardia; UNSURE in any form sends. Loop recorders confirm a pause the same way, with a second, more sensitive
look before they keep it (Passman 2017, Richards 2025, Gopinathannair 2023, Medtronic US 2021/0267528: its docstring).

The versions, both with the gate as deployed, leads on, the beat model check and the P-wave check, each record's P
wave, QRS template and patch-on QRS size learnt once, as at patch-on (carry_recheck_eval.record_job,
template_guard_eval.cinc_job), and the template handed to every rate window (with qrs_detect.SHAPE_CHECK off it changes
nothing in the detector):
    now_p: the app today;
    gap_p: now_p with gap_search.GAP_SEARCH on.

The data (fixed before running), no test split. MIT-BIH is not used: its DS2 half is the held-out test, its DS1 half
the beat model's own.
    Icentia11k, new patients: the next N_ICENTIA in carry_fix_eval.pool()'s order after every patient the nine earlier
        runs took or skipped (AFTER: carry_final_eval.py's eight and carry_final_eval.py itself), segment s00, fetched
        into data/beat_check_extra, kept in SELECTION_FILE. Without the nine selection files there is no knowing which
        patients are new: refused.
    EDB and Fantasia: every train and val record, as beat_check_more.py.
    CinC 2015: the training alarms experts labelled, b187l among them.
    Synthetic: template_guard_eval.synthetic (beat_check_eval's cases, memory_carry_eval's and p_wave_eval's streams).
    Built true pauses: in every record of those three sources, built and measured as carry_final_eval.py builds and
        measures them (carry_recheck_eval.pause_case, then pause_leftovers.pause_left: clean when every leftover is
        under 0.15 mV), PAUSES_PER_RECORD a record: 8. carry_final_eval.py built 6, and its new patients gave 272 clean
        built pauses now_p sent a pause alert (not an asystole) on; the search never looks at a window with an
        asystole, so the pause alerts are the ones it could withhold. More for bar I's count, as asked on 8 Dec.
    J's streams, a true sinus bradycardia: SINUS_SEC of sinus rhythm at 70 bpm (patch-on: the template and the P wave
        learnt from it), then SLOW_SEC at 30, 33, 36 and 39 bpm, the same beat throughout, in tests/test_gap_search.py's
        seven shapes (SHAPES: normal; long QT, the T wave past the 0.45 s trim; a T wave of 0.6 of the QRS; long PR,
        the P wave inside the part searched; a P wave of 0.6 of the QRS; a P wave half the QRS and 15 ms wide; long PR
        and long QT), QRS 1.0, 0.4 and 0.3 mV, each streamed with the P wave learnt and with none: 168 streams.
    K's streams, a true pause with noise inside: SINUS_SEC of sinus rhythm at 70 bpm, a true pause of 4.5 or 8 s (no
        beat, no P wave), then 60 s more at 70 bpm; QRS 1.0, 0.4, 0.3 and 0.2 mV; inside the pause, between the
        engine's trims, noise scaled to NOISE_PTP_MV (0.49 mV peak to peak, just under config.ABSENCE_MAX_PTP_MV, so
        the gap stays quiet): Gaussian, muscle (20 to 40 Hz), baseline wander (0.4 Hz), motion (1 to 8 Hz), 3 seeds:
        96 streams.
        J's and K's streams are streamed as carry_fix_eval.streamed streams them (rate_engine.sliding_reports, the
        decision layer, leads on, the signal usable; no beat model check).
    Reported, not judged (looked at already): Icentia11k carry_recheck_eval.SEEN.

Real labelled alerts and their matching: as carry_recheck_eval.py (an absence REAL by real_check.judge_local, the
UNSURE ones apart; an absence matched only on the same gap). A version alerts on a built pause as there.

Pass (fixed before running), gap_p against now_p, with the beat model check:
    A. the beat model, every record, every built pause's stretch and its leftovers, and J's and K's streams ran
       without an error, and no search ended in one (gap_search writes "error: ..." and sends the finding);
    B. to H. as carry_recheck_eval.py's docstring words them: CinC 2015, each alarm type, true alarms raised not
       fewer and false not more; synthetic, every right answer kept (p_wave_eval.py's known limit reported apart); no
       REAL labelled alert lost (new Icentia11k patients, EDB, Fantasia; the UNSURE absences counted apart and drawn);
       heart rate within EC13 not lower by more than 0.5 percentage points; new Icentia11k patients, fewer false
       alerts per 24 h with the 95% interval of the cut above zero; EDB and Fantasia, not more by over 0.1 per 24 h;
       each heart block of p_wave_eval.p_streams(), the ventricles' rate read and a bradycardia alert sent;
    I. built true pauses, clean, of the new patients: on every one now_p sends an absence alert on, gap_p sends one
       too, as strong (an asystole where now_p's is one). Judged only when now_p sends a pause alert (not an asystole)
       on MIN_PAUSE_ALERTED (200) of them or more: with none missed of 200, the share missed is under 1.5% (95%, the
       rule of three). How many there are is printed;
    J. a true sinus bradycardia of 30 to 39 bpm keeps its alert: in each of J's streams, every kind of alert now_p
       sends, gap_p sends too, no later (so a profound bradycardia stays profound);
    K. a true pause with noise just under 0.5 mV inside keeps its alert: the same in each of K's streams.
    J and K count only where now_p alerts; each needs now_p to alert in one of its streams at least.
    gap_p passes: GAP_SEARCH can go on once agreed, the app handing the template to every rate window. It does not:
    GAP_SEARCH stays off.
Reported, not judged: the search's work in gap_p's windows, by source (the windows searched, its verdict on each
finding, why it did not judge, the beats found and kept); the time a rate window took in each version, on this
machine; false alerts by patch-on QRS; judge_local's verdicts on the labelled absences; the built pauses by kind,
length and patch-on QRS, clean and not, every version's alert; gap_p's misses on the built pauses not clean and on EDB's
and Fantasia's clean ones, its alerts where now_p sends none, how much later its first alert comes; J and K by shape,
noise and size; templates and P waves learnt; b187l and the records looked at already.
Drawn, as carry_final_eval.py (PER_PAGE to a page, MAX_PAGES pages at most): every clean built pause gap_p misses or
sends a weaker alert on, every REAL labelled alert lost, the UNSURE ones lost, then the built pauses not clean it
misses.

Fetches into data/beat_check_extra (--extra); writes checkpoints/gap_search/gap_search_eval.json and the pictures in
checkpoints/gap_search/pictures (--out).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import beat_check_eval as BC  # noqa: E402
import beat_check_more as BM  # noqa: E402
import carry_final_eval as CFIN  # noqa: E402
import carry_fix_eval as CF  # noqa: E402
import carry_recheck_eval as G  # noqa: E402
import detector_compare as D  # noqa: E402
import p_wave_eval as PE  # noqa: E402
import real_check as RC  # noqa: E402
import template_guard_eval as TG  # noqa: E402

from munji_ai import config as C  # noqa: E402
from munji_ai.rules import gap_search as GS  # noqa: E402

FS = C.TARGET_FS
OURS, CHECK = BC.OURS, BC.CHECK
BASE, GAP = "now_p", "gap_p"
RUN = (BASE, GAP)
WHAT = "gap_search.GAP_SEARCH on, the patch-on QRS template handed to every rate window"
STEPS = ((GAP, "the second search for missed beats", WHAT),)
SOURCES = G.SOURCES
N_ICENTIA = 300
AFTER = CFIN.AFTER + (CFIN.SELECTION_FILE,)                # the patients already used: nine runs
SELECTION_FILE = "selection_gap_search.json"
PAUSES_PER_RECORD = 8                                      # carry_final_eval.py's 6, raised for bar I's count
MIN_PAUSE_ALERTED = 200                                    # bar I judged from this many now_p pause alerts
JUDGED_TAG = CFIN.JUDGED_TAG                               # the new patients
CLEAN_MV = CFIN.CLEAN_MV
GAP_DEFAULT = GS.GAP_SEARCH                                # as imported (off), put back after every job
OUT = Path("checkpoints/gap_search")
OUT_FILE = "gap_search_eval.json"
PIC_DIR = "pictures"
DRAWN_AS = "carry_g"                                       # carry_recheck_eval.draw's colour gap_p's beats are drawn in
MAX_ERRORS_KEPT = 5                                        # a search's error messages kept per job

SINUS_SEC = PE.SINUS_SEC                                   # J's and K's streams: the sinus rhythm first (patch-on)
SINUS_BPM = 70.0
SLOW_SEC = 120.0                                           # J: the slow rhythm after it (a 30 s hold, four times over)
SLOW_BPM = (30.0, 33.0, 36.0, 39.0)                        # J: under config.NOTIFY_BRADY_URGENT_BPM (40), as asked
SLOW_QRS_MV = (1.0, 0.4, 0.3)
SHAPES = (("normal", {}),                                  # J: tests/test_gap_search.py's seven
          ("long QT: the T wave past the 0.45 s trim (its peak 0.50 s after R)", dict(qt=0.50, t_sd=0.07, t_mv=0.35)),
          ("long QT: a T wave of 0.6 of the QRS", dict(qt=0.52, t_sd=0.06, t_mv=0.6)),
          ("long PR: the P wave inside the part searched (its peak 0.32 s before R)", dict(pr=0.32)),
          ("long PR: a P wave of 0.6 of the QRS", dict(pr=0.34, p_share=0.6)),
          ("long PR: a P wave half the QRS, 15 ms wide", dict(pr=0.32, p_share=0.5, p_sd=0.015)),
          ("long PR and long QT", dict(pr=0.32, qt=0.50, t_sd=0.07, t_mv=0.35)))
NOISES = ("Gaussian", "muscle (20-40 Hz)", "baseline wander (0.4 Hz)", "motion (1-8 Hz)")
NOISE_QRS_MV = (1.0, 0.4, 0.3, 0.2)
NOISE_GAP_SEC = (4.5, 8.0)                                 # K: a pause and an asystole
NOISE_SEEDS = (1, 2, 3)
NOISE_PTP_MV = 0.49                                        # K: just under config.ABSENCE_MAX_PTP_MV (0.5)
AFTER_PAUSE_SEC = 60.0                                     # K: the sinus rhythm after the pause

_TG_SET, _TG_RESTORE, _CF_REPORTS = TG.set_version, TG.restore, CF.reports    # as imported
_KEEP = {}                                                 # what versions() changes, as it was
_TALLY: dict = {}                                          # this job's search tally, by where (record, built, cinc)
_WHERE = ["record"]


# ------------------------------------------------------------------ the two versions
def set_version(v: str) -> None:
    """now_p as template_guard_eval sets it (P-wave check on, every memory switch off); gap_p, GAP_SEARCH on too."""
    _TG_SET(BASE)
    GS.GAP_SEARCH = v == GAP


def restore() -> None:
    """The app's switches back as they were imported, GAP_SEARCH among them."""
    _TG_RESTORE()
    GS.GAP_SEARCH = GAP_DEFAULT


@contextmanager
def versions():
    """carry_recheck_eval and template_guard_eval run now_p and gap_p (RUN): their versions, steps and switches, six
    built pauses become PAUSES_PER_RECORD each measured as carry_final_eval measures them, and carry_fix_eval.reports
    tallied (reports); all put back after, the switches too."""
    if _KEEP:                                              # already in: one level only
        yield
        return
    _KEEP.update({"TG.set_version": TG.set_version, "TG.restore": TG.restore, "TG.RUN": TG.RUN,
                  "TG.VERSIONS": TG.VERSIONS, "TG.REPORTED": TG.REPORTED, "G.VERSIONS": G.VERSIONS,
                  "G.STEPS": G.STEPS, "G.MARKS": G.MARKS, "G.PAUSES_PER_RECORD": G.PAUSES_PER_RECORD,
                  "G.pause_case": G.pause_case, "CF.reports": CF.reports})
    try:
        TG.set_version, TG.restore = set_version, restore
        TG.RUN, TG.VERSIONS, TG.REPORTED = RUN, RUN, GAP
        G.VERSIONS, G.STEPS, G.MARKS = RUN, STEPS, ("judge_local",) + RUN
        G.PAUSES_PER_RECORD, G.pause_case = PAUSES_PER_RECORD, pause_case
        CF.reports = reports
        yield
    finally:
        restore()
        TG.set_version, TG.restore = _KEEP["TG.set_version"], _KEEP["TG.restore"]
        TG.RUN, TG.VERSIONS, TG.REPORTED = _KEEP["TG.RUN"], _KEEP["TG.VERSIONS"], _KEEP["TG.REPORTED"]
        G.VERSIONS, G.STEPS, G.MARKS = _KEEP["G.VERSIONS"], _KEEP["G.STEPS"], _KEEP["G.MARKS"]
        G.PAUSES_PER_RECORD, G.pause_case = _KEEP["G.PAUSES_PER_RECORD"], _KEEP["G.pause_case"]
        CF.reports = _KEEP["CF.reports"]
        _KEEP.clear()


# ------------------------------------------------------------------ what the search did
def new_tally() -> dict:
    return {"windows": Counter(), "seconds": Counter(), "searched": 0, "outcome": Counter(), "why": Counter(),
            "unsure": Counter(), "added": 0, "errors": 0, "error_text": []}


def tally() -> dict:
    return _TALLY.setdefault(_WHERE[0], new_tally())


def reports(x, bm, whole: bool, carry, step: int, pw, tpl) -> tuple:
    """carry_fix_eval.reports, timed for the version running, and what the search did in the window (gap_p's
    rep.gap_search) added to this job's tally."""
    t0 = time.perf_counter()
    reps, handed = _CF_REPORTS(x, bm, whole, carry, step, pw, tpl)
    v = GAP if GS.GAP_SEARCH else BASE
    t = tally()
    t["windows"][v] += 1
    t["seconds"][v] += time.perf_counter() - t0
    gs = reps[OURS].gap_search if GS.GAP_SEARCH else None
    if gs is not None:
        t["searched"] += 1
        t["outcome"].update(f"{k}: {o}" for k, o in gs.outcome.items())
        if gs.why.startswith("error"):
            t["errors"] += 1
            t["why"]["error"] += 1
            if len(t["error_text"]) < MAX_ERRORS_KEPT:
                t["error_text"].append(gs.why)
        elif gs.why:
            t["why"][gs.why] += 1
        t["unsure"].update(iv.unsure for iv in gs.intervals if iv.unsure)
        t["added"] += int(len(gs.added))
    return reps, handed


def plain(t: dict) -> dict:
    """A tally as JSON can keep it."""
    return {k: dict(v) if isinstance(v, Counter) else v for k, v in t.items()}


def merged(tallies) -> dict:
    """Tallies added up."""
    out = new_tally()
    for t in tallies:
        for k, v in t.items():
            if isinstance(out[k], Counter):
                out[k].update(v)
            elif isinstance(out[k], list):
                out[k] += v
            else:
                out[k] += v
    return out


# ------------------------------------------------------------------ the new Icentia11k patients
def select_new(extra: Path, n: int, raw: Path, seen: set, log=print, fetcher=None) -> dict:
    """template_guard_eval.select_new after the nine earlier runs, kept in this run's own SELECTION_FILE."""
    keep = TG.AFTER, TG.SELECTION_FILE
    TG.AFTER, TG.SELECTION_FILE = AFTER, SELECTION_FILE
    try:
        return TG.select_new(extra, n, raw, seen, log, fetcher)
    finally:
        TG.AFTER, TG.SELECTION_FILE = keep


# ------------------------------------------------------------------ the jobs
def pause_case(*args) -> tuple:
    """carry_final_eval.pause_case, the search's work in the built pause's stretch tallied apart (built)."""
    _WHERE[0] = "built"
    try:
        return CFIN.pause_case(*args)
    finally:
        _WHERE[0] = "record"


def record_job(args: tuple) -> tuple:
    """carry_recheck_eval.record_job over now_p and gap_p, PAUSES_PER_RECORD built pauses each measured
    (carry_final_eval.pause_case), and the search's tally (gap_search: record and built)."""
    _TALLY.clear()
    _WHERE[0] = "record"
    with versions():
        tag, name, out, note = G.record_job(args)
    if out is not None:
        out["gap_search"] = {k: plain(v) for k, v in _TALLY.items()}
    return tag, name, out, note


def cinc_job(args: tuple) -> tuple:
    """template_guard_eval.cinc_job over now_p and gap_p, and the search's tally (gap_search: cinc)."""
    _TALLY.clear()
    _WHERE[0] = "cinc"
    try:
        with versions():
            tag, name, out, note = TG.cinc_job(args)
    finally:
        _WHERE[0] = "record"
    if out is not None:
        out["gap_search"] = {k: plain(v) for k, v in _TALLY.items()}
    return tag, name, out, note


def run_jobs(fn_name: str, jobs: list, workers: int, per: dict, notes: list, t0: float) -> None:
    import gap_search_eval as M                              # by module name, so spawned workers find it

    fn = getattr(M, fn_name)
    if workers <= 1:
        results = map(fn, jobs)
    else:
        import multiprocessing
        from concurrent.futures import ProcessPoolExecutor, as_completed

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


# ------------------------------------------------------------------ J's and K's streams
def beats_mv(sec: float, r_times, qrs: float, p_mv: float = 0.15, pr: float = 0.16, p_sd: float = 0.02,
             t_mv: float = 0.25, qt: float = 0.28, t_sd: float = 0.06, p_share: float | None = None, seed: int = 0,
             noise: float = 0.01) -> np.ndarray:
    """sec seconds in mV, not filtered: at each R time a narrow QRS of qrs mV (memory_carry_eval.ecg_at's R and S,
    Gaussians of 12 ms), its T wave (t_mv of the QRS, its peak qt s after R, a Gaussian of t_sd s) and its P wave
    (p_mv mV, or p_share of the QRS; its peak pr s before R, a Gaussian of p_sd s), over Gaussian noise of noise mV:
    tests/test_gap_search.py's beat."""
    n = int(round(sec * FS))
    x = np.random.default_rng(seed).normal(0, noise, n)
    p = qrs * p_share if p_share is not None else p_mv
    k = np.arange(-int(0.6 * FS), int(0.9 * FS))
    d = k / FS

    def g(c, sd):
        return np.exp(-0.5 * ((d - c) / sd) ** 2)

    wave = qrs * (g(0.0, 0.012) - 0.25 * g(0.03, 0.012) + t_mv * g(qt, t_sd)) + p * g(-pr, p_sd)
    for t in r_times:
        i = int(round(t * FS)) + k
        m = (i >= 0) & (i < n)
        x[i[m]] += wave[m]
    return x


def sinus_times(start: float, stop: float, bpm: float = SINUS_BPM) -> np.ndarray:
    return np.arange(start, stop, 60.0 / bpm)


def slow_streams() -> list:
    """J: [(name, shape, the stream on the model path, QRS mV, bpm)], SINUS_SEC at 70 bpm then SLOW_SEC slow."""
    out = []
    for j, (shape, morph) in enumerate(SHAPES):
        for bpm in SLOW_BPM:
            for qrs in SLOW_QRS_MV:
                on = sinus_times(0.5, SINUS_SEC)
                slow = np.arange(on[-1] + 60.0 / bpm, SINUS_SEC + SLOW_SEC - 0.5, 60.0 / bpm)
                x = beats_mv(SINUS_SEC + SLOW_SEC, np.r_[on, slow], qrs, seed=100 * j + int(bpm), **morph)
                out.append((f"{shape}, {bpm:g} bpm, QRS {qrs} mV", shape, PE.on_path(x), qrs, bpm))
    return out


def noise_of(kind: str, n: int, seed: int) -> np.ndarray:
    """Noise of one kind, n samples, before scaling (tests/test_gap_search.py's)."""
    from munji_ai.data.preprocess import bandpass

    rng = np.random.default_rng(1000 + seed)
    if kind == "Gaussian":
        return rng.normal(0, 1, n)
    if kind == "muscle (20-40 Hz)":
        return bandpass(rng.normal(0, 1, n + 500), (20.0, 40.0))[250:250 + n]
    if kind == "baseline wander (0.4 Hz)":
        return np.sin(2 * np.pi * 0.4 * np.arange(n) / FS + seed)
    return bandpass(rng.normal(0, 1, n + 500), (1.0, 8.0))[250:250 + n]          # motion (1-8 Hz)


def scaled_to(base: np.ndarray, z: np.ndarray, ptp: float = NOISE_PTP_MV) -> np.ndarray:
    """z scaled so that base + z reads just under ptp mV peak to peak."""
    lo, hi = 0.0, 4.0 / max(float(np.ptp(z)), 1e-9)
    for _ in range(60):
        s = (lo + hi) / 2
        lo, hi = (s, hi) if np.ptp(base + s * z) < ptp else (lo, s)
    return lo * z


def noise_streams() -> list:
    """K: [(name, noise kind, the stream on the model path, QRS mV, pause s)]: SINUS_SEC at 70 bpm, a true pause, then
    AFTER_PAUSE_SEC at 70 bpm; inside the pause, between the engine's trims (config.GAP_TRIM_AFTER_SEC after the beat
    before, GAP_TRIM_BEFORE_SEC before the beat after), noise read at NOISE_PTP_MV."""
    out = []
    for kind in NOISES:
        for qrs in NOISE_QRS_MV:
            for gap in NOISE_GAP_SEC:
                for seed in NOISE_SEEDS:
                    before = sinus_times(0.5, SINUS_SEC)
                    nxt = before[-1] + gap
                    after = sinus_times(nxt, nxt + AFTER_PAUSE_SEC)
                    sec = after[-1] + 1.0
                    x = PE.on_path(beats_mv(sec, np.r_[before, after], qrs, seed=seed))
                    a = int(round((before[-1] + C.GAP_TRIM_AFTER_SEC) * FS))
                    b = int(round((nxt - C.GAP_TRIM_BEFORE_SEC) * FS))
                    x[a:b] += scaled_to(x[a:b], noise_of(kind, b - a, seed))
                    out.append((f"{kind}, QRS {qrs} mV, a true pause of {gap:g} s, seed {seed}", kind, x, qrs, gap))
    return out


def streamed_each(cases: list, with_none: bool) -> tuple:
    """({name: {p_wave, template, alerts: {version: [[t, kind]]}}}, errors): each stream with the template and P wave
    learnt from it (carry_fix_eval.learnt, as at patch-on), streamed by carry_fix_eval.streamed in each version; with
    with_none, also with no P wave (name + ', no P wave from patch-on')."""
    out, errors = {}, []
    for name, _, x, _, _ in cases:
        try:
            tpl, _, pw = CF.learnt(x)
            for label, p in ((name, pw),) + (((name + ", no P wave from patch-on", None),) if with_none else ()):
                row = {"p_wave": p is not None, "template": tpl is not None, "alerts": {}}
                for v in RUN:
                    set_version(v)
                    row["alerts"][v] = CF.streamed(x, p, tpl)["alerts"]
                out[label] = row
        except Exception as e:                                   # named, counted by bar A
            errors.append(f"{name}: {type(e).__name__}: {e}")
        finally:
            restore()
    return out, errors


def gap_synthetic() -> dict:
    """J's and K's streams, each version: {"slow": ..., "noise": ..., "errors": [...]} (streamed_each)."""
    slow, e1 = streamed_each(slow_streams(), True)
    noise, e2 = streamed_each(noise_streams(), False)
    return {"slow": slow, "noise": noise, "errors": e1 + e2}


def lost_in(rows: dict) -> list:
    """The streams where gap_p does not send a kind of alert now_p sends, by the time now_p first sends it: named."""
    lost = []
    for n, r in rows.items():
        first = {}
        for v in RUN:
            first[v] = {}
            for t, k in r["alerts"][v]:
                first[v].setdefault(k, t)
        lost += [f"{n}: {k} at {t:g} s" for k, t in first[BASE].items() if first[GAP].get(k, np.inf) > t]
    return lost


def synthetic_bar(rows: dict, letter: str, what: str, parts) -> tuple:
    """(lines, ok) of bar J or K: no stream where gap_p loses an alert now_p sends, and now_p alerting in one at least;
    reported by part (each a (label, test on a stream's name))."""
    lost = lost_in(rows)
    alerting = [n for n, r in rows.items() if r["alerts"][BASE]]
    ok = not lost and bool(alerting)
    if ok:
        word = "ok"
    elif lost:
        word = "LOST: " + "; ".join(lost[:10]) + (f" and {len(lost) - 10} more" if len(lost) > 10 else "")
    else:
        word = "FAILED: now_p alerts in none, so the streams are not what they should be"
    lines = [f"{letter}. {what}: {len(rows)} streams, now_p alerts in {len(alerting)}, a template learnt in "
             f"{sum(r['template'] for r in rows.values())}; every kind of alert now_p sends, gap_p sends too, no "
             f"later   {word}"]
    for label, test in parts:
        sub = {n: r for n, r in rows.items() if test(n)}
        if sub:
            lines.append(f"     (reported) {label}: {len(sub)} streams, now_p alerts in "
                         f"{sum(bool(r['alerts'][BASE]) for r in sub.values())}, gap_p loses in {len(lost_in(sub))}; "
                         f"alerts {count_kinds(sub, BASE)} -> {count_kinds(sub, GAP)}")
    return lines, ok


def count_kinds(rows: dict, v: str) -> dict:
    """How many streams send each kind of alert."""
    return dict(Counter(k for r in rows.values() for k in {k for _, k in r["alerts"][v]}))


def slow_bar(gsyn: dict) -> tuple:
    parts = [(shape, (lambda n, s=shape: n.startswith(s + ","))) for shape, _ in SHAPES]
    parts.append(("no P wave from patch-on", lambda n: n.endswith("no P wave from patch-on")))
    return synthetic_bar(gsyn["slow"], "J", "a true sinus bradycardia of 30 to 39 bpm (SHAPES; QRS 1.0, 0.4, 0.3 mV; "
                         "the P wave from patch-on and none)", parts)


def noise_bar(gsyn: dict) -> tuple:
    parts = [(kind, (lambda n, k=kind: n.startswith(k + ","))) for kind in NOISES]
    parts += [(f"QRS {q} mV", (lambda n, q=q: f", QRS {q} mV," in n)) for q in NOISE_QRS_MV]
    return synthetic_bar(gsyn["noise"], "K", f"a true pause, noise read at {NOISE_PTP_MV} mV inside (NOISES; QRS "
                         "1.0, 0.4, 0.3, 0.2 mV; 4.5 and 8 s)", parts)


# ------------------------------------------------------------------ bar I
def pause_bar(per: dict) -> tuple:
    """(lines, ok, judged) for bar I, gap_p against now_p, on the new patients' clean built pauses (carry_final_eval's
    built_of and missed); judged from MIN_PAUSE_ALERTED pause alerts of now_p on them. Reported: by how they were built,
    gap_p's misses on the pauses not clean and on EDB's and Fantasia's clean ones, its alerts where now_p sends none,
    and how much later its first alert on a clean one comes."""
    with versions():                                         # carry_recheck_eval.weaker over gap_p
        return _pause_bar(per)


def _pause_bar(per: dict) -> tuple:
    rows = CFIN.built_of(per, JUDGED_TAG)
    clean = [r for r in rows if r[2].get("clean")]
    alerted = [(n, p) for n, _, p in clean if p["versions"][BASE]["kind"]]
    pauses = sum(p["versions"][BASE]["kind"] == "pause" for _, p in alerted)
    lost = CFIN.missed(clean, GAP)
    judged = pauses >= MIN_PAUSE_ALERTED
    ok = judged and not lost
    names = ", ".join(f"{n} at {p['start'] / FS:.0f} s ({p['kind']} {p['gap_len_sec']:.1f} s: "
                      f"{p['versions'][BASE]['kind']} -> {p['versions'][GAP]['kind'] or 'none'})" for n, p in lost[:10])
    word = (f"MISSED OR WEAKER ({len(lost)}): {names}" + (f" and {len(lost) - 10} more" if len(lost) > 10 else "")
            if lost else "ok")
    if not judged:
        word += f"; not judged (now_p sends a pause alert on fewer than {MIN_PAUSE_ALERTED})"
    lines = [f"I. built true pauses, clean (every leftover under {CLEAN_MV} mV), of the new patients: {len(clean)} of "
             f"the {len(rows)} built in {len({n for n, _, _ in rows})} records; now_p alerts on {len(alerted)} "
             f"({pauses} as a pause, {len(alerted) - pauses} as an asystole); {GAP} on every one, as strong   {word}"]
    for kind, gap_sec in G.CASES:
        got = [(n, p) for n, p in alerted if p["kind"] == kind and p["gap_sec"] == gap_sec]
        lines.append(f"   (reported) built {kind} of {gap_sec:g} s: now_p alerts on {len(got)} clean ones, {GAP} "
                     f"misses or sends less on {sum(GAP in G.weaker(p['versions']) for _, p in got)}")
    dirty = [r for tag, _ in SOURCES for r in CFIN.built_of(per, tag) if not r[2].get("clean")]
    others = [r for tag, _ in SOURCES if tag != JUDGED_TAG for r in CFIN.built_of(per, tag) if r[2].get("clean")]
    gained = [p for _, _, p in clean if not p["versions"][BASE]["kind"] and p["versions"][GAP]["kind"]]
    late = [p["versions"][GAP]["t"] - p["versions"][BASE]["t"] for _, p in alerted
            if p["versions"][GAP]["t"] is not None]
    later = [d for d in late if d > 0]
    lines.append(f"   (reported) {GAP} misses or sends less than now_p on {len(CFIN.missed(dirty, GAP))} of the "
                 f"{CFIN.alerted_on(dirty)} pauses not clean now_p alerts on, and on {len(CFIN.missed(others, GAP))} "
                 f"of the {CFIN.alerted_on(others)} clean ones of EDB and Fantasia; it alerts on {len(gained)} clean "
                 f"pauses of the new patients now_p does not; its first alert on a clean one now_p alerts on: later in "
                 f"{len(later)}" + (f" (by up to {max(later):.1f} s)" if later else "")
                 + f", earlier in {sum(d < 0 for d in late)}, at the same time in {sum(d == 0 for d in late)}")
    return lines, ok, judged


# ------------------------------------------------------------------ reported
def search_tally(per: dict, prefix: str, where: str) -> dict:
    """The search's tallies of one source's jobs (prefix, as in per's keys) at one place (record, built, cinc)."""
    return merged(r.get("gap_search", {}).get(where, new_tally()) for k, r in per.items() if k.startswith(prefix))


def search_errors(per: dict) -> int:
    return sum(t.get("errors", 0) for r in per.values() for t in r.get("gap_search", {}).values())


def search_lines(per: dict) -> list:
    """(reported) what the search did, by source, and the time a rate window took in each version."""
    lines = [f"(reported) the search in {GAP}'s windows with a pause or a sustained or profound bradycardia finding "
             "(a window each 2.5 s, so one gap is counted in each window it is in): windows searched; its verdict on "
             "each finding; why it did not judge; the beats it found and kept"]
    everything = []
    for prefix, label, where in ([(tag + "/", lab, "record") for tag, lab in SOURCES]
                                 + [("cinc/", "CinC 2015", "cinc")]
                                 + [(tag + "/", lab + ", built pauses' stretches", "built") for tag, lab in SOURCES]):
        t = search_tally(per, prefix, where)
        everything.append(t)
        if not sum(t["windows"].values()):
            continue
        lines.append(f"  {label}: {t['searched']} of {t['windows'].get(GAP, 0)} windows; "
                     f"{dict(sorted(t['outcome'].items()))}; not judged: {dict(t['why']) or 'none'}"
                     + (f" (intervals: {dict(t['unsure'])})" if t["unsure"] else "") + f"; beats kept {t['added']}")
    total = merged(everything)
    ms = {v: 1000.0 * total["seconds"].get(v, 0.0) / total["windows"][v] if total["windows"].get(v) else float("nan")
          for v in RUN}
    lines.append(f"(reported) a rate window's analysis with the beat model check, on this machine, the workers at "
                 f"once: now_p {ms[BASE]:.1f} ms, gap_p {ms[GAP]:.1f} ms, a mean over {total['windows'].get(GAP, 0)} "
                 "windows")
    if total["error_text"]:
        lines.append(f"(reported) the search's errors, the first: {'; '.join(total['error_text'][:MAX_ERRORS_KEPT])}")
    return lines


def group_lines(per: dict) -> list:
    """(reported) false alerts with the beat model check by patch-on QRS group, now_p -> gap_p."""
    lines = [f"(reported) false alerts with the beat model check, by patch-on QRS (under {G.SMALL_QRS_MV} mV, at it or "
             "more, no template): records, now_p -> gap_p"]
    for tag, label in SOURCES:
        recs = PE.records_of(per, tag)
        if not recs:
            continue
        parts = []
        for grp in G.RCE.GROUPS:
            rs = [r for r in recs.values() if r.get("group") == grp]
            f = {v: sum(sum(r[v][CHECK]["false"].values()) for r in rs) for v in RUN}
            parts.append(f"{grp}: {len(rs)}, {f[BASE]} -> {f[GAP]}")
        lines.append(f"  {label}: " + "; ".join(parts))
    return lines


def reported(per: dict, syn: dict) -> list:
    """What is reported beside the bars (docstring)."""
    with versions():                                         # carry_recheck_eval's tallies over now_p and gap_p
        return _reported(per, syn)


def _reported(per: dict, syn: dict) -> list:
    lines = ["(reported) judge_local on the labelled absences: REAL, UNSURE, NOT"]
    for tag, label in SOURCES:
        p = G.pooled(per, tag)
        if p["records"]:
            v = p["verdicts"]
            lines.append(f"  {label}: {v.get(RC.REAL, 0)}, {v.get(RC.UNSURE, 0)}, {v.get(RC.NOT, 0)}")
    t = G.pause_tally(per)
    lines.append("(reported) built true pauses (kind, length s): built; judge_local's verdicts; the labels' alert; "
                 + "; ".join(f"{v}'s" for v in RUN))
    for key, c in t["by_case"].items():
        lines.append(f"  {key}: {c['built']}; {c['judge_local']}; {c['labels']}; " + "; ".join(str(c[v]) for v in RUN))
    lines.append(f"(reported) built pauses by patch-on QRS (under {G.SMALL_QRS_MV} mV, at it or more, no template): "
                 f"built, now_p alerts on, {GAP}'s weaker")
    for grp, c in t["by_group"].items():
        lines.append(f"  {grp}: {c['built']}, {c['alerted']}, {c[GAP]}")
    lines.append(f"(reported) pauses not built: {t['not_built'] or 'none'}; records with no window for one: "
                 f"{t['no_window']} of {t['records']}")
    lines += CFIN.clean_lines(per) + search_lines(per) + group_lines(per)
    lines.append("(reported) learnt at patch-on: QRS template, P wave")
    for tag, label in SOURCES + (("cinc", "CinC 2015"),):
        rs = PE.records_of(per, tag)
        if rs:
            lines.append(f"  {label}: {sum(bool(r.get('template')) for r in rs.values())} and "
                         f"{sum(bool(r['p_wave']['found']) for r in rs.values())} of {len(rs)}")
    lines.append(f"  synthetic streams: {sum(syn['template'].values())} and "
                 f"{sum(p['found'] for p in syn['p_wave'].values())} of {len(syn['template'])}")
    w = per.get(f"cinc/{G.WATCH}")
    if w:
        lines.append(f"(reported) {G.WATCH}, {'true' if w[BASE]['true'] else 'false'} {w[BASE]['kind']}, template "
                     f"{'learnt' if w.get('template') else 'none'}, QRS {PE.size_text(w.get('size_mv'))}: raised "
                     + ", ".join(f"{v} {w[v]['raised'][CHECK]}" for v in RUN))
    for key, r in sorted(per.items()):
        if key.startswith("icentia_seen/"):
            ab = [a for a in r["labelled"] if a["family"] == "absence"]
            n = Counter(a["verdict"] for a in ab)
            got = "; ".join(f"{v} {r[v][CHECK]['caught_real'].get('absence', 0)} and "
                            f"{r[v][CHECK]['caught_unsure'].get('absence', 0)}" for v in RUN)
            lines.append(f"(reported, looked at already) {key.split('/', 1)[1]}, QRS {PE.size_text(r['size_mv'])}: "
                         f"labelled absences REAL {n.get(RC.REAL, 0)}, UNSURE {n.get(RC.UNSURE, 0)}, NOT "
                         f"{n.get(RC.NOT, 0)}; REAL and UNSURE matched: {got}")
    return lines


# ------------------------------------------------------------------ the verdict
def verdict(per: dict, syn: dict, gsyn: dict, judged: bool) -> tuple:
    """(lines, passed, chosen): bars A to K, gap_p against now_p; passed {gap_p: True, False, or None when not
    judged}; chosen gap_p when it passes, else None."""
    with versions():                                         # carry_recheck_eval.step over gap_p
        return _verdict(per, syn, gsyn, judged)


def _verdict(per: dict, syn: dict, gsyn: dict, judged: bool) -> tuple:
    lines = reported(per, syn)
    errors = G.errors_of(per, syn) + search_errors(per) + len(gsyn["errors"])
    title = STEPS[0][1]
    sl, checks, missing, have_cinc = G.step(per, syn, GAP)
    il, iok, ijudged = pause_bar(per)
    jl, jok = slow_bar(gsyn)
    kl, kok = noise_bar(gsyn)
    checks += [iok, jok, kok, errors == 0]
    lines.append(f"{title}: {BASE} -> {GAP}")
    lines += ["  " + ln for ln in sl + il + jl + kl]
    lines.append(f"  A. errors (beat model, records, built pauses' stretches and leftovers, the search, J's and K's "
                 f"streams): {errors}" + (f" ({'; '.join(gsyn['errors'][:3])})" if gsyn["errors"] else ""))
    if not judged or missing or not have_cinc or not ijudged:
        why = ("a quick look" if not judged else "missing: " + ", ".join(missing) if missing
               else "no CinC true alarms" if not have_cinc
               else f"now_p sends a pause alert on fewer than {MIN_PAUSE_ALERTED} clean built pauses of the new "
                    "patients")
        lines.append(f"  -> not judged ({why})")
        lines.append("-> not judged: GAP_SEARCH stays off")
        return lines, {GAP: None}, None
    passed = bool(all(checks))
    lines.append("  -> " + ("PASS" if passed else "FAIL"))
    if passed:
        lines.append(f"-> {GAP} passes: it goes on once agreed ({WHAT})")
        return lines, {GAP: True}, GAP
    lines.append("-> it does not pass: GAP_SEARCH stays off")
    return lines, {GAP: False}, None


# ------------------------------------------------------------------ pictures
def draw(strips: list, out: Path) -> list:
    """carry_recheck_eval.draw, gap_p's beats in the colour it gives carry_g (it colours by name and knows no gap_p),
    named gap_p in the legend; carry_recheck_eval as it was after."""
    keep = G.MARKS, G.VERSIONS
    renamed = [dict(s, marks={(DRAWN_AS if k == GAP else k): v for k, v in s.get("marks", {}).items()})
               for s in strips if s]
    G.MARKS, G.VERSIONS = ("judge_local", BASE, DRAWN_AS), RUN
    try:
        return G.draw(renamed, out)
    finally:
        G.MARKS, G.VERSIONS = keep


# ------------------------------------------------------------------ running
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", type=Path, default=C.RAW_DIR)
    ap.add_argument("--extra", type=Path, default=BM.EXTRA, help="where the new Icentia11k patients are fetched")
    ap.add_argument("--cache-dir", type=Path, default=None, help="where the beat caches are (default: config)")
    ap.add_argument("--gate-ckpt", type=Path, default=Path("checkpoints/quality_gate.pt"))
    ap.add_argument("--beat-ckpt", type=Path, default=BC.BEAT_CKPT)
    ap.add_argument("--cinc", type=Path, default=D.CINC_DIR,
                    help="the folder CinC 2015's training.zip is unpacked in (its .hea files are found inside)")
    ap.add_argument("--icentia", type=int, default=None,
                    help=f"new Icentia11k patients (default {N_ICENTIA}; fewer is a quick look)")
    ap.add_argument("--edb", type=int, default=-1, help="EDB records (-1: every train and val one)")
    ap.add_argument("--fantasia", type=int, default=-1, help="Fantasia records (-1: every train and val one)")
    ap.add_argument("--download-only", action="store_true", help="fetch the new Icentia11k patients and stop")
    ap.add_argument("--workers", type=int, default=max(1, min(4, (os.cpu_count() or 2) - 1)))
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args(argv)

    n_ic = N_ICENTIA if a.icentia is None else a.icentia
    seen, cache_files = BM.cached_patients(a.cache_dir)
    t0 = time.time()
    try:
        sel = select_new(a.extra, n_ic, a.raw, seen)
    except FileNotFoundError as e:
        print(f"no {e}: the selections of the nine earlier runs say which patients are not new. Run their "
              "--download-only first (beat_check_more, memory_trust_eval, memory_carry_eval, p_wave_eval, "
              "carry_fix_eval, template_guard_eval, real_check_eval, carry_recheck_eval, carry_final_eval).")
        return 1
    except BM.Transient as e:
        print(f"PhysioNet could not be reached ({e}). What was fetched is kept; run the same command again.")
        return 1
    size = sum(f.stat().st_size for p in sel["accepted"]
               for f in (a.extra / "icentia11k" / BM.rel(p)).parent.glob(f"{p}_s00.*"))
    print(f"  new Icentia11k patients: {len(sel['accepted'])} of {n_ic} ({size / 1e6:.0f} MB in {a.extra}), after "
          f"the {sel['left_out']} the nine earlier runs took or skipped; by split {sel['split']}; skipped "
          f"{dict(Counter(sel['skipped'].values()))}", flush=True)
    if len(sel["accepted"]) < n_ic:
        print("not enough new patients")
        return 1
    if a.download_only:
        return 0
    for p, what in ((a.gate_ckpt, "quality gate"), (a.beat_ckpt, "beat model")):
        if not p.exists():
            print(f"no {what} at {p}")
            return 1
    src = {}
    for ds, lim in (("edb", a.edb), ("fantasia", a.fantasia)):
        try:
            names, left = BM.records(ds, a.raw, seen)
        except FileNotFoundError:
            print(f"no {ds} under {a.raw}. Once:\n  python -m munji_ai.data.download {ds}")
            return 1
        src[ds] = names[:lim] if lim >= 0 else names
        print(f"  {ds}: {len(src[ds])} records (left out: {left or 'none'})", flush=True)
    cinc = D.cinc_records(a.cinc)
    if not cinc:
        print(f"no CinC 2015 records in {a.cinc}. Once:\n  mkdir -p {a.cinc} && curl -L -o "
              f"{a.cinc / 'training.zip'} {D.CINC_URL}\n  unzip -q {a.cinc / 'training.zip'} -d {a.cinc}")
        return 1
    seen_recs = [p for p in G.SEEN if (a.extra / "icentia11k" / BM.rel(p)).parent.exists()]
    if a.workers > 1:
        os.environ.setdefault("OMP_NUM_THREADS", "1")
    judged = a.icentia is None and a.edb == -1 and a.fantasia == -1
    print(f"  CinC 2015 {len(cinc)}; looked at already, reported: {seen_recs or 'none on disk'}; {a.workers} workers",
          flush=True)

    with versions():
        syn = TG.synthetic(BC.segmenter(a.beat_ckpt))
        gsyn = gap_synthetic()
    print(f"  synthetic: J {len(gsyn['slow'])} and K {len(gsyn['noise'])} streams, {time.time() - t0:.0f} s",
          flush=True)
    per, notes = {}, []
    run_jobs("cinc_job", [(str(p), a.gate_ckpt, a.beat_ckpt) for p in cinc], a.workers, per, notes, t0)
    jobs = ([("icentia_new", "icentia11k", f"{p}_s00", a.extra, a.gate_ckpt, a.beat_ckpt, i, True)
             for i, p in enumerate(sel["accepted"])]
            + [("edb", "edb", n, a.raw, a.gate_ckpt, a.beat_ckpt, i, True) for i, n in enumerate(src["edb"])]
            + [("fantasia", "fantasia", n, a.raw, a.gate_ckpt, a.beat_ckpt, i, True)
               for i, n in enumerate(src["fantasia"])]
            + [("icentia_seen", "icentia11k", f"{p}_s00", a.extra, a.gate_ckpt, a.beat_ckpt, 0, False)
               for p in seen_recs])
    run_jobs("record_job", jobs, a.workers, per, notes, t0)
    lines, passed, chosen = verdict(per, syn, gsyn, judged)
    with versions():
        pooled = {tag: G.pooled(per, tag) for tag, _ in SOURCES}
        tally = G.pause_tally(per)
        cinc_pooled = TG.pooled_cinc(per)
    print("\nTHE SECOND SEARCH FOR MISSED BEATS: REAL PAUSES BY THE LOCAL CHECK, TRUE PAUSES BUILT CLEAN INTO THE "
          "PATIENTS' OWN RECORDINGS, AND TRUE SLOW RHYTHMS AND PAUSES BUILT\n" + "\n".join(lines))
    if notes:
        print("  records not run: " + "; ".join(notes))
    a.out.mkdir(parents=True, exist_ok=True)
    path = a.out / OUT_FILE
    keep = {k: {kk: vv for kk, vv in r.items() if kk != "strips"} for k, r in per.items()}
    result = {"lines": lines, "passed": passed, "chosen": chosen, "judged": judged, "beat_ckpt": str(a.beat_ckpt),
              "beat_caches_here": cache_files, "icentia_new": sel["accepted"], "icentia_split": sel["split"],
              "icentia_skipped": sel["skipped"], "edb": src["edb"], "fantasia": src["fantasia"], "seen": seen_recs,
              "pooled": pooled, "pauses": tally, "clean": CFIN.clean_tally(per), "cinc": cinc_pooled,
              "synthetic": syn, "gap_synthetic": gsyn, "records": keep, "notes": notes, "pictures": []}
    path.write_text(json.dumps(result, indent=1, default=float))           # kept even if the drawing fails
    result["pictures"] = draw(G.ordered_strips(per), a.out / PIC_DIR)
    path.write_text(json.dumps(result, indent=1, default=float))
    print(f"\n{time.time() - t0:.0f} s; results in {path}; pictures: {', '.join(result['pictures']) or 'none'}",
          flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
