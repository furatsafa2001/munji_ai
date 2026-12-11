"""The size memory that goes on from one window to the next (qrs_detect.MEMORY_CARRY): fewer false alerts on new
patients, with no real alert lost and the standstill still caught?

    caffeinate -i python experiments/memory_carry_eval.py --download-only      # fetch the new patients
    caffeinate -i python experiments/memory_carry_eval.py                      # the run, judged
    python experiments/memory_carry_eval.py --icentia 5 --edb 2 --fantasia 2   # a quick look, not judged

Why. missed_beats_why.py (5 Dec 2026) found the size rule behind 59% of the labelled beats missed under the false
brady and pause alerts the beat model check leaves; at 73% of those turn-downs the memory held one or two beats,
and at 87% what it held was over twice the size of the labelled beats around it when it went in. The memory starts
empty in every 40 s window, so whatever comes first in a window goes in unchecked. Every published detector and
monitor we read learns once and then goes on (Pan and Tompkins 1985; Hamilton and Tompkins 1986; Philips' ST/AR
arrhythmia note, which relearns only at set events). The
change (qrs_detect.MEMORY_CARRY): each window starts from the memory as it stood where the window starts, handed on
by the window before; a remembered beat leaves it one window (40 s) after its R. The levels still learn in each
window. MEMORY_TRUST, which let the memory judge nothing until it held 3 beats, failed its bars (CinC b187l lost)
and stays off; here the size rule is never off.

The versions, as the app runs them: the gate as deployed, leads on, the beat model check (beat_check_eval's
candidate beat_check, which the decision layer runs). now: MEMORY_CARRY off; carry: on, the memory handed on from
window to window at the app's stride, and across a window that is not analysed (missing samples), aged by it.
Nothing else changes: the beat model's beats, the gate and the windows are the same for both.

The data (fixed before running), no test split:
    Icentia11k, new patients: the next N_ICENTIA in beat_check_more.py's order (val patients from p02000, in its
        fixed hash order) after every patient beat_check_more.py or memory_trust_eval.py accepted or skipped, segment
        s00 each, skipped as they skip; fetched into data/beat_check_extra, kept in its own selection file. Without
        both selection files there is no knowing which patients are new: refused.
    EDB and Fantasia: every train and val record, as beat_check_more.py.
    CinC 2015: the training alarms experts labelled, as beat_check_eval.py. carry hands its memory on from the start
        of the 300 s before the alarm, as the patch would have; both versions are judged on the same windows.
    Synthetic: beat_check_eval's cases; and streams at the app's stride (streams()), with an event (ventricular
        standstill with P waves of 0.20, 0.25 or 0.30 mV; beats of 1.0 and 0.4 mV in turn, then a standstill;
        complete heart block, QRS at 35 bpm and P waves of 0.20, 0.25 or 0.30 mV at 75 bpm) and without one (an
        artifact or an odd large beat first, or later in the strip; the QRS shrinking to 0.4 or 0.3 mV and staying;
        one large beat, then small beats).

Pass (fixed before running), all must hold, carry against now:
    A. the beat model and every record ran without an error (a record that cannot be read is named and left out);
    B. CinC 2015, each alarm type: true alarms raised not fewer; false alarms raised not more;
    C. synthetic: every right-family finding now gives in beat_check_eval's cases, carry gives too; in each stream
       with an event, every kind of alert now sends, carry sends too, no later; in each stream without one, carry
       sends no more alerts than now;
    D. no real alert lost: in no record of the new Icentia11k patients, EDB or Fantasia, for brady or for absence,
       does carry match fewer real labelled alerts (real as size05_real_eval.is_real, unchanged). An absence alert
       matches only on the same gap: its quiet gap overlaps the labelled one (memory_trust_eval's lesson: 3 of the 6
       alerts it lost were a false alert of now's near the real one, lost_alerts_why.py);
    E. heart rate within EC13 (a window's rate within 10% or 5 bpm of the labelled one), each source: not lower by
       more than 0.5 percentage points (patient_size_eval.HR_MARGIN);
    F. new Icentia11k patients: fewer false alerts per 24 h, and the 95% interval of the cut (patients resampled
       BOOT_N times, beat_check_more's seed) above zero, so the cut is not one or two patients;
    G. EDB and Fantasia, each: false alerts per 24 h not higher by more than 0.1 (patient_size_eval.FALSE_MARGIN).
    Reported, not judged: every labelled alert matched, real or not; D matched by time alone, as
    memory_trust_eval.py did; brady and absence apart; ours alone (no check); how many patients carry the cut; the
    records whose patch-on QRS is under 0.5 mV; CinC b187l; each stream's alerts, windows by finding and rate.
    PASS: MEMORY_CARRY goes on in the app (qrs_detect, docs/rules_engine.md, the Dart port). FAIL: it stays off.

Fetches into data/beat_check_extra (--extra); writes checkpoints/memory_carry/memory_carry_eval.json (--out).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import beat_check_eval as BC  # noqa: E402
import beat_check_more as BM  # noqa: E402
import detector_compare as D  # noqa: E402
import memory_trust_eval as MT  # noqa: E402
import patient_size_eval as PS  # noqa: E402
import size05_real_eval as S5  # noqa: E402

from munji_ai import config as C  # noqa: E402

FS = C.TARGET_FS
OURS, CHECK = BC.OURS, BC.CHECK
VERSIONS = ("now", "carry")
FAMILIES = ("brady", "absence")
SOURCES = BM.SOURCES
N_ICENTIA = 300
SELECTION_FILE = "selection_memory_carry.json"
OUT = Path("checkpoints/memory_carry")
OUT_FILE = "memory_carry_eval.json"
WATCH = "b187l"                                 # the CinC alarm MEMORY_TRUST lost (lost_alerts_why.py)
SMALL_QRS_MV = C.QRS_MUST_COUNT_MV              # reported apart: a patch-on QRS under EC13's must-count size


def set_version(v: str) -> None:
    from munji_ai.rules import qrs_detect as Q

    Q.MEMORY_CARRY = v == "carry"


# ------------------------------------------------------------------ the new Icentia11k patients
def select_new(extra: Path, n: int, raw: Path, seen: set, log=print, fetcher=None) -> dict:
    """The next n patients of beat_check_more.py's order after every one beat_check_more.py or memory_trust_eval.py
    accepted or skipped, on disk (fetched if need be) with their beats annotated; kept in
    extra/icentia11k/SELECTION_FILE, so a second run takes the same ones. Without both selection files:
    FileNotFoundError."""
    fetcher = fetcher or BM.fetch
    before = set()
    for name in (BM.SELECTION_FILE, MT.SELECTION_FILE):
        theirs = Path(extra) / "icentia11k" / name
        if not theirs.exists():
            raise FileNotFoundError(theirs)
        used = json.loads(theirs.read_text())
        before |= set(used.get("accepted", [])) | set(used.get("skipped", {}))
    path = Path(extra) / "icentia11k" / SELECTION_FILE
    old = json.loads(path.read_text()) if path.exists() else {}
    accepted, skipped = list(old.get("accepted", [])), dict(old.get("skipped", {}))
    local = Path(raw) / "icentia11k"
    todo = [p for p in BM.candidates() if p not in before and p not in skipped and p not in accepted]
    i = 0

    def save():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"order_seed": BM.ORDER_SEED, "after": [BM.SELECTION_FILE, MT.SELECTION_FILE],
                                    "left_out": len(before), "accepted": accepted, "skipped": skipped}, indent=1))

    try:
        while len(accepted) < n and i < len(todo):
            batch = []
            while len(batch) < BM.FETCH_BATCH and i < len(todo):
                p = todo[i]
                i += 1
                if (local / BM.rel(p)).parent.exists():
                    skipped[p] = "already under data/raw"
                elif f"icentia11k:{p}" in seen:
                    skipped[p] = "in a beat cache"
                else:
                    batch.append(p)
            if not batch:
                continue
            with ThreadPoolExecutor(max_workers=len(batch)) as ex:
                why = list(ex.map(lambda p: fetcher(p, extra), batch))
            for p, w in zip(batch, why):
                if len(accepted) >= n:
                    break
                if w:
                    skipped[p] = w
                else:
                    accepted.append(p)
            log(f"  new patients {len(accepted)}/{n}, skipped {len(skipped)}")
    finally:
        save()
    return {"accepted": accepted[:n], "skipped": skipped, "left_out": len(before)}


# ------------------------------------------------------------------ one version on one record
def reports(x: np.ndarray, bm, whole: bool, carry, step: int) -> tuple:
    """(each candidate's report on one window, as beat_check_eval.reports; the memory for the window starting step
    samples later). carry: the memory the window before handed on; None under now."""
    from munji_ai.eval.eval_rules_holter import reference_report
    from munji_ai.rules import rate_engine as R

    rep = R.analyse(np.asarray(x, float), FS, carry=carry, carry_at=step)
    if not whole:
        return {c: rep for c in BC.CANDS}, rep.carry
    bm_rep = reference_report(np.asarray(bm, np.int64), 0, len(x))
    return ({OURS: rep, CHECK: BC.checked(rep, bm_rep, False), BC.CHECK_ASYS: BC.checked(rep, bm_rep, True)},
            rep.carry)


def labelled_gap(beats: np.ndarray, s: int, e: int) -> tuple:
    """The longest gap between the labelled beats of the window [s, e), its edges included, as the reference report
    measures it: (beat before, beat after) in samples of the record."""
    b = beats[(beats >= s) & (beats < e)]
    edges = np.concatenate([[s], b, [e - 1]])
    i = int(np.argmax(np.diff(edges)))
    return int(edges[i]), int(edges[i + 1])


def caught(t: float, fam: str, gap, eng: list) -> bool:
    """A labelled alert caught: an engine alert of its family within MATCH_SEC of it; for absence, one whose quiet
    gap overlaps the labelled gap (bar D)."""
    from munji_ai.eval.eval_rules_holter import MATCH_SEC

    for t2, f2, g2 in eng:
        if f2 != fam or abs(t - t2) > MATCH_SEC:
            continue
        if fam != "absence" or (gap and g2 and g2[0] < gap[1] and gap[0] < g2[1]):
            return True
    return False


def version_run(sig, beats, skip, p5, bm, covered) -> dict:
    """memory_trust_eval.version_run, the memory handed on from window to window under carry; every alert keeps the
    quiet gap of its window's report (labelled: the reference's), in samples of the record."""
    from munji_ai.decision.decision_layer import DecisionLayer
    from munji_ai.eval.eval_rules_holter import FAMILY_OF, reference_report
    from munji_ai.rules import qrs_detect as Q
    from munji_ai.rules import rate_engine as R

    import gate_rule_eval as G

    win, step = int(C.RULES_WINDOW_SEC * FS), int(C.RULES_STRIDE_SEC * FS)
    cum = np.concatenate([[0], np.cumsum(skip)])
    cov = np.concatenate([[0], np.cumsum(~np.asarray(covered, bool))])
    bm = np.sort(np.asarray(bm, np.int64))
    dl_ref, dls = DecisionLayer(), {c: DecisionLayer() for c in (OURS, CHECK)}
    eng, ref = {c: [] for c in (OURS, CHECK)}, []
    used = hr_ok = hr_n = 0
    carry = [] if Q.MEMORY_CARRY else None
    for s in range(0, len(sig) - win + 1, step):
        t = (s + win) / FS
        if cum[s + win] - cum[s]:
            for dl in (dl_ref, *dls.values()):
                dl.on_rate(t, R.RateReport(), usable=True, lead_off=False, complete=False)
            if carry is not None:
                carry = Q.carry_on(carry, step, FS)
            continue
        used += 1
        ok = G.usable(p5, s, win)["mean"] if p5 is not None else True
        r = reference_report(beats, s, s + win)
        gap = labelled_gap(beats, s, s + win)
        ref += [(t, FAMILY_OF[a.kind], gap) for a in dl_ref.on_rate(t, r, usable=True, lead_off=False)
                if a.severity != "info"]
        whole = cov[s + win] - cov[s] == 0
        inside = bm[np.searchsorted(bm, s):np.searchsorted(bm, s + win)] - s
        reps, carry = reports(sig[s:s + win], inside, whole, carry, step)
        e = reps[OURS]
        if np.isfinite(e.bpm) and np.isfinite(r.bpm):
            hr_n += 1
            hr_ok += int(abs(e.bpm - r.bpm) <= max(0.10 * r.bpm, 5.0))
        for c in (OURS, CHECK):
            g = (s + reps[c].gap_at[0], s + reps[c].gap_at[1]) if reps[c].gap_at else None
            eng[c] += [(t, FAMILY_OF[a.kind], g) for a in dls[c].on_rate(t, reps[c], usable=ok, lead_off=False)
                       if a.severity != "info"]
    return {"ref": ref, "eng": eng, "used": used, "hr_ok": hr_ok, "hr_n": hr_n}


def record_job(args: tuple) -> tuple:
    """One record, both versions: false alerts, labelled and real labelled alerts matched (on the same gap, and by
    time alone), by family, and the EC13 count."""
    tag, ds, name, raw, gate_ckpt, beat_ckpt = args
    try:
        from munji_ai.data import template_pairs as TP
        from munji_ai.eval import eval_rules_holter as H

        sig, beats, skip = BC.W.load(name, raw, ds)
        valid = ~H.missing_mask(ds, name, raw, len(sig))
        _, wide = TP.templates_from_signal(sig, FS, (), TP.TEMPLATE_SEARCH_SEC)
        size = TP.patient_qrs_mv(wide, FS)
        p5 = BC.RG.gate_blocks(gate_ckpt, sig)
        bm, covered, errors = BC.beat_model_beats(sig, p5, valid, BC.segmenter(beat_ckpt))
        runs = {}
        for v in VERSIONS:
            set_version(v)
            runs[v] = version_run(sig, beats, skip, p5, bm, covered)
        win = int(C.RULES_WINDOW_SEC * FS)
        labelled = []
        for t, fam, gap in runs["now"]["ref"]:
            e = int(round(t * FS))
            s = max(0, e - win)
            real, why = S5.is_real(fam, sig[s:e], beats[(beats >= s) & (beats < e)] - s, size)
            labelled.append({"t": t, "family": fam, "real": bool(real), "why": why, "gap": list(gap)})
        ref = runs["now"]["ref"]
        out = {"hours": runs["now"]["used"] * C.RULES_STRIDE_SEC / 3600.0, "size_mv": size, "errors": errors,
               "labelled": labelled, "same_ref": runs["carry"]["ref"] == ref}
        for v, rr in runs.items():
            out[v] = {"hr_ok": rr["hr_ok"], "hr_n": rr["hr_n"]}
            for c in (OURS, CHECK):
                eng = rr["eng"][c]
                hit = [caught(a["t"], a["family"], a["gap"], eng) for a in labelled]
                by_time = [BC.W.matched(a["t"], a["family"], eng) for a in labelled]
                out[v][c] = {"false": dict(Counter(f for t, f, _ in eng if not BC.W.matched(t, f, ref))),
                             "caught": dict(Counter(a["family"] for a, h in zip(labelled, hit) if h)),
                             "caught_real": dict(Counter(a["family"] for a, h in zip(labelled, hit)
                                                         if h and a["real"])),
                             "caught_real_time": dict(Counter(a["family"] for a, h in zip(labelled, by_time)
                                                              if h and a["real"])),
                             "eng": len(eng)}
        return tag, name, out, ""
    except Exception as e:                                       # report, do not stop the run
        return tag, name, None, f"{type(e).__name__}: {e}"
    finally:
        set_version("now")


def cinc_job(args: tuple) -> tuple:
    """One CinC 2015 record, both versions: whether the alarm's finding is raised before it (beat_check_eval.cinc_job's
    signal, windows and beat model); carry hands its memory on from the start of the record, judged from the same
    window as now."""
    path, gate_ckpt, beat_ckpt = args
    path = Path(path)
    try:
        import wfdb

        from munji_ai.data.preprocess import model_path
        from munji_ai.eval import eval_rules_challenge2015 as E
        from munji_ai.rules import qrs_detect as Q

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
        p5 = BC.RG.gate_blocks(gate_ckpt, x)
        bm, covered, errors = BC.beat_model_beats(x, p5, valid, BC.segmenter(beat_ckpt))
        win, step = int(C.RULES_WINDOW_SEC * FS), int(C.RULES_STRIDE_SEC * FS)
        lo = int((D.CINC_BEFORE_SEC - E.LOOKBACK_SEC) * FS)
        out = {}
        for v in VERSIONS:
            set_version(v)
            carry = [] if v == "carry" else None
            raised, n, whole_n = {c: False for c in BC.CANDS}, 0, 0
            for s in range(lo % step if carry is not None else lo, len(x) - win + 1, step):
                if s < lo and not valid[s:s + win].all():            # a gap before the alarm: not analysed, aged
                    carry = Q.carry_on(carry, step, FS)
                    continue
                whole = bool(covered[s:s + win].all())
                reps, carry = reports(x[s:s + win], bm[(bm >= s) & (bm < s + win)] - s, whole, carry, step)
                if s < lo:
                    continue
                n, whole_n = n + 1, whole_n + whole
                for c in BC.CANDS:
                    raised[c] |= bool(reps[c].kinds() & E.ALARMS[kind])
            out[v] = {"kind": kind, "true": bool(label), "lead": rec.sig_name[ch], "raised": raised, "windows": n,
                      "whole": whole_n, "errors": errors}
        return "cinc", path.stem, out, ""
    except Exception as e:                                       # report, do not stop the run
        return "cinc", path.stem, None, f"{type(e).__name__}: {e}"
    finally:
        set_version("now")


def run_jobs(fn_name: str, jobs: list, workers: int, per: dict, notes: list, t0: float) -> None:
    import memory_carry_eval as M                            # by module name, so spawned workers find it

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


# ------------------------------------------------------------------ synthetic
def ecg_at(sec: float, times, amps, seed: int = 0, noise: float = 0.01) -> np.ndarray:
    """Narrow beats in mV at the given times, with an S wave and a T wave, over noise (tests/test_qrs_trace.py's
    beat)."""
    n = int(round(sec * FS))
    x = np.random.default_rng(seed).normal(0, noise, n)
    k = np.arange(-int(0.2 * FS), int(0.6 * FS))
    for t, a in zip(times, amps):
        i = int(round(t * FS)) + k
        m = (i >= 0) & (i < n)
        d = k[m] / FS
        x[i[m]] += a * (np.exp(-0.5 * (d / 0.012) ** 2) - 0.25 * np.exp(-0.5 * ((d - 0.03) / 0.012) ** 2)
                        + 0.25 * np.exp(-0.5 * ((d - 0.28) / 0.06) ** 2))
    return x


def p_at(sec: float, times, p_mv: float) -> np.ndarray:
    """P waves only, 40 ms wide, 160 ms before each time (patient_size_eval.p_waves_only's wave)."""
    n = int(round(sec * FS))
    k = np.arange(n)
    x = np.zeros(n)
    for t in times:
        x += p_mv * np.exp(-0.5 * ((k - int(round(t * FS)) + 0.16 * FS) / (0.02 * FS)) ** 2)
    return x


def burst(x: np.ndarray, at: float, mv: float, sec: float = 0.6) -> np.ndarray:
    """A 3 Hz artifact of mv added at `at` seconds (tests/test_memory_trust.py's)."""
    k, w = int(at * FS), int(sec * FS)
    x = x.copy()
    x[k:k + w] += mv * np.sin(2 * np.pi * 3 * np.arange(len(x[k:k + w])) / FS)
    return x


def streams() -> list:
    """(name, signal on the model path in mV, whether it holds a real event), each streamed at the app's stride."""
    from munji_ai.data.preprocess import bandpass

    def on_path(x):
        return bandpass(x, C.MODEL_BAND)

    out = [(f"standstill, P waves {p:.2f} mV", MT.standstill(p), True) for p in PS.P_WAVE_MV]
    t = np.arange(0.4, 60.0, 0.8)
    x = ecg_at(120.0, t, np.where(np.arange(len(t)) % 2 == 0, 1.0, 0.4), seed=1)
    k = int(60.3 * FS)
    x[k:] = (np.random.default_rng(5).normal(0, 0.01, len(x)) + p_at(120.0, np.arange(60.4, 119.6, 0.8), 0.25))[k:]
    out.append(("1.0 and 0.4 mV beats in turn, then a standstill", on_path(x), True))
    for p in PS.P_WAVE_MV:
        q = np.arange(0.6, 179.4, 60.0 / 35.0)
        x = ecg_at(180.0, q, np.full(len(q), 1.0), seed=2) + p_at(180.0, np.arange(0.5, 179.6, 0.8), p)
        out.append((f"complete heart block, QRS at 35 bpm, P waves {p:.2f} mV at 75 bpm", on_path(x), True))
    t = np.arange(0.5, 120.0, 60.0 / 70.0)
    small = ecg_at(120.0, t, np.full(len(t), 0.35), seed=3)
    out.append(("an artifact first, then 0.35 mV beats", on_path(burst(small, 0.2, 2.0)), False))
    for at in (50.0, 51.0):
        out.append((f"a 2 mV artifact at {at:.0f} s among 0.35 mV beats", on_path(burst(small, at, 2.0)), False))
    for at in (0.5, 50.05, 51.3):
        t2 = np.sort(np.r_[t[np.abs(t - at) > 0.4], at])
        x = ecg_at(120.0, t2, np.where(np.isclose(t2, at), 2.5, 0.35), seed=4)
        out.append((f"an odd 2.5 mV beat at {at:g} s among 0.35 mV beats", on_path(x), False))
    t = np.arange(0.5, 180.0, 60.0 / 70.0)
    x = burst(ecg_at(180.0, t, np.full(len(t), 1.0), seed=5), 60.0, 3.0, 1.0)
    out.append(("a 3 mV artifact at 60 s among 1 mV beats", on_path(x), False))
    t = np.arange(0.5, 660.0, 60.0 / 70.0)
    for to in (0.4, 0.3):
        x = ecg_at(660.0, t, np.where(t < 60.0, 1.0, to), seed=6)
        out.append((f"the QRS shrinks from 1.0 to {to} mV at 60 s and stays", on_path(x), False))
    t = np.arange(0.5, 119.6, 0.8)
    out.append(("one 1.5 mV beat, then 0.35 mV beats", on_path(ecg_at(120.0, t, np.where(np.arange(len(t)) == 0,
                                                                                         1.5, 0.35), seed=7)), False))
    return out


def streamed(x: np.ndarray) -> dict:
    """Every alert the decision layer sends at the app's stride (leads on, the signal usable), [t, kind]; the windows
    by finding; their median rate."""
    from munji_ai.decision.decision_layer import DecisionLayer
    from munji_ai.rules import rate_engine as R

    dl, alerts, kinds, bpm = DecisionLayer(), [], Counter(), []
    for t, rep in R.sliding_reports(x):
        kinds.update(rep.kinds())
        if np.isfinite(rep.bpm):
            bpm.append(rep.bpm)
        alerts += [[t, a.kind] for a in dl.on_rate(t, rep, usable=True, lead_off=False) if a.severity != "info"]
    return {"alerts": alerts, "windows": dict(kinds), "bpm": float(np.median(bpm)) if bpm else float("nan")}


def synthetic(model) -> dict:
    cases = streams()
    out = {"cases": {}, "streams": {}, "event": {n: e for n, _, e in cases}}
    try:
        for v in VERSIONS:
            set_version(v)
            out["cases"][v] = BC.synthetic(model)
            out["streams"][v] = {n: streamed(x) for n, x, _ in cases}
    finally:
        set_version("now")
    return out


def lost_synthetic(syn: dict) -> list:
    """Bar C's failures, named."""
    a, b = syn["cases"]["now"], syn["cases"]["carry"]
    lost = [n for n, r in a.items() if not set(r[CHECK]) <= set(b.get(n, {}).get(CHECK, []))]
    for n, event in syn["event"].items():
        an, bn = syn["streams"]["now"][n]["alerts"], syn["streams"]["carry"][n]["alerts"]
        if event:
            first_now, first_carry = {}, {}
            for t, k in an:
                first_now.setdefault(k, t)
            for t, k in bn:
                first_carry.setdefault(k, t)
            lost += [f"{n}: {k} at {t} s" for k, t in first_now.items() if first_carry.get(k, np.inf) > t]
        elif len(bn) > len(an):
            lost.append(f"{n}: {len(an)} -> {len(bn)} alerts")
    return lost


# ------------------------------------------------------------------ pooled
def size_text(mv) -> str:
    return "unknown" if mv is None or not np.isfinite(mv) else f"{mv:.2f} mV"


def pooled(per: dict, tag: str) -> dict:
    recs = {k.split("/", 1)[1]: r for k, r in per.items() if k.startswith(tag + "/")}
    hours = sum(r["hours"] for r in recs.values())
    out = {"records": len(recs), "hours": hours, "errors": sum(len(r["errors"]) for r in recs.values()),
           "labelled": dict(Counter(a["family"] for r in recs.values() for a in r["labelled"])),
           "real": dict(Counter(a["family"] for r in recs.values() for a in r["labelled"] if a["real"])),
           "same_ref": all(r["same_ref"] for r in recs.values())}
    for v in VERSIONS:
        o = {}
        for c in (OURS, CHECK):
            fam = sum((Counter(r[v][c]["false"]) for r in recs.values()), Counter())
            o[c] = {"false": sum(fam.values()), "false_24h": 24.0 * sum(fam.values()) / hours if hours else np.nan,
                    "by_family": dict(fam)}
            for key in ("caught", "caught_real", "caught_real_time"):
                o[c][key] = dict(sum((Counter(r[v][c][key]) for r in recs.values()), Counter()))
        n = sum(r[v]["hr_n"] for r in recs.values())
        o["hr"] = sum(r[v]["hr_ok"] for r in recs.values()) / n if n else np.nan
        out[v] = o

    def lost(key):
        return sorted(f"{n} ({f}, QRS {size_text(r['size_mv'])})" for n, r in recs.items() for f in FAMILIES
                      if r["carry"][CHECK][key].get(f, 0) < r["now"][CHECK][key].get(f, 0))

    out["lost_real"] = lost("caught_real")
    out["lost_real_time"] = lost("caught_real_time")
    out["lost_any"] = lost("caught")
    small = [r for r in recs.values() if r["size_mv"] is not None and np.isfinite(r["size_mv"])
             and r["size_mv"] < SMALL_QRS_MV]
    out["small"] = {"records": len(small), "real": sum(a["real"] for r in small for a in r["labelled"]),
                    "false_now": sum(sum(r["now"][CHECK]["false"].values()) for r in small),
                    "false_carry": sum(sum(r["carry"][CHECK]["false"].values()) for r in small)}
    out["rows"] = [(r["hours"], sum(r["now"][CHECK]["false"].values()), sum(r["carry"][CHECK]["false"].values()))
                   for r in recs.values()]
    return out


def pooled_cinc(per: dict) -> dict:
    return {v: BC.pooled_cinc({k: r[v] for k, r in per.items() if k.startswith("cinc/")}) for v in VERSIONS}


# ------------------------------------------------------------------ the verdict
def verdict(per: dict, syn: dict, judged: bool) -> tuple:
    """(lines, passed): the bars fixed before running; passed is None when not judged."""
    lines, checks = [], []
    cinc = pooled_cinc(per)
    a, b = cinc["now"], cinc["carry"]
    lines.append(f"B. CinC 2015, alarms experts labelled ({a['records']} records), raised with the beat model "
                 "check: now -> carry")
    have_cinc = False
    for kind in D.CINC_KINDS:
        ka, kb = a[kind], b[kind]
        if not (ka["true"] or ka["false"]):
            continue
        have_cinc = have_cinc or ka["true"] > 0
        ok = kb[CHECK]["on_true"] >= ka[CHECK]["on_true"] and kb[CHECK]["on_false"] <= ka[CHECK]["on_false"]
        checks.append(ok)
        lines.append(f"  {kind:<12s} true {ka[CHECK]['on_true']} -> {kb[CHECK]['on_true']} of {ka['true']}   false "
                     f"{ka[CHECK]['on_false']} -> {kb[CHECK]['on_false']} of {ka['false']}   "
                     + ("ok" if ok else "WORSE"))
    if not have_cinc:
        lines.append("  no CinC 2015 true alarms: safety not checked")
    w = per.get(f"cinc/{WATCH}")
    if w:
        lines.append(f"  (reported) {WATCH}, {'true' if w['now']['true'] else 'false'} {w['now']['kind']}: raised "
                     f"{w['now']['raised'][CHECK]} -> {w['carry']['raised'][CHECK]}")
    lost = lost_synthetic(syn)
    checks.append(not lost)
    lines.append(f"C. synthetic: {len(syn['cases']['now'])} cases and {len(syn['event'])} streams, every right answer "
                 "kept, no stream without an event alerting more" + ("   ok" if not lost else "   LOST: "
                                                                     + "; ".join(lost)))
    for n in syn["event"]:
        sa, sb = syn["streams"]["now"][n], syn["streams"]["carry"][n]
        lines.append(f"  {n}: alerts {[k for _, k in sa['alerts']]} -> {[k for _, k in sb['alerts']]}; windows "
                     f"{sa['windows']} -> {sb['windows']}")
    errors = (sum(k["errors"] for k in cinc.values())
              + sum(len(r.get("errors", [])) for v in VERSIONS for r in syn["cases"][v].values()))
    missing = []
    for tag, label in SOURCES:
        p = pooled(per, tag)
        if not p["records"]:
            missing.append(label)
            continue
        errors += p["errors"]
        na, nb = p["now"], p["carry"]
        lines.append(f"{label}: {p['records']} records, {p['hours']:.0f} h")
        ok_d = not p["lost_real"]
        checks.append(ok_d)
        lines.append("  D. real labelled alerts matched (absence on the same gap), now -> carry: "
                     + ", ".join(f"{f} {na[CHECK]['caught_real'].get(f, 0)} -> {nb[CHECK]['caught_real'].get(f, 0)} "
                                 f"of {p['real'].get(f, 0)}" for f in FAMILIES)
                     + "   " + ("ok" if ok_d else "REAL ALERTS LOST: " + ", ".join(p["lost_real"])))
        lines.append("     (reported) matched by time alone: "
                     + ", ".join(f"{f} {na[CHECK]['caught_real_time'].get(f, 0)} -> "
                                 f"{nb[CHECK]['caught_real_time'].get(f, 0)}" for f in FAMILIES)
                     + (f"; fewer in {', '.join(p['lost_real_time'])}" if p["lost_real_time"] else ""))
        lines.append("     (reported) every labelled alert: "
                     + ", ".join(f"{f} {na[CHECK]['caught'].get(f, 0)} -> {nb[CHECK]['caught'].get(f, 0)} of "
                                 f"{p['labelled'].get(f, 0)}" for f in FAMILIES)
                     + (f"; fewer in {', '.join(p['lost_any'])}" if p["lost_any"] else ""))
        ok_e = nb["hr"] >= na["hr"] - PS.HR_MARGIN
        checks.append(ok_e)
        lines.append(f"  E. heart rate within EC13 {na['hr']:.4f} -> {nb['hr']:.4f}   " + ("ok" if ok_e else "LOWER"))
        if tag == "icentia_new":
            ci = BM.cut_interval(p["rows"])
            ok = nb[CHECK]["false_24h"] < na[CHECK]["false_24h"] and ci["low"] > 0
            word = "ok" if ok else ("NOT LOWER" if not nb[CHECK]["false_24h"] < na[CHECK]["false_24h"]
                                    else "THE INTERVAL REACHES ZERO")
            bar = "F"
        else:
            ci = None
            ok = nb[CHECK]["false_24h"] <= na[CHECK]["false_24h"] + PS.FALSE_MARGIN
            word, bar = ("ok" if ok else "HIGHER"), "G"
        checks.append(ok)
        lines.append(f"  {bar}. false alerts per 24 h {na[CHECK]['false_24h']:.2f} -> {nb[CHECK]['false_24h']:.2f}   "
                     f"by family {na[CHECK]['by_family']} -> {nb[CHECK]['by_family']}   {word}")
        if ci:
            top = (f"the 5 biggest cuts are {100 * ci['top5_share']:.0f}% of it" if np.isfinite(ci["top5_share"])
                   else "no patient has fewer")
            lines.append(f"     the cut {ci['cut_24h']:.2f} per 24 h, 95% interval {ci['low']:.2f} to "
                         f"{ci['high']:.2f}; {ci['with_cut']} of the {ci['with_false']} patients with a false alert "
                         f"have fewer; {top}")
        sm = p["small"]
        lines.append(f"     (reported) ours alone, no check: {na[OURS]['false_24h']:.2f} -> "
                     f"{nb[OURS]['false_24h']:.2f}; patch-on QRS under {SMALL_QRS_MV} mV: {sm['records']} records, "
                     f"{sm['real']} real alerts, false alerts {sm['false_now']} -> {sm['false_carry']}"
                     + ("" if p["same_ref"] else "; THE LABELLED ALERTS DIFFER BETWEEN VERSIONS"))
    checks.append(errors == 0)
    lines.append(f"A. errors (beat model, records): {errors}")
    if not judged or missing or not have_cinc:
        why = ("a quick look" if not judged else "missing: " + ", ".join(missing) if missing
               else "no CinC true alarms")
        lines.append(f"-> not judged ({why})")
        return lines, None
    passed = bool(all(checks))
    lines.append("-> " + ("PASS: MEMORY_CARRY goes on in the app" if passed else "FAIL: MEMORY_CARRY stays off"))
    return lines, passed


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
        print(f"no {e}: the selections of beat_check_more.py and memory_trust_eval.py say which patients are not "
              "new. Run them first:\n  caffeinate -i python experiments/beat_check_more.py --download-only\n"
              "  caffeinate -i python experiments/memory_trust_eval.py --download-only")
        return 1
    except BM.Transient as e:
        print(f"PhysioNet could not be reached ({e}). What was fetched is kept; run the same command again.")
        return 1
    size = sum(f.stat().st_size for p in sel["accepted"]
               for f in (a.extra / "icentia11k" / BM.rel(p)).parent.glob(f"{p}_s00.*"))
    print(f"  new Icentia11k patients: {len(sel['accepted'])} of {n_ic} ({size / 1e6:.0f} MB in {a.extra}), after "
          f"the {sel['left_out']} beat_check_more.py and memory_trust_eval.py took or skipped; skipped "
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
    if a.workers > 1:
        os.environ.setdefault("OMP_NUM_THREADS", "1")
    judged = a.icentia is None and a.edb == -1 and a.fantasia == -1
    print(f"  CinC 2015 {len(cinc)}; {a.workers} workers", flush=True)

    syn = synthetic(BC.segmenter(a.beat_ckpt))
    per, notes = {}, []
    run_jobs("cinc_job", [(str(p), a.gate_ckpt, a.beat_ckpt) for p in cinc], a.workers, per, notes, t0)
    jobs = ([("icentia_new", "icentia11k", f"{p}_s00", a.extra, a.gate_ckpt, a.beat_ckpt) for p in sel["accepted"]]
            + [("edb", "edb", n, a.raw, a.gate_ckpt, a.beat_ckpt) for n in src["edb"]]
            + [("fantasia", "fantasia", n, a.raw, a.gate_ckpt, a.beat_ckpt) for n in src["fantasia"]])
    run_jobs("record_job", jobs, a.workers, per, notes, t0)
    lines, passed = verdict(per, syn, judged)
    print("\nTHE SIZE MEMORY THAT GOES ON FROM WINDOW TO WINDOW, ON NEW PATIENTS\n" + "\n".join(lines))
    if notes:
        print("  records not run: " + "; ".join(notes))
    a.out.mkdir(parents=True, exist_ok=True)
    pools = {tag: {k: v for k, v in pooled(per, tag).items() if k != "rows"} for tag, _ in SOURCES}
    (a.out / OUT_FILE).write_text(json.dumps(
        {"lines": lines, "passed": passed, "judged": judged, "beat_ckpt": str(a.beat_ckpt),
         "beat_caches_here": cache_files, "icentia_new": sel["accepted"], "icentia_skipped": sel["skipped"],
         "edb": src["edb"], "fantasia": src["fantasia"], "pooled": pools, "cinc": pooled_cinc(per),
         "synthetic": syn, "records": per, "notes": notes}, indent=1, default=float))
    print(f"\n{time.time() - t0:.0f} s; results in {a.out / OUT_FILE}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
