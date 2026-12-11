"""The patient's own P wave kept out of the beats (qrs_detect.P_WAVE_CHECK), alone and with the size memory that goes
on (MEMORY_CARRY): a heart block read at the ventricles' rate, with no real alert lost and no more false alerts on new
patients?

    caffeinate -i python experiments/p_wave_eval.py --download-only      # fetch the new patients
    caffeinate -i python experiments/p_wave_eval.py                      # the run, judged
    python experiments/p_wave_eval.py --icentia 5 --edb 2 --fantasia 2   # a quick look, not judged

Why. In a heart block the P waves go on at their own rate, and the detector counts them once they are big enough
next to the QRS: on a synthetic complete heart block (QRS of 1.0 mV at 21 bpm) with P waves of 0.5 mV the rate read
75 bpm, the memory restarted or carried (rules/p_wave.py), and MEMORY_CARRY lost CinC 2015 b187l's true bradycardia
this way (memory_carry_eval.py, 5 Dec 2026, its bar B). The change (qrs_detect.P_WAVE_CHECK, rules/p_wave.py): at
patch-on the app learns the patient's P wave from the same normal beats as the beat template, as Philips' ST/AR learns
its P waves; a candidate alike it and more like it than like the QRS template is not taken as a beat, however it was
found.

The versions, as the app runs them: the gate as deployed, leads on, the beat model check (beat_check_eval's candidate
beat_check). now: both off (the app before this run); now_p: P_WAVE_CHECK on; carry_p: P_WAVE_CHECK and MEMORY_CARRY
on, the memory handed on as memory_carry_eval.py hands it. Each record's P wave is learnt once, as the app would at
patch-on (p_wave.from_signal: the first qualifying 10 s within template_pairs.TEMPLATE_SEARCH_SEC; for a CinC alarm,
within its 300 s); a record with none runs in now_p as in now. Nothing else changes. Step 1 passed and step 2 failed
(6 Dec 2026): P_WAVE_CHECK is on in the app, MEMORY_CARRY off; each job puts the switches back as imported.

The data (fixed before running), no test split. MIT-BIH is not used: its DS2 half is the held-out test, its DS1 half
the beat model's own.
    Icentia11k, new patients: the next N_ICENTIA in beat_check_more.py's order (val patients from p02000, in its fixed
        hash order) after every patient beat_check_more.py, memory_trust_eval.py or memory_carry_eval.py accepted or
        skipped, segment s00 each, skipped as they skip; fetched into data/beat_check_extra, kept in its own selection
        file. Without the three selection files there is no knowing which patients are new: refused.
    EDB and Fantasia: every train and val record, as beat_check_more.py.
    CinC 2015: the training alarms experts labelled, as memory_carry_eval.py.
    Synthetic: beat_check_eval's cases; memory_carry_eval's streams; and p_streams(): 60 s of sinus rhythm, where the
        P wave is learnt, then a heart block (complete, the QRS at 30 or 21 bpm and P waves of 0.2 to 0.6 mV at 75 bpm;
        2:1; wide escape beats; a QRS of 0.4 mV), and, with no event, sinus rhythm with P waves of 0.3 and 0.5 mV, wide
        bigeminy, irregular beats with no P waves, a QRS of 0.35 mV.

Real labelled alerts: size05_real_eval.is_real, then, for an absence it calls real, real_check.judge with the whole
record (the patient's own beat looked for inside the gap, real_recount.py, 6 Dec 2026). An absence alert matches only
on the same gap: the two gaps overlap by more than 150 ms (EC57's tolerance, rate_alert_why.TOL). Its limit here:
size05_real_eval takes P waves over half the QRS for beats left unlabelled and calls such a heart block's labelled
bradycardia not real (tests/test_p_wave_eval.py), so bar D cannot see it; E, H and every labelled alert can.

Pass (fixed before running), each step judged on its own:
  Step 1, the P-wave check: now_p against now.
    A. the beat model and every record ran without an error (a record that cannot be read is named and left out);
    B. CinC 2015, each alarm type: true alarms raised not fewer; false alarms raised not more;
    C. synthetic: every right-family finding now gives in beat_check_eval's cases, now_p gives too; in each stream
       with an event, every kind of alert now sends, now_p sends too, no later; in each stream without one, now_p
       sends no more alerts than now. H's known limit (below) is reported apart;
    D. no real alert lost: in no record of the new Icentia11k patients, EDB or Fantasia, for brady or for absence,
       does now_p match fewer real labelled alerts;
    E. heart rate within EC13 (a window's rate within 10% or 5 bpm of the labelled one), each source: not lower by
       more than 0.5 percentage points (patient_size_eval.HR_MARGIN);
    G. each source: false alerts per 24 h not higher by more than 0.1 (patient_size_eval.FALSE_MARGIN);
    H. each heart block of p_streams(): a P wave learnt in its sinus rhythm, the median rate of the windows wholly in
       the block (a window with no rate counting as the furthest off) within EC13 of the ventricles' rate, and a
       bradycardia alert sent. Reported apart, not judged: wide escape beats smaller than the P waves, the known limit
       of rules/p_wave.py (a beat about the P wave's size and as smooth).
    PASS: P_WAVE_CHECK goes on in the app (qrs_detect; the P wave learnt and kept at patch-on with the beat template;
    docs/rules_engine.md; the Dart port). FAIL: it stays off.
  Step 2, the memory that goes on, with the check: carry_p against now_p, judged only when step 1 passes.
    A to E as step 1; G for EDB and Fantasia; H for carry_p; and
    F. new Icentia11k patients: fewer false alerts per 24 h, and the 95% interval of the cut (patients resampled
       BOOT_N times, beat_check_more's seed) above zero, so the cut is not one or two patients.
    PASS: MEMORY_CARRY goes on too. FAIL: it stays off.
Reported, not judged: every labelled alert matched; absence matched on gaps overlapping at all, and by time alone;
real as size05_real_eval alone; ours alone (no check); how many records have a P wave learnt, its size next to the
QRS and where it sits; the records whose patch-on QRS is under 0.5 mV; CinC b187l; each stream's alerts and rate.
The synthetic streams were tried while the check was built (6 Dec 2026): each passed C and H but the known limit,
where now sent one bradycardia alert as the block began and read 75 bpm after, and now_p reads no rate there (its
windows unreadable) and sends no alert.

Fetches into data/beat_check_extra (--extra); writes checkpoints/p_wave/p_wave_eval.json (--out).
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
import memory_carry_eval as E  # noqa: E402
import memory_trust_eval as MT  # noqa: E402
import patient_size_eval as PS  # noqa: E402
import real_recount as RR  # noqa: E402
import size05_real_eval as S5  # noqa: E402

from munji_ai import config as C  # noqa: E402
from munji_ai.rules import qrs_detect as Q  # noqa: E402

FS = C.TARGET_FS
DEFAULTS = (Q.P_WAVE_CHECK, Q.MEMORY_CARRY)     # the app's switches as imported, put back after every job
OURS, CHECK = BC.OURS, BC.CHECK
VERSIONS = ("now", "now_p", "carry_p")
STEPS = (("now", "now_p", "p_wave", "Step 1, the P-wave check",
          "PASS: P_WAVE_CHECK goes on in the app", "FAIL: P_WAVE_CHECK stays off"),
         ("now_p", "carry_p", "carry", "Step 2, the memory that goes on, with the check",
          "PASS: MEMORY_CARRY goes on too", "FAIL: MEMORY_CARRY stays off"))
FAMILIES = ("brady", "absence")
SOURCES = BM.SOURCES
N_ICENTIA = 300
AFTER = (BM.SELECTION_FILE, MT.SELECTION_FILE, E.SELECTION_FILE)   # the patients already used
SELECTION_FILE = "selection_p_wave.json"
OUT = Path("checkpoints/p_wave")
OUT_FILE = "p_wave_eval.json"
WATCH = E.WATCH                                 # b187l: the CinC alarm MEMORY_CARRY lost
SMALL_QRS_MV = C.QRS_MUST_COUNT_MV              # reported apart: a patch-on QRS under EC13's must-count size
SINUS_SEC = 60.0                                # p_streams(): the sinus rhythm before each block
P_RATE_BPM = 75.0                               # ... and the P waves' rate in the block (memory_carry_eval's)


def set_version(v: str) -> None:
    Q.MEMORY_CARRY = v == "carry_p"
    Q.P_WAVE_CHECK = v in ("now_p", "carry_p")


def restore() -> None:
    """The app's switches back as they were imported (DEFAULTS)."""
    Q.P_WAVE_CHECK, Q.MEMORY_CARRY = DEFAULTS


def p_info(pw) -> dict:
    """What was learnt at patch-on: found; the P wave's size over the QRS's (peak to peak), how long before R its peak
    comes, and where the patch-on stretch starts (s)."""
    if pw is None:
        return {"found": False}
    return {"found": True, "share": float(np.ptp(pw.p)) / max(float(np.ptp(pw.qrs)), 1e-12),
            "before_r_sec": float(pw.before_r_sec), "at_sec": float(pw.start)}


# ------------------------------------------------------------------ the new Icentia11k patients
def select_new(extra: Path, n: int, raw: Path, seen: set, log=print, fetcher=None) -> dict:
    """The next n patients of beat_check_more.py's order after every one the AFTER selections accepted or skipped, on
    disk (fetched if need be) with their beats annotated; kept in extra/icentia11k/SELECTION_FILE, so a second run
    takes the same ones. Without every AFTER selection: FileNotFoundError."""
    fetcher = fetcher or BM.fetch
    before = set()
    for name in AFTER:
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
        path.write_text(json.dumps({"order_seed": BM.ORDER_SEED, "after": list(AFTER), "left_out": len(before),
                                    "accepted": accepted, "skipped": skipped}, indent=1))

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
def reports(x: np.ndarray, bm, whole: bool, carry, step: int, pw) -> tuple:
    """memory_carry_eval.reports with the record's P wave (pw; None when none was learnt)."""
    from munji_ai.eval.eval_rules_holter import reference_report
    from munji_ai.rules import rate_engine as R

    rep = R.analyse(np.asarray(x, float), FS, carry=carry, carry_at=step, p_wave=pw)
    if not whole:
        return {c: rep for c in BC.CANDS}, rep.carry
    bm_rep = reference_report(np.asarray(bm, np.int64), 0, len(x))
    return ({OURS: rep, CHECK: BC.checked(rep, bm_rep, False), BC.CHECK_ASYS: BC.checked(rep, bm_rep, True)},
            rep.carry)


def version_run(sig, beats, skip, p5, bm, covered, pw) -> dict:
    """memory_carry_eval.version_run, each window analysed with the record's P wave."""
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
        gap = E.labelled_gap(beats, s, s + win)
        ref += [(t, FAMILY_OF[a.kind], gap) for a in dl_ref.on_rate(t, r, usable=True, lead_off=False)
                if a.severity != "info"]
        whole = cov[s + win] - cov[s] == 0
        inside = bm[np.searchsorted(bm, s):np.searchsorted(bm, s + win)] - s
        reps, carry = reports(sig[s:s + win], inside, whole, carry, step, pw)
        e = reps[OURS]
        if np.isfinite(e.bpm) and np.isfinite(r.bpm):
            hr_n += 1
            hr_ok += int(abs(e.bpm - r.bpm) <= max(0.10 * r.bpm, 5.0))
        for c in (OURS, CHECK):
            g = (s + reps[c].gap_at[0], s + reps[c].gap_at[1]) if reps[c].gap_at else None
            eng[c] += [(t, FAMILY_OF[a.kind], g) for a in dls[c].on_rate(t, reps[c], usable=ok, lead_off=False)
                       if a.severity != "info"]
    return {"ref": ref, "eng": eng, "used": used, "hr_ok": hr_ok, "hr_n": hr_n}


def matches(labelled: list, eng: list, ref: list) -> dict:
    """One version's alerts against the labelled ones: false alerts by family; and labelled alerts matched, by family:
    every one (caught), the real ones (caught_real, bar D: real_check's verdict, an absence on gaps overlapping by
    more than 150 ms), the same on gaps overlapping at all (caught_real_loose) or by time alone (caught_real_time),
    and real as size05_real_eval alone (caught_real_size05)."""
    strict = [RR.caught_strict(a["t"], a["family"], a.get("gap"), eng) for a in labelled]
    loose = [E.caught(a["t"], a["family"], a.get("gap"), eng) for a in labelled]
    by_time = [BC.W.matched(a["t"], a["family"], eng) for a in labelled]

    def count(hits, key=None):
        return dict(Counter(a["family"] for a, h in zip(labelled, hits) if h and (key is None or a[key])))

    return {"false": dict(Counter(f for t, f, _ in eng if not BC.W.matched(t, f, ref))),
            "caught": count(strict), "caught_real": count(strict, "real_new"),
            "caught_real_loose": count(loose, "real_new"), "caught_real_time": count(by_time, "real_new"),
            "caught_real_size05": count(strict, "real_old"), "eng": len(eng)}


def record_job(args: tuple) -> tuple:
    """One record, every version: false alerts, labelled and real labelled alerts matched (matches), the EC13 count,
    and the P wave learnt at patch-on."""
    tag, ds, name, raw, gate_ckpt, beat_ckpt = args
    try:
        from munji_ai.data import template_pairs as TP
        from munji_ai.eval import eval_rules_holter as H
        from munji_ai.rules import p_wave as PW

        sig, beats, skip = BC.W.load(name, raw, ds)
        valid = ~H.missing_mask(ds, name, raw, len(sig))
        _, wide = TP.templates_from_signal(sig, FS, (), TP.TEMPLATE_SEARCH_SEC)
        size = TP.patient_qrs_mv(wide, FS)
        pw = PW.from_signal(sig, FS, (), TP.TEMPLATE_SEARCH_SEC)
        p5 = BC.RG.gate_blocks(gate_ckpt, sig)
        bm, covered, errors = BC.beat_model_beats(sig, p5, valid, BC.segmenter(beat_ckpt))
        runs = {}
        for v in VERSIONS:
            set_version(v)
            runs[v] = version_run(sig, beats, skip, p5, bm, covered, pw)
        win = int(C.RULES_WINDOW_SEC * FS)
        labelled = []
        for t, fam, gap in runs["now"]["ref"]:
            e = int(round(t * FS))
            s = max(0, e - win)
            real, why = S5.is_real(fam, sig[s:e], beats[(beats >= s) & (beats < e)] - s, size)
            labelled.append({"t": t, "family": fam, "real": bool(real), "why": why, "gap": list(gap)})
        labelled = RR.judged(sig, beats, labelled, size)
        ref = runs["now"]["ref"]
        out = {"hours": runs["now"]["used"] * C.RULES_STRIDE_SEC / 3600.0, "size_mv": size, "p_wave": p_info(pw),
               "errors": errors, "labelled": labelled, "same_ref": all(rr["ref"] == ref for rr in runs.values())}
        for v, rr in runs.items():
            out[v] = {"hr_ok": rr["hr_ok"], "hr_n": rr["hr_n"]}
            for c in (OURS, CHECK):
                out[v][c] = matches(labelled, rr["eng"][c], ref)
        return tag, name, out, ""
    except Exception as e:                                       # report, do not stop the run
        return tag, name, None, f"{type(e).__name__}: {e}"
    finally:
        restore()


def cinc_job(args: tuple) -> tuple:
    """One CinC 2015 record, every version: whether the alarm's finding is raised before it (memory_carry_eval.cinc_job,
    carry_p handing its memory on from the start of the record), with the P wave learnt from its 300 s."""
    path, gate_ckpt, beat_ckpt = args
    path = Path(path)
    try:
        import wfdb

        from munji_ai.data.preprocess import model_path
        from munji_ai.eval import eval_rules_challenge2015 as CE
        from munji_ai.rules import p_wave as PW
        from munji_ai.rules import qrs_detect as Q

        rec = wfdb.rdrecord(str(path.with_suffix("")))
        kind, label = CE._alarm(rec.comments or [])
        if kind is None or label is None:
            return "cinc", path.stem, None, "no true or false label for a rate alarm"
        ch = CE._pick_lead(rec.sig_name)
        if ch is None:
            return "cinc", path.stem, None, "no ECG lead"
        fs = int(round(rec.fs))
        raw = np.asarray(rec.p_signal[:int(D.CINC_BEFORE_SEC * fs), ch], float)
        last = raw[int((D.CINC_BEFORE_SEC - CE.LOOKBACK_SEC) * fs):]
        if raw.size < int(D.CINC_BEFORE_SEC * fs) or np.isnan(last).any():
            return "cinc", path.stem, None, "no signal in the 50 s before the alarm"
        x = model_path(np.nan_to_num(raw), fs)
        valid = ~np.isnan(raw)
        if len(x) != len(raw):                                   # resampled: the gaps scaled with it
            valid = valid[np.minimum((np.arange(len(x)) * len(raw) // len(x)), len(raw) - 1)]
        pw = PW.from_signal(x, FS)
        p5 = BC.RG.gate_blocks(gate_ckpt, x)
        bm, covered, errors = BC.beat_model_beats(x, p5, valid, BC.segmenter(beat_ckpt))
        win, step = int(C.RULES_WINDOW_SEC * FS), int(C.RULES_STRIDE_SEC * FS)
        lo = int((D.CINC_BEFORE_SEC - CE.LOOKBACK_SEC) * FS)
        out = {"p_wave": p_info(pw)}
        for v in VERSIONS:
            set_version(v)
            carry = [] if Q.MEMORY_CARRY else None
            raised, n, whole_n = {c: False for c in BC.CANDS}, 0, 0
            for s in range(lo % step if carry is not None else lo, len(x) - win + 1, step):
                if s < lo and not valid[s:s + win].all():            # a gap before the alarm: not analysed, aged
                    carry = Q.carry_on(carry, step, FS)
                    continue
                whole = bool(covered[s:s + win].all())
                reps, carry = reports(x[s:s + win], bm[(bm >= s) & (bm < s + win)] - s, whole, carry, step, pw)
                if s < lo:
                    continue
                n, whole_n = n + 1, whole_n + whole
                for c in BC.CANDS:
                    raised[c] |= bool(reps[c].kinds() & CE.ALARMS[kind])
            out[v] = {"kind": kind, "true": bool(label), "lead": rec.sig_name[ch], "raised": raised, "windows": n,
                      "whole": whole_n, "errors": errors}
        return "cinc", path.stem, out, ""
    except Exception as e:                                       # report, do not stop the run
        return "cinc", path.stem, None, f"{type(e).__name__}: {e}"
    finally:
        restore()


def run_jobs(fn_name: str, jobs: list, workers: int, per: dict, notes: list, t0: float) -> None:
    import p_wave_eval as M                                  # by module name, so spawned workers find it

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
def wide_at(sec: float, times, amps) -> np.ndarray:
    """Wide beats in mV at the given times, no noise: a smooth wave (a Gaussian of 25 ms), then an opposite T wave
    300 ms later, as a ventricular escape beat's."""
    n = int(round(sec * FS))
    x = np.zeros(n)
    k = np.arange(-int(0.3 * FS), int(0.7 * FS))
    for t, a in zip(times, amps):
        i = int(round(t * FS)) + k
        m = (i >= 0) & (i < n)
        d = k[m] / FS
        x[i[m]] += a * (np.exp(-0.5 * (d / 0.025) ** 2) - 0.3 * np.exp(-0.5 * ((d - 0.30) / 0.07) ** 2))
    return x


def on_path(x: np.ndarray) -> np.ndarray:
    from munji_ai.data.preprocess import bandpass

    return bandpass(x, C.MODEL_BAND)


def heart_block(p_mv: float, qrs_mv: float = 1.0, escape: str = "narrow", escape_mv: float | None = None,
                escape_bpm: float = 30.0, block: str = "complete", sec: float = 240.0, path: bool = True) -> tuple:
    """(signal in mV, the QRS times in s): SINUS_SEC of sinus rhythm at 70 bpm (QRS of qrs_mv, P waves of p_mv 160 ms
    before each), then a block, the P waves going on at P_RATE_BPM: complete, the ventricles at escape_bpm with beats
    of the sinus shape (narrow) or wide ones, of escape_mv (default qrs_mv); or 2:1, every second P wave conducted.
    On the model path unless path is False (a record to write)."""
    t_s = np.arange(0.5, SINUS_SEC, 60.0 / 70.0)
    p_t = np.arange(SINUS_SEC + 0.37, sec - 0.4, 60.0 / P_RATE_BPM)
    q_t = p_t[::2] if block == "2:1" else np.arange(SINUS_SEC + 1.0, sec - 1.0, 60.0 / escape_bpm)
    mv = qrs_mv if escape_mv is None else escape_mv
    x = E.ecg_at(sec, t_s, np.full(len(t_s), qrs_mv), seed=3) + E.p_at(sec, np.r_[t_s, p_t], p_mv)
    x = x + (wide_at(sec, q_t, np.full(len(q_t), mv)) if escape == "wide"
             else E.ecg_at(sec, q_t, np.full(len(q_t), mv), seed=5))
    return (on_path(x) if path else x), np.r_[t_s, q_t]


def sinus(p_mv: float, qrs_mv: float = 1.0, sec: float = 240.0, seed: int = 1) -> np.ndarray:
    """Sinus rhythm at 70 bpm on the model path, QRS of qrs_mv, P waves of p_mv."""
    t = np.arange(0.5, sec - 0.5, 60.0 / 70.0)
    return on_path(E.ecg_at(sec, t, np.full(len(t), qrs_mv), seed=seed) + E.p_at(sec, t, p_mv))


def bigeminy(sec: float = 240.0) -> np.ndarray:
    """Sinus beats of 1.0 mV (P waves of 0.2 mV) at 35 bpm, each followed by a wide beat of 1.2 mV, 0.71 s later."""
    t = np.arange(0.5, sec - 1.0, 60.0 / 70.0)
    s, v = t[::2], t[1::2] - 0.15
    return on_path(E.ecg_at(sec, s, np.full(len(s), 1.0), seed=4) + E.p_at(sec, s, 0.2)
                   + wide_at(sec, v, np.full(len(v), 1.2)))


def irregular(sec: float = 240.0) -> np.ndarray:
    """Narrow beats of 1.0 mV at irregular intervals of 0.45 to 1.1 s, no P waves (as atrial fibrillation)."""
    t = np.cumsum(np.random.default_rng(9).uniform(0.45, 1.1, int(sec / 0.45)))
    t = t[t < sec - 1.0]
    return on_path(E.ecg_at(sec, t, np.ones(len(t)), seed=6))


def p_streams() -> list:
    """[(name, signal on the model path, whether it holds an event, the ventricles' rate in its block or None,
    judged by bar H)]."""
    out = []
    for p in (0.2, 0.3, 0.4, 0.5, 0.6):
        out.append((f"sinus, then complete heart block: QRS 1.0 mV at 30 bpm, P waves {p} mV", heart_block(p)[0],
                    True, 30.0, True))
    out.append(("sinus, then complete heart block: QRS 1.0 mV at 21 bpm, P waves 0.5 mV",
                heart_block(0.5, escape_bpm=21.0)[0], True, 21.0, True))
    for p in (0.3, 0.5):
        out.append((f"sinus, then 2:1 block: QRS 1.0 mV at 37.5 bpm, P waves {p} mV", heart_block(p, block="2:1")[0],
                    True, 37.5, True))
    for mv in (0.8, 0.4):
        out.append((f"sinus, then complete heart block: wide escape beats {mv} mV at 30 bpm, P waves 0.15 mV",
                    heart_block(0.15, escape="wide", escape_mv=mv)[0], True, 30.0, True))
    out.append(("sinus, then complete heart block: wide escape beats 0.4 mV at 30 bpm, P waves 0.5 mV",
                heart_block(0.5, escape="wide", escape_mv=0.4)[0], True, 30.0, False))
    for p in (0.15, 0.2):
        out.append((f"sinus, then complete heart block: QRS 0.4 mV at 30 bpm, P waves {p} mV",
                    heart_block(p, qrs_mv=0.4)[0], True, 30.0, True))
    for p in (0.3, 0.5):
        out.append((f"sinus rhythm at 70 bpm, P waves {p} mV", sinus(p), False, None, False))
    out.append(("sinus rhythm with wide bigeminy", bigeminy(), False, None, False))
    out.append(("irregular narrow beats, no P waves", irregular(), False, None, False))
    out.append(("sinus rhythm, QRS 0.35 mV, P waves 0.1 mV", sinus(0.1, qrs_mv=0.35, seed=7), False, None, False))
    return out


def streamed(x: np.ndarray, pw=None, block_from: float | None = None) -> dict:
    """memory_carry_eval.streamed with the stream's P wave; with block_from (s), the rates of the windows wholly after
    it (block_rates, nan for none) and the bradycardia alerts sent after it (block_brady)."""
    from munji_ai.decision.decision_layer import DecisionLayer
    from munji_ai.rules import rate_engine as R

    dl, alerts, kinds, bpm, block = DecisionLayer(), [], Counter(), [], []
    for t, rep in R.sliding_reports(x, p_wave=pw):
        kinds.update(rep.kinds())
        if np.isfinite(rep.bpm):
            bpm.append(rep.bpm)
        if block_from is not None and t - C.RULES_WINDOW_SEC >= block_from:
            block.append(float(rep.bpm))
        alerts += [[t, a.kind] for a in dl.on_rate(t, rep, usable=True, lead_off=False) if a.severity != "info"]
    out = {"alerts": alerts, "windows": dict(kinds), "bpm": float(np.median(bpm)) if bpm else float("nan")}
    if block_from is not None:
        out["block_rates"] = block
        out["block_brady"] = [k for t, k in alerts if t > block_from and R.KINDS[k][0] == "brady"]
    return out


def synthetic(model) -> dict:
    """beat_check_eval's cases and every stream (memory_carry_eval's, then p_streams()), each version; each stream
    with the P wave learnt from it as the app would at patch-on."""
    from munji_ai.rules import p_wave as PW

    cases = [(n, x, e, None, False) for n, x, e in E.streams()] + p_streams()
    pws = {n: PW.from_signal(x, FS) for n, x, *_ in cases}
    out = {"cases": {}, "streams": {}, "event": {n: e for n, _, e, _, _ in cases},
           "p_wave": {n: p_info(pw) for n, pw in pws.items()},
           "block": {n: {"rate": r, "judged": j} for n, _, _, r, j in cases if r is not None}}
    try:
        for v in VERSIONS:
            set_version(v)
            out["cases"][v] = BC.synthetic(model)
            out["streams"][v] = {n: streamed(x, pws[n], None if r is None else SINUS_SEC) for n, x, _, r, _ in cases}
    finally:
        restore()
    return out


def known_limit(syn: dict) -> list:
    """The streams of H's known limit, reported apart from C and H."""
    return [n for n, blk in syn["block"].items() if not blk["judged"]]


def lost_synthetic(syn: dict, a: str, b: str) -> list:
    """Bar C's failures, b against a, named (the known limit apart)."""
    ca, cb = syn["cases"][a], syn["cases"][b]
    lost = [n for n, r in ca.items() if not set(r[CHECK]) <= set(cb.get(n, {}).get(CHECK, []))]
    apart = set(known_limit(syn))
    for n, event in syn["event"].items():
        if n in apart:
            continue
        an, bn = syn["streams"][a][n]["alerts"], syn["streams"][b][n]["alerts"]
        if event:
            first_a, first_b = {}, {}
            for t, k in an:
                first_a.setdefault(k, t)
            for t, k in bn:
                first_b.setdefault(k, t)
            lost += [f"{n}: {k} at {t} s" for k, t in first_a.items() if first_b.get(k, np.inf) > t]
        elif len(bn) > len(an):
            lost.append(f"{n}: {len(an)} -> {len(bn)} alerts")
    return lost


def block_rate(rates) -> float:
    """The median rate of a block's windows, a window with no rate counting as the furthest off (inf); nan for none."""
    r = np.asarray(rates, float)
    return float(np.median(np.where(np.isfinite(r), r, np.inf))) if r.size else float("nan")


def within(bpm: float, ref: float) -> bool:
    """EC13: within 10% or 5 bpm of the reference rate."""
    return bool(np.isfinite(bpm)) and abs(bpm - ref) <= max(0.10 * ref, 5.0)


def rate_text(bpm: float) -> str:
    return f"{bpm:.1f}" if np.isfinite(bpm) else "unread"


def h_lines(syn: dict, a: str, b: str) -> tuple:
    """(lines, failures) of bar H for b, a's rate beside it."""
    lines, fails = [], []
    for name, blk in syn["block"].items():
        ra, rb = (block_rate(syn["streams"][v][name]["block_rates"]) for v in (a, b))
        learnt = bool(syn["p_wave"][name]["found"])
        sent = bool(syn["streams"][b][name]["block_brady"])
        if blk["judged"] and not (learnt and within(rb, blk["rate"]) and sent):
            fails.append(name)
        lines.append(f"  {name}: {rate_text(ra)} -> {rate_text(rb)} bpm (ventricles {blk['rate']:g}); bradycardia "
                     f"alert {'sent' if sent else 'NOT SENT'}; P wave {'learnt' if learnt else 'NOT LEARNT'}"
                     + ("" if blk["judged"] else "   (the known limit, reported)"))
    head = ("H. heart blocks after sinus rhythm: the ventricles' rate read (EC13), a bradycardia alert sent"
            + ("   ok" if not fails else "   FAILED: " + "; ".join(fails)))
    return [head] + lines, fails


# ------------------------------------------------------------------ pooled
def size_text(mv) -> str:
    return "unknown" if mv is None or not np.isfinite(mv) else f"{mv:.2f} mV"


def records_of(per: dict, tag: str) -> dict:
    return {k.split("/", 1)[1]: r for k, r in per.items() if k.startswith(tag + "/")}


def pooled(per: dict, tag: str) -> dict:
    recs = records_of(per, tag)
    hours = sum(r["hours"] for r in recs.values())
    alerts = [a for r in recs.values() for a in r["labelled"]]
    out = {"records": len(recs), "hours": hours, "errors": sum(len(r["errors"]) for r in recs.values()),
           "labelled": dict(Counter(a["family"] for a in alerts)),
           "real": dict(Counter(a["family"] for a in alerts if a["real_new"])),
           "real_size05": dict(Counter(a["family"] for a in alerts if a["real_old"])),
           "same_ref": all(r["same_ref"] for r in recs.values())}
    for v in VERSIONS:
        o = {}
        for c in (OURS, CHECK):
            fam = sum((Counter(r[v][c]["false"]) for r in recs.values()), Counter())
            o[c] = {"false": sum(fam.values()), "false_24h": 24.0 * sum(fam.values()) / hours if hours else np.nan,
                    "by_family": dict(fam)}
            for key in ("caught", "caught_real", "caught_real_loose", "caught_real_time", "caught_real_size05"):
                o[c][key] = dict(sum((Counter(r[v][c][key]) for r in recs.values()), Counter()))
        n = sum(r[v]["hr_n"] for r in recs.values())
        o["hr"] = sum(r[v]["hr_ok"] for r in recs.values()) / n if n else np.nan
        out[v] = o
    small = [r for r in recs.values() if r["size_mv"] is not None and np.isfinite(r["size_mv"])
             and r["size_mv"] < SMALL_QRS_MV]
    out["small"] = {"records": len(small), "real": sum(a["real_new"] for r in small for a in r["labelled"]),
                    "false": {v: sum(sum(r[v][CHECK]["false"].values()) for r in small) for v in VERSIONS}}
    found = [r["p_wave"] for r in recs.values() if r["p_wave"]["found"]]
    out["p_waves"] = {"found": len(found),
                      "share": float(np.median([p["share"] for p in found])) if found else None,
                      "before_r_sec": float(np.median([p["before_r_sec"] for p in found])) if found else None}
    return out


def lost(per: dict, tag: str, a: str, b: str, key: str) -> list:
    """The records where b matches fewer labelled alerts than a, by key, each with the family and patch-on QRS."""
    return sorted(f"{n} ({f}, QRS {size_text(r['size_mv'])})" for n, r in records_of(per, tag).items()
                  for f in FAMILIES if r[b][CHECK][key].get(f, 0) < r[a][CHECK][key].get(f, 0))


def cut_rows(per: dict, tag: str, a: str, b: str) -> list:
    return [(r["hours"], sum(r[a][CHECK]["false"].values()), sum(r[b][CHECK]["false"].values()))
            for r in records_of(per, tag).values()]


def pooled_cinc(per: dict) -> dict:
    return {v: BC.pooled_cinc({k: r[v] for k, r in per.items() if k.startswith("cinc/")}) for v in VERSIONS}


# ------------------------------------------------------------------ the verdict
def errors_of(per: dict, syn: dict) -> int:
    """Bar A: the beat model's errors on CinC, the synthetic cases and every record."""
    return (sum(k["errors"] for k in pooled_cinc(per).values())
            + sum(len(r.get("errors", [])) for v in VERSIONS for r in syn["cases"][v].values())
            + sum(len(r["errors"]) for k, r in per.items() if not k.startswith("cinc/")))


def p_wave_lines(per: dict, syn: dict) -> list:
    """(reported) how many records had a P wave learnt at patch-on, its size next to the QRS and where it sits."""
    lines = ["(reported) the P wave learnt at patch-on:"]
    for tag, label in SOURCES + (("cinc", "CinC 2015"),):
        ps = [r["p_wave"] for r in records_of(per, tag).values() if "p_wave" in r]
        if not ps:
            continue
        f = [p for p in ps if p["found"]]
        lines.append(f"  {label}: {len(f)} of {len(ps)}" + (
            f"; peak to peak {np.median([p['share'] for p in f]):.2f} of the QRS's, its peak "
            f"{1000 * np.median([p['before_r_sec'] for p in f]):.0f} ms before R (medians)" if f else ""))
    lines.append(f"  synthetic streams: {sum(p['found'] for p in syn['p_wave'].values())} of {len(syn['p_wave'])}")
    return lines


def step(per: dict, syn: dict, a: str, b: str, n: int) -> tuple:
    """(lines, checks, missing sources, whether CinC has true alarms): bars B to H of step n, b against a."""
    lines, checks = [], []
    cinc = pooled_cinc(per)
    ca, cb = cinc[a], cinc[b]
    lines.append(f"B. CinC 2015, alarms experts labelled ({ca['records']} records), raised with the beat model check")
    have_cinc = False
    for kind in D.CINC_KINDS:
        ka, kb = ca[kind], cb[kind]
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
        lines.append(f"  (reported) {WATCH}, {'true' if w[a]['true'] else 'false'} {w[a]['kind']}: raised "
                     f"{w[a]['raised'][CHECK]} -> {w[b]['raised'][CHECK]}; P wave learnt: "
                     + ("yes" if w.get("p_wave", {}).get("found") else "no"))
    gone = lost_synthetic(syn, a, b)
    checks.append(not gone)
    lines.append(f"C. synthetic: {len(syn['cases'][a])} cases and {len(syn['event'])} streams, every right answer "
                 "kept, no stream without an event alerting more" + ("   ok" if not gone else "   LOST: "
                                                                     + "; ".join(gone)))
    for name, event in syn["event"].items():
        if event and (name not in syn["block"] or name in known_limit(syn)):
            sa, sb = syn["streams"][a][name], syn["streams"][b][name]
            lines.append(f"  {name}: alerts {[k for _, k in sa['alerts']]} -> {[k for _, k in sb['alerts']]}"
                         + ("   (the known limit, reported)" if name in syn["block"] else ""))
    hl, fails = h_lines(syn, a, b)
    checks.append(not fails)
    lines += hl
    missing = []
    for tag, label in SOURCES:
        p = pooled(per, tag)
        if not p["records"]:
            missing.append(label)
            continue
        na, nb = p[a], p[b]
        lines.append(f"{label}: {p['records']} records, {p['hours']:.0f} h")
        gone = lost(per, tag, a, b, "caught_real")
        checks.append(not gone)
        lines.append("  D. real labelled alerts matched (real_check; absence on the same gap): "
                     + ", ".join(f"{f} {na[CHECK]['caught_real'].get(f, 0)} -> {nb[CHECK]['caught_real'].get(f, 0)} "
                                 f"of {p['real'].get(f, 0)}" for f in FAMILIES)
                     + "   " + ("ok" if not gone else "REAL ALERTS LOST: " + ", ".join(gone)))
        for key, what in (("caught_real_loose", "on gaps overlapping at all"), ("caught_real_time", "by time alone"),
                          ("caught_real_size05", "real as size05_real_eval alone"), ("caught", "every labelled alert")):
            fewer = lost(per, tag, a, b, key)
            lines.append(f"     (reported) {what}: "
                         + ", ".join(f"{f} {na[CHECK][key].get(f, 0)} -> {nb[CHECK][key].get(f, 0)}" for f in FAMILIES)
                         + (f"; fewer in {', '.join(fewer)}" if fewer else ""))
        ok = nb["hr"] >= na["hr"] - PS.HR_MARGIN
        checks.append(ok)
        lines.append(f"  E. heart rate within EC13 {na['hr']:.4f} -> {nb['hr']:.4f}   " + ("ok" if ok else "LOWER"))
        ci = None
        if n == 2 and tag == "icentia_new":
            ci = BM.cut_interval(cut_rows(per, tag, a, b))
            ok = nb[CHECK]["false_24h"] < na[CHECK]["false_24h"] and ci["low"] > 0
            word = "ok" if ok else ("NOT LOWER" if not nb[CHECK]["false_24h"] < na[CHECK]["false_24h"]
                                    else "THE INTERVAL REACHES ZERO")
            bar = "F"
        else:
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
                     f"{sm['real']} real alerts, false alerts {sm['false'][a]} -> {sm['false'][b]}"
                     + ("" if p["same_ref"] else "; THE LABELLED ALERTS DIFFER BETWEEN VERSIONS"))
    return lines, checks, missing, have_cinc


def verdict(per: dict, syn: dict, judged: bool) -> tuple:
    """(lines, passed): passed {"p_wave": step 1, "carry": step 2}, each True, False, or None when not judged (step 2
    only once step 1 passes)."""
    lines = p_wave_lines(per, syn)
    errors = errors_of(per, syn)
    passed = {}
    for i, (a, b, key, title, yes, no) in enumerate(STEPS, 1):
        sl, checks, missing, have_cinc = step(per, syn, a, b, i)
        checks.append(errors == 0)
        lines.append(f"{title}: {a} -> {b}")
        lines += ["  " + ln for ln in sl]
        lines.append(f"  A. errors (beat model, records): {errors}")
        if not judged or missing or not have_cinc or (i == 2 and passed.get("p_wave") is not True):
            why = ("a quick look" if not judged else "missing: " + ", ".join(missing) if missing
                   else "no CinC true alarms" if not have_cinc else "step 1 did not pass")
            lines.append(f"  -> not judged ({why})")
            passed[key] = None
        else:
            passed[key] = bool(all(checks))
            lines.append("  -> " + (yes if passed[key] else no))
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
        print(f"no {e}: the selections of beat_check_more.py, memory_trust_eval.py and memory_carry_eval.py say which "
              "patients are not new. Run them first:\n"
              "  caffeinate -i python experiments/beat_check_more.py --download-only\n"
              "  caffeinate -i python experiments/memory_trust_eval.py --download-only\n"
              "  caffeinate -i python experiments/memory_carry_eval.py --download-only")
        return 1
    except BM.Transient as e:
        print(f"PhysioNet could not be reached ({e}). What was fetched is kept; run the same command again.")
        return 1
    size = sum(f.stat().st_size for p in sel["accepted"]
               for f in (a.extra / "icentia11k" / BM.rel(p)).parent.glob(f"{p}_s00.*"))
    print(f"  new Icentia11k patients: {len(sel['accepted'])} of {n_ic} ({size / 1e6:.0f} MB in {a.extra}), after "
          f"the {sel['left_out']} the three earlier runs took or skipped; skipped "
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
    print("\nTHE PATIENT'S OWN P WAVE KEPT OUT OF THE BEATS, ALONE AND WITH THE MEMORY THAT GOES ON\n"
          + "\n".join(lines))
    if notes:
        print("  records not run: " + "; ".join(notes))
    a.out.mkdir(parents=True, exist_ok=True)
    pools = {tag: pooled(per, tag) for tag, _ in SOURCES}
    (a.out / OUT_FILE).write_text(json.dumps(
        {"lines": lines, "passed": passed, "judged": judged, "beat_ckpt": str(a.beat_ckpt),
         "beat_caches_here": cache_files, "icentia_new": sel["accepted"], "icentia_skipped": sel["skipped"],
         "edb": src["edb"], "fantasia": src["fantasia"], "pooled": pools, "cinc": pooled_cinc(per),
         "synthetic": syn, "records": per, "notes": notes}, indent=1, default=float))
    print(f"\n{time.time() - t0:.0f} s; results in {a.out / OUT_FILE}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
