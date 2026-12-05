"""The beat model before brady and pause alerts: do false alerts drop without losing a true one?

    caffeinate -i python experiments/beat_check_eval.py
    python experiments/beat_check_eval.py --sel 3 --conf 3 --nsrdb 1      # a quick look, not judged

Why. 86% of the false rate alerts come from beats our detector missed (rate_alert_why.py). No published
detector misses fewer without losing a true alarm that experts labelled (detector_compare.py, fourth run), and a
second detector's agreement (bSQI with gqrs, bsqi_check.py) failed its bar. The beat model is a detector of its
own: it marks every QRS it sees (QRS F1 0.996 on its val patients, beat model v3), and it already runs in the
app on every beat window. Insertable cardiac monitors add a second look before an alert is sent (Medtronic's
AccuRhythm AI, a cloud filter of pause and AF alerts: Cocchiara et al., Heart 2025), and a multi-vendor study
traced one device's false bradycardia alerts and another's false pause alerts mostly to undersensing (Kamsani et
al., JACC Clin Electrophysiol 2026). This asks, by measurement, whether the beat model sees the beats ours missed
without seeing beats where there are none. Nothing new is trained.

The beat model's beats, as the app gets them (fixed before running)
    The segmenter (--beat-ckpt) on every 20 s beat window, one every 10 s (config.WINDOW_STRIDE_SEC["beat"]),
    each window normalised on its own (inference.pipeline), only where the device had signal; only windows the
    gate passes at the morphology line (the mean P(usable) of its four 5 s blocks at GATE_MIN_P["morphology"]),
    as the app calls on_beats with usable; a beat at the centre of its region, any class
    (train_beat.mask_to_events); a beat within BEAT_DEDUP_SEC of the one kept before it dropped, as
    decision_layer.on_beats does. Then ours's two steps, as detector_compare.py gives every other detector: R at
    the largest 5-18 Hz band-passed value within 75 ms, and only beats over the EC13 floor (0.15 mV peak to
    valley).

The rule (fixed before running)
    In each 40 s rate window that the beat model covered whole (every sample inside an analysed 20 s window),
    the rate engine's own rules run on the beat model's beats there (eval_rules_holter.reference_report, as on
    the labels). Ours's brady findings are kept only when those beats give a brady finding too; ours's pause
    only when they give a pause or an asystole. A window the beat model did not cover whole keeps every finding
    (no evidence against them). Tachycardia and fast-narrow are untouched, nothing is ever added, and no
    threshold is new: the windows, the gate line, the dedup, the floor and the rules are the app's.
        beat_check       asystole is never checked: a critical alert is not held. The one judged.
        beat_check_asys  asystole checked as pause is. Reported, not judged.
    A held finding works as the gate's rejection does for rate findings: the window counts as one without it,
    so an alert in progress can end and a later one start.

The data (no test split), as bsqi_check.py
    CinC 2015: the asystole, extreme bradycardia and extreme tachycardia alarms that experts labelled true or
    false (the 40 s windows ending in the 50 s before the alarm, the preferred lead); the beat model on the
    300 s before the alarm, with the gate as in the app.
    Icentia11k: run 2's 60 patients and run 3's 60 patients (first record each), and NSRDB train and val (40 s
    windows every 2.5 s, the quality gate as deployed, leads on). A false alert is an engine alert that no
    labelled alert of its family matches within 30 s.
    Patients the beat model learnt from: those in its training cache (data/cache/beat_train.npz, its patient
    field) or, without that file, every train-split patient (a superset). They are reported apart; the bars on
    Icentia11k and NSRDB count only the others.
    Synthetic, as bsqi_check.py (clean ECG at 30 and 35 bpm, a 4 s pause, an 8 s gap, sensor noise only, pacing
    pulses, standstill P waves), with the beat model on every window and no gate: the harder case.

Pass (fixed before running), all must hold, for beat_check:
    the beat model ran on every record without an error;
    CinC 2015: not fewer true alarms raised than ours alone, for each type;
    synthetic: every brady or absence finding of the right family that ours gives is kept;
    run 2's patients and run 3's patients the beat model did not learn from, each: fewer false alerts per 24 h
    than ours alone;
    NSRDB records the beat model did not learn from: false alerts per 24 h not higher by more than 0.1 (our
    margin, as in bar D1).
    Reported, not judged: the patients the beat model learnt from; beat_check_asys on all of it; how much of the
    time a brady or pause finding was held.
    PASS: worth building into the app; that is a separate step (the decision layer keeps the beat model's beats
    and checks each brady and pause finding against them; Dart). FAIL: the app stays as it is, and the next step
    is a model trained for this.

Reads only; writes checkpoints/beat_check/beat_check_eval.json (--out).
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

import bsqi_check as B  # noqa: E402
import detector_compare as D  # noqa: E402
import patient_size_eval as PS  # noqa: E402
import rate_alert_why as W  # noqa: E402
import rate_gate_eval as RG  # noqa: E402
import size05_real_eval as S5  # noqa: E402

from munji_ai import config as C  # noqa: E402

FS = C.TARGET_FS
OUT = Path("checkpoints/beat_check")
OUT_FILE = "beat_check_eval.json"
BEAT_CKPT = Path("checkpoints/beat_segmenter.pt")
OURS, CHECK, CHECK_ASYS = "ours", "beat_check", "beat_check_asys"
CANDS = (OURS, CHECK, CHECK_ASYS)
BATCH = 64
_SEG: dict = {}


# ------------------------------------------------------------------ the beat model's beats
def segmenter(ckpt):
    """The beat segmenter from its checkpoint, loaded once per process."""
    key = str(ckpt)
    if key not in _SEG:
        import torch

        from munji_ai.models.beat_segmenter import build

        blob = torch.load(ckpt, map_location="cpu", weights_only=False)
        model = build()
        model.load_state_dict(blob["state_dict"])
        model.eval()
        _SEG[key] = model
    return _SEG[key]


def beat_windows(n: int, p5=None, valid=None) -> list:
    """Starts of the 20 s beat windows the app analyses: one every 10 s, the device had signal all through, and
    the gate passes it at the morphology line (no gate: every window)."""
    blen, stride = C.window_samples("beat"), int(round(C.WINDOW_STRIDE_SEC["beat"] * FS))
    blk = C.window_samples("quality")
    need = blen // blk
    out = []
    for s in range(0, n - blen + 1, stride):
        if valid is not None and not np.asarray(valid[s:s + blen], bool).all():
            continue
        if p5 is not None:
            seg = np.asarray(p5)[s // blk:s // blk + need]
            if seg.size < need or float(seg.mean()) < C.GATE_MIN_P["morphology"]:
                continue
        out.append(s)
    return out


def beat_model_beats(x: np.ndarray, p5=None, valid=None, model=None) -> tuple:
    """(beats, covered, errors) over a whole signal: the beat model's beats as the app gets them, placed and
    floored as ours; covered marks every sample inside an analysed window. A batch that fails is reported and
    left uncovered."""
    import torch

    from munji_ai.data.preprocess import normalize
    from munji_ai.models.beat_segmenter import clean_mask
    from munji_ai.train.train_beat import mask_to_events

    x = np.asarray(x, float)
    n, blen = len(x), C.window_samples("beat")
    starts = beat_windows(n, p5, valid)
    covered = np.zeros(n, bool)
    found, errors = [], []
    for i in range(0, len(starts), BATCH):
        chunk = starts[i:i + BATCH]
        try:
            xb = np.stack([normalize(x[s:s + blen]) for s in chunk]).astype(np.float32)
            with torch.no_grad():
                masks = clean_mask(model(torch.from_numpy(xb)).argmax(dim=1).cpu().numpy())
        except Exception as e:                                   # report, do not stop the run
            errors.append(f"{chunk[0] / FS:.0f} s: {type(e).__name__}: {str(e)[:80]}")
            continue
        for s, m in zip(chunk, masks):
            covered[s:s + blen] = True
            found += [s + int(pos) for pos, _ in mask_to_events(np.asarray(m))]
    kept, last = [], -np.inf
    for b in sorted(found):
        if b > last + C.BEAT_DEDUP_SEC * FS:
            kept.append(b)
            last = b
    return D.place_and_floor(x, np.asarray(kept, np.int64)), covered, errors


# ------------------------------------------------------------------ the rule
def checked(rep, bm_rep, asystole: bool):
    """Ours's report with each brady finding the beat model's beats do not give, and each pause (asystole too
    when asked) they give no absence for, dropped. Everything else as it was."""
    have = {f.family for f in bm_rep.findings}
    keep = []
    for f in rep.findings:
        if f.family == "brady" and "brady" not in have:
            continue
        if (f.kind == "pause" or (asystole and f.kind == "asystole")) and "absence" not in have:
            continue
        keep.append(f)
    return dataclasses.replace(rep, findings=keep)


def reports(x: np.ndarray, bm, whole: bool) -> dict:
    """Each candidate's report on one window; bm: the beat model's beats in it, from its start; whole: the beat
    model covered the window whole."""
    from munji_ai.eval.eval_rules_holter import reference_report
    from munji_ai.rules import rate_engine as R

    rep = R.analyse(np.asarray(x, float), FS)
    if not whole:
        return {c: rep for c in CANDS}
    bm_rep = reference_report(np.asarray(bm, np.int64), 0, len(x))
    return {OURS: rep, CHECK: checked(rep, bm_rep, False), CHECK_ASYS: checked(rep, bm_rep, True)}


# ------------------------------------------------------------------ the alerts
def alert_run(sig, beats, skip, p5, bm, covered) -> dict:
    """Labelled alerts once, and each candidate's alerts, window by window, as bsqi_check.alert_pair (the gate
    as deployed, leads on)."""
    from munji_ai.decision.decision_layer import DecisionLayer
    from munji_ai.eval.eval_rules_holter import FAMILY_OF, reference_report
    from munji_ai.rules import rate_engine as R

    import gate_rule_eval as G

    win, step = int(C.RULES_WINDOW_SEC * FS), int(C.RULES_STRIDE_SEC * FS)
    cum = np.concatenate([[0], np.cumsum(skip)])
    cov = np.concatenate([[0], np.cumsum(~np.asarray(covered, bool))])
    bm = np.sort(np.asarray(bm, np.int64))
    dl_ref, dls = DecisionLayer(), {c: DecisionLayer() for c in CANDS}
    eng, ref = {c: [] for c in CANDS}, []
    used = whole_n = 0
    held = Counter()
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
        whole = cov[s + win] - cov[s] == 0
        whole_n += whole
        inside = bm[np.searchsorted(bm, s):np.searchsorted(bm, s + win)] - s
        reps = reports(sig[s:s + win], inside, whole)
        for c in CANDS:
            held[c] += int(len(reps[c].findings) < len(reps[OURS].findings))
            eng[c] += [(t, FAMILY_OF[a.kind]) for a in dls[c].on_rate(t, reps[c], usable=ok, lead_off=False)
                       if a.severity != "info"]
    return {"ref": ref, "eng": eng, "used": used, "whole": whole_n, "held": dict(held)}


def holter_job(args: tuple) -> tuple:
    """One Icentia11k or NSRDB record: false alerts, ours alone and with each check."""
    tag, ds, name, raw, gate_ckpt, beat_ckpt = args
    try:
        from munji_ai.eval import eval_rules_holter as H

        sig, beats, skip = W.load(name, raw, ds)
        valid = ~H.missing_mask(ds, name, raw, len(sig))
        p5 = RG.gate_blocks(gate_ckpt, sig)
        bm, covered, errors = beat_model_beats(sig, p5, valid, segmenter(beat_ckpt))
        run = alert_run(sig, beats, skip, p5, bm, covered)
        out = {"hours": run["used"] * C.RULES_STRIDE_SEC / 3600.0, "windows": run["used"], "whole": run["whole"],
               "held": run["held"], "labelled": len(run["ref"]), "errors": errors, "cand": {}}
        for c in CANDS:
            eng = run["eng"][c]
            false = [f for t, f in eng if not W.matched(t, f, run["ref"])]
            out["cand"][c] = {"false": dict(Counter(false)), "eng": len(eng),
                              "caught": int(sum(W.matched(t, f, eng) for t, f in run["ref"]))}
        return tag, name, out, ""
    except Exception as e:                                       # report, do not stop the run
        return tag, name, None, f"{type(e).__name__}: {e}"


def cinc_job(args: tuple) -> tuple:
    """One CinC 2015 record: whether the alarm's finding is raised before it, ours alone and with each check
    (the signal and windows as bsqi_check.cinc_job; the beat model on the 300 s before the alarm)."""
    path, gate_ckpt, beat_ckpt = args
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
        p5 = RG.gate_blocks(gate_ckpt, x)
        bm, covered, errors = beat_model_beats(x, p5, valid, segmenter(beat_ckpt))
        win, step = int(C.RULES_WINDOW_SEC * FS), int(C.RULES_STRIDE_SEC * FS)
        lo = int((D.CINC_BEFORE_SEC - E.LOOKBACK_SEC) * FS)
        raised, n, whole_n = {c: False for c in CANDS}, 0, 0
        for s in range(lo, len(x) - win + 1, step):
            whole = bool(covered[s:s + win].all())
            reps = reports(x[s:s + win], bm[(bm >= s) & (bm < s + win)] - s, whole)
            n, whole_n = n + 1, whole_n + whole
            for c in CANDS:
                raised[c] |= bool(reps[c].kinds() & E.ALARMS[kind])
        return "cinc", path.stem, {"kind": kind, "true": bool(label), "lead": rec.sig_name[ch], "raised": raised,
                                   "windows": n, "whole": whole_n, "errors": errors}, ""
    except Exception as e:                                       # report, do not stop the run
        return "cinc", path.stem, None, f"{type(e).__name__}: {e}"


# ------------------------------------------------------------------ synthetic
def synthetic(model) -> dict:
    """Each case: the findings of the right family each candidate gives (the beat model on every window, no
    gate)."""
    from munji_ai.rules import rate_engine as R

    out = {}
    for name, x, right in B.synthetic_cases():
        bm, covered, errors = beat_model_beats(x, None, None, model)
        reps = reports(x, bm, bool(covered.all()))
        out[name] = {"right": right, "whole": bool(covered.all()), "errors": errors, "beat_model_beats": int(len(bm)),
                     **{c: sorted(k for k in reps[c].kinds() if R.KINDS[k][0] == right) for c in CANDS}}
    return out


def lost_synthetic(syn: dict, cand: str = CHECK) -> list:
    return [n for n, r in syn.items() if r[OURS] and r[cand] != r[OURS]]


# ------------------------------------------------------------------ who the beat model learnt from
def learnt_patients(splits_file=None, cache_dir=None) -> tuple:
    """(patients, source): the beat model's training patients, from its training cache, or every train-split
    patient when that file is not here."""
    from munji_ai.data import splits as S

    p = Path(cache_dir or C.CACHE_DIR) / "beat_train.npz"
    if p.exists():
        with np.load(p, allow_pickle=False) as d:
            return {str(v) for v in d["patient"]}, f"{p} (its patient field)"
    manifest = S.load(splits_file)
    return {e["patient"] for e in manifest.values() if e["split"] == "train"}, "every train-split patient (no cache)"


def learnt_records(names: list, ds: str, patients: set, splits_file=None) -> set:
    """Which of these records belong to a patient the beat model learnt from."""
    from munji_ai.data import splits as S

    manifest = S.load(splits_file)
    return {n for n in names if manifest.get(f"{ds}/{n}", {}).get("patient") in patients}


# ------------------------------------------------------------------ pooled
def pooled_cinc(per: dict) -> dict:
    recs = {k.split("/", 1)[1]: r for k, r in per.items() if k.startswith("cinc/")}
    out = {"records": len(recs), "errors": sum(len(r["errors"]) for r in recs.values())}
    for kind in D.CINC_KINDS:
        mine = {n: r for n, r in recs.items() if r["kind"] == kind}
        out[kind] = {"true": sum(r["true"] for r in mine.values()), "false": sum(not r["true"] for r in mine.values())}
        for c in CANDS:
            out[kind][c] = {"on_true": sum(r["raised"][c] for r in mine.values() if r["true"]),
                            "on_false": sum(r["raised"][c] for r in mine.values() if not r["true"]),
                            "lost_true": sorted(n for n, r in mine.items() if r["true"] and r["raised"][OURS]
                                                and not r["raised"][c])}
    return out


def pooled_alerts(per: dict, tag: str, learnt=None) -> dict:
    """Pooled over a tag's records; learnt: True or False keeps only the records whose patient the beat model
    learnt from, or did not; None keeps all."""
    recs = [r for k, r in per.items() if k.startswith(tag + "/")
            and (learnt is None or bool(r.get("learnt")) == learnt)]
    hours = sum(r["hours"] for r in recs)
    windows = sum(r["windows"] for r in recs)
    out = {"records": len(recs), "hours": hours, "labelled": sum(r["labelled"] for r in recs),
           "errors": sum(len(r["errors"]) for r in recs),
           "whole_share": sum(r["whole"] for r in recs) / windows if windows else float("nan")}
    for c in CANDS:
        fam = sum((Counter(r["cand"][c]["false"]) for r in recs), Counter())
        false = sum(fam.values())
        out[c] = {"false": false, "false_24h": false * 24.0 / hours if hours else float("nan"),
                  "by_family": dict(fam), "caught": sum(r["cand"][c]["caught"] for r in recs),
                  "held_share": sum(r["held"].get(c, 0) for r in recs) / windows if windows else float("nan")}
    return out


# ------------------------------------------------------------------ the verdict
def _alert_lines(p: dict, label: str) -> list:
    a, b, z = p[OURS], p[CHECK], p[CHECK_ASYS]
    return [f"{label}: {p['records']} records, {p['hours']:.0f} h",
            f"  false per 24 h {a['false_24h']:.2f} -> {b['false_24h']:.2f}   by family {a['by_family']} -> "
            f"{b['by_family']}",
            f"  (reported) asystole checked too: {z['false_24h']:.2f} {z['by_family']}; a brady or pause finding held "
            f"in {100 * b['held_share']:.1f}% of the windows; covered whole {100 * p['whole_share']:.1f}%; labelled "
            f"alerts matched {a['caught']} -> {b['caught']} (asystole checked {z['caught']}) of {p['labelled']}"]


def verdict(per: dict, syn: dict, full: bool) -> tuple:
    """(lines, passed): the rule fixed before running. passed is None when not judged."""
    lines, checks = [], []
    cinc = pooled_cinc(per)
    lines.append(f"CinC 2015, alarms experts labelled ({cinc['records']} records), raised: ours alone -> with the "
                 f"beat model check (asystole checked too)")
    have_cinc = False
    for kind in D.CINC_KINDS:
        k = cinc[kind]
        if not (k["true"] or k["false"]):
            continue
        have_cinc = have_cinc or k["true"] > 0
        ok = k[CHECK]["on_true"] >= k[OURS]["on_true"]
        checks.append(ok)
        lines.append(f"  {kind:<12s} true {k[OURS]['on_true']:3d} -> {k[CHECK]['on_true']:3d} "
                     f"({k[CHECK_ASYS]['on_true']:3d}) of {k['true']:3d}   false {k[OURS]['on_false']:3d} -> "
                     f"{k[CHECK]['on_false']:3d} ({k[CHECK_ASYS]['on_false']:3d}) of {k['false']:3d}   "
                     + ("ok" if ok else "TRUE ALARMS LOST: " + ", ".join(k[CHECK]["lost_true"]))
                     + (f"   (asystole checked loses: {', '.join(k[CHECK_ASYS]['lost_true'])})"
                        if k[CHECK_ASYS]["lost_true"] else ""))
    if not have_cinc:
        lines.append("  no CinC 2015 true alarms: safety not checked")
    lost, lost_a = lost_synthetic(syn), lost_synthetic(syn, CHECK_ASYS)
    right = sum(1 for r in syn.values() if r[OURS])
    checks.append(not lost)
    lines.append(f"Synthetic, right answers ours gives: {right} windows, kept {right - len(lost)}"
                 + ("   ok" if not lost else "   LOST: " + ", ".join(lost))
                 + (f"   (asystole checked loses: {', '.join(lost_a)})" if lost_a else ""))
    missing = []
    for tag, label in (("sel", "Icentia11k, run 2's patients"), ("conf", "Icentia11k, run 3's patients"),
                       ("nsrdb", "NSRDB train and val")):
        p = pooled_alerts(per, tag, learnt=False)
        seen = pooled_alerts(per, tag, learnt=True)
        if not p["records"]:
            missing.append(label + " (not learnt from)")
        else:
            a, b = p[OURS], p[CHECK]
            ok = (b["false_24h"] <= a["false_24h"] + PS.FALSE_MARGIN if tag == "nsrdb"
                  else b["false_24h"] < a["false_24h"])
            checks.append(ok)
            lines += _alert_lines(p, label + ", the beat model did not learn from them")
            lines[-2] += "   " + ("ok" if ok else ("HIGHER" if tag == "nsrdb" else "NOT LOWER"))
        if seen["records"]:
            lines += [f"  (reported) {ln.strip()}" for ln in _alert_lines(seen, label + ", the beat model learnt "
                                                                                "from them")[:2]]
    errors = cinc["errors"] + sum(pooled_alerts(per, t)["errors"] for t in ("sel", "conf", "nsrdb"))
    errors += sum(len(r.get("errors", [])) for r in syn.values())
    checks.append(errors == 0)
    lines.append(f"beat model errors: {errors}")
    if not full or missing or not have_cinc:
        why = "a quick look" if not full else "missing: " + ", ".join(missing) if missing else "no CinC true alarms"
        lines.append(f"-> not judged ({why})")
        return lines, None
    passed = bool(all(checks))
    lines.append("-> " + ("PASS: the beat model check cuts false alerts and loses no true alarm" if passed
                          else "FAIL: the app stays as it is"))
    return lines, passed


# ------------------------------------------------------------------ running
def run_jobs(fn_name: str, jobs: list, workers: int, per: dict, notes: list, t0: float) -> None:
    import beat_check_eval as M                              # by module name, so spawned workers find it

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
    ap.add_argument("--cache-dir", type=Path, default=None, help="where beat_train.npz is (default: config.CACHE_DIR)")
    ap.add_argument("--gate-ckpt", type=Path, default=Path("checkpoints/quality_gate.pt"))
    ap.add_argument("--beat-ckpt", type=Path, default=BEAT_CKPT)
    ap.add_argument("--cinc", type=Path, default=D.CINC_DIR,
                    help="the folder CinC 2015's training.zip is unpacked in (its .hea files are found inside)")
    ap.add_argument("--sel", type=int, default=-1, help="how many of run 2's patients (-1: all)")
    ap.add_argument("--conf", type=int, default=-1, help="how many of run 3's patients (-1: all)")
    ap.add_argument("--nsrdb", type=int, default=-1, help="how many NSRDB records (-1: all train and val)")
    ap.add_argument("--workers", type=int, default=max(1, min(4, (os.cpu_count() or 2) - 1)))
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args(argv)

    for p, what in ((a.gate_ckpt, "quality gate"), (a.beat_ckpt, "beat model")):
        if not p.exists():
            print(f"no {what} at {p}")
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

    t0 = time.time()
    nsrdb, sel, conf, left_out = D.holter_records(a.splits_file, a.sel, a.conf)
    nsrdb = nsrdb[:a.nsrdb] if a.nsrdb >= 0 else nsrdb
    full = (a.sel == -1 and a.conf == -1 and a.nsrdb == -1
            and len(sel) == D.SEL_FROM[2] and len(conf) == D.CONF_FROM[2])
    patients, source = learnt_patients(a.splits_file, a.cache_dir)
    learnt = (learnt_records(sel + conf, "icentia11k", patients, a.splits_file)
              | learnt_records(nsrdb, "nsrdb", patients, a.splits_file))
    print(f"  Icentia11k {len(sel)} (run 2) + {len(conf)} (run 3); NSRDB {len(nsrdb)}; CinC 2015 {len(cinc)}; "
          f"{a.workers} workers" + (f"; left out: {', '.join(left_out)}" if left_out else ""), flush=True)
    print(f"  the beat model learnt from {len(learnt)} of these records ({source})", flush=True)
    syn = synthetic(segmenter(a.beat_ckpt))
    per, notes = {}, []
    run_jobs("cinc_job", [(str(p), a.gate_ckpt, a.beat_ckpt) for p in cinc], a.workers, per, notes, t0)
    jobs = ([("sel", "icentia11k", n, a.raw, a.gate_ckpt, a.beat_ckpt) for n in sel]
            + [("conf", "icentia11k", n, a.raw, a.gate_ckpt, a.beat_ckpt) for n in conf]
            + [("nsrdb", "nsrdb", n, a.raw, a.gate_ckpt, a.beat_ckpt) for n in nsrdb])
    run_jobs("holter_job", jobs, a.workers, per, notes, t0)
    for k, r in per.items():
        if not k.startswith("cinc/"):
            r["learnt"] = k.split("/", 1)[1] in learnt
    lines, passed = verdict(per, syn, full)
    print("\nTHE BEAT MODEL BEFORE BRADY AND PAUSE ALERTS\n" + "\n".join(lines))
    if notes:
        print("  records not run: " + "; ".join(notes))
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / OUT_FILE).write_text(json.dumps(
        {"lines": lines, "passed": passed, "full": full, "learnt_source": source, "learnt": sorted(learnt),
         "beat_ckpt": str(a.beat_ckpt), "selection": sel, "confirmation": conf, "nsrdb": nsrdb,
         "synthetic": syn, "records": per, "notes": notes},
        indent=1, default=float))
    print(f"\n{time.time() - t0:.0f} s; results in {a.out / OUT_FILE}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
