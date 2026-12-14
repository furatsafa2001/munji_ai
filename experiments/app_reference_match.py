"""Does the app reference give the results we already have? Step 3 of the single reference (14 December 2026).

    python experiments/app_reference_match.py --part models          # seconds: are the checkpoints the app's?
    python experiments/app_reference_match.py --part golden          # seconds: the repo's golden file only
    caffeinate -i python experiments/app_reference_match.py          # all three parts (the records take a while)
    python experiments/app_reference_match.py --part records --cinc 20 --icentia 2 --edb 1 --fantasia 1  # not judged
    python experiments/app_reference_match.py --models tflite        # the files the app ships

Why. The reference (munji_ai/inference/app_reference.py) runs the app's whole path. Two older pieces already pin
parts of it on real signal: the beat path's golden file, which the Dart port is checked against, and
experiments/beat_check_app.py, which replayed the rate engine and the beat check through the decision layer the way
the app feeds it. If the reference is right, it gives what they give. Nothing is trained or tuned.

Part 0: the models (added before the first full run, after part 1 had run here with the TFLite files: below). The
reference runs whatever checkpoints are on the machine, and a golden file made with another checkpoint than the one a
TFLite file was converted from cannot be matched by the app. For each of the six networks:
    M1 the local checkpoint is the one its export recorded (app_reference.checkpoint_check): its SHA-256
       (exports/<model>.json "checkpoint"), or for RhythmNet and ShockableNet, whose exports record no SHA-256, the
       epoch of the export's "training" record and ShockableNet's threshold
    M2 the model as loaded (load_models) gives its own golden file (exports/<model>_golden.json, made from the
       exported model): every output within 1e-4 of "expected"; the beat model's mask in every window the expected
       mask, but for at most one sample (a near tie)
Part 1 passing on checkpoints that fail part 0 means the golden file was made with a model the app does not ship.
Expected on the machine that made the golden file (written before part 0 ran there): the beat checkpoint fails M1 and
M2, and the other five models pass.
Found there (14 December, torch): the beat checkpoint failed M1 and M2, as expected: it is v2 (epoch 12, val beat F1
0.882), its masks up to 223 samples off. ShockableNet failed M2 too (outputs up to 0.34 off), not expected: the
reference loaded checkpoints/shockable_final, an older ShockableNet (epoch 8), not the app's
checkpoints/shockable_final_aha (epoch 14; docs/tremor_stress.md, run 4). A path error in the reference, fixed after
that run, when M1 also began to compare RhythmNet's and ShockableNet's epoch (it had said "not recorded" for both).
load_models now refuses checkpoints that fail M1. Part 1 passed all six cases there, on that v2 beat model: the
golden file was made with v2.

Part 1: the golden file (exports/beat_path_raw_golden.json, made 14 December on the app filter). Its 6 cases (70 s of
raw Icentia11k validation signal each, and one of zeros) through the reference, compared with the file's own
tolerances:
    G1 the filtered signal within 1e-6 mV of model_path_mv
    G2 every 5 s block's P(usable) within 1e-4 of p_usable
    G3 every 20 s beat window analysed or not as the file has it passed, except one marked near_line
    G4 every window analysed by both: the file's beats, sample and class, except a window whose min_argmax_margin is
       under 1e-3 (two classes nearly tie at some sample)

Part 2: beat_check_app.py's records, as it picks and reads them (no test split): every CinC 2015 record with an
asystole, extreme bradycardia or extreme tachycardia alarm (its 300 s before the alarm), the first 20 new Icentia11k
patients of beat_check_more.py's selection, the first 10 EDB and 10 Fantasia records. Each stretch of 120 s or more
with no sample to skip is a wear of its own: beat_check_app.py sends a window that holds a missing, dropped or
unlabelled sample as incomplete, and the reference has no missing samples yet. The raw signal (wfdb, 250 Hz, not
filtered) goes into the reference set up as beat_check_app.py measured: the real gate and beat model, the rate engine
without the P wave (the replay came before the P-wave check), ShockableNet and RhythmNet silent and the comparator
calling every beat alike (the replay has no VF/VT, AF or WCT input), the leads on. Then:
    R1 stages: the replay's own gate scores (eval_rules_holter.Gate, in its batches) and beat model
       (beat_check_app.window_centres, in its batches) on the reference's filtered signal: P(usable) within 1e-4 in
       every block; every beat window analysed or not as in the reference, except one whose mean P(usable) is within
       1e-3 of the line; every window analysed by both with the same beats
    R2 decisions: the replay's app path (beat_check_app.app_alerts, with the app's own decision config as
       tachy_check_app.py runs it) on the reference's own gate scores, beat windows and the rate engine's reports
       (beat_check_app.rate_reports): its alerts and the reference's brady, absence and tachycardia alerts the same,
       kind, window time and delay, except a rate warning the reference did not send because a WCT episode it had
       opened from the beat model was open then (the decision layer's priority hold; listed)
    R3 end to end (reported): the replay's app path on its own gate and beat model outputs against the reference
Expected (fixed before running): every check holds. The reference calls the same functions in the same order, so
the only room for a difference is float32 work done in other batch sizes (the tolerances above) and the priority
hold (R2), which needs a WCT the beat model rarely gives (0 false WCT per 24 h, docs/alerts.md).
Found on the first run of part 1 here (14 December, --models tflite): G1 to G3 held on all six cases (the filter
5e-8 mV apart, P(usable) 6e-7), and the beats differed in all 28 passed windows: 8 with another number of beats, and
in the other 20, 288 of their 472 beats 1 to 5 samples apart and 14 of another class. raw_golden.run_case, the code
that made the file, gives the reference's beats with the same TFLite files in all 28 windows, and each TFLite file
gives its own golden file (exports/<model>_golden.json: outputs within 8e-7, the beat masks equal in 30 of 30
windows). The file was made 14 December from the local checkpoints, without the TFLite check (its "tflite_check"); on
11 December the TFLite check had passed on all six cases (commit b191583; that file's checkpoint paths are Windows
paths, the 14 December file's are not, so the two were made on different machines). So the beat-path golden file was
made with another beat model than the one the app ships; part 0 says which.

Result (14 December 2026, Safa's Mac, torch, the exported checkpoints, after the golden file was made again with beat
model v3 and its TFLite check; 1,318 s): FAIL as written, on one beat window; every alert the same.
    part 0   all six checkpoints the export's (M1), each model within 5.7e-7 of its golden file, the beat masks equal
    part 1   G1 to G4 on all six cases (the filter 5.0e-8 mV apart, P(usable) 5.7e-7)
    part 2   CinC 2015 336 records (335 stretches, 27.6 h), Icentia11k new patients 20 (30 stretches, 23.2 h), EDB 10
             (20.0 h), Fantasia 10 (12 stretches, 20.1 h); left out the same 15 CinC records as every earlier run (no
             signal in the 50 s before the alarm), no record failed with an error
      R2     the same alerts, kind, window time and delay, on every stretch: CinC 206 and 206, Icentia11k 23, EDB 8,
             Fantasia 0; none held by a WCT
      R3     the same, end to end
      R1     P(usable) within 6.0e-7 everywhere and no beat window analysed otherwise; the same beats in all 22,732
             windows of Icentia11k, EDB and Fantasia and in 9,604 of CinC's 9,605. In the other (cinc/b841l, the window
             from 250 s) one beat is a sample apart (67011 against 67012). experiments/app_reference_r1_why.py: the same
             input bit for bit, and one sample whose two top classes tie within 1.5e-7 (logits 3.4e-6) flips when the
             window runs in the replay's batch of 29 instead of alone. G4 excuses such a tie; R1 as written does not,
             so R1 fails as written. Not a wiring fault: the reference is not changed.

PASS: M1 and M2 for every model, G1 to G4 on every case, R1 and R2 on every stretch, and no record failed with an
error (a record the reference cannot take, such as one not at 250 Hz or with no rate alarm, is left out and named,
as beat_check_app.py does).
FAIL: the differences are listed. A difference in the reference is fixed before step 4; one in the models or the
golden file is settled first (the checkpoint the export recorded, the golden file made again with its TFLite check).

Reads only; writes runs/app_reference_match.json (--out).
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

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "experiments")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from munji_ai import config as C  # noqa: E402

FS = C.TARGET_FS
OUT = Path("runs/app_reference_match.json")
GOLDEN = ROOT / "exports" / "beat_path_raw_golden.json"
MIN_STRETCH_SEC = 120.0
P_TOL = 1e-4
FILTER_TOL = 1e-6
NEAR = 1e-3
RATE_FAMILIES = ("brady", "absence", "tachy")


# ------------------------------------------------------------------ the models
def quiet(models):
    """The reference's models as beat_check_app.py measured: the real gate and beat model, ShockableNet and RhythmNet
    silent, the comparator calling every beat alike, no namer."""
    return dataclasses.replace(
        models, shockable=lambda X, at=None: np.zeros(len(X)),
        rhythm=lambda X, at=None: np.tile([1.0, 0.0, 0.0], (len(X), 1)),
        comparator=lambda X, at=None: np.zeros(len(X)), namer=None, backend=models.backend + ", quiet")


_MODELS: dict = {}


def models_for(backend: str, checkpoints: Path, exports: Path):
    key = (backend, str(checkpoints), str(exports))
    if key not in _MODELS:
        from munji_ai.inference.app_reference import load_models
        # check=False: part 0 reports checkpoints that are not the app's; the verdict fails on them
        _MODELS[key] = load_models(backend, checkpoints, exports, check=False)
    return _MODELS[key]


# ------------------------------------------------------------------ part 0: the models
OUT_TOL = 1e-4


def models_part(models, backend: str, checkpoints: Path, exports: Path) -> dict:
    """M1 and M2 for each of the six networks (module docstring)."""
    from munji_ai.inference.app_reference import EXPORT_NAMES, checkpoint_check

    rows = []
    for key, name in EXPORT_NAMES.items():
        gold = json.loads((exports / f"{name}_golden.json").read_text())
        if backend == "torch":
            m1, what = checkpoint_check(key, checkpoints, exports)
        else:
            m1, what = None, "the TFLite file itself"
        fn = getattr(models, key)
        if key == "beat":
            worst = 0
            for c in gold["cases"]:
                y = np.asarray(fn(np.asarray(c["input"], np.float32)[None]))[0]
                worst = max(worst, int(np.sum(np.argmax(y, -1) != np.asarray(c["expected_mask"]))))
            m2, size = worst <= 1, f"at most {worst} sample(s) of a mask off"
        else:
            diff = 0.0
            for c in gold["cases"]:
                y = np.asarray(fn(np.asarray(c["input"], np.float32)[None]), np.float64).reshape(-1)
                diff = max(diff, float(np.max(np.abs(y - np.asarray(c["expected"], np.float64).reshape(-1)))))
            m2, size = diff <= OUT_TOL, f"outputs at most {diff:.1e} off"
        rows.append({"model": key, "checkpoint": what, "M1": m1, "M2": m2, "golden_cases": len(gold["cases"]),
                     "detail": size})
    return {"backend": backend, "rows": rows,
            "pass": all(r["M2"] and r["M1"] is not False for r in rows)}


# ------------------------------------------------------------------ part 1: the golden file
def trace_of(ref, stage: str) -> list:
    return [e for e in ref.trace if e["stage"] == stage]


def golden_case(case: dict, models) -> dict:
    from munji_ai.inference.app_reference import BEAT_LEN, run

    raw = np.asarray(case["raw_mv"], np.float64)
    ref = run(raw, models, lead_off=np.zeros(raw.size, bool), trace=True)
    x = ref._x.a[:ref._x.n]
    d_filter = float(np.max(np.abs(x - np.asarray(case["model_path_mv"])))) if x.size else 0.0
    p = np.array([e["p"] for e in trace_of(ref, "gate")])
    want = np.asarray(case["p_usable"], np.float64)
    d_p = float(np.max(np.abs(p - want))) if p.size == want.size and p.size else float("inf")
    mine = {int(round(e["t"] * FS)) - BEAT_LEN: e for e in trace_of(ref, "beat")}
    passed_bad, beats_bad, near, ties = [], [], 0, 0
    for w in case["windows"]:
        e = mine.get(int(w["start"]))
        if e is None:
            passed_bad.append(int(w["start"]))
            continue
        if e["usable"] != w["passed"]:
            if w["near_line"]:
                near += 1
            else:
                passed_bad.append(int(w["start"]))
            continue
        if e["usable"] and [list(b) for b in e["beats"]] != [list(b) for b in w["beats"]]:
            if w["min_argmax_margin"] < NEAR:
                ties += 1
            else:
                beats_bad.append(int(w["start"]))
    checks = {"G1": d_filter <= FILTER_TOL, "G2": d_p <= P_TOL, "G3": not passed_bad, "G4": not beats_bad}
    return {"case": case["case"], "filter_max_diff_mv": d_filter, "p_usable_max_diff": d_p,
            "windows": len(case["windows"]), "passed_differ": passed_bad, "passed_differ_near_line": near,
            "beats_differ": beats_bad, "beats_differ_near_tie": ties, "checks": checks, "pass": all(checks.values())}


def golden_part(models) -> dict:
    doc = json.loads(GOLDEN.read_text())
    cases = [golden_case(c, models) for c in doc["cases"]]
    return {"file": str(GOLDEN.relative_to(ROOT)), "made_with": doc.get("expected_from"), "cases": cases,
            "pass": all(c["pass"] for c in cases)}


# ------------------------------------------------------------------ part 2: one stretch
def stretches(skip: np.ndarray, min_len: int) -> list:
    """[(start, end)]: the runs with no sample to skip, min_len samples or longer."""
    ok = ~np.asarray(skip, bool)
    edges = np.flatnonzero(np.diff(np.concatenate([[0], ok.astype(np.int8), [0]])))
    return [(int(a), int(b)) for a, b in zip(edges[::2], edges[1::2]) if b - a >= min_len]


def _windows_from_trace(ref) -> list:
    from munji_ai.inference.app_reference import BEAT_LEN
    return [(int(round(e["t"] * FS)) - BEAT_LEN, bool(e["usable"]),
             np.asarray(sorted(int(c) for c, _ in e["beats"]), np.int64)) for e in trace_of(ref, "beat")]


def _key(alerts) -> Counter:
    return Counter((round(float(t), 3), k, None if d is None else round(float(d), 3)) for t, k, d in alerts)


def reference_run(raw: np.ndarray, models):
    """The reference set up as beat_check_app.py measured (module docstring), with its trace."""
    from munji_ai.inference.app_reference import run

    return run(raw, quiet(models), lead_off=np.zeros(raw.size, bool), trace=True, use_p_wave=False)


def decisions(ref, p5=None, windows=None) -> dict:
    """R2 (or, given the replay's own p5 and windows, R3): the replay's app path on the reference's filtered signal
    and the rate engine's reports, against the reference's rate alerts."""
    import beat_check_app as BA

    from munji_ai.eval.eval_rules_holter import FAMILY_OF

    x = np.array(ref._x.a[:ref._x.n])
    n = x.size
    if p5 is None:
        p5 = np.array([e["p"] for e in trace_of(ref, "gate")], np.float64)
        windows = _windows_from_trace(ref)
    replay = BA.app_alerts(x, p5, windows, BA.rate_reports(x, np.zeros(n, bool)))
    mine = [(a.t, a.kind, a.evidence.get("delay_s")) for a in ref.alerts
            if a.severity != "info" and FAMILY_OF.get(a.kind) in RATE_FAMILIES]
    a, b = _key(replay), _key(mine)
    only_replay = sorted((a - b).elements())
    only_ref = sorted((b - a).elements())
    held_times = {e["t"] for e in trace_of(ref, "call") if e["held"]}
    held = [r for r in only_replay if round(r[0] + (r[2] or 0.0), 6) in held_times]
    other = [r for r in only_replay if r not in held]
    return {"reference": len(mine), "replay": len(replay), "same": sum((a & b).values()),
            "only_replay": [list(r) for r in other], "only_reference": [list(r) for r in only_ref],
            "held": [list(r) for r in held], "R2": not other and not only_ref}


def stages(ref, gate_ckpt: Path, beat_ckpt: Path) -> tuple:
    """R1: the replay's own gate and beat model on the reference's filtered signal. Returns (R1 dict, its p5, its
    windows)."""
    import beat_check_app as BA
    import beat_check_eval as BC

    from munji_ai.inference.app_reference import QLEN

    x = np.array(ref._x.a[:ref._x.n])
    n = x.size
    p5_ref = np.array([e["p"] for e in trace_of(ref, "gate")], np.float64)
    p5_rep = np.asarray(BC.RG.gate_blocks(gate_ckpt, x), np.float64)
    win_rep, errors = BA.window_centres(x, p5_rep, np.ones(n, bool), BC.segmenter(beat_ckpt))
    if p5_ref.size != p5_rep.size:
        d_p = float("inf")
    else:
        d_p = float(np.max(np.abs(p5_ref - p5_rep))) if p5_ref.size else 0.0
    rep_by = {s: (an, c) for s, an, c in win_rep}
    analysed_bad, near, beats_bad = [], 0, []
    for s, an, c in _windows_from_trace(ref):
        an2, c2 = rep_by.get(s, (None, None))
        if an2 is None:
            analysed_bad.append(s)
        elif an != an2:
            k = s // QLEN
            mean = float(np.mean(p5_ref[k:k + 4])) if p5_ref.size >= k + 4 else float("nan")
            if abs(mean - C.GATE_MIN_P["morphology"]) < NEAR:
                near += 1
            else:
                analysed_bad.append(s)
        elif an and not np.array_equal(c, c2):
            beats_bad.append(s)
    r1 = {"p_usable_max_diff": d_p, "beat_windows": len(rep_by), "analysed_differ": analysed_bad,
          "analysed_differ_near_line": near, "beats_differ": beats_bad, "beat_model_errors": errors,
          "R1": d_p <= P_TOL and not analysed_bad and not beats_bad and not errors}
    return r1, p5_rep, win_rep


def compare_stretch(raw: np.ndarray, models, gate_ckpt: Path, beat_ckpt: Path) -> dict:
    """R1, R2 and R3 on one stretch of raw signal (module docstring)."""
    ref = reference_run(raw, models)
    r1, p5_rep, win_rep = stages(ref, gate_ckpt, beat_ckpt)
    r2 = decisions(ref)
    r3 = decisions(ref, p5_rep, win_rep)
    return {"seconds": raw.size / FS, **r1, **r2,
            "end_to_end_only_replay": r3["only_replay"] + r3["held"],
            "end_to_end_only_reference": r3["only_reference"]}


# ------------------------------------------------------------------ part 2: the records
class LeftOut(Exception):
    """A record the reference does not take (not at 250 Hz): named, not an error."""


def raw_250(ds: str, name: str, root: Path) -> np.ndarray:
    """The record's channel as load_record picks it, not filtered, NaN as 0, at 250 Hz (else ValueError)."""
    import wfdb

    from munji_ai.data.loader import _pick_channel, dataset_dir
    from munji_ai.data.registry import get

    d = get(ds)
    stem = str(next(dataset_dir(d, root).rglob(f"{name}.hea")).with_suffix(""))
    rec = wfdb.rdrecord(stem)
    if int(round(rec.fs)) != FS:
        raise LeftOut(f"{rec.fs} Hz, the reference takes {FS}")
    return np.nan_to_num(np.asarray(rec.p_signal[:, _pick_channel(d, rec)], np.float64))


def holter_job(args: tuple) -> tuple:
    tag, ds, name, root, backend, ckpt, exports, gate_ckpt, beat_ckpt = args
    try:
        import beat_check_eval as BC

        _, _, skip = BC.W.load(name, root, ds)
        raw = raw_250(ds, name, root)
        if raw.size != skip.size:
            raise ValueError(f"{raw.size} raw samples, {skip.size} in the replay's signal")
        models = models_for(backend, ckpt, exports)
        parts = [(a, b, compare_stretch(raw[a:b], models, gate_ckpt, beat_ckpt))
                 for a, b in stretches(skip, int(MIN_STRETCH_SEC * FS))]
        return tag, name, {"stretches": [{"start": a / FS, "end": b / FS, **r} for a, b, r in parts],
                           "skipped_seconds": float(np.sum(skip)) / FS}, "", False
    except LeftOut as e:
        return tag, name, None, str(e), False
    except Exception as e:                                       # report, do not stop the run
        return tag, name, None, f"{type(e).__name__}: {e}", True


def cinc_job(args: tuple) -> tuple:
    path, backend, ckpt, exports, gate_ckpt, beat_ckpt = args
    path = Path(path)
    try:
        import detector_compare as D
        import wfdb

        from munji_ai.eval import eval_rules_challenge2015 as E

        rec = wfdb.rdrecord(str(path.with_suffix("")))
        kind, label = E._alarm(rec.comments or [])
        ch = E._pick_lead(rec.sig_name)
        if kind is None or label is None or ch is None:
            return "cinc", path.stem, None, "no rate alarm label or no ECG lead", False
        if int(round(rec.fs)) != FS:
            return "cinc", path.stem, None, f"{rec.fs} Hz", False
        raw = np.asarray(rec.p_signal[:int(D.CINC_BEFORE_SEC * FS), ch], float)
        last = raw[int((D.CINC_BEFORE_SEC - E.LOOKBACK_SEC) * FS):]
        if raw.size < int(D.CINC_BEFORE_SEC * FS) or np.isnan(last).any():
            return "cinc", path.stem, None, "no signal in the 50 s before the alarm", False
        models = models_for(backend, ckpt, exports)
        clean = np.nan_to_num(raw)
        parts = [(a, b, compare_stretch(clean[a:b], models, gate_ckpt, beat_ckpt))
                 for a, b in stretches(np.isnan(raw), int(MIN_STRETCH_SEC * FS))]
        return "cinc", path.stem, {"kind": kind, "true": bool(label),
                                   "stretches": [{"start": a / FS, "end": b / FS, **r} for a, b, r in parts]}, "", False
    except Exception as e:                                       # report, do not stop the run
        return "cinc", path.stem, None, f"{type(e).__name__}: {e}", True


def run_jobs(fn_name: str, jobs: list, workers: int, per: dict, notes: list, t0: float) -> None:
    import app_reference_match as AM                         # by module name, so spawned workers find it

    fn = getattr(AM, fn_name)
    if workers <= 1:
        results = map(fn, jobs)
    else:
        import multiprocessing

        ex = ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"))
        results = (f.result() for f in as_completed([ex.submit(fn, j) for j in jobs]))
    for i, (tag, name, r, note, error) in enumerate(results):
        if r is None:
            notes.append({"record": f"{tag}/{name}", "note": note, "error": error})
        else:
            per[f"{tag}/{name}"] = r
        print(f"  {i + 1}/{len(jobs)}  {tag}/{name}  {time.time() - t0:.0f} s" + (f"  ({note})" if note else ""),
              flush=True)
    if workers > 1:
        ex.shutdown()


def pooled(per: dict, tag: str) -> dict:
    parts = [s for k, r in per.items() if k.startswith(tag + "/") for s in r["stretches"]]
    out = {"records": sum(k.startswith(tag + "/") for k in per), "stretches": len(parts),
           "hours": sum(s["seconds"] for s in parts) / 3600.0}
    for key in ("reference", "replay", "same", "analysed_differ_near_line", "beat_windows"):
        out[key] = sum(s[key] for s in parts)
    for key in ("only_replay", "only_reference", "held", "analysed_differ", "beats_differ", "beat_model_errors",
                "end_to_end_only_replay", "end_to_end_only_reference"):
        out[key] = sum(len(s[key]) for s in parts)
    out["p_usable_max_diff"] = max([s["p_usable_max_diff"] for s in parts] or [0.0])
    out["R1"] = all(s["R1"] for s in parts)
    out["R2"] = all(s["R2"] for s in parts)
    return out


SOURCES = (("cinc", "CinC 2015"), ("icentia_new", "Icentia11k, new patients"), ("edb", "EDB"),
           ("fantasia", "Fantasia"))


def verdict(golden: dict | None, per: dict | None, notes: list, judged: bool, mods: dict | None = None) -> tuple:
    lines, checks = [], []
    if mods is not None:
        lines.append(f"Part 0, the models ({mods['backend']}):")
        for r in mods["rows"]:
            m1 = {True: "the export's", False: "NOT the export's", None: "not checked"}[r["M1"]]
            lines.append(f"  {r['model']:<10} checkpoint {m1} ({r['checkpoint']}); its golden file "
                         f"({r['golden_cases']} cases): {r['detail']}   "
                         + ("ok" if r["M2"] and r["M1"] is not False else "NOT OK"))
        checks.append(mods["pass"])
    if golden is not None:
        lines.append(f"Part 1, {golden['file']} ({golden['made_with']}):")
        for c in golden["cases"]:
            lines.append(f"  {c['case']:<8} filter {c['filter_max_diff_mv']:.1e} mV, P(usable) "
                         f"{c['p_usable_max_diff']:.1e}; windows {c['windows']}: passed differ {c['passed_differ']} "
                         f"(near the line {c['passed_differ_near_line']}), beats differ {c['beats_differ']} (near a "
                         f"tie {c['beats_differ_near_tie']})   " + ("ok" if c["pass"] else
                                                                    "NOT OK " + str(c["checks"])))
        checks.append(golden["pass"])
    if per is not None:
        lines.append("Part 2, beat_check_app.py's records:")
        for tag, label in SOURCES:
            p = pooled(per, tag)
            if not p["records"]:
                lines.append(f"  {label}: no records")
                continue
            checks += [p["R1"], p["R2"]]
            lines.append(f"  {label}: {p['records']} records, {p['stretches']} stretches, {p['hours']:.1f} h")
            lines.append(f"    R1 stages: P(usable) at most {p['p_usable_max_diff']:.1e} apart; of {p['beat_windows']} "
                         f"beat windows, analysed differently {p['analysed_differ']} (near the line "
                         f"{p['analysed_differ_near_line']}), other beats {p['beats_differ']}; beat model errors "
                         f"{p['beat_model_errors']}   " + ("ok" if p["R1"] else "DIFFERENT"))
            lines.append(f"    R2 decisions: the reference {p['reference']}, the replay {p['replay']}, the same "
                         f"{p['same']}; held by a WCT {p['held']}; replay only {p['only_replay']}, reference only "
                         f"{p['only_reference']}   " + ("ok" if p["R2"] else "DIFFERENT"))
            lines.append(f"    R3 end to end (reported): replay only {p['end_to_end_only_replay']}, reference only "
                         f"{p['end_to_end_only_reference']}")
        errors = [n for n in notes if n["error"]]
        left = [n for n in notes if not n["error"]]
        if left:
            lines.append(f"  left out ({len(left)}): " + "; ".join(f"{n['record']} ({n['note']})" for n in left[:8])
                         + (" ..." if len(left) > 8 else ""))
        if errors:
            checks.append(False)
            lines.append(f"  ERRORS ({len(errors)}): " + "; ".join(f"{n['record']} ({n['note']})" for n in errors[:8]))
    if not judged:
        lines.append("-> not judged (a part, or a quick look)")
        return lines, None
    passed = bool(checks) and all(checks)
    lines.append("-> " + ("PASS: the reference gives the results we already have" if passed
                          else "FAIL: see the lines above; the reference is fixed before step 4"))
    return lines, passed


def main(argv=None) -> int:
    import beat_check_app as BA
    import beat_check_eval as BC
    import beat_check_more as M
    import detector_compare as D

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--part", choices=("models", "golden", "records", "all"), default="all")
    ap.add_argument("--models", choices=("torch", "tflite"), default="torch")
    ap.add_argument("--checkpoints", type=Path, default=Path("checkpoints"))
    ap.add_argument("--exports", type=Path, default=Path("exports"))
    ap.add_argument("--raw", type=Path, default=C.RAW_DIR)
    ap.add_argument("--extra", type=Path, default=M.EXTRA, help="where beat_check_more.py fetched the new patients")
    ap.add_argument("--cache-dir", type=Path, default=None, help="where the beat caches are (default: config)")
    ap.add_argument("--gate-ckpt", type=Path, default=Path("checkpoints/quality_gate.pt"))
    ap.add_argument("--beat-ckpt", type=Path, default=BC.BEAT_CKPT)
    ap.add_argument("--cinc-dir", type=Path, default=D.CINC_DIR)
    ap.add_argument("--cinc", type=int, default=-1, help="CinC 2015 records (-1: all)")
    ap.add_argument("--icentia", type=int, default=BA.N_ICENTIA)
    ap.add_argument("--edb", type=int, default=BA.N_EDB)
    ap.add_argument("--fantasia", type=int, default=BA.N_FANTASIA)
    ap.add_argument("--workers", type=int, default=max(1, min(4, (os.cpu_count() or 2) - 1)))
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args(argv)
    t0 = time.time()
    golden = per = mods = None
    notes: list = []
    judged = a.part == "all"
    if a.part in ("models", "all"):
        mods = models_part(models_for(a.models, a.checkpoints, a.exports), a.models, a.checkpoints, a.exports)
        print(f"part 0 done ({time.time() - t0:.0f} s)", flush=True)
    if a.part in ("golden", "all"):
        golden = golden_part(models_for(a.models, a.checkpoints, a.exports))
        print(f"part 1 done ({time.time() - t0:.0f} s)", flush=True)
    if a.part in ("records", "all"):
        for p, what in ((a.gate_ckpt, "quality gate"), (a.beat_ckpt, "beat model")):
            if not p.exists():
                print(f"no {what} at {p} (the replay's own stages, R1, run the PyTorch checkpoints)")
                return 1
        sel_file = a.extra / "icentia11k" / M.SELECTION_FILE
        if not sel_file.exists():
            print(f"no {sel_file}: run experiments/beat_check_more.py --download-only first")
            return 1
        icentia = json.loads(sel_file.read_text())["accepted"][:a.icentia]
        seen, _ = M.cached_patients(a.cache_dir)
        src = {}
        for ds, lim in (("edb", a.edb), ("fantasia", a.fantasia)):
            try:
                names, _ = M.records(ds, a.raw, seen)
            except FileNotFoundError:
                print(f"no {ds} under {a.raw}. Once:\n  python -m munji_ai.data.download {ds}")
                return 1
            src[ds] = sorted(names)[:lim]
        cinc = D.cinc_records(a.cinc_dir)
        if not cinc:
            print(f"no CinC 2015 records in {a.cinc_dir}")
            return 1
        cinc = cinc[:a.cinc] if a.cinc >= 0 else cinc
        judged = judged and (a.cinc == -1 and a.icentia == BA.N_ICENTIA and a.edb == BA.N_EDB
                             and a.fantasia == BA.N_FANTASIA and len(icentia) == BA.N_ICENTIA
                             and len(src["edb"]) == BA.N_EDB and len(src["fantasia"]) == BA.N_FANTASIA)
        if a.workers > 1:
            os.environ.setdefault("OMP_NUM_THREADS", "1")
        print(f"  CinC 2015 {len(cinc)}; Icentia11k new {len(icentia)}; EDB {len(src['edb'])}; Fantasia "
              f"{len(src['fantasia'])}; {a.workers} workers; models {a.models}", flush=True)
        per = {}
        common = (a.models, a.checkpoints, a.exports, a.gate_ckpt, a.beat_ckpt)
        run_jobs("cinc_job", [(str(p), *common) for p in cinc], a.workers, per, notes, t0)
        jobs = ([("icentia_new", "icentia11k", f"{p}_s00", a.extra, *common) for p in icentia]
                + [("edb", "edb", n, a.raw, *common) for n in src["edb"]]
                + [("fantasia", "fantasia", n, a.raw, *common) for n in src["fantasia"]])
        run_jobs("holter_job", jobs, a.workers, per, notes, t0)
    lines, passed = verdict(golden, per, notes, judged, mods)
    print("\nTHE APP REFERENCE AGAINST WHAT WE HAVE\n" + "\n".join(lines))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps({"lines": lines, "passed": passed, "judged": judged, "models": a.models,
                                 "part0": mods, "golden": golden, "records": per, "notes": notes}, indent=1,
                                default=float))
    print(f"\n{time.time() - t0:.0f} s; results in {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
