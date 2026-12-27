"""Step 4 of the single reference: the quality gate and the beat model on the app's filter against the training
filter. Do they give the same answers? (15 December 2026)

    caffeinate -i python experiments/gate_beat_filter_eval.py                        # every record, judged
    python experiments/gate_beat_filter_eval.py --icentia 2 --edb 2 --fantasia 2     # a quick look, not judged
    caffeinate -i python experiments/gate_beat_filter_eval.py --workers 2            # beside another run

Why. Every model was trained on munji_ai.data.preprocess.model_path: the 0.5 to 40 Hz band-pass (Butterworth,
order 4) and a 50 Hz notch, zero phase over the whole recording. Since 14 December 2026 the app runs
inference.pipeline.app_model_path: the same band-pass and the device's 60 Hz notch as one cascade, forward over the
samples as they come and back over each 0.5 s block once 4 s more has arrived (chosen in
experiments/filter_window_eval.py, after the AHA/ACC/HRS recommendation of no phase distortion: Kligfield et al.,
Circulation 2007, doi:10.1161/CIRCULATIONAHA.106.180200). RhythmNet and ShockableNet were judged on it there. The
quality gate and the beat model were checked only on the forward-only path before it
(experiments/filter_path_eval.py), and filter_window_eval.py left their own check on the new path to this step. On a
synthetic ECG the new path is at most 4.3 uV from the whole-recording cascade after the first 30 s
(filter_window_eval.py), so both models should answer the same.

What runs (fixed before running). Each record's raw samples go through both filters, then through the app's beat
path as munji_ai.export.raw_golden runs it, with the same models both ways: P(usable) of every 5 s frame on the grid
from sample 0 (frame_scores); 20 s beat windows every 10 s (window_starts), each passed when the mean of its four
frames reaches the morphology line, its beats the cleaned argmax of the beat model (mask_to_events), and the passed
windows' beats deduplicated as the app keeps them (dedup); and the 40 s rate windows every 2.5 s at the rhythm line
(the mean of the frames inside the window, as gate_rule_eval.usable). The gate and beat checkpoints must be the ones
the app's files were made from (app_reference.checkpoint_check), as every model run; PyTorch, as the golden files
(step 3 found TFLite gives the same answers).

The data (fixed before running), no test split:
    Icentia11k: the validation records the beat cache did not read, one a validation patient (as raw_golden.py:
        eval_beats_model.icentia_records); 250 Hz, as the patch, so untouched.
    EDB and Fantasia: every train and val record (beat_check_more.records); 250 Hz.

Judged windows: those that start 30 s or more after a recording's start and end 30 s or more before its end.
filter_path_eval.START_S (30 s) set alarms at a recording's start apart; the end goes with it here, because each
filter meets a recording's ends in its own way (sosfiltfilt pads them; the app starts from a steady state at patch-on
and filters its last blocks back from the last sample). The windows at the ends are reported apart.

Pass (fixed before running), every judged window of every record:
    G1. the gate: every beat window passed or not the same way with both filters at the morphology line
        (config.GATE_MIN_P["morphology"], 0.90), and every rate window at the rhythm line (GATE_MIN_P["rhythm"],
        0.60), except a window whose mean is within raw_golden.NEAR_LINE (1e-3) of the line with either filter;
    B1. the beat model: in every beat window passed with both filters, the two filters' beats pair one to one as
        ANSI/AAMI EC57 pairs a detector's beats with the reference's (within train_beat.MATCH_TOLERANCE_MS, 150 ms,
        nearest first), and every pair has the same class (N, PAC or PVC); except a window whose min_argmax_margin
        is under 1e-3 with either filter (two classes nearly tie at a sample).
    The two 1e-3 are exports/beat_path_raw_golden.json's own tolerances and 150 ms is EC57's: no number is new.
    Judged only on every record (no --icentia, --edb or --fantasia). Passes: the app's filter changes nothing the two
    models decide, and step 5 may follow. Fails: the windows are named, looked at, and the team decides. Nothing in
    the app changes here.
B1 was first written (in the plan approved on 15 December 2026) as the golden file's own rule, the same beats to the
sample. Changed the same day, before any run, by the project owner's decision: on the test's built ECG through a
stand-in beat model with smooth probabilities, 10 of the 11 windows passed both ways moved a beat by one sample (4 ms)
where two classes nearly tie. That bar rested on the near-tie exemption, which covers a whole 20 s window and so would
also excuse a real change of class anywhere in it. Paired as EC57 pairs beats, such a move is the same beat, the
exemption is left for real differences, and how far the pairs move is reported in ms.
Reported, not judged: how far the paired beats move (ms; a beat counts in each window that holds it); the signals'
distance (RMS and largest, uV) and P(usable)'s (mean and largest) in judged spans; the windows exempted and how their
beats differ (beats with no partner, pairs of another class); every difference at the ends; the beats as ANSI/AAMI
EC57 counts them, each filter: QRS sensitivity and positive predictivity, and the same for PVC and PAC (EC57's VEB
and SVEB, as munji_ai.data.loader.BEAT_MAP maps the symbols), the app's beats (dedup of the windows passed with both
filters, in judged spans) paired one to one with the labels as B1 pairs beats. EDB and Fantasia hold beat-model
training patients too, so these compare the filters; they are not the model's accuracy.

Expected answer (written 15 December 2026, before any run; ours): G1 and B1 pass; the paired beats move by a sample
(4 ms) at most; P(usable) moves by under 1e-3 in judged spans; the EC57 counts are the same both ways, but for a
beat or two in exempted windows; any larger difference is at a recording's ends.

Result of the run (15 December 2026, 903 s on two workers beside beat_check_alike_eval.py): not judged by the script,
one record not read (fantasia/f2y02 is at 333 Hz, not 250 as written above, and read_raw takes 250 Hz only); but G1
and B1 cannot pass whatever it gives, since judged windows already differ. FAIL as written; the team decides.
    G1. 7 beat windows passed one way only, all in edb/e0406 from 2110 to 2190 s; 35 more exempt near the line; no
        rate window differed.
    B1. of 87,352 windows passed both ways (Icentia11k 11,177, EDB 54,272, Fantasia 21,903), 87,080 gave the same
        beats as EC57 pairs them and 124 did not (23, 57 and 44; the 12 named first, each by one beat with no
        partner); 148 more were exempt near a tie (150 beats with no partner, 8 pairs of another class).
    Reported. The pairs moved 0 ms in 99.27, 98.64 and 98.32% of pairs and 4 ms or less in 99.88, 99.97 and 99.98%;
    the largest moves 24, 44 and 32 ms. The signals' distance in the worst record: 0.81, 3.95 and 3.84 uV RMS, and
    17.32, 88.71 and 43.39 uV at most (4.3 uV on filter_window_eval.py's synthetic ECG). P(usable) moved by 1.6e-4 to
    2.0e-4 on average, 0.049, 0.769 and 0.040 at most. EC57, the training filter -> the app's: QRS sensitivity and
    positive predictivity the same to four places in every source (Icentia11k 0.9994 and 0.8236, EDB 0.9990 and
    0.9991, Fantasia 0.9993 and 0.9983); PVC and PAC within 1 to 9 beats (Icentia11k PVC tp 302 -> 300, EDB PAC fp
    6,209 -> 6,200). At the ends: G1 0, B1 6 of 822 windows.
    Against the expected answer: G1 and B1 did not pass; the pairs did not move by a sample at most; P(usable) moved
    under 1e-3 on average but not at most; the EC57 counts moved by a beat or two but for EDB's PAC (9); and the
    differences were inside the recordings, not at their ends. Why is not known yet: where the filters differ most is
    to be looked at, among them mains hum (the training filter's notch is at 50 Hz, the app's at 60 Hz; EDB was
    recorded on 50 Hz mains) and large movements, which the app's 4 s look-ahead meets otherwise than sosfiltfilt.
Changed after that run (15 December 2026), so that every record is read: a record at another rate is brought to
250 Hz by preprocess.resample_to before both filters, as munji_ai.data.loader reads it (fantasia/f2y02 is at
333 Hz). The bars, the data and the rest are as written. Run again with --fresh; the windows that differ are looked
at by gate_beat_filter_why.py.
Result of the run with every record (15 December 2026, 951 s, with --fresh after the change above): judged, FAIL as
written. G1: the same 7 windows of edb/e0406. B1: 125 of the 88,048 windows passed both ways differ (Icentia11k 23,
EDB 57, Fantasia 45: fantasia/f2y02 adds one), and 148 more near a tie; EC57's QRS counts are the same to four places
in every source (Fantasia's PAC fp 422 -> 418). Why (gate_beat_filter_why.py, the same day): the 7 gate windows hold
50 Hz mains hum (90 to 258 uV in the raw signal), which the training filter's 50 Hz notch takes out and the app's
60 Hz notch leaves, and the gate reads it as noise; the beats that differ sit at the beat model's narrowest kept
region (15 samples, config.BEAT_MIN_REGION_MS): the model sees the beat with both filters, and a few uV make its
region 15 samples one way and 14 the other. The team decides.
Decision (15 December 2026, the project owner): the app's filter is kept for the gate and the beat model. The device is for Saudi
Arabia (60 Hz mains) for now, so no 50 Hz notch is added. Known limits: on 50 Hz mains the gate may turn down windows
with strong hum (a 50 Hz notch would then be needed, and every model checked on it again); a beat whose region is at
the 15-sample floor may come and go with a change of a few uV (0.14% of the windows here, with the same EC57 counts).

About an hour on two workers, estimated; 903 s in the run above. Each record is kept as it ends under --out with a
signature of the code and checkpoints, so a stopped run goes on from where it stopped (--fresh starts again). Writes
--out/gate_beat_filter_eval.json.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import filter_path_eval as FP  # noqa: E402

from munji_ai import config as C  # noqa: E402
from munji_ai.export import raw_golden as RG  # noqa: E402

FS = C.TARGET_FS
QLEN, BLEN = RG.QLEN, RG.BLEN
RATE_WIN = int(C.RULES_WINDOW_SEC * FS)                    # 40 s rate windows ...
RATE_STEP = int(C.RULES_STRIDE_SEC * FS)                   # ... every 2.5 s
LINE = {"beat": C.GATE_MIN_P["morphology"], "rate": C.GATE_MIN_P["rhythm"]}
NEAR = RG.NEAR_LINE                                        # the golden's "passed" tolerance: 1e-3
MARGIN = 1e-3                                              # the golden's "beats" tolerance: min_argmax_margin
EDGE_SEC = FP.START_S                                      # 30 s at each end, reported apart
CHUNK = 64                                                 # beat windows a model call
WAYS = ("train", "app")
CLASSES = ("N", "PAC", "PVC")
SOURCES = (("icentia11k", "Icentia11k, validation records the beat cache did not read"),
           ("edb", "EDB, train and val"), ("fantasia", "Fantasia, train and val"))
OUT = Path("checkpoints/gate_beat_filter")
OUT_FILE = "gate_beat_filter_eval.json"
KEPT = "kept"
SIGNATURE = "signature.json"
_MODELS: dict = {}


# ------------------------------------------------------------------ the two filters and the path
def filtered(raw: np.ndarray) -> dict:
    """The record through the training filter and the app's."""
    from munji_ai.data import preprocess as pp
    from munji_ai.inference.pipeline import app_model_path

    raw = np.asarray(raw, np.float64)
    return {"train": pp.model_path(raw, FS), "app": app_model_path(raw, FS)}


def path(x: np.ndarray, gate, beat) -> dict:
    """raw_golden.run_case's steps on an already filtered signal, with each window's mean P(usable), its smallest
    argmax margin and its beats, and the rate windows' gate verdicts. gate: frames -> P(usable); beat: windows ->
    probabilities (n, BLEN, classes)."""
    from munji_ai.data import preprocess as pp

    x = np.asarray(x, np.float64)
    p = RG.frame_scores(x, gate)
    per = BLEN // QLEN
    starts = RG.window_starts(len(x))
    windows = []
    for i in range(0, len(starts), CHUNK):
        part = starts[i:i + CHUNK]
        probs = beat(np.stack([pp.normalize(x[s:s + BLEN]) for s in part]).astype(np.float32))
        for s, pr in zip(part, probs):
            mean = float(np.mean(p[s // QLEN:s // QLEN + per]))
            windows.append({"start": int(s), "mean": mean, "passed": bool(mean >= LINE["beat"]), **beats_of(s, pr)})
    rate = []
    for s in range(0, len(x) - RATE_WIN + 1, RATE_STEP):
        seg = p[s // QLEN:(s + RATE_WIN) // QLEN]
        mean = float(seg.mean()) if seg.size else 0.0
        rate.append({"start": int(s), "mean": mean, "passed": bool(seg.size and mean >= LINE["rate"])})
    return {"p": p, "windows": windows, "rate": rate}


def beats_of(start: int, pr) -> dict:
    """One beat window's answer from the beat model's probabilities (BLEN, classes), as raw_golden.run_case reads
    it: {"margin": the smallest gap between the two likeliest classes at a sample, "beats": [[sample, class]]}."""
    from munji_ai.models.beat_segmenter import clean_mask
    from munji_ai.train.train_beat import mask_to_events

    pr = np.asarray(pr)
    top2 = np.sort(pr, axis=-1)[:, -2:]
    return {"margin": float(np.min(top2[:, 1] - top2[:, 0])),
            "beats": [[int(start + q), str(c)] for q, c in mask_to_events(clean_mask(pr.argmax(axis=-1)))]}


# ------------------------------------------------------------------ the comparison
def judged(start: int, length: int, n: int) -> bool:
    """A window [start, start + length) of a recording of n samples, EDGE_SEC or more from both ends."""
    edge = int(EDGE_SEC * FS)
    return start >= edge and start + length <= n - edge


def tolerance() -> float:
    """EC57's match window in samples: train_beat.MATCH_TOLERANCE_MS (150 ms)."""
    from munji_ai.train.train_beat import MATCH_TOLERANCE_MS

    return MATCH_TOLERANCE_MS * FS / 1000.0


def pair(a: list, b: list, tol: float) -> list:
    """ANSI/AAMI EC57's one-to-one pairing of two lists of beat samples: pairs within tol samples, nearest first.
    [(index in a, index in b)]."""
    bs = np.asarray(b, np.int64)
    order = np.argsort(bs, kind="stable")
    bs = bs[order]
    cand = []
    for i, s in enumerate(a):
        lo, hi = np.searchsorted(bs, s - tol, "left"), np.searchsorted(bs, s + tol, "right")
        cand += [(abs(int(bs[k]) - int(s)), i, int(order[k])) for k in range(lo, hi)]
    used_a, used_b, out = set(), set(), []
    for dist, i, j in sorted(cand):
        if dist <= tol and i not in used_a and j not in used_b:
            used_a.add(i)
            used_b.add(j)
            out.append((i, j))
    return out


def beat_pairs(a: list, b: list) -> dict:
    """One window's beats with the training filter (a) and the app's (b), paired as EC57 pairs beats: {"moved":
    samples each pair of the same class moved, "only_train" and "only_app": beats with no partner, "changed": pairs
    of another class}."""
    pr = pair([s for s, _ in a], [s for s, _ in b], tolerance())
    ia, ib = {i for i, _ in pr}, {j for _, j in pr}
    return {"moved": [abs(int(a[i][0]) - int(b[j][0])) for i, j in pr if a[i][1] == b[j][1]],
            "only_train": [list(a[i]) for i in range(len(a)) if i not in ia],
            "only_app": [list(b[j]) for j in range(len(b)) if j not in ib],
            "changed": [[list(a[i]), list(b[j])] for i, j in pr if a[i][1] != b[j][1]]}


def differs(got: dict) -> bool:
    return bool(got["only_train"] or got["only_app"] or got["changed"])


def ec57(det: list, lab_s, lab_c, keep) -> dict:
    """ANSI/AAMI EC57's counts for one filter: the labelled beats of CLASSES and the detected beats where keep is
    True, paired one to one (pair). {labels, detected, matched, and for PAC and PVC: tp, fp (detected as it,
    labelled another), fn (labelled it, not matched or detected as another)}."""
    d = [(int(s), str(c)) for s, c in det if 0 <= int(s) < len(keep) and keep[int(s)]]
    lab = [(int(s), str(c)) for s, c in zip(lab_s, lab_c)
           if str(c) in CLASSES and 0 <= int(s) < len(keep) and keep[int(s)]]
    match = {j: i for i, j in pair([s for s, _ in d], [s for s, _ in lab], tolerance())}
    out = {"labels": len(lab), "detected": len(d), "matched": len(match)}
    for c in ("PAC", "PVC"):
        tp = sum(lab[j][1] == c and d[i][1] == c for j, i in match.items())
        fp = sum(lab[j][1] != c and d[i][1] == c for j, i in match.items())
        out[c] = {"tp": tp, "fp": fp, "fn": sum(cl == c for _, cl in lab) - tp}
    return out


def compare(n: int, a: dict, b: dict, lab_s, lab_c) -> dict:
    """One record: the training filter's path (a) against the app's (b); n samples."""
    out = {"n": int(n), "windows": 0, "g1": {"beat": [], "rate": []}, "g1_exempt": {"beat": 0, "rate": 0},
           "both_passed": 0, "b1": [], "b1_exempt": {"windows": 0, "unpaired": 0, "class": 0}, "b1_exempt_rows": [],
           "same": 0, "moved": {}, "ends": {"g1": 0, "b1": 0, "windows": 0}}
    for kind, wa_all, wb_all, length in (("beat", a["windows"], b["windows"], BLEN),
                                         ("rate", a["rate"], b["rate"], RATE_WIN)):
        for wa, wb in zip(wa_all, wb_all):
            if wa["passed"] == wb["passed"]:
                continue
            if not judged(wa["start"], length, n):
                out["ends"]["g1"] += 1
            elif abs(wa["mean"] - LINE[kind]) < NEAR or abs(wb["mean"] - LINE[kind]) < NEAR:
                out["g1_exempt"][kind] += 1
            else:
                out["g1"][kind].append({"start_sec": wa["start"] / FS, "train": wa["mean"], "app": wb["mean"]})
    keep = np.zeros(n, bool)
    both = []
    for wa, wb in zip(a["windows"], b["windows"]):
        j = judged(wa["start"], BLEN, n)
        out["windows"] += j
        out["ends"]["windows"] += not j
        if not (wa["passed"] and wb["passed"]):
            both.append(None)
            continue
        both.append((wa, wb))
        if j:
            keep[wa["start"]:wa["start"] + BLEN] = True
            out["both_passed"] += 1
        got = beat_pairs(wa["beats"], wb["beats"])
        if j:
            for m in got["moved"]:
                out["moved"][str(m)] = out["moved"].get(str(m), 0) + 1
        row = {"start_sec": wa["start"] / FS, "only_train": got["only_train"], "only_app": got["only_app"],
               "changed": got["changed"], "margin": min(wa["margin"], wb["margin"])}
        if not differs(got):
            out["same"] += j
        elif not j:
            out["ends"]["b1"] += 1
        elif row["margin"] < MARGIN:
            out["b1_exempt"]["windows"] += 1
            out["b1_exempt"]["unpaired"] += len(got["only_train"]) + len(got["only_app"])
            out["b1_exempt"]["class"] += len(got["changed"])
            out["b1_exempt_rows"].append(row)
        else:
            out["b1"].append(row)
    frames = [k for k in range(min(len(a["p"]), len(b["p"]))) if judged(k * QLEN, QLEN, n)]
    dp = np.abs(np.asarray(a["p"])[frames] - np.asarray(b["p"])[frames]) if frames else np.zeros(0)
    out["p_usable"] = {"frames": len(frames), "mean": float(dp.mean()) if dp.size else 0.0,
                       "max": float(dp.max()) if dp.size else 0.0}
    out["ec57"] = {}
    for w, k in zip(WAYS, (0, 1)):
        det = RG.dedup([{"passed": x is not None, "beats": x[k]["beats"] if x else []} for x in both])
        out["ec57"][w] = ec57(det, lab_s, lab_c, keep)
    return out


def distance(xa: np.ndarray, xb: np.ndarray) -> dict:
    """The two filtered signals' distance in judged spans: RMS and largest, uV."""
    edge = int(EDGE_SEC * FS)
    d = np.abs(np.asarray(xa) - np.asarray(xb))[edge:max(edge, len(xa) - edge)] * 1000.0
    return {"rms_uv": float(np.sqrt(np.mean(d * d))) if d.size else 0.0, "max_uv": float(d.max()) if d.size else 0.0}


# ------------------------------------------------------------------ one record
def record(ds_key: str, name: str, raw: Path) -> tuple:
    """(raw mV at the record's own rate, that rate, labelled beat samples at 250 Hz, their classes): the channel
    munji_ai.data.loader picks, the labels as it reads them (BEAT_MAP, rescaled to 250 Hz)."""
    import wfdb

    from munji_ai.data.loader import _pick_channel, beat_classes, dataset_dir, load_record
    from munji_ai.data.registry import get

    ds = get(ds_key)
    stem = str(next(dataset_dir(ds, raw).rglob(f"{name}.hea")).with_suffix(""))
    rec = wfdb.rdrecord(stem)
    x = np.nan_to_num(np.asarray(rec.p_signal[:, _pick_channel(ds, rec)], dtype=np.float64))
    lab = load_record(ds_key, name, raw)
    return x, int(round(rec.fs)), np.asarray(lab.beat_samples, np.int64), beat_classes(lab)


def read_raw(ds_key: str, name: str, raw: Path) -> tuple:
    """(raw mV at 250 Hz, labelled beat samples, their classes, the record's own rate): a record at another rate is
    brought to 250 Hz by preprocess.resample_to, as munji_ai.data.loader reads it (its labels are rescaled the same
    way); a 250 Hz record is left as it is."""
    from munji_ai.data import preprocess as pp

    x, fs_in, lab_s, lab_c = record(ds_key, name, raw)
    return pp.resample_to(x, fs_in), lab_s, lab_c, fs_in


def models(gate_ckpt: Path, beat_ckpt: Path):
    """raw_golden.torch_models, loaded once a process."""
    key = (str(gate_ckpt), str(beat_ckpt))
    if key not in _MODELS:
        _MODELS[key] = RG.torch_models(Path(gate_ckpt), Path(beat_ckpt))
    return _MODELS[key]


def record_job(args: tuple, filters=None) -> tuple:
    """One record: (key, result or None, note). filters: raw -> the two signals compared, by WAYS (default: filtered,
    the training filter and the app's; chip_hp_eval.py gives its own two)."""
    ds_key, name, raw, gate_ckpt, beat_ckpt = args
    key = f"{ds_key}/{name}"
    try:
        x, lab_s, lab_c, fs_in = read_raw(ds_key, name, Path(raw))
        gate, beat = models(gate_ckpt, beat_ckpt)
        sig = (filters or filtered)(x)
        runs = {w: path(sig[w], gate, beat) for w in WAYS}
        out = compare(len(x), runs["train"], runs["app"], lab_s, lab_c)
        out.update(hours=len(x) / FS / 3600.0, distance=distance(sig["train"], sig["app"]), fs_in=fs_in)
        return key, out, ""
    except Exception as e:                                       # report, do not stop the run
        return key, None, f"{type(e).__name__}: {e}"


# ------------------------------------------------------------------ the bars
def pooled(per: dict, tag: str | None = None) -> dict:
    """Totals over the records of a source (None: all)."""
    mine = {k: r for k, r in per.items() if tag is None or k.startswith(tag + "/")}
    recs = list(mine.values())
    out = {"records": len(recs), "hours": sum(r["hours"] for r in recs), "windows": sum(r["windows"] for r in recs),
           "both_passed": sum(r["both_passed"] for r in recs), "same": sum(r["same"] for r in recs),
           "g1": {k: [(key, w) for key, r in mine.items() for w in r["g1"][k]] for k in ("beat", "rate")},
           "g1_exempt": {k: sum(r["g1_exempt"][k] for r in recs) for k in ("beat", "rate")},
           "b1": [(key, w) for key, r in mine.items() for w in r["b1"]],
           "b1_exempt": {k: sum(r["b1_exempt"][k] for r in recs) for k in ("windows", "unpaired", "class")},
           "moved": {},
           "ends": {k: sum(r["ends"][k] for r in recs) for k in ("g1", "b1", "windows")},
           "p_max": max((r["p_usable"]["max"] for r in recs), default=0.0),
           "p_mean": (sum(r["p_usable"]["mean"] * r["p_usable"]["frames"] for r in recs)
                      / max(1, sum(r["p_usable"]["frames"] for r in recs))),
           "uv_max": max((r["distance"]["max_uv"] for r in recs), default=0.0),
           "uv_rms": max((r["distance"]["rms_uv"] for r in recs), default=0.0)}
    for r in recs:
        for k, v in r["moved"].items():
            out["moved"][k] = out["moved"].get(k, 0) + v
    out["ec57"] = {}
    for w in WAYS:
        e = {"labels": 0, "detected": 0, "matched": 0, "PAC": {"tp": 0, "fp": 0, "fn": 0},
             "PVC": {"tp": 0, "fp": 0, "fn": 0}}
        for r in recs:
            got = r["ec57"][w]
            for k in ("labels", "detected", "matched"):
                e[k] += got[k]
            for c in ("PAC", "PVC"):
                for k in ("tp", "fp", "fn"):
                    e[c][k] += got[c][k]
        out["ec57"][w] = e
    return out


def share(a: int, b: int) -> str:
    return f"{a / b:.4f}" if b else "-"


def moved_line(moved: dict) -> str:
    """How far the paired beats moved, e.g. '0 ms 812, 4 ms 9 (largest 4 ms)'."""
    if not moved:
        return "no pairs"
    ks = sorted(int(k) for k in moved)
    head = ", ".join(f"{k * 1000.0 / FS:g} ms {moved[str(k)]}" for k in ks[:6])
    return head + (", ..." if len(ks) > 6 else "") + f" (largest {ks[-1] * 1000.0 / FS:g} ms)"


def row_line(key: str, w: dict) -> str:
    """A window that differs: where, and for B1 how its beats differ."""
    if "only_train" not in w:
        return f"{key} at {w['start_sec']:.0f} s"
    return (f"{key} at {w['start_sec']:.0f} s ({len(w['only_train']) + len(w['only_app'])} with no partner, "
            f"{len(w['changed'])} of another class)")


def ec57_line(e: dict) -> str:
    def cls(c):
        tp, fp, fn = e[c]["tp"], e[c]["fp"], e[c]["fn"]
        return f"{c} Se {share(tp, tp + fn)} +P {share(tp, tp + fp)} ({tp} tp, {fp} fp, {fn} fn)"

    return (f"QRS Se {share(e['matched'], e['labels'])} +P {share(e['matched'], e['detected'])} "
            f"({e['matched']} of {e['labels']} labelled, {e['detected']} detected); "
            + "; ".join(cls(c) for c in ("PVC", "PAC")))


def judge(per: dict, notes: list, judged_run: bool, missing: list) -> tuple:
    """(lines, passed or None when not judged, bars)."""
    lines, bars = [], {}
    if notes:
        lines.append(f"not read ({len(notes)}): " + "; ".join(f"{k}: {n}" for k, n in notes[:10]))
    for tag, label in SOURCES:
        t = pooled(per, tag)
        if not t["records"]:
            continue
        lines.append(f"{label}: {t['records']} records, {t['hours']:.0f} h, {t['windows']} judged beat windows")
        lines.append(f"  G1 beat windows passed differently {len(t['g1']['beat'])} (near the line, exempt "
                     f"{t['g1_exempt']['beat']}); rate windows {len(t['g1']['rate'])} "
                     f"(exempt {t['g1_exempt']['rate']})")
        ex = t["b1_exempt"]
        lines.append(f"  B1 windows passed both ways {t['both_passed']}: the same beats as EC57 pairs them "
                     f"{t['same']}; differ {len(t['b1'])}; exempt near a tie {ex['windows']} ({ex['unpaired']} beats "
                     f"with no partner, {ex['class']} pairs of another class)")
        lines.append(f"  (reported) the paired beats moved: {moved_line(t['moved'])}")
        lines.append(f"  (reported) P(usable) moved by {t['p_mean']:.2e} on average, {t['p_max']:.2e} at most; the "
                     f"signals {t['uv_rms']:.2f} uV RMS, {t['uv_max']:.2f} uV at most (the worst record)")
        lines.append(f"  (reported) at the ends ({t['ends']['windows']} beat windows): G1 {t['ends']['g1']}, B1 "
                     f"{t['ends']['b1']}")
        for w in WAYS:
            lines.append(f"  (reported) EC57, the {w} filter: {ec57_line(t['ec57'][w])}")
    t = pooled(per)
    bars["G1"] = not (t["g1"]["beat"] or t["g1"]["rate"])
    bars["B1"] = not t["b1"]
    for name, rows in (("G1", t["g1"]["beat"] + t["g1"]["rate"]), ("B1", t["b1"])):
        if rows:
            lines.append(f"{name} DIFFER: " + "; ".join(row_line(k, w) for k, w in rows[:12])
                         + (" ..." if len(rows) > 12 else ""))
    judged_run = judged_run and not missing and not notes
    if not judged_run:
        why = ([f"missing {', '.join(missing)}"] if missing else []) + (["records not read"] if notes else [])
        lines.append("-> not judged (a part, or a quick look" + (f"; {'; '.join(why)}" if why else "") + ")")
        return lines, None, bars
    passed = bars["G1"] and bars["B1"]
    lines.append("-> PASS: the app's filter changes nothing the gate and the beat model decide" if passed
                 else "-> FAIL: " + ", ".join(b for b in ("G1", "B1") if not bars[b])
                 + " (named above); the team decides")
    return lines, passed, bars


# ------------------------------------------------------------------ the run
def code_digest() -> str:
    """sha256 over this file and every file of munji_ai, by path inside the repo."""
    root = Path(__file__).resolve().parents[1]
    h = hashlib.sha256()
    for f in [Path(__file__).resolve(), Path(FP.__file__).resolve()] + sorted((root / "munji_ai").rglob("*.py")):
        h.update(str(f.relative_to(root)).encode())
        h.update(f.read_bytes())
    return h.hexdigest()


def file_sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def plan(raw: Path, n_icentia: int, n_edb: int, n_fantasia: int) -> tuple:
    """([(ds, name)], missing sources): the records of each source, as the docstring says."""
    import beat_check_more as BM

    from munji_ai.data.loader import list_records
    from munji_ai.eval.eval_beats_model import icentia_records

    names = {}
    try:
        names["icentia11k"] = [r for _, r in icentia_records(list_records("icentia11k", raw), 1,
                                                             C.MAX_RECORDS_PER_PATIENT["beat"])]
    except FileNotFoundError:
        names["icentia11k"] = []
    for ds in ("edb", "fantasia"):
        try:
            names[ds] = BM.records(ds, raw, set())[0]
        except FileNotFoundError:
            names[ds] = []
    jobs, missing = [], []
    for ds, lim in (("icentia11k", n_icentia), ("edb", n_edb), ("fantasia", n_fantasia)):
        got = names[ds][:lim] if lim >= 0 else names[ds]
        if not got:
            missing.append(ds)
        jobs += [(ds, n) for n in got]
    return jobs, missing


def checked(checkpoints: Path, exports: Path) -> tuple:
    """({"gate": path, "beat": path}, "") when both are the checkpoints the app's files were made from
    (app_reference.checkpoint_check), else (None, why)."""
    from munji_ai.inference import app_reference as AR

    ckpt = {}
    for key in ("gate", "beat"):
        p = Path(checkpoints) / AR.CHECKPOINTS[key]
        if not p.exists():
            return None, f"no {key} checkpoint at {p}"
        ok, what = AR.checkpoint_check(key, Path(checkpoints), Path(exports))
        if not ok:
            return None, f"{p} is not the {key} checkpoint the app's files were made from ({what}): refused"
        ckpt[key] = p
    return ckpt, ""


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", type=Path, default=C.RAW_DIR)
    ap.add_argument("--checkpoints", type=Path, default=Path("checkpoints"))
    ap.add_argument("--exports", type=Path, default=Path("exports"))
    ap.add_argument("--icentia", type=int, default=-1, help="Icentia11k records (-1: every one)")
    ap.add_argument("--edb", type=int, default=-1, help="EDB records (-1: every train and val one)")
    ap.add_argument("--fantasia", type=int, default=-1, help="Fantasia records (-1: every train and val one)")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--fresh", action="store_true", help="start again: what a stopped run kept is dropped")
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args(argv)

    ckpt, why = checked(a.checkpoints, a.exports)
    if ckpt is None:
        print(why)
        return 1
    t0 = time.time()
    jobs, missing = plan(a.raw, a.icentia, a.edb, a.fantasia)
    judged_run = a.icentia == -1 and a.edb == -1 and a.fantasia == -1
    print(f"  the gate and the beat model, the training filter and the app's: {len(jobs)} records "
          f"({', '.join(f'{ds} {sum(d == ds for d, _ in jobs)}' for ds, _ in SOURCES)}); missing: "
          f"{', '.join(missing) or 'none'}; the test split not read; {a.workers} workers", flush=True)
    if not jobs:
        print("no records: is the data drive connected?")
        return 1

    import shutil

    folder = a.out / KEPT
    if a.fresh and folder.exists():
        shutil.rmtree(folder)
    folder.mkdir(parents=True, exist_ok=True)
    sig = {"code": code_digest(), "gate": file_sha(ckpt["gate"]), "beat": file_sha(ckpt["beat"])}
    sig_file = folder / SIGNATURE
    if sig_file.exists() and json.loads(sig_file.read_text()) != sig:
        print(f"what a stopped run kept in {folder} was made with other code or checkpoints; to start again, the "
              "same command with --fresh")
        return 1
    sig_file.write_text(json.dumps(sig))
    per, notes = {}, []
    for ds, name in jobs:
        f = folder / f"{ds}__{name}.json"
        if f.exists():
            per[f"{ds}/{name}"] = json.loads(f.read_text())
    todo = [(ds, name, str(a.raw), str(ckpt["gate"]), str(ckpt["beat"])) for ds, name in jobs
            if f"{ds}/{name}" not in per]
    if per:
        print(f"  going on from where it stopped: {len(per)} of {len(jobs)} kept in {folder}", flush=True)
    if a.workers > 1:
        os.environ.setdefault("OMP_NUM_THREADS", "1")
        import multiprocessing
        from concurrent.futures import ProcessPoolExecutor, as_completed

        import gate_beat_filter_eval as M                    # by module name, so spawned workers find it

        ex = ProcessPoolExecutor(max_workers=a.workers, mp_context=multiprocessing.get_context("spawn"))
        results = (f.result() for f in as_completed([ex.submit(M.record_job, j) for j in todo]))
    else:
        results = (record_job(j) for j in todo)
    for i, (key, r, note) in enumerate(results):
        if r is None:
            notes.append((key, note))
        else:
            per[key] = r
            tmp = folder / (key.replace("/", "__") + ".json.part")
            tmp.write_text(json.dumps(r, default=float))
            tmp.replace(folder / (key.replace("/", "__") + ".json"))
        print(f"  {i + 1}/{len(todo)}  {key}  {time.time() - t0:.0f} s" + (f"  ({note})" if note else ""), flush=True)
    if a.workers > 1:
        ex.shutdown()
    per = {f"{ds}/{name}": per[f"{ds}/{name}"] for ds, name in jobs if f"{ds}/{name}" in per}
    lines, passed, bars = judge(per, notes, judged_run, missing)
    print("\nTHE GATE AND THE BEAT MODEL ON THE APP'S FILTER: THE SAME ANSWERS AS ON THE TRAINING FILTER?\n"
          + "\n".join(lines))
    a.out.mkdir(parents=True, exist_ok=True)
    path_out = a.out / OUT_FILE
    path_out.write_text(json.dumps({"lines": lines, "passed": passed, "bars": bars, "judged": passed is not None,
                                    "signature": sig, "records": per, "notes": [list(n) for n in notes],
                                    "missing": missing}, indent=1, default=float))
    print(f"\n{time.time() - t0:.0f} s; results in {path_out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
