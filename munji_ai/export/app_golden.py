"""The app's whole path on fixed signals, as the Dart port must give it back: exports/app_reference_golden.json
(step 5 of the single reference, 15 December 2026).

    python -m munji_ai.export.app_golden --tflite              # make the file; the app's TFLite files checked too
    python -m munji_ai.export.app_golden --check port.json     # a port's answers against the file
    python -m munji_ai.export.app_golden --check port.json --stages decoded filter   # a port built stage by stage
    python -m munji_ai.export.app_golden --only synthetic/vf   # a quick look at one case (written to --out)

Why. The Dart port runs the app's path from the patch's Bluetooth packets to the alerts. Each part was checked on
its own (the models' golden files, exports/beat_path_raw_golden.json for the filter and the beat path, the decision
layer's tests); nothing gave the port the whole path, stage by stage and in time. munji_ai.inference.app_reference
is that path in Python (steps 2 to 4). This file is its answers on fixed signals: the same packets go into the port,
and every stage must come out as here, at the same time. It checks that the port matches the reference, not that
the alerts are right (a synthetic case below sends a wrong alert, and the port must send it too).

The cases (fixed before running), no test split:
    synthetic   the 13 of experiments/app_reference_synthetic.py (step 2), each a part of the path: clean, vf, af,
                asystole, brady, profound, svt, svt_jitter, pvc, noise, lead_off, wct, small (65 min);
    real        300 s each, read as the evaluations read them, chosen by rule:
                cinc/<first true asystole>, cinc/<first true bradycardia>, cinc/<first false asystole>: the
                PhysioNet/CinC Challenge 2015 training records (name order) whose alarm is that and so labelled, the
                lead eval_rules_challenge2015 picks, 250 Hz, no sample missing in the 300 s before the alarm;
                fantasia/<first>: the first Fantasia record (name order) in the train or val split, at 250 Hz, from
                600 s. Their licences allow this (Open Data Commons Attribution v1.0, on their PhysioNet pages):
                the file names its sources. Icentia11k is not used (CC BY-NC-SA 4.0), nor EDB, whose own terms
                (European Society of Cardiology) keep commercial use for its CD-ROM.

The input is what the app receives (munji_ai/inference/ble_packets.py): each case as the patch's Bluetooth packets,
18 bytes each (the sequence number, then 8 samples as int16 counts of 1.5258789 uV), rounded to the nearest count,
whole packets only (svt and svt_jitter, 330 s, lose their last 4 samples). The sequence number starts at
SEQUENCE_START, so it wraps from 65535 to 0 after 60 s in every case, as it does every 35 min on the patch: a port
that tells time by it fails. The lead status is the app's for each packet (it has it from the LEAD characteristic):
off where any of the packet's samples is off in the case, else on. The patch always reports its leads, so the real
recordings, which say nothing of them, are given leads on (the decision layer then judges pauses and asystole
without the gate, as with the patch). The reference runs on the packets' samples as the app reads them (count x
0.0015258789 mV, float64), one packet a push.

What a case holds: name, source, why, seconds, packets, first_sequence, packets_b64 (the packets end to end),
lead_off_packets ([first, end) runs of packets with a lead off), quantization (samples past the int16 limits, the
largest rounding, samples left out) and "expected": as AppReference(trace=True) gives it (its module docstring says
what each stage is and when it runs): the decoded signal (how many samples, and every FILTER_EVERY-th, mV); the
filter (every FILTER_EVERY-th sample of the filtered signal, mV); the gate (P(usable) per 5 s block); the
patch-on; each beat window (usable, the window's mean P(usable), its beats, the beat model's smallest argmax
margin); the comparator; ShockableNet (and the namer's P(VT)); each rate window; the SVT tracker's events;
RhythmNet; the decision layer's calls in order; the alerts (t, kind, severity, source, and `at`, when the phone
could have it); the ECG recordings asked for; and the doctor's report.

How a port is checked (--check), the tolerances of exports/beat_path_raw_golden.json and one more:
    values      the decoded signal within 1e-9 mV and the same number of samples (new: the app's scale in float64
                gives the same value to the last digits, and a wrong scale, byte order or sign is off by a count,
                1.5e-3 mV, or more); the filter within 1e-6 mV; P(usable), and every model's probability, within 1e-4;
                a value known on one side only (a number against null or NaN) is out of its tolerance, null on
                both sides is the same (added 16 December 2026, below);
    decisions   the same, except a window whose mean P(usable) is within raw_golden.NEAR_LINE (1e-3) of its
                line (usable may go either way) and a beat window whose argmax margin is under 1e-3 (a beat may
                move a sample or change class);
    alerts      the same kinds at the same t, and `at` within 1e-6 s; the same calls in the same order, the same
                recordings, the same report.
    A case is "same" when nothing differs, "same within the tolerances" when only exempted decisions differ;
    "look" when decisions differ though every value is within its tolerance (a line or a threshold nearly tied,
    and what followed it); "DIFFERS" when a value is out of its tolerance or a stage is missing or misplaced.
--stages (added 15 December 2026, for a port built stage by stage): only the stages named are compared, each as
above; the others are "not checked", there or missing, and the result opens with "PARTIAL: n of 14 stages checked"
and names them. It passes when the stages named give the reference's answers; that is not the port matching. Without
--stages every stage is compared and a missing one DIFFERS: the port matches only so.
For version 2 (16 December 2026, export/app_golden_v2.py): every field of an alert row past `at` (its route and
cause) is compared exactly, a window row's "no_data" too, and check() takes the comparison (cmp). Version 1's rows
have neither, so its answers are compared as before.

Expected answer (written 15 December 2026, before any run; ours):
  E1. the 13 synthetic cases, from their packets, send the alerts experiments/app_reference_synthetic.py's run of
      14 December 2026 sent: 12 of 13 pass its judge, and noise sends VF/VT at 135 s (the packets move a sample by
      half a count at most, 0.76 uV);
  E2. the app's TFLite files give every case "same" or "same within the tolerances" (step 3: the same answers);
  E3. the same answers with the samples pushed 37 at a time as one packet at a time (tests/test_app_reference.py:
      the result does not depend on it): every case "same";
  E4. the file under 10 MB;
  E5. no sample of any case past the int16 limits (+-50 mV).
The real cases' alerts are recorded as they come: nothing is expected of them.

Changed 15 December 2026, before any result was read (Safa, after Furat's review): the input was float32 samples
in mV; it is now the Bluetooth packets, so the port starts where the app starts and its parser and scale are
checked too (the decoded stage), with the sequence number wrapping and the lead status per packet; E3 compared 37
with 250 samples a push; E5 is new.

First run (15 December 2026, Safa's Mac, 107 s): 17 cases, none missing. E1 as expected (12 of 13; noise VF/VT
at 135 s); E4 6.0 MB; E5 none. E2 and E3: 16 of 17, synthetic/svt_jitter "look" in both. Why (ours): its report
holds a NaN (fast_narrow's rate_before, not known), and the checker counted a NaN as unlike itself, so that case
could not come out "same" against anything, itself included (the app's TFLite files give it the same answers
pushed 8, 37 or 250 samples at a time, run on Linux). The file also held that NaN, which is not JSON: Dart's
jsonDecode refuses the whole file. Fixed the same day: a number that is not finite is written as null, the file
as strict JSON, and NaN and null compare as the same. No bar or tolerance changed. The real cases' alerts:
cinc/a142s (true asystole alarm at 300 s) pause at 300.0 s; cinc/b124s (true bradycardia) AF/AFL at 75.0 s;
cinc/a103l (false asystole) none; fantasia/f1o02 none.

The file's run, after the fix (15 December 2026, Safa's Mac, 107 s): E1 to E5 as expected. 12 of 13 synthetic
cases pass step 2's judge, noise sends VF/VT at 135 s; the app's TFLite files give 17 of 17 cases "same"; pushed
37 at a time, 17 of 17 "same"; 6.0 MB; no sample past the int16 limits. Every alert as in the first run.

Made again for the pause decision (written 15 December 2026, before any run): the beat check no longer holds a
pause (config.BEAT_CHECK_PAUSE off; docs/beat_check_pause.md), so a pause is decided when its window comes, as the
asystole always was. Expected: every answer as in the file before, but synthetic/asystole's: a pause at 125.0 s
(at 129.0 s) before its asystole at 127.5 s (at 131.5 s), in its alerts and its report's. Before, that pause waited
for the check, the asystole went out first, and a pause is not sent after an asystole already sent.
experiments/pause_check_off_eval.py checks this on the models first, three ways. Step 2's judge now allows a pause
before the asystole (experiments/app_reference_synthetic.ALLOWED): the absence episode escalates from pause to
asystole, as it did before the check. E1 to E5 as before.

Made again (15 December 2026, Safa's Mac, 55 s; experiments/pause_check_off_eval.py first: E1 to E5 as expected):
E1 to E5 as expected. 12 of 13 synthetic cases pass step 2's judge, noise sends VF/VT at 135 s; TFLite 17 of 17
"same"; pushed 37 at a time, 17 of 17 "same"; 6.0 MB; no sample past the int16 limits. synthetic/asystole: a pause
at 125.0 s, then its asystole at 127.5 s; every other case's alerts as before.

The checker and a value not known (16 December 2026, found in the review of the port's stage 2): a port value that
is null (or NaN) where the reference has a number passed as "same" in the decoded signal, the filter, a gate block,
a window's time and an alert's t and `at` (the difference was NaN, and NaN > tolerance is False), and a null gate
block or alert time stopped the checker (TypeError). Checked on synthetic/asystole through the stand-in models
before the fix: of eleven planted values, nine "same" and two crashes (tests/test_app_golden.py plants them). The
rule now, in every numeric comparison: a value known on one side only (a number against null or NaN, either way) is
out of its tolerance, so DIFFERS; null or NaN on both sides is the same (not known, both), as in the report since
15 December. Only the checker changed: the file, its tolerances and the reference's answers did not, so nothing
needs making again. Expected (written before the fix was run): each of the planted values DIFFERS and nothing
crashes; null on both sides, the same; a copy and every check before as before; the port's stages checked so far
(decoded, filter, gate) as before, since its test already requires every value finite.
Result (16 December 2026, Linux, the stand-in models): as expected. All eleven planted values DIFFERS, none
crashing, each line naming what came and what was expected; null on both sides the same; a number where the
reference has null DIFFERS; --check on a port with a null filter sample exits 1; every earlier check as before.

Not covered, to be agreed with the app side first: lost packets and new connections (a jump of the sequence number,
a sequence that starts again); whether the ECG keeps coming while a lead is off (this file assumes it does, with the
lead status off); the patch's first 30 s (it settles and sends no ECG) and charging (no ECG).

Reads the models (load_models: refused unless they are the ones the app's files were made from), the synthetic
cases' code (experiments/app_reference_synthetic.py, so it runs from the repository), --cinc-dir and --raw; writes
--out. A few minutes (an estimate).
"""

from __future__ import annotations

import argparse
import base64
import dataclasses
import importlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

from .. import config as C
from ..inference import ble_packets as BLE
from . import raw_golden as RG

FS = C.TARGET_FS
OUT = Path("exports/app_reference_golden.json")
CINC_DIR = Path("data/challenge2015")         # as experiments/detector_compare.CINC_DIR
FILTER_EVERY = 50                             # the decoded signal and the filter kept at 5 Hz: the file stays small
REAL_SEC = 300                                # each real case; a CinC alarm sits at 300 s
FANTASIA_FROM_SEC = 600
CHUNK, CHUNK_CHECK = BLE.SAMPLES, 37          # samples a push: the file's run (one packet), and E3's
SEQUENCE_START = BLE.SEQUENCE_MOD - 60 * FS // BLE.SAMPLES    # 63661: the sequence wraps after 60 s
TOL = {"decoded_mv": 1e-9, "filter_mv": 1e-6, "p": 1e-4, "near_line": RG.NEAR_LINE, "margin": 1e-3,
       "time_s": 1e-6}
LINES = {"beat": C.GATE_MIN_P["morphology"], "rate": C.GATE_MIN_P["rhythm"], "shockable": C.GATE_MIN_P["rhythm"],
         "rhythm": C.GATE_MIN_P["rhythm"]}
STAGES = ("decoded", "filter", "gate", "patch_on", "beat", "comparator", "shockable", "rate", "fast_narrow",
          "rhythm", "calls", "alerts", "recordings", "report")
INPUT = {
    "what": "the patch's ECG packets over Bluetooth, as the app receives them (munji_ai/inference/ble_packets.py)",
    "packet_bytes": BLE.PACKET.itemsize, "samples_per_packet": BLE.SAMPLES, "period_s": BLE.PERIOD_S,
    "layout": "the sequence number (uint16, little-endian), then 8 samples (int16, little-endian)",
    "mv_per_count": BLE.MV_PER_COUNT, "scale": "the app's DeviceConfig.uvPerLsb, 1.5258789 uV a count",
    "first_sequence": SEQUENCE_START, "sequence": "one more each packet, 65535 back to 0: after 60 s in every case",
    "lead": "lead_off_packets: [first, end) runs of packets with a lead off, as the app has it from the LEAD "
            "characteristic; every other packet has the leads on",
    "received_at": "not read: every time here is a sample time, the sample's index from the case's first / fs"}
PORT_FORMAT = ("{'cases': {name: {stage: ...}}}, each stage as in a case's 'expected'. Give the app's own parser the "
               "case's packets in order (18 bytes each, as one Bluetooth notification), give the AI each packet's "
               "samples with the lead status of lead_off_packets, and report every stage, 'decoded' first (the "
               "samples the parser gave: how many, and every filter_every-th in mV). Times are sample times, "
               "counted from the case's first sample, never from the sequence number, which wraps. A number that "
               "is not known (NaN) is null: JSON has no NaN.")
SOURCES = {
    "synthetic": "made here: experiments/app_reference_synthetic.py (step 2 of the single reference)",
    "cinc": "PhysioNet/CinC Challenge 2015, training set; Open Data Commons Attribution License v1.0. Clifford GD et "
            "al. The PhysioNet/Computing in Cardiology Challenge 2015: reducing false arrhythmia alarms in the ICU. "
            "Computing in Cardiology 2015;42:273-276",
    "fantasia": "PhysioNet Fantasia Database; Open Data Commons Attribution License v1.0. Iyengar N et al. Am J "
                "Physiol 1996;271:R1078-R1084",
    "physionet": "Goldberger AL et al. PhysioBank, PhysioToolkit, and PhysioNet. Circulation 2000;101(23):e215-e220",
}
VERDICTS = ("same", "same within the tolerances", "look", "DIFFERS")


# ------------------------------------------------------------------ plain values
def plain(v):
    """JSON-ready: numpy scalars and arrays, tuples and dataclasses as plain values; a number that is not finite
    (NaN: not known) as None, because JSON has no NaN (Dart's jsonDecode refuses it)."""
    if dataclasses.is_dataclass(v) and not isinstance(v, type):
        return plain(dataclasses.asdict(v))
    if isinstance(v, dict):
        return {str(k): plain(u) for k, u in v.items()}
    if isinstance(v, (list, tuple)):
        return [plain(u) for u in v]
    if isinstance(v, np.ndarray):
        return [plain(u) for u in v.tolist()]
    if isinstance(v, (np.floating, np.integer, np.bool_)):
        v = v.item()
    if isinstance(v, float) and not math.isfinite(v):
        return None
    return v


def lead_runs(flags) -> dict | None:
    """Lead status (per sample or per packet) as runs: None when nothing was reported, else
    {"off": [[first, end), ...]}."""
    if flags is None:
        return None
    f = np.asarray(flags, bool)
    edges = np.flatnonzero(np.diff(np.r_[0, f.astype(np.int8), 0]))
    return {"off": [[int(a), int(b)] for a, b in zip(edges[::2], edges[1::2])]}


def lead_flags(runs, n: int):
    if runs is None:
        return None
    f = np.zeros(n, bool)
    for a, b in runs["off"]:
        f[a:b] = True
    return f


def packets(case: dict) -> dict:
    """A case as the app receives it (module docstring): {"bytes": the packets end to end, "mv": their samples as
    the app reads them, "lead": per sample, "lead_packets": per packet, "clipped", "max_error_mv", "left_out"}."""
    raw = np.asarray(case["raw"], np.float64)
    n = raw.size // BLE.SAMPLES * BLE.SAMPLES
    counts, clipped = BLE.to_counts(raw[:n])
    data = BLE.pack(counts, SEQUENCE_START)
    mv = BLE.to_mv(BLE.unpack(data)[1])                     # read back from the bytes, as the port reads them
    lead = np.zeros(n, bool) if case["lead_off"] is None else np.asarray(case["lead_off"], bool)[:n]
    per_packet = lead.reshape(-1, BLE.SAMPLES).any(axis=1)
    return {"bytes": data, "mv": mv, "lead": np.repeat(per_packet, BLE.SAMPLES), "lead_packets": per_packet,
            "clipped": clipped, "max_error_mv": float(np.max(np.abs(raw[:n] - mv))) if n else 0.0,
            "left_out": int(raw.size - n)}


# ------------------------------------------------------------------ the cases
def _experiments(name: str):
    """A module of the repository's experiments folder (the synthetic cases live there)."""
    folder = str(Path(__file__).resolve().parents[2] / "experiments")
    if folder not in sys.path:
        sys.path.insert(0, folder)
    return importlib.import_module(name)


def synthetic_cases() -> list:
    S = _experiments("app_reference_synthetic")
    out = []
    for name in S.SEGMENTS:
        c = S.make_case(name)
        expect = ", ".join(f"{k} {lo:g} to {hi:g} s" for k, lo, hi in c.expect) or "no alert expected"
        out.append({"name": f"synthetic/{name}", "source": "synthetic", "raw": c.raw, "lead_off": c.lead_off,
                    "case": c, "why": f"step 2's case: {expect}"})
    return out


def cinc_case(cinc_dir: Path, kind: str, label: bool) -> dict | None:
    """The first CinC 2015 training record (name order) whose alarm is `kind` labelled `label`, its 300 s before
    the alarm on eval_rules_challenge2015's lead, at 250 Hz with no sample missing; None if there is none."""
    import wfdb

    from ..eval import eval_rules_challenge2015 as E

    for hea in sorted(Path(cinc_dir).rglob("*.hea")):
        stem = str(hea.with_suffix(""))
        head = wfdb.rdheader(stem)
        if E._alarm(head.comments or []) != (kind, label) or int(round(head.fs)) != FS:
            continue
        ch = E._pick_lead(head.sig_name)
        if ch is None:
            continue
        rec = wfdb.rdrecord(stem, sampto=min(int(REAL_SEC * FS), int(head.sig_len)))
        raw = np.asarray(rec.p_signal[:, ch], np.float64)
        if raw.size < REAL_SEC * FS or np.isnan(raw).any():
            continue
        return {"name": f"cinc/{hea.stem}", "source": "cinc", "raw": raw, "lead_off": None,
                "why": f"{'true' if label else 'false'} {kind} alarm at {REAL_SEC} s, lead {head.sig_name[ch]}"}
    return None


def fantasia_case(raw_root: Path) -> dict | None:
    """The first Fantasia record (name order) in the train or val split, at 250 Hz: 300 s from 600 s."""
    import wfdb

    from ..data import splits as SP
    from ..data.loader import _patient_id, _pick_channel, dataset_dir, list_records
    from ..data.registry import get

    ds = get("fantasia")
    for name in sorted(list_records("fantasia", raw_root)):
        if SP.assign(_patient_id(ds, name)) == "test":
            continue
        stem = str(next(dataset_dir(ds, raw_root).rglob(f"{name}.hea")).with_suffix(""))
        head = wfdb.rdheader(stem)
        a, b = FANTASIA_FROM_SEC * FS, (FANTASIA_FROM_SEC + REAL_SEC) * FS
        if int(round(head.fs)) != FS or int(head.sig_len) < b:
            continue
        rec = wfdb.rdrecord(stem, sampfrom=a, sampto=b)
        raw = np.asarray(rec.p_signal[:, _pick_channel(ds, rec)], np.float64)
        if np.isnan(raw).any():
            continue
        return {"name": f"fantasia/{name}", "source": "fantasia", "raw": raw, "lead_off": None,
                "why": f"resting sinus rhythm, {FANTASIA_FROM_SEC} to {FANTASIA_FROM_SEC + REAL_SEC} s"}
    return None


def real_cases(cinc_dir: Path, raw_root: Path) -> tuple:
    """([cases], [what was not found])."""
    got, missing = [], []
    for what, make in (("cinc true asystole", lambda: cinc_case(cinc_dir, "asystole", True)),
                       ("cinc true bradycardia", lambda: cinc_case(cinc_dir, "bradycardia", True)),
                       ("cinc false asystole", lambda: cinc_case(cinc_dir, "asystole", False)),
                       ("fantasia", lambda: fantasia_case(raw_root))):
        try:
            c = make()
        except (FileNotFoundError, StopIteration, OSError) as e:
            c, what = None, f"{what} ({type(e).__name__})"
        (got.append(c) if c is not None else missing.append(what))
    return got, missing


# ------------------------------------------------------------------ one case through the reference
def margin_keeping(models, margins: dict):
    """The same models, the beat model's smallest argmax margin kept per window start."""
    beat = models.beat

    def kept(X, at):
        P = np.asarray(beat(X, at))
        top2 = np.sort(P, axis=-1)[..., -2:]
        for a, m in zip(np.asarray(at).reshape(-1), (top2[..., 1] - top2[..., 0]).min(axis=-1)):
            margins[int(a)] = float(m)
        return P
    return dataclasses.replace(models, beat=kept)


def window_mean(p5: list, start: int, end: int):
    """A window's mean P(usable), as AppReference._usable takes it; None with no whole block."""
    from ..inference import app_reference as AR

    seg = p5[max(0, start) // AR.QLEN:end // AR.QLEN]
    return float(np.mean(seg)) if seg else None


def answers(mv, lead_off, models, chunk: int = CHUNK) -> dict:
    """One case's expected answers (module docstring): the reference run on the packets' samples (mV)."""
    from ..inference import app_reference as AR

    raw = np.asarray(mv, np.float64)
    margins = {}
    ref = AR.run(raw, margin_keeping(models, margins), lead_off=lead_off, chunk=chunk, trace=True)
    tr = ref.trace
    p5 = [e["p"] for e in tr if e["stage"] == "gate"]
    lens = {"beat": AR.BEAT_LEN, "rate": AR.RATE_LEN, "shockable": AR.SHOCK_LEN, "rhythm": AR.RHYTHM_LEN}
    out = {"decoded": {"samples": int(raw.size), "mv": [float(v) for v in raw[::FILTER_EVERY]]},
           "filter": [float(v) for v in RG.model_path(raw)[::FILTER_EVERY]],
           "gate": [[e["start"], e["p"]] for e in tr if e["stage"] == "gate"],
           "patch_on": plain(ref.patch_on)}
    for stage in ("beat", "comparator", "shockable", "rate", "fast_narrow", "rhythm"):
        rows = []
        for e in tr:
            if e["stage"] != stage:
                continue
            row = {k: plain(v) for k, v in e.items() if k != "stage"}
            if stage in lens:
                end = int(round(e["t"] * FS))
                row["mean"] = window_mean(p5, end - lens[stage], end)
            if stage == "beat":
                row["margin"] = margins.get(end - AR.BEAT_LEN)
            rows.append(row)
        out[stage] = rows
    held = {(e["t"], e["name"]): e["held"] for e in tr if e["stage"] == "call"}
    out["calls"] = [[t, name, held.get((t, name))] for t, name in ref.calls]
    out["alerts"] = [[a.t, a.kind, a.severity, a.source, a.at] for a in ref.alerts]
    out["recordings"] = [[at, r.t, r.start, r.end, r.reason, r.shadow_name] for at, r in ref.recordings]
    rep = plain(ref.report())
    rep.pop("reference", None)                          # how it ran (the backend), not an answer
    out["report"] = rep
    return out


# ------------------------------------------------------------------ the comparison
def _close(a, b, tol: float) -> bool:
    """Nested values: numbers within tol (relative past 1), everything else equal; a number that is not finite
    counts as None (not known), so NaN and null are the same."""
    a, b = (None if isinstance(v, float) and not math.isfinite(v) else v for v in (a, b))
    if isinstance(a, bool) or isinstance(b, bool) or a is None or b is None or isinstance(a, str):
        return a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(float(a) - float(b)) <= tol * max(1.0, abs(float(a)))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_close(a[k], b[k], tol) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_close(u, v, tol) for u, v in zip(a, b))
    return a == b


def _num(v) -> float:
    """A JSON number as a float; null, NaN, infinity and anything that is not a number as NaN (not known)."""
    if isinstance(v, bool) or not isinstance(v, (int, float, np.integer, np.floating)):
        return math.nan
    x = float(v)
    return x if math.isfinite(x) else math.nan


def _one_sided(e, g) -> bool:
    """A value known on one side only: a number against null or NaN, either way."""
    return math.isnan(_num(e)) != math.isnan(_num(g))


def _off(e, g, tol: float) -> bool:
    """g is not e within tol (absolute): a value known on one side only is off; not known on both sides is not."""
    a, b = _num(e), _num(g)
    if math.isnan(a) or math.isnan(b):
        return math.isnan(a) != math.isnan(b)
    return abs(a - b) > tol


def _seq(v):
    """A list of values (a JSON array, or an array from the run), or None when it is not one."""
    if isinstance(v, np.ndarray):
        return v.tolist()
    return list(v) if isinstance(v, (list, tuple)) else None


def _diffs(e: list, g: list) -> np.ndarray:
    """Per value of g against e (the same length): |difference|; inf where a value is known on one side only; 0
    where it is known on neither."""
    a, b = np.array([_num(v) for v in e], float), np.array([_num(v) for v in g], float)
    na, nb = np.isnan(a), np.isnan(b)
    with np.errstate(invalid="ignore"):
        d = np.abs(a - b)
    return np.where(na | nb, np.where(na == nb, 0.0, np.inf), d)


def _shown(v) -> str:
    """A value as the line shows it: null, nan, inf, or the value."""
    return "null" if v is None else str(float(v)) if isinstance(v, (float, np.floating)) else f"{v}"


def _secs(v) -> str:
    x = _num(v)
    return _shown(v) if math.isnan(x) else f"{x:.3f}"


def _alert_shown(a) -> str:
    """An alert row as a checker line shows it: its kind and t, and any field past `at` (version 2's route)."""
    return f"{a[1]} at {_secs(a[0])} s" + (f" {list(a[5:])}" if len(a) > 5 else "")


def _samples_off(stage: str, e, g, tol: float) -> str | None:
    """The decoded signal or the filter (every FILTER_EVERY-th sample, mV): the line saying how g is off, or None."""
    a, b = _seq(e), _seq(g)
    if b is None or len(b) != len(a):
        return f"{stage}: {'no list of' if b is None else len(b)} samples, expected {len(a)}"
    d = _diffs(a, b)
    if not d.size or d.max() <= tol:
        return None
    i = int(np.argmax(d))
    if math.isinf(d[i]):
        return f"{stage}: {_shown(b[i])} at sample {i * FILTER_EVERY}, expected {_shown(a[i])}"
    return f"{stage}: {d[i]:.2e} mV at sample {i * FILTER_EVERY}"


def _near(mean, line: float) -> bool:
    return mean is not None and abs(mean - line) < TOL["near_line"]


def compare(exp: dict, got: dict, stages=STAGES) -> dict:
    """A port's answers against a case's: {"verdict", "values": [...], "decisions": [...], "exempt": {...},
    "not_checked": [...]}. Only `stages` are compared (every stage by default); the others are not checked, there
    or missing."""
    want = set(stages)
    skipped = [s for s in STAGES if s not in want]
    values, decisions, exempt = [], [], {"near the line": 0, "near a tie": 0}
    for stage in STAGES:
        if stage in want and stage not in got:
            values.append(f"{stage}: missing")
    if values:
        return {"verdict": "DIFFERS", "values": values, "decisions": decisions, "exempt": exempt,
                "not_checked": skipped}
    if "decoded" in want:
        d_e, d_g = exp["decoded"], got["decoded"] if isinstance(got["decoded"], dict) else {}
        if d_g.get("samples") != d_e["samples"]:
            values.append(f"decoded: {d_g.get('samples')} samples, expected {d_e['samples']}")
        else:
            line = _samples_off("decoded", d_e["mv"], d_g.get("mv"), TOL["decoded_mv"])
            if line:
                values.append(line)
    if "filter" in want:
        line = _samples_off("filter", exp["filter"], got["filter"], TOL["filter_mv"])
        if line:
            values.append(line)
    for stage, keys in (("gate", None), ("comparator", ("beats",)), ("shockable", ("p", "p_vt", "mean")),
                        ("rhythm", ("p", "mean")), ("beat", ("mean",)), ("rate", ("mean",))):
        if stage not in want:
            continue
        e, g = exp[stage], got[stage]
        if len(e) != len(g):
            values.append(f"{stage}: {len(g)} rows, expected {len(e)}")
            continue
        for re_, rg in zip(e, g):
            if stage == "gate":
                if (not isinstance(rg, (list, tuple)) or len(rg) != len(re_) or re_[0] != rg[0]
                        or _off(re_[1], rg[1], TOL["p"])):
                    values.append(f"gate: block at {re_[0]}: {rg} for {re_}")
                    break
                continue
            if _off(re_["t"], rg.get("t"), TOL["time_s"]):
                values.append(f"{stage}: a row at {rg.get('t')} s, expected {re_['t']} s")
                break
            bad = [k for k in keys if not _close(re_.get(k), rg.get(k), TOL["p"])] if stage != "comparator" else [
                k for k in keys if not _comparator_close(re_[k], rg.get(k))]
            if bad:
                values.append(f"{stage} at {re_['t']} s: {', '.join(bad)}")
                break
    for stage in [s for s in ("beat", "rate", "shockable", "rhythm") if s in want]:
        for re_, rg in zip(exp[stage], got[stage]):
            for k in [k for k in ("usable", "lead_off", "findings", "beats", "no_data")
                      if k in re_ and not _close(re_[k], rg.get(k), 0.0)]:
                if k == "usable" and (_near(re_.get("mean"), LINES[stage]) or _near(rg.get("mean"), LINES[stage])):
                    exempt["near the line"] += 1
                elif stage == "beat" and k == "beats" and tied(re_, rg):
                    exempt["near a tie"] += 1
                else:
                    decisions.append(f"{stage} at {re_['t']} s: {k}")
    for re_, rg in zip(exp["comparator"], got["comparator"]) if "comparator" in want else ():
        if [b[2:] for b in re_["beats"]] != [b[2:] for b in rg.get("beats", [])]:
            decisions.append(f"comparator at {re_['t']} s: unlike or plausible")
    for stage in [s for s in ("patch_on", "fast_narrow", "calls", "recordings", "report") if s in want]:
        if not _close(exp[stage], got[stage], TOL["time_s"]):
            decisions.append(f"{stage}")
    ea, ga = (exp["alerts"], got["alerts"]) if "alerts" in want else ([], [])
    unknown = [(k, j) for k, (a, b) in enumerate(zip(ea, ga)) for j in (0, 4) if _one_sided(a[j], b[j])]
    if unknown:
        k, j = unknown[0]
        values.append(f"alerts: alert {k}'s {'t' if j == 0 else 'at'} is {_shown(ga[k][j])}, expected "
                      f"{_shown(ea[k][j])}")
    elif len(ea) != len(ga) or any(list(a[1:4]) + list(a[5:]) != list(b[1:4]) + list(b[5:])
                                   or _off(a[0], b[0], TOL["time_s"]) or _off(a[4], b[4], TOL["time_s"])
                                   for a, b in zip(ea, ga)):
        decisions.append("alerts: " + "; ".join(_alert_shown(a) for a in ga[:6])
                         + f" (expected: {'; '.join(_alert_shown(a) for a in ea[:6]) or 'none'})")
    if values:
        verdict = "DIFFERS"
    elif decisions:
        verdict = "look"
    elif sum(exempt.values()):
        verdict = "same within the tolerances"
    else:
        verdict = "same"
    return {"verdict": verdict, "values": values, "decisions": decisions, "exempt": exempt, "not_checked": skipped}


def tied(re_: dict, rg: dict) -> bool:
    """A beat window where two classes nearly tie at a sample, by either side's margin (none: not read)."""
    return min(1.0 if m is None else float(m) for m in (re_.get("margin"), rg.get("margin"))) < TOL["margin"]


def _comparator_close(e, g) -> bool:
    """The comparator's beats: the same samples, P(ventricular) within the tolerance."""
    if not isinstance(g, list) or len(e) != len(g):
        return False
    return all(b[0] == c[0] and not _off(b[1], c[1], TOL["p"]) for b, c in zip(e, g))


def check(golden: dict, port: dict, stages=None, cmp=None) -> tuple:
    """(lines, every case same or same within the tolerances). stages: the stages compared, every one by default
    (--stages); a name not among STAGES, or none, is refused (ValueError). With fewer than all, the first line says
    PARTIAL and which stages were not checked. cmp: the comparison (compare by default; app_golden_v2 adds to it)."""
    cmp = compare if cmp is None else cmp
    if stages is not None:
        unknown = sorted(set(stages) - set(STAGES))
        if unknown or not stages:
            raise ValueError(f"stages {unknown or '(none)'}: the stages are {', '.join(STAGES)}")
    chosen = STAGES if stages is None else tuple(s for s in STAGES if s in set(stages))
    skipped = [s for s in STAGES if s not in chosen]
    lines, ok = [], True
    if skipped:
        lines.append(f"PARTIAL: {len(chosen)} of {len(STAGES)} stages checked ({', '.join(chosen)}); not checked: "
                     f"{', '.join(skipped)}")
    cases = port.get("cases", {})
    for case in golden["cases"]:
        got = cases.get(case["name"])
        if got is None:
            lines.append(f"{case['name']}: not in the port's file")
            ok = False
            continue
        r = cmp(case["expected"], got, chosen)
        ok = ok and r["verdict"] in VERDICTS[:2]
        ex = ", ".join(f"{k} {n}" for k, n in r["exempt"].items() if n)
        lines.append(f"{case['name']}: {r['verdict']}" + (f" (exempt: {ex})" if ex else ""))
        lines += [f"    {d}" for d in (r["values"] + r["decisions"])[:6]]
    return lines, ok


# ------------------------------------------------------------------ the run
def make(cases: list, models_of, tflite_of=None, chunk_check: bool = True) -> tuple:
    """(the file's dict without its header, lines): every case's answers; the chunk check (E3) and, with
    tflite_of, the TFLite check (E2). models_of / tflite_of: case -> Models."""
    out, lines, checks = [], [], {"chunks_37": {}, "tflite": {}}
    for c in cases:
        t0 = time.time()
        pk = packets(c)
        exp = answers(pk["mv"], pk["lead"], models_of(c))
        rec = {"name": c["name"], "source": c["source"], "why": c["why"], "seconds": pk["mv"].size / FS,
               "packets": len(pk["bytes"]) // BLE.PACKET.itemsize, "first_sequence": SEQUENCE_START,
               "packets_b64": base64.b64encode(pk["bytes"]).decode("ascii"),
               "lead_off_packets": lead_runs(pk["lead_packets"])["off"],
               "quantization": {"clipped": pk["clipped"], "max_error_mv": pk["max_error_mv"],
                                "samples_left_out": pk["left_out"]},
               "expected": exp}
        out.append(rec)
        note = []
        if chunk_check:
            r = compare(exp, answers(pk["mv"], pk["lead"], models_of(c), chunk=CHUNK_CHECK))
            checks["chunks_37"][c["name"]] = r["verdict"]
            note.append(f"37 at a time: {r['verdict']}")
        if tflite_of is not None:
            r = compare(exp, answers(pk["mv"], pk["lead"], tflite_of(c)))
            checks["tflite"][c["name"]] = {k: r[k] for k in ("verdict", "values", "decisions", "exempt")}
            note.append(f"TFLite: {r['verdict']}")
        alerts = "; ".join(f"{a[1]} at {a[0]:.1f} s" for a in exp["alerts"]) or "no alert"
        lines.append(f"  {c['name']:<28} {pk['mv'].size / FS:5.0f} s  {alerts}  [{'; '.join(note)}]  "
                     f"{time.time() - t0:.0f} s")
    return {"checks": checks, "cases": out}, lines


def judged_synthetic(cases: list, body: dict) -> dict:
    """{name: whether experiments/app_reference_synthetic.judge passes its alerts} for the synthetic cases."""
    from types import SimpleNamespace

    S = _experiments("app_reference_synthetic")
    got = {x["name"]: x["expected"]["alerts"] for x in body["cases"]}
    return {c["name"]: bool(S.judge(c["case"], [SimpleNamespace(t=r[0], kind=r[1], severity=r[2])
                                                for r in got[c["name"]]])["pass"])
            for c in cases if c["source"] == "synthetic" and c["name"] in got}


def expected_lines(cases: list, body: dict, size_mb: float, synthetic_pass: dict) -> list:
    """E1 to E5, as written before the run."""
    names = [c["name"] for c in body["cases"]]
    syn = [n for n in names if n.startswith("synthetic/")]
    lines = []
    if syn:
        passed = [n for n in syn if synthetic_pass.get(n)]
        noise = next((c for c in body["cases"] if c["name"] == "synthetic/noise"), None)
        vf135 = noise is not None and any(a[1] == "VF/VT" and abs(a[0] - 135.0) < 1e-6
                                          for a in noise["expected"]["alerts"])
        e1 = len(syn) == 13 and len(passed) == 12 and "synthetic/noise" not in passed and vf135
        lines.append(f"E1. synthetic cases passing step 2's judge: {len(passed)} of {len(syn)}; noise VF/VT at 135 s: "
                     f"{'yes' if vf135 else 'no'} -> " + ("as expected" if e1 else "NOT as expected (or a part)"))
    t = body["checks"]["tflite"]
    if t:
        good = sum(v["verdict"] in VERDICTS[:2] for v in t.values())
        lines.append(f"E2. TFLite: {good} of {len(t)} cases same or same within the tolerances -> "
                     + ("as expected" if good == len(t) else "NOT as expected"))
    else:
        lines.append("E2. TFLite: not run (--tflite)")
    k = body["checks"]["chunks_37"]
    if k:
        same = sum(v == "same" for v in k.values())
        lines.append(f"E3. pushed 37 at a time: {same} of {len(k)} cases the same as one packet at a time -> "
                     + ("as expected" if same == len(k) else "NOT as expected"))
    lines.append(f"E4. the file: {size_mb:.1f} MB -> " + ("as expected" if size_mb < 10 else "NOT as expected"))
    q = {x["name"]: x["quantization"]["clipped"] for x in body["cases"]}
    hit = [f"{n} ({v})" for n, v in q.items() if v]
    lines.append(f"E5. samples past the int16 limits: {sum(q.values())}" + (f", in {', '.join(hit)}" if hit else "")
                 + " -> " + ("as expected" if not hit else "NOT as expected"))
    return lines


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", type=Path, help="a port's answers (JSON): compare them with --golden")
    ap.add_argument("--stages", nargs="+", choices=STAGES, default=None,
                    help="with --check: compare only these stages, for a port built stage by stage (PARTIAL); "
                         "every stage by default")
    ap.add_argument("--golden", type=Path, default=OUT)
    ap.add_argument("--tflite", action="store_true", help="also run the app's TFLite files and compare (E2)")
    ap.add_argument("--only", nargs="*", default=None, help="case names, or synthetic / real")
    ap.add_argument("--checkpoints", type=Path, default=Path("checkpoints"))
    ap.add_argument("--exports", type=Path, default=Path("exports"))
    ap.add_argument("--cinc-dir", type=Path, default=CINC_DIR)
    ap.add_argument("--raw", type=Path, default=C.RAW_DIR)
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args(argv)

    if a.check is not None:
        if not a.golden.exists() or not a.check.exists():
            print(f"no {a.golden if not a.golden.exists() else a.check}")
            return 1
        lines, ok = check(json.loads(a.golden.read_text()), json.loads(a.check.read_text()), a.stages)
        partial = bool(lines) and lines[0].startswith("PARTIAL")
        end = ("\n-> the port gives the reference's answers" + (" on the stages checked only (PARTIAL)" if partial
                                                                  else "")) if ok else "\n-> it does not (above)"
        print("\n".join(lines) + end)
        return 0 if ok else 1

    from ..inference.app_reference import load_models

    t0 = time.time()
    try:
        torch_models = load_models("torch", a.checkpoints, a.exports)
    except Exception as e:                                    # refused: not the app's checkpoints, or none
        print(f"PyTorch models: {e}")
        return 1
    tfl = None
    if a.tflite:
        try:
            tfl = load_models("tflite", a.checkpoints, a.exports)
        except Exception as e:
            print(f"TFLite models: {e} (pip install ai-edge-litert==2.3.0)")
            return 1
    want = a.only or []
    names, groups = [w for w in want if "/" in w], {w for w in want if "/" not in w}
    cases, missing = [], []
    if not want or "synthetic" in groups or any(n.startswith("synthetic/") for n in names):
        cases += synthetic_cases()
    if not want or "real" in groups or any(not n.startswith("synthetic/") for n in names):
        got, missing = real_cases(a.cinc_dir, a.raw)
        cases += got
    if names:
        cases = [c for c in cases if c["name"] in names or ("synthetic" in groups and c["source"] == "synthetic")
                 or ("real" in groups and c["source"] != "synthetic")]
    if not cases:
        print("no case")
        return 1
    print(f"  {len(cases)} cases ({', '.join(c['name'] for c in cases)}); not found: {', '.join(missing) or 'none'}",
          flush=True)
    body, lines = make(cases, lambda c: torch_models, (lambda c: tfl) if tfl is not None else None)
    print("\n".join(lines))
    synthetic_pass = judged_synthetic(cases, body)
    doc = {"format": "MUNJI app reference golden, version 1", "made": time.strftime("%Y-%m-%d"),
           "by": "munji_ai/export/app_golden.py", "reference": "munji_ai/inference/app_reference.py",
           "fs": FS, "input": INPUT, "filter_every": FILTER_EVERY, "tolerances": TOL, "lines": LINES,
           "filter": plain(RG.filter_coefficients()), "expected_from": "PyTorch, as the other golden files",
           "sources": SOURCES, "cases_not_found": missing, "port_format": PORT_FORMAT, **body}
    doc = plain(doc)                                          # NaN as null: strict JSON, as Dart reads it
    size_mb = len(json.dumps(doc, separators=(",", ":"), allow_nan=False).encode()) / 1e6
    exp_lines = expected_lines(cases, body, size_mb, synthetic_pass)
    doc["expected_answer"] = exp_lines
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(doc, separators=(",", ":"), allow_nan=False))
    print("\n" + "\n".join(exp_lines))
    print(f"\n{time.time() - t0:.0f} s; wrote {a.out} ({size_mb:.1f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
