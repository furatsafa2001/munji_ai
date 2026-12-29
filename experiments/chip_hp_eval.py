"""F1: does the device's own high-pass at 0.05 Hz change what the AI decides? (22 December 2026)

    caffeinate -i python experiments/chip_hp_eval.py                          # both parts, every record, judged
    caffeinate -i python experiments/chip_hp_eval.py --part A --only rhythm   # one part, one model: side by side
    python experiments/chip_hp_eval.py --part A --max-records 1               # a quick try, not judged
    python experiments/chip_hp_eval.py --part B --max-records 2               # a quick try, not judged
    caffeinate -i python experiments/chip_hp_eval.py --part A --chip-hz 0.02 0.01      # F2 (23 December): other values

Why
---
The final test waits for the device's filters. The board's capacitor (C31) cannot be changed now: it goes into the
new board, after manufacturing. So the filter spec is fixed now and the AI is tested against it:
    - the chip's digital high-pass (MAX30003's DHPF, 0.5 Hz) off;
    - the analog high-pass (C31 with the chip's internal resistor, first order) at 0.05 Hz or lower, the bound of the
      AHA/ACC/HRS recommendations (Kligfield et al., Circulation 2007;115:1306-24,
      doi:10.1161/CIRCULATIONAHA.106.180200).
The board is then designed to the spec and measured after manufacturing. If 0.05 Hz changes nothing the AI decides, a
board that meets the spec gives the AI the signal it was judged on.

The spec's arithmetic (ours): f = 1 / (2 pi R C), R 320 to 600 kOhm (the MAX30003 datasheet). With 22 uF: 0.012 to
0.023 Hz. At half the marked capacitance (a ceramic capacitor loses some under voltage): 0.045 Hz at 320 kOhm, still
within 0.05 Hz.

It must be measured, not assumed: at today's 1 uF (about 0.35 Hz) filter_window_eval.py reported, not judged, 34
false AF alerts on nsrdb against the training filter's 2 (14 December 2026).

What runs (fixed 22 December 2026, before any run)
--------------------------------------------------
The chip's high-pass is filter_window_eval.chip_front at CHIP_SPEC_HZ (0.05 Hz), DHPF off, before the app's filter.
No test split: both scripts this one builds on read train and val patients only, and the loaders' guard stands.

Part A, RhythmNet and ShockableNet: filter_window_eval.run_model, as it is, at the app's look-ahead (4 s), kept in
checkpoints/chip_hp/<model>/. Three signals a recording: the training filter, the app's filter (w4), and the app's
filter after the chip's high-pass (chip). Judged, the bars w4 passed on 14 December 2026, on chip against the training
filter in the same run:
    A1  (S1) every sustained VF/VT episode caught;
    A2  (S2) 0.29 false VF/VT alarms per patient-day or fewer (Poole et al., J Cardiovasc Electrophysiol 2022);
    A3  (R1) AF episodes of 6 minutes or more: at least as many caught as with the training filter;
    A4  (R2) false AF alerts on nsrdb: no more than with the training filter.
Reported, not judged: every count of chip beside w4, every recording whose alarms or episodes differ between them, and
whether the training column gives back filter_window_eval.REFERENCE (14 December's numbers).

Part B, the quality gate and the beat model: gate_beat_filter_eval.py's records, windows, pairing (EC57, 150 ms) and
near-line and near-tie exemptions, kept in checkpoints/chip_hp/gate_beat/. Its run of 15 December 2026 compared the
training filter with the app's and failed as written (7 gate windows holding 50 Hz hum, 125 of 88,048 beat windows);
the project owner kept the app's filter with those known limits. So the baseline here is the app's filter, against the
app's filter after the chip's high-pass. Judged, no worse than the change accepted on 15 December (each limit is that
run's own number):
    B1  no rate window passes one way only (outside the near-line exemption), and at most 7 beat windows do;
    B2  of the beat windows passed both ways, at most 125 give beats that differ as EC57 pairs them;
    B3  in every source, EC57's QRS sensitivity and positive predictivity the same to four places, and PVC and PAC
        true and false positives within 9 beats.
Reported: how far the paired beats move (ms); the signals' distance (RMS and largest, uV) and P(usable)'s (mean and
largest) in judged spans; every window that differs, named.

Verdict. PASS only if A1 to A4 and B1 to B3 all pass, on every record: the spec stands (DHPF off, the analog high-pass
at 0.05 Hz or lower), and the final test may run once the team decides how the chip goes into it. Any bar fails: FAIL,
the recordings and windows are named, nothing changes, and the team decides. A part of the runs, a quick try or a
record not read: not judged.

Not covered. The chip's digital 40 Hz low-pass stays on in the device and is not modelled here: its coefficients are
not published; it is linear phase, at the band's top edge.

Expected (ours, written 22 December 2026, before any run)
---------------------------------------------------------
Part A: A1 to A4 pass; chip within an alarm or two of w4 in every count. On the synthetic ECG of
tests/test_windowed_path.py the chip's high-pass moves the app's signal by 17.5 uV RMS at 0.35 Hz and by 2.6 uV at
0.05 Hz, under the gap between the training filter and the app's on real records (3.95 uV RMS in the worst record,
gate_beat_filter_eval.py, 15 December).
Part B: B1 to B3 pass, with fewer differing windows than 15 December's: no hum difference here, since the chip's
high-pass leaves 50 and 60 Hz as they are. Beats at the 15-sample floor (config.BEAT_MIN_REGION_MS) may still come and
go in a handful of windows.

Result of F1 (run 22 and 23 December 2026, every record: 199 recordings for ShockableNet, 88 for RhythmNet, 138 for
Part B): FAIL: A3, A4, B1, B2 and B3. Nothing changes; the team decides. The training column gave back 14 December's
numbers.
    A1  83 of 83 sustained VF/VT episodes                                                              pass
    A2  0.144 false VF/VT alarms per patient-day                                                       pass
    A3  179 of 187 AF episodes of 6 minutes or more, the training filter 180 (ltafdb/15 loses one)     FAIL
    A4  4 false AF alerts on nsrdb, the training filter 2 (one more each in 16539 and 19090)           FAIL
    B1  rate windows 0; 89 beat windows passed one way only (Icentia11k 80, 73 of them in p00081_s39;
        EDB 9)                                                                                         FAIL
    B2  635 of 88,041 beat windows differ (Icentia11k 192, EDB 254, Fantasia 189)                      FAIL
    B3  Icentia11k QRS sensitivity 0.9994 -> 0.9995; Fantasia PAC fp 418 -> 454                        FAIL
    Reported. RhythmNet's windows on the other side of the threshold: 1,081 of 499,750 (w4: 144). Part B's signals in
    the worst record: 4.73 (Icentia11k), 16.85 (EDB) and 16.15 uV RMS (Fantasia).
    Against the expected answer: A1 and A2 passed; A3, A4 and B1 to B3 did not. More windows differ than on 15
    December, not fewer.

F2: the chip's high-pass at 0.02 and 0.01 Hz (23 December 2026, written before any run)
---------------------------------------------------------------------------------------
Why. F1's 0.05 Hz is not a spec that changes nothing. The board's capacitor can be larger: with R 320 to 600 kOhm
(the MAX30003 datasheet), 22 uF gives 0.012 to 0.023 Hz and 47 uF 0.0056 to 0.011 Hz (ours, f = 1 / (2 pi R C)). This
run measures how the change shrinks as the high-pass moves down, so the team and the hardware engineer can choose the
capacitor.

What runs. Parts A and B as in F1, with --chip-hz 0.02 0.01: each value is its own column beside the training filter
and the app's filter, in one pass (a recording is read once, and its training and app signals are run once, not once a
value). Each value's results are kept in its own folder (checkpoints/chip_hp/hz0.02/, hz0.01/), and F1's stay where
they are. Every value is judged with F1's bars A1 to A4 and B1 to B3, unchanged, and has its own verdict. No test
split, as in F1.
    caffeinate -i python experiments/chip_hp_eval.py --part A --chip-hz 0.02 0.01
    caffeinate -i python experiments/chip_hp_eval.py --part B --chip-hz 0.02 0.01
    python experiments/chip_hp_eval.py --chip-hz 0.02 0.01            # after both: the verdicts, from what they kept

Expected (ours, written 23 December 2026, before any run). The signal's change from the chip scales with the cut-off
(0.05, 0.02, 0.01 Hz: 2.58, 1.03, 0.52 uV RMS on the synthetic ECG, tests/test_chip_hp_eval.py). If the models'
changes scale the same way:
    0.02 Hz: about 0.4 of F1's. A1 and A2 pass; A3 and A4 at or next to the training filter's (could pass or miss by
        one); B1 about 36 beat windows, B2 about 250, PAC fp about +14: Part B fails.
    0.01 Hz: about 0.2 of F1's. A1 to A4 likely pass; B1 about 18 beat windows, B2 about 130, PAC fp about +7: B1
        likely still fails, B2 and B3 near their bars.
B1's bar (7, the 50 Hz hum windows accepted on 15 December) may then be met only near 0.004 Hz. If so, the team
decides with these numbers in hand; this step does not change any bar.

Result of F2 at 0.01 Hz (run 23 December 2026, every record: 199 recordings for ShockableNet, 88 for RhythmNet, 138
for Part B; summarized on 27 December from the saved run, no model run): FAIL: B2. Nothing changes; the team decides.
The training column gave back 14 December's numbers.
    A1  83 of 83 sustained VF/VT episodes                                                              pass
    A2  0.144 false VF/VT alarms per patient-day                                                       pass
    A3  180 of 187 AF episodes of 6 minutes or more, the training filter 180                           pass
    A4  2 false AF alerts on nsrdb, the training filter 2                                              pass
    B1  rate windows 0; beat windows passed one way only 0                                             pass
    B2  130 of 88,059 beat windows differ (Icentia11k 41, EDB 47, Fantasia 42), against a bar of 125   FAIL
    B3  QRS sensitivity and positive predictivity the same to four places in every source; PVC and PAC tp and fp
        within 5 beats                                                                                 pass
    Reported. RhythmNet's windows on the other side of the threshold: 287 of 499,750 (w4: 144); ShockableNet's: 25 of
    981,743 (w4: 11). Part B's signals in the worst record: 0.95 (Icentia11k), 3.38 (EDB) and 3.24 uV RMS (Fantasia).
    Against the expected answer: A1 to A4 passed, as expected; B1 passed (0 windows, not about 18); B2 130, as
    expected; B3 passed, with PAC fp within 5 (Fantasia 418 -> 423), not about +7.
    How it was summarized: chip_hp_eval.main with --chip-hz 0.01 on what the run kept, every path that reads a signal
    or runs a model made to stop the run (none did); it wrote checkpoints/chip_hp/hz0.01/chip_hp_eval.json. Part A's
    kept records carry today's signature. Part B's 138 carry the code digest of munji_ai as at 4da96f1, the commit
    before 4f8dddd (26 December), which changed the decision layer and its golden exporter only, neither of which Part
    B runs; the summary read them with that digest.
The team's decision (26 December 2026): 0.01 Hz, with B2 as a known limit (docs/patch_filter.md).

F3: F2's kept results at 0.02 Hz, summarized (29 December 2026, no model run)
-----------------------------------------------------------------------------
Why. A smaller C31 settles faster: tau = 1 / (2 pi fc) (ours) is 3.2 s at 0.05 Hz, 8.0 s at 0.02 Hz and 15.9 s at
0.01 Hz. At the datasheet's lowest R_HPF (320 kOhm), 0.02 Hz needs 1 / (2 pi x 320 kOhm x 0.02 Hz) = 24.9 uF effective,
so about 47 uF nominal (ours). F2 kept every record at 0.02 Hz; this step only reads them, with the same bars A1 to A4
and B1 to B3, unchanged.

Expected (ours, written 29 December 2026, before reading any result). F2's expectation of 23 December stands: 0.02 Hz
about 0.4 of F1's change. Refined with 0.01 Hz's result, where B2 scaled with the signal's change (635 x 0.52 / 2.58 =
128 expected, 130 seen), the same scaling is used here (1.03 / 2.58 = 0.40):
    A1  83 of 83                                                                                       pass
    A2  0.144                                                                                          pass
    A3  179 or 180 (bar: 180)                                                          pass or miss by one
    A4  2 or 3 (bar: 2)                                                                pass or miss by one
    B1  rate 0; beat windows 0 to about 36 (bar: 7)                                             either way
    B2  about 250 (635 x 0.40 = 253; bar: 125)                                                        FAIL
    B3  Fantasia PAC fp about 432 (418 + 36 x 0.40; bar: within 9)                             likely FAIL
    Reported. RhythmNet's windows on the other side of the threshold: about 520 (144 + 937 x 0.40).
    Verdict expected: FAIL, most likely B2, maybe B3. The A bars (the alerts) may pass.

Result of F3 at 0.02 Hz (run 23 December 2026 by F2, every record: 199 recordings for ShockableNet, 88 for RhythmNet,
138 for Part B; summarized on 29 December from the saved run, no model run): FAIL: A3, B1, B2 and B3. Nothing changes;
the team decides. The training column gave back 14 December's numbers.
    A1  83 of 83 sustained VF/VT episodes                                                              pass
    A2  0.144 false VF/VT alarms per patient-day                                                       pass
    A3  179 of 187 AF episodes of 6 minutes or more, the training filter 180 (ltafdb/15 loses one)     FAIL
    A4  2 false AF alerts on nsrdb, the training filter 2                                              pass
    B1  rate windows 0; 16 beat windows passed one way only (Icentia11k 15, all in p00081_s39; EDB 1,
        e0817)                                                                                         FAIL
    B2  272 of 88,052 beat windows differ (Icentia11k 90, EDB 104, Fantasia 78), against a bar of 125  FAIL
    B3  Icentia11k QRS sensitivity 0.9994 -> 0.9995; PVC and PAC tp and fp within 9 beats (largest: EDB
        PAC fp 6200 -> 6209; Fantasia PAC fp 418 -> 425)                                               FAIL
    Reported. RhythmNet's windows on the other side of the threshold: 474 of 499,750 (w4: 144); ShockableNet's: 38 of
    981,743 (w4: 11). Part B's signals in the worst record: 1.89 (Icentia11k), 6.75 (EDB) and 6.47 uV RMS (Fantasia).
    Against the expected answer: A1 and A2 passed, as expected; A3 missed by one (179) and A4 passed (2), both within
    the expected "pass or miss by one"; B1 16 beat windows, within the expected 0 to about 36, and over its bar of 7;
    B2 272 against about 250, FAIL as expected; B3 failed, but on Icentia11k's QRS sensitivity (as in F1), not on
    PAC fp: Fantasia's 418 -> 425, not about 432. RhythmNet 474, not about 520. The verdict FAIL, as expected, with
    one alert bar (A3) failing too.
    How it was summarized: chip_hp_eval.main with --chip-hz 0.02 --workers 1 on what the run kept, every path that
    reads a signal or runs a model made to stop the run (none did); it wrote
    checkpoints/chip_hp/hz0.02/chip_hp_eval.json. Part A's kept records carry the code as at 4da96f1 (the same through
    c16674a): since then 5d2dfb0 (27 December) changed only comments in munji_ai/config.py, which Part A reads but
    whose code did not change; the summary read them with that config.py. Part B's 138 carry the code digest of
    munji_ai as at 4da96f1, with gate_beat_filter_eval.py as it is today except two words of its docstring; since
    then 4f8dddd (26 December) changed the decision layer and its golden exporter, which Part B does not run, and
    5d2dfb0 changed only comments in config.py and that docstring's wording; the summary read them with that digest.

Each record is kept as it ends, with a signature of the code, checkpoints and settings, so a stopped run goes on from
where it stopped and the whole command gives the verdict from what the parts kept (--fresh starts again). The whole
command writes chip_hp_eval.json beside each value's kept results (F1's: checkpoints/chip_hp/chip_hp_eval.json).
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import inspect
import io
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "experiments"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import filter_path_eval as R  # noqa: E402
import filter_window_eval as W  # noqa: E402
import gate_beat_filter_eval as G  # noqa: E402
from munji_ai import config as C  # noqa: E402
from munji_ai.config import CACHE_DIR, RAW_DIR  # noqa: E402
from munji_ai.inference.pipeline import app_model_path  # noqa: E402

CHIP_SPEC_HZ = 0.05                           # F1's value, the spec's edge: Kligfield et al. 2007 (module docstring)
LOOKS = (C.APP_FILTER_LOOKAHEAD_SEC,)         # the app's look-ahead, 4 s
APP = W.key_of(LOOKS[0])                      # its column in filter_window_eval: "w4"
KEEP = ROOT / "checkpoints" / "chip_hp"
B_FOLDER = "gate_beat"
OUT_FILE = "chip_hp_eval.json"
BARS_A = {"S1": "A1", "S2": "A2", "R1": "A3", "R2": "A4"}      # filter_window_eval's bars, as numbered here
ALL_BARS = ("A1", "A2", "A3", "A4", "B1", "B2", "B3")
MAX_BEAT_WINDOWS = 7                          # B1: gate_beat_filter_eval.py's run of 15 December 2026
MAX_DIFFER = 125                              # B2: the same run
MAX_CLASS_BEATS = 9                           # B3: the same run
SIDES = {"train": "app", "app": "chip"}       # gate_beat_filter_eval's two sides, as they are here


def name_of(hz: float) -> str:
    return f"{hz:g} Hz"


def keep_of(keep: Path, hz: float) -> Path:
    """Where a value's results are kept: F1's (CHIP_SPEC_HZ) where F1 left them, any other in its own folder."""
    return keep if hz == CHIP_SPEC_HZ else keep / f"hz{hz:g}"


def label_of(hz: float, values: tuple) -> str:
    """What a run's report calls a value: nothing when it is F1's run (CHIP_SPEC_HZ alone), else its name."""
    return "" if values == (CHIP_SPEC_HZ,) else name_of(hz)


# ------------------------------------------------------------------ Part A: RhythmNet and ShockableNet
def counts(r: dict, key: str) -> dict:
    """One recording's counts with one app signal, without the signal's own statistics."""
    return {m: v for m, v in r["variants"][key].items() if m not in W.STATS}


def against_app(per: dict) -> dict:
    """run_model's results with w4 as filter_path_eval's "train" side and chip as its "app" side (counts only)."""
    return {k: {"hours": r["hours"], "train": counts(r, APP), "app": counts(r, "chip")} for k, r in per.items()}


def count_lines(totals: dict) -> list:
    """Every count of chip beside w4, a line for each group of databases."""
    out = []
    for group, app in totals[APP].items():
        chip = totals["chip"][group]
        keys = [k for k in app if k not in ("hours", "recordings")]
        out.append(f"  {group:<7} " + ", ".join(f"{k} {int(app[k])} -> {int(chip[k])}" for k in keys))
    return out


def score_values(values: list, *args) -> dict:
    """filter_window_eval.score_record on one recording, once, with a chip signal for each value (named by name_of)
    where it has one. Only its list of signals is longer: the scoring and the counting are its own."""
    own = W.app_signals

    def signals(x, fs_in, looks, _, dhpf):
        yield from own(x, fs_in, looks, 0.0, dhpf)                      # the app's filter, no chip
        x = W.pp.resample_to(x, fs_in)
        for hz in values:
            yield name_of(hz), W.windowed_model_path(W.chip_front(x, hz, dhpf), W.TARGET_FS, max(looks))

    W.app_signals = signals
    try:
        return W.score_record(*args, LOOKS, 0.0, False)
    finally:
        W.app_signals = own


def one_pass(model: str, models_dir: Path, a, device, values: tuple) -> None:
    """Part A for several values: each recording is read once, and its training and app signals are scored once, for
    all the values that have not kept it. Each value's result is kept as run_model keeps it, for run_model to read."""
    if model == "shockable":
        from munji_ai.eval import false_alarm_rate as tool
    else:
        from munji_ai.eval import af_alarm_rate as tool
    thr, rule = R.decision(model)
    folds = tool.fold_of_records(models_dir / f"{model}_oof.npz", a.cache)
    nets = tool.load_fold_models(models_dir, device)
    sigs = {hz: W.signature(model, models_dir, thr, rule, LOOKS, hz, False) for hz in values}
    if a.fresh:
        for hz in values:
            for p in (keep_of(a.keep, hz) / model).glob("*.json"):
                p.unlink()
    print(f"\n{model}: {len(nets)} fold models from {models_dir}, threshold {thr:g}, {rule[0]} of {rule[1]}; "
          f"{', '.join(map(name_of, values))} in one pass")
    t0, before = time.time(), 0
    for ds in R.DATASETS[model]:
        keys = sorted(k for k in folds if k[0] == ds)[:a.max_records]
        if not keys:
            print(f"  {ds:<9} no recordings in the out-of-fold file, skipped")
        for j, (_, name) in enumerate(keys, 1):
            f = folds[(ds, name)]
            if f not in nets:
                continue
            files = {hz: R.kept_file(keep_of(a.keep, hz) / model, ds, name) for hz in values}
            left = [hz for hz in values if R.kept(files[hz], sigs[hz]) is None]
            if not left:
                before += 1
                continue
            rec, x, fs_in = W.read(ds, name, a.raw)
            got = score_values(left, model, nets[f], rec, x, fs_in, thr, rule, device)
            for hz in left:
                R.keep(files[hz], sigs[hz], {
                    "hours": got["hours"], "train": got["train"],
                    "variants": {APP: got["variants"][APP], "chip": got["variants"][name_of(hz)]},
                    "dataset": ds, "record": name, "fold": int(f)})
            print(f"  {ds:<9} {j:>3}/{len(keys)}  {name:<10} {got['hours']:5.1f} h   {time.time() - t0:6.0f} s elapsed"
                  + ("" if len(left) == len(values) else f"  ({', '.join(map(name_of, left))} only)"), flush=True)
    if before:
        print(f"  {before} recordings from an earlier run (same signature)")


def beside(pers: dict) -> dict:
    """{value: run_model's results} as one: the training and app columns, then a column for each value ("chip" in
    F1's run). The first two do not depend on the value, so they must be the same in every one."""
    values = tuple(pers)
    out = {}
    for key, r in pers[values[0]].items():
        for hz in values[1:]:
            other = pers[hz][key]
            if (other["train"], counts(other, APP)) != (r["train"], counts(r, APP)):
                raise SystemExit(f"{'/'.join(key)}: the training or the app column is not the same at "
                                 f"{name_of(values[0])} and {name_of(hz)}; nothing is judged")
        out[key] = {**r, "variants": {APP: r["variants"][APP],
                                      **{label_of(hz, values) or "chip": pers[hz][key]["variants"]["chip"]
                                         for hz in values}}}
    return out


def part_a(a, device, values: tuple) -> dict:
    """{value: {"shock": totals or None, "af": totals or None, "json": what goes in its json}}, each value's totals
    as F1 had them: train, w4 and chip."""
    out = {hz: {"shock": None, "af": None, "json": {}} for hz in values}
    for model, which, folder, report, keys in (
            ("shockable", "shock", a.shock_models, W.report_shock, R.SHOCK_KEYS),
            ("rhythm", "af", a.rhythm_models, W.report_af, R.AF_KEYS)):
        if a.only not in (None, model):
            continue
        if len(values) > 1:
            one_pass(model, folder, a, device, values)
        pers = {}
        for hz in values:
            # after one_pass every recording is kept, and run_model only reads them back: its listing is not repeated
            with contextlib.redirect_stdout(io.StringIO()) if len(values) > 1 else contextlib.nullcontext():
                pers[hz], thr, rule = W.run_model(model, folder, a.cache, a.raw, device, LOOKS, hz, False,
                                                  a.max_records, a.fresh and len(values) == 1, keep_of(a.keep, hz))
        every = report(beside(pers), LOOKS)
        for hz, per in pers.items():
            label = label_of(hz, values)
            head = f"  {label}: " if label else "  "
            totals = {"train": every["train"], APP: every[APP], "chip": every[label or "chip"]}
            print(f"{head}every count, the app's filter -> after the chip's high-pass:")
            print("\n".join(count_lines(totals)))
            rows = R.changed(against_app(per), keys + ("false_from_s",))
            print(f"{head}recordings whose alarms or episodes differ between them: {len(rows)}")
            for ds, name, diff in rows:
                print(f"    {ds}/{name}: " + ", ".join(f"{f} {x} -> {y}" for f, (x, y) in diff.items()))
            out[hz][which] = totals
            out[hz]["json"][model] = {"threshold": thr, "rule": list(rule), "recordings": len(per), "totals": totals,
                                      "chip_against_app": [[ds, name, diff] for ds, name, diff in rows]}
    return out


def judge_a(shock: dict | None, af: dict | None) -> list:
    """Rows (bar, what, value, True / False / None) of A1 to A4."""
    return [(BARS_A[code], what, value, good) for code, what, value, good in W.bars_for(shock, af, "chip")]


# ------------------------------------------------------------------ Part B: the gate and the beat model
# F1's two signals, word for word: this text is in the signature of what F1 kept (signature_b), so changing it would
# drop those results. chip_job gives the same answer for CHIP_SPEC_HZ (tests/test_chip_hp_eval.py).
def app_and_chip(raw: np.ndarray) -> dict:
    """The two signals Part B compares, as gate_beat_filter_eval.record_job takes them: its "train" side is the app's
    filter, its "app" side the app's filter after the chip's high-pass (SIDES)."""
    raw = np.asarray(raw, np.float64)
    return {"train": app_model_path(raw, G.FS), "app": app_model_path(W.chip_front(raw, CHIP_SPEC_HZ), G.FS)}


def chip_job(args: tuple, values: tuple = (CHIP_SPEC_HZ,)) -> tuple:
    """One record, as gate_beat_filter_eval.record_job reads, runs and compares it, with the app's filter run once and
    each value's signal compared with it (SIDES): (key, {value: result} or None, note)."""
    ds, name, raw, gate_ckpt, beat_ckpt = args
    key = f"{ds}/{name}"
    try:
        x, lab_s, lab_c, fs_in = G.read_raw(ds, name, Path(raw))
        gate, beat = G.models(gate_ckpt, beat_ckpt)
        x = np.asarray(x, np.float64)
        app = app_model_path(x, G.FS)
        app_run, out = G.path(app, gate, beat), {}
        for hz in values:
            chip = app_model_path(W.chip_front(x, hz), G.FS)
            out[hz] = G.compare(len(x), app_run, G.path(chip, gate, beat), lab_s, lab_c)
            out[hz].update(hours=len(x) / G.FS / 3600.0, distance=G.distance(app, chip), fs_in=fs_in)
        return key, out, ""
    except Exception as e:                                       # report, do not stop the run
        return key, None, f"{type(e).__name__}: {e}"


def signature_b(ckpt: dict, hz: float = CHIP_SPEC_HZ) -> str:
    """What a kept record was made with: the code it ran (not this docstring), the checkpoints and the high-pass. For
    CHIP_SPEC_HZ it is F1's own, so that what F1 kept is read back."""
    made = app_and_chip if hz == CHIP_SPEC_HZ else chip_job
    what = {"code": G.code_digest(), "chip_front": G.file_sha(Path(W.__file__)), "gate": G.file_sha(ckpt["gate"]),
            "signals": inspect.getsource(made), "beat": G.file_sha(ckpt["beat"]), "chip_hz": hz}
    return hashlib.sha256(json.dumps(what, sort_keys=True).encode()).hexdigest()


def run_b(a, values: tuple) -> tuple:
    """({value: {record: result}}, [(record, why not read)], missing sources)."""
    ckpt, why = G.checked(a.checkpoints, a.exports)
    if ckpt is None:
        raise SystemExit(why)
    lim = -1 if a.max_records is None else a.max_records
    jobs, missing = G.plan(a.raw, lim, lim, lim)
    sigs, t0 = {hz: signature_b(ckpt, hz) for hz in values}, time.time()
    folders = {hz: keep_of(a.keep, hz) / B_FOLDER for hz in values}
    pers, notes, todo = {hz: {} for hz in values}, [], []
    for ds, name in jobs:
        left = []
        for hz in values:
            got = None if a.fresh else R.kept(R.kept_file(folders[hz], ds, name), sigs[hz])
            if got is None:
                left.append(hz)
            else:
                pers[hz][f"{ds}/{name}"] = got
        if left:
            todo.append(((ds, name, str(a.raw), str(ckpt["gate"]), str(ckpt["beat"])), tuple(left)))
    kept = ", ".join(f"{len(pers[hz])} kept from an earlier run"
                     + (f" at {name_of(hz)}" if label_of(hz, values) else "") for hz in values)
    print(f"\nthe gate and the beat model: {len(jobs)} records, {kept}; missing: "
          f"{', '.join(missing) or 'none'}; {a.workers} workers", flush=True)
    ex = None
    if a.workers > 1 and len(todo) > 1:
        os.environ.setdefault("OMP_NUM_THREADS", "1")
        import multiprocessing
        from concurrent.futures import ProcessPoolExecutor, as_completed

        import chip_hp_eval as M                             # by module name, so spawned workers find it

        ex = ProcessPoolExecutor(max_workers=a.workers, mp_context=multiprocessing.get_context("spawn"))
        results = (f.result() for f in as_completed([ex.submit(M.chip_job, *j) for j in todo]))
    else:
        results = (chip_job(*j) for j in todo)
    for i, (key, got, note) in enumerate(results, 1):
        if got is None:
            notes.append((key, note))
        else:
            for hz, r in got.items():
                r = json.loads(json.dumps(r, default=float))     # as a kept one reads back
                R.keep(R.kept_file(folders[hz], *key.split("/", 1)), sigs[hz], r)
                pers[hz][key] = r
        print(f"  {i}/{len(todo)}  {key}  {time.time() - t0:.0f} s" + (f"  ({note})" if note else ""), flush=True)
    if ex is not None:
        ex.shutdown()
    order = [f"{ds}/{n}" for ds, n in jobs]
    return {hz: {k: per[k] for k in order if k in per} for hz, per in pers.items()}, notes, missing


def class_changes(per: dict) -> tuple:
    """(what breaks B3, by source; the largest change in PVC and PAC true and false positives)."""
    broken, largest = [], 0
    for tag, _ in G.SOURCES:
        t = G.pooled(per, tag)
        if not t["records"]:
            continue
        a, b = t["ec57"]["train"], t["ec57"]["app"]
        for what, whole in (("sensitivity", "labels"), ("positive predictivity", "detected")):
            x, y = G.share(a["matched"], a[whole]), G.share(b["matched"], b[whole])
            if x != y:
                broken.append(f"{tag} QRS {what} {x} -> {y}")
        for c in ("PVC", "PAC"):
            for k in ("tp", "fp"):
                d = abs(a[c][k] - b[c][k])
                largest = max(largest, d)
                if d > MAX_CLASS_BEATS:
                    broken.append(f"{tag} {c} {k} {a[c][k]} -> {b[c][k]}")
    return broken, largest


def judge_b(per: dict) -> list:
    """Rows (bar, what, value, True / False / None) of B1 to B3."""
    t = G.pooled(per)
    some = bool(t["both_passed"])
    rate, beat, differ = len(t["g1"]["rate"]), len(t["g1"]["beat"]), len(t["b1"])
    broken, largest = class_changes(per)
    return [("B1", f"windows passed one way only: rate 0, beat {MAX_BEAT_WINDOWS} or fewer",
             f"rate {rate}, beat {beat}", rate == 0 and beat <= MAX_BEAT_WINDOWS if some else None),
            ("B2", f"windows whose beats differ: {MAX_DIFFER} or fewer", f"{differ} of {t['both_passed']:,}",
             differ <= MAX_DIFFER if some else None),
            ("B3", f"EC57: QRS to four places, PVC and PAC tp and fp within {MAX_CLASS_BEATS}",
             "; ".join(broken) if broken else f"QRS the same, largest {largest}", not broken if some else None)]


def lines_b(per: dict, notes: list) -> list:
    """What Part B reports, source by source, then every window that differs."""
    out = [f"not read ({len(notes)}): " + "; ".join(f"{k}: {n}" for k, n in notes)] if notes else []
    for tag, label in G.SOURCES:
        t = G.pooled(per, tag)
        if not t["records"]:
            continue
        g, e, x = t["g1"], t["g1_exempt"], t["b1_exempt"]
        out += [f"{label}: {t['records']} records, {t['hours']:.0f} h, {t['windows']} judged beat windows",
                f"  passed one way only: beat windows {len(g['beat'])} (near the line, exempt {e['beat']}), rate "
                f"windows {len(g['rate'])} (exempt {e['rate']})",
                f"  passed both ways {t['both_passed']}: the same beats {t['same']}, differ {len(t['b1'])}, exempt "
                f"near a tie {x['windows']} ({x['unpaired']} beats with no partner, {x['class']} pairs of another "
                "class)",
                f"  the paired beats moved: {G.moved_line(t['moved'])}",
                f"  P(usable) moved by {t['p_mean']:.2e} on average, {t['p_max']:.2e} at most; the signals "
                f"{t['uv_rms']:.2f} uV RMS, {t['uv_max']:.2f} uV at most (the worst record)",
                f"  at the ends ({t['ends']['windows']} beat windows): passed one way {t['ends']['g1']}, beats differ "
                f"{t['ends']['b1']}"]
        out += [f"  EC57, {name}: {G.ec57_line(t['ec57'][side])}" for side, name in SIDES.items()]
    t = G.pooled(per)
    for what, rows in (("beat windows passed one way only", t["g1"]["beat"]),
                       ("rate windows passed one way only", t["g1"]["rate"]), ("windows whose beats differ", t["b1"])):
        out.append(f"{what}: {len(rows)}")
        out += [f"  {G.row_line(k, w)}" for k, w in rows]
    return out


# ------------------------------------------------------------------ the verdict
def verdict(rows: list, whole: bool = True, why: str = "", hz: float = CHIP_SPEC_HZ) -> str:
    """PASS only when every bar of ALL_BARS was judged and passed, on every record."""
    if not whole:
        return f"not judged ({why})"
    failed = [r[0] for r in rows if r[3] is False]
    if failed:
        return "FAIL: " + ", ".join(failed) + " (the recordings and windows are named above); the team decides"
    left = [b for b in ALL_BARS if b not in {r[0] for r in rows if r[3] is True}]
    if left:
        return "not judged (nothing to judge for " + ", ".join(left) + ")"
    return f"PASS: the spec stands (DHPF off, the analog high-pass at {name_of(hz)} or lower)"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--chip-hz", type=float, nargs="+", default=[CHIP_SPEC_HZ], metavar="HZ",
                    help="the chip's high-pass: one or more values, each its own column and verdict "
                         f"(default: F1's {CHIP_SPEC_HZ:g})")
    ap.add_argument("--part", choices=("A", "B"), default=None, help="one part (default: both)")
    ap.add_argument("--only", choices=("shockable", "rhythm"), default=None, help="Part A: one model")
    ap.add_argument("--max-records", type=int, default=None, help="per database or source: a quick try, not judged")
    ap.add_argument("--workers", type=int, default=2, help="Part B: records at a time")
    ap.add_argument("--fresh", action="store_true", help="start again: what an earlier run kept is made again")
    ap.add_argument("--shock-models", type=Path, default=R.MODELS["shockable"])
    ap.add_argument("--rhythm-models", type=Path, default=R.MODELS["rhythm"])
    ap.add_argument("--checkpoints", type=Path, default=ROOT / "checkpoints")
    ap.add_argument("--exports", type=Path, default=ROOT / "exports")
    ap.add_argument("--cache", type=Path, default=CACHE_DIR)
    ap.add_argument("--raw", type=Path, default=RAW_DIR)
    ap.add_argument("--keep", type=Path, default=KEEP)
    a = ap.parse_args(argv)

    values = tuple(dict.fromkeys(a.chip_hz))
    if not all(0 < hz < C.TARGET_FS / 2 for hz in values) or len(set(map(name_of, values))) < len(values):
        ap.error(f"--chip-hz: different values above 0 and under {C.TARGET_FS / 2:g} Hz")

    print(f"The chip's high-pass at {' and '.join(map(name_of, values))} (DHPF off) before the app's filter "
          f"({LOOKS[0]:g} s of look-ahead). The test split is not read.")
    rows, out = {hz: [] for hz in values}, {hz: {"chip_hz": hz, "dhpf": False} for hz in values}
    notes, missing, checks, t0 = [], [], [], time.time()
    if a.part in (None, "A"):
        import torch

        for hz, got in part_a(a, torch.device("cpu"), values).items():
            out[hz]["part_a"] = got["json"]
            rows[hz] += judge_a(got["shock"], got["af"])
            checks = [[what, value, good] for kind, what, value, good in W.judge(got["shock"], got["af"], LOOKS)[0]
                      if kind == "check"]
            out[hz]["training_column_as_14_december"] = checks
    if a.part in (None, "B"):
        pers, notes, missing = run_b(a, values)
        for hz, per in pers.items():
            label, lines = label_of(hz, values), lines_b(per, notes)
            print("\nThe gate and the beat model" + (f", {label}" if label else "")
                  + ": the app's filter (app) against it after the chip's high-pass (chip)\n" + "\n".join(lines))
            rows[hz] += judge_b(per)
            out[hz]["part_b"] = {"lines": lines, "sides": SIDES, "records": per, "notes": notes, "missing": missing}

    why = [w for w, yes in (("a quick try", a.max_records is not None), ("one part", a.part or a.only),
                            (f"{len(notes)} records not read", notes),
                            (f"missing {', '.join(missing)}", missing)) if yes]
    print("\n" + "=" * 110)
    for what, value, good in checks:
        print(f"  (reported) {what:<72}{value:>14}  {'as' if good else 'NOT as'} on 14 December")
    for hz in values:
        out[hz]["rows"] = [list(r) for r in rows[hz]]
        out[hz]["verdict"] = verdict(rows[hz], not why, "; ".join(why), hz)
        if label_of(hz, values):
            print(f"  {name_of(hz)}")
        for code, what, value, good in rows[hz]:
            print(f"  {code}  {what:<68}{value:>30}  {({True: 'pass', False: 'FAIL', None: '-'})[good]}")
    for hz in values:
        label = label_of(hz, values)
        print("VERDICT: " + (f"{label}: " if label else "") + out[hz]["verdict"])
    if not why:
        for hz in values:
            path = keep_of(a.keep, hz) / OUT_FILE
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(out[hz], indent=1, default=float), encoding="utf-8")
            print(f"wrote {path}")
    print(f"{time.time() - t0:.0f} s")
    return 1 if notes else 0


if __name__ == "__main__":
    raise SystemExit(main())
