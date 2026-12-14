"""RhythmNet and ShockableNet on the app's new filter: does filtering each block both ways give back their alerts?

    caffeinate -i python experiments/filter_window_eval.py     # both models, every recording (long)
    python experiments/filter_window_eval.py --max-records 1    # a quick try: one recording per database
    python experiments/filter_window_eval.py --only shockable   # or --only rhythm
    python experiments/filter_window_eval.py --fresh            # start over instead of going on

Why (14 December 2026)
----------------------
experiments/filter_path_eval.py (14 Dec 2026) ran both models' operating-point evaluations with the training
filter and with the app's forward-only filter (munji_ai.inference.pipeline.causal_model_path). With the app's:
ShockableNet caught all 83 sustained VF/VT episodes, but its false alarms on whole days went from 0.144 to 0.360
per patient-day (bar 0.29); RhythmNet's false AF alerts on nsrdb went from 2 to 14, and it caught 175 AF episodes
of 6 minutes or more where the training filter caught 180. The verdict was UNSURE only because one number the
AF point was chosen on, 69 of 76 such episodes (commit 3f57305, October), did not come back: the same code and
folds count 187 of them today and catch 180. The three other numbers came back.

The fix chosen with Safa (14 Dec 2026): the app runs the training filter's own response. A filter that does not
bend the phase is what the AHA/ACC/HRS recommendations ask of a low-frequency edge above 0.05 Hz: up to 0.67 Hz
only for linear digital filters with zero phase distortion (Kligfield et al., Circulation 2007;115:1306-24,
doi:10.1161/CIRCULATIONAHA.106.180200, in its authors' summary, EP Lab Digest 2007;7(7)); the model band's edge is
0.5 Hz. Running forward over the samples as they come, then back to front over short windows once a few seconds
more have arrived, is how real-time ECG systems have done it (Reichl, US 5,479,922, Del Mar Avionics, 1996: delays
of 2 to 4 s). munji_ai.inference.pipeline.windowed_model_path does that, with the training band-pass and the
device's 60 Hz notch as one cascade: forward from patch-on, back to front over each 0.5 s block once `lookahead`
seconds more are there. The cost is that wait on every alert: a sample is final lookahead to lookahead + 0.5 s
after it arrives.

What runs (fixed 14 December 2026, before running)
-------------------------------------------------
filter_path_eval.py's two evaluations, unchanged (its counting, recordings, fold models, export thresholds and
N of M; no quality gate; only train and val patients, never the test split), each recording read once and its
raw samples scored with the training filter and with windowed_model_path at each look-ahead in LOOKS (2 and 4 s).

Check first, on the training filter: the run gives back yesterday's training column (filter_path_eval.py,
14 Dec 2026; same code, same folds): 83 of 83 sustained episodes, 0.14 false alarms per patient-day, 180 of 187
AF episodes of 6 minutes or more, 0.11 false alerts a day on nsrdb. If one differs, something changed since
yesterday and the verdict is UNSURE. (Why October's 69 of 76 is not given back is looked at apart, before the
model cards are handed over.)

Bars, at each look-ahead, against the training filter in the same run (as in filter_path_eval.py)
S1  every sustained VF/VT episode caught (config.py, SHOCKABLE_THRESHOLD; eval/shockable_report.comparison);
S2  0.29 false VF/VT alarms per patient-day or fewer (Poole et al., J Cardiovasc Electrophysiol 2022);
R1  no AF episode of 6 minutes or more lost: at least as many caught as with the training filter (ours);
R2  no more false AF alerts on nsrdb than with the training filter (ours).
The app takes the shortest look-ahead that meets all four: PASS, with it (then windowed_model_path goes into the
app, the two exports and the model cards get the app's path, and raw-signal golden vectors are made for the
port). None meets them: FAIL, the recordings named are looked at, and nothing changes.

Reported, not judged
- The chip's own analog high-pass, which cannot be turned off: MAX30003, first order, f = 1/(2 pi R C) with R
  320 to 600 kOhm (450 typical) and the 1 uF of the datasheet's application circuit, so about 0.35 Hz (0.27 to
  0.50). Put before windowed_model_path at the longest look-ahead, from its steady state ("chip" column). The
  chip's digital high-pass is taken as off, as proposed to the hardware engineer (--dhpf adds it: first order,
  0.5 Hz). The capacitor on our board is not known yet, so this column is not judged.
- How far each signal is from the same cascade with the whole recording ahead (sosfiltfilt, no padding), after a
  recording's first 30 s: RMS and largest difference, uV.
- Windows on the other side of the threshold, the mean and largest change in probability, false alarms starting
  in a recording's first 30 s, and every recording whose alarms or episodes changed.

Expected (ours, written before running): at 4 s every bar passes and the counts are the training filter's within
an alarm or two; at 2 s a few windows near a threshold cross it, and S2 or R2 may move; the chip's high-pass
lands nearer the 4 s result than the forward-only filter's did. Measured while this file was built
(tests/test_windowed_path.py, a 10-minute synthetic ECG with baseline wander of 0.3 mV at 0.25 Hz and 0.1 mV at
0.07 Hz, and 60 Hz hum), the filtered signal's distance from the whole-recording cascade after the first 30 s:
4 s, 4.3 uV largest, 0.55 uV RMS; 2 s, 57 uV and 8.5 uV; the forward-only filter, 694 uV and 112 uV.

Not covered here: the quality gate, the beat model and the rate engine read the same model path. Their
evaluations used the training filter, so this path brings the app nearer to what they were judged on; their own
check on it is apart.

About twice yesterday's run: four signals are scored per recording instead of two. Going on after a stop: each
recording's result is kept in checkpoints/filter_window/<model>/, with a signature (this file, the code it reads,
the fold models, the settings and the look-aheads); started again, the run uses the ones that match. --fresh
starts over.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy import signal as sig

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "experiments"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import filter_path_eval as R  # noqa: E402
from munji_ai import config as C  # noqa: E402
from munji_ai.config import CACHE_DIR, RAW_DIR, TARGET_FS  # noqa: E402
from munji_ai.data import loader  # noqa: E402
from munji_ai.data import preprocess as pp  # noqa: E402
from munji_ai.inference.pipeline import APP_BLOCK_SEC, app_sos, windowed_model_path  # noqa: E402

KEEP = ROOT / "checkpoints" / "filter_window"
LOOKS = (2.0, 4.0)                            # seconds of look-ahead tried; the app takes the shortest that passes
CHIP_HZ = 0.35                                # MAX30003 analog high-pass: 1 / (2 pi 450 kOhm 1 uF)
DHPF_HZ = 0.5                                 # MAX30003 digital high-pass, when on (first order)

# Yesterday's training column (filter_path_eval.py, 14 Dec 2026), same code and folds.
REFERENCE = {"sustained": (83, 83), "shock_per_day": 0.14, "af_long": (180, 187), "af_nsrdb_per_day": 0.11}

CODE = R.CODE + ("experiments/filter_path_eval.py",)


def key_of(look: float) -> str:
    return f"w{look:g}"


def chip_front(x: np.ndarray, chip_hz: float, dhpf: bool = False) -> np.ndarray:
    """The chip's first-order high-pass (and its digital one when on), at TARGET_FS, from the steady state."""
    nyq = TARGET_FS / 2.0
    y = np.asarray(x, dtype=np.float64)
    for hz in ((chip_hz, DHPF_HZ) if dhpf else (chip_hz,)):
        b, a = sig.butter(1, hz / nyq, btype="high")
        y, _ = sig.lfilter(b, a, y, zi=sig.lfilter_zi(b, a) * y[0])
    return y


def gap_uv(s: np.ndarray, full: np.ndarray) -> dict:
    """RMS and largest distance from the whole-recording cascade after the first START_S, in uV."""
    d = np.abs(np.asarray(s) - np.asarray(full))[int(R.START_S * TARGET_FS):] * 1000.0
    if not len(d):
        return {"rms_uv": 0.0, "max_uv": 0.0}
    return {"rms_uv": float(np.sqrt(np.mean(d * d))), "max_uv": float(d.max())}


def app_signals(x: np.ndarray, fs_in: int, looks, chip_hz: float, dhpf: bool):
    """(key, signal) for each app signal of one recording's raw samples, one at a time."""
    x = pp.resample_to(x, fs_in)
    for look in looks:
        yield key_of(look), windowed_model_path(x, TARGET_FS, look)
    if chip_hz:
        yield "chip", windowed_model_path(chip_front(x, chip_hz, dhpf), TARGET_FS, max(looks))


def read(dataset: str, name: str, raw: Path):
    """(record, raw samples, their rate): the record exactly as load_record gives it, and what it filtered."""
    seen = {}
    keep_mp = pp.model_path

    def tap(x, fs_in, apply_notch=True):
        seen["x"], seen["fs"] = np.array(x, dtype=np.float64), fs_in
        return keep_mp(x, fs_in, apply_notch)

    pp.model_path = tap
    try:
        rec = loader.load_record(dataset, name, raw)
    finally:
        pp.model_path = keep_mp
    if "x" not in seen:
        raise RuntimeError(f"{dataset}/{name}: load_record did not filter")
    return rec, seen["x"], seen["fs"]


def score_record(model_kind: str, model, rec, x, fs_in, thr: float, rule, device, looks, chip_hz, dhpf) -> dict:
    """One recording: the training filter and each app signal, counted as the model's evaluation counts."""
    if model_kind == "shockable":
        from munji_ai.data.shockable_labels import scoring_flags
        from munji_ai.eval.false_alarm_rate import count_alarms, window_scores
        keys = R.SHOCK_KEYS
    else:
        from munji_ai.eval.af_alarm_rate import count, truth_flags, window_scores
        keys = R.AF_KEYS

    s_train = window_scores(model, rec.signal, device)
    if model_kind == "shockable":
        truth, inter = scoring_flags(rec, len(s_train))
        inter &= ~truth
    else:
        truth, inter = truth_flags(rec, len(s_train)), None
    stride = C.WINDOW_STRIDE_SEC[model_kind]

    def side(s):
        pred = s >= thr
        c = count_alarms(pred, truth, rule, excluded=inter) if model_kind == "shockable" else count(pred, truth, rule)
        out = {k: int(c[k]) for k in keys}
        out["false_from_s"] = [lo * stride for lo, kind in R.alarm_starts(pred, truth, rule, inter) if kind == "false"]
        return out

    x = pp.resample_to(x, fs_in)
    full = sig.sosfiltfilt(app_sos(), x, padlen=0)
    out = {"hours": len(rec.signal) / TARGET_FS / 3600, "train": side(s_train), "variants": {}}
    for key, s_sig in app_signals(x, TARGET_FS, looks, chip_hz, dhpf):
        if len(s_sig) != len(rec.signal):
            raise RuntimeError(f"{key}: {len(s_sig)} samples, the record has {len(rec.signal)}")
        s = window_scores(model, s_sig, device)
        out["variants"][key] = {**side(s), **R.window_stats(s_train, s, thr), **gap_uv(s_sig, full)}
    return out


def signature(model: str, models_dir: Path, thr: float, rule, looks, chip_hz: float, dhpf: bool) -> str:
    """What a kept result was made with: code, fold models, settings, look-aheads and the chip's filter."""
    h = hashlib.sha256()
    for rel in (str(Path(__file__).resolve().relative_to(ROOT)),) + CODE:
        h.update(rel.encode() + b"\0" + R._sha(ROOT / rel).encode() + b"\0")
    stem = "shockable_fold" if model == "shockable" else "rhythm_fold"
    for p in sorted(models_dir.glob(f"{stem}*.pt")) + [models_dir / f"{model}_oof.npz"]:
        h.update(p.name.encode() + b"\0" + (R._sha(p) if p.exists() else "missing").encode() + b"\0")
    settings = {"model": model, "threshold": thr, "rule": list(rule), "fs": TARGET_FS, "band": list(C.MODEL_BAND),
                "order": C.FILTER_ORDER, "notch_q": C.NOTCH_Q, "train_notch_hz": C.MAINS_HZ,
                "app_notch_hz": C.DEVICE_MAINS_HZ, "window_s": C.WINDOW_SEC[model],
                "stride_s": C.WINDOW_STRIDE_SEC[model], "looks": [float(v) for v in looks],
                "block_s": APP_BLOCK_SEC, "chip_hz": float(chip_hz), "dhpf": bool(dhpf)}
    h.update(json.dumps(settings, sort_keys=True).encode())
    return h.hexdigest()


def run_model(model: str, models_dir: Path, cache: Path, raw: Path, device, looks=LOOKS, chip_hz: float = CHIP_HZ,
              dhpf: bool = False, max_records=None, fresh: bool = False, folder: Path | None = None):
    """Every recording of the model's databases; {(dataset, record): result}, threshold, rule."""
    if model == "shockable":
        from munji_ai.eval import false_alarm_rate as tool
    else:
        from munji_ai.eval import af_alarm_rate as tool
    thr, rule = R.decision(model)
    folds = tool.fold_of_records(models_dir / f"{model}_oof.npz", cache)
    nets = tool.load_fold_models(models_dir, device)
    sig_ = signature(model, models_dir, thr, rule, looks, chip_hz, dhpf)
    folder = (folder or KEEP) / model
    if fresh and folder.exists():
        for p in folder.glob("*.json"):
            p.unlink()
    print(f"\n{model}: {len(nets)} fold models from {models_dir}, threshold {thr:g}, {rule[0]} of {rule[1]}")
    per, t0, done_before = {}, time.time(), 0
    for ds in R.DATASETS[model]:
        keys = sorted(k for k in folds if k[0] == ds)[:max_records]
        if not keys:
            print(f"  {ds:<9} no recordings in the out-of-fold file, skipped")
            continue
        for j, (_, name) in enumerate(keys, 1):
            f = folds[(ds, name)]
            if f not in nets:
                continue
            path = R.kept_file(folder, ds, name)
            got = R.kept(path, sig_)
            if got is None:
                rec, x, fs_in = read(ds, name, raw)
                got = score_record(model, nets[f], rec, x, fs_in, thr, rule, device, looks, chip_hz, dhpf)
                got.update(dataset=ds, record=name, fold=int(f))
                R.keep(path, sig_, got)
                note = ""
            else:
                done_before += 1
                note = "  (kept)"
            per[(ds, name)] = got
            print(f"  {ds:<9} {j:>3}/{len(keys)}  {name:<10} {got['hours']:5.1f} h   "
                  f"{time.time() - t0:6.0f} s elapsed{note}", flush=True)
    if done_before:
        print(f"  {done_before} recordings from an earlier run (same signature)")
    return per, thr, rule


STATS = ("windows", "flipped", "abs_dp_sum", "abs_dp_max", "rms_uv", "max_uv")


def view(per: dict, key: str) -> dict:
    """The per-recording results with one app signal as filter_path_eval's "app" side (counts only)."""
    return {k: {"hours": r["hours"], "train": r["train"],
                "app": {m: v for m, v in r["variants"][key].items() if m not in STATS},
                **{m: r["variants"][key][m] for m in STATS}}
            for k, r in per.items()}


def variant_keys(per: dict) -> list:
    keys = []
    for r in per.values():
        for k in r["variants"]:
            if k not in keys:
                keys.append(k)
    return keys


def totals_shock(per: dict) -> dict:
    out = {"train": {"arrest": R.total(per, R.SHOCK_ARREST, "train"), "days": R.total(per, R.SHOCK_DAYS, "train")}}
    for k in variant_keys(per):
        v = view(per, k)
        out[k] = {"arrest": R.total(v, R.SHOCK_ARREST, "app"), "days": R.total(v, R.SHOCK_DAYS, "app")}
    return out


def totals_af(per: dict) -> dict:
    eps = R.AF_NO_AF + R.AF_EPISODES
    out = {"train": {"noaf": R.total(per, R.AF_NO_AF, "train"), "ep": R.total(per, eps, "train"),
                     "lt": R.total(per, R.AF_EPISODES, "train")}}
    for k in variant_keys(per):
        v = view(per, k)
        out[k] = {"noaf": R.total(v, R.AF_NO_AF, "app"), "ep": R.total(v, eps, "app"),
                  "lt": R.total(v, R.AF_EPISODES, "app")}
    return out


def _pair(t: dict, a: str, b: str) -> tuple:
    return int(t.get(a, 0)), int(t.get(b, 0))


def bars_for(shock: dict | None, af: dict | None, key: str) -> list:
    """(what, value, True / False / None) of S1, S2, R1 and R2 for one app signal."""
    out = []
    if shock and key in shock:
        sus = _pair(shock[key]["arrest"], "sus_caught", "sus_episodes")
        pd_ = R.per_day(shock[key]["days"])
        out.append(("S1", "every sustained VF/VT episode caught", f"{sus[0]} of {sus[1]}",
                    None if sus[1] == 0 else sus[0] == sus[1]))
        out.append(("S2", f"false alarms per patient-day <= {R.WCD_GOAL}", "-" if pd_ is None else f"{pd_:.3f}",
                    None if pd_ is None else pd_ <= R.WCD_GOAL))
    if af and key in af:
        lt_t = _pair(af["train"]["ep"], "long_caught", "long_episodes")
        lt_a = _pair(af[key]["ep"], "long_caught", "long_episodes")
        out.append(("R1", "no AF episode of 6 min or more lost",
                    f"{lt_a[0]} of {lt_a[1]} (training {lt_t[0]})", None if lt_a[1] == 0 else lt_a[0] >= lt_t[0]))
        f_t, f_a = int(af["train"]["noaf"].get("false", 0)), int(af[key]["noaf"].get("false", 0))
        out.append(("R2", "no more false AF alerts on nsrdb", f"{f_a} (training {f_t})",
                    None if not af[key]["noaf"].get("hours") else f_a <= f_t))
    return out


def judge(shock: dict | None, af: dict | None, looks=LOOKS, trial: bool = False) -> tuple[list, str]:
    """Rows (kind, what, value, True / False / None) and the verdict; the chip's rows are reported, not judged."""
    checks = []
    if shock:
        sus = _pair(shock["train"]["arrest"], "sus_caught", "sus_episodes")
        pd_ = R.per_day(shock["train"]["days"])
        checks.append(("ShockableNet, training filter: sustained episodes caught", f"{sus[0]} of {sus[1]}",
                       sus == REFERENCE["sustained"]))
        checks.append(("ShockableNet, training filter: false alarms per patient-day",
                       "-" if pd_ is None else f"{pd_:.3f}",
                       pd_ is not None and round(pd_, 2) == REFERENCE["shock_per_day"]))
    if af:
        lt = _pair(af["train"]["ep"], "long_caught", "long_episodes")
        pd_ = R.per_day(af["train"]["noaf"])
        checks.append(("RhythmNet, training filter: AF episodes of 6 min or more", f"{lt[0]} of {lt[1]}",
                       lt == REFERENCE["af_long"]))
        checks.append(("RhythmNet, training filter: false alerts per day on nsrdb",
                       "-" if pd_ is None else f"{pd_:.3f}",
                       pd_ is not None and round(pd_, 2) == REFERENCE["af_nsrdb_per_day"]))
    rows = [("check", what, value, good) for what, value, good in checks]
    per_look = {}
    for look in sorted(looks):
        bars = bars_for(shock, af, key_of(look))
        per_look[look] = bars
        rows += [("bar", f"{code}  {look:g} s look-ahead: {what}", value, good) for code, what, value, good in bars]
    rows += [("chip", f"{code}  chip high-pass, {max(looks):g} s look-ahead: {what}", value, good)
             for code, what, value, good in bars_for(shock, af, "chip")]

    if trial:
        verdict = "TRIAL: --max-records, not judged"
    elif not checks:
        verdict = "nothing run"
    elif any(c[2] is not True for c in checks):
        verdict = "UNSURE: the training filter does not give back yesterday's numbers"
    else:
        passing = [look for look, bars in per_look.items() if bars and all(b[3] is True for b in bars)]
        if passing:
            verdict = f"PASS: look-ahead {min(passing):g} s"
        elif any(b[3] is None for bars in per_look.values() for b in bars):
            verdict = "UNSURE: a bar had nothing to judge"
        else:
            verdict = "FAIL: " + "; ".join(f"{look:g} s " + ", ".join(b[0] for b in bars if b[3] is False)
                                           for look, bars in per_look.items())
    return rows, verdict


def _cols(keys: list, looks) -> list:
    names = {key_of(v): f"{v:g} s" for v in looks}
    names["chip"] = "chip"
    return [names.get(k, k) for k in keys]


def _table(header: list, rows: list) -> None:
    print(f"  {'':<46}" + "".join(f"{h:>12}" for h in header))
    for label, *vals in rows:
        print(f"  {label:<46}" + "".join(f"{v:>12}" for v in vals))


def _signal_lines(per: dict, keys: list, looks) -> None:
    for k, name in zip(keys, _cols(keys, looks)):
        v = [r["variants"][k] for r in per.values()]
        hours = sum(r["hours"] for r in per.values()) or 1.0
        rms = sum(r["variants"][k]["rms_uv"] * r["hours"] for r in per.values()) / hours
        big = max((x["max_uv"] for x in v), default=0.0)
        w = sum(x["windows"] for x in v)
        fl = sum(x["flipped"] for x in v)
        mean = sum(x["abs_dp_sum"] for x in v) / w if w else 0.0
        pmax = max((x["abs_dp_max"] for x in v), default=0.0)
        print(f"  {name:>6}: signal from the whole-recording cascade {rms:7.2f} uV RMS, {big:8.1f} uV largest; "
              f"windows flipped {fl:,} of {w:,}" + (f" ({fl / w:.2%})" if w else "")
              + f"; change in P mean {mean:.4f}, largest {pmax:.3f}")


def _changed(per: dict, keys: list, looks, fields) -> None:
    for k, name in zip(keys, _cols(keys, looks)):
        rows = R.changed(view(per, k), fields)
        print(f"  {name}: recordings whose counts changed: {len(rows)}")
        for ds, rec, diff in rows:
            print(f"    {ds}/{rec}: " + ", ".join(f"{f} {a} -> {b}" for f, (a, b) in diff.items()))


def report_shock(per: dict, looks) -> dict:
    t = totals_shock(per)
    keys = variant_keys(per)
    order = ["train"] + keys

    def col(fn):
        return [fn(t[k]) for k in order]

    print("\nShockableNet")
    _table(["training"] + _cols(keys, looks), [
        ["arrest: sustained episodes caught",
         *col(lambda x: "{}/{}".format(*_pair(x["arrest"], "sus_caught", "sus_episodes")))],
        ["arrest: all episodes caught", *col(lambda x: "{}/{}".format(*_pair(x["arrest"], "caught", "episodes")))],
        ["arrest: false alarms", *col(lambda x: str(int(x["arrest"].get("false", 0))))],
        [f"days ({t['train']['days'].get('hours', 0):.0f} h): false alarms",
         *col(lambda x: str(int(x["days"].get("false", 0))))],
        ["days: false alarms per patient-day",
         *col(lambda x: "-" if R.per_day(x["days"]) is None else f"{R.per_day(x['days']):.3f}")],
        [f"false alarms starting in the first {R.START_S:g} s",
         *col(lambda x: str(int(x["arrest"].get("false_at_start", 0) + x["days"].get("false_at_start", 0))))],
    ])
    _signal_lines(per, keys, looks)
    _changed(per, keys, looks, ("sus_caught", "caught", "false", "true", "intermediate"))
    return t


def report_af(per: dict, looks) -> dict:
    t = totals_af(per)
    keys = variant_keys(per)
    order = ["train"] + keys

    def col(fn):
        return [fn(t[k]) for k in order]

    print("\nRhythmNet")
    _table(["training"] + _cols(keys, looks), [
        ["AF episodes of 6 min or more caught",
         *col(lambda x: "{}/{}".format(*_pair(x["ep"], "long_caught", "long_episodes")))],
        ["all AF episodes caught", *col(lambda x: "{}/{}".format(*_pair(x["ep"], "caught", "episodes")))],
        [f"nsrdb ({t['train']['noaf'].get('hours', 0):.0f} h): false alerts",
         *col(lambda x: str(int(x["noaf"].get("false", 0))))],
        ["nsrdb: false alerts per day",
         *col(lambda x: "-" if R.per_day(x["noaf"]) is None else f"{R.per_day(x['noaf']):.3f}")],
        ["ltafdb: false alerts (outside AF)", *col(lambda x: str(int(x["lt"].get("false", 0))))],
        [f"false alerts starting in the first {R.START_S:g} s",
         *col(lambda x: str(int(x["ep"].get("false_at_start", 0))))],
    ])
    _signal_lines(per, keys, looks)
    _changed(per, keys, looks, ("long_caught", "caught", "false", "true"))
    return t


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", choices=("shockable", "rhythm"), default=None)
    ap.add_argument("--looks", type=float, nargs="+", default=list(LOOKS), help="look-aheads to try, seconds")
    ap.add_argument("--chip-hz", type=float, default=CHIP_HZ, help="chip high-pass for the reported column; 0: none")
    ap.add_argument("--dhpf", action="store_true", help="the chip's digital 0.5 Hz high-pass on too (reported)")
    ap.add_argument("--shock-models", type=Path, default=R.MODELS["shockable"])
    ap.add_argument("--rhythm-models", type=Path, default=R.MODELS["rhythm"])
    ap.add_argument("--max-records", type=int, default=None, help="per database, for a quick try (not judged)")
    ap.add_argument("--cache", type=Path, default=CACHE_DIR)
    ap.add_argument("--raw", type=Path, default=RAW_DIR)
    ap.add_argument("--keep", type=Path, default=KEEP, help="where each recording's result is kept")
    ap.add_argument("--fresh", action="store_true", help="start over: drop kept results")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", type=Path, default=ROOT / "runs" / "filter_window_eval.json")
    a = ap.parse_args(argv)
    looks = tuple(sorted(set(float(v) for v in a.looks)))
    if not looks or min(looks) < 0:
        raise SystemExit("--looks: one or more look-aheads of 0 s or more")

    import torch
    device = torch.device(a.device)
    print(f"Training filter: model_path (zero phase, notch {C.MAINS_HZ:g} Hz).  App's filter: windowed_model_path "
          f"(notch {C.DEVICE_MAINS_HZ:g} Hz, back to front every {APP_BLOCK_SEC:g} s) at "
          + ", ".join(f"{v:g} s" for v in looks) + " of look-ahead"
          + (f"; chip column: {a.chip_hz:g} Hz high-pass" + (" and the 0.5 Hz digital one" if a.dhpf else "")
             + f" before it at {max(looks):g} s" if a.chip_hz else "") + ".")
    for v in looks:
        print(f"  {v:g} s: a sample is final {v:g} to {v + APP_BLOCK_SEC:g} s after it arrives")
    shock = af = None
    out = {"looks": list(looks), "block_s": APP_BLOCK_SEC, "chip_hz": a.chip_hz, "dhpf": a.dhpf}
    if a.only in (None, "shockable"):
        per, thr, rule = run_model("shockable", a.shock_models, a.cache, a.raw, device, looks, a.chip_hz, a.dhpf,
                                   a.max_records, a.fresh, a.keep)
        shock = report_shock(per, looks)
        out["shockable"] = {"threshold": thr, "rule": list(rule), "totals": shock}
    if a.only in (None, "rhythm"):
        per, thr, rule = run_model("rhythm", a.rhythm_models, a.cache, a.raw, device, looks, a.chip_hz, a.dhpf,
                                   a.max_records, a.fresh, a.keep)
        af = report_af(per, looks)
        out["rhythm"] = {"threshold": thr, "rule": list(rule), "totals": af}

    rows, verdict = judge(shock, af, looks, trial=a.max_records is not None)
    if a.only and not verdict.startswith("TRIAL"):
        verdict += f" ({a.only} only)"
    print("\n" + "=" * 110)
    for kind, what, value, good in rows:
        mark = {"check": {True: "yes", False: "no", None: "-"}, "bar": {True: "PASS", False: "FAIL", None: "-"},
                "chip": {True: "met", False: "not met", None: "-"}}[kind][good]
        print(f"  {what:<72}{value:>28}  {mark}")
    print("  (chip rows are reported, not judged)" if any(r[0] == "chip" for r in rows) else "")
    print(f"VERDICT: {verdict}")
    out["rows"] = [list(r) for r in rows]
    out["verdict"] = verdict
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=2, default=float), encoding="utf-8")
    print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
