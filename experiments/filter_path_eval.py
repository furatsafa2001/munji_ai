"""RhythmNet and ShockableNet on the app's filter: do their alerts change?

    python experiments/filter_path_eval.py                    # both models, every recording (long)
    python experiments/filter_path_eval.py --max-records 1    # a quick try: one recording per database
    python experiments/filter_path_eval.py --only shockable   # or --only rhythm
    python experiments/filter_path_eval.py --fresh            # start over instead of going on

Why (item 1 of the list before the pipeline test, 13 December 2026)
-------------------------------------------------------------------
Every model trained on signal filtered by munji_ai.data.preprocess.model_path:
band-pass 0.5 to 40 Hz (Butterworth, order 4) and a 50 Hz notch, both zero
phase (filtfilt), which needs the whole recording. The app filters the signal
as it arrives, forward only and from a zero state at patch-on
(munji_ai.inference.pipeline.causal_model_path: the same band-pass with
sosfilt, then the notch at config.DEVICE_MAINS_HZ, 60 Hz, with lfilter;
exports/beat_path_raw_golden.json follows it). The quality gate and the beat
model were checked on that path. RhythmNet and ShockableNet were not, and
their exports (exports/rhythm_net.json, exports/shockable_net.json) still
describe the training filter only. tests/test_device_notch.py shows that the
50 and 60 Hz notches differ negligibly inside the band, so what changes here is
mostly the forward-only filtering: it delays the signal and bends the lowest
frequencies a little (the beat model's R peaks moved +8 ms, median).

What runs (fixed 13 December 2026, before running)
--------------------------------------------------
The two evaluations that chose the operating points, unchanged, on the same
recordings, twice: once as they were, once with the app's filter. Each
recording is read once and its raw samples go through both filters; the
labels come from the training-filtered record, as when the points were
chosen. Each recording is scored by the fold model that held its patient out,
so only train and val patients are read: the test split never is. No quality
gate, as then. Threshold and N of M are the app's own, read from each model's
export (exports/<model>.json, "decision").

ShockableNet  the counting of eval/shockable_report.continuous_section:
              P(shockable) >= 0.56, 4 of the last 6 windows, 5 s windows every
              2.5 s; fold models in --shock-models (checkpoints/shock_cv_aha,
              the folds of the model in the app). Arrest recordings cudb and
              vfdb: sustained episodes (30 s or more). Full days nsrdb, stdb,
              edb and fantasia: false alarms per patient-day.
RhythmNet     the counting of eval/af_alarm_rate: P(AF) >= 0.60, 4 of the last
              6 windows, 30 s windows every 15 s; fold models in
              --rhythm-models (checkpoints/rhythm_cv). nsrdb: false alerts per
              day. ltafdb: AF episodes of 6 minutes or more caught.

Check first, on the training filter: the run gives back the numbers the points
were chosen on. ShockableNet: 83 of 83 sustained episodes, 0.14 false alarms
per patient-day (config.py, SHOCKABLE_THRESHOLD). RhythmNet: 69 of 76 AF
episodes of 6 minutes or more, 0.11 false alerts per day on nsrdb (commit
3f57305). If one differs, the verdict is UNSURE: the data, the folds or the
code are not those of the choice, so the comparison is shown but not judged.

Bars, on the app's filter
S1  Every sustained VF/VT episode caught: the safety requirement the threshold
    was chosen on (config.py; eval/shockable_report.comparison).
S2  0.29 false alarms per patient-day or fewer: the wearable defibrillator
    study goal (Poole et al., J Cardiovasc Electrophysiol 2022), the other bar
    the threshold was chosen on.
R1  No AF episode of 6 minutes or more lost: at least as many caught as with
    the training filter. Ours: there is no published bar, and the filter must
    not cost an alert that the model gives today.
R2  No more false AF alerts on nsrdb than with the training filter. Ours, for
    the same reason.
All four pass: the app's filter stays, and the two exports get the app's path
written in (the rest of item 1). One fails: the recordings it names are looked
at, and the fix is chosen with the team (for example, filtering each window
both ways in the app, after a short wait for the samples that follow it).
Nothing changes before that.

Expected (ours): PASS. RhythmNet reads how irregular the beats are, and a delay
that is the same for every beat leaves the intervals between them as they are;
ShockableNet reads fibrillation's shape, inside the band the filter keeps. A
few windows near a threshold may cross it.

Also printed, not judged: windows on the other side of the threshold, the mean
and largest change in probability, false alarms that start in a recording's
first 30 s (the app's filter starts from a zero state at patch-on, and so
does this one at each recording's start), and every recording whose alarms or
episodes changed.

Going on after a stop: each recording's result is kept in
checkpoints/filter_path/<model>/ (a small json each). Started again, the run
uses the ones made with the same fold models, settings and code (their
signature) and does the rest. --fresh starts over.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from munji_ai import config as C  # noqa: E402
from munji_ai.config import CACHE_DIR, RAW_DIR, TARGET_FS  # noqa: E402
from munji_ai.data import loader  # noqa: E402
from munji_ai.data import preprocess as pp  # noqa: E402
from munji_ai.inference.pipeline import causal_model_path  # noqa: E402

EXPORTS = ROOT / "exports"
KEEP = ROOT / "checkpoints" / "filter_path"
MODELS = {"shockable": ROOT / "checkpoints" / "shock_cv_aha", "rhythm": ROOT / "checkpoints" / "rhythm_cv"}
EXPORT_NAME = {"shockable": "shockable_net", "rhythm": "rhythm_net"}

SHOCK_ARREST = ("cudb", "vfdb")                     # eval/shockable_report.py --arrest-datasets
SHOCK_DAYS = ("nsrdb", "stdb", "edb", "fantasia")   # eval/shockable_report.py --day-datasets
AF_NO_AF = ("nsrdb",)                               # false alerts per day (commit 3f57305)
AF_EPISODES = ("ltafdb",)                           # AF episodes of 6 min or more
DATASETS = {"shockable": SHOCK_ARREST + SHOCK_DAYS, "rhythm": AF_NO_AF + AF_EPISODES}

# What the operating points were chosen on, with the training filter.
CHOSEN = {"sustained": (83, 83),            # config.py, SHOCKABLE_THRESHOLD
          "shock_per_day": 0.14,            # same place
          "af_long": (69, 76),              # commit 3f57305
          "af_nsrdb_per_day": 0.11}         # same place
WCD_GOAL = 0.29                             # Poole et al., J Cardiovasc Electrophysiol 2022
START_S = 30.0                              # false alarms starting before this are shown apart

SHOCK_KEYS = ("false", "true", "intermediate", "episodes", "caught", "sus_episodes", "sus_caught")
AF_KEYS = ("false", "true", "episodes", "caught", "long_episodes", "long_caught")

# What a kept result depends on, besides this file and the fold models.
CODE = ("munji_ai/config.py", "munji_ai/data/loader.py", "munji_ai/data/preprocess.py",
        "munji_ai/data/windows.py", "munji_ai/data/shockable_labels.py", "munji_ai/inference/pipeline.py",
        "munji_ai/eval/false_alarm_rate.py", "munji_ai/eval/af_alarm_rate.py",
        "munji_ai/models/shockable_net.py", "munji_ai/models/rhythm_net.py")


def decision(model: str) -> tuple[float, tuple[int, int]]:
    """The app's threshold and N of M for this model, from its export."""
    d = json.loads((EXPORTS / f"{EXPORT_NAME[model]}.json").read_text(encoding="utf-8"))["decision"]
    return float(d["threshold"]), tuple(int(v) for v in d["confirmation_n_of_m"])


def both_signals(dataset: str, name: str, raw: Path):
    """One read of a recording, its raw samples through both filters.

    Returns (record, app): the record exactly as load_record gives it (the
    training filter, and the labels), and the same raw samples through the
    app's filter, causal_model_path.
    """
    seen = {}
    keep = pp.model_path

    def tap(x, fs_in, apply_notch=True):
        seen["app"] = causal_model_path(x, fs_in)
        return keep(x, fs_in, apply_notch)

    pp.model_path = tap
    try:
        rec = loader.load_record(dataset, name, raw)
    finally:
        pp.model_path = keep
    app = seen.get("app")
    if app is None or len(app) != len(rec.signal):
        raise RuntimeError(f"{dataset}/{name}: the app's filter did not give the record's length")
    return rec, app


def alarm_starts(pred: np.ndarray, truth: np.ndarray, rule, excluded=None) -> list:
    """(first confirming window, kind) of each alarm, kinds as the counting has them.

    Kind is "true", "false" or, when excluded is given, "intermediate":
    eval/false_alarm_rate.count_alarms's classes, and eval/af_alarm_rate.count's
    without excluded.
    """
    n, m = rule
    pred = np.asarray(pred, dtype=bool)
    truth = np.asarray(truth, dtype=bool)
    csum = np.concatenate([[0], np.cumsum(pred)])
    idx = np.arange(len(pred))
    fired = (csum[idx + 1] - csum[np.maximum(0, idx - m + 1)]) >= n
    if excluded is not None:
        excluded = np.asarray(excluded, dtype=bool) & ~truth
    out = []
    for i in np.flatnonzero(fired):
        if i == 0 or not fired[i - 1]:
            lo = max(0, i - m + 1)
            if truth[lo:i + 1].any():
                kind = "true"
            elif excluded is not None and excluded[lo:i + 1].any():
                kind = "intermediate"
            else:
                kind = "false"
            out.append((int(lo), kind))
    return out


def window_stats(s_train: np.ndarray, s_app: np.ndarray, thr: float) -> dict:
    d = np.abs(np.asarray(s_train, dtype=np.float64) - np.asarray(s_app, dtype=np.float64))
    return {"windows": int(len(d)), "flipped": int(((s_train >= thr) != (s_app >= thr)).sum()),
            "abs_dp_sum": float(d.sum()), "abs_dp_max": float(d.max()) if len(d) else 0.0}


def shock_record(model, rec, app: np.ndarray, thr: float, rule, device) -> dict:
    """One recording, both filters, counted as shockable_report.continuous_section counts."""
    from munji_ai.data.shockable_labels import scoring_flags
    from munji_ai.eval.false_alarm_rate import count_alarms, window_scores

    s_train = window_scores(model, rec.signal, device)
    s_app = window_scores(model, app, device)
    truth, inter = scoring_flags(rec, len(s_train))
    inter &= ~truth
    stride = C.WINDOW_STRIDE_SEC["shockable"]
    out = {"hours": len(rec.signal) / TARGET_FS / 3600, **window_stats(s_train, s_app, thr)}
    for side, s in (("train", s_train), ("app", s_app)):
        pred = s >= thr
        c = count_alarms(pred, truth, rule, excluded=inter)
        out[side] = {k: int(c[k]) for k in SHOCK_KEYS}
        out[side]["false_from_s"] = [lo * stride for lo, kind in alarm_starts(pred, truth, rule, inter)
                                     if kind == "false"]
    return out


def af_record(model, rec, app: np.ndarray, thr: float, rule, device) -> dict:
    """One recording, both filters, counted as eval/af_alarm_rate counts."""
    from munji_ai.eval.af_alarm_rate import count, truth_flags, window_scores

    s_train = window_scores(model, rec.signal, device)
    s_app = window_scores(model, app, device)
    truth = truth_flags(rec, len(s_train))
    stride = C.WINDOW_STRIDE_SEC["rhythm"]
    out = {"hours": len(rec.signal) / TARGET_FS / 3600, **window_stats(s_train, s_app, thr)}
    for side, s in (("train", s_train), ("app", s_app)):
        pred = s >= thr
        c = count(pred, truth, rule)
        out[side] = {k: int(c[k]) for k in AF_KEYS}
        out[side]["false_from_s"] = [lo * stride for lo, kind in alarm_starts(pred, truth, rule)
                                     if kind == "false"]
    return out


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def signature(model: str, models_dir: Path, thr: float, rule) -> str:
    """What a kept result was made with: code, fold models, settings and both filters."""
    h = hashlib.sha256()
    for rel in (str(Path(__file__).resolve().relative_to(ROOT)),) + CODE:
        h.update(rel.encode() + b"\0" + _sha(ROOT / rel).encode() + b"\0")
    stem = "shockable_fold" if model == "shockable" else "rhythm_fold"
    for p in sorted(models_dir.glob(f"{stem}*.pt")) + [models_dir / f"{model}_oof.npz"]:
        h.update(p.name.encode() + b"\0" + (_sha(p) if p.exists() else "missing").encode() + b"\0")
    settings = {"model": model, "threshold": thr, "rule": list(rule), "fs": TARGET_FS,
                "band": list(C.MODEL_BAND), "order": C.FILTER_ORDER, "notch_q": C.NOTCH_Q,
                "train_notch_hz": C.MAINS_HZ, "app_notch_hz": C.DEVICE_MAINS_HZ,
                "window_s": C.WINDOW_SEC[model], "stride_s": C.WINDOW_STRIDE_SEC[model]}
    h.update(json.dumps(settings, sort_keys=True).encode())
    return h.hexdigest()


def kept_file(folder: Path, dataset: str, name: str) -> Path:
    return folder / f"{dataset}__{str(name).replace(os.sep, '_').replace('/', '_')}.json"


def kept(path: Path, sig: str):
    """A kept result made with this signature, or None (none, broken or other)."""
    try:
        d = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return d.get("result") if isinstance(d, dict) and d.get("signature") == sig else None


def keep(path: Path, sig: str, result: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(".part")
    part.write_text(json.dumps({"signature": sig, "result": result}), encoding="utf-8")
    os.replace(part, path)


def run_model(model: str, models_dir: Path, cache: Path, raw: Path, device, max_records=None,
              fresh: bool = False, folder: Path | None = None) -> tuple[dict, float, tuple]:
    """Every recording of the model's databases, both filters; {(dataset, record): result}."""
    if model == "shockable":
        from munji_ai.eval import false_alarm_rate as tool
        score = shock_record
    else:
        from munji_ai.eval import af_alarm_rate as tool
        score = af_record
    thr, rule = decision(model)
    folds = tool.fold_of_records(models_dir / f"{model}_oof.npz", cache)
    nets = tool.load_fold_models(models_dir, device)
    sig = signature(model, models_dir, thr, rule)
    folder = (folder or KEEP) / model
    if fresh and folder.exists():
        for p in folder.glob("*.json"):
            p.unlink()
    print(f"\n{model}: {len(nets)} fold models from {models_dir}, threshold {thr:g}, {rule[0]} of {rule[1]}")
    per, t0, done_before = {}, time.time(), 0
    for ds in DATASETS[model]:
        keys = sorted(k for k in folds if k[0] == ds)[:max_records]
        if not keys:
            print(f"  {ds:<9} no recordings in the out-of-fold file, skipped")
            continue
        for j, (_, name) in enumerate(keys, 1):
            f = folds[(ds, name)]
            if f not in nets:
                continue
            path = kept_file(folder, ds, name)
            got = kept(path, sig)
            if got is None:
                rec, app = both_signals(ds, name, raw)
                got = score(nets[f], rec, app, thr, rule, device)
                got.update(dataset=ds, record=name, fold=int(f))
                keep(path, sig, got)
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


def total(per: dict, datasets, side: str) -> dict:
    out = defaultdict(float)
    for (ds, _), r in per.items():
        if ds not in datasets:
            continue
        out["hours"] += r["hours"]
        out["recordings"] += 1
        for k, v in r[side].items():
            if k != "false_from_s":
                out[k] += v
        out["false_at_start"] += sum(1 for s in r[side]["false_from_s"] if s < START_S)
    return dict(out)


def per_day(t: dict) -> float | None:
    return t.get("false", 0) / t["hours"] * 24 if t.get("hours") else None


def changed(per: dict, keys) -> list:
    """Recordings whose counts differ between the filters, with what changed."""
    rows = []
    for (ds, name), r in sorted(per.items()):
        diff = {k: (r["train"][k], r["app"][k]) for k in keys if r["train"][k] != r["app"][k]}
        if diff:
            rows.append((ds, name, diff))
    return rows


def judge(shock: dict | None, af: dict | None, trial: bool = False) -> tuple[list, str]:
    """Rows (what, value, True / False / None) and the verdict.

    shock: totals {"arrest_train", "arrest_app", "days_train", "days_app"};
    af: totals {"noaf_train", "noaf_app", "ep_train", "ep_app"}; None if not run.
    """
    checks, bars = [], []
    if shock:
        at, aa, dt, da = shock["arrest_train"], shock["arrest_app"], shock["days_train"], shock["days_app"]
        sus_t = (int(at.get("sus_caught", 0)), int(at.get("sus_episodes", 0)))
        pd_t, pd_a = per_day(dt), per_day(da)
        checks.append(("ShockableNet, training filter: sustained episodes caught", f"{sus_t[0]} of {sus_t[1]}",
                       sus_t == CHOSEN["sustained"]))
        checks.append(("ShockableNet, training filter: false alarms per patient-day",
                       "-" if pd_t is None else f"{pd_t:.3f}",
                       pd_t is not None and round(pd_t, 2) == CHOSEN["shock_per_day"]))
        sus_a = (int(aa.get("sus_caught", 0)), int(aa.get("sus_episodes", 0)))
        bars.append(("S1  app filter: every sustained VF/VT episode caught", f"{sus_a[0]} of {sus_a[1]}",
                     None if sus_a[1] == 0 else sus_a[0] == sus_a[1]))
        bars.append((f"S2  app filter: false alarms per patient-day <= {WCD_GOAL}",
                     "-" if pd_a is None else f"{pd_a:.3f}", None if pd_a is None else pd_a <= WCD_GOAL))
    if af:
        nt, na, et, ea = af["noaf_train"], af["noaf_app"], af["ep_train"], af["ep_app"]
        long_t = (int(et.get("long_caught", 0)), int(et.get("long_episodes", 0)))
        pd_t = per_day(nt)
        checks.append(("RhythmNet, training filter: AF episodes of 6 min or more", f"{long_t[0]} of {long_t[1]}",
                       long_t == CHOSEN["af_long"]))
        checks.append(("RhythmNet, training filter: false alerts per day on nsrdb",
                       "-" if pd_t is None else f"{pd_t:.3f}",
                       pd_t is not None and round(pd_t, 2) == CHOSEN["af_nsrdb_per_day"]))
        long_a = (int(ea.get("long_caught", 0)), int(ea.get("long_episodes", 0)))
        bars.append(("R1  app filter: no AF episode of 6 min or more lost",
                     f"{long_a[0]} of {long_a[1]} (training filter {long_t[0]})",
                     None if long_a[1] == 0 else long_a[0] >= long_t[0]))
        f_t, f_a = int(nt.get("false", 0)), int(na.get("false", 0))
        bars.append(("R2  app filter: no more false AF alerts on nsrdb",
                     f"{f_a} (training filter {f_t})", None if not na.get("hours") else f_a <= f_t))
    rows = [("check", *c) for c in checks] + [("bar", *b) for b in bars]
    if trial:
        verdict = "TRIAL: --max-records, not judged"
    elif not rows:
        verdict = "nothing run"
    elif any(c[2] is not True for c in checks):
        verdict = "UNSURE: the training filter does not give back the chosen numbers"
    elif any(b[2] is False for b in bars):
        verdict = "FAIL: " + ", ".join(b[0].split()[0] for b in bars if b[2] is False)
    elif any(b[2] is None for b in bars):
        verdict = "UNSURE: a bar had nothing to judge"
    else:
        verdict = "PASS"
    return rows, verdict


def _windows_line(per: dict, thr: float) -> str:
    w = sum(r["windows"] for r in per.values())
    if not w:
        return "  windows   none"
    flipped = sum(r["flipped"] for r in per.values())
    mean = sum(r["abs_dp_sum"] for r in per.values()) / w
    big = max(r["abs_dp_max"] for r in per.values())
    return (f"  windows   {w:,}; on the other side of {thr:g} with the app's filter: {flipped:,} "
            f"({flipped / w:.2%}); change in P: mean {mean:.4f}, largest {big:.3f}")


def _side_by_side(rows) -> None:
    print(f"  {'':<44}{'training':>12}{'app':>12}")
    for label, a, b in rows:
        print(f"  {label:<44}{a:>12}{b:>12}")


def report_shock(per: dict, thr: float) -> dict:
    t = {k: total(per, SHOCK_ARREST if k.startswith("arrest") else SHOCK_DAYS, k.split("_")[1])
         for k in ("arrest_train", "arrest_app", "days_train", "days_app")}
    pd_t, pd_a = per_day(t["days_train"]), per_day(t["days_app"])

    def fmt(v, spec="d"):
        return "-" if v is None else format(v, spec)

    print("\nShockableNet")
    _side_by_side([
        ("arrest: sustained episodes caught", f"{int(t['arrest_train'].get('sus_caught', 0))}/"
         f"{int(t['arrest_train'].get('sus_episodes', 0))}",
         f"{int(t['arrest_app'].get('sus_caught', 0))}/{int(t['arrest_app'].get('sus_episodes', 0))}"),
        ("arrest: all episodes caught", f"{int(t['arrest_train'].get('caught', 0))}/"
         f"{int(t['arrest_train'].get('episodes', 0))}",
         f"{int(t['arrest_app'].get('caught', 0))}/{int(t['arrest_app'].get('episodes', 0))}"),
        ("arrest: false alarms", fmt(int(t["arrest_train"].get("false", 0))),
         fmt(int(t["arrest_app"].get("false", 0)))),
        (f"days ({t['days_train'].get('hours', 0):.0f} h): false alarms", fmt(int(t["days_train"].get("false", 0))),
         fmt(int(t["days_app"].get("false", 0)))),
        ("days: false alarms per patient-day", fmt(pd_t, ".3f"), fmt(pd_a, ".3f")),
        (f"false alarms starting in the first {START_S:g} s",
         fmt(int(t["arrest_train"].get("false_at_start", 0) + t["days_train"].get("false_at_start", 0))),
         fmt(int(t["arrest_app"].get("false_at_start", 0) + t["days_app"].get("false_at_start", 0)))),
    ])
    print(_windows_line(per, thr))
    rows = changed(per, ("sus_caught", "caught", "false", "true", "intermediate"))
    print(f"  recordings whose alarms changed: {len(rows)}")
    for ds, name, diff in rows:
        print(f"    {ds}/{name}: " + ", ".join(f"{k} {a} -> {b}" for k, (a, b) in diff.items()))
    return t


def report_af(per: dict, thr: float) -> dict:
    t = {"noaf_train": total(per, AF_NO_AF, "train"), "noaf_app": total(per, AF_NO_AF, "app"),
         "ep_train": total(per, AF_NO_AF + AF_EPISODES, "train"),
         "ep_app": total(per, AF_NO_AF + AF_EPISODES, "app")}
    lt, la = total(per, AF_EPISODES, "train"), total(per, AF_EPISODES, "app")
    pd_t, pd_a = per_day(t["noaf_train"]), per_day(t["noaf_app"])
    print("\nRhythmNet")
    _side_by_side([
        ("AF episodes of 6 min or more caught", f"{int(t['ep_train'].get('long_caught', 0))}/"
         f"{int(t['ep_train'].get('long_episodes', 0))}",
         f"{int(t['ep_app'].get('long_caught', 0))}/{int(t['ep_app'].get('long_episodes', 0))}"),
        ("all AF episodes caught", f"{int(t['ep_train'].get('caught', 0))}/{int(t['ep_train'].get('episodes', 0))}",
         f"{int(t['ep_app'].get('caught', 0))}/{int(t['ep_app'].get('episodes', 0))}"),
        (f"nsrdb ({t['noaf_train'].get('hours', 0):.0f} h): false alerts", str(int(t["noaf_train"].get("false", 0))),
         str(int(t["noaf_app"].get("false", 0)))),
        ("nsrdb: false alerts per day", "-" if pd_t is None else f"{pd_t:.3f}",
         "-" if pd_a is None else f"{pd_a:.3f}"),
        ("ltafdb: false alerts (outside AF)", str(int(lt.get("false", 0))), str(int(la.get("false", 0)))),
        (f"false alerts starting in the first {START_S:g} s",
         str(int(t["ep_train"].get("false_at_start", 0))), str(int(t["ep_app"].get("false_at_start", 0)))),
    ])
    print(_windows_line(per, thr))
    rows = changed(per, ("long_caught", "caught", "false", "true"))
    print(f"  recordings whose alerts changed: {len(rows)}")
    for ds, name, diff in rows:
        print(f"    {ds}/{name}: " + ", ".join(f"{k} {a} -> {b}" for k, (a, b) in diff.items()))
    return t


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", choices=("shockable", "rhythm"), default=None)
    ap.add_argument("--shock-models", type=Path, default=MODELS["shockable"])
    ap.add_argument("--rhythm-models", type=Path, default=MODELS["rhythm"])
    ap.add_argument("--max-records", type=int, default=None, help="per database, for a quick try (not judged)")
    ap.add_argument("--cache", type=Path, default=CACHE_DIR)
    ap.add_argument("--raw", type=Path, default=RAW_DIR)
    ap.add_argument("--keep", type=Path, default=KEEP, help="where each recording's result is kept")
    ap.add_argument("--fresh", action="store_true", help="start over: drop kept results")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", type=Path, default=ROOT / "runs" / "filter_path_eval.json")
    a = ap.parse_args(argv)

    import torch
    device = torch.device(a.device)
    print("Training filter: model_path (zero phase, notch "
          f"{C.MAINS_HZ:g} Hz).  App's filter: causal_model_path (forward only, notch {C.DEVICE_MAINS_HZ:g} Hz).")
    shock = af = None
    out = {}
    if a.only in (None, "shockable"):
        per, thr, rule = run_model("shockable", a.shock_models, a.cache, a.raw, device, a.max_records,
                                   a.fresh, a.keep)
        shock = report_shock(per, thr)
        out["shockable"] = {"threshold": thr, "rule": list(rule), "totals": shock}
    if a.only in (None, "rhythm"):
        per, thr, rule = run_model("rhythm", a.rhythm_models, a.cache, a.raw, device, a.max_records,
                                   a.fresh, a.keep)
        af = report_af(per, thr)
        out["rhythm"] = {"threshold": thr, "rule": list(rule), "totals": af}

    rows, verdict = judge(shock, af, trial=a.max_records is not None)
    if a.only and not verdict.startswith("TRIAL"):
        verdict += f" ({a.only} only)"
    print("\n" + "=" * 100)
    for kind, what, value, ok in rows:
        mark = {True: "yes" if kind == "check" else "PASS", False: "no" if kind == "check" else "FAIL",
                None: "-"}[ok]
        print(f"  {what:<60}{value:>30}  {mark}")
    print(f"\nVERDICT: {verdict}")
    out["rows"] = [list(r) for r in rows]
    out["verdict"] = verdict
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=2, default=float), encoding="utf-8")
    print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
