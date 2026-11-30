"""Real paced ECG through MUNJI: does pacing break the rate, the alerts, the width?

    python experiments/pacemaker_test.py --plot 8
    python experiments/pacemaker_test.py --parts sddb          # one part: sddb, vfdb or ptbxl

The why, the data and the bars (fixed before running): docs/pacemaker_test.md.

Parts
-----
sddb   SDDB 32 (and any other safe SDDB tape the survey found paced): the
       whole tape on the model path at 250 Hz, channel 0. Per minute, from
       the beat annotations: paced (80%+ paced or paced-fusion beats), mixed,
       or unpaced (the control). The VFDB excerpt and everything after it are
       left out. Runs: the rate engine against the same rules on the
       annotated beats (as eval/eval_rules_holter.py), and the app's path for
       emergencies (gate, ShockableNet as deployed, template comparator from
       the patch-on template, decision layer).
vfdb   VFDB 602's "(PM" stretches: emergencies on the app's path, ShockableNet
       the fold model that held 602 out (checkpoints/shock_cv_aha).
ptbxl  PTB-XL V5, 10 s: paced records of folds 1 to 9 and as many unpaced ones
       (seeded draw, same folds). Per record: the rate over the 10 s against
       GE 12SL's (PTB-XL+ RR_Mean_Global), beats counted, the patch-on
       template, the wide-baseline call (judged on fold 9 only), and
       ShockableNet's windows.

Reads only; writes checkpoints/pacemaker/pacemaker_test.json (and, with
--plot, pacemaker_alerts.png). The test split is never read.
"""

from __future__ import annotations

import argparse
import ast
import csv
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from munji_ai import config as C  # noqa: E402

FS = C.TARGET_FS
EC13_REL, EC13_BPM = 0.10, 5.0              # ANSI/AAMI EC13: within 10% or 5 bpm
EXPLAIN_S = 60.0                            # an alert this close to an annotated event is not false
MATCH_S = 30.0                              # a rate alert matched by the reference within this (eval_rules_holter)
PACED = {"/", "f"}
VENTRICULAR = {"V", "E", "r"}
PACED_MIN, MIXED_MIN = 0.80, 0.20
TAG = {0: "unpaced", 1: "mixed", 2: "paced", -1: "left out"}
DOUBLE = 1.5                                # beats counted / expected at or over this: counted twice
VFDB_PACED = ("602",)
OUT = Path("checkpoints/pacemaker")


# ------------------------------------------------------------------ small parts
def ec13_ok(eng: float, ref: float) -> bool:
    return bool(np.isfinite(eng) and np.isfinite(ref) and abs(eng - ref) <= max(EC13_REL * ref, EC13_BPM))


def minute_tags(t: np.ndarray, sym: np.ndarray, n_min: int) -> np.ndarray:
    """Per minute: 2 paced, 1 mixed, 0 unpaced, -1 too few beats to say."""
    tags = np.full(n_min, -1, np.int64)
    m = np.floor(np.asarray(t, float) / 60.0).astype(np.int64)
    paced = np.isin(np.asarray(sym), list(PACED))
    for k in range(n_min):
        sel = m == k
        if sel.sum() < 20:
            continue
        share = paced[sel].mean()
        tags[k] = 2 if share >= PACED_MIN else 1 if share >= MIXED_MIN else 0
    return tags


def ventricular_events(t: np.ndarray, sym: np.ndarray, marks: np.ndarray = ()) -> list:
    """(start s, end s) of every annotated ventricular event: runs of 3 or
    more ventricular beats over 100 bpm, and VF or flutter marks."""
    t, sym = np.asarray(t, float), np.asarray(sym)
    v = np.isin(sym, list(VENTRICULAR))
    out, i = [], 0
    while i < len(v):
        if not v[i]:
            i += 1
            continue
        j = i
        while j + 1 < len(v) and v[j + 1]:
            j += 1
        if j - i + 1 >= C.VT_MIN_BEATS and j > i:
            bpm = 60.0 / np.median(np.diff(t[i:j + 1]))
            if bpm > C.VT_MIN_BPM:
                out.append((float(t[i]), float(t[j])))
        i = j + 1
    out += [(float(a), float(a) + 1.0) for a in np.asarray(marks, float)]
    return sorted(out)


def longest_run(mask: np.ndarray) -> tuple | None:
    """(first, end) indexes of the longest run of True, or None."""
    best, i, m = None, 0, np.asarray(mask, bool)
    while i < len(m):
        if not m[i]:
            i += 1
            continue
        j = i
        while j < len(m) and m[j]:
            j += 1
        if best is None or j - i > best[1] - best[0]:
            best = (i, j)
        i = j
    return best


def explained(at: float, events: list, margin: float = EXPLAIN_S) -> bool:
    return any(a - margin <= at <= b + margin for a, b in events)


def per_minute(win_t: np.ndarray, ok: np.ndarray, tags: np.ndarray, which: int) -> np.ndarray:
    """Share of right windows in each minute of the given tag (by the window's
    middle minute)."""
    win_t, ok = np.asarray(win_t, float), np.asarray(ok, bool)
    mid = np.floor((win_t - C.RULES_WINDOW_SEC / 2) / 60.0).astype(np.int64)
    out = []
    for k in np.flatnonzero(tags == which):
        sel = mid == k
        if sel.any():
            out.append(ok[sel].mean())
    return np.asarray(out, float)


def p1(test: np.ndarray, ctrl: np.ndarray) -> dict:
    """Bar P1: the test mean at least the control mean less two standard
    errors of the test mean."""
    test, ctrl = np.asarray(test, float), np.asarray(ctrl, float)
    if test.size < 2 or ctrl.size == 0:
        return {"n": int(test.size), "passed": None}
    m, c = float(test.mean()), float(ctrl.mean())
    se = float(test.std(ddof=1) / np.sqrt(test.size))
    return {"n": int(test.size), "n_ctrl": int(ctrl.size), "test": m, "ctrl": c, "se": se,
            "passed": bool(m >= c - 2 * se)}


def p1_binary(test: np.ndarray, ctrl: np.ndarray) -> dict:
    """Bar P1 for one yes/no per record: the same rule, binomial standard error."""
    test, ctrl = np.asarray(test, bool), np.asarray(ctrl, bool)
    if test.size == 0 or ctrl.size == 0:
        return {"n": int(test.size), "passed": None}
    m, c = float(test.mean()), float(ctrl.mean())
    se = float(np.sqrt(max(m * (1 - m), 1e-12) / test.size))
    return {"n": int(test.size), "n_ctrl": int(ctrl.size), "test": m, "ctrl": c, "se": se,
            "passed": bool(m >= c - 2 * se)}


def frozen_mask(raw: np.ndarray, fs: float, n_out: int, frozen_sec: float = 0.5) -> np.ndarray:
    """True where the raw signal is NaN or stuck (eval_rules_holter.missing_mask)."""
    raw = np.asarray(raw, float)
    miss = np.isnan(raw)
    run = max(2, int(frozen_sec * fs))
    same = np.concatenate([[False], np.diff(raw) == 0])
    edges = np.flatnonzero(np.diff(np.concatenate([[0], same.astype(np.int8), [0]])))
    for a, b in zip(edges[::2], edges[1::2]):
        if b - a + 1 >= run:
            miss[max(a - 1, 0):b] = True
    pos = np.minimum((np.arange(n_out) * len(raw) / max(n_out, 1)).astype(np.int64), len(raw) - 1)
    return miss[pos]


# ------------------------------------------------------------------ the rate
def rate_run(x: np.ndarray, ref_beats: np.ndarray, missing: np.ndarray, keep_until: float) -> dict:
    """The rate engine and the same rules on the annotated beats, window by
    window up to keep_until s. Returns window times, engine and reference
    rates, and the alerts of both [(t, family, severity)]."""
    from munji_ai.decision.decision_layer import DecisionLayer
    from munji_ai.eval.eval_rules_holter import FAMILY_OF, reference_report
    from munji_ai.rules.rate_engine import RateReport, analyse

    win, step = int(C.RULES_WINDOW_SEC * FS), int(C.RULES_STRIDE_SEC * FS)
    cum = np.concatenate([[0], np.cumsum(missing)])
    dl_e, dl_r = DecisionLayer(), DecisionLayer()
    T, E, R, ea, ra = [], [], [], [], []
    stop = min(len(x), int(keep_until * FS))
    for s in range(0, stop - win + 1, step):
        t = (s + win) / FS
        if cum[s + win] - cum[s]:
            dl_e.on_rate(t, RateReport(), usable=True, lead_off=None, complete=False)
            dl_r.on_rate(t, RateReport(), usable=True, lead_off=None, complete=False)
            continue
        eng, ref = analyse(x[s:s + win]), reference_report(ref_beats, s, s + win)
        T.append(t)
        E.append(eng.bpm)
        R.append(ref.bpm)
        ea += [(t, FAMILY_OF[a.kind], a.severity) for a in dl_e.on_rate(t, eng, usable=True, lead_off=None)
               if a.severity != "info"]
        ra += [(t, FAMILY_OF[a.kind], a.severity) for a in dl_r.on_rate(t, ref, usable=True, lead_off=None)
               if a.severity != "info"]
    return {"t": np.asarray(T), "eng": np.asarray(E, float), "ref": np.asarray(R, float), "eng_alerts": ea,
            "ref_alerts": ra}


def false_rate_alerts(eng: list, ref: list, match: float = MATCH_S) -> list:
    """Engine alerts with no reference alert of the same family within match s."""
    return [a for a in eng if not any(f == a[1] and abs(t - a[0]) <= match for t, f, _ in ref)]


# ------------------------------------------------------------------ emergencies
def emergencies(app, x: np.ndarray, wide: np.ndarray | None) -> list:
    """The app's emergency alerts on x: [(t, group)] (tremor_stress.drive)."""
    from tremor_stress import beat_windows, drive

    p5 = app.gate_p(x)
    st, sp = app.shock_p(x)
    if wide is None:
        t = np.zeros(0)
        bw = beat_windows(len(x), t, t.astype(bool), t.astype(bool), p5)
    else:
        t, un, pl = app.beats(x, wide)
        bw = beat_windows(len(x), t, un, pl, p5)
    out = drive(st, sp, bw)
    emergencies.shock_pos = int((sp >= C.SHOCKABLE_THRESHOLD).sum())
    emergencies.shock_n = len(sp)
    return out


def wide_call(model, thr: float, tpl: np.ndarray | None) -> float | None:
    """P(wide) of a wide template, or None."""
    if tpl is None or model is None:
        return None
    import torch

    from munji_ai.models import wide_baseline as WB

    with torch.no_grad():
        p = torch.sigmoid(model(torch.from_numpy(WB.prep(tpl)).to(next(model.parameters()).device)))
    return float(p.cpu().numpy()[0])


# ------------------------------------------------------------------ part: SDDB
def part_sddb(app, wmodel, wthr, raw: Path, tape: str, excerpt: list | None, looks: list) -> dict:
    import wfdb
    from sddb_slow_vt_survey import read_beats, stem_of

    from munji_ai.data import preprocess as pp
    from munji_ai.data import template_pairs as TP

    stem = stem_of(raw, "sddb", tape)
    rec = wfdb.rdrecord(str(stem))
    fs_in = float(rec.fs)
    rawx = np.nan_to_num(np.asarray(rec.p_signal[:, 0], float))
    x = pp.model_path(rawx, int(round(fs_in)))
    b = read_beats(stem, tape)
    keep_until = len(x) / FS
    if excerpt:
        keep_until = min(keep_until, float(excerpt[0]) * 60.0)          # the excerpt and after: left out
    n_min = int(np.ceil(len(x) / FS / 60.0))
    tags = minute_tags(b["t"], b["sym"], n_min)
    tags[int(keep_until // 60):] = -1
    events = ventricular_events(b["t"], b["sym"], b["vf_marks"])
    ref = np.round(np.asarray(b["t"]) * FS).astype(np.int64)
    missing = frozen_mask(rawx, fs_in, len(x))
    rr = rate_run(x, ref, missing, keep_until)
    ok = np.array([ec13_ok(e, r) for e, r in zip(rr["eng"], rr["ref"])])
    bar = p1(per_minute(rr["t"], ok, tags, 2), per_minute(rr["t"], ok, tags, 0))

    def tag_at(t):
        k = int(t // 60)
        return int(tags[k]) if 0 <= k < len(tags) else -1

    false_rate = [a for a in false_rate_alerts(rr["eng_alerts"], rr["ref_alerts"]) if a[0] <= keep_until]
    hours = {TAG[k]: float((tags == k).sum()) / 60.0 for k in (2, 1, 0)}
    tpl, wide = TP.templates_from_signal(x, FS, (), TP.TEMPLATE_SEARCH_SEC)
    run = longest_run(tags == 2)                    # a template made inside the longest paced run
    wide_p = None
    if run is not None and run[1] - run[0] >= 1:
        _, wide_p = TP.templates_from_signal(x[run[0] * 60 * FS:run[1] * 60 * FS], FS, (), None)
    em = emergencies(app, x[:int(keep_until * FS)], wide)
    em_rows = []
    for t, g in em:
        tg = tag_at(t)
        why = explained(t, events)
        em_rows.append({"t": t, "kind": g, "tag": TAG[tg], "explained": why})
        if TAG[tg] in ("paced", "mixed") and not why:
            lo, hi = max(0, int((t - 30) * FS)), min(len(x), int((t + 5) * FS))
            looks.append({"title": f"sddb {tape} at {t / 3600:.2f} h: {g} in {TAG[tg]} rhythm", "t": t,
                          "t0": lo / FS, "y": x[lo:hi],
                          "beats": [(bt, s) for bt, s in zip(b["t"], b["sym"]) if lo / FS <= bt <= hi / FS]})
    return {
        "part": "sddb", "record": tape, "hours": hours, "kept_h": keep_until / 3600.0,
        "template_at": None if tpl is None else [tpl.start, tpl.end],
        "template_tag": None if tpl is None else TAG[tag_at(tpl.start)],
        "p_wide_patch_on": wide_call(wmodel, wthr, wide), "p_wide_paced": wide_call(wmodel, wthr, wide_p),
        "wide_threshold": wthr,
        "hr": {TAG[k]: per_minute(rr["t"], ok, tags, k).mean().item() if (tags == k).any() and
               per_minute(rr["t"], ok, tags, k).size else None for k in (2, 1, 0)},
        "bar_p1": bar,
        "rate_false": [{"t": a[0], "family": a[1], "severity": a[2], "tag": TAG[tag_at(a[0])]} for a in false_rate],
        "emergencies": em_rows,
        "shock_pos": getattr(emergencies, "shock_pos", 0), "shock_n": getattr(emergencies, "shock_n", 0),
    }


# ------------------------------------------------------------------ part: VFDB 602
def pm_spans(stem: Path, fs: float, length_s: float) -> tuple:
    """((PM spans), (spans of VT, VF, flutter, asystole or noise)) in s, from the raw rhythm marks."""
    import wfdb

    ann = wfdb.rdann(str(stem), "atr")
    aux = [str(a).strip("\x00").strip() for a in (ann.aux_note or [])]
    marks = [(s / fs, a) for s, a in zip(ann.sample, aux) if a.startswith("(")]
    pm, bad = [], []
    for i, (t0, a) in enumerate(marks):
        t1 = marks[i + 1][0] if i + 1 < len(marks) else length_s
        if a == "(PM":
            pm.append((t0, t1))
        elif a in ("(VT", "(VF", "(VFL", "(VFIB", "(ASYS", "(NOISE", "(HGEA", "(VER"):
            bad.append((t0, t1))
    return pm, bad


def part_vfdb(gate_ckpt, comp_ckpt, models_dir: Path, raw: Path, name: str, device, looks: list) -> dict:
    from own_beat_safety import blocked_spans, folds_from_oof
    from sddb_slow_vt_survey import stem_of
    from tremor_stress import App

    from munji_ai.data import template_pairs as TP
    from munji_ai.data.loader import list_records, load_record
    from munji_ai.data.shockable_labels import scoring_flags
    from munji_ai.data.windows import rhythm_intervals

    folds, _ = folds_from_oof(models_dir / "shockable_oof.npz", ["vfdb"], lambda ds: list_records(ds, raw))
    f = folds.get(("vfdb", name))
    if f is None:
        return {"part": "vfdb", "record": name, "error": "not in the out-of-fold file"}
    app = App(gate_ckpt, models_dir / f"shockable_fold{f}.pt", comp_ckpt, device)
    rec = load_record("vfdb", name, raw)
    x = np.asarray(rec.signal, float)
    win, stride = C.window_samples("shockable"), C.stride_samples("shockable")
    truth, inter = scoring_flags(rec, (len(x) - win) // stride + 1)
    _, wide = TP.templates_from_signal(x, FS, blocked_spans(truth | inter, rhythm_intervals(rec)), None)
    pm, bad = pm_spans(stem_of(raw, "vfdb", name), FS, len(x) / FS)
    ends = (np.arange(len(truth)) * stride + win) / FS
    events = bad + [(float(e - C.WINDOW_SEC["shockable"]), float(e)) for e in ends[truth | inter]]
    em = emergencies(app, x, wide)
    rows = []
    for t, g in em:
        in_pm = any(a <= t <= b for a, b in pm)
        why = explained(t, events)
        rows.append({"t": t, "kind": g, "in_pm": in_pm, "explained": why})
        if in_pm and not why:
            lo, hi = max(0, int((t - 30) * FS)), min(len(x), int((t + 5) * FS))
            looks.append({"title": f"vfdb {name} at {t:.0f} s: {g} in (PM rhythm", "t": t, "t0": lo / FS,
                          "y": x[lo:hi], "beats": []})
    return {"part": "vfdb", "record": name, "fold": int(f), "pm_min": sum(b - a for a, b in pm) / 60.0,
            "template": wide is not None, "emergencies": rows,
            "shock_pos": getattr(emergencies, "shock_pos", 0), "shock_n": getattr(emergencies, "shock_n", 0)}


# ------------------------------------------------------------------ part: PTB-XL
def ptbxl_rows(raw: Path, seed: int = 0) -> tuple:
    """(paced rows, unpaced rows of the same size), folds 1 to 9, with 12SL's rate."""
    db = raw / "ptbxl" / "ptbxl_database.csv"
    feat = raw / "ptbxl_plus" / "features" / "12sl_features.csv"
    rr = {}
    if feat.exists():
        with open(feat, newline="") as f:
            rd = csv.DictReader(f)
            idc = "ecg_id" if "ecg_id" in (rd.fieldnames or []) else (rd.fieldnames or ["ecg_id"])[0]
            for r in rd:
                try:
                    rr[int(float(r[idc]))] = float(r["RR_Mean_Global"])
                except (KeyError, ValueError, TypeError):
                    pass
    paced, other = [], []
    with open(db, newline="") as f:
        for r in csv.DictReader(f):
            fold = int(float(r["strat_fold"]))
            if fold == 10:
                continue
            codes = ast.literal_eval(r["scp_codes"]) if r.get("scp_codes") else {}
            row = {"ecg_id": int(float(r["ecg_id"])), "fold": fold, "path": str(raw / "ptbxl" / r["filename_hr"])}
            rri = rr.get(row["ecg_id"])
            row["ref_bpm"] = 60000.0 / rri if rri and rri > 0 else float("nan")
            (paced if (bool((r.get("pacemaker") or "").strip()) or "PACE" in codes) else other).append(row)
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(other), size=min(len(paced), len(other)), replace=False) if other else []
    return paced, [other[i] for i in sorted(pick)]


def ptbxl_one(app, wmodel, wthr, row: dict) -> dict:
    from munji_ai.data import preprocess as pp
    from munji_ai.data.wide_templates import _read_v5, template_of
    from munji_ai.rules.rate_engine import analyse, detect_beats

    x, fs = _read_v5(row["path"])
    y = pp.model_path(np.asarray(x, float), fs)
    rep = analyse(y)
    n_beats = len(detect_beats(y, FS)[0])
    expected = row["ref_bpm"] * len(y) / FS / 60.0 if np.isfinite(row["ref_bpm"]) else float("nan")
    tpl, how = template_of(x, fs)
    _, sp = app.shock_p(y)
    pw = wide_call(wmodel, wthr, tpl)
    return {**{k: row[k] for k in ("ecg_id", "fold", "ref_bpm")}, "eng_bpm": float(rep.bpm),
            "ok": ec13_ok(rep.bpm, row["ref_bpm"]), "beats": n_beats, "expected": expected,
            "double": bool(np.isfinite(expected) and expected > 0 and n_beats >= DOUBLE * expected),
            "template": tpl is not None, "method": how, "p_wide": pw,
            "wide": None if pw is None else bool(pw >= wthr),
            "shock_pos": int((sp >= C.SHOCKABLE_THRESHOLD).sum()), "shock_n": int(len(sp))}


def part_ptbxl(app, wmodel, wthr, raw: Path, seed: int) -> dict:
    paced, ctrl = ptbxl_rows(raw, seed)
    res = {"paced": [], "unpaced": []}
    for name, rows in (("paced", paced), ("unpaced", ctrl)):
        for row in rows:
            try:
                res[name].append(ptbxl_one(app, wmodel, wthr, row))
            except Exception as e:                              # one bad file must not stop the run
                res[name].append({"ecg_id": row["ecg_id"], "error": str(e)})
    good = {k: [r for r in v if "error" not in r] for k, v in res.items()}
    have = {k: [r for r in v if np.isfinite(r["ref_bpm"])] for k, v in good.items()}
    bar = p1_binary(np.array([r["ok"] for r in have["paced"]]), np.array([r["ok"] for r in have["unpaced"]]))
    return {"part": "ptbxl", "records": {k: len(v) for k, v in res.items()},
            "errors": {k: sum("error" in r for r in v) for k, v in res.items()}, "bar_p1": bar,
            "summary": {k: summarise_ptbxl(v) for k, v in good.items()}, "rows": res}


def summarise_ptbxl(rows: list) -> dict:
    if not rows:
        return {}
    f9 = [r for r in rows if r["fold"] == 9 and r["wide"] is not None]
    return {"n": len(rows),
            "rate_ok": float(np.mean([r["ok"] for r in rows if np.isfinite(r["ref_bpm"])] or [np.nan])),
            "double": int(sum(r["double"] for r in rows)),
            "template": float(np.mean([r["template"] for r in rows])),
            "wide_fold9": (float(np.mean([r["wide"] for r in f9])) if f9 else None, len(f9)),
            "shock_windows": float(sum(r["shock_pos"] for r in rows) / max(sum(r["shock_n"] for r in rows), 1)),
            "records_with_shock_window": int(sum(r["shock_pos"] > 0 for r in rows))}


# ------------------------------------------------------------------ the bars
def judge(parts: list) -> tuple:
    lines, verdict = [], {}
    for p in parts:
        if p.get("error"):
            lines.append(f"  {p['part']} {p.get('record', '')}: {p['error']}")
            continue
        if p["part"] == "sddb":
            b = p["bar_p1"]
            lines.append(f"SDDB {p['record']}: {p['hours'].get('paced', 0):.1f} h paced, {p['hours'].get('mixed', 0):.1f} h "
                         f"mixed, {p['hours'].get('unpaced', 0):.1f} h unpaced (kept {p['kept_h']:.1f} h)")
            if b.get("passed") is not None:
                lines.append(f"  P1 heart rate within EC13, mean per minute: paced {b['test']:.1%} (n {b['n']}, SE "
                             f"{b['se']:.1%}), unpaced {b['ctrl']:.1%} (n {b['n_ctrl']})  ->  "
                             f"{'PASS' if b['passed'] else 'FAIL'}")
                verdict[f"P1 sddb {p['record']}"] = b["passed"]
            crit = [a for a in p["rate_false"] if a["severity"] == "critical" and a["tag"] in ("paced", "mixed")]
            warn = [a for a in p["rate_false"] if a["severity"] == "warning" and a["tag"] in ("paced", "mixed")]
            em = [e for e in p["emergencies"] if e["tag"] in ("paced", "mixed") and not e["explained"]]
            lines.append(f"  P2 false critical rate alerts in paced or mixed rhythm: {len(crit)}"
                         + (f" ({', '.join(a['family'] for a in crit)})" if crit else ""))
            lines.append(f"  P2 emergency alerts in paced or mixed rhythm, no ventricular event within 60 s: {len(em)}"
                         + (f" ({', '.join(e['kind'] + ' at ' + format(e['t'] / 3600, '.2f') + ' h' for e in em)})"
                            if em else ""))
            verdict[f"P2 sddb {p['record']}"] = not crit and not em
            lines.append(f"  reported: false rate warnings in paced or mixed rhythm {len(warn)}; all emergency "
                         f"alerts {len(p['emergencies'])} (by rhythm: "
                         f"{dict(Counter(e['tag'] for e in p['emergencies']))}); ShockableNet positive windows "
                         f"{p['shock_pos']} of {p['shock_n']}")
            pw = p["p_wide_patch_on"]
            pp_ = p["p_wide_paced"]
            lines.append(f"  reported: patch-on template from {p['template_tag']} rhythm, P(wide) "
                         f"{'-' if pw is None else format(pw, '.2f')}; a template made in paced rhythm, P(wide) "
                         f"{'-' if pp_ is None else format(pp_, '.2f')} (called wide at {p['wide_threshold']:.2f})")
        elif p["part"] == "vfdb":
            em = [e for e in p["emergencies"] if e["in_pm"] and not e["explained"]]
            lines.append(f"VFDB {p['record']} (fold {p['fold']}): {p['pm_min']:.1f} min of (PM; template "
                         f"{'made' if p['template'] else 'none'}")
            lines.append(f"  P2 emergency alerts in (PM rhythm, no ventricular event within 60 s: {len(em)}"
                         + (f" ({', '.join(e['kind'] + ' at ' + format(e['t'], '.0f') + ' s' for e in em)})"
                            if em else ""))
            verdict[f"P2 vfdb {p['record']}"] = not em
        elif p["part"] == "ptbxl":
            b = p["bar_p1"]
            s = p["summary"]
            lines.append(f"PTB-XL V5, 10 s: {p['records']} records (errors {p['errors']})")
            if b.get("passed") is not None:
                lines.append(f"  P1 rate within EC13 of 12SL's: paced {b['test']:.1%} (n {b['n']}, SE {b['se']:.1%}), "
                             f"unpaced {b['ctrl']:.1%} (n {b['n_ctrl']})  ->  {'PASS' if b['passed'] else 'FAIL'}")
                verdict["P1 ptbxl"] = b["passed"]
            for k in ("paced", "unpaced"):
                v = s.get(k) or {}
                if not v:
                    continue
                wf, wn = v["wide_fold9"]
                lines.append(f"  reported, {k}: counted twice {v['double']} of {v['n']}; template made "
                             f"{v['template']:.0%}; called wide on fold 9 "
                             f"{'-' if wf is None else format(wf, '.0%')} (n {wn}); ShockableNet positive windows "
                             f"{v['shock_windows']:.1%}, records with one {v['records_with_shock_window']}")
    failed = [k for k, v in verdict.items() if v is False]
    lines.append("")
    lines.append("RESULT: " + ("no failure found in the paced data available (small; the limit stays, "
                               "docs/pacemaker_test.md)" if verdict and not failed else
                               f"failure in: {', '.join(failed)}" if failed else "nothing judged"))
    return lines, verdict


def plot_looks(looks: list, path: Path) -> bool:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return False
    fig, axes = plt.subplots(len(looks), 1, figsize=(14, 2.0 * len(looks)), squeeze=False)
    for ax, lk in zip(axes[:, 0], looks):
        tt = lk["t0"] + np.arange(len(lk["y"])) / FS - lk["t"]
        ax.plot(tt, lk["y"], color="k", lw=0.5)
        ax.axvline(0, color="C3", lw=1)
        top = float(np.max(lk["y"])) if len(lk["y"]) else 1.0
        for bt, s in lk["beats"]:
            ax.text(bt - lk["t"], top * 1.05, s, fontsize=6, ha="center",
                    color="C2" if s in PACED else "C3" if s in VENTRICULAR else "C0")
        ax.set_title(lk["title"] + "  (red line: the alert; letters: annotated beats, '/' paced)", fontsize=8,
                     loc="left")
        ax.set_yticks([])
    axes[-1, 0].set_xlabel("seconds from the alert")
    fig.tight_layout()
    fig.savefig(path, dpi=90)
    plt.close(fig)
    return True


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", type=Path, default=C.RAW_DIR)
    ap.add_argument("--parts", nargs="+", default=["sddb", "vfdb", "ptbxl"], choices=("sddb", "vfdb", "ptbxl"))
    ap.add_argument("--survey", type=Path, default=C.CACHE_DIR / "pacemaker_survey.json")
    ap.add_argument("--gate-ckpt", type=Path, default=Path("checkpoints/quality_gate.pt"))
    ap.add_argument("--shock-ckpt", type=Path, default=Path("checkpoints/shockable_final_aha/shockable_net.pt"))
    ap.add_argument("--comp-ckpt", type=Path, default=Path("checkpoints/template_comparator/template_comparator.pt"))
    ap.add_argument("--wide-ckpt", type=Path, default=Path("checkpoints/wide_baseline/wide_baseline.pt"))
    ap.add_argument("--models", type=Path, default=Path("checkpoints/shock_cv_aha"))
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--plot", type=int, default=0)
    a = ap.parse_args(argv)

    from tremor_stress import App

    need = [a.gate_ckpt, a.shock_ckpt, a.comp_ckpt] + ([a.survey] if "sddb" in a.parts else []) \
        + ([a.models / "shockable_oof.npz"] if "vfdb" in a.parts else [])
    miss = [str(p) for p in need if not p.exists()]
    if miss:
        print("missing: " + ", ".join(miss) + "  (the survey: python experiments/pacemaker_survey.py)")
        return 1
    app = App(a.gate_ckpt, a.shock_ckpt, a.comp_ckpt, a.device)
    wmodel, wthr = None, float("nan")
    if a.wide_ckpt.exists():
        from munji_ai.train.train_wide_baseline import load_model

        wmodel, ck = load_model(a.wide_ckpt, app.device)
        wthr = float(ck["threshold"])
    else:
        print(f"no {a.wide_ckpt}: width not reported")
    print(f"device {app.device}; ShockableNet {a.shock_ckpt}; wide-baseline threshold {wthr:.3f}")

    parts, looks, t0 = [], [], time.time()
    if "sddb" in a.parts:
        sv = json.loads(a.survey.read_text())
        tapes = [r for r in sv.get("sddb", []) if r.get("paced", 0) + r.get("mixed", 0) > 0]
        for r in tapes:
            print(f"  sddb {r['record']}: running ({r['hours']:.1f} h)...", flush=True)
            parts.append(part_sddb(app, wmodel, wthr, a.raw, r["record"], r.get("excerpt_min"), looks))
            print(f"  sddb {r['record']}: {time.time() - t0:.0f} s", flush=True)
        if not tapes:
            print("  sddb: no paced tape in the survey")
    if "vfdb" in a.parts:
        for name in VFDB_PACED:
            parts.append(part_vfdb(a.gate_ckpt, a.comp_ckpt, a.models, a.raw, name, a.device, looks))
            print(f"  vfdb {name}: {time.time() - t0:.0f} s", flush=True)
    if "ptbxl" in a.parts:
        if (a.raw / "ptbxl" / "ptbxl_database.csv").exists():
            parts.append(part_ptbxl(app, wmodel, wthr, a.raw, a.seed))
            print(f"  ptbxl: {time.time() - t0:.0f} s", flush=True)
        else:
            print("  ptbxl: no data/raw/ptbxl")

    lines, verdict = judge(parts)
    print("\nPACEMAKER TEST (bars: docs/pacemaker_test.md)\n" + "\n".join(lines))
    OUT.mkdir(parents=True, exist_ok=True)
    if looks and a.plot and plot_looks(looks[:a.plot], OUT / "pacemaker_alerts.png"):
        print(f"  picture: {OUT / 'pacemaker_alerts.png'} ({min(len(looks), a.plot)} alerts)")
    (OUT / "pacemaker_test.json").write_text(json.dumps({"lines": lines, "verdict": verdict, "parts": parts},
                                                        indent=1, default=float))
    print(f"\n{time.time() - t0:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
