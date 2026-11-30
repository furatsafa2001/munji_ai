"""The T-wave check and the patient's QRS size from patch-on: before and after, on real data.

    caffeinate -i python experiments/patient_size_eval.py                        # everything
    python experiments/patient_size_eval.py --parts pulses ptbxl challenge        # the quick parts
    python experiments/patient_size_eval.py --parts holter --nsrdb 3 --icentia 3  # a quick look

The why, the data and the bars (fixed before the first run): docs/patient_qrs_size.md.

Four versions of the rate engine, on the same data:
    now      as since 31 October: T-wave check off, no patient size
    T        the T-wave check on, as documented
    size     the patient's QRS size from the patch-on template, T-wave check off
    T+size   both

Parts
-----
pulses     synthetic. Pacing pulses with no heartbeat after them (IEC 60601-2-27
           201.12.1.101.13: 2 to 700 mV, 0.1 to 2 ms), 70 a minute, through the
           chip's 0.5-40 Hz band (2nd order assumed) and 250 Hz: which are counted as
           beats. Then whole windows of ventricular standstill (P waves 0.20 to
           0.30 mV only): asystole or a rate. Patient QRS 1.0 and 0.4 mV.
ptbxl      the pacemaker test's 271 paced and 271 unpaced 10 s records (folds 1
           to 9): bar P1, and unpaced records right. The template is made on the
           same 10 s (all there is).
holter     NSRDB (train and val, 24 h each) and the first record (patch-on) of a
           seeded draw of Icentia11k patients (train and val), through
           eval_rules_holter.evaluate_record: heart rate within EC13, alerts
           caught and false alerts. The template on the first 30 min, as the app.
challenge  PhysioNet/CinC 2015 (eval_rules_challenge2015): true and false
           asystole, extreme bradycardia and extreme tachycardia alarms raised.
           The template on the 250 s before the 50 s the engine is run on.

Reads only; writes checkpoints/patient_size/patient_size_eval.json. Never the
test split.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import contextmanager
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from munji_ai import config as C  # noqa: E402

FS = C.TARGET_FS
OUT = Path("checkpoints/patient_size")
VERSIONS = {"now": (False, False), "T": (True, False), "size": (False, True), "T+size": (True, True)}
PULSE_MV = (2, 5, 10, 20, 50, 100, 200, 700)
PULSE_MS = (0.1, 0.5, 1.0, 2.0)
PATIENT_MV = (1.0, 0.4)
P_WAVE_MV = (0.20, 0.25, 0.30)
UNANNOTATED_SEC = 15.0                      # eval_rules_holter's default
HR_MARGIN, FALSE_MARGIN = 0.005, 0.1        # bars: 0.5 percentage points; 0.1 false alerts per 24 h
CHALLENGE_DIR = Path("data/challenge2015/training")


@contextmanager
def t_wave(on: bool):
    from munji_ai.rules import qrs_detect as Q

    old = Q.T_WAVE_CHECK
    Q.T_WAVE_CHECK = bool(on)
    try:
        yield
    finally:
        Q.T_WAVE_CHECK = old


def counted(rep) -> bool:
    """The engine reports a heartbeat: 2 or more beats and no asystole."""
    return rep.n_beats >= 2 and "asystole" not in rep.kinds()


# ------------------------------------------------------------------ part: pulses
def pulse_window(amp_mv: float, width_ms: float, sec: float = C.RULES_WINDOW_SEC, bpm: float = 70.0,
                 noise_mv: float = 0.02, seed: int = 0) -> np.ndarray:
    """Pacing pulses only, as the rate engine would get them (model path, mV)."""
    from scipy.signal import butter, sosfilt

    from munji_ai.data import preprocess as pp

    hi = 10000                               # 0.1 ms steps
    x = np.zeros(int(sec * hi))
    w = max(1, int(round(width_ms / 1000.0 * hi)))
    for t in np.arange(0.5, sec - 0.5, 60.0 / bpm):
        k = int(t * hi)
        x[k:k + w] += amp_mv
    y = sosfilt(butter(2, [0.5, 40.0], btype="band", fs=hi, output="sos"), x)[::hi // FS]
    y = y + np.random.default_rng(seed).normal(0, noise_mv, len(y))
    return pp.model_path(y, FS)


def p_waves_only(p_mv: float, sec: float = C.RULES_WINDOW_SEC, bpm: float = 60.0, noise_mv: float = 0.02,
                 seed: int = 5) -> np.ndarray:
    """Ventricular standstill: P waves only (40 ms wide), as tests/test_rules.py builds them."""
    from munji_ai.data.preprocess import bandpass

    n = int(sec * FS)
    k = np.arange(n)
    x = np.zeros(n)
    t = 0.4
    while t < sec - 0.4:
        x += p_mv * np.exp(-0.5 * ((k - int(round(t * FS)) + 0.16 * FS) / (0.02 * FS)) ** 2)
        t += 60.0 / bpm
    return bandpass(x + np.random.default_rng(seed).normal(0, noise_mv, n), C.MODEL_BAND)


def part_pulses() -> dict:
    from munji_ai.rules import rate_engine as R

    res = {"pulses": {}, "standstill": {}}
    for v, (t_on, size) in VERSIONS.items():
        with t_wave(t_on):
            for pm in PATIENT_MV:
                ref = pm if size else None
                res["pulses"][f"{v}|{pm}"] = [[a, w] for a in PULSE_MV for w in PULSE_MS
                                              if counted(R.analyse(pulse_window(a, w), FS, ref))]
                res["standstill"][f"{v}|{pm}"] = [p for p in P_WAVE_MV
                                                  if counted(R.analyse(p_waves_only(p), FS, ref))]
    return res


# ------------------------------------------------------------------ part: PTB-XL
def part_ptbxl(raw: Path, seed: int = 0) -> dict:
    import pacemaker_test as PT

    from munji_ai.data import preprocess as pp
    from munji_ai.data import template_pairs as TP
    from munji_ai.data.wide_templates import _read_v5, template_of
    from munji_ai.rules import rate_engine as R

    paced, unpaced = PT.ptbxl_rows(raw, seed)
    rows = {"paced": [], "unpaced": []}
    for g, group in (("paced", paced), ("unpaced", unpaced)):
        for row in group:
            try:
                x, fs = _read_v5(row["path"])
            except Exception as e:                              # one bad file must not stop the run
                rows[g].append({"ecg_id": row["ecg_id"], "error": str(e)})
                continue
            y = pp.model_path(np.asarray(x, float), fs)
            out = {"ecg_id": row["ecg_id"], "ref_bpm": row["ref_bpm"]}
            sizes = {}
            for v, (t_on, size) in VERSIONS.items():
                with t_wave(t_on):
                    ref = None
                    if size:
                        if t_on not in sizes:
                            sizes[t_on] = TP.patient_qrs_mv(template_of(x, fs)[0], FS)
                        ref = sizes[t_on]
                    rep = R.analyse(y, FS, ref)
                out[v] = {"bpm": float(rep.bpm), "ok": PT.ec13_ok(rep.bpm, row["ref_bpm"])}
            out["size_mv"] = sizes.get(True)
            rows[g].append(out)
    return rows


def ptbxl_summary(rows: dict) -> dict:
    import pacemaker_test as PT

    good = {g: [r for r in v if "error" not in r and np.isfinite(r["ref_bpm"])] for g, v in rows.items()}
    out = {}
    for v in VERSIONS:
        b = PT.p1_binary(np.array([r[v]["ok"] for r in good["paced"]], bool),
                         np.array([r[v]["ok"] for r in good["unpaced"]], bool))
        out[v] = {"p1": b, "paced_right": int(sum(r[v]["ok"] for r in good["paced"])),
                  "unpaced_right": int(sum(r[v]["ok"] for r in good["unpaced"])),
                  "n_paced": len(good["paced"]), "n_unpaced": len(good["unpaced"])}
    out["paced_with_size"] = int(sum(r.get("size_mv") is not None for r in good["paced"]))
    out["errors"] = {g: sum("error" in r for r in v) for g, v in rows.items()}
    return out


# ------------------------------------------------------------------ part: Holter
def new_acc() -> dict:
    from munji_ai.decision.decision_layer import RATE_FAMILIES

    acc = defaultdict(int)
    for fam in RATE_FAMILIES:
        acc[f"win_{fam}"] = defaultdict(int)
        acc[f"spacing_{fam}"] = []
    acc["gaps"], acc["dropout_len"], acc["alert_diag"] = [], [], []
    return acc


def plain(acc: dict) -> dict:
    """Counts only (no diagnostics), as plain dicts, to send back from a worker."""
    out = {}
    for k, v in acc.items():
        if k in ("gaps", "alert_diag", "dropout_len") or k.startswith("spacing_"):
            continue
        out[k] = {str(kk): vv for kk, vv in v.items()} if isinstance(v, dict) else v
    return out


def merge(dst: dict, src: dict) -> None:
    for k, v in src.items():
        if isinstance(v, dict):
            d = dst.setdefault(k, {})
            for kk, vv in v.items():
                d[kk] = d.get(kk, 0) + vv
        else:
            dst[k] = dst.get(k, 0) + v


def holter_job(args: tuple) -> tuple:
    ds, name, raw = args
    from munji_ai.data import template_pairs as TP
    from munji_ai.data.loader import load_record
    from munji_ai.eval import eval_rules_holter as H

    try:
        rec = load_record(ds, name, raw, with_annotations=False)
        sig = np.asarray(rec.signal, float)
        beats = H.annotated_beats(ds, name, raw, len(sig))
        if beats.size < 2:
            return ds, name, None, "no beat annotations"
        missing = H.missing_mask(ds, name, raw, len(sig)) | H.outside_annotation(beats, len(sig))
        drop, _ = H.dropout_gaps(beats, missing)
        skip = missing | drop | H.unannotated_mask(beats, len(sig), UNANNOTATED_SEC)
        accs, sizes = {}, {}
        for v, (t_on, size) in VERSIONS.items():
            with t_wave(t_on):
                ref = None
                if size:
                    if t_on not in sizes:
                        _, wide = TP.templates_from_signal(sig, FS, (), TP.TEMPLATE_SEARCH_SEC)
                        sizes[t_on] = TP.patient_qrs_mv(wide, FS)
                    ref = sizes[t_on]
                acc = new_acc()
                H.evaluate_record(sig, beats, skip, acc, name, None, ref_amp_mv=ref)
                accs[v] = plain(acc)
        return ds, name, {"acc": accs, "size_mv": sizes.get(True)}, ""
    except Exception as e:                                      # report, do not stop the run
        return ds, name, None, f"{type(e).__name__}: {e}"


def holter_records(raw: Path, n_nsrdb: int, n_icentia: int, seed: int, splits_file: Path | None) -> list:
    from munji_ai.data import splits as S

    manifest = S.load(splits_file)
    jobs = []
    names = sorted({n for sp in ("train", "val") for n in S.records_in(manifest, sp, "nsrdb")})
    jobs += [("nsrdb", n, raw) for n in (names[:n_nsrdb] if n_nsrdb >= 0 else names)]
    first = sorted({n for sp in ("train", "val") for n in S.records_in(manifest, sp, "icentia11k")
                    if n.endswith("_s00")})
    if first and n_icentia:
        pick = np.random.default_rng(seed).choice(len(first), size=min(n_icentia, len(first)), replace=False)
        jobs += [("icentia11k", first[i], raw) for i in sorted(pick)]
    return jobs


def holter_summary(acc: dict) -> dict:
    from munji_ai.decision.decision_layer import RATE_FAMILIES

    used_h = acc.get("windows_used", 0) * C.RULES_STRIDE_SEC / 3600.0
    fam = {f: {k: acc.get(f"{k}_{f}", 0) for k in ("ref", "caught", "eng", "false")} for f in RATE_FAMILIES}
    false = sum(v["false"] for v in fam.values())
    return {"hours": used_h, "hr": acc["hr_ok"] / acc["hr_n"] if acc.get("hr_n") else float("nan"),
            "ref": sum(v["ref"] for v in fam.values()), "caught": sum(v["caught"] for v in fam.values()),
            "false": false, "false_24h": false * 24.0 / used_h if used_h else float("nan"), "by_family": fam}


def part_holter(jobs: list, workers: int, log=print) -> dict:
    acc = defaultdict(lambda: {v: {} for v in VERSIONS})
    per, notes, t0 = {}, [], time.time()
    if workers <= 1:
        results = map(holter_job, jobs)
    else:
        import multiprocessing

        import patient_size_eval as M                      # by module name, so spawned workers can find it

        ex = ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"))
        results = (f.result() for f in as_completed([ex.submit(M.holter_job, j) for j in jobs]))
    for i, (ds, name, res, note) in enumerate(results):
        if res is None:
            notes.append(f"{ds}/{name}: {note}")
        else:
            for v in VERSIONS:
                merge(acc[ds][v], res["acc"][v])
            per[f"{ds}/{name}"] = {"size_mv": res["size_mv"],
                                   **{v: holter_summary(res["acc"][v]) for v in VERSIONS}}
        log(f"  holter {i + 1}/{len(jobs)}  {ds}/{name}  {time.time() - t0:.0f} s"
            + (f"  ({note})" if note else ""))
    if workers > 1:
        ex.shutdown()
    return {"datasets": {ds: {v: holter_summary(a[v]) for v in VERSIONS} for ds, a in acc.items()},
            "records": per, "notes": notes}


# ------------------------------------------------------------------ part: CinC 2015
def part_challenge(data_dir: Path) -> dict:
    from munji_ai.eval import eval_rules_challenge2015 as CH

    out = {}
    for v, (t_on, size) in VERSIONS.items():
        with t_wave(t_on):
            s = CH.evaluate(data_dir, None, patient_size=size)["summary"]
        out[v] = {k: {x: s[k][x] for x in ("true_alarms", "raised_on_true", "false_alarms", "raised_on_false")}
                  for k in s}
    return out


# ------------------------------------------------------------------ the bars
def no_harm(res: dict, new: str, base: str) -> tuple:
    """(passed or None when nothing was run, lines): the no-harm bar of 'new' against 'base'."""
    lines, verdicts = [], []
    for ds, by_v in res.get("holter", {}).get("datasets", {}).items():
        a, b = by_v[base], by_v[new]
        hr_ok = not (b["hr"] < a["hr"] - HR_MARGIN)
        caught_ok = b["caught"] >= a["caught"]
        false_ok = not (b["false_24h"] > a["false_24h"] + FALSE_MARGIN)
        verdicts += [hr_ok, caught_ok, false_ok]
        lines.append(f"    {ds}: rate within EC13 {a['hr']:.4f} -> {b['hr']:.4f} {'ok' if hr_ok else 'WORSE'}; "
                     f"alerts caught {a['caught']}/{a['ref']} -> {b['caught']}/{b['ref']} "
                     f"{'ok' if caught_ok else 'LOST'}; false per 24 h {a['false_24h']:.2f} -> {b['false_24h']:.2f} "
                     f"{'ok' if false_ok else 'WORSE'}")
    ch = res.get("challenge")
    if ch:
        for k in ch[base]:
            a, b = ch[base][k], ch[new][k]
            t_ok, f_ok = b["raised_on_true"] >= a["raised_on_true"], b["raised_on_false"] <= a["raised_on_false"]
            verdicts += [t_ok, f_ok]
            lines.append(f"    CinC 2015 {k}: true raised {a['raised_on_true']}/{a['true_alarms']} -> "
                         f"{b['raised_on_true']} {'ok' if t_ok else 'FEWER'}; false raised "
                         f"{a['raised_on_false']}/{a['false_alarms']} -> {b['raised_on_false']} "
                         f"{'ok' if f_ok else 'MORE'}")
    pt = res.get("ptbxl_summary")
    if pt:
        ok = pt[new]["unpaced_right"] >= pt[base]["unpaced_right"]
        verdicts.append(ok)
        lines.append(f"    PTB-XL unpaced right {pt[base]['unpaced_right']} -> {pt[new]['unpaced_right']} of "
                     f"{pt[new]['n_unpaced']} {'ok' if ok else 'FEWER'}")
    pu = res.get("pulses")
    if pu:
        added = []
        for pm in PATIENT_MV:
            more = [p for p in pu["pulses"][f"{new}|{pm}"] if p not in pu["pulses"][f"{base}|{pm}"]]
            added += [f"{a} mV {w} ms (patient {pm} mV)" for a, w in more]
        verdicts.append(not added)
        lines.append("    pulses counted that the baseline does not count: " + (", ".join(added) or "none"))
    return (all(verdicts) if verdicts else None), lines


def judge(res: dict) -> tuple:
    lines, decision = [], {}
    ok_t, ln = no_harm(res, "T", "now")
    lines += ["Bar T, the T-wave check ('T' against 'now'), no harm:"] + ln
    lines.append(f"  -> {'PASS: stays on' if ok_t else 'FAIL: back off, and the docs say so' if ok_t is False else 'not judged'}")
    keep_t = ok_t is not False
    decision["t_wave_check"] = keep_t
    new, base = ("T+size", "T") if keep_t else ("size", "now")
    ok_s, ln = no_harm(res, new, base)
    pu = res.get("pulses")
    if pu:
        still = {pm: pu["standstill"][f"{new}|{pm}"] for pm in PATIENT_MV}
        stand_ok = not still[1.0]
        ok_s = (ok_s is not False) and stand_ok
        ln.append(f"    standstill, patient 1.0 mV: P waves counted at {still[1.0] or 'none'} mV "
                  f"{'ok' if stand_ok else 'NOT ASYSTOLE'}; patient 0.4 mV (reported): {still[0.4] or 'none'}")
    lines += [f"Bar S, the patient's size ('{new}' against '{base}'), no harm and standstill read as asystole:"] + ln
    lines.append(f"  -> {'PASS: adopted' if ok_s else 'FAIL: not adopted' if ok_s is False else 'not judged'}")
    decision["patient_size"] = bool(ok_s)
    chosen = ("T+size" if keep_t else "size") if ok_s else ("T" if keep_t else "now")
    decision["version"] = chosen
    pt = res.get("ptbxl_summary")
    if pt:
        lines.append(f"Bar P1, paced heart rate, on '{chosen}' (each version: paced right / unpaced right):")
        for v in VERSIONS:
            b = pt[v]["p1"]
            lines.append(f"    {v:<7} paced {b['test']:.1%} (n {b['n']}, SE {b['se']:.1%}), unpaced {b['ctrl']:.1%}"
                         f"{'  <- kept' if v == chosen else ''}{'  PASS' if b['passed'] else '  FAIL'}")
        decision["p1"] = bool(pt[chosen]["p1"]["passed"])
        lines.append(f"  -> {'PASS' if decision['p1'] else 'FAIL'} (paced records with a template, so a size: "
                     f"{pt['paced_with_size']} of {pt[chosen]['n_paced']})")
    if pu:
        lines.append("Pulses counted as beats, no heartbeat after them (reported):")
        for pm in PATIENT_MV:
            for v in VERSIONS:
                got = pu["pulses"][f"{v}|{pm}"]
                lines.append(f"    patient {pm} mV, {v:<7}: {len(got)} of {len(PULSE_MV) * len(PULSE_MS)} settings"
                             + (f", smallest {min(got)[0]} mV" if got else ""))
    return lines, decision


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--parts", nargs="+", default=["pulses", "ptbxl", "challenge", "holter"],
                    choices=("pulses", "ptbxl", "challenge", "holter"))
    ap.add_argument("--raw", type=Path, default=C.RAW_DIR)
    ap.add_argument("--challenge-dir", type=Path, default=CHALLENGE_DIR)
    ap.add_argument("--splits-file", type=Path, default=None)
    ap.add_argument("--nsrdb", type=int, default=-1, help="NSRDB records (-1: all train and val)")
    ap.add_argument("--icentia", type=int, default=20, help="Icentia11k patients (their first record)")
    ap.add_argument("--workers", type=int, default=max(1, min(4, (os.cpu_count() or 2) - 1)))
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)

    res, t0 = {}, time.time()
    if "pulses" in a.parts:
        res["pulses"] = part_pulses()
        print(f"  pulses: {time.time() - t0:.0f} s", flush=True)
    if "ptbxl" in a.parts:
        if (a.raw / "ptbxl" / "ptbxl_database.csv").exists():
            rows = part_ptbxl(a.raw, a.seed)
            res["ptbxl_summary"] = ptbxl_summary(rows)
            res["ptbxl_rows"] = rows
            print(f"  ptbxl: {time.time() - t0:.0f} s", flush=True)
        else:
            print("  ptbxl: no data/raw/ptbxl, skipped")
    if "challenge" in a.parts:
        if a.challenge_dir.exists():
            res["challenge"] = part_challenge(a.challenge_dir)
            print(f"  challenge: {time.time() - t0:.0f} s", flush=True)
        else:
            print(f"  challenge: no {a.challenge_dir}, skipped (--challenge-dir)")
    if "holter" in a.parts:
        jobs = holter_records(a.raw, a.nsrdb, a.icentia, a.seed, a.splits_file)
        print(f"  holter: {Counter(j[0] for j in jobs)} records, {a.workers} workers", flush=True)
        res["holter"] = part_holter(jobs, a.workers, log=lambda s: print(s, flush=True))

    lines, decision = judge(res)
    print("\nPATIENT SIZE AND T-WAVE CHECK (bars: docs/patient_qrs_size.md)\n" + "\n".join(lines))
    notes = res.get("holter", {}).get("notes", [])
    if notes:
        print("  records not run: " + "; ".join(notes))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "patient_size_eval.json").write_text(json.dumps({"lines": lines, "decision": decision, **res},
                                                           indent=1, default=float))
    print(f"\n{time.time() - t0:.0f} s; results in {OUT / 'patient_size_eval.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
