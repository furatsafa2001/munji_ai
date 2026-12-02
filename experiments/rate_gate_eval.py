"""The rate alerts behind the real quality gate, and the patient's QRS size from 0.5 mV, on fresh patients.

    caffeinate -i python experiments/rate_gate_eval.py                 # everything
    python experiments/rate_gate_eval.py --nsrdb 2 --icentia 3        # a quick look (not judged)

The why, the data and the bars (fixed before the first run): docs/patient_qrs_size.md, "Run 2".

Versions of the rate engine (the T-wave check off in all, as in the app):
    now      as deployed: no patient size
    size     the patient's QRS size from the patch-on template, always (run 1's "size"; reported only)
    size05   the same, only when that size is 0.5 mV or more (EC13's must-count range); under it, as now

Each version runs twice: without the quality gate (as run 1) and behind it, as in the app: a 40 s window
counts when the mean P(usable) of its 5 s blocks reaches GATE_MIN_P["rhythm"]; lead status unknown, so the
absence findings follow the gate too (eval_rules_holter.evaluate_record).

Data, never the test split:
    nsrdb      the train and val records, 24 h each (as run 1)
    icentia    the first record (patch-on) of a seeded draw of Icentia11k train and val patients, leaving
               out run 1's 20 patients
    synthetic  pacing pulses and standstill P waves (as patient_size_eval's pulses part), for size05

Reads only; writes checkpoints/rate_gate/rate_gate_eval.json.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import patient_size_eval as PS  # noqa: E402

from munji_ai import config as C  # noqa: E402

FS = C.TARGET_FS
OUT = Path("checkpoints/rate_gate")
VERSIONS = ("now", "size", "size05")
GATES = ("off", "on")
SIZE_FROM_MV = C.QRS_MUST_COUNT_MV          # EC13: a QRS of 0.5 to 5 mV must be counted
RUN1_JSON = Path("checkpoints/patient_size/patient_size_eval.json")
RUN1_SEED, RUN1_N = 0, 20                   # run 1's draw: patient_size_eval --seed 0 --icentia 20
FRESH_N, FRESH_SEED = 60, 1                 # this run's draw (docs/patient_qrs_size.md, run 2)
GROUPS = ((0.0, 0.5), (0.5, 1.0), (1.0, float("inf")))   # patch-on QRS size, mV (docs/small_qrs.md)


def ref_of(version: str, size_mv) -> float | None:
    """The patient size each version passes to the rate engine."""
    if version not in VERSIONS:
        raise ValueError(version)
    if version == "now" or size_mv is None or not np.isfinite(size_mv):
        return None
    if version == "size05" and size_mv < SIZE_FROM_MV:
        return None
    return float(size_mv)


# ------------------------------------------------------------------ which records
def run1_draw(first: list) -> set:
    """Run 1's Icentia11k records, by its own draw (patient_size_eval.holter_records)."""
    if not first:
        return set()
    pick = np.random.default_rng(RUN1_SEED).choice(len(first), size=min(RUN1_N, len(first)), replace=False)
    return {first[i] for i in pick}


def run1_from_json(path: Path) -> set:
    """Run 1's Icentia11k records, from its results file (when on this machine)."""
    try:
        rec = json.loads(Path(path).read_text()).get("holter", {}).get("records", {})
    except (OSError, ValueError):
        return set()
    return {k.split("/", 1)[1] for k in rec if k.startswith("icentia11k/")}


def fresh_names(first: list, exclude: set, n: int, seed: int) -> list:
    """A seeded draw of n records from first, none of them in exclude, in sorted order."""
    pool = [r for r in first if r not in exclude]
    if not pool or n <= 0:
        return []
    pick = np.random.default_rng(seed).choice(len(pool), size=min(n, len(pool)), replace=False)
    return [pool[i] for i in sorted(pick)]


def records(n_nsrdb: int, n_icentia: int, seed: int, splits_file: Path | None) -> tuple:
    """(nsrdb names, fresh icentia names, how many run-1 records were left out)."""
    from munji_ai.data import splits as S

    manifest = S.load(splits_file)
    nsrdb = sorted({n for sp in ("train", "val") for n in S.records_in(manifest, sp, "nsrdb")})
    nsrdb = nsrdb[:n_nsrdb] if n_nsrdb >= 0 else nsrdb
    first = sorted({n for sp in ("train", "val") for n in S.records_in(manifest, sp, "icentia11k")
                    if n.endswith("_s00")})
    old = (run1_draw(first) | run1_from_json(RUN1_JSON)) & set(first)
    return nsrdb, fresh_names(first, old, n_icentia, seed), len(old)


# ------------------------------------------------------------------ one record
_GATE: dict = {}


def gate_blocks(ckpt, sig: np.ndarray):
    """P(usable) of every 5 s block (eval_rules_holter.Gate), or None without a gate."""
    if ckpt is None:
        return None
    from munji_ai.eval.eval_rules_holter import Gate

    key = str(ckpt)
    if key not in _GATE:
        _GATE[key] = Gate(Path(ckpt))
    return _GATE[key].blocks(sig)


def record_job(args: tuple) -> tuple:
    """Every version, without and with the gate, on one record. Runs each
    distinct size once: size and size05 match at 0.5 mV or more, now and
    size05 under it."""
    ds, name, raw, gate_ckpt = args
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
        skip = missing | drop | H.unannotated_mask(beats, len(sig), PS.UNANNOTATED_SEC)
        _, wide = TP.templates_from_signal(sig, FS, (), TP.TEMPLATE_SEARCH_SEC)
        size = TP.patient_qrs_mv(wide, FS)
        p_block = gate_blocks(gate_ckpt, sig)
        done, accs = {}, {}
        for g in GATES:
            if g == "on" and p_block is None:
                continue
            for v in VERSIONS:
                ref = ref_of(v, size)
                if (g, ref) not in done:
                    acc = PS.new_acc()
                    H.evaluate_record(sig, beats, skip, acc, name, p_block if g == "on" else None,
                                      ref_amp_mv=ref)
                    done[(g, ref)] = PS.plain(acc)
                accs[f"{v}|{g}"] = done[(g, ref)]
        return ds, name, {"acc": accs, "size_mv": size}, ""
    except Exception as e:                                  # report, do not stop the run
        return ds, name, None, f"{type(e).__name__}: {e}"


def summarise(acc: dict) -> dict:
    s = PS.holter_summary(acc)
    s["gate_rejected"] = acc.get("gate_rejected", 0) / max(acc.get("windows_used", 0), 1)
    return s


def run_jobs(jobs: list, workers: int, log=print) -> dict:
    acc = defaultdict(lambda: defaultdict(dict))
    per, notes, t0 = {}, [], time.time()
    if workers <= 1:
        results = map(record_job, jobs)
    else:
        import multiprocessing

        import rate_gate_eval as M                          # by module name, so spawned workers find it

        ex = ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"))
        results = (f.result() for f in as_completed([ex.submit(M.record_job, j) for j in jobs]))
    for i, (ds, name, res, note) in enumerate(results):
        if res is None:
            notes.append(f"{ds}/{name}: {note}")
        else:
            for k, a in res["acc"].items():
                PS.merge(acc[ds][k], a)
            per[f"{ds}/{name}"] = {"size_mv": res["size_mv"],
                                   **{k: summarise(a) for k, a in res["acc"].items()}}
        log(f"  {i + 1}/{len(jobs)}  {ds}/{name}  {time.time() - t0:.0f} s" + (f"  ({note})" if note else ""))
    if workers > 1:
        ex.shutdown()
    return {"datasets": {ds: {k: summarise(a) for k, a in by.items()} for ds, by in acc.items()},
            "records": per, "notes": notes}


# ------------------------------------------------------------------ synthetic
def part_synthetic() -> dict:
    """Pacing pulses and standstill P waves (patient_size_eval's pulses part), now and size05."""
    from munji_ai.rules import rate_engine as R

    res = {"pulses": {}, "standstill": {}}
    for v in ("now", "size05"):
        for pm in PS.PATIENT_MV:
            ref = ref_of(v, pm)
            res["pulses"][f"{v}|{pm}"] = [[a, w] for a in PS.PULSE_MV for w in PS.PULSE_MS
                                          if PS.counted(R.analyse(PS.pulse_window(a, w), FS, ref))]
            res["standstill"][f"{v}|{pm}"] = [p for p in PS.P_WAVE_MV
                                              if PS.counted(R.analyse(PS.p_waves_only(p), FS, ref))]
    return res


# ------------------------------------------------------------------ what it shows
def by_size(per: dict, ds: str = "icentia11k") -> list:
    """False rate alerts per hour, as deployed ('now'), by the patient's patch-on QRS size."""
    recs = [r for k, r in per.items() if k.startswith(ds + "/")]
    groups = [(f"{lo:g} to {hi:g} mV" if np.isfinite(hi) else f"{lo:g} mV or more",
               [r for r in recs if r["size_mv"] is not None and lo <= r["size_mv"] < hi]) for lo, hi in GROUPS]
    groups.append(("no template", [r for r in recs if r["size_mv"] is None]))
    rows = []
    for label, sel in groups:
        row = {"group": label, "patients": len(sel)}
        for g in GATES:
            k = f"now|{g}"
            have = [r[k] for r in sel if k in r]
            hours = sum(x["hours"] for x in have)
            false = sum(x["false"] for x in have)
            row[g] = {"hours": hours, "false": false, "per_hour": false / hours if hours else float("nan")}
        rows.append(row)
    return rows


def judge(res: dict, full: bool) -> tuple:
    """(lines, decision). Bar S5 only on the full run; the gate is a measurement."""
    lines, decision = [], {}
    dsr = res.get("holter", {}).get("datasets", {})
    lines.append("The rate alerts as deployed ('now'): without the gate -> behind it (measured, no bar)")
    for ds, by in dsr.items():
        a, b = by.get("now|off"), by.get("now|on")
        if not a:
            continue
        if not b:
            lines.append(f"    {ds}: no gate run (--gate-ckpt)")
            continue
        lines.append(f"    {ds}: {a['hours']:.0f} h; rate within EC13 {a['hr']:.4f} -> {b['hr']:.4f}; alerts caught "
                     f"{a['caught']}/{a['ref']} -> {b['caught']}/{b['ref']}; false per 24 h {a['false_24h']:.2f} -> "
                     f"{b['false_24h']:.2f}; windows the gate held back {b['gate_rejected']:.1%}")
    rows = by_size(res.get("holter", {}).get("records", {}))
    if any(r["patients"] for r in rows):
        lines.append("  Icentia11k, false rate alerts per hour by patch-on QRS size ('now'): without -> behind the gate")
        for r in rows:
            if r["patients"]:
                lines.append(f"    {r['group']:<14} {r['patients']:>3} patients, {r['off']['hours']:.1f} h: "
                             f"{r['off']['per_hour']:.2f} -> {r['on']['per_hour']:.2f}")

    lines.append("Reported: run 1's 'size' on these patients (not judged; it failed bar S in run 1)")
    for ds, by in dsr.items():
        for g in GATES:
            a, b = by.get(f"now|{g}"), by.get(f"size|{g}")
            if a and b:
                lines.append(f"    {ds}, gate {g}: alerts caught {a['caught']} -> {b['caught']}; false per 24 h "
                             f"{a['false_24h']:.2f} -> {b['false_24h']:.2f}")

    verdicts, missing = [], []
    lines.append("Bar S5, the size from 0.5 mV ('size05' against 'now'), no harm with the gate and without:")
    for ds in ("nsrdb", "icentia11k"):
        for g in GATES:
            a, b = dsr.get(ds, {}).get(f"now|{g}"), dsr.get(ds, {}).get(f"size05|{g}")
            if not a or not b:
                missing.append(f"{ds} gate {g}")
                continue
            hr_ok = not (b["hr"] < a["hr"] - PS.HR_MARGIN)
            caught_ok = b["caught"] >= a["caught"]
            false_ok = not (b["false_24h"] > a["false_24h"] + PS.FALSE_MARGIN)
            verdicts += [hr_ok, caught_ok, false_ok]
            lines.append(f"    {ds}, gate {g}: rate within EC13 {a['hr']:.4f} -> {b['hr']:.4f} "
                         f"{'ok' if hr_ok else 'WORSE'}; alerts caught {a['caught']}/{a['ref']} -> "
                         f"{b['caught']}/{b['ref']} {'ok' if caught_ok else 'LOST'}; false per 24 h "
                         f"{a['false_24h']:.2f} -> {b['false_24h']:.2f} {'ok' if false_ok else 'WORSE'}")
    syn = res.get("synthetic")
    if syn:
        stand_ok = not syn["standstill"]["size05|1.0"]
        added = [f"{a} mV {w} ms (patient {pm} mV)" for pm in PS.PATIENT_MV
                 for a, w in syn["pulses"][f"size05|{pm}"] if [a, w] not in syn["pulses"][f"now|{pm}"]]
        verdicts += [stand_ok, not added]
        lines.append(f"    standstill, patient 1.0 mV: P waves counted at "
                     f"{syn['standstill']['size05|1.0'] or 'none'} mV {'ok' if stand_ok else 'NOT ASYSTOLE'}")
        lines.append("    pulses counted that 'now' does not count: " + (", ".join(added) or "none"))
    else:
        missing.append("synthetic")
    ic = dsr.get("icentia11k", {})
    if ic.get("now|on") and ic.get("size05|on"):
        gain = ic["size05|on"]["false_24h"] < ic["now|on"]["false_24h"]
        verdicts.append(gain)
        lines.append(f"    gain, Icentia11k behind the gate: false per 24 h {ic['now|on']['false_24h']:.2f} -> "
                     f"{ic['size05|on']['false_24h']:.2f} {'lower' if gain else 'NOT LOWER'}")
    lost = [(k, r["size_mv"]) for k, r in res.get("holter", {}).get("records", {}).items()
            for g in GATES if f"size05|{g}" in r and r[f"size05|{g}"]["caught"] < r[f"now|{g}"]["caught"]]
    if lost:
        lines.append("    records where size05 lost an alert: " + ", ".join(
            f"{k} ({'-' if s is None else format(s, '.2f')} mV)" for k, s in sorted(set(lost))))
    if not full or missing:
        why = "a quick look" if not full else "missing: " + ", ".join(missing)
        lines.append(f"  -> not judged ({why})")
        decision["size05"] = None
    else:
        decision["size05"] = bool(all(verdicts))
        lines.append(f"  -> {'PASS: adopted' if decision['size05'] else 'FAIL: not adopted'}")
    return lines, decision


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", type=Path, default=C.RAW_DIR)
    ap.add_argument("--splits-file", type=Path, default=None)
    ap.add_argument("--gate-ckpt", type=Path, default=Path("checkpoints/quality_gate.pt"))
    ap.add_argument("--nsrdb", type=int, default=-1, help="NSRDB records (-1: all train and val)")
    ap.add_argument("--icentia", type=int, default=FRESH_N, help="fresh Icentia11k patients (their first record)")
    ap.add_argument("--seed", type=int, default=FRESH_SEED)
    ap.add_argument("--workers", type=int, default=max(1, min(4, (os.cpu_count() or 2) - 1)))
    a = ap.parse_args(argv)

    if not a.gate_ckpt.exists():
        print(f"no quality gate at {a.gate_ckpt} (--gate-ckpt): the run needs it")
        return 1
    if a.workers > 1:
        os.environ.setdefault("OMP_NUM_THREADS", "1")        # one thread per worker for the gate
    full = a.nsrdb == -1 and a.icentia >= FRESH_N and a.seed == FRESH_SEED
    t0 = time.time()
    res = {"synthetic": part_synthetic()}
    print(f"  synthetic: {time.time() - t0:.0f} s", flush=True)
    nsrdb, fresh, n_old = records(a.nsrdb, a.icentia, a.seed, a.splits_file)
    print(f"  NSRDB {len(nsrdb)} records; Icentia11k {len(fresh)} fresh patients (run 1's {n_old} left out); "
          f"{a.workers} workers", flush=True)
    jobs = [("nsrdb", n, a.raw, a.gate_ckpt) for n in nsrdb] + [("icentia11k", n, a.raw, a.gate_ckpt) for n in fresh]
    res["holter"] = run_jobs(jobs, a.workers, log=lambda s: print(s, flush=True))
    res["fresh"] = fresh

    lines, decision = judge(res, full)
    print("\nRATE ALERTS BEHIND THE GATE, AND THE SIZE FROM 0.5 mV (bars: docs/patient_qrs_size.md, run 2)\n"
          + "\n".join(lines))
    notes = res["holter"]["notes"]
    if notes:
        print("  records not run: " + "; ".join(notes))
    print(f"  records run: {dict(Counter(k.split('/')[0] for k in res['holter']['records']))}")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "rate_gate_eval.json").write_text(json.dumps({"lines": lines, "decision": decision, **res},
                                                        indent=1, default=float))
    print(f"\n{time.time() - t0:.0f} s; results in {OUT / 'rate_gate_eval.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
