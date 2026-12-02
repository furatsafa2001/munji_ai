"""Run 3 of the patient's QRS size: size05 on 60 new patients, judged on the real labelled alerts only.

    caffeinate -i python experiments/size05_real_eval.py

Why a third run. In run 2 (rate_gate_eval.py) size05 cut false rate alerts by a quarter but failed bar S5 on
"no labelled alert lost": 7 lost, all in 2 patients. rate_alert_why.py then showed that about 90% of Icentia11k's
labelled alerts are not events (beats nobody labelled, or noise), and the pictures of the lost ones show noise
or a stretch with no visible beat. Run 2's verdict stands. This run tests the same change on patients no run
has used, counting only labelled alerts that are real.

The change, unchanged: the patch-on QRS size goes to the rate engine only when it is 0.5 mV or more
(rate_gate_eval.ref_of, "size05"); under it the engine runs as now.

Data, never the test split: NSRDB train and val (again: all its records are 1 mV or more), and the first
record of 60 Icentia11k train or val patients drawn with seed 2, leaving out run 1's 20 and run 2's 60. As in
the app with the patch on: the quality gate as deployed (the mean of the blocks) and leads on, so pause and
asystole go by the electrodes.

A labelled alert is real (set before running), from the signal in its 40 s window:
    absence   rate_alert_why sorts it "quiet" (the labelled gap is under the 0.5 mV quiet line), and the
              labelled beats that bound the gap measure at least half the patient's patch-on QRS (beats
              visible on both sides: not a stretch where the signal itself was lost)
    brady,    rate_alert_why sorts it "labelled" (no unlabelled beats of half the patient's QRS or more), and
    tachy     the labelled beats in the window measure, at the median, at least half the patient's QRS

Bar S5b, size05 against now (fixed before running):
    on NSRDB and on the 60 new Icentia11k patients, each:
      - heart rate within EC13 not lower by more than 0.5 percentage points;
      - no real labelled alert lost (real alerts caught not fewer);
      - false alerts per 24 h not higher by more than 0.1;
    synthetic, as bar S5: standstill P waves read asystole (patient 1 mV); no pacing pulse counted that now
    does not count;
    gain: on the 60 new Icentia11k patients, fewer false alerts per 24 h than now.
    Pass: adopted (the app passes the patch-on size from 0.5 mV). Fail: not adopted.

Reads only; writes checkpoints/rate_gate/size05_real_eval.json.
"""

from __future__ import annotations

import argparse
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

import patient_size_eval as PS  # noqa: E402
import rate_alert_why as W  # noqa: E402
import rate_gate_eval as RG  # noqa: E402

from munji_ai import config as C  # noqa: E402

FS = C.TARGET_FS
OUT = RG.OUT
VERSIONS = ("now", "size05")
NEW_N, NEW_SEED = 60, 2
RUN2_JSON = RG.OUT / "rate_gate_eval.json"


# ------------------------------------------------------------------ which records
def used_before(first: list) -> set:
    """Run 1's and run 2's Icentia11k records."""
    old = RG.run1_draw(first) | RG.run1_from_json(RG.RUN1_JSON)
    try:
        old |= set(json.loads(RUN2_JSON.read_text()).get("fresh", []))
    except (OSError, ValueError):
        pass
    return old


def records(n_nsrdb: int, n_new: int, seed: int, splits_file) -> tuple:
    from munji_ai.data import splits as S

    manifest = S.load(splits_file)
    nsrdb = sorted({n for sp in ("train", "val") for n in S.records_in(manifest, sp, "nsrdb")})
    nsrdb = nsrdb[:n_nsrdb] if n_nsrdb >= 0 else nsrdb
    first = sorted({n for sp in ("train", "val") for n in S.records_in(manifest, sp, "icentia11k")
                    if n.endswith("_s00")})
    old = used_before(first) & set(first)
    return nsrdb, RG.fresh_names(first, old, n_new, seed), len(old)


# ------------------------------------------------------------------ real or not
def is_real(family: str, x: np.ndarray, ann: np.ndarray, size) -> tuple:
    """(real, why) for a labelled alert whose 40 s window is x, with labels ann (positions in x)."""
    from munji_ai.rules.rate_engine import qrs_amplitudes_mv

    half = 0.5 * size if size is not None and np.isfinite(size) else 0.0
    ann = np.sort(np.asarray(ann, np.int64))
    g = W.reference_gap(x, ann, size)
    cls = W.sort_reference(family, g)
    if family == "absence":
        if cls != "quiet":
            return False, cls
        bound = [p for p in g["gap"] if np.isin(p, ann)]
        amp = qrs_amplitudes_mv(x, np.asarray(bound, np.int64), FS) if bound else []
        if len(amp) and float(np.min(amp)) >= half:
            return True, "quiet"
        return False, "quiet, beats not visible"
    if cls != "labelled":
        return False, cls
    amp = qrs_amplitudes_mv(x, ann, FS) if ann.size else []
    if len(amp) and float(np.median(amp)) >= half:
        return True, "labelled"
    return False, "labelled, beats not visible"


# ------------------------------------------------------------------ one record
def run(sig, beats, skip, p5, ref_amp) -> dict:
    """Engine alerts (gate as deployed, leads on) and labelled alerts, window by window, with the EC13 count."""
    from munji_ai.decision.decision_layer import DecisionLayer
    from munji_ai.eval.eval_rules_holter import FAMILY_OF, reference_report
    from munji_ai.rules.rate_engine import RateReport, analyse

    import gate_rule_eval as G

    win, step = int(C.RULES_WINDOW_SEC * FS), int(C.RULES_STRIDE_SEC * FS)
    cum = np.concatenate([[0], np.cumsum(skip)])
    dl_e, dl_r = DecisionLayer(), DecisionLayer()
    eng, ref, used, hr_ok, hr_n = [], [], 0, 0, 0
    for s in range(0, len(sig) - win + 1, step):
        t = (s + win) / FS
        if cum[s + win] - cum[s]:
            for dl in (dl_e, dl_r):
                dl.on_rate(t, RateReport(), usable=True, lead_off=False, complete=False)
            continue
        used += 1
        ok = G.usable(p5, s, win)["mean"] if p5 is not None else True
        e, r = analyse(sig[s:s + win], FS, ref_amp), reference_report(beats, s, s + win)
        if np.isfinite(e.bpm) and np.isfinite(r.bpm):
            hr_n += 1
            hr_ok += int(abs(e.bpm - r.bpm) <= max(0.10 * r.bpm, 5.0))
        eng += [(t, FAMILY_OF[a.kind]) for a in dl_e.on_rate(t, e, usable=ok, lead_off=False) if a.severity != "info"]
        ref += [(t, FAMILY_OF[a.kind]) for a in dl_r.on_rate(t, r, usable=True, lead_off=False) if a.severity != "info"]
    return {"eng": eng, "ref": ref, "used": used, "hr_ok": hr_ok, "hr_n": hr_n}


def record_job(args: tuple) -> tuple:
    ds, name, raw, gate_ckpt = args
    from munji_ai.data import template_pairs as TP

    try:
        sig, beats, skip = W.load(name, raw, ds)
        _, wide = TP.templates_from_signal(sig, FS, (), TP.TEMPLATE_SEARCH_SEC)
        size = TP.patient_qrs_mv(wide, FS)
        p5 = RG.gate_blocks(gate_ckpt, sig)
        runs = {}
        for v in VERSIONS:
            ref_amp = RG.ref_of(v, size)
            runs[v] = next((runs[u] for u in runs if RG.ref_of(u, size) == ref_amp), None) or \
                run(sig, beats, skip, p5, ref_amp)
        win = int(C.RULES_WINDOW_SEC * FS)
        labelled = []
        for t, fam in runs["now"]["ref"]:
            e = int(round(t * FS))
            s = max(0, e - win)
            real, why = is_real(fam, sig[s:e], beats[(beats >= s) & (beats < e)] - s, size)
            labelled.append({"t": t, "family": fam, "real": real, "why": why})
        out = {"size_mv": size, "hours": runs["now"]["used"] * C.RULES_STRIDE_SEC / 3600.0,
               "labelled": labelled}
        for v, rr in runs.items():
            caught = [W.matched(a["t"], a["family"], [(t, f) for t, f in rr["eng"]]) for a in labelled]
            false = [f for t, f in rr["eng"] if not W.matched(t, f, rr["ref"])]
            out[v] = {"hr_ok": rr["hr_ok"], "hr_n": rr["hr_n"], "false": dict(Counter(false)),
                      "caught": int(sum(caught)), "caught_real": int(sum(c and a["real"] for c, a in zip(caught, labelled))),
                      "eng": len(rr["eng"])}
        return ds, name, out, ""
    except Exception as e:                                   # report, do not stop the run
        return ds, name, None, f"{type(e).__name__}: {e}"


# ------------------------------------------------------------------ the verdict
def pooled(per: dict, ds: str) -> dict:
    recs = [r for k, r in per.items() if k.startswith(ds + "/")]
    out = {"records": len(recs), "hours": sum(r["hours"] for r in recs),
           "labelled": sum(len(r["labelled"]) for r in recs),
           "real": sum(sum(a["real"] for a in r["labelled"]) for r in recs),
           "why": dict(Counter(a["why"] for r in recs for a in r["labelled"]))}
    for v in VERSIONS:
        hr_n = sum(r[v]["hr_n"] for r in recs)
        false = sum(sum(r[v]["false"].values()) for r in recs)
        out[v] = {"hr": sum(r[v]["hr_ok"] for r in recs) / hr_n if hr_n else float("nan"),
                  "false": false, "false_24h": false * 24.0 / out["hours"] if out["hours"] else float("nan"),
                  "caught": sum(r[v]["caught"] for r in recs), "caught_real": sum(r[v]["caught_real"] for r in recs),
                  "by_family": dict(sum((Counter(r[v]["false"]) for r in recs), Counter()))}
    return out


def judge(per: dict, syn: dict | None, full: bool) -> tuple:
    lines, verdicts, missing = [], [], []
    lines.append("Bar S5b, size05 against now (gate as deployed, leads on), real labelled alerts only:")
    for ds in ("nsrdb", "icentia11k"):
        p = pooled(per, ds)
        if not p["records"]:
            missing.append(ds)
            continue
        a, b = p["now"], p["size05"]
        hr_ok = not (b["hr"] < a["hr"] - PS.HR_MARGIN)
        real_ok = b["caught_real"] >= a["caught_real"]
        false_ok = not (b["false_24h"] > a["false_24h"] + PS.FALSE_MARGIN)
        verdicts += [hr_ok, real_ok, false_ok]
        lines.append(f"  {ds}: {p['records']} records, {p['hours']:.0f} h; labelled alerts {p['labelled']}, real "
                     f"{p['real']} ({p['why']})")
        lines.append(f"    rate within EC13 {a['hr']:.4f} -> {b['hr']:.4f} {'ok' if hr_ok else 'WORSE'}; real alerts "
                     f"caught {a['caught_real']} -> {b['caught_real']} of {p['real']} {'ok' if real_ok else 'LOST'}; "
                     f"false per 24 h {a['false_24h']:.2f} -> {b['false_24h']:.2f} {'ok' if false_ok else 'WORSE'}")
        lines.append(f"    (reported) all labelled alerts caught {a['caught']} -> {b['caught']}; false by family "
                     f"{a['by_family']} -> {b['by_family']}")
        if ds == "icentia11k":
            gain = b["false_24h"] < a["false_24h"]
            verdicts.append(gain)
            lines.append(f"    gain: false per 24 h {'lower' if gain else 'NOT LOWER'}")
    if syn:
        stand_ok = not syn["standstill"]["size05|1.0"]
        added = [p for pm in PS.PATIENT_MV for p in syn["pulses"][f"size05|{pm}"] if p not in syn["pulses"][f"now|{pm}"]]
        verdicts += [stand_ok, not added]
        lines.append(f"  synthetic: standstill read as asystole {'ok' if stand_ok else 'NO'}; pulses newly counted: "
                     f"{added or 'none'}")
    else:
        missing.append("synthetic")
    lost = sorted({k for k, r in per.items() if r["size05"]["caught_real"] < r["now"]["caught_real"]})
    if lost:
        lines.append("  records where size05 lost a real alert: " + ", ".join(lost))
    if not full or missing:
        lines.append("  -> not judged (" + ("a quick look" if not full else "missing: " + ", ".join(missing)) + ")")
        return lines, None
    passed = bool(all(verdicts))
    lines.append(f"  -> {'PASS: adopted' if passed else 'FAIL: not adopted'}")
    return lines, passed


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", type=Path, default=C.RAW_DIR)
    ap.add_argument("--splits-file", type=Path, default=None)
    ap.add_argument("--gate-ckpt", type=Path, default=Path("checkpoints/quality_gate.pt"))
    ap.add_argument("--nsrdb", type=int, default=-1)
    ap.add_argument("--icentia", type=int, default=NEW_N)
    ap.add_argument("--seed", type=int, default=NEW_SEED)
    ap.add_argument("--workers", type=int, default=max(1, min(4, (os.cpu_count() or 2) - 1)))
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args(argv)

    if not a.gate_ckpt.exists():
        print(f"no quality gate at {a.gate_ckpt} (--gate-ckpt)")
        return 1
    if not RUN2_JSON.exists():
        print(f"no {RUN2_JSON}: run 2's patients must be left out (run experiments/rate_gate_eval.py first)")
        return 1
    if a.workers > 1:
        os.environ.setdefault("OMP_NUM_THREADS", "1")
    full = a.nsrdb == -1 and a.icentia >= NEW_N and a.seed == NEW_SEED
    t0 = time.time()
    syn = RG.part_synthetic()
    nsrdb, new, n_old = records(a.nsrdb, a.icentia, a.seed, a.splits_file)
    print(f"  NSRDB {len(nsrdb)} records; Icentia11k {len(new)} new patients (runs 1 and 2: {n_old} left out); "
          f"{a.workers} workers", flush=True)
    jobs = [("nsrdb", n, a.raw, a.gate_ckpt) for n in nsrdb] + [("icentia11k", n, a.raw, a.gate_ckpt) for n in new]
    per, notes = {}, []
    if a.workers <= 1:
        results = map(record_job, jobs)
    else:
        import multiprocessing

        import size05_real_eval as M                         # by module name, so spawned workers find it

        ex = ProcessPoolExecutor(max_workers=a.workers, mp_context=multiprocessing.get_context("spawn"))
        results = (f.result() for f in as_completed([ex.submit(M.record_job, j) for j in jobs]))
    for i, (ds, name, r, note) in enumerate(results):
        if r is None:
            notes.append(f"{ds}/{name}: {note}")
        else:
            per[f"{ds}/{name}"] = r
        print(f"  {i + 1}/{len(jobs)}  {ds}/{name}  {time.time() - t0:.0f} s" + (f"  ({note})" if note else ""),
              flush=True)
    if a.workers > 1:
        ex.shutdown()
    lines, passed = judge(per, syn, full)
    print("\nRUN 3: SIZE05 ON NEW PATIENTS, REAL ALERTS ONLY\n" + "\n".join(lines))
    if notes:
        print("  records not run: " + "; ".join(notes))
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "size05_real_eval.json").write_text(json.dumps(
        {"lines": lines, "passed": passed, "new": new, "records": per, "synthetic": syn}, indent=1, default=float))
    print(f"\n{time.time() - t0:.0f} s; results in {a.out / 'size05_real_eval.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
