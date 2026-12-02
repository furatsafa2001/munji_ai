"""How often the poor-signal notice (decision layer, code review I8) would reach the patient, on real Holter data.

    caffeinate -i python experiments/poor_signal_eval.py
    python experiments/poor_signal_eval.py --sel 3 --conf 0 --nsrdb 1      # a quick look

The notice's rule is fixed in the decision layer ("Poor signal": the gate rejected more than 2/3 of the rate
windows of the last 30 s, leads on; Philips ST/AR's "Cannot Analyze ECG" rule). This measures it; it chooses
nothing. Reported, not judged (no standard sets how often such a notice may come):
    notices per 24 h;
    the share of the monitored time the gate rejected (the rate, AF, WCT and SVT alerts paused);
    how long the episodes last, from the notice to the episode's end (30 s after its last rejected window).

The data (no test split): Icentia11k, run 2's and run 3's 60 patients (first record each), and NSRDB train and
val, the records the last runs used; 40 s windows every 2.5 s and the quality gate as deployed, as there. These
recordings carry no lead-off signal, so the leads are taken as on: a detached lead in them counts here as poor
signal.
All of each record's signal counts; only the samples the recording lost (NaN, or a frozen value) are left out,
as the device would have had no data there. The notice does not depend on labels. The first run (1 December)
left out, as the rate evaluations do, every stretch with no labelled beat for over 15 s: signal the notice
must see. Its numbers (0.71, 0 and 0 per 24 h) do not stand.

Reads only; writes checkpoints/poor_signal_eval/poor_signal_eval.json (--out).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import detector_compare as D  # noqa: E402
import rate_gate_eval as RG  # noqa: E402
import size05_real_eval as S5  # noqa: E402

from munji_ai import config as C  # noqa: E402

FS = C.TARGET_FS
OUT = Path("checkpoints/poor_signal_eval")
OUT_FILE = "poor_signal_eval.json"
SETS = (("sel", "icentia11k", "Icentia11k, run 2's patients"), ("conf", "icentia11k", "Icentia11k, run 3's patients"),
        ("nsrdb", "nsrdb", "NSRDB train and val"))


def notice_run(skip, p5, n: int) -> dict:
    """The decision layer's poor-signal notices over one record: windows, rejected windows, episodes."""
    from munji_ai.decision.decision_layer import DecisionLayer
    from munji_ai.rules.rate_engine import RateReport

    import gate_rule_eval as G

    win, step = int(C.RULES_WINDOW_SEC * FS), int(C.RULES_STRIDE_SEC * FS)
    cum = np.concatenate([[0], np.cumsum(skip)])
    dl = DecisionLayer()
    used = rejected = 0
    episodes, t = [], 0.0
    for s in range(0, n - win + 1, step):
        t = (s + win) / FS
        complete = not (cum[s + win] - cum[s])
        ok = G.usable(p5, s, win)["mean"] if (complete and p5 is not None) else True
        was = dl._poor.active
        alerts = dl.on_rate(t, RateReport(), usable=ok, lead_off=False, complete=complete)
        used += int(complete)
        rejected += int(complete and not ok)
        if any(a.kind == "poor_signal" for a in alerts):
            episodes.append([t, None])
        if was and not dl._poor.active and episodes and episodes[-1][1] is None:
            episodes[-1][1] = t
    if episodes and episodes[-1][1] is None:                 # still open when the record ends
        episodes[-1][1] = t
    return {"windows": used, "rejected": rejected, "episodes": episodes}


def record_job(args: tuple) -> tuple:
    """One record, all of its signal: only the samples the recording lost (NaN, or a frozen value) are left out."""
    tag, ds, name, raw, gate_ckpt = args
    try:
        from munji_ai.data.loader import load_record
        from munji_ai.eval import eval_rules_holter as H

        sig = np.asarray(load_record(ds, name, raw, with_annotations=False).signal, float)
        skip = H.missing_mask(ds, name, raw, len(sig))
        run = notice_run(skip, RG.gate_blocks(gate_ckpt, sig), len(sig))
        run["hours"] = run["windows"] * C.RULES_STRIDE_SEC / 3600.0
        return tag, name, run, ""
    except Exception as e:                                   # report, do not stop the run
        return tag, name, None, f"{type(e).__name__}: {e}"


def pooled(per: dict, tag: str) -> dict:
    recs = [r for k, r in per.items() if k.startswith(tag + "/")]
    hours = sum(r["hours"] for r in recs)
    windows = sum(r["windows"] for r in recs)
    dur = np.array([(b - a) / 60.0 for r in recs for a, b in r["episodes"]], float)
    n = int(dur.size)
    return {"records": len(recs), "hours": hours, "notices": n,
            "per_24h": n * 24.0 / hours if hours else float("nan"),
            "rejected_share": sum(r["rejected"] for r in recs) / windows if windows else float("nan"),
            "patients_with_notice": sum(1 for r in recs if r["episodes"]),
            "minutes_median": float(np.median(dur)) if n else float("nan"),
            "minutes_p90": float(np.percentile(dur, 90)) if n else float("nan"),
            "minutes_longest": float(dur.max()) if n else float("nan")}


def lines_of(per: dict) -> list:
    out = []
    for tag, _, label in SETS:
        p = pooled(per, tag)
        if not p["records"]:
            continue
        out.append(f"{label}: {p['records']} records, {p['hours']:.0f} h")
        out.append(f"  notices {p['notices']} = {p['per_24h']:.2f} per 24 h, in {p['patients_with_notice']} of "
                   f"{p['records']} records; gate rejected {100 * p['rejected_share']:.1f}% of the time")
        if p["notices"]:
            out.append(f"  episode length, minutes: median {p['minutes_median']:.1f}, 90% under "
                       f"{p['minutes_p90']:.1f}, longest {p['minutes_longest']:.1f}")
    return out


def run_jobs(jobs: list, workers: int, per: dict, notes: list, t0: float) -> None:
    import poor_signal_eval as M                             # by module name, so spawned workers find it

    if workers <= 1:
        results = map(M.record_job, jobs)
    else:
        import multiprocessing

        ex = ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"))
        results = (f.result() for f in as_completed([ex.submit(M.record_job, j) for j in jobs]))
    for i, (tag, name, r, note) in enumerate(results):
        if r is None:
            notes.append(f"{tag}/{name}: {note}")
        else:
            per[f"{tag}/{name}"] = r
        print(f"  {i + 1}/{len(jobs)}  {tag}/{name}  {time.time() - t0:.0f} s" + (f"  ({note})" if note else ""),
              flush=True)
    if workers > 1:
        ex.shutdown()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", type=Path, default=C.RAW_DIR)
    ap.add_argument("--splits-file", type=Path, default=None)
    ap.add_argument("--gate-ckpt", type=Path, default=Path("checkpoints/quality_gate.pt"))
    ap.add_argument("--sel", type=int, default=-1, help="how many of run 2's patients (-1: all)")
    ap.add_argument("--conf", type=int, default=-1, help="how many of run 3's patients (-1: all)")
    ap.add_argument("--nsrdb", type=int, default=-1, help="how many NSRDB records (-1: all train and val)")
    ap.add_argument("--workers", type=int, default=max(1, min(4, (os.cpu_count() or 2) - 1)))
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args(argv)

    if not a.gate_ckpt.exists():
        print(f"no quality gate at {a.gate_ckpt} (--gate-ckpt)")
        return 1
    for need in (S5.RUN2_JSON, D.RUN3_JSON):
        if not Path(need).exists():
            print(f"no {need}: the patients of runs 2 and 3 are read from it")
            return 1
    if a.workers > 1:
        os.environ.setdefault("OMP_NUM_THREADS", "1")
    t0 = time.time()
    nsrdb, sel, conf, left_out = D.holter_records(a.splits_file, a.sel, a.conf)
    nsrdb = nsrdb[:a.nsrdb] if a.nsrdb >= 0 else nsrdb
    print(f"  Icentia11k {len(sel)} (run 2) + {len(conf)} (run 3); NSRDB {len(nsrdb)}; {a.workers} workers"
          + (f"; left out: {', '.join(left_out)}" if left_out else ""), flush=True)
    jobs = ([("sel", "icentia11k", n, a.raw, a.gate_ckpt) for n in sel]
            + [("conf", "icentia11k", n, a.raw, a.gate_ckpt) for n in conf]
            + [("nsrdb", "nsrdb", n, a.raw, a.gate_ckpt) for n in nsrdb])
    per, notes = {}, []
    run_jobs(jobs, a.workers, per, notes, t0)
    lines = lines_of(per)
    print("\nPOOR-SIGNAL NOTICE, HOW OFTEN (reported, not judged)\n" + "\n".join(lines))
    if notes:
        print("  records not run: " + "; ".join(notes))
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / OUT_FILE).write_text(json.dumps(
        {"lines": lines, "pooled": {tag: pooled(per, tag) for tag, _, _ in SETS}, "selection": sel,
         "confirmation": conf, "nsrdb": nsrdb, "records": per, "notes": notes}, indent=1, default=float))
    print(f"\n{time.time() - t0:.0f} s; results in {a.out / OUT_FILE}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
