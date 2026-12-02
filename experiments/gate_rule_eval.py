"""The gate's rule for a rate window: the mean of its eight 5 s blocks (now) against every block clean.

    python experiments/gate_rule_eval.py

A measurement; nothing is adopted. Data: the 60 Icentia11k patients of rate_gate_eval's run 2 (their first
record) and NSRDB train and val. The engine as deployed ("now").

Leads on, as in the app with the patch on (lead_off=False): pause and asystole are judged by the electrodes,
not by the gate, so the rule changes only the rate findings (brady, tachy).

    mean    a 40 s window counts when the mean P(usable) of its eight 5 s blocks reaches GATE_MIN_P["rhythm"]
            (as deployed)
    every   it counts only when every block reaches that line, as monitors stop analysing a noisy ECG
            (Philips: "Cannot analyze ECG", "ECG noisy")

Measured for each rule: false alerts per 24 h by family (an engine alert with no labelled alert of its family
within 30 s); windows held back; labelled alerts caught, and among them the real ones (rate_alert_why's sort: a
quiet labelled gap, or a rate the labels support); and how many of the mean rule's false alerts had a block
under the line in their window.

Reads only; writes checkpoints/rate_gate/gate_rule_eval.json.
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

import rate_alert_why as W  # noqa: E402
import rate_gate_eval as RG  # noqa: E402

from munji_ai import config as C  # noqa: E402

FS = C.TARGET_FS
OUT = RG.OUT
RULES = ("mean", "every")
FAMILIES = ("brady", "tachy", "absence")


def usable(p5: np.ndarray, start: int, win: int) -> dict:
    """Each rule's verdict on the window [start, start + win), from P(usable) per 5 s block.
    mean: the blocks eval_rules_holter uses (the deployed rule). every: every block the window touches,
    the part-covered one at its end too (the windows step 2.5 s, the blocks are 5 s)."""
    blk = C.window_samples("quality")
    p5 = np.asarray(p5)
    seg = p5[start // blk:(start + win) // blk]
    touch = p5[start // blk:-(-(start + win) // blk)]
    line = C.GATE_MIN_P["rhythm"]
    return {"mean": bool(seg.size and seg.mean() >= line), "every": bool(touch.size and touch.min() >= line)}


def run_rules(sig: np.ndarray, beats: np.ndarray, skip: np.ndarray, p5: np.ndarray) -> dict:
    """Engine alerts under each rule and the labelled alerts, window by window (leads on)."""
    from munji_ai.decision.decision_layer import DecisionLayer
    from munji_ai.eval.eval_rules_holter import FAMILY_OF, reference_report
    from munji_ai.rules.rate_engine import RateReport, analyse

    win, step = int(C.RULES_WINDOW_SEC * FS), int(C.RULES_STRIDE_SEC * FS)
    cum = np.concatenate([[0], np.cumsum(skip)])
    dls, dl_ref = {r: DecisionLayer() for r in RULES}, DecisionLayer()
    eng, ref, held, bad, used = {r: [] for r in RULES}, [], Counter(), set(), 0
    for s in range(0, len(sig) - win + 1, step):
        t = (s + win) / FS
        if cum[s + win] - cum[s]:
            for dl in (*dls.values(), dl_ref):
                dl.on_rate(t, RateReport(), usable=True, lead_off=False, complete=False)
            continue
        used += 1
        ok = usable(p5, s, win)
        if not ok["every"]:
            bad.add(round(t, 3))
        e, r = analyse(sig[s:s + win], FS), reference_report(beats, s, s + win)
        for rule, dl in dls.items():
            held[rule] += int(not ok[rule])
            eng[rule] += [(t, FAMILY_OF[a.kind], a.kind) for a in dl.on_rate(t, e, usable=ok[rule], lead_off=False)
                          if a.severity != "info"]
        ref += [(t, FAMILY_OF[a.kind], a.kind) for a in dl_ref.on_rate(t, r, usable=True, lead_off=False)
                if a.severity != "info"]
    return {"eng": eng, "ref": ref, "held": dict(held), "used": used, "bad": bad}


def score(rr: dict, sig: np.ndarray, beats: np.ndarray, size) -> dict:
    """False alerts and caught labelled alerts per rule; which labelled alerts are real."""
    win = int(C.RULES_WINDOW_SEC * FS)
    real = []
    for t, fam, kind in rr["ref"]:
        e = int(round(t * FS))
        s = max(0, e - win)
        g = W.reference_gap(sig[s:e], beats[(beats >= s) & (beats < e)] - s, size)
        cls = W.sort_reference(fam, g)
        real.append((fam == "absence" and cls == "quiet") or (fam != "absence" and cls == "labelled"))
    out = {"hours": rr["used"] * C.RULES_STRIDE_SEC / 3600.0, "windows": rr["used"], "ref": len(rr["ref"]),
           "real": int(sum(real))}
    for rule in RULES:
        false = [(t, f) for t, f, _ in rr["eng"][rule] if not W.matched(t, f, rr["ref"])]
        caught = [W.matched(t, f, rr["eng"][rule]) for t, f, _ in rr["ref"]]
        out[rule] = {"false": dict(Counter(f for _, f in false)), "held": rr["held"].get(rule, 0),
                     "caught": int(sum(caught)), "caught_real": int(sum(c and r for c, r in zip(caught, real))),
                     "false_bad": dict(Counter(f for t, f in false if round(t, 3) in rr["bad"]))}
    return out


def record_job(args: tuple) -> tuple:
    ds, name, raw, gate_ckpt = args
    from munji_ai.data import template_pairs as TP

    try:
        sig, beats, skip = W.load(name, raw, ds)
        p5 = RG.gate_blocks(gate_ckpt, sig)
        _, wide = TP.templates_from_signal(sig, FS, (), TP.TEMPLATE_SEARCH_SEC)
        size = TP.patient_qrs_mv(wide, FS)
        return ds, name, {"size_mv": size, **score(run_rules(sig, beats, skip, p5), sig, beats, size)}, ""
    except Exception as e:                                   # report, do not stop the run
        return ds, name, None, f"{type(e).__name__}: {e}"


def pooled(per: dict, ds: str) -> dict:
    recs = [r for k, r in per.items() if k.startswith(ds + "/")]
    out = {"records": len(recs), "hours": sum(r["hours"] for r in recs), "windows": sum(r["windows"] for r in recs),
           "ref": sum(r["ref"] for r in recs), "real": sum(r["real"] for r in recs)}
    for rule in RULES:
        f, fb = Counter(), Counter()
        for r in recs:
            f.update(r[rule]["false"])
            fb.update(r[rule]["false_bad"])
        out[rule] = {"false": dict(f), "false_bad": dict(fb), "held": sum(r[rule]["held"] for r in recs),
                     "caught": sum(r[rule]["caught"] for r in recs),
                     "caught_real": sum(r[rule]["caught_real"] for r in recs)}
    return out


def report(per: dict) -> list:
    lines = []
    for ds in ("icentia11k", "nsrdb"):
        p = pooled(per, ds)
        if not p["records"]:
            continue
        h = p["hours"]

        def per24(rule, fam):
            return p[rule]["false"].get(fam, 0) * 24.0 / h if h else float("nan")

        m, e = p["mean"], p["every"]
        lines.append(f"{ds}: {p['records']} records, {h:.0f} h")
        lines.append("  false alerts per 24 h, mean -> every: " + ", ".join(
            f"{fam} {per24('mean', fam):.1f} -> {per24('every', fam):.1f}" for fam in FAMILIES)
            + " (pause and asystole are not gated with the leads on)")
        lines.append(f"  windows held back: {m['held'] / max(p['windows'], 1):.1%} -> "
                     f"{e['held'] / max(p['windows'], 1):.1%}")
        lines.append(f"  labelled alerts caught: {m['caught']} -> {e['caught']} of {p['ref']}; the real ones: "
                     f"{m['caught_real']} -> {e['caught_real']} of {p['real']}")
        nf = sum(m["false"].values())
        nb = sum(m["false_bad"].values())
        lines.append(f"  the mean rule's false alerts with a block under the line in their window: {nb} of {nf} "
                     + str(m["false_bad"]))
    return lines


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", type=Path, default=C.RAW_DIR)
    ap.add_argument("--splits-file", type=Path, default=None)
    ap.add_argument("--results", type=Path, default=RG.OUT / "rate_gate_eval.json")
    ap.add_argument("--gate-ckpt", type=Path, default=Path("checkpoints/quality_gate.pt"))
    ap.add_argument("--nsrdb", type=int, default=-1, help="NSRDB records (-1: all train and val)")
    ap.add_argument("--workers", type=int, default=max(1, min(4, (os.cpu_count() or 2) - 1)))
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args(argv)

    if not a.gate_ckpt.exists():
        print(f"no quality gate at {a.gate_ckpt} (--gate-ckpt)")
        return 1
    if not a.results.exists():
        print(f"no {a.results}: run experiments/rate_gate_eval.py first")
        return 1
    fresh = json.loads(a.results.read_text()).get("fresh", [])
    nsrdb = RG.records(a.nsrdb, 0, RG.FRESH_SEED, a.splits_file)[0] if a.nsrdb else []
    jobs = [("icentia11k", n, a.raw, a.gate_ckpt) for n in fresh] + [("nsrdb", n, a.raw, a.gate_ckpt) for n in nsrdb]
    if a.workers > 1:
        os.environ.setdefault("OMP_NUM_THREADS", "1")
    t0, per, notes = time.time(), {}, []
    if a.workers <= 1:
        results = map(record_job, jobs)
    else:
        import multiprocessing

        import gate_rule_eval as M                           # by module name, so spawned workers find it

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
    lines = report(per)
    print("\nTHE GATE'S RULE FOR RATE WINDOWS: mean of the blocks (now) -> every block clean (measured, "
          "nothing adopted)\n" + "\n".join(lines))
    if notes:
        print("  records not run: " + "; ".join(notes))
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "gate_rule_eval.json").write_text(json.dumps({"lines": lines, "records": per}, indent=1, default=float))
    print(f"\n{time.time() - t0:.0f} s; results in {a.out / 'gate_rule_eval.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
