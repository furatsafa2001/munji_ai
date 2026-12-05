"""Which line of the detector loses the beats behind the false rate alerts the beat model check leaves.

    python experiments/missed_beats_why.py
    python experiments/missed_beats_why.py --records 5        # a quick look

Why. alerts_left.py sorted the false brady and absence alerts the check leaves by beat size: "half size" (the
beats the detector missed were under half the size of those it found), "floor" and "missed". That says how big
the missed beats were, not which line of rules/qrs_detect.py turned each one down. The line-by-line reading of
5 Dec 2026 named the candidates; this measures them, on the same windows. It changes nothing and judges nothing.

For every false alert in alerts_left.json (its question 2), on the alert's 40 s window:
  - the detector as deployed (rate_engine.detect_beats) runs again with its trace on (qrs_detect.detect_qrs,
    trace=...), after a check that it gives the same beats as without the trace;
  - every labelled beat it missed (no beat within 150 ms, EC57) gets the line that turned it down, read from
    the trace of the candidate whose R is nearest it (within 150 ms). The first that applies, in this order:
      EC13 floor     under 0.15 mV peak to valley when it was considered (big_enough): never counted, by the
                     standard
      size rule      passed a recovery's threshold (search-back, the stall rule or re-learning) but was under
                     half the size the detector remembered in this window (like_this_patient)
      took another   a search-back took an earlier candidate instead, and this one was not looked at again
      threshold      under threshold 1 (about a quarter of the recent beats' level in the integrated signal)
                     and not taken back by a search-back or re-learning
      other          the refractory period or the T-wave check (neither expected: see TRACE_EVENTS)
      not candidate  no peak of the integrated signal near it (find_peaks keeps only the larger of two peaks
                     closer than 231 ms)
  - per alert: the reason behind most of its missed beats, and whether a re-learning was undone in the window
    (it found nothing of the remembered size, so the old levels came back and the window can stay stuck);
  - what if, as a diagnostic only, the size rule were off (qrs_detect.AMP_RECOVER_FRACTION = 0): does the
    alert's finding leave its window? Not a proposed change: the size rule is what keeps P waves from being
    counted in a real pause (tests/test_rules.py, section 8b).
A beat's reason is the first line that stopped it. One line can also stop beats through another: a beat the size
rule keeps out leaves the levels high, so the beats after it can fail at the threshold. The what-if counts that
whole effect for the size rule, per alert; the reasons count the first stop, per beat.

Reads checkpoints/beat_check/alerts_left/alerts_left.json and the same records (as alerts_left.py loads them);
writes checkpoints/beat_check/missed_beats_why.json. No model and no gate: minutes.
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

from munji_ai import config as C  # noqa: E402

FS = C.TARGET_FS
TOL = W.TOL                                          # 150 ms, EC57
WIN = int(C.RULES_WINDOW_SEC * FS)
LEFT = Path("checkpoints/beat_check/alerts_left/alerts_left.json")
EXTRA = Path("data/beat_check_extra")                # where beat_check_more.py fetched the new patients
OUT = Path("checkpoints/beat_check")
OUT_FILE = "missed_beats_why.json"
REASONS = ("EC13 floor", "size rule", "took another", "threshold", "other", "not candidate")
FLOOR = {"floor", "search-back: floor", "relearn: floor"}
SIZE = {"size rule", "search-back: size rule", "relearn: size rule"}
OTHER = {"refractory", "relearn: refractory", "T wave"}
GROUPS = ("QRS < 0.5 mV", "0.5 to 1 mV", "1 mV or more", "no template")


# ------------------------------------------------------------------ the reading of a trace (pure)
def reason_of(events: list) -> str:
    """The line that turned a missed beat down, from the trace events of its candidate."""
    ev = set(events)
    if ev & FLOOR:
        return "EC13 floor"
    if ev & SIZE:
        return "size rule"
    if "search-back took another beat" in ev:
        return "took another"
    if ev and ev <= OTHER:
        return "other"
    return "threshold"


def nearest_events(label: int, trace: list, tol: int = TOL):
    """The trace events of the candidate whose R is nearest the label (within tol), or None."""
    by = {}
    for c, r, what in trace:
        by.setdefault((int(c), int(r)), []).append(what)
    best, dist = None, tol + 1
    for (c, r), events in sorted(by.items()):
        if abs(r - label) < dist:
            best, dist = events, abs(r - label)
    return best


def attribute(label: int, trace: list) -> str:
    events = nearest_events(label, trace)
    return "not candidate" if events is None else reason_of(events)


def main_reason(reasons: list) -> str:
    """The reason behind most of an alert's missed beats (ties: the earlier in REASONS)."""
    c = Counter(reasons)
    return min(c, key=lambda k: (-c[k], REASONS.index(k))) if c else "none"


def group_of(size) -> str:
    if size is None or not np.isfinite(size):
        return "no template"
    return "QRS < 0.5 mV" if size < 0.5 else "0.5 to 1 mV" if size < 1.0 else "1 mV or more"


# ------------------------------------------------------------------ one window
def has_alert_finding(rep, family: str) -> bool:
    return any(f.family == family and f.notify for f in rep.findings)


def window_job(x: np.ndarray, ann: np.ndarray, family: str) -> dict:
    """One false alert's window: each missed labelled beat with its reason and size, and the what-if."""
    from munji_ai.rules import qrs_detect as Q
    from munji_ai.rules import rate_engine as R

    x, ann = np.asarray(x, float), np.asarray(ann, np.int64)
    trace = []
    peaks, _ = Q.detect_qrs(x, FS, min_amp_mv=C.QRS_MIN_AMP_MV, count_rejected=True, trace=trace)
    same = bool(np.array_equal(peaks, R.detect_beats(x, FS)[0]))
    missed = ann[~W.near(ann, peaks)]
    reasons = [attribute(int(b), trace) for b in missed]
    amps = R.qrs_amplitudes_mv(x, missed, FS) if missed.size else np.zeros(0)
    keep = Q.AMP_RECOVER_FRACTION
    try:
        base = has_alert_finding(R.analyse(x, FS), family)
        Q.AMP_RECOVER_FRACTION = 0.0
        off = has_alert_finding(R.analyse(x, FS), family)
    finally:
        Q.AMP_RECOVER_FRACTION = keep
    return {"family": family, "labelled": int(ann.size), "found": int(ann.size - missed.size),
            "reasons": dict(Counter(reasons)), "main": main_reason(reasons),
            "amps_mv": {k: [round(float(a), 3) for a, r in zip(amps, reasons) if r == k] for k in set(reasons)},
            "undone": any(what == "relearn: undone" for _, _, what in trace), "same": same,
            "finding": base, "finding_size_rule_off": off}


# ------------------------------------------------------------------ one record
def record_job(args: tuple) -> tuple:
    """Every false alert of one record."""
    key, ds, name, raw, items = args
    try:
        sig, beats, _ = W.load(name, raw, ds)
        beats = np.sort(np.asarray(beats, np.int64))
        out = []
        for it in items:
            s = int(it["start"])
            x = sig[s:s + WIN]
            ann = beats[(beats >= s) & (beats < s + WIN)] - s
            r = window_job(x, ann, it["family"])
            r.update(t=float(it["t"]), labels_as_left=[int(v) for v in ann] == [int(v) for v in it["labels"]])
            out.append(r)
        return key, out, ""
    except Exception as e:                                   # report, do not stop the run
        return key, None, f"{type(e).__name__}: {e}"


def run_jobs(jobs: list, workers: int, per: dict, notes: list, t0: float) -> None:
    import missed_beats_why as M                         # by module name, so spawned workers find it

    if workers <= 1:
        results = map(M.record_job, jobs)
    else:
        import multiprocessing

        ex = ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"))
        results = (f.result() for f in as_completed([ex.submit(M.record_job, j) for j in jobs]))
    for i, (key, r, note) in enumerate(results):
        if r is None:
            notes.append(f"{key}: {note}")
        else:
            per[key] = r
        print(f"  {i + 1}/{len(jobs)}  {key}  {time.time() - t0:.0f} s" + (f"  ({note})" if note else ""), flush=True)
    if workers > 1:
        ex.shutdown()


# ------------------------------------------------------------------ what it shows
def summary(per: dict, sizes: dict) -> list:
    alerts = [(k, a) for k, rs in per.items() for a in rs]
    if not alerts:
        return ["no false alert to explain"]

    def counts(sel) -> Counter:
        c = Counter()
        for _, a in sel:
            c.update(a["reasons"])
        return c

    def line(c: Counter) -> str:
        n = sum(c.values())
        return "; ".join(f"{k} {c[k]} ({100 * c[k] / n:.0f}%)" for k in REASONS if c.get(k)) if n else "none"

    fam = Counter(a["family"] for _, a in alerts)
    allc = counts(alerts)
    lines = [f"{len(alerts)} false alerts ({', '.join(f'{f} {n}' for f, n in sorted(fam.items()))}), "
             f"{sum(allc.values())} labelled beats missed in their windows",
             "Missed beats, by the line that turned them down:",
             "  all:     " + line(allc)]
    for f in sorted(fam):
        lines.append(f"  {f + ':':<8} " + line(counts([z for z in alerts if z[1]["family"] == f])))
    lines.append("  by the patient's signal at patch-on:")
    for g in GROUPS:
        sel = [z for z in alerts if group_of(sizes.get(z[0])) == g]
        if sel:
            lines.append(f"    {g} ({len(sel)} alerts): " + line(counts(sel)))
    mains = Counter(a["main"] for _, a in alerts)
    lines.append("False alerts, by the reason behind most of their missed beats: "
                 + "; ".join(f"{k} {mains[k]}" for k in REASONS + ("none",) if mains.get(k)))
    lines.append(f"  a re-learning undone in the window (it can stay stuck): "
                 f"{sum(a['undone'] for _, a in alerts)} of {len(alerts)}")
    gone = [(k, a) for k, a in alerts if a["finding"] and not a["finding_size_rule_off"]]
    by_f = Counter(a["family"] for _, a in gone)
    lines.append(f"What if the size rule were off (a diagnostic, not a change): the alert's finding leaves its window "
                 f"in {len(gone)} of {len(alerts)} ("
                 + ", ".join(f"{f} {by_f.get(f, 0)} of {n}" for f, n in sorted(fam.items())) + ")")
    lines.append(f"Checks: the trace changed no beat in {sum(a['same'] for _, a in alerts)} of {len(alerts)} windows; "
                 f"the alert's finding is in its window in {sum(a['finding'] for _, a in alerts)}; "
                 f"labels as in alerts_left.json in {sum(a['labels_as_left'] for _, a in alerts)}")
    return lines


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--left", type=Path, default=LEFT, help="alerts_left.py's results")
    ap.add_argument("--raw", type=Path, default=C.RAW_DIR)
    ap.add_argument("--extra", type=Path, default=EXTRA)
    ap.add_argument("--records", type=int, default=-1, help="only the first N records (-1: all)")
    ap.add_argument("--workers", type=int, default=max(1, min(4, (os.cpu_count() or 2) - 1)))
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args(argv)

    if not a.left.exists():
        print(f"no {a.left}: run experiments/alerts_left.py first")
        return 1
    res = json.loads(a.left.read_text())
    recs = {k: r for k, r in sorted(res.get("records", {}).items()) if r.get("left")}
    if a.records >= 0:
        recs = dict(list(recs.items())[:a.records])
    jobs = []
    for key, r in recs.items():
        tag, name = key.split("/", 1)
        ds = "icentia11k" if tag == "icentia_new" else tag
        jobs.append((key, ds, name, a.extra if tag == "icentia_new" else a.raw, r["left"]))
    if a.workers > 1:
        os.environ.setdefault("OMP_NUM_THREADS", "1")
    print(f"  {sum(len(j[4]) for j in jobs)} false alerts in {len(jobs)} records; {a.workers} workers", flush=True)
    t0 = time.time()
    per, notes = {}, []
    run_jobs(jobs, a.workers, per, notes, t0)
    sizes = {k: r.get("size_mv") for k, r in recs.items()}
    lines = summary(per, sizes)
    if notes:
        lines.append("records not run: " + "; ".join(notes[:10]) + (" ..." if len(notes) > 10 else ""))
    print("\nWHICH LINE LOSES THE BEATS BEHIND THE FALSE ALERTS LEFT\n" + "\n".join(lines))
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / OUT_FILE).write_text(json.dumps({"lines": lines, "left": str(a.left), "records": per, "notes": notes,
                                              "sizes": sizes}, indent=1, default=float))
    print(f"\n{time.time() - t0:.0f} s; results in {a.out / OUT_FILE}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
