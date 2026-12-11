"""Why the second search learnt no beat of the patient's at most intervals it looked in: too few beats near the
interval, or beats there that do not look like the patch-on beat?

    python experiments/gap_search_unlearnt_why.py              # after gap_search_eval.py, on its new patients
    python experiments/gap_search_unlearnt_why.py --limit 10   # a quick look: its first 10

Why. experiments/gap_search_eval.py (9 Dec 2026, 300 new Icentia11k patients) passed every bar, but false alerts fell
only from 91.68 to 87.81 per 24 h, and the bradycardia ones not at all (589 -> 590). The search judged few of the
findings it looked at: it kept unjudged 1570 of the 2574 pause findings, 1630 of the 1672 profound and 428 of the 825
sustained bradycardia findings (a window each 2.5 s, a finding counted in each window it is in), and the reason, 6442
times, was an interval where no beat of the patient's could be learnt (gap_search.NO_LOCAL). The search learns that
beat from the detector's beats within gap_search.LOCAL_SEC (10 s) of the interval that are alike the patch-on template
(beat_match.alike: shape 0.90 or more, size half to twice; gap_search._judge), beat_match.CAL_MIN_BEATS (6) or more of
them on a side (gap_search.local_templates: both sides together when each has beats, else the side before, else the
side after), with one main shape and a wide span and whole beat from them. Three causes give the same NO_LOCAL, and
they call for different things:
  A. too few beats near it: the detector found fewer than 6 there. The patch-on template, searched with where nothing
     is learnt, could find beats the detector missed: worth an evaluation;
  B. beats near it, too few of them alike the patch-on template: they no longer look like the patch-on beat (shape),
     or are another size. The patch-on template would not find the missed ones either: not worth it;
  C. alike beats enough, still nothing learnt (no main shape, no wide span or whole beat): as A.

What it does. For each new patient of gap_search_eval.py (its results' icentia_new), every window as
carry_fix_eval.version_run reads it (not skipped; the quality gate's verdict kept apart, as version_run keeps it), in
gap_p (gap_search_eval.set_version), its windows tallied by gap_search_eval.reports itself. For each interval the
search marked NO_LOCAL: the detector's beats near it that the search can compare (gap_search.local_beats on the
window's peaks that beat_match.beat_windows keeps: not too close to the window's ends), those alike the patch-on
template (picked as gap_search._judge picks them), why the others are not (shape under beat_match.ALIKE_C;
else under half the size; else over twice), the labelled beats near it (those it could compare, as the detector's)
and inside it, its cause, its kind (pause, bradycardia, both) and the patient's patch-on QRS (under
config.SMALL_QRS_MV or not). Each finding kept not judged
gets the causes of its intervals. Each record's tally of the search (windows, searched, outcomes, why, intervals
unsure, beats kept, errors) is set against the one gap_search_eval.py kept: the same, or this answer does not stand.
DRAWN_EACH windows of each cause are drawn.

Expected (written before looking): every record's tally as gap_search_eval.py kept it. A the most, 40 to 70% of the
intervals; B 25 to 55%, its near beats not alike mostly by shape (over 60% of them); C under 10%. In A, the labels
have beats enough near it in most (over 70%): the detector missed them. Bradycardia intervals A more often than pause
intervals.

Reads checkpoints/gap_search/gap_search_eval.json (--results) and the new patients (--extra); writes
checkpoints/gap_search_unlearnt_why/gap_search_unlearnt_why.json and its pictures (--out).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import beat_check_eval as BC  # noqa: E402
import beat_check_more as BM  # noqa: E402
import carry_fix_eval as CF  # noqa: E402
import gap_search_eval as GSE  # noqa: E402

from munji_ai import config as C  # noqa: E402
from munji_ai.rules import beat_match as BMT  # noqa: E402
from munji_ai.rules import gap_search as GS  # noqa: E402
from munji_ai.rules import qrs_detect as Q  # noqa: E402

FS = C.TARGET_FS
WIN, STEP = int(C.RULES_WINDOW_SEC * FS), int(C.RULES_STRIDE_SEC * FS)
TAG, DS = "icentia_new", "icentia11k"                      # gap_search_eval.py's new patients
RESULTS = GSE.OUT / GSE.OUT_FILE
OUT = Path("checkpoints/gap_search_unlearnt_why")
OUT_FILE = "gap_search_unlearnt_why.json"
TOO_FEW = "A: too few beats near it"
NOT_ALIKE = "B: beats near it, too few alike the patch-on beat"
NOT_LEARNT = "C: alike beats enough, nothing learnt"
CAUSES = (TOO_FEW, NOT_ALIKE, NOT_LEARNT)
SHAPE, SMALL, BIG = "shape", "under half the size", "over twice the size"
COMPARED = ("searched", "outcome", "why", "unsure", "added", "errors")   # and windows[gap_p]: the tally's parts
SAME_SEC = 0.15                                            # t_wave_count.SAME_BEAT_SEC: one interval, two windows
DRAWN_EACH, PER_PAGE = 2, 6                                # windows drawn of each cause; strips a page


def enough(before, after) -> bool:
    """Whether local_templates has beats enough on a side (gap_search.local_templates: both sides together when each
    has beats, else the side before, else the side after; beat_match.CAL_MIN_BEATS or more)."""
    n = BMT.CAL_MIN_BEATS
    return bool((len(before) and len(after) and len(before) + len(after) >= n) or len(before) >= n or len(after) >= n)


def cause_of(det: tuple, alike: tuple) -> str:
    """A, B or C (docstring) for an interval where nothing was learnt, from the detector's beats near it and those of
    them alike the patch-on template, each (before, after) as gap_search.local_beats gives them."""
    return TOO_FEW if not enough(*det) else NOT_ALIKE if not enough(*alike) else NOT_LEARNT


def why_unlike(shape, size) -> np.ndarray:
    """Why each beat is not alike the patch-on template (beat_match.alike): SHAPE under beat_match.ALIKE_C, else SMALL
    under half its size, else BIG over twice; "" when alike."""
    shape, size = np.asarray(shape, float), np.asarray(size, float)
    out = np.full(len(shape), "", dtype=object)
    ok = BMT.alike(shape, size)
    with np.errstate(invalid="ignore"):
        good_shape = shape >= BMT.ALIKE_C
        out[~ok & ~good_shape] = SHAPE
        out[~ok & good_shape & (size < 1.0 / BMT.SIZE_FACTOR)] = SMALL
        out[~ok & good_shape & (size > BMT.SIZE_FACTOR)] = BIG
    return out


def interval_rows(x: np.ndarray, rep, tpl, labels: np.ndarray, s: int, gate_ok: bool) -> tuple:
    """(rows, findings) of one window in gap_p (x, its report rep, the patch-on template tpl, the labelled beats as
    positions in x, the window's first sample s): every interval the search marked NO_LOCAL, the beats near it and
    its cause; and each finding kept not judged with the causes of its intervals (a pause by the pause intervals, a
    bradycardia by the bradycardia ones, as gap_search._judge)."""
    gs = rep.gap_search
    if gs is None or not gs.intervals:
        return [], []
    peaks = np.sort(np.asarray(rep.peaks, np.int64))
    p, ext = BMT.beat_windows(x, peaks, FS)
    shape, size = BMT.match(ext, GS._as_template(tpl, FS), FS)            # as gap_search._judge
    why = why_unlike(shape, size)
    alike_beats = p[why == ""]
    labels = np.sort(np.asarray(labels, np.int64))
    seen = BMT.beat_windows(x, labels, FS)[0]                           # the labels the search could compare too
    rows = []
    for iv in gs.intervals:
        if iv.unsure != GS.NO_LOCAL:
            continue
        ends = (iv.start, iv.end, iv.beat_before, iv.beat_after)
        det, ali, lab = (GS.local_beats(v, *ends) for v in (p, alike_beats, seen))
        w = why[np.isin(p, np.concatenate(det))]
        rows.append({"at_sec": (s + iv.start) / FS, "gap_sec": (iv.end - iv.start) / FS, "pause": bool(iv.pause),
                     "brady": bool(iv.brady), "cause": cause_of(det, ali), "near": [len(det[0]), len(det[1])],
                     "alike": [len(ali[0]), len(ali[1])], "labelled": [len(lab[0]), len(lab[1])],
                     "labelled_enough": enough(*lab),
                     "labelled_inside": int(((labels > iv.start) & (labels < iv.end)).sum()),
                     "unlike": {k: int((w == k).sum()) for k in (SHAPE, SMALL, BIG)}, "gate": bool(gate_ok),
                     "window_sec": s / FS, "start": int(iv.start), "end": int(iv.end)})
    findings = []
    for kind, outcome in gs.outcome.items():
        if outcome == GS.NOT_JUDGED:
            mine = [r for r in rows if (r["pause"] if kind == "pause" else r["brady"])]
            findings.append({"kind": kind, "causes": sorted({r["cause"] for r in mine}), "gate": bool(gate_ok)})
    return rows, findings


def strip(x: np.ndarray, rep, tpl, labels: np.ndarray, row: dict) -> dict:
    """A window to draw: its signal, the detector's beats (alike the patch-on template or not), the labels, and the
    interval with what was near it."""
    peaks = np.sort(np.asarray(rep.peaks, np.int64))
    p, ext = BMT.beat_windows(x, peaks, FS)
    shape, size = BMT.match(ext, GS._as_template(tpl, FS), FS)
    return {"x": np.asarray(x, np.float32), "alike": p[BMT.alike(shape, size)], "peaks": peaks,
            "labels": np.asarray(labels, np.int64), "row": row}


def record_job(args: tuple) -> tuple:
    """(tag, record, its answers or None, why not): one new patient's windows in gap_p, read as
    carry_fix_eval.version_run reads them, tallied by gap_search_eval.reports; each NO_LOCAL interval and each finding
    not judged (interval_rows); the first window of each cause kept to draw."""
    tag, ds, name, raw, gate_ckpt, beat_ckpt = args
    try:
        import gate_rule_eval as GR

        from munji_ai.data import template_pairs as TP
        from munji_ai.eval import eval_rules_holter as H

        sig, beats, skip = BC.W.load(name, raw, ds)
        beats = np.sort(np.asarray(beats, np.int64))
        valid = ~H.missing_mask(ds, name, raw, len(sig))
        tpl, wide, pw = CF.learnt(sig, TP.TEMPLATE_SEARCH_SEC)
        size = TP.patient_qrs_mv(wide, FS)
        p5 = BC.RG.gate_blocks(gate_ckpt, sig)
        bm, covered, errors = BC.beat_model_beats(sig, p5, valid, BC.segmenter(beat_ckpt))
        bm = np.sort(np.asarray(bm, np.int64))
        cum = np.concatenate([[0], np.cumsum(skip)])
        cov = np.concatenate([[0], np.cumsum(~np.asarray(covered, bool))])
        rows, findings, strips = [], [], {}
        GSE._TALLY.clear()
        GSE._WHERE[0] = "record"
        GSE.set_version(GSE.GAP)
        try:
            carry = [] if Q.MEMORY_CARRY else None
            for s in range(0, len(sig) - WIN + 1, STEP):
                if cum[s + WIN] - cum[s]:
                    if carry is not None:
                        carry = Q.carry_on(carry, STEP, FS)
                    continue
                gate_ok = GR.usable(p5, s, WIN)["mean"] if p5 is not None else True
                whole = cov[s + WIN] - cov[s] == 0
                inside = bm[np.searchsorted(bm, s):np.searchsorted(bm, s + WIN)] - s
                xw = np.asarray(sig[s:s + WIN], float)
                reps, carry = GSE.reports(xw, inside, whole, carry, STEP, pw, tpl)
                lab = beats[(beats >= s) & (beats < s + WIN)] - s
                got, fin = interval_rows(xw, reps[CF.OURS], tpl, lab, s, gate_ok)
                rows += got
                findings += fin
                for r in got:
                    if r["cause"] not in strips:
                        strips[r["cause"]] = strip(xw, reps[CF.OURS], tpl, lab, r)
        finally:
            GSE.restore()
        out = {"size_mv": size, "template": tpl is not None, "rows": rows, "findings": findings,
               "tally": GSE.plain(GSE.tally()), "strips": strips, "errors": len(list(errors))}
        return tag, name, out, ""
    except Exception as e:                                       # report, do not stop the run
        return tag, name, None, f"{type(e).__name__}: {e}"


def run_jobs(jobs: list, workers: int, per: dict, notes: list, t0: float) -> None:
    import gap_search_unlearnt_why as M                      # by module name, so spawned workers find it

    if workers <= 1:
        results = map(M.record_job, jobs)
    else:
        import multiprocessing
        from concurrent.futures import ProcessPoolExecutor, as_completed

        ex = ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"))
        results = (f.result() for f in as_completed([ex.submit(M.record_job, j) for j in jobs]))
    for i, (tag, name, r, note) in enumerate(results):
        if r is None:
            notes.append(f"{tag}/{name}: {note}")
        else:
            per[name] = r
        print(f"  {i + 1}/{len(jobs)}  {tag}/{name}  {time.time() - t0:.0f} s" + (f"  ({note})" if note else ""),
              flush=True)
    if workers > 1:
        ex.shutdown()


# ------------------------------------------------------------------ reported
def differences(mine: dict, kept: dict | None) -> list:
    """The parts of a record's tally of the search that differ from gap_search_eval.py's (COMPARED, and windows in
    gap_p); ["not kept"] when it kept none."""
    if kept is None:
        return ["not kept"]
    out = [k for k in COMPARED if mine.get(k) != kept.get(k)]
    if mine.get("windows", {}).get(GSE.GAP) != kept.get("windows", {}).get(GSE.GAP):
        out.append("windows")
    return out


def distinct(rows: list) -> int:
    """How many intervals the rows are, one interval seen from several windows counted once (its start within
    SAME_SEC)."""
    starts = sorted(r["at_sec"] for r in rows)
    n, last = 0, None
    for a in starts:
        if last is None or a - last > SAME_SEC:
            n += 1
            last = a
    return n


def part(n: int, total: int) -> str:
    return f"{n} ({100.0 * n / total:.0f}%)" if total else f"{n}"


def by_cause(rows: list) -> str:
    c = Counter(r["cause"] for r in rows)
    return ", ".join(f"{k[0]} {part(c.get(k, 0), len(rows))}" for k in CAUSES)


def kind_of(r: dict) -> str:
    return "pause and bradycardia" if r["pause"] and r["brady"] else "pause" if r["pause"] else "bradycardia"


def group_of(size) -> str:
    if size is None or not np.isfinite(size):
        return "no template"
    return f"patch-on QRS under {C.SMALL_QRS_MV:g} mV" if size < C.SMALL_QRS_MV else f"{C.SMALL_QRS_MV:g} mV or more"


def report_lines(per: dict, kept: dict, notes: list) -> list:
    lines = []
    diff = {n: differences(r["tally"], kept.get(f"{TAG}/{n}")) for n, r in sorted(per.items())}
    bad = {n: d for n, d in diff.items() if d}
    total = GSE.merged(r["tally"] for r in per.values())
    lines.append(f"reproduced: {len(diff) - len(bad)} of {len(diff)} records, the search's tally as "
                 f"gap_search_eval.py kept it (windows {total['windows'].get(GSE.GAP, 0)}, searched "
                 f"{total['searched']}; {dict(sorted(total['outcome'].items()))}; not judged: {dict(total['why'])}; "
                 f"intervals: {dict(total['unsure'])})")
    if bad:
        lines.append("  NOT REPRODUCED, this answer does not stand for: "
                     + "; ".join(f"{n} ({', '.join(d)})" for n, d in list(bad.items())[:10])
                     + (f" and {len(bad) - 10} more" if len(bad) > 10 else ""))
    if notes:
        lines.append(f"  not run: {'; '.join(notes)}")
    rows = [dict(r, record=n, group=group_of(rec["size_mv"])) for n, rec in sorted(per.items()) for r in rec["rows"]]
    lines.append(f"intervals with no beat learnt (a window each 2.5 s, an interval counted in each window it is in): "
                 f"{len(rows)}, {distinct_all(rows)} distinct; {by_cause(rows)}")
    lines.append(f"  read where the quality gate passes: {sum(r['gate'] for r in rows)}")
    for label, key in (("by kind", kind_of), ("by patient", lambda r: r["group"])):
        lines.append(f"  {label}:")
        for k in sorted({key(r) for r in rows}):
            mine = [r for r in rows if key(r) == k]
            lines.append(f"    {k}: {len(mine)}; {by_cause(mine)}")
    a = [r for r in rows if r["cause"] == TOO_FEW]
    if a:
        lines.append(f"  A: the labels have beats enough near it (counted as the search counts the detector's) in "
                     f"{part(sum(r['labelled_enough'] for r in a), len(a))} (the detector missed them); labelled "
                     f"beats inside the interval in {part(sum(r['labelled_inside'] > 0 for r in a), len(a))}")
    b = [r for r in rows if r["cause"] == NOT_ALIKE]
    if b:
        u = Counter()
        for r in b:
            u.update(r["unlike"])
        n = sum(u.values())
        lines.append(f"  B: the detector's beats near it not alike the patch-on beat: {n}; "
                     + ", ".join(f"{k} {part(u.get(k, 0), n)}" for k in (SHAPE, SMALL, BIG)))
    fin = [f for rec in per.values() for f in rec["findings"]]
    lines.append("findings kept not judged, each cause counted once a finding that has it:")
    for k in sorted({f["kind"] for f in fin}):
        mine = [f for f in fin if f["kind"] == k]
        c = Counter(x for f in mine for x in f["causes"])
        lines.append(f"  {k}: {len(mine)}; " + ", ".join(f"{x[0]} {part(c.get(x, 0), len(mine))}" for x in CAUSES))
    return lines


def distinct_all(rows: list) -> int:
    """distinct over each record apart."""
    return sum(distinct([r for r in rows if r["record"] == n]) for n in {r["record"] for r in rows})


def chosen(per: dict) -> list:
    """The windows drawn: DRAWN_EACH of each cause, by record."""
    out = []
    for c in CAUSES:
        got = [(n, rec["strips"][c]) for n, rec in sorted(per.items()) if c in rec["strips"]]
        out += got[:DRAWN_EACH]
    return out


def draw(items: list, out: Path) -> list:
    """PER_PAGE windows a page: the signal, the interval (shaded) and LOCAL_SEC either side of it (lighter), the
    detector's beats (alike the patch-on template: filled; not: open), the labels (ticks at the top)."""
    if not items:
        return []
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out.mkdir(parents=True, exist_ok=True)
    files = []
    w = int(round(GS.LOCAL_SEC * FS))
    for page in range(0, len(items), PER_PAGE):
        part_ = items[page:page + PER_PAGE]
        fig, axes = plt.subplots(len(part_), 1, figsize=(13, 2.3 * len(part_) + 0.6), squeeze=False)
        for ax, (name, st) in zip(axes[:, 0], part_):
            x, r = np.asarray(st["x"], float), st["row"]
            t = np.arange(len(x)) / FS
            ax.axvspan(max(0, r["start"] - w) / FS, min(len(x), r["end"] + w) / FS, color="#F4F4F4", lw=0)
            ax.axvspan(r["start"] / FS, r["end"] / FS, color="#DDDDDD", lw=0)
            ax.plot(t, x, color="#333333", lw=0.6)
            pk, al = np.asarray(st["peaks"], np.int64), set(np.asarray(st["alike"], np.int64).tolist())
            for q in pk:
                ax.plot(q / FS, x[q], "o", ms=4, color="#0072B2", mfc="#0072B2" if int(q) in al else "none")
            for q in np.asarray(st["labels"], np.int64):
                ax.axvline(q / FS, ymin=0.93, ymax=1.0, color="#CC0000", lw=0.8)
            ax.set_xlim(0, len(x) / FS)
            ax.tick_params(labelsize=7)
            ax.set_ylabel("mV", fontsize=7)
            ax.set_title(f"{name} at {r['at_sec']:.1f} s: {r['cause']}; {kind_of(r)}, {r['gap_sec']:.1f} s; near it "
                         f"(before, after): detector {r['near']}, alike {r['alike']}, labelled {r['labelled']}; not "
                         f"alike: {r['unlike']}", fontsize=6.5, loc="left")
        axes[-1, 0].set_xlabel("s in the 40 s window; dark grey: the interval; light grey: 10 s either side; blue "
                               "circles: the detector's beats (filled: alike the patch-on beat); red ticks: the labels",
                               fontsize=7)
        fig.tight_layout()
        f = out / f"page_{page // PER_PAGE + 1}.png"
        fig.savefig(f, dpi=110)
        plt.close(fig)
        files.append(str(f))
    return files


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=Path, default=RESULTS, help="the results of experiments/gap_search_eval.py")
    ap.add_argument("--extra", type=Path, default=BM.EXTRA, help="where the new Icentia11k patients are")
    ap.add_argument("--gate-ckpt", type=Path, default=Path("checkpoints/quality_gate.pt"))
    ap.add_argument("--beat-ckpt", type=Path, default=BC.BEAT_CKPT)
    ap.add_argument("--limit", type=int, default=0, help="the first this many of its patients only (0: all)")
    ap.add_argument("--workers", type=int, default=max(1, min(4, (os.cpu_count() or 2) - 1)))
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args(argv)
    if not a.results.exists():
        print(f"no {a.results}: run experiments/gap_search_eval.py first")
        return 1
    for p, what in ((a.gate_ckpt, "quality gate"), (a.beat_ckpt, "beat model")):
        if not p.exists():
            print(f"no {what} at {p}")
            return 1
    res = json.loads(a.results.read_text())
    names = list(res.get("icentia_new", []))[:a.limit or None]
    kept = {k: r.get("gap_search", {}).get("record") for k, r in res.get("records", {}).items()}
    if not names:
        print(f"no new patients in {a.results}")
        return 1
    if a.workers > 1:
        os.environ.setdefault("OMP_NUM_THREADS", "1")
    t0 = time.time()
    print(f"  gap_search_eval.py's new patients: {len(names)}; {a.workers} workers", flush=True)
    per, notes = {}, []
    run_jobs([(TAG, DS, f"{p}_s00", a.extra, a.gate_ckpt, a.beat_ckpt) for p in names], a.workers, per, notes, t0)
    lines = report_lines(per, kept, notes)
    print("\nWHY THE SEARCH LEARNT NO BEAT AT AN INTERVAL: A TOO FEW BEATS NEAR IT, B BEATS NEAR IT NOT ALIKE THE "
          "PATCH-ON BEAT, C NEITHER\n" + "\n".join(lines))
    a.out.mkdir(parents=True, exist_ok=True)
    path = a.out / OUT_FILE
    keep = {n: {k: v for k, v in r.items() if k != "strips"} for n, r in per.items()}
    result = {"lines": lines, "records": keep, "notes": notes, "pictures": []}
    path.write_text(json.dumps(result, indent=1, default=float))           # kept even if the drawing fails
    result["pictures"] = draw(chosen(per), a.out)
    path.write_text(json.dumps(result, indent=1, default=float))
    print(f"\n{time.time() - t0:.0f} s; results in {path}; pictures: {', '.join(result['pictures']) or 'none'}",
          flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
