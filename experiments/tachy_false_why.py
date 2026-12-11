"""Why the app's tachycardia alerts on the new patients are false (tachy_rules_eval.py's bar F failed: 3.81 per 24 h,
the bar 0.5): each false one sorted by cause, with pictures.

    caffeinate -i python experiments/tachy_false_why.py            # every false alert on the new patients
    python experiments/tachy_false_why.py --records 3              # a quick look

Reads checkpoints/tachy_rules/tachy_rules_eval.json: which of the new Icentia11k patients had false tachycardia
alerts (the app today with the beat model check, bar F's) and when. Runs each of those records again exactly as
tachy_rules_eval.record_job ran it (now_p), keeping the beats the app counted in the 40 s window that set off each
false alert (carry_recheck_eval.version_run's looks). The re-run must give the same false alerts (A); a difference is
reported, and only the alerts both runs gave are sorted.

The sorting, fixed before looking, in this order, in each false alert's window. Beats match within 150 ms (EC57,
rate_alert_why.TOL); rates are held 30 s, the rule's (rate_engine.held_rates_for). EXTRA: a beat the app counted
that no labelled beat matches.
    labels fast  the labelled beats too hold 180 bpm or more: a fast stretch the labels show as well; the alert is
                 false only by its time (the labelled alert more than 30 s away, or the labels' episode already open)
    beats        2+ EXTRA, most of them shaped as the patient's QRS (correlation 0.90 or more, beat_match.CAL_MATCH,
                 with the QRS template learnt at patch-on): beats the labels lack; the app may be right. Shape comes
                 first: a beat the labels skipped can sit where a T wave would
    T waves      2+ EXTRA, most of them 150 to 450 ms after a labelled beat (rate_alert_why's rule): T waves counted
    noise        2+ EXTRA otherwise: noise or artifact counted as beats
    other        the rest
With no template learnt, beats is not judged: the alert goes to T waves, noise or other.

Reported with each: record, time, the rates held on the labels and on the app's beats, the gate's mean P(usable) over
the window, the patch-on QRS size (small: under SMALL_MV, 0.5 mV; in rate_vote_eval.py's run 63% of the bradycardia
and pause false alerts came from such patients). By cause: how many, per 24 h of the new patients' hours, from how
many patients.

Expected, written before looking: most are counting errors of the app, T waves or noise counted as beats, from a few
patients; few are beats the labels lack. Which cause leads says where a fix would be looked for: nothing in the app
changes without approval.

Reads only (the records tachy_rules_eval.py fetched, --extra); writes checkpoints/tachy_rules/why/ (OUT_FILE and the
pictures). The test split is never read: the new patients have none.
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
import carry_recheck_eval as G  # noqa: E402
import rate_alert_why as W  # noqa: E402
import rate_vote_eval as V  # noqa: E402
import tachy_rules_eval as TR  # noqa: E402

from munji_ai import config as C  # noqa: E402

FS = C.TARGET_FS
OURS, CHECK = BC.OURS, BC.CHECK
TAG, DS = "icentia_new", "icentia11k"                      # bar F's records
RESULTS = TR.OUT / TR.OUT_FILE
CAUSES = ("labels fast", "beats", "T waves", "noise", "other")
SMALL_MV = 0.5
PER_PAGE, MAX_PAGES = 6, 10
OUT = TR.OUT / "why"
OUT_FILE = "tachy_false_why.json"


# ------------------------------------------------------------------ the false alerts
def false_by_record(res: dict, tag: str = TAG) -> dict:
    """{record key: [time in s]}: the records of tag with false tachycardia alerts (CHECK's) in tachy_rules_eval's
    results."""
    return {k: sorted(float(t) for t in r["false"][CHECK]) for k, r in sorted(res["records"].items())
            if k.startswith(tag + "/") and r["false"][CHECK]}


def window(x: np.ndarray, ann: np.ndarray, app: np.ndarray, tpl, size) -> dict:
    """One false alert's 40 s window x, its labelled beats ann and the beats the app counted (positions in x): the
    rates held 30 s on each, the EXTRA beats, those 150 to 450 ms after a labelled beat, those shaped as the template
    (of those it can judge; None without a template), and the sort's inputs."""
    from munji_ai.eval.eval_rules_holter import reference_report
    from munji_ai.rules import beat_match as bm
    from munji_ai.rules import rate_engine as R

    ann, app = np.sort(np.asarray(ann, np.int64)), np.sort(np.asarray(app, np.int64))
    extra = app[~W.near(app, ann)]
    after = np.array([bool(np.any((e - ann >= W.T_FROM) & (e - ann <= W.T_TO))) for e in extra], bool)
    like = judged = None
    if tpl is not None and extra.size:
        p, ext = bm.beat_windows(x, extra, FS)
        judged = int(p.size)
        like = int(np.sum(bm.best_corr(ext, np.asarray(tpl.waveform, float)) >= bm.CAL_MATCH)) if p.size else 0
    app_bpm = R.held_rates_for(np.diff(app) / FS, C.NOTIFY_SUSTAIN_SEC)[1] if app.size > 1 else float("nan")
    return {"labelled": int(ann.size), "counted": int(app.size), "extra": int(extra.size), "extra_t": int(after.sum()),
            "extra_like": like, "extra_judged": judged,
            "lab_bpm": float(reference_report(ann, 0, len(x)).fast_sustained_bpm), "app_bpm": float(app_bpm),
            "size_mv": float(size) if size is not None else float("nan"), "extras": extra}


def sort_false(d: dict) -> str:
    """The cause (docstring), in its order."""
    if np.isfinite(d["lab_bpm"]) and d["lab_bpm"] >= C.NOTIFY_TACHY_URGENT_BPM:
        return "labels fast"
    if d["extra"] < 2:
        return "other"
    if d["extra_judged"] and 2 * d["extra_like"] > d["extra_judged"]:
        return "beats"
    if 2 * d["extra_t"] > d["extra"]:
        return "T waves"
    return "noise"


def gate_mean(p5, s: int, win: int) -> float:
    """The gate's mean P(usable) over the 5 s blocks of [s, s + win), as gate_rule_eval.usable reads them (nan without
    a gate)."""
    if p5 is None:
        return float("nan")
    blk = C.window_samples("quality")
    seg = np.asarray(p5)[s // blk:(s + win) // blk]
    return float(seg.mean()) if seg.size else float("nan")


# ------------------------------------------------------------------ one record
def why_job(args: tuple) -> tuple:
    """One record run again as tachy_rules_eval.record_job runs it, with a look at each of the earlier run's false
    alerts: (key, the re-run's false alerts, each earlier one sorted (None when the re-run did not give it), the
    pictures' data, note)."""
    key, raw, gate_ckpt, beat_ckpt, times = args
    name = key.split("/", 1)[1]
    try:
        from munji_ai.data import template_pairs as TP
        from munji_ai.eval import eval_rules_holter as H

        sig, beats, skip = W.load(name, raw, DS)
        beats = np.sort(np.asarray(beats, np.int64))
        valid = ~H.missing_mask(DS, name, raw, len(sig))
        tpl, wide, pw = CF.learnt(sig, TP.TEMPLATE_SEARCH_SEC)
        size = TP.patient_qrs_mv(wide, FS)
        p5 = BC.RG.gate_blocks(gate_ckpt, sig)
        bm, covered, errors = BC.beat_model_beats(sig, p5, valid, BC.segmenter(beat_ckpt))
        win = int(C.RULES_WINDOW_SEC * FS)
        ends = [int(round(t * FS)) for t in times]
        V.set_version(TR.BASE)                                   # the app today: no vote, no second search
        run = G.version_run(sig, beats, skip, p5, bm, covered, pw, tpl, looks=[(e - win, e - 1) for e in ends])
        again = TR.tachy_alerts(sig, beats, run, size)["false"][CHECK]
        rows, pictures = [], []
        for t, e, seen in zip(times, ends, run["looked"]):
            if seen is None or not any(abs(t - u) < 1e-6 for u in again):
                rows.append(None)
                continue
            s = e - win
            ann = beats[(beats >= s) & (beats < e)] - s
            app = np.asarray([p for p in seen["peaks"] if s <= p < e], np.int64) - s
            d = window(sig[s:e], ann, app, tpl, size)
            extras = d.pop("extras")
            row = {"record": name, "t": float(t), "cause": sort_false(d), "gate_p": gate_mean(p5, s, win),
                   "template": tpl is not None, **d}
            rows.append(row)
            pictures.append({"x": sig[s:e].astype(np.float32), "ann": ann, "app": app, "extra": extras,
                             "start": s / FS, "row": row})
        return key, {"again": [float(u) for u in again], "rows": rows, "errors": list(errors)}, pictures, ""
    except Exception as e:                                       # report, do not stop the run
        return key, None, [], f"{type(e).__name__}: {e}"
    finally:
        V.restore()


def run_jobs(jobs: list, workers: int, log=print) -> list:
    """[why_job's result] over jobs (in workers processes), in the order they end."""
    import tachy_false_why as M                                # by module name, so spawned workers find it

    t0 = time.time()
    if workers <= 1:
        results = map(M.why_job, jobs)
    else:
        import multiprocessing
        from concurrent.futures import ProcessPoolExecutor, as_completed

        ex = ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"))
        results = (f.result() for f in as_completed([ex.submit(M.why_job, j) for j in jobs]))
    out = []
    for i, r in enumerate(results):
        out.append(r)
        log(f"  {i + 1}/{len(jobs)}  {r[0]}  {time.time() - t0:.0f} s" + (f"  ({r[-1]})" if r[-1] else ""), flush=True)
    if workers > 1:
        ex.shutdown()
    return out


# ------------------------------------------------------------------ the report
def _hms(t: float) -> str:
    h, r = divmod(int(t), 3600)
    return f"{h:02d}:{r // 60:02d}:{r % 60:02d}"


def report(todo: dict, done: dict, notes: list, hours: float) -> tuple:
    """(lines, rows): bar A (the re-run gives the earlier false alerts), then the causes."""
    before = sum(len(v) for v in todo.values())
    again = sum(len(r["again"]) for r in done.values())
    same = sum(sum(x is not None for x in r["rows"]) for r in done.values())
    differ = [k for k, r in done.items() if sorted(r["again"]) != sorted(todo[k])]
    errors = sum(len(r["errors"]) for r in done.values())
    ok = not notes and not differ and not errors and len(done) == len(todo)
    lines = [f"A. records run again: {len(done)} of {len(todo)}; false tachycardia alerts {again}, the earlier run's "
             f"{before}, sorted (both runs gave them) {same}; records that differ {len(differ)}"
             + (f" ({', '.join(differ[:5])})" if differ else "") + f"; beat model errors {errors}"
             + ("   ok" if ok else "   DIFFERENT") + (f" ({'; '.join(notes[:3])})" if notes else "")]
    rows = [x for _, r in sorted(done.items()) for x in r["rows"] if x is not None]
    pats = Counter(r["record"] for r in rows)
    lines.append(f"the false alerts sorted: {len(rows)} in {hours:.0f} h of the new patients "
                 f"({24 * len(rows) / hours if hours else float('nan'):.2f} per 24 h), from {len(pats)} patients; "
                 f"most from one: {max(pats.values()) if pats else 0}")

    def med(some: list, key: str) -> float:
        v = np.asarray([r[key] for r in some], float)
        return float(np.median(v[np.isfinite(v)])) if np.isfinite(v).any() else float("nan")

    for c in CAUSES:
        some = [r for r in rows if r["cause"] == c]
        if not some:
            continue
        small = sum(np.isfinite(r["size_mv"]) and r["size_mv"] < SMALL_MV for r in some)
        lines.append(f"  {c}: {len(some)} ({100 * len(some) / len(rows):.0f}%, {24 * len(some) / hours:.2f} per 24 h) "
                     f"from {len({r['record'] for r in some})} patients; small QRS (under {SMALL_MV:g} mV) {small}; "
                     f"rate held on the labels / the app's beats (median) {med(some, 'lab_bpm'):.0f} / "
                     f"{med(some, 'app_bpm'):.0f} bpm; extra beats (median) {med(some, 'extra'):.0f}; gate P (median) "
                     f"{med(some, 'gate_p'):.2f}")
    lines.append(f"  no template learnt (beats not judged): {sum(not r['template'] for r in rows)}")
    most = [f"{p} {n} {dict(Counter(r['cause'] for r in rows if r['record'] == p))}" for p, n in pats.most_common(5)]
    lines.append("  the patients with most: " + ("; ".join(most) or "none"))
    if rows:
        lead = Counter(r["cause"] for r in rows).most_common(1)[0]
        lines.append(f"-> the leading cause: {lead[0]}, {lead[1]} of {len(rows)}; nothing in the app changes without "
                     "approval")
    return lines, rows


# ------------------------------------------------------------------ the pictures
def draw(pictures: list, out: Path) -> list:
    """PER_PAGE windows to a file (at most MAX_PAGES), by cause: each false alert's 40 s window and a close-up of 6 s
    around its EXTRA beats; the labelled beats under the trace, the app's above it, the EXTRA ones marked red."""
    order = {c: i for i, c in enumerate(CAUSES)}
    pictures = sorted(pictures, key=lambda p: (order[p["row"]["cause"]], p["row"]["record"], p["row"]["t"]))
    if not pictures:
        return []
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    colours = {"trace": "#333333", "ann": "#0072B2", "app": "#E69F00", "extra": "#D55E00"}
    out.mkdir(parents=True, exist_ok=True)
    files = []
    for page in range(0, min(len(pictures), PER_PAGE * MAX_PAGES), PER_PAGE):
        part = pictures[page:page + PER_PAGE]
        fig, axes = plt.subplots(len(part), 2, figsize=(15, 2.6 * len(part) + 0.7), squeeze=False,
                                 gridspec_kw={"width_ratios": [3, 1]})
        for row, p in zip(axes, part):
            x, r = np.asarray(p["x"], float), p["row"]
            ex = np.asarray(p["extra"], np.int64)
            mid = int(np.median(ex)) if ex.size else len(x) // 2
            mid = min(max(mid, 3 * FS), len(x) - 3 * FS)
            for ax, (lo, hi) in zip(row, ((0, len(x)), (mid - 3 * FS, mid + 3 * FS))):
                k = np.arange(lo, hi)
                ax.plot(p["start"] + k / FS, x[lo:hi], color=colours["trace"], lw=0.7)
                top, bot = float(np.max(x[lo:hi])), float(np.min(x[lo:hi]))
                h = max(top - bot, 1e-6)
                for key, y0 in (("ann", bot - 0.12 * h), ("app", top + 0.04 * h), ("extra", top + 0.14 * h)):
                    m = np.asarray(p[key], float)
                    m = m[(m >= lo) & (m < hi)]
                    ax.vlines(p["start"] + m / FS, y0, y0 + 0.08 * h, color=colours[key], lw=1.4)
                ax.set_ylim(bot - 0.2 * h, top + 0.3 * h)
                ax.set_ylabel("mV", fontsize=8)
                ax.tick_params(labelsize=7)
            row[0].set_title(f"{r['record']} at {_hms(r['t'])}: {r['cause'].upper()}; held 30 s {r['lab_bpm']:.0f} bpm "
                             f"on the labels, {r['app_bpm']:.0f} on the app's beats; {r['extra']} extra "
                             f"({r['extra_t']} at T, {r['extra_like']} QRS-shaped of {r['extra_judged']}); gate P "
                             f"{r['gate_p']:.2f}; QRS {r['size_mv']:.2f} mV", fontsize=8, loc="left")
            row[1].set_title("6 s close-up", fontsize=8, loc="left")
        for ax in axes[-1]:
            ax.set_xlabel("s in the record", fontsize=8)
        fig.legend([Line2D([], [], color=colours[k], lw=2) for k in ("ann", "app", "extra")],
                   ["labelled beats", "the app's beats", "the app's beats no label matches"], loc="lower center",
                   fontsize=8, ncol=3, frameon=False)
        fig.tight_layout(rect=(0, 0.05, 1, 1))
        path = out / f"tachy_false_{page // PER_PAGE + 1}.png"
        fig.savefig(path, dpi=110)
        plt.close(fig)
        files.append(str(path))
    return files


# ------------------------------------------------------------------ running
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=Path, default=RESULTS, help="tachy_rules_eval.py's results")
    ap.add_argument("--extra", type=Path, default=BM.EXTRA, help="where tachy_rules_eval.py fetched the new patients")
    ap.add_argument("--gate-ckpt", type=Path, default=Path("checkpoints/quality_gate.pt"))
    ap.add_argument("--beat-ckpt", type=Path, default=BC.BEAT_CKPT)
    ap.add_argument("--records", type=int, default=None, help="the first N records only: a quick look")
    ap.add_argument("--workers", type=int, default=max(1, min(4, (os.cpu_count() or 2) - 1)))
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args(argv)

    if not a.results.exists():
        print(f"no {a.results}: run tachy_rules_eval.py first")
        return 1
    for p, what in ((a.gate_ckpt, "quality gate"), (a.beat_ckpt, "beat model")):
        if not p.exists():
            print(f"no {what} at {p}")
            return 1
    res = json.loads(a.results.read_text())
    todo = false_by_record(res)
    if a.records is not None:
        todo = dict(list(todo.items())[:a.records])
    hours = sum(r["hours"] for k, r in res["records"].items() if k.startswith(TAG + "/"))
    print(f"  {sum(len(v) for v in todo.values())} false tachycardia alerts in {len(todo)} records of the new "
          f"patients ({hours:.0f} h)", flush=True)
    if a.workers > 1:
        os.environ.setdefault("OMP_NUM_THREADS", "1")
    t0 = time.time()
    done, pictures, notes = {}, [], []
    for key, r, pics, note in run_jobs([(k, a.extra, a.gate_ckpt, a.beat_ckpt, v) for k, v in todo.items()],
                                       a.workers):
        if r is None:
            notes.append(f"{key}: {note}")
        else:
            done[key] = r
            pictures += pics
    lines, rows = report(todo, done, notes, hours)
    print("\nWHY THE TACHYCARDIA ALERTS ON THE NEW PATIENTS ARE FALSE\n" + "\n".join(lines), flush=True)
    files = draw(pictures, a.out)
    a.out.mkdir(parents=True, exist_ok=True)
    path = a.out / OUT_FILE
    path.write_text(json.dumps({"lines": lines, "rows": rows, "records": done, "notes": notes, "pictures": files},
                               indent=1, default=float))
    print(f"\n{time.time() - t0:.0f} s; results in {path}" + (f"; pictures: {len(files)} in {a.out}" if files else ""),
          flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
