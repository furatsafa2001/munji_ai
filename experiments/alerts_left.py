"""What is behind the rate alerts still wrong: the labelled pauses ours misses, and the false alerts the beat
model check leaves. It reads only: it changes nothing and judges nothing.

    caffeinate -i python experiments/alerts_left.py
    python experiments/alerts_left.py --icentia 5 --edb 2 --fantasia 1 --nsrdb 1    # a quick look

Why. beat_check_more.py passed on 3 Dec 2026 and left two questions.
  1. Ours matches 47 of the 282 labelled pauses and asystoles of the new Icentia11k patients, and 3 of 21 on EDB.
     Real pauses missed would be a safety problem; labels on beats nobody marked, or on noise, would not be.
  2. With the check, the new Icentia11k patients still have 94.8 false alerts per 24 h. The check cut the false
     brady alerts by a quarter, the false pauses by 6%.

The records. Those of beat_check_more.py with something to explain, by its results file: a labelled brady or
absence alert ours did not match (question 1), or a false brady or absence alert the check left (question 2;
only these records run the beat model). For question 1 also every train and val NSRDB record: its labelled
pauses were never sorted. No test split. Without the results file, every record of beat_check_more.py.
Each record runs as beat_check_more.py runs it: the gate as deployed, leads on, the same windows.

The sorting. rate_alert_why.py's, set before looking there; the parts marked "new" are set here, before looking.
  1. A labelled alert ours does not match (no ours alert of its family within 30 s), in its 40 s window:
     absence: the longest labelled gap, trimmed as the engine trims
       quiet       peak to peak under 0.5 mV: a real pause or asystole
       unlabelled  an engine beat inside it of at least half the patient's QRS: beats nobody labelled
       noise       otherwise
       new, why ours sent nothing for a quiet one:
         counted   ours counted a deflection inside the gap (its size is kept: a P wave is about 0.1 to 0.3 mV)
         nearby    ours sent an absence alert within 60 s (timing)
         other
     brady:
       unlabelled  2+ engine beats with no label, of at least half the patient's QRS: beats nobody labelled
       labelled    otherwise; new, why ours sent nothing:
         gate      the quality gate held the window (rate alerts wait for readable signal, by design)
         T waves   2+ engine beats with no label, most of them 150 to 450 ms after a labelled beat
         extra     2+ engine beats with no label, otherwise
         nearby    ours sent a brady alert within 60 s (timing)
         other
  2. A false alert the check leaves (brady or absence, no labelled alert of its family within 30 s), in its 40 s
     window: rate_alert_why's cause (floor, half size, missed, other) and, new, why the check let it pass:
       not covered        the beat model did not cover the window whole (the gate at the morphology line, or no
                          signal), so the check could not act
       under the floor    most of the labelled beats ours missed there are 0.15 mV or less: no detector may
                          count them (EC13), the signal itself is too small
       beat model missed  one or more labelled beats ours missed there are over the floor and the beat model
                          missed them too
       other
Pictures: every quiet absence and every "labelled" brady ours does not match (up to PICS_SAFETY a source), and
up to PICS_LEFT of each "why" of question 2, spread over patients. The ECG; the labels in green; ours's beats in
red; the beat model's in blue.

Writes checkpoints/beat_check/alerts_left/ (alerts_left.json and the pictures).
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

import beat_check_eval as BC  # noqa: E402
import beat_check_more as BM  # noqa: E402

from munji_ai import config as C  # noqa: E402

FS = C.TARGET_FS
OURS, CHECK = BC.OURS, BC.CHECK
FAMILIES = ("brady", "absence")
OUT = Path("checkpoints/beat_check/alerts_left")
OUT_FILE = "alerts_left.json"
RESULTS = BC.OUT / BM.OUT_FILE
NEARBY_SEC = 60.0
PICS_SAFETY, PICS_LEFT, PER_PAGE = 48, 8, 8
SOURCES = (("icentia_new", "Icentia11k, new patients"), ("edb", "EDB"), ("fantasia", "Fantasia"), ("nsrdb", "NSRDB"))
WHYS = ("not covered", "under the floor", "beat model missed", "other")


# ------------------------------------------------------------------ the sorting (pure, so it can be tested)
def nearby(t: float, fam: str, alerts: list, sec: float = NEARBY_SEC) -> bool:
    return any(f == fam and abs(t - t2) <= sec for t2, f, *_ in alerts)


def trimmed_gap(gap: list, n: int) -> tuple:
    """The labelled gap [a, b) trimmed of the T wave before it and the P wave after it, as the engine trims
    (window edges are not trimmed)."""
    a, b = int(gap[0]), int(gap[1])
    a2 = a + (BC.W.AFTER if a > 0 else 0)
    b2 = b - (BC.W.BEFORE if b < n - 1 else 0)
    return (a2, b2) if b2 > a2 else (a, b)


def why_quiet(inside: int, near_alert: bool) -> str:
    if inside:
        return "counted"
    return "nearby" if near_alert else "other"


def why_brady(gate_ok: bool, extra: int, extra_t: int, near_alert: bool) -> str:
    if not gate_ok:
        return "gate"
    if extra >= 2:
        return "T waves" if 2 * extra_t > extra else "extra"
    return "nearby" if near_alert else "other"


def why_left(whole: bool, missed_amp, bm_hit) -> str:
    """Why the check let a false alert pass. missed_amp: the sizes (mV) of the labelled beats ours missed in the
    window; bm_hit: whether the beat model found each of them."""
    amp, hit = np.asarray(missed_amp, float), np.asarray(bm_hit, bool)
    if not whole:
        return "not covered"
    under = amp <= C.QRS_MIN_AMP_MV
    if amp.size and 2 * int(under.sum()) > amp.size:
        return "under the floor"
    if np.any(~hit & ~under):
        return "beat model missed"
    return "other"


# ------------------------------------------------------------------ one record
def record_job(args: tuple) -> tuple:
    """One record: the labelled alerts ours does not match, and the false alerts the check leaves, each sorted."""
    tag, ds, name, raw, gate_ckpt, beat_ckpt, with_bm = args
    try:
        from munji_ai.data import template_pairs as TP
        from munji_ai.eval import eval_rules_holter as H
        from munji_ai.rules.rate_engine import detect_beats, qrs_amplitudes_mv

        import gate_rule_eval as G

        sig, beats, skip = BC.W.load(name, raw, ds)
        valid = ~H.missing_mask(ds, name, raw, len(sig))
        _, wide = TP.templates_from_signal(sig, FS, (), TP.TEMPLATE_SEARCH_SEC)
        size = TP.patient_qrs_mv(wide, FS)
        p5 = BC.RG.gate_blocks(gate_ckpt, sig)
        if with_bm:
            bm, covered, errors = BC.beat_model_beats(sig, p5, valid, BC.segmenter(beat_ckpt))
        else:
            bm, covered, errors = np.zeros(0, np.int64), np.zeros(len(sig), bool), []
        run = BC.alert_run(sig, beats, skip, p5, bm, covered)
        ours, chk, ref = run["eng"][OURS], run["eng"][CHECK], run["ref"]
        win = int(C.RULES_WINDOW_SEC * FS)
        cov = np.concatenate([[0], np.cumsum(~np.asarray(covered, bool))])
        bm = np.sort(np.asarray(bm, np.int64))

        def cut(t):
            e = int(round(t * FS))
            s = max(0, e - win)
            return s, e, sig[s:e], beats[(beats >= s) & (beats < e)] - s

        def ints(a):
            return [int(v) for v in np.asarray(a).ravel()]

        missed = []
        for t, fam in ref:
            if fam not in FAMILIES or BC.W.matched(t, fam, ours):
                continue
            s, e, x, ann = cut(t)
            kept = np.asarray(detect_beats(x, FS)[0], np.int64)
            g = BC.W.reference_gap(x, ann, size)
            cls = BC.W.sort_reference(fam, g)
            item = {"t": t, "family": fam, "class": cls, "start": int(s), "gap_sec": g["gap_sec"], "ptp": g["ptp"],
                    "labels": ints(ann), "ours": ints(kept)}
            if fam == "absence":
                a, b = trimmed_gap(g["gap"], len(x))
                inside = kept[(kept > a) & (kept < b)]
                item["inside_mv"] = [float(v) for v in qrs_amplitudes_mv(x, inside, FS)] if inside.size else []
                if cls == "quiet":
                    item["why"] = why_quiet(int(inside.size), nearby(t, fam, ours))
            else:
                d = BC.W.engine_window(x, ann)
                ok = G.usable(p5, s, win)["mean"] if p5 is not None else True
                item.update(extra=d["extra"], extra_t=d["extra_t"], gate_ok=bool(ok))
                if cls == "labelled":
                    item["why"] = why_brady(bool(ok), d["extra"], d["extra_t"], nearby(t, fam, ours))
            missed.append(item)

        left = []
        for t, fam in (chk if with_bm else []):
            if fam not in FAMILIES or BC.W.matched(t, fam, ref):
                continue
            s, e, x, ann = cut(t)
            d = BC.W.engine_window(x, ann)
            kept = d.pop("beats")
            lost = ann[~BC.W.near(ann, kept)]
            amp = qrs_amplitudes_mv(x, lost, FS) if lost.size else np.zeros(0)
            inside = bm[(bm >= s) & (bm < e)] - s
            hit = BC.W.near(lost, inside)
            whole = bool(cov[e] - cov[s] == 0)
            left.append({"t": t, "family": fam, "cause": BC.W.sort_engine(fam, d),
                         "why": why_left(whole, amp, hit), "whole": whole, "start": int(s),
                         "missed": int(lost.size), "under_floor": int(np.sum(np.asarray(amp) <= C.QRS_MIN_AMP_MV)),
                         "bm_missed": int(np.sum(~hit & (np.asarray(amp) > C.QRS_MIN_AMP_MV))),
                         "labels": ints(ann), "ours": ints(kept), "bm": ints(inside)})
        out = {"hours": run["used"] * C.RULES_STRIDE_SEC / 3600.0, "size_mv": size, "with_bm": bool(with_bm),
               "labelled": dict(Counter(f for _, f in ref if f in FAMILIES)),
               "matched": dict(Counter(f for t, f in ref if f in FAMILIES and BC.W.matched(t, f, ours))),
               "left_n": dict(Counter(f for t, f in chk if f in FAMILIES and not BC.W.matched(t, f, ref)))
               if with_bm else {}, "missed": missed, "left": left, "errors": errors}
        return tag, name, out, ""
    except Exception as e:                                       # report, do not stop the run
        return tag, name, None, f"{type(e).__name__}: {e}"


def run_jobs(jobs: list, workers: int, per: dict, notes: list, t0: float) -> None:
    import alerts_left as M                                  # by module name, so spawned workers find it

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


# ------------------------------------------------------------------ which records
def to_explain(results: dict) -> dict:
    """{tag/name: runs the beat model}: the records of beat_check_more.py with something to explain."""
    out = {}
    for key, r in results.get("records", {}).items():
        if not key.startswith(("icentia_new/", "edb/", "fantasia/")):
            continue
        q1 = any(r["labelled"].get(f, 0) > r["cand"][OURS]["caught"].get(f, 0) for f in FAMILIES)
        q2 = any(r["cand"][CHECK]["false"].get(f, 0) > 0 for f in FAMILIES)
        if q1 or q2:
            out[key] = bool(q2)
    return out


# ------------------------------------------------------------------ what it shows
def summary(per: dict) -> list:
    lines = ["1. LABELLED ALERTS OURS DOES NOT MATCH (are they real?)"]
    for tag, label in SOURCES:
        recs = [r for k, r in per.items() if k.startswith(tag + "/")]
        if not recs:
            continue
        h = sum(r["hours"] for r in recs)
        lines.append(f"{label}: {len(recs)} records, {h:.0f} h")
        for fam in FAMILIES:
            lab = sum(r["labelled"].get(fam, 0) for r in recs)
            mat = sum(r["matched"].get(fam, 0) for r in recs)
            items = [a for r in recs for a in r["missed"] if a["family"] == fam]
            cls = Counter(a["class"] for a in items)
            why = Counter(a.get("why") for a in items if "why" in a)
            lines.append(f"  {fam}: labelled {lab}, ours matched {mat}, not matched {len(items)}: "
                         + (", ".join(f"{k} {v}" for k, v in cls.most_common()) or "none")
                         + (f"   (why ours sent nothing for the "
                            f"{'quiet' if fam == 'absence' else 'labelled'} ones: "
                            + ", ".join(f"{k} {v}" for k, v in why.most_common()) + ")" if why else ""))
            if fam == "absence":
                sizes = [v for a in items if a.get("why") == "counted" for v in a["inside_mv"]]
                if sizes:
                    lines.append(f"    what ours counted inside quiet gaps: {len(sizes)} deflections, median "
                                 f"{np.median(sizes):.2f} mV (min {min(sizes):.2f}, max {max(sizes):.2f})")
    lines.append("2. FALSE ALERTS THE CHECK LEAVES (why it let them pass)")
    for tag, label in SOURCES:
        recs = {k: r for k, r in per.items() if k.startswith(tag + "/") and r["with_bm"]}
        if not recs:
            continue
        lines.append(f"{label}: {len(recs)} records with the beat model")
        for fam in FAMILIES:
            items = [a for r in recs.values() for a in r["left"] if a["family"] == fam]
            if not items:
                lines.append(f"  {fam}: none")
                continue
            why = Counter(a["why"] for a in items)
            cause = Counter(a["cause"] for a in items)
            lines.append(f"  {fam} {len(items)}: " + ", ".join(f"{k} {why.get(k, 0)}" for k in WHYS)
                         + "   cause: " + ", ".join(f"{k} {v}" for k, v in cause.most_common()))
        top = sorted(((len(r["left"]), k, r["size_mv"]) for k, r in recs.items()), reverse=True)[:5]
        top = [z for z in top if z[0]]
        if top:
            total = sum(len(r["left"]) for r in recs.values())
            lines.append("  most: " + "; ".join(f"{k.split('/', 1)[1]} {n} "
                                                 f"({'-' if s is None else format(s, '.2f')} mV)" for n, k, s in top)
                         + f"  ({sum(z[0] for z in top)} of {total})")
    return lines


def spread(items: list, n: int) -> list:
    """Up to n items, one patient at a time, so no patient fills the pictures."""
    by, order = defaultdict(list), []
    for it in items:
        by[it[0]].append(it)
    while len(order) < min(n, len(items)):
        for k in list(by):
            if by[k] and len(order) < n:
                order.append(by[k].pop(0))
    return order


def pictures(per: dict, raws: dict, out: Path) -> list:
    """The strips (see the docstring), PER_PAGE to a file."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    groups = defaultdict(list)
    for key, r in sorted(per.items()):
        tag = key.split("/", 1)[0]
        for a in r["missed"]:
            if (a["family"] == "absence" and a["class"] == "quiet") or (a["family"] == "brady"
                                                                       and a["class"] == "labelled"):
                groups[f"missed {tag} {a['family']} {a['class']}"].append((key, a, "missed"))
        for a in r["left"]:
            groups[f"left {a['family']} {a['why']}"].append((key, a, "left"))
    chosen = {g: spread(items, PICS_SAFETY if g.startswith("missed") else PICS_LEFT) for g, items in groups.items()}
    out.mkdir(parents=True, exist_ok=True)
    files, cache = [], {}
    win = int(C.RULES_WINDOW_SEC * FS)
    for g, items in sorted(chosen.items()):
        for page in range(0, len(items), PER_PAGE):
            part = items[page:page + PER_PAGE]
            fig, axes = plt.subplots(len(part), 1, figsize=(16, 2.2 * len(part)), squeeze=False)
            for ax, (key, a, what) in zip(axes[:, 0], part):
                tag, name = key.split("/", 1)
                if key not in cache:
                    ds = {"icentia_new": "icentia11k"}.get(tag, tag)
                    cache[key] = BC.W.load(name, raws[tag], ds)[0]
                x = cache[key][a["start"]:a["start"] + win]
                tt = np.arange(len(x)) / FS
                top, bot = float(np.max(x)), float(np.min(x))
                ax.plot(tt, x, lw=0.6, color="0.2")
                ax.vlines(np.asarray(a["labels"]) / FS, bot - 0.15, bot - 0.05, color="green", lw=1.2,
                          label="labels")
                ax.vlines(np.asarray(a["ours"]) / FS, top + 0.05, top + 0.15, color="red", lw=1.2, label="ours")
                if what == "left":
                    ax.vlines(np.asarray(a["bm"]) / FS, top + 0.2, top + 0.3, color="blue", lw=1.2,
                              label="beat model")
                    note = (f"{a['why']}; missed labels {a['missed']} (under the floor {a['under_floor']}, the beat "
                            f"model missed {a['bm_missed']} over it)")
                else:
                    note = f"{a['class']}" + (f", {a['why']}" if "why" in a else "")
                    if a["family"] == "absence":
                        note += f"; gap {a['gap_sec']:.1f} s, peak to peak {a['ptp']:.2f} mV"
                        if a["inside_mv"]:
                            note += ", ours counted " + ", ".join(f"{v:.2f}" for v in a["inside_mv"]) + " mV"
                    else:
                        note += f"; extra beats {a['extra']} (on T waves {a['extra_t']}), gate ok {a['gate_ok']}"
                size = per[key]["size_mv"]
                ax.set_title(f"{key} ({'-' if size is None else format(size, '.2f')} mV) at {a['t']:.0f} s, "
                             f"{a['family']}: {note}", fontsize=8, loc="left")
                ax.set_xlim(0, win / FS)
                ax.tick_params(labelsize=7)
            axes[0, 0].legend(fontsize=7, loc="upper right")
            axes[-1, 0].set_xlabel("s (the 40 s window ending at the alert)")
            f = out / (g.replace(" ", "_").replace(",", "") + f"_{page // PER_PAGE + 1}.png")
            fig.tight_layout()
            fig.savefig(f, dpi=110)
            plt.close(fig)
            files.append(str(f))
    return files


# ------------------------------------------------------------------ running
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", type=Path, default=C.RAW_DIR)
    ap.add_argument("--extra", type=Path, default=BM.EXTRA)
    ap.add_argument("--results", type=Path, default=RESULTS, help="beat_check_more.py's results file")
    ap.add_argument("--gate-ckpt", type=Path, default=Path("checkpoints/quality_gate.pt"))
    ap.add_argument("--beat-ckpt", type=Path, default=BC.BEAT_CKPT)
    ap.add_argument("--icentia", type=int, default=-1, help="new Icentia11k records (-1: all)")
    ap.add_argument("--edb", type=int, default=-1)
    ap.add_argument("--fantasia", type=int, default=-1)
    ap.add_argument("--nsrdb", type=int, default=-1, help="NSRDB train and val records (-1: all)")
    ap.add_argument("--no-pictures", action="store_true")
    ap.add_argument("--workers", type=int, default=max(1, min(4, (os.cpu_count() or 2) - 1)))
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args(argv)

    for p, what in ((a.gate_ckpt, "quality gate"), (a.beat_ckpt, "beat model")):
        if not p.exists():
            print(f"no {what} at {p}")
            return 1
    if a.results.exists():
        res = json.loads(a.results.read_text())
        want = to_explain(res)
        print(f"  from {a.results}: {len(want)} of {len(res.get('records', {}))} records have something to explain",
              flush=True)
    else:
        sel = json.loads((a.extra / "icentia11k" / BM.SELECTION_FILE).read_text())["accepted"] \
            if (a.extra / "icentia11k" / BM.SELECTION_FILE).exists() else []
        want = {f"icentia_new/{p}_s00": True for p in sel}
        for ds in ("edb", "fantasia"):
            try:
                want.update({f"{ds}/{n}": True for n in BM.records(ds, a.raw, set())[0]})
            except FileNotFoundError:
                pass
        print(f"  no {a.results}: every record of beat_check_more.py ({len(want)})", flush=True)
    try:
        nsr = BM.records("nsrdb", a.raw, set())[0]
    except FileNotFoundError:
        nsr = []
        print(f"  no nsrdb under {a.raw}: question 1 without it", flush=True)
    lim = {"icentia_new": a.icentia, "edb": a.edb, "fantasia": a.fantasia}
    raws = {"icentia_new": a.extra, "edb": a.raw, "fantasia": a.raw, "nsrdb": a.raw}
    jobs = []
    for tag, _ in SOURCES[:3]:
        keys = sorted(k for k in want if k.startswith(tag + "/"))
        keys = keys[:lim[tag]] if lim[tag] >= 0 else keys
        ds = {"icentia_new": "icentia11k"}.get(tag, tag)
        jobs += [(tag, ds, k.split("/", 1)[1], raws[tag], a.gate_ckpt, a.beat_ckpt, want[k]) for k in keys]
    nsr = nsr[:a.nsrdb] if a.nsrdb >= 0 else nsr
    jobs += [("nsrdb", "nsrdb", n, a.raw, a.gate_ckpt, a.beat_ckpt, False) for n in nsr]
    if a.workers > 1:
        os.environ.setdefault("OMP_NUM_THREADS", "1")
    print(f"  {len(jobs)} records ({sum(j[-1] for j in jobs)} with the beat model); {a.workers} workers", flush=True)
    t0 = time.time()
    per, notes = {}, []
    run_jobs(jobs, a.workers, per, notes, t0)
    lines = summary(per)
    print("\nWHAT IS BEHIND THE RATE ALERTS STILL WRONG\n" + "\n".join(lines))
    if notes:
        print("  records not run: " + "; ".join(notes))
    files = [] if a.no_pictures else pictures(per, raws, a.out)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / OUT_FILE).write_text(json.dumps({"lines": lines, "records": per, "notes": notes, "pictures": files},
                                             default=float))
    print(f"\n{time.time() - t0:.0f} s; {len(files)} pictures; results in {a.out / OUT_FILE}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
