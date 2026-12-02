"""Why the rate alerts and the labels disagree on Icentia11k: every alert sorted by cause, with pictures.

    python experiments/rate_alert_why.py                          # the 60 fresh patients of rate_gate_eval
    python experiments/rate_alert_why.py --records p00152_s00     # some of them

Reads checkpoints/rate_gate/rate_gate_eval.json (which patients, their patch-on QRS size). Runs the rate
engine as deployed ("now"; the gate held back 0.1% of windows, so it is left out) and "size05" (to find the
alerts it lost), window by window as eval_rules_holter does, keeping every alert's time.

Sorting, set before looking, applied in this order. Beats match within 150 ms (EC57).
  An engine alert with no labelled alert of its family within 30 s ("false"), in its 40 s window:
    absence or brady
      floor       2+ labelled beats the detector saw but the EC13 floor (0.15 mV) rejected
      half size   2+ labelled beats missed, their median QRS under half the found beats' median
      missed      2+ labelled beats missed, otherwise
      other
    tachy
      T waves     2+ engine beats with no label, most of them 150 to 450 ms after a labelled beat
      extra       2+ engine beats with no label, otherwise
      other
  A labelled alert (the same rules on the labelled beats), by what is behind it:
    absence: the longest labelled gap in its window, trimmed of the T wave before (0.45 s) and the P wave
    after (0.25 s), as the engine trims
      quiet       peak to peak under the engine's quiet line (0.5 mV): a real pause or asystole
      unlabelled  an engine beat inside, at least half the patient's QRS: a beat nobody labelled
      noise       otherwise
    brady or tachy
      unlabelled  2+ engine beats with no label in the window, at least half the patient's QRS
      labelled    otherwise
The sort names a cause; it changes no verdict.

Reads only; writes checkpoints/rate_gate/why/ (why.json and pictures). The test split is never read.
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

import rate_gate_eval as RG  # noqa: E402

from munji_ai import config as C  # noqa: E402

FS = C.TARGET_FS
OUT = Path("checkpoints/rate_gate/why")
TOL = int(round(0.15 * FS))                     # EC57 match window
T_FROM, T_TO = int(0.15 * FS), int(0.45 * FS)   # where a T wave sits after its beat
AFTER, BEFORE = int(0.45 * FS), int(0.25 * FS)  # gap trimming, as rate_engine.analyse
PER_CLASS = 6                                    # pictures per class


def near(a, b, tol: int = TOL) -> np.ndarray:
    """For every a, is there a b within tol samples."""
    a, b = np.asarray(a, np.int64), np.sort(np.asarray(b, np.int64))
    if a.size == 0:
        return np.zeros(0, bool)
    if b.size == 0:
        return np.zeros(a.size, bool)
    i = np.clip(np.searchsorted(b, a), 1, b.size)
    d = np.minimum(np.abs(a - b[i - 1]), np.abs(b[np.minimum(i, b.size - 1)] - a))
    return d <= tol


# ------------------------------------------------------------------ the sorting
def sort_engine(family: str, d: dict) -> str:
    if family in ("absence", "brady"):
        if d["floor"] >= 2:
            return "floor"
        if d["missed"] >= 2:
            small = (np.isfinite(d["qrs_missed"]) and np.isfinite(d["qrs_found"])
                     and d["qrs_missed"] < 0.5 * d["qrs_found"])
            return "half size" if small else "missed"
        return "other"
    if family == "tachy" and d["extra"] >= 2:
        return "T waves" if 2 * d["extra_t"] > d["extra"] else "extra"
    return "other"


def sort_reference(family: str, g: dict) -> str:
    if family == "absence":
        if np.isfinite(g["ptp"]) and g["ptp"] < C.ABSENCE_MAX_PTP_MV:
            return "quiet"
        return "unlabelled" if g["beats_inside"] >= 1 else "noise"
    return "unlabelled" if g["unlabelled"] >= 2 else "labelled"


# ------------------------------------------------------------------ one window
def engine_window(x: np.ndarray, ann: np.ndarray, ref_amp=None) -> dict:
    """The engine's beats against the labels in one window (positions within it)."""
    from munji_ai.rules.qrs_detect import detect_qrs
    from munji_ai.rules.rate_engine import detect_beats, qrs_amplitudes_mv

    kept = np.asarray(detect_beats(x, FS, ref_amp)[0], np.int64)
    raw = np.asarray(detect_qrs(x, FS), np.int64)
    hit = near(ann, kept)
    floor = (~hit) & near(ann, raw)
    extra = kept[~near(kept, ann)]
    after = np.array([bool(np.any((e - ann >= T_FROM) & (e - ann <= T_TO))) for e in extra], bool)

    def med(p):
        return float(np.median(qrs_amplitudes_mv(x, p, FS))) if len(p) else float("nan")

    return {"annotated": int(ann.size), "found": int(hit.sum()), "missed": int((~hit).sum()),
            "floor": int(floor.sum()), "extra": int(extra.size), "extra_t": int(after.sum()),
            "qrs_found": med(ann[hit]), "qrs_missed": med(ann[~hit]), "beats": kept}


def reference_gap(x: np.ndarray, ann: np.ndarray, size_mv) -> dict:
    """The longest labelled gap of a window (window edges count, as reference_report),
    trimmed as the engine trims: its length, peak to peak, and the engine beats
    inside it of at least half the patient's QRS."""
    from munji_ai.rules.rate_engine import detect_beats, qrs_amplitudes_mv

    edges = np.concatenate([[0], np.sort(ann), [len(x) - 1]])
    k = int(np.argmax(np.diff(edges)))
    a = edges[k] + (AFTER if k > 0 else 0)
    b = edges[k + 1] - (BEFORE if k + 1 < len(edges) - 1 else 0)
    inner = x[a:b] if b > a else x[edges[k]:edges[k + 1]]
    kept = np.asarray(detect_beats(x, FS)[0], np.int64)
    inside = kept[(kept > a) & (kept < b)]
    amp = qrs_amplitudes_mv(x, inside, FS) if inside.size else np.zeros(0)
    half = 0.5 * size_mv if size_mv is not None and np.isfinite(size_mv) else 0.0
    unl = kept[~near(kept, ann)]
    amp_u = qrs_amplitudes_mv(x, unl, FS) if unl.size else np.zeros(0)
    return {"gap_sec": float((edges[k + 1] - edges[k]) / FS), "ptp": float(np.ptp(inner)) if inner.size else float("nan"),
            "beats_inside": int(np.sum(np.asarray(amp) >= half)), "unlabelled": int(np.sum(np.asarray(amp_u) >= half)),
            "gap": [int(edges[k]), int(edges[k + 1])]}


# ------------------------------------------------------------------ one record
def load(name: str, raw: Path, ds: str = "icentia11k") -> tuple:
    from munji_ai.data.loader import load_record
    from munji_ai.eval import eval_rules_holter as H

    import patient_size_eval as PS

    rec = load_record(ds, name, raw, with_annotations=False)
    sig = np.asarray(rec.signal, float)
    beats = np.sort(H.annotated_beats(ds, name, raw, len(sig)))
    missing = H.missing_mask(ds, name, raw, len(sig)) | H.outside_annotation(beats, len(sig))
    drop, _ = H.dropout_gaps(beats, missing)
    skip = missing | drop | H.unannotated_mask(beats, len(sig), PS.UNANNOTATED_SEC)
    return sig, beats, skip


def alerts(sig: np.ndarray, beats: np.ndarray, skip: np.ndarray, ref_amp) -> tuple:
    """Engine and labelled alerts, window by window, as eval_rules_holter.evaluate_record (no gate)."""
    from munji_ai.decision.decision_layer import DecisionLayer
    from munji_ai.eval.eval_rules_holter import FAMILY_OF, reference_report
    from munji_ai.rules.rate_engine import RateReport, analyse

    win, step = int(C.RULES_WINDOW_SEC * FS), int(C.RULES_STRIDE_SEC * FS)
    cum = np.concatenate([[0], np.cumsum(skip)])
    dl_e, dl_r = DecisionLayer(), DecisionLayer()
    eng, ref, used = [], [], 0
    for s in range(0, len(sig) - win + 1, step):
        t = (s + win) / FS
        if cum[s + win] - cum[s]:
            for dl in (dl_e, dl_r):
                dl.on_rate(t, RateReport(), usable=True, lead_off=None, complete=False)
            continue
        used += 1
        e, r = analyse(sig[s:s + win], FS, ref_amp), reference_report(beats, s, s + win)
        eng += [(t, FAMILY_OF[a.kind], a.kind, a.severity) for a in dl_e.on_rate(t, e, usable=True, lead_off=None)
                if a.severity != "info"]
        ref += [(t, FAMILY_OF[a.kind], a.kind, a.severity) for a in dl_r.on_rate(t, r, usable=True, lead_off=None)
                if a.severity != "info"]
    return eng, ref, used * C.RULES_STRIDE_SEC / 3600.0


def matched(t: float, fam: str, others: list) -> bool:
    from munji_ai.eval.eval_rules_holter import MATCH_SEC

    return any(f == fam and abs(t - t2) <= MATCH_SEC for t2, f, *_ in others)


def record_job(args: tuple) -> tuple:
    name, raw, size = args
    try:
        sig, beats, skip = load(name, raw)
        win = int(C.RULES_WINDOW_SEC * FS)
        eng, ref, hours = alerts(sig, beats, skip, None)
        ref05 = RG.ref_of("size05", size)
        eng05 = alerts(sig, beats, skip, ref05)[0] if ref05 is not None else eng

        def window(t):
            e = int(round(t * FS))
            s = max(0, e - win)
            return s, sig[s:e], beats[(beats >= s) & (beats < e)] - s

        out_e = []
        for t, fam, kind, sev in eng:
            if matched(t, fam, ref):
                out_e.append({"t": t, "family": fam, "kind": kind, "severity": sev, "false": False})
                continue
            s, x, ann = window(t)
            d = engine_window(x, ann)
            d.pop("beats")
            out_e.append({"t": t, "family": fam, "kind": kind, "severity": sev, "false": True,
                          "class": sort_engine(fam, d), **d})
        out_r = []
        for t, fam, kind, sev in ref:
            s, x, ann = window(t)
            g = reference_gap(x, ann, size)
            out_r.append({"t": t, "family": fam, "kind": kind, "severity": sev,
                          "caught": matched(t, fam, eng), "caught05": matched(t, fam, eng05),
                          "class": sort_reference(fam, g), **g})
        return name, {"size_mv": size, "hours": hours, "engine": out_e, "reference": out_r}, ""
    except Exception as e:                                   # report, do not stop the run
        return name, None, f"{type(e).__name__}: {e}"


# ------------------------------------------------------------------ what it shows
def tally(per: dict) -> dict:
    """Counts by family and class: false engine alerts, labelled alerts (and the caught ones),
    and the alerts size05 lost."""
    t = {"false": defaultdict(Counter), "reference": defaultdict(Counter), "caught": defaultdict(Counter),
         "lost": defaultdict(Counter), "by_patient": [], "hours": 0.0}
    for name, r in per.items():
        t["hours"] += r["hours"]
        fe = [a for a in r["engine"] if a["false"]]
        for a in fe:
            t["false"][a["family"]][a["class"]] += 1
        for a in r["reference"]:
            t["reference"][a["family"]][a["class"]] += 1
            if a["caught"]:
                t["caught"][a["family"]][a["class"]] += 1
            if a["caught"] and not a["caught05"]:
                t["lost"][a["family"]][a["class"]] += 1
        t["by_patient"].append((len(fe), name, r["size_mv"], r["hours"], dict(Counter(a["class"] for a in fe))))
    t["by_patient"].sort(key=lambda z: (-z[0], z[1]))
    return t


def report(t: dict, n: int) -> list:
    def line(d):
        return "; ".join(f"{fam}: " + ", ".join(f"{k} {v}" for k, v in c.most_common()) for fam, c in sorted(d.items())) or "none"

    nf = sum(sum(c.values()) for c in t["false"].values())
    nr = sum(sum(c.values()) for c in t["reference"].values())
    nc = sum(sum(c.values()) for c in t["caught"].values())
    lines = [f"{n} patients, {t['hours']:.0f} h, the engine as deployed ('now')",
             f"Engine alerts with no labelled alert (false): {nf}",
             "  " + line(t["false"]),
             "  most (patient, patch-on QRS, false alerts, causes):"]
    for k, name, s, h, cls in t["by_patient"][:10]:
        if k:
            lines.append(f"    {name} {'-' if s is None else format(s, '.2f')} mV, {h:.1f} h: {k}  {cls}")
    lines += [f"Labelled alerts: {nr}, caught by the engine {nc}",
              "  all:    " + line(t["reference"]),
              "  caught: " + line(t["caught"]),
              "Alerts size05 lost (caught by 'now', not by size05): " + line(t["lost"])]
    return lines


def pictures(per: dict, raw: Path, out: Path) -> list:
    """Up to PER_CLASS strips per class (spread over patients), and every alert size05 lost."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pick = defaultdict(list)
    for name in sorted(per):
        r = per[name]
        for a in r["engine"]:
            if a["false"]:
                pick[f"false {a['family']} {a['class']}"].append((name, a, "engine"))
        for a in r["reference"]:
            pick[f"labelled {a['family']} {a['class']}"].append((name, a, "label"))
            if a["caught"] and not a["caught05"]:
                pick["lost by size05"].append((name, a, "label"))
    chosen = {}
    for cls, items in pick.items():
        by_rec, order = defaultdict(list), []
        for it in items:
            by_rec[it[0]].append(it)
        while len(order) < min(len(items), PER_CLASS if cls != "lost by size05" else 20):
            for rec in list(by_rec):
                if by_rec[rec] and len(order) < len(items):
                    order.append(by_rec[rec].pop(0))
        chosen[cls] = order[:PER_CLASS if cls != "lost by size05" else 20]
    out.mkdir(parents=True, exist_ok=True)
    cache, files = {}, []
    win = int(C.RULES_WINDOW_SEC * FS)
    from munji_ai.rules.rate_engine import detect_beats

    for cls, items in chosen.items():
        if not items:
            continue
        fig, axes = plt.subplots(len(items), 1, figsize=(16, 2.2 * len(items)), squeeze=False)
        for ax, (name, a, who) in zip(axes[:, 0], items):
            if name not in cache:
                cache[name] = load(name, raw)[:2]
            sig, beats = cache[name]
            e = int(round(a["t"] * FS))
            s = max(0, e - win)
            x = sig[s:e]
            tt = np.arange(len(x)) / FS
            ann = beats[(beats >= s) & (beats < e)] - s
            now = np.asarray(detect_beats(x, FS)[0], np.int64)
            ax.plot(tt, x, lw=0.6, color="0.2")
            top, bot = float(np.max(x)), float(np.min(x))
            ax.vlines(ann / FS, bot - 0.15, bot - 0.05, color="green", lw=1.2, label="labels")
            ax.vlines(now / FS, top + 0.05, top + 0.15, color="red", lw=1.2, label="engine ('now')")
            size = per[name]["size_mv"]
            if cls == "lost by size05" and size is not None:
                s05 = np.asarray(detect_beats(x, FS, RG.ref_of("size05", size))[0], np.int64)
                ax.vlines(s05 / FS, top + 0.2, top + 0.3, color="blue", lw=1.2, label="engine (size05)")
            extra = (f"; found {a['found']}/{a['annotated']}, missed QRS {a['qrs_missed']:.2f} mV, found "
                     f"{a['qrs_found']:.2f} mV" if who == "engine" else
                     f"; gap {a['gap_sec']:.1f} s, peak to peak {a['ptp']:.2f} mV")
            ax.set_title(f"{name} ({'-' if size is None else format(size, '.2f')} mV) at {a['t']:.0f} s: "
                         f"{a['kind']}{extra}", fontsize=8, loc="left")
            ax.set_xlim(0, win / FS)
            ax.tick_params(labelsize=7)
        axes[0, 0].legend(fontsize=7, loc="upper right")
        axes[-1, 0].set_xlabel("s (the 40 s window ending at the alert)")
        f = out / ("why_" + cls.replace(" ", "_") + ".png")
        fig.tight_layout()
        fig.savefig(f, dpi=110)
        plt.close(fig)
        files.append(str(f))
    return files


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", type=Path, default=C.RAW_DIR)
    ap.add_argument("--results", type=Path, default=RG.OUT / "rate_gate_eval.json")
    ap.add_argument("--records", nargs="+", default=None, help="some of the fresh patients (default: all)")
    ap.add_argument("--workers", type=int, default=max(1, min(4, (os.cpu_count() or 2) - 1)))
    ap.add_argument("--no-pictures", action="store_true")
    a = ap.parse_args(argv)

    if not a.results.exists():
        print(f"no {a.results}: run experiments/rate_gate_eval.py first")
        return 1
    res = json.loads(a.results.read_text())
    sizes = {k.split("/", 1)[1]: r["size_mv"] for k, r in res["holter"]["records"].items()
             if k.startswith("icentia11k/")}
    names = [n for n in res.get("fresh", []) if n in sizes]
    if a.records:
        bad = [n for n in a.records if n not in sizes]
        if bad:
            print(f"not among the fresh patients of {a.results}: {bad}")
            return 1
        names = [n for n in names if n in a.records]
    t0, per, notes = time.time(), {}, []
    jobs = [(n, a.raw, sizes[n]) for n in names]
    if a.workers <= 1:
        results = map(record_job, jobs)
    else:
        import multiprocessing

        import rate_alert_why as M                            # by module name, so spawned workers find it

        ex = ProcessPoolExecutor(max_workers=a.workers, mp_context=multiprocessing.get_context("spawn"))
        results = (f.result() for f in as_completed([ex.submit(M.record_job, j) for j in jobs]))
    for i, (name, r, note) in enumerate(results):
        if r is None:
            notes.append(f"{name}: {note}")
        else:
            per[name] = r
        print(f"  {i + 1}/{len(jobs)}  {name}  {time.time() - t0:.0f} s" + (f"  ({note})" if note else ""), flush=True)
    if a.workers > 1:
        ex.shutdown()
    t = tally(per)
    lines = report(t, len(per))
    files = [] if a.no_pictures else pictures(per, a.raw, OUT)
    print("\nWHY THE RATE ALERTS AND THE LABELS DISAGREE (Icentia11k, fresh patients)\n" + "\n".join(lines))
    if notes:
        print("  records not run: " + "; ".join(notes))
    if files:
        print(f"  pictures: {OUT}/ ({len(files)} files)")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "why.json").write_text(json.dumps({"lines": lines, "records": per}, indent=1, default=float))
    print(f"\n{time.time() - t0:.0f} s; results in {OUT / 'why.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
