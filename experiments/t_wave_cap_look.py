"""Look at the gaps the cap of experiments/t_wave_count.py adds a finding on with no labelled beat inside: real
pauses, or not?

    python experiments/t_wave_cap_look.py         # after t_wave_count.py, from its results: prints and draws

Why. experiments/t_wave_count.py (9 Dec 2026; 100 new Icentia11k patients, 113.7 h read): trimming 0.9 s after the
beat before a gap (its cap) in place of config.GAP_TRIM_AFTER_SEC (0.45 s) adds a pause or an asystole on 47 gaps.
39 have labelled beats inside (beats the detector missed: false); 8 have none, and the count calls them true. No
labelled beat is not yet a pause: Icentia11k leaves signal nobody could read unlabelled, and most of its labelled rate
alerts are no events (experiments/rate_alert_why.py), so the evaluations judge a labelled pause by the signal
(experiments/real_check.py). Its local check cannot judge these 8: its quiet test trims 0.45 s after the beat before,
as the engine does (rate_alert_why.AFTER), and the engine found 0.5 mV or more left in each of them with that trim. If
some are real pauses, the 0.45 s trim hides real pauses in daily life, and the cap's trade is more than a203l against
false findings.

What it does. It reads the count's results (no engine run): every finding the cap adds with no labelled beat inside,
whether t_end adds one on the same gap, and the gap's row (what is left at each trim, whether a beat ends the gap). It
loads each record as the count did (data.loader.load_record: the model path, 0.5 to 40 Hz) with its labels, and draws
each gap on two rows: from LOOK_BEFORE_SEC before the beat before it to LOOK_AFTER_SEC past its end, with every
labelled beat's symbol (Q for the labels config.BEAT_IGNORE_SYMBOLS keeps apart: in Icentia11k, a beat nobody could
classify), the gap and the trims (0.45 s and 0.9 s after the beat before; 0.25 s before the beat after); then the part
of the gap the engine reads now, on its own scale, with a bar of config.ABSENCE_MAX_PTP_MV (less than that left: a
quiet gap). It prints a line a gap. It judges nothing: the pictures are for a person to look at.

How a picture is read (fixed before looking):
  - a real pause: the signal readable before and after the gap, the labels up to it and after it; nothing in the gap
    shaped like the patient's QRS, at any size (P waves alone may stand there);
  - beats nobody labelled: the patient's QRS, maybe smaller, goes on through the gap near the rate before it;
  - noise: artifact in the gap or around it, no rhythm to read.

Expected (written before looking): 8 gaps, the 2 that t_end adds among them; 0 to 2 real pauses; the rest beats
nobody labelled or noise, noise the most (the labels stop where the signal cannot be read).

Reads checkpoints/t_wave_count/t_wave_count.json (--results) and the new patients (--extra); writes
checkpoints/t_wave_cap_look/t_wave_cap_look.json and its pictures (--out).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import beat_check_more as BM  # noqa: E402
import t_wave_count as M  # noqa: E402

from munji_ai import config as C  # noqa: E402

DS = "icentia11k"
FS = C.TARGET_FS
RESULTS = M.OUT / M.OUT_FILE                    # the count's results
OUT = Path("checkpoints/t_wave_cap_look")
OUT_FILE = "t_wave_cap_look.json"
LOOK_BEFORE_SEC, LOOK_AFTER_SEC = 6.0, 4.0      # ours, drawing only: the rhythm before the gap and after it
PER_PAGE = 4                                    # gaps a page, two rows each
QUIET_MV = C.ABSENCE_MAX_PTP_MV                 # less than this left in a gap: quiet (rate_engine.long_gaps)
COLOURS = {"N": "#333333", "S": "#0072B2", "V": "#CC0000"}   # the labels' symbols; any other grey


def same_gap(found: list, at_sec: float) -> dict | None:
    """The entry of found (rows or findings) from the same beat as at_sec, within t_wave_count.SAME_BEAT_SEC (the
    count's key: one gap seen from overlapping windows), the nearest; None when there is none."""
    near = [f for f in found if abs(f["at_sec"] - at_sec) <= M.SAME_BEAT_SEC]
    return min(near, key=lambda f: abs(f["at_sec"] - at_sec)) if near else None


def cases(results: dict) -> list:
    """Every finding the cap adds with no labelled beat inside, by record and time: {record, at_sec, gap_sec, kind,
    t_end (t_end adds one on the same gap too), row (the count's row of the gap; None when it kept none)}."""
    out = []
    for name in sorted(results.get("icentia", {})):
        r = results["icentia"][name]
        added = r.get("added", {})
        for f in sorted(added.get(M.CAP, []), key=lambda f: f["at_sec"]):
            if f["labelled_inside"]:
                continue
            out.append({"record": name, "at_sec": float(f["at_sec"]), "gap_sec": float(f["gap_sec"]),
                        "kind": f["kind"], "t_end": same_gap(added.get(M.T_END, []), f["at_sec"]) is not None,
                        "row": same_gap(r.get("gaps", []), f["at_sec"])})
    return out


def labelled(name: str, extra: Path) -> tuple:
    """(signal, labelled beats, their symbols): the record as the count read it (rate_alert_why.load: load_record on
    the model path) and every labelled beat (the set eval_rules_holter.annotated_beats reads: config's
    BEAT_IGNORE_SYMBOLS kept apart by the loader, drawn as Q)."""
    from munji_ai.data.loader import load_record

    rec = load_record(DS, name, extra)
    pos = np.concatenate([np.asarray(rec.beat_samples, np.int64), np.asarray(rec.ignore_samples, np.int64)])
    sym = np.concatenate([np.asarray(rec.beat_symbols, str), np.full(len(rec.ignore_samples), "Q")])
    order = np.argsort(pos, kind="stable")
    return np.asarray(rec.signal, float), pos[order], sym[order]


def facts(c: dict, sig: np.ndarray, pos: np.ndarray, sym: np.ndarray) -> dict:
    """What a gap's line and picture say: where it is (g0 the beat before, g1 its end), the labels inside it as
    loaded (none expected), the last label before it and the first after it (symbol, s from the beat before), the
    labelled RR before it (median over LOOK_BEFORE_SEC), whether a beat ends it, and what is left at the engine's trim
    and at the cap (peak to peak, mV): the count's row's, or measured here as the count measures it when it kept no
    row (a beat after taken)."""
    g0 = int(round(c["at_sec"] * FS))
    g1 = min(len(sig) - 1, g0 + int(round(c["gap_sec"] * FS)))
    row = c.get("row")
    after = bool(row["beat_after"]) if row else True
    if row:
        left = {M.NOW: float(row["left_mv"][M.NOW]), M.CAP: float(row["left_mv"][M.CAP])}
    else:
        hi = g1 - (int(C.GAP_TRIM_BEFORE_SEC * FS) if after else 0)
        left = {r_: float(np.ptp(sig[g0 + int(t * FS):hi])) for r_, t in ((M.NOW, M.FLOOR_SEC), (M.CAP, M.CAP_SEC))}
    before, later = np.flatnonzero(pos <= g0), np.flatnonzero(pos >= g1)
    near = pos[(pos >= g0 - int(LOOK_BEFORE_SEC * FS)) & (pos <= g0)]
    return {"g0": g0, "g1": g1, "beat_after": after, "row": row is not None,
            "labels_inside": int(((pos > g0) & (pos < g1)).sum()),
            "last_label": None if before.size == 0 else [str(sym[before[-1]]), float((pos[before[-1]] - g0) / FS)],
            "next_label": None if later.size == 0 else [str(sym[later[0]]), float((pos[later[0]] - g0) / FS)],
            "rr_before_sec": float(np.median(np.diff(near)) / FS) if near.size >= 2 else None, "left_mv": left}


def label_text(lab) -> str:
    return "none" if lab is None else f"{lab[0]} at {lab[1]:+.2f} s"


def line(c: dict, d: dict) -> str:
    """A gap on one line."""
    rr = "none" if d["rr_before_sec"] is None else f"{d['rr_before_sec']:.2f} s"
    return (f"{c['record']} at {c['at_sec']:.1f} s: the cap adds {c['kind']}{' (t_end too)' if c['t_end'] else ''}; "
            f"gap {c['gap_sec']:.1f} s, {d['labels_inside']} labelled beats inside; left {d['left_mv'][M.NOW]:.2f} / "
            f"{d['left_mv'][M.CAP]:.2f} mV (0.45 s / the cap){'' if d['row'] else ', measured here (no row)'}; "
            f"labels: last {label_text(d['last_label'])}, next {label_text(d['next_label'])}; labelled RR before {rr}")


def draw(items: list, out: Path) -> list:
    """PER_PAGE gaps a page, two rows each (docstring); items: (case, facts, the stretch drawn, its first sample,
    labels in it, their symbols)."""
    if not items:
        return []
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.transforms import blended_transform_factory

    out.mkdir(parents=True, exist_ok=True)
    files = []
    for page in range(0, len(items), PER_PAGE):
        part = items[page:page + PER_PAGE]
        fig, axes = plt.subplots(2 * len(part), 1, figsize=(13, 2.2 * 2 * len(part) + 0.6), squeeze=False)
        for k, (c, d, seg, lo, pos, sym) in enumerate(part):
            g0, g1 = d["g0"], d["g1"]
            gap = (g1 - g0) / FS
            ax = axes[2 * k, 0]
            t = (lo + np.arange(len(seg)) - g0) / FS
            ax.axvspan(0, gap, color="#EEEEEE", lw=0)
            ax.plot(t, seg, color="#333333", lw=0.7)
            ax.axvline(M.FLOOR_SEC, color="#CC0000", lw=0.9, ls="--")
            ax.axvline(M.CAP_SEC, color="#999999", lw=0.9, ls="--")
            if d["beat_after"]:
                ax.axvline(gap - C.GAP_TRIM_BEFORE_SEC, color="#CC0000", lw=0.9, ls=":")
            tr = blended_transform_factory(ax.transData, ax.transAxes)
            for p, s in zip(pos, sym):
                if t[0] <= (p - g0) / FS <= t[-1]:
                    ax.text((p - g0) / FS, 0.98, s, transform=tr, ha="center", va="top", fontsize=6,
                            color=COLOURS.get(s, "#999999"), clip_on=True)
            ax.set_xlim(t[0], t[-1])
            ax.tick_params(labelsize=7)
            ax.set_ylabel("mV", fontsize=7)
            ax.set_title(line(c, d), fontsize=6.5, loc="left")
            ax2 = axes[2 * k + 1, 0]
            a, b = g0 + int(M.FLOOR_SEC * FS), g1 - (int(C.GAP_TRIM_BEFORE_SEC * FS) if d["beat_after"] else 0)
            z = seg[a - lo:b - lo]
            tz = (np.arange(a, a + len(z)) - g0) / FS
            ax2.plot(tz, z, color="#333333", lw=0.7)
            ax2.axvline(M.CAP_SEC, color="#999999", lw=0.9, ls="--")
            if len(z):
                y0, xb = float(np.min(z)), float(tz[-1]) + 0.02 * gap
                ax2.plot([xb, xb], [y0, y0 + QUIET_MV], color="#0072B2", lw=2)
                ax2.text(xb, y0 + QUIET_MV, f" {QUIET_MV:g} mV", fontsize=6, color="#0072B2", va="top")
                ax2.set_xlim(tz[0], xb + 0.08 * gap)
            ax2.tick_params(labelsize=7)
            ax2.set_ylabel("mV", fontsize=7)
            ax2.set_title("the part of the gap the engine reads now, on its own scale", fontsize=6.5, loc="left")
        axes[-1, 0].set_xlabel("s after the beat before the gap; shaded: the gap; dashed: 0.45 s (red) and the cap "
                               "0.9 s (grey) after it; dotted: 0.25 s before the beat after; letters: the labelled "
                               "beats (N, S, V; Q kept apart); blue bar: 0.5 mV", fontsize=7)
        fig.tight_layout()
        f = out / f"page_{page // PER_PAGE + 1}.png"
        fig.savefig(f, dpi=110)
        plt.close(fig)
        files.append(str(f))
    return files


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=Path, default=RESULTS, help="the results of experiments/t_wave_count.py")
    ap.add_argument("--extra", type=Path, default=BM.EXTRA, help="where the new Icentia11k patients are")
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args(argv)
    if not a.results.exists():
        print(f"no {a.results}: run experiments/t_wave_count.py first")
        return 1
    got = cases(json.loads(a.results.read_text()))
    kinds = ", ".join(f"{k} {n}" for k, n in sorted(Counter(c["kind"] for c in got).items())) or "none"
    print(f"\nGAPS THE CAP ADDS A FINDING ON WITH NO LABELLED BEAT INSIDE: {len(got)} ({kinds}); t_end adds "
          f"{sum(c['t_end'] for c in got)} of them")
    items, kept = [], []
    for c in got:
        try:
            sig, pos, sym = labelled(c["record"], a.extra)
        except Exception as e:                                   # report, go on with the rest
            print(f"  {c['record']} at {c['at_sec']:.1f} s: not read ({type(e).__name__}: {e})")
            continue
        d = facts(c, sig, pos, sym)
        print("  " + line(c, d))
        lo, hi = max(0, d["g0"] - int(LOOK_BEFORE_SEC * FS)), min(len(sig), d["g1"] + int(LOOK_AFTER_SEC * FS))
        shown = (pos >= lo) & (pos < hi)
        items.append((c, d, sig[lo:hi].copy(), lo, pos[shown], sym[shown]))
        kept.append({**{k: v for k, v in c.items() if k != "row"}, **{k: v for k, v in d.items() if k != "row"}})
    a.out.mkdir(parents=True, exist_ok=True)
    path = a.out / OUT_FILE
    path.write_text(json.dumps({"cases": kept, "pictures": []}, indent=1, default=float))   # kept if drawing fails
    pictures = draw(items, a.out)
    path.write_text(json.dumps({"cases": kept, "pictures": pictures}, indent=1, default=float))
    print(f"\nresults in {path}; pictures: {', '.join(pictures) or 'none'}")
    print("None is judged here: read each picture as the docstring says (a real pause, beats nobody labelled, noise).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
