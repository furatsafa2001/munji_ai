"""The real labelled alerts of the detector comparison, one by one: what ours and kalidas2017 did there.

    python experiments/real_alert_look.py

Why. The second run of detector_compare.py (run 2's 60 patients) found 5 real labelled alerts: ours caught 1
and kalidas2017 4. This shows each of them, so the reason is seen, not guessed.

For every real labelled alert of the selection records in checkpoints/detector_compare/detector_compare_2.json,
on the whole record as in that run (40 s windows every 2.5 s, the quality gate as deployed, leads on):
    the labels       the family and time, and the longest labelled gap in the 40 s window where the labels'
                     alert fired, with what is inside it (trimmed as the rate engine trims: 0.45 s after the
                     beat before it, 0.25 s before the beat after it)
    each detector    its beats in that window and how many fall inside the labelled gap; what the rate engine
                     reports there (the longest quiet gap, the longest gap it calls unreadable because 0.5 mV
                     or more is inside, the rate, its findings); its alerts of the same family within 5 min
    the picture      one row per alert: the 40 s window with the labelled beats (green, below), ours's beats
                     (red, above) and kalidas2017's (blue, above), the labelled gap shaded; beside it, the gap
                     zoomed in, with the part the quiet-gap rule checks between the dashed lines

Why ours missed it, sorted by rules fixed before looking (the first that applies):
    absence     a beat inside   ours has a beat inside the labelled gap (150 ms clear of the beats that bound
                                it), so the engine sees no gap that long
                unreadable      no beat inside, but the engine calls a gap over 3 s unreadable (0.5 mV or more
                                inside after trimming), which is not a pause
                pause seen      the engine reports a pause or asystole in that window, but no alert of the
                                family came within 30 s
                other
    brady,      rate differs    ours's rate in that window is outside EC13 (10% or 5 bpm) of the labelled rate
    tachy       rate seen       the engine reports that finding there, but no alert came within 30 s
                other

Reads only; writes checkpoints/detector_compare/real_alerts/ (summary.txt, real_alerts.json, real_alerts.png).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import detector_compare as D  # noqa: E402
import rate_alert_why as W  # noqa: E402
import rate_gate_eval as RG  # noqa: E402

from munji_ai import config as C  # noqa: E402

FS = C.TARGET_FS
RESULTS = D.OUT / D.OUT_FILE
OUT = D.OUT / "real_alerts"
OTHER = "kalidas2017"
NEAR_SEC = 300.0
TRIM_AFTER_SEC, TRIM_BEFORE_SEC = 0.45, 0.25      # as rate_engine.analyse trims a gap
ZOOM_SEC = 1.5


def real_alerts(results: dict) -> list:
    """(record, alert) for every real labelled alert of the selection records, by record and time."""
    out = []
    for key in sorted(results.get("records", {})):
        if key.startswith("sel/"):
            out += [(key.split("/", 1)[1], a) for a in results["records"][key]["labelled"] if a["real"]]
    return out


def labelled_gap(lab, win: int) -> tuple:
    """(start, end) of the longest gap between labelled beats in the window, its edges counting."""
    edges = np.concatenate([[0], np.sort(np.asarray(lab, np.int64)), [win - 1]])
    i = int(np.argmax(np.diff(edges)))
    return int(edges[i]), int(edges[i + 1])


def trimmed_ptp(x, a: int, b: int) -> float:
    """Peak to peak inside a gap, trimmed as the rate engine trims it (not at the window's own edges)."""
    lo = a + (int(TRIM_AFTER_SEC * FS) if a > 0 else 0)
    hi = b - (int(TRIM_BEFORE_SEC * FS) if b < len(x) - 1 else 0)
    seg = x[lo:hi] if hi > lo else x[a:b]
    return float(np.ptp(seg)) if seg.size else float("nan")


def sort_miss(family: str, f: dict) -> str:
    """Why the detector missed the alert (the rules in the module docstring)."""
    if f["caught"]:
        return "caught"
    if family == "absence":
        if f["inside"]:
            return "a beat inside"
        if f["unreadable_sec"] > C.PAUSE_WARNING_SEC:
            return "unreadable"
        if f["reports_family"]:
            return "pause seen"
        return "other"
    if not f["rate_within_ec13"]:
        return "rate differs"
    if f["reports_family"]:
        return "rate seen"
    return "other"


def facts(cand: str, x, s: int, beats_all, a: int, b: int, family: str, t: float, eng: list,
          labelled_bpm: float) -> dict:
    """One detector at one labelled alert (window x starting at sample s; labelled gap a..b in it)."""
    from munji_ai.eval.eval_rules_holter import FAMILY_OF
    from munji_ai.rules import rate_engine as R

    if cand == D.OURS:
        bw = np.asarray(R.detect_beats(x, FS)[0], np.int64)
    else:
        lo, hi = np.searchsorted(beats_all, s), np.searchsorted(beats_all, s + len(x))
        bw = np.asarray(beats_all[lo:hi], np.int64) - s
    rep = D.analyse_with(cand, x, beats_all, s)
    bpm = float(rep.bpm)
    return {"beats": bw.tolist(), "inside": int(np.sum((bw > a + D.TOL) & (bw < b - D.TOL))),
            "quiet_sec": float(rep.longest_gap_sec), "unreadable_sec": float(rep.unreadable_gap_sec),
            "bpm": bpm, "findings": sorted(rep.kinds()),
            "reports_family": any(FAMILY_OF.get(k) == family for k in rep.kinds()),
            "rate_within_ec13": bool(np.isfinite(bpm) and np.isfinite(labelled_bpm)
                                     and abs(bpm - labelled_bpm) <= max(0.10 * labelled_bpm, 5.0)),
            "caught": bool(W.matched(t, family, eng)),
            "near": [round(t2 - t, 1) for t2, f in eng if f == family and abs(t2 - t) <= NEAR_SEC]}


def record_look(name: str, alerts: list, raw: Path, gate_ckpt, other: str) -> list:
    """Every real labelled alert of one record, with both detectors' facts and the window to draw."""
    from munji_ai.eval import eval_rules_holter as H

    sig, beats, skip = W.load(name, raw, "icentia11k")
    valid = ~H.missing_mask("icentia11k", name, raw, len(sig))
    p5 = RG.gate_blocks(gate_ckpt, sig)
    ob, errors = D.beats_of(other, sig, valid)
    run = D.alert_run(sig, beats, skip, p5, {D.OURS: np.zeros(0, np.int64), other: ob})
    win = int(C.RULES_WINDOW_SEC * FS)
    out = []
    for al in alerts:
        e = int(round(al["t"] * FS))
        s = max(0, e - win)
        x = np.asarray(sig[s:e], float)
        lab = beats[(beats >= s) & (beats < e)] - s
        a, b = labelled_gap(lab, len(x))
        ref = H.reference_report(beats, s, e)
        item = {"record": name, "t": al["t"], "family": al["family"], "why_real": al["why"],
                "gap_sec": (b - a) / FS, "gap_ptp_mv": trimmed_ptp(x, a, b), "labelled_bpm": float(ref.bpm),
                "start": s, "gap": [a, b], "labels": lab.tolist(), "errors": errors}
        for c, all_beats in ((D.OURS, None), (other, ob)):
            item[c] = facts(c, x, s, all_beats, a, b, al["family"], al["t"], run["eng"][c], float(ref.bpm))
            item[c]["sort"] = sort_miss(al["family"], item[c])
        item["signal"] = x
        out.append(item)
    return out


def picture(items: list, other: str, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(len(items), 2, figsize=(18, 2.8 * len(items)), squeeze=False,
                             gridspec_kw={"width_ratios": [3, 1]})
    for k, (it, (ax, az)) in enumerate(zip(items, axes), 1):
        x = it["signal"]
        tt = np.arange(len(x)) / FS
        a, b = it["gap"]
        top, bot = float(np.max(x)), float(np.min(x))
        for axis in (ax, az):
            axis.axvspan(a / FS, b / FS, color="0.9", lw=0)
            axis.plot(tt, x, lw=0.6, color="0.2")
            axis.vlines(np.asarray(it["labels"]) / FS, bot - 0.15, bot - 0.05, color="green", lw=1.2, label="labels")
            axis.vlines(np.asarray(it[D.OURS]["beats"]) / FS, top + 0.05, top + 0.15, color="red", lw=1.2,
                        label="ours")
            axis.vlines(np.asarray(it[other]["beats"]) / FS, top + 0.2, top + 0.3, color="blue", lw=1.2, label=other)
            axis.tick_params(labelsize=7)
        if a > 0:                                            # the engine does not trim at the window's edges
            az.axvline(a / FS + TRIM_AFTER_SEC, color="0.4", lw=0.8, ls="--")
        if b < len(x) - 1:
            az.axvline(b / FS - TRIM_BEFORE_SEC, color="0.4", lw=0.8, ls="--")
        az.set_xlim(max(0.0, a / FS - ZOOM_SEC), min(len(x) / FS, b / FS + ZOOM_SEC))
        ax.set_xlim(0, len(x) / FS)
        o, k2 = it[D.OURS], it[other]
        ax.set_title(f"{k}. {it['record']} at {it['t']:.0f} s: labelled {it['family']}, gap {it['gap_sec']:.1f} s, "
                     f"inside it {it['gap_ptp_mv']:.2f} mV peak to peak\n"
                     f"ours: {o['sort']} (beats inside {o['inside']}, quiet gap {o['quiet_sec']:.1f} s, unreadable "
                     f"{o['unreadable_sec']:.1f} s, {o['bpm']:.0f} bpm)   {other}: {k2['sort']} (beats inside "
                     f"{k2['inside']}, quiet gap {k2['quiet_sec']:.1f} s)", fontsize=8, loc="left")
        az.set_title("the gap, zoomed in", fontsize=8, loc="left")
    axes[0, 0].legend(fontsize=7, loc="upper right")
    axes[-1, 0].set_xlabel("s (the 40 s window ending when the labels' alert fired)", fontsize=8)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110)
    plt.close(fig)


def summary(items: list, other: str, stored: dict) -> list:
    lines = [f"REAL LABELLED ALERTS, ours and {other} ({len(items)} alerts)"]
    for k, it in enumerate(items, 1):
        o, k2 = it[D.OURS], it[other]
        lines.append(f"  {k}. {it['record']} at {it['t']:.0f} s, {it['family']}: labelled gap {it['gap_sec']:.1f} s "
                     f"({it['gap_ptp_mv']:.2f} mV inside), labelled rate {it['labelled_bpm']:.0f} bpm")
        for c, f in ((D.OURS, o), (other, k2)):
            lines.append(f"       {c:<12s} {f['sort']:<14s} beats inside {f['inside']}, quiet gap {f['quiet_sec']:.1f} s, "
                         f"unreadable {f['unreadable_sec']:.1f} s, {f['bpm']:.0f} bpm, findings {f['findings'] or '-'}; "
                         f"its {it['family']} alerts within 5 min at {f['near'] or 'none'} s")
    for c in (D.OURS, other):
        n = Counter(it[c]["sort"] for it in items)
        lines.append(f"  {c}: " + ", ".join(f"{k} {v}" for k, v in sorted(n.items())))
    got = {c: sum(it[c]["caught"] for it in items) for c in (D.OURS, other)}
    same = all(got[c] == stored.get(c, got[c]) for c in got)
    lines.append(f"  caught here: ours {got[D.OURS]}, {other} {got[other]}; the comparison had "
                 f"ours {stored.get(D.OURS, '?')}, {other} {stored.get(other, '?')}: {'same' if same else 'DIFFERENT'}")
    return lines


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", type=Path, default=C.RAW_DIR)
    ap.add_argument("--results", type=Path, default=RESULTS)
    ap.add_argument("--gate-ckpt", type=Path, default=Path("checkpoints/quality_gate.pt"))
    ap.add_argument("--other", default=OTHER, help="the detector to show beside ours")
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args(argv)

    if not a.results.exists():
        print(f"no {a.results} (run experiments/detector_compare.py first)")
        return 1
    if a.other not in D.CANDIDATES or a.other == D.OURS:
        print(f"--other must be one of {', '.join(c for c in D.CANDIDATES if c != D.OURS)}")
        return 1
    if a.other in D.PUBLISHED and D.preflight():
        print(f"{a.other} does not run here (pip install neurokit2=={D.NK_VERSION} ts2vg=={D.TS2VG_VERSION})")
        return 1
    gate = a.gate_ckpt if a.gate_ckpt.exists() else None
    if gate is None:
        print(f"  no quality gate at {a.gate_ckpt}: brady and tachy alerts may differ from the comparison")
    res = json.loads(a.results.read_text())
    alerts = real_alerts(res)
    if not alerts:
        print("no real labelled alerts in the selection records")
        return 0
    by_rec = defaultdict(list)
    for name, al in alerts:
        by_rec[name].append(al)
    items = []
    for name, als in by_rec.items():
        print(f"  {name}: {len(als)} real labelled alerts", flush=True)
        items += record_look(name, als, a.raw, gate, a.other)
    stored = {c: sum(res["records"][f"sel/{n}"]["cand"][c]["caught_real"] for n in by_rec
                     if c in res["records"][f"sel/{n}"]["cand"]) for c in (D.OURS, a.other)}
    lines = summary(items, a.other, stored)
    print("\n" + "\n".join(lines))
    a.out.mkdir(parents=True, exist_ok=True)
    picture(items, a.other, a.out / "real_alerts.png")
    (a.out / "summary.txt").write_text("\n".join(lines) + "\n")
    (a.out / "real_alerts.json").write_text(json.dumps(
        [{k: v for k, v in it.items() if k != "signal"} for it in items], indent=1, default=float))
    print(f"\n  picture: {a.out / 'real_alerts.png'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
