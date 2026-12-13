"""Why the detector did not count the labelled beat at the edge of the true pause now_p missed on LTSTDB
(ltstdb_miss_why.py): for each labelled beat next to the pause, in each window holding it, whether the detector counted
it, and when not, what its own trace says turned it down; with the sizes of those beats, of the patient's beat and P
wave, and of the beat model's beats inside the pause. A look: it changes nothing and judges nothing.

    python experiments/ltstdb_beat_why.py

Why
---
ltstdb_miss_why.py (13 Dec 2026): the one true labelled pause now_p missed on LTSTDB, in s30771 (lead A-S, patch-on
QRS 2.54 mV), 3.5 s from 49,390.0 s, was "unreadable: 0.99 mV inside, outside the gap". Its picture showed the detector
had not counted the labelled beat at the pause's start, a small one (about 0.55 mV by eye), so the stretch it measured
began at the beat before and held that small beat; and the beat model counted two beats inside the pause. This reads,
from the detector's trace, what turned that beat down, and measures the beat model's two.

What it does (fixed before running)
-----------------------------------
  1. From ltstdb_miss_why.json: each absence row (record, labelled gap, the beat model's beats inside the gap in its
     best window); from ltstdb_eval.json, the record's lead and patch-on QRS.
  2. The record loaded and learnt as carry_recheck_eval.record_job does (template and P wave from patch-on). Each
     40 s window of the rate engine (config.RULES_WINDOW_SEC, every config.RULES_STRIDE_SEC from the record's start)
     that holds a labelled beat within EDGE_SEC of the gap: the detector as now_p calls it (the patient's P wave and
     template, no memory carry), its trace on (qrs_detect.detect_qrs, trace=), checked to give rate_engine.analyse's
     beats.
  3. Each labelled beat within EDGE_SEC of the gap, the edge beats too: its symbol, its size as the EC13 floor
     measures it (rate_engine.qrs_amplitudes_mv), and in each window holding it whether the detector counted it (a
     beat within TOL, EC57's 150 ms); when not, the events of the candidate whose R is nearest it within TOL
     (qrs_detect.TRACE_EVENTS, with the candidate's size and the size remembered), or none: not a candidate.
  4. The patient's own: the patch-on QRS (ltstdb_eval.py's), the learnt P wave's share of its QRS and how long
     before R its peak comes (p_wave_eval.p_info).
  5. The beat model's beats inside the gap (ltstdb_miss_why.py's best window): each one's size, as in 3, and place by
     the gap's edge beats (pause_miss_why.places: QRS or T, P, between).

Expected answer (written 13 Dec 2026, before any run; ours): the small beat at the pause's start turned down by the
threshold or the size rule (a beat about a fifth of the patient's) in most windows holding it; not by the EC13 floor
(0.15 mV), not by the P-wave check.

Reads checkpoints/ltstdb_eval/ltstdb_miss_why.json and ltstdb_eval.json (--miss, --results) and the LTSTDB records
(--extra); writes checkpoints/ltstdb_eval/ltstdb_beat_why.json (--out).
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

import beat_check_eval as BC  # noqa: E402
import beat_check_more as BM  # noqa: E402
import carry_fix_eval as CF  # noqa: E402
import ltstdb_eval as LE  # noqa: E402  (registers LTSTDB in this process)
import ltstdb_miss_why as LMW  # noqa: E402
import p_wave_eval as PE  # noqa: E402
import pause_miss_why as PMW  # noqa: E402
import template_guard_eval as TG  # noqa: E402

from munji_ai import config as C  # noqa: E402
from munji_ai.rules import qrs_detect as Q  # noqa: E402

FS = C.TARGET_FS
TOL = int(round(0.150 * FS))                     # EC57's match window
EDGE_SEC = 2.0                                   # the labelled beats this near the gap are looked at
WIN, STEP = int(C.RULES_WINDOW_SEC * FS), int(C.RULES_STRIDE_SEC * FS)
MISS = LE.OUT / LMW.OUT_FILE
OUT_FILE = "ltstdb_beat_why.json"
EXPECTED = ("expected (before the run): the small beat at the pause's start turned down by the threshold or the "
            "size rule in most windows holding it; not the EC13 floor, not the P-wave check")


def traced(x: np.ndarray, pw, tpl) -> tuple:
    """The detector on one window as now_p calls it, its trace on: (its beats, the trace)."""
    trace = []
    peaks, _ = Q.detect_qrs(x, FS, min_amp_mv=C.QRS_MIN_AMP_MV, count_rejected=True, trace=trace, p_wave=pw,
                            template=tpl)
    return np.asarray(peaks, np.int64), trace


def engine_beats(x: np.ndarray, pw, tpl) -> np.ndarray:
    """rate_engine.analyse's beats on one window, as carry_fix_eval.reports calls it for ours."""
    from munji_ai.rules import rate_engine as R

    return np.asarray(R.analyse(x, FS, carry=None, carry_at=STEP, p_wave=pw, template=tpl).peaks, np.int64)


def candidate_at(label: int, trace: list) -> list | None:
    """The events [{what, size_mv, remembered_mv}] of the candidate whose R is nearest label (window samples) within
    TOL, in the trace's order; None when no candidate is that near."""
    by = {}
    for e in trace:
        if not str(e[2]).startswith("memory"):
            by.setdefault((int(e[0]), int(e[1])), []).append(e)
    best, dist = None, TOL + 1
    for (_, r), evs in sorted(by.items()):
        if abs(r - label) < dist:
            best, dist = evs, abs(r - label)
    if best is None:
        return None

    def num(v):
        return None if v is None or not np.isfinite(v) else float(v)

    return [{"what": str(e[2]), "size_mv": num(e[3]), "remembered_mv": num(e[4])} for e in best]


def symbols_near(extra: Path, name: str, gap) -> dict:
    """{sample: symbol} of the record's annotations near the gap (ltstdb_miss_why.annotations)."""
    return {int(round(a["t"] * FS)): a["symbol"] for a in LMW.annotations(extra, name, gap)}


def beat_why(row: dict, r: dict, sig: np.ndarray, beats: np.ndarray, pw, tpl, syms: dict) -> dict:
    """One missed pause: its labelled beats near the gap, window by window (docstring 3), and the beat model's beats
    inside it (5)."""
    from munji_ai.rules import rate_engine as R

    gap = (int(row["gap"][0]), int(row["gap"][1]))
    edge = int(EDGE_SEC * FS)
    near = beats[(beats >= gap[0] - edge) & (beats <= gap[1] + edge)]
    sizes = R.qrs_amplitudes_mv(sig, near, FS) if near.size else np.zeros(0)

    def where(b):
        return ("the pause's start" if b == gap[0] else "the pause's end" if b == gap[1] else
                "inside" if gap[0] < b < gap[1] else "before" if b < gap[0] else "after")

    def symbol(b):
        close = [s for at, s in syms.items() if abs(at - b) <= 1]
        return close[0] if close else "?"

    per = {int(b): {"t": float(b / FS), "symbol": symbol(int(b)), "where": where(int(b)), "size_mv": float(z),
                    "windows": 0, "counted": 0, "missed": []} for b, z in zip(near, sizes)}
    same = True
    if near.size:
        first = max(0, -(-(int(near.min()) - WIN + 1) // STEP) * STEP)
        for s in range(first, min(int(near.max()), len(sig) - WIN) + 1, STEP):
            x = np.asarray(sig[s:s + WIN], float)
            peaks, trace = traced(x, pw, tpl)
            same = same and np.array_equal(peaks, engine_beats(x, pw, tpl))
            for b in near:
                if not s <= b < s + WIN:
                    continue
                d = per[int(b)]
                d["windows"] += 1
                if peaks.size and np.min(np.abs(peaks + s - b)) <= TOL:
                    d["counted"] += 1
                else:
                    d["missed"].append({"window_sec": s / FS, "events": candidate_at(int(b - s), trace)})
    for d in per.values():
        d["turned_down"] = dict(Counter(" + ".join(dict.fromkeys(e["what"] for e in m["events"]))
                                        if m["events"] else "not a candidate" for m in d["missed"]))
        sized = [e for m in d["missed"] for e in (m["events"] or []) if e["what"].endswith("size rule")]
        d["remembered_mv"] = (float(np.median([e["remembered_mv"] for e in sized if e["remembered_mv"] is not None]))
                              if any(e["remembered_mv"] is not None for e in sized) else None)
    codes = PMW.places(len(sig), [gap[0], gap[1]])
    bm = np.asarray([int(round(t * FS)) for t in (row.get("best") or {}).get("bm_inside_sec", [])], np.int64)
    bm_sizes = R.qrs_amplitudes_mv(sig, bm, FS) if bm.size else np.zeros(0)
    return {"record": row["record"], "lead": r.get("lead"), "size_mv": r.get("size_mv"), "p_wave": PE.p_info(pw),
            "gap": list(gap), "gap_sec": (gap[1] - gap[0]) / FS, "same_as_engine": bool(same),
            "beats": [per[k] for k in sorted(per)],
            "bm_inside": [{"t": float(b / FS), "size_mv": float(z), "place": PMW.PLACES[codes[b]]}
                          for b, z in zip(bm, bm_sizes)]}


def report(rows: list, notes: list) -> list:
    lines = []
    for w in rows:
        pw = w["p_wave"]
        size = "none learnt" if w["size_mv"] is None else f"{w['size_mv']:.2f} mV"
        pinfo = (f"learnt P wave {pw['share']:.2f} of its QRS, its peak {pw['before_r_sec']:.2f} s before R"
                 if pw.get("found") else "no P wave learnt")
        lines.append(f"{w['record']} ({w['lead']}, patch-on QRS {size}; {pinfo}): the true pause from "
                     f"{w['gap'][0] / FS:.2f} to {w['gap'][1] / FS:.2f} s ({w['gap_sec']:.1f} s)")
        lines.append("  labelled beats near it: size; counted in the windows holding it; what turned it down when not")
        for b in w["beats"]:
            down = "; ".join(f"{k} in {n}" for k, n in b["turned_down"].items())
            mem = "" if b["remembered_mv"] is None else f" (size remembered {b['remembered_mv']:.2f} mV)"
            lines.append(f"    {b['t']:.2f} s {b['symbol']} ({b['where']}) {b['size_mv']:.2f} mV: counted in "
                         f"{b['counted']} of {b['windows']}" + (f"; turned down: {down}{mem}" if down else ""))
        lines.append(f"  the detector here gives rate_engine's beats in every window: {w['same_as_engine']}")
        lines.append("  the beat model's beats inside the pause: " + ("; ".join(
            f"{b['t']:.2f} s {b['size_mv']:.2f} mV ({b['place']})" for b in w["bm_inside"]) or "none"))
    if notes:
        lines.append("not run: " + "; ".join(notes))
    lines.append(EXPECTED)
    return lines


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--miss", type=Path, default=MISS, help="ltstdb_miss_why.py's results")
    ap.add_argument("--results", type=Path, default=LMW.RESULTS, help="ltstdb_eval.py's results")
    ap.add_argument("--extra", type=Path, default=BM.EXTRA, help="where LTSTDB is (EXTRA/ltstdb)")
    ap.add_argument("--out", type=Path, default=LE.OUT)
    a = ap.parse_args(argv)
    for p, run in ((a.miss, "ltstdb_miss_why.py"), (a.results, "ltstdb_eval.py")):
        if not p.exists():
            print(f"no {p}: run experiments/{run} first")
            return 1
    rows_in = [w for w in json.loads(a.miss.read_text()).get("rows", [])
               if w.get("family") == "absence" and "gap" in w]
    if not rows_in:
        print("ltstdb_miss_why.py explained no missed pause: nothing to read")
        return 0
    recs = json.loads(a.results.read_text())["records"]
    from munji_ai.data import template_pairs as TP

    rows, notes, loaded = [], [], {}
    TG.set_version(LE.BASE)
    try:
        for w in rows_in:
            name = w["record"]
            try:
                if name not in loaded:
                    sig, beats, _ = BC.W.load(name, a.extra, LE.DS)
                    tpl, _, pw = CF.learnt(sig, TP.TEMPLATE_SEARCH_SEC)
                    loaded = {name: (sig, np.sort(np.asarray(beats, np.int64)), pw, tpl)}
                sig, beats, pw, tpl = loaded[name]
                rows.append(beat_why(w, recs.get(name, {}), sig, beats, pw, tpl,
                                     symbols_near(a.extra, name, w["gap"])))
            except Exception as e:                       # one pause: named, the others go on
                notes.append(f"{name} at {w['gap'][0] / FS:.0f} s: {type(e).__name__}: {e}")
    finally:
        TG.restore()
    lines = report(rows, notes)
    print("\nLTSTDB: WHY THE DETECTOR DID NOT COUNT THE BEATS AT THE MISSED PAUSE (ltstdb_miss_why.py)\n"
          + "\n".join(lines))
    a.out.mkdir(parents=True, exist_ok=True)
    path = a.out / OUT_FILE
    path.write_text(json.dumps({"lines": lines, "rows": rows, "notes": notes}, indent=1, default=float))
    print(f"\nresults in {path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
