"""Why the app today missed the real labelled alerts ltstdb_eval.py found it missed on LTSTDB: for each labelled alert
judge_local calls REAL that now_p, with the beat model check, did not catch there, what stopped it, with a picture.
A look: it changes nothing and judges nothing.

    python experiments/ltstdb_miss_why.py

Why
---
ltstdb_eval.py (13 Dec 2026), on the 40 LTSTDB records with a lead near CM5: one labelled alert judge_local calls REAL,
an absence in s30771 (lead A-S, patch-on QRS 2.54 mV), its labelled alert at 49,395 s, and now_p with the beat model
check did not catch it (real_recount.caught_strict: an absence alert within MATCH_SEC of it, on a gap overlapping the
labelled one by more than OVERLAP). A true pause missed matters more than a false alert, so this finds what stopped
it before anything is said of the result.

What it does (fixed before running)
-----------------------------------
  1. From ltstdb_eval.json: each labelled alert judge_local calls REAL that now_p with the check did not catch (its
     hits). Absences are explained; a bradycardia is named only.
  2. Its record loaded and learnt as carry_recheck_eval.record_job loads it, on the lead ltstdb_eval.py ran (LEADS):
     the gate and the beat model on the whole record, the patch-on QRS template and P wave; now_p over the whole
     record as pause_miss_why.watched runs it, every window from the record's start, so an episode opened before the
     gap is open here too.
  3. The cause, the first that holds:
       not found again   this run catches it, as the eval did not;
       late              now_p alerted on the gap, but more than MATCH_SEC from the labelled alert;
       left out          no window on the gap analysed (its signal missing or not labelled);
     then pause_miss_why.cause_of for a pause (any absence alert on the gap catches it): decision layer (the check
     found it, no alert sent; with whether an absence episode was open), beat model check (ours found it, the check
     did not keep it), longer gap (a longer quiet gap elsewhere in the window), unreadable (0.5 mV or more,
     config.ABSENCE_MAX_PTP_MV, inside every piece over config.PAUSE_WARNING_SEC), cut (waves counted inside), other.
  4. Reported: the alert due by the labelled gap (an asystole over config.ASYSTOLE_CRITICAL_SEC, else a pause); the
     annotations next to the gap, NEAR_ANN_SEC either side, with their symbols; now_p's alerts within NEAR_SEC of the
     labelled alert; in the windows on the gap, ours' and the check's findings, the pieces of the gap over the line
     and whether quiet; in the best window (pause_miss_why.best_of), each piece's length and peak to peak, each wave
     the detector counted inside the gap, how it took it (normal, search-back, relearn) and where it lies by the gap's
     edge beats (QRS or T, P, between), and the beat model's beats inside the gap.
  5. A picture: the best window and a close-up of the gap (pause_miss_why.draw).

Expected answer (written 13 Dec 2026, before any run; ours): found again; not the beat model check; one of cut or
unreadable (s30771's QRS is 2.54 mV, so its T and P waves may reach 0.5 mV inside the gap), or the decision layer
(an absence episode already open).

Reads checkpoints/ltstdb_eval/ltstdb_eval.json (--results) and the LTSTDB records (--extra); writes
checkpoints/ltstdb_eval/ltstdb_miss_why.json and checkpoints/ltstdb_eval/ltstdb_miss_why/page_N.png (--out).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import beat_check_eval as BC  # noqa: E402
import beat_check_more as BM  # noqa: E402
import carry_fix_eval as CF  # noqa: E402
import carry_recheck_eval as G  # noqa: E402
import ltstdb_eval as LE  # noqa: E402  (registers LTSTDB in this process)
import pause_miss_why as PMW  # noqa: E402
import real_recount as RR  # noqa: E402
import template_guard_eval as TG  # noqa: E402

from munji_ai import config as C  # noqa: E402
from munji_ai.eval.eval_rules_holter import MATCH_SEC  # noqa: E402

FS = C.TARGET_FS
DS, BASE, OURS, CHECK = LE.DS, LE.BASE, LE.OURS, LE.CHECK
RANK = G.RANK
NEAR_SEC = 120.0                                 # now_p's alerts listed within this of the labelled alert
NEAR_ANN_SEC = 6.0                               # the annotations listed this far either side of the gap
RESULTS = LE.OUT / LE.OUT_FILE
OUT_FILE = "ltstdb_miss_why.json"
PIC_DIR = "ltstdb_miss_why"
EXPECTED = ("expected (before the run): found again; not the beat model check; one of cut, unreadable or the "
            "decision layer")


def todo_of(js: dict) -> list:
    """[(record, labelled alert)]: each labelled alert judge_local calls REAL (bradycardia or absence) that now_p with
    the beat model check did not catch in ltstdb_eval.py (its hits)."""
    out = []
    for name in sorted(js.get("records", {})):
        r = js["records"][name]
        for a, hit in zip(r.get("labelled", []), r[BASE][CHECK].get("hits", [])):
            if a.get("real_new") and a.get("family") in LE.FAMS and not hit:
                out.append((name, a))
    return out


def annotations(extra: Path, name: str, gap) -> list:
    """The record's annotations from NEAR_ANN_SEC before the gap to NEAR_ANN_SEC after it: [{t, symbol, aux}]."""
    import wfdb

    pad = int(NEAR_ANN_SEC * FS)
    ann = wfdb.rdann(str(Path(extra) / DS / name), "atr")
    scale = FS / float(ann.fs or FS)
    at = np.round(np.asarray(ann.sample, float) * scale).astype(np.int64)
    keep = np.flatnonzero((at >= gap[0] - pad) & (at <= gap[1] + pad))
    aux = list(ann.aux_note or [""] * len(at))
    return [{"t": float(at[k] / FS), "symbol": str(ann.symbol[k]), "aux": str(aux[k]).strip("\x00 ")} for k in keep]


def strip(row: dict, cause: str, why: str, sig: np.ndarray, b0: int, beats, gap, peaks, how: dict, bm) -> dict:
    """One picture's data for pause_miss_why.draw: the window of sig from b0, the labelled beats, the gap, the
    detector's beats by how it took them, the beat model's beats (no beats taken out: the pause is the patient's)."""
    win = int(C.RULES_WINDOW_SEC * FS)
    x = np.asarray(sig[b0:b0 + win], np.float32)

    def within(v):
        v = np.asarray(v, np.int64) - b0
        return v[(v >= 0) & (v < len(x))]

    marks = {h: [int(q) for q in peaks if how.get(int(q), ("",))[0] == h] for h in PMW.HOWS}
    marks["beat model"] = [int(q) for q in within(bm)]
    title = (f"{row['record']} ({row['lead']}, patch-on QRS {row['size']}) at {gap[0] / FS:.0f} s: a real "
             f"{row['due']} of {row['gap_sec']:.1f} s labelled, judge_local {row['verdict']}; now_p sent "
             f"{row['sent'] or 'none'}\n{cause}: {why}")
    return {"x": x, "start": int(b0), "ann": within(beats), "taken": np.zeros(0, np.int64),
            "gap": (int(gap[0] - b0), int(gap[1] - b0)), "marks": marks, "title": title, "record": row["record"],
            "at": gap[0] / FS, "target": "pause", "cause": cause}


def explain(name: str, r: dict, a: dict, sig, beats, skip, p5, bm, covered, pw, tpl, extra: Path) -> tuple:
    """One REAL labelled alert now_p missed, run again over the whole record with its cause: (its row, its picture's
    data or None). Set the version first (template_guard_eval.set_version)."""
    win = int(C.RULES_WINDOW_SEC * FS)
    gap = (int(a["gap"][0]), int(a["gap"][1]))
    size = r.get("size_mv")
    row = {"record": name, "lead": r.get("lead"), "size": "none learnt" if size is None else f"{size:.2f} mV",
           "family": a["family"], "t": float(a["t"]), "gap": list(gap), "gap_sec": (gap[1] - gap[0]) / FS,
           "due": G.kind_of(gap), "verdict": a.get("verdict"), "why_real": a.get("why_new"), "sent": None}
    if a["family"] != "absence":
        row.update(cause="not explained here", why="a bradycardia: this explains absences")
        return row, None
    row["annotations"] = annotations(extra, name, gap)
    alerts, looks = PMW.watched(sig, skip, p5, bm, covered, pw, tpl, gap)
    on = G.on_gap(alerts, gap)
    row["sent"] = on["kind"]
    row["near"] = [{"t": float(t), "family": f, "kind": G.kind_of(g) if f == "absence" and g else None,
                    "gap_sec": None if not g else (int(g[1]) - int(g[0])) / FS,
                    "on_gap": bool(f == "absence" and g and RR.overlap(gap, g) > RR.OVERLAP)}
                   for t, f, g in alerts if abs(t - a["t"]) <= NEAR_SEC]
    best, more = None, {}
    codes = PMW.places(len(sig), [gap[0], gap[1]])
    if RR.caught_strict(a["t"], "absence", gap, alerts):
        cause, why = "not found again", "this run catches it"
    elif on["kind"] is not None:
        cause = "late"
        art = "an" if on["kind"] == "asystole" else "a"
        why = f"now_p sent {art} {on['kind']} on the gap {on['t'] - a['t']:+.1f} s from the labelled alert, over " \
              f"{MATCH_SEC:g} s"
    elif not looks:
        cause, why = "left out", "no window on the gap was analysed (signal missing or not labelled)"
    else:
        cause, wins = PMW.cause_of(looks, "pause", True)
        best = PMW.best_of(cause, wins, PMW.LINES["pause"], gap)
        if cause == "beat model check":
            n = len(best["bm_inside"]) if best else 0
            why = f"the beat model counted {n} beat{'s' * (n != 1)} inside the gap"
        else:
            why, more = PMW.why_of(cause, best, sig, gap, codes, PMW.LINES["pause"], 0)
    b0 = best["start"] if best else max(0, min(len(sig) - win, (gap[0] + gap[1]) // 2 - win // 2))
    peaks, how = PMW.traced_window(np.asarray(sig[b0:b0 + win], float), pw, tpl)
    waves = [{"t": float(q / FS), "how": how.get(q - b0, ("not traced", None))[0], "place": PMW.PLACES[codes[q]]}
             for q in (best["inside"] if best else [])]
    row.update(cause=cause, why=why, more=more, windows=len(looks),
               ours_on=sum(RANK[w["ours"]] >= RANK["pause"] for w in looks),
               check_on=sum(RANK[w["check"]] >= RANK["pause"] for w in looks),
               with_piece_over=sum(any(p["sec"] > PMW.LINES["pause"] for p in w["pieces"]) for w in looks),
               with_quiet_over=sum(any(p["sec"] > PMW.LINES["pause"] and p["quiet"] for p in w["pieces"])
                                   for w in looks),
               open_in=sum(bool(w["open"]) for w in looks),
               best=None if best is None else {
                   "start_sec": best["start"] / FS, "whole": best["whole"], "covered": best["covered"],
                   "pieces": [{"sec": p["sec"], "ptp": p["ptp"], "quiet": p["quiet"]} for p in best["pieces"]],
                   "bm_inside_sec": [float(q / FS) for q in best["bm_inside"]]},
               waves=waves)
    return row, strip(row, cause, why, sig, b0, beats, gap, peaks, how, bm)


def record_job(name: str, r: dict, todo: list, extra: Path, gate_ckpt: Path, beat_ckpt: Path) -> tuple:
    """A record's missed alerts (explain), the record loaded and learnt as carry_recheck_eval.record_job loads it:
    (rows, pictures' data, note)."""
    from munji_ai.data import template_pairs as TP
    from munji_ai.eval import eval_rules_holter as H

    rows, strips = [], []
    try:
        sig, beats, skip = BC.W.load(name, extra, DS)
        beats = np.sort(np.asarray(beats, np.int64))
        valid = ~H.missing_mask(DS, name, extra, len(sig))
        tpl, _, pw = CF.learnt(sig, TP.TEMPLATE_SEARCH_SEC)
        p5 = BC.RG.gate_blocks(gate_ckpt, sig)
        model = BC.segmenter(beat_ckpt)
        bm, covered, errors = BC.beat_model_beats(sig, p5, valid, model)
        bm = np.sort(np.asarray(bm, np.int64))
        TG.set_version(BASE)
        for a in todo:
            try:
                row, st = explain(name, r, a, sig, beats, skip, p5, bm, covered, pw, tpl, extra)
            except Exception as e:                       # one alert: named, the others go on
                row, st = {"record": name, "t": a.get("t"), "family": a.get("family"), "cause": "error",
                           "why": f"{type(e).__name__}: {e}"}, None
            row["beat_model_errors"] = errors
            rows.append(row)
            if st is not None:
                strips.append(st)
        return rows, strips, ""
    except Exception as e:                               # report, do not stop
        return rows, strips, f"{type(e).__name__}: {e}"
    finally:
        TG.restore()


def report(rows: list, notes: list) -> list:
    lines = []
    for w in rows:
        head = (f"{w['record']} ({w.get('lead')}, patch-on QRS {w.get('size')}): {w['family']}, labelled alert at "
                f"{w['t']:.0f} s")
        if "gap" not in w or w["family"] != "absence":
            lines += [head, f"  cause: {w['cause']}: {w.get('why', '')}"]
            continue
        lines.append(head + f", labelled gap {w['gap'][0] / FS:.1f} to {w['gap'][1] / FS:.1f} s ({w['gap_sec']:.1f} "
                     f"s): {'an' if w['due'] == 'asystole' else 'a'} {w['due']} due; judge_local {w['verdict']} "
                     f"({w['why_real']})")
        lines.append("  annotations around it: " + ("; ".join(
            f"{v['t']:.2f} {v['symbol']}" + (f" {v['aux']}" if v["aux"] else "") for v in w["annotations"])
            or "none"))
        lines.append("  now_p's alerts within %.0f s: " % NEAR_SEC + ("; ".join(
            f"{v['t']:.1f} s {v['family']}" + (f" {v['kind']} of {v['gap_sec']:.1f} s" if v["kind"] else "")
            + (" (on the gap)" if v["on_gap"] else "") for v in w["near"]) or "none"))
        lines.append(f"  windows on the gap {w['windows']}: ours found an absence on it in {w['ours_on']}, the check "
                     f"in {w['check_on']}; a piece over {PMW.LINES['pause']:g} s in {w['with_piece_over']}, quiet in "
                     f"{w['with_quiet_over']}; an absence episode open before it in {w['open_in']}")
        lines.append(f"  CAUSE: {w['cause']}: {w['why']}")
        b = w.get("best")
        if b:
            pieces = "; ".join(f"{p['sec']:.1f} s" + ("" if p["ptp"] is None else f", {p['ptp']:.2f} mV, "
                                                      + ("quiet" if p["quiet"] else "not quiet")) for p in b["pieces"])
            waves = "; ".join(f"{v['t']:.2f} s {v['how']} ({v['place']})" for v in w["waves"]) or "none"
            bms = ", ".join(f"{t:.2f} s" for t in b["bm_inside_sec"]) or "none"
            lines.append(f"  best window from {b['start_sec']:.1f} s: pieces of the gap {pieces}; the detector's "
                         f"waves inside: {waves}; the beat model's beats inside: {bms}")
        if w.get("more"):
            lines.append(f"  more: {w['more']}")
    if notes:
        lines.append("not run: " + "; ".join(notes))
    lines.append(EXPECTED)
    return lines


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--results", type=Path, default=RESULTS, help="ltstdb_eval.py's results")
    ap.add_argument("--extra", type=Path, default=BM.EXTRA, help="where LTSTDB is (EXTRA/ltstdb)")
    ap.add_argument("--gate-ckpt", type=Path, default=Path("checkpoints/quality_gate.pt"))
    ap.add_argument("--beat-ckpt", type=Path, default=BC.BEAT_CKPT)
    ap.add_argument("--out", type=Path, default=LE.OUT)
    a = ap.parse_args(argv)
    if not a.results.exists():
        print(f"no {a.results}: run experiments/ltstdb_eval.py first")
        return 1
    js = json.loads(a.results.read_text())
    todo = todo_of(js)
    if not todo:
        print("ltstdb_eval.py found no REAL labelled alert now_p missed: nothing to explain")
        return 0
    for p, what in ((a.gate_ckpt, "quality gate"), (a.beat_ckpt, "beat model")):
        if not p.exists():
            print(f"no {what} at {p}")
            return 1
    t0 = time.time()
    by = defaultdict(list)
    for name, al in todo:
        by[name].append(al)
    rows, strips, notes = [], [], []
    for name in sorted(by):
        print(f"  {name}: {len(by[name])} to explain; the gate and the beat model on the whole record, then now_p "
              f"over it ...", flush=True)
        rs, st, note = record_job(name, js["records"][name], by[name], a.extra, a.gate_ckpt, a.beat_ckpt)
        rows += rs
        strips += st
        if note:
            notes.append(f"{name}: {note}")
        print(f"  {name}: {time.time() - t0:.0f} s", flush=True)
    lines = report(rows, notes)
    print("\nLTSTDB: WHY now_p MISSED THE REAL LABELLED ALERTS (ltstdb_eval.py)\n" + "\n".join(lines))
    files = PMW.draw(strips, a.out / PIC_DIR)
    a.out.mkdir(parents=True, exist_ok=True)
    path = a.out / OUT_FILE
    path.write_text(json.dumps({"lines": lines, "rows": rows, "notes": notes, "pictures": files,
                                "beat_ckpt": str(a.beat_ckpt)}, indent=1, default=float))
    print(f"\n{time.time() - t0:.0f} s; results in {path}; pictures: {', '.join(files) or 'none'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
