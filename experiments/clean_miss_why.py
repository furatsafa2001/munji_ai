"""Why the app today missed the clean built pauses: each clean built pause (pause_leftovers.py) now_p sent no absence
alert on, or over 6 s only a pause on, with its cause from pause_miss_why.py.

    python experiments/clean_miss_why.py

Why. pause_leftovers.py (8 Dec 2026) found 356 of the 1,304 true pauses built into the patients' own recordings
clean, every leftover of the beats taken out under 0.15 mV: now_p, the app today with the beat model check, sent an
absence alert on 338 of them, as strong as due on 335. Of the 18 it sent none on, 14 were in patients whose patch-on
QRS is under 0.5 mV. pause_miss_why.py (8 Dec, second run) gave each pause now_p missed its cause (CAUSES there).
This puts the two together; it reads no record and runs nothing again.

The expected answer, set before looking, on the clean pauses with no alert:
  D1. more than half lost to the decision layer or cut;
  D2. under a fifth lost to the beat model check.

What it does: each clean built pause of pause_leftovers.json with no alert from now_p (due a pause or more), or a pause
only over config.ASYSTOLE_CRITICAL_SEC (due an asystole), found in pause_miss_why.json by its record and its gap; its
cause and why there, its patch-on QRS group, whether a P wave was learnt, judge_local's verdict, its largest
leftover and the gap's noise. Counted by cause, for each alert due, by group, by kind and length and by P wave.

Reads checkpoints/carry_recheck/pause_leftovers.json and checkpoints/carry_recheck/pause_miss_why.json; writes
checkpoints/carry_recheck/clean_miss_why.json.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import carry_recheck_eval as G  # noqa: E402
import pause_leftovers as PL  # noqa: E402
import pause_miss_why as PM  # noqa: E402

from munji_ai import config as C  # noqa: E402

BASE = G.BASE                                    # now_p, the app today
OUT_FILE = "clean_miss_why.json"


def target_of(r: dict) -> str | None:
    """The alert due that now_p did not send on a clean pause: pause (it sent none), asystole (a pause only, over
    config.ASYSTOLE_CRITICAL_SEC); None when it sent what was due, or the pause is not clean."""
    if not r.get("built_again") or not r.get("clean"):
        return None
    now = r["versions"].get(BASE)
    if now is None:
        return "pause"
    if now == "pause" and r["due"] == "asystole":
        return "asystole"
    return None


def joined(left_rows: list, why_rows: list) -> list:
    """Each clean pause now_p missed (target_of), with its row in pause_miss_why.json (by record and gap): [{record,
    start_sec, kind, gap_sec, gap_len_sec, target, cause, why, group, p_wave, verdict, left_max_mv, noise_mv}]; cause
    'not explained' when pause_miss_why.json has no row for it, or one for another alert due."""
    why = {(r["record"], tuple(r["gap"])): r for r in why_rows if r.get("gap")}
    out = []
    for r in left_rows:
        target = target_of(r)
        if target is None:
            continue
        w = why.get((r["record"], tuple(r["gap"])))
        found = w is not None and w.get("target") == target
        out.append({"record": r["record"], "start_sec": r["start_sec"], "kind": r["kind"], "gap_sec": r["gap_sec"],
                    "gap_len_sec": r["gap_len_sec"], "target": target,
                    "cause": w["cause"] if found else "not explained", "why": w.get("why", "") if found else "",
                    "group": r.get("group"), "p_wave": w.get("p_wave") if found else None,
                    "verdict": r.get("verdict"), "left_max_mv": r.get("left_max_mv"), "noise_mv": r.get("noise_mv")})
    return sorted(out, key=lambda x: (x["target"] != "pause", x["record"], x["start_sec"]))


def tally(rows: list) -> dict:
    """For each alert due: the causes, all and by patch-on QRS group, kind and length, and P wave."""
    out = {}
    for target in PM.LINES:
        rs = [r for r in rows if r["target"] == target]

        def by(f):
            d = {}
            for r in rs:
                d.setdefault(str(f(r)), Counter())[r["cause"]] += 1
            return {k: dict(v) for k, v in sorted(d.items())}

        out[target] = {"pauses": len(rs), "causes": dict(Counter(r["cause"] for r in rs)),
                       "by_group": by(lambda r: r["group"]), "by_case": by(lambda r: f"{r['kind']} {r['gap_sec']}"),
                       "by_p_wave": by(lambda r: "learnt" if r["p_wave"] else "none")}
    return out


def expected(rows: list) -> list:
    """The expected answer (docstring), on the clean pauses with no alert: [{name, what, value, n, as_expected}]."""
    rs = [r for r in rows if r["target"] == "pause"]
    n = len(rs)
    d1 = PL.share(sum(r["cause"] in ("decision layer", "cut") for r in rs), n)
    d2 = PL.share(sum(r["cause"] == "beat model check" for r in rs), n)
    return [{"name": "D1", "what": "more than half lost to the decision layer or cut", "value": d1, "n": n,
             "as_expected": None if d1 is None else d1 > 0.5},
            {"name": "D2", "what": "under a fifth lost to the beat model check", "value": d2, "n": n,
             "as_expected": None if d2 is None else d2 < 0.2}]


def report(rows: list, t: dict, exp: list) -> list:
    """The lines printed and kept."""
    groups = {"under": f"patch-on QRS under {C.SMALL_QRS_MV} mV", "over": f"{C.SMALL_QRS_MV} mV or more",
              "none": "no patch-on QRS"}
    lines = []
    for target, what in (("pause", "clean, no absence alert"),
                         ("asystole", f"clean, a pause only over {PM.LINES['asystole']:.0f} s")):
        tt = t[target]
        lines.append(f"  {what}: {tt['pauses']} pauses")
        if not tt["pauses"]:
            continue
        lines.append(f"    causes: {PM.counts(tt['causes'])}")
        lines.append("    " + PM.joined(tt["by_group"], groups))
        lines.append("    " + "; ".join(f"{k} s ({sum(d.values())}): {PM.counts(d)}" for k, d in tt["by_case"].items()))
        lines.append("    P wave " + PM.joined(tt["by_p_wave"]))
    lines.append("  each one:")
    for r in rows:
        lines.append(f"    {r['record'].split('/')[-1]} at {r['start_sec']:.0f} s: {r['kind']} "
                     f"{r['gap_len_sec']:.1f} s, {groups.get(str(r['group']), r['group'])}, judge_local "
                     f"{r['verdict']}, largest leftover {PM.num(r['left_max_mv'], '.2f', ' mV')}, noise "
                     f"{PM.num(r['noise_mv'], '.3f', ' mV')}; due {r['target']}: {r['cause']}"
                     + (f" ({r['why']})" if r["why"] else ""))
    lines.append("  the expected answer, set before looking:")
    for e in exp:
        word = ("nothing to judge" if e["as_expected"] is None else
                f"{e['value']:.0%} of {e['n']} -> " + ("as expected" if e["as_expected"] else "NOT as expected"))
        lines.append(f"    {e['name']}. {e['what']}: {word}")
    return lines


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--leftovers", type=Path, default=G.OUT / PL.OUT_FILE, help="pause_leftovers.py's results")
    ap.add_argument("--why", type=Path, default=G.OUT / PM.OUT_FILE, help="pause_miss_why.py's results")
    ap.add_argument("--out", type=Path, default=G.OUT)
    a = ap.parse_args(argv)
    for p, what in ((a.leftovers, "pause_leftovers.py"), (a.why, "pause_miss_why.py")):
        if not p.exists():
            print(f"no {p}: run experiments/{what} first")
            return 1
    left_rows = json.loads(a.leftovers.read_text())["rows"]
    why_rows = json.loads(a.why.read_text())["rows"]
    rows = joined(left_rows, why_rows)
    t = tally(rows)
    exp = expected(rows)
    lines = report(rows, t, exp)
    print("WHY THE APP TODAY MISSED THE CLEAN BUILT PAUSES (now_p, with the beat model check)\n" + "\n".join(lines))
    a.out.mkdir(parents=True, exist_ok=True)
    path = a.out / OUT_FILE
    path.write_text(json.dumps({"lines": lines, "expected": exp, "tally": t, "rows": rows,
                                "leftovers": str(a.leftovers), "why": str(a.why)}, indent=1, default=float))
    print(f"\nresults in {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
