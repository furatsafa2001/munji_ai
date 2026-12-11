"""Why the app today missed the clean built pauses (experiments/clean_miss_why.py), on made-up results of
pause_leftovers.py and pause_miss_why.py: the pauses taken, joined by record and gap, the counts, the expected answer,
the report and the script.

    python tests/test_clean_miss_why.py
"""

import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))

import clean_miss_why as W  # noqa: E402

ok = True


def check(name, cond, detail=""):
    global ok
    ok = ok and bool(cond)
    print(f"  {'PASS' if cond else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))


def left(rec, gap, clean, now, gap_len=4.8, built=True, group="under"):
    """A pause_leftovers.py row, made up."""
    return {"record": rec, "start_sec": float(gap[0]) / 250, "kind": "asystole", "gap_sec": 8.0 if gap_len > 6 else 4.5,
            "gap_len_sec": gap_len, "gap": list(gap), "verdict": "real", "due": "asystole" if gap_len > 6 else "pause",
            "versions": {"now_p": now, "carry_a": now, "carry_g": now}, "built_again": built, "clean": clean,
            "group": group, "left_max_mv": 0.08, "noise_mv": 0.03}


def why(rec, gap, target, cause, p_wave=False):
    """A pause_miss_why.py row, made up."""
    return {"record": rec, "gap": list(gap), "target": target, "cause": cause, "why": f"why {cause}",
            "p_wave": p_wave}


def main() -> int:
    lefts = [left("edb/a", (100, 1300), True, None), left("edb/b", (200, 2300), True, None, gap_len=8.4),
             left("edb/c", (300, 2400), True, "pause", gap_len=8.4), left("edb/d", (400, 1600), True, "pause"),
             left("edb/e", (500, 1700), False, None), left("edb/f", (600, 1800), True, None),
             left("edb/g", (700, 1900), True, None, built=False),
             left("edb/h", (800, 2000), True, None, group="over")]
    whys = [why("edb/a", (100, 1300), "pause", "decision layer"), why("edb/b", (200, 2300), "pause", "cut", True),
            why("edb/c", (300, 2400), "asystole", "cut"), why("edb/h", (800, 2000), "asystole", "cut"),
            why("edb/a", (101, 1300), "pause", "unreadable")]
    rows = W.joined(lefts, whys)
    check("the clean pauses with no alert (due a pause or more) and those over 6 s with a pause only (due an "
          "asystole), joined by record and gap; one missing there, or there for another alert due, not explained",
          [(r["record"], r["target"], r["cause"]) for r in rows]
          == [("edb/a", "pause", "decision layer"), ("edb/b", "pause", "cut"), ("edb/f", "pause", "not explained"),
              ("edb/h", "pause", "not explained"), ("edb/c", "asystole", "cut")]
          and rows[1]["p_wave"] is True and rows[0]["why"] == "why decision layer", f"{rows}")
    t = W.tally(rows)
    e = {x["name"]: x for x in W.expected(rows)}
    check("counted by cause, group, case and P wave; the expected answer: D1 2 of 4, not more than half; D2 none, "
          "as expected",
          t["pause"]["pauses"] == 4 and t["pause"]["causes"] == {"decision layer": 1, "cut": 1, "not explained": 2}
          and t["pause"]["by_group"] == {"over": {"not explained": 1},
                                         "under": {"decision layer": 1, "cut": 1, "not explained": 1}}
          and t["asystole"]["causes"] == {"cut": 1}
          and (e["D1"]["value"], e["D1"]["as_expected"]) == (0.5, False)
          and (e["D2"]["value"], e["D2"]["as_expected"]) == (0.0, True)
          and all(x["as_expected"] is None for x in W.expected([])), json.dumps(t["pause"]))
    lines = W.report(rows, t, W.expected(rows))
    check("the report: each alert due, each pause with its cause and why, the expected answer",
          any("clean, no absence alert: 4 pauses" in ln for ln in lines)
          and any("a at 0 s: asystole 4.8 s" in ln and "due pause: decision layer (why decision layer)" in ln
                  for ln in lines)
          and any("D1" in ln and "50% of 4 -> NOT as expected" in ln for ln in lines), "\n" + "\n".join(lines))
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        (tmp / "left.json").write_text(json.dumps({"rows": lefts}))
        (tmp / "why.json").write_text(json.dumps({"rows": whys}))
        missing = W.main(["--leftovers", str(tmp / "none.json"), "--why", str(tmp / "why.json")])
        rc = W.main(["--leftovers", str(tmp / "left.json"), "--why", str(tmp / "why.json"), "--out", str(tmp / "o")])
        out = json.loads((tmp / "o" / W.OUT_FILE).read_text())
    check("the script: a result missing, refused; otherwise written to --out",
          missing == 1 and rc == 0 and len(out["rows"]) == 5 and len(out["expected"]) == 2)

    print("\n" + ("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
