"""Why the detector did not count the beats at the missed pause (experiments/ltstdb_beat_why.py), on a fake record.

    python tests/test_ltstdb_beat_why.py
"""

import json
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import ltstdb_beat_why as M  # noqa: E402
import test_beat_check_more as TM  # noqa: E402
import test_carry_recheck_eval as TC  # noqa: E402

from munji_ai import config as C  # noqa: E402

FS = C.TARGET_FS
ok = True


def check(name, cond, detail=""):
    global ok
    ok = ok and bool(cond)
    print(f"  {'PASS' if cond else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))


def record(folder: Path, name: str) -> list:
    """test_carry_recheck_eval.long_record at 1 mV on V5: a real 8 s pause at 200 s, its first edge beat a fifth of
    the others' size, as s30771's was. Its labelled gap (samples)."""
    x, idx = TC.long_record(sec=720.0, qrs=1.0, seed=3)
    small = int(idx[idx < 200 * FS].max())
    x[small - int(0.1 * FS):small + int(0.2 * FS)] *= 0.2
    TM.write(folder, name, x, idx, sig_name=("ML2", "V5"), other=np.zeros(len(x)))
    return [small, int(idx[idx >= 208 * FS].min())]


def main() -> int:
    print("Pieces\n")
    trace = [(0, 100, "threshold", 0.2, None), (0, 100, "search-back: size rule", 0.2, 1.0),
             (1, 300, "accepted: normal", 1.0, None), (1, 300, "memory: added", 1.0, None)]
    got = M.candidate_at(110, trace)
    check("the candidate nearest a beat within 150 ms: its events in order, its size and the size remembered; memory "
          "events left out; none that near: None",
          got == [{"what": "threshold", "size_mv": 0.2, "remembered_mv": None},
                  {"what": "search-back: size rule", "size_mv": 0.2, "remembered_mv": 1.0}]
          and M.candidate_at(200, trace) is None and M.candidate_at(290, trace)[0]["what"] == "accepted: normal",
          str(got))

    print("\nOn a fake record\n")
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        extra, out = tmp / "extra", tmp / "out"
        gap = record(extra / "ltstdb", "s20021")
        miss, res = tmp / "miss.json", tmp / "eval.json"
        absent = M.main(["--miss", str(tmp / "none.json"), "--results", str(res), "--extra", str(extra),
                         "--out", str(out)])
        miss.write_text(json.dumps({"rows": [
            {"record": "s20021", "family": "absence", "gap": gap, "cause": "unreadable",
             "best": {"bm_inside_sec": [203.0, 205.0]}},
            {"record": "s20021", "family": "brady", "cause": "not explained here"}]}))
        res.write_text(json.dumps({"records": {"s20021": {"lead": "V5", "size_mv": 1.0}}}))
        rc = M.main(["--miss", str(miss), "--results", str(res), "--extra", str(extra), "--out", str(out)])
        js = json.loads((out / M.OUT_FILE).read_text()) if (out / M.OUT_FILE).exists() else {}
        rows = js.get("rows", [])
        w = rows[0] if rows else {}
        beats = {b["where"]: b for b in w.get("beats", [])}
        start = beats.get("the pause's start", {})
        others = [b for b in w.get("beats", []) if b["where"] in ("before", "after", "the pause's end")]
        check("no results: refused, with what to run", absent == 1)
        check("the absence only (the bradycardia left); the beats within 2 s of the gap, the edge beats too, each with "
              "its symbol and size; the small one at the pause's start about a fifth of the others",
              rc == 0 and len(rows) == 1 and start and start["symbol"] == "N" and others
              and all(b["symbol"] == "N" for b in others) and "the pause's end" in beats
              and start["size_mv"] < 0.35 * np.median([b["size_mv"] for b in others]),
              f"{start.get('size_mv')}; {[round(b['size_mv'], 2) for b in others]}")
        check("in every window holding them the detector counts the others; the small one it turns down in most, "
              "what turned it down read from its trace; the detector here as rate_engine's in every window",
              others and all(b["counted"] == b["windows"] > 0 for b in others) and start["windows"] > 0
              and start["counted"] * 2 < start["windows"] and start["turned_down"]
              and sum(start["turned_down"].values()) == start["windows"] - start["counted"]
              and w["same_as_engine"] is True, f"{start.get('counted')} of {start.get('windows')}: "
              f"{start.get('turned_down')}")
        check("the beat model's beats inside: each one's size and place by the gap's edge beats",
              [b["t"] for b in w.get("bm_inside", [])] == [203.0, 205.0]
              and all(b["size_mv"] < 0.15 and b["place"] == "between" for b in w["bm_inside"]), str(w.get("bm_inside")))
        lines = js.get("lines", [])
        text = "\n".join(lines)
        check("the report: the pause, each beat near it, what turned the small one down, the beat model's beats, the "
              "expected answer last; written only to --out",
              "the true pause from" in text and "(the pause's start)" in text and "turned down:" in text
              and "the beat model's beats inside the pause: 203.00 s" in text and lines[-1] == M.EXPECTED
              and sorted(p.name for p in out.iterdir()) == [M.OUT_FILE], text)
        miss.write_text(json.dumps({"rows": [{"record": "s20021", "family": "brady"}]}))
        none = M.main(["--miss", str(miss), "--results", str(res), "--extra", str(extra), "--out", str(out)])
        check("no missed pause explained: says so", none == 0)

    print("\nALL CHECKS PASSED" if ok else "\nSOME CHECKS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
