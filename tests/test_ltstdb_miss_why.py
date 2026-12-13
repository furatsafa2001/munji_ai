"""Why now_p missed LTSTDB's real labelled alerts (experiments/ltstdb_miss_why.py), on fake records and a stand-in
beat model.

    python tests/test_ltstdb_miss_why.py
"""

import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import beat_check_eval as BC  # noqa: E402
import carry_recheck_eval as G  # noqa: E402
import ltstdb_miss_why as M  # noqa: E402
import test_beat_check_eval as TB  # noqa: E402
import test_beat_check_more as TM  # noqa: E402
import test_carry_recheck_eval as TC  # noqa: E402

from munji_ai import config as C  # noqa: E402

FS = C.TARGET_FS
ok = True
AS_IMPORTED = (G.VERSIONS, G.STEPS, G.MARKS, G.PAUSES_PER_RECORD, G.pause_case)


def check(name, cond, detail=""):
    global ok
    ok = ok and bool(cond)
    print(f"  {'PASS' if cond else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))


def record(folder: Path, name: str, unreadable: bool) -> list:
    """test_carry_recheck_eval.long_record at 1 mV on V5 (ML2 flat, first): a real 8 s pause at 200 s, labelled by
    its missing beats; unreadable: a 1.5 Hz wave of 0.7 mV peak to peak inside it, as a big patient's P or T waves
    could be. Its labelled gap (samples)."""
    x, idx = TC.long_record(sec=720.0, qrs=1.0, seed=3)
    if unreadable:
        k0, k1 = int(200.6 * FS), int(207.6 * FS)
        x[k0:k1] += 0.35 * np.sin(2 * np.pi * 1.5 * np.arange(k1 - k0) / FS)
    TM.write(folder, name, x, idx, sig_name=("ML2", "V5"), other=np.zeros(len(x)))
    k = int(np.argmax(np.diff(idx)))
    return [int(idx[k]), int(idx[k + 1])]


def results(gaps: dict) -> dict:
    """ltstdb_eval.json as it would be, each record's labelled alerts: its real pause, missed; a REAL one caught; one
    not REAL, missed; a REAL bradycardia, missed."""
    recs = {}
    for name, gap in gaps.items():
        lab = [{"t": gap[1] / FS + 2.0, "family": "absence", "gap": gap, "real_new": True, "verdict": "real",
                "why_new": "quiet; no beat of the patient's found in it"},
               {"t": 400.0, "family": "absence", "gap": [int(390 * FS), int(394 * FS)], "real_new": True,
                "verdict": "real", "why_new": "quiet"},
               {"t": 500.0, "family": "absence", "gap": [int(490 * FS), int(494 * FS)], "real_new": False,
                "verdict": "not real", "why_new": "beats found"},
               {"t": 600.0, "family": "brady", "gap": [0, 0], "real_new": True, "verdict": "real", "why_new": "slow"}]
        recs[name] = {"lead": "V5", "size_mv": 1.0, "hours": 0.2, "labelled": lab,
                      M.BASE: {M.CHECK: {"hits": [False, True, False, False], "false": {}}}}
    return {"records": recs}


def main() -> int:
    print("What to explain\n")
    js = results({"s20021": [100, 2100], "s20031": [300, 2300]})
    todo = M.todo_of(js)
    check("the REAL labelled alerts now_p missed only: an absence and a bradycardia of each record; not the one "
          "caught, not the one not REAL",
          [(n, a["family"], a["t"]) for n, a in todo] == [
              ("s20021", "absence", 2100 / FS + 2.0), ("s20021", "brady", 600.0),
              ("s20031", "absence", 2300 / FS + 2.0), ("s20031", "brady", 600.0)], str(todo))

    print("\nOn fake records\n")
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        extra, out, gate, beat = tmp / "extra", tmp / "out", tmp / "gate.pt", tmp / "beat.pt"
        gate.write_text("{}")
        beat.write_text("{}")
        gaps = {"s20021": record(extra / "ltstdb", "s20021", unreadable=True),
                "s20031": record(extra / "ltstdb", "s20031", unreadable=False)}
        res = tmp / "ltstdb_eval.json"
        res.write_text(json.dumps(results(gaps)))
        ann = M.annotations(extra, "s20021", gaps["s20021"])
        check("the annotations 6 s either side of the gap, with their symbols: the labelled beats, none inside",
              ann and all(v["symbol"] == "N" for v in ann) and ann[0]["t"] >= gaps["s20021"][0] / FS - 6.0
              and ann[-1]["t"] <= gaps["s20021"][1] / FS + 6.0
              and not any(gaps["s20021"][0] / FS < v["t"] < gaps["s20021"][1] / FS for v in ann), str(ann[:3]))
        keep = BC.RG.gate_blocks, BC.segmenter
        t0 = time.time()
        try:
            BC.RG.gate_blocks = lambda ckpt, sig: None
            BC.segmenter = lambda ckpt: TB.Sees(thr=4.0)
            none = M.main(["--results", str(tmp / "absent.json"), "--extra", str(extra), "--out", str(out)])
            rc = M.main(["--results", str(res), "--extra", str(extra), "--gate-ckpt", str(gate), "--beat-ckpt",
                         str(beat), "--out", str(out)])
        finally:
            BC.RG.gate_blocks, BC.segmenter = keep
        got = json.loads((out / M.OUT_FILE).read_text()) if (out / M.OUT_FILE).exists() else {}
        rows = {(w["record"], w["family"]): w for w in got.get("rows", [])}
        un, clean = rows.get(("s20021", "absence"), {}), rows.get(("s20031", "absence"), {})
        check("no results: refused, with what to run", none == 1)
        check("a real 8 s pause with a 0.7 mV wave inside, missed: run again over the whole record, not caught again; "
              "an asystole due; unreadable, the 0.7 mV inside named; every window on the gap with a piece over 3 s, "
              "none quiet; ours and the check found it in none",
              rc == 0 and un.get("cause") == "unreadable" and "mV inside" in un.get("why", "")
              and un.get("due") == "asystole" and un.get("windows", 0) > 0 and un.get("ours_on") == 0
              and un.get("check_on") == 0 and un.get("with_quiet_over") == 0 and un.get("sent") is None
              and un.get("best") and any(p["ptp"] is not None and p["ptp"] >= 0.5 for p in un["best"]["pieces"]),
              f"{un.get('cause')}: {un.get('why')}; {time.time() - t0:.0f} s")
        check("the same pause with nothing inside: this run catches it as the eval did not: not found again; its "
              "asystole on the gap among now_p's alerts near it",
              clean.get("cause") == "not found again" and clean.get("sent") == "asystole"
              and any(v["on_gap"] and v["kind"] == "asystole" for v in clean.get("near", [])),
              f"{clean.get('cause')}: {clean.get('why')}; {clean.get('near')}")
        check("a bradycardia: named, not explained",
              rows.get(("s20021", "brady"), {}).get("cause") == "not explained here"
              and rows.get(("s20031", "brady"), {}).get("cause") == "not explained here")
        lines = got.get("lines", [])
        text = "\n".join(lines)
        check("the report: the labelled gap and the alert due, the annotations around it, now_p's alerts near it, the "
              "windows, the cause, the best window's pieces; the expected answer last; a picture; written only to "
              "--out; carry_recheck_eval as it was",
              "an asystole due" in text and "annotations around it: " in text and "now_p's alerts within 120 s" in text
              and "CAUSE: unreadable" in text and "CAUSE: not found again" in text and "best window from" in text
              and lines[-1] == M.EXPECTED and got.get("pictures") and all(Path(f).exists() for f in got["pictures"])
              and all(str(Path(f)).startswith(str(out)) for f in got["pictures"])
              and sorted(p.name for p in out.iterdir()) == sorted([M.OUT_FILE, M.PIC_DIR])
              and (G.VERSIONS, G.STEPS, G.MARKS, G.PAUSES_PER_RECORD, G.pause_case) == AS_IMPORTED, text)
        res.write_text(json.dumps({"records": {"s20021": {"labelled": [], M.BASE: {M.CHECK: {"hits": []}}}}}))
        quiet = M.main(["--results", str(res), "--extra", str(extra), "--out", str(out)])
        check("nothing missed: says so, nothing to run", quiet == 0)

    print("\nALL CHECKS PASSED" if ok else "\nSOME CHECKS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
