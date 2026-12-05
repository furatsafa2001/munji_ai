"""What is behind the rate alerts still wrong (experiments/alerts_left.py), on fake records and a stand-in beat
model.

    python tests/test_alerts_left.py
"""

import json
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import alerts_left as A  # noqa: E402
import beat_check_eval as BC  # noqa: E402
import beat_check_more as BM  # noqa: E402
import test_beat_check_eval as TB  # noqa: E402
import test_beat_check_more as TM  # noqa: E402
import test_rate_alert_why as T  # noqa: E402

from munji_ai import config as C  # noqa: E402

FS = C.TARGET_FS
ok = True


def check(name, cond, detail=""):
    global ok
    ok = ok and bool(cond)
    print(f"  {'PASS' if cond else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))


def fake_ecg(sec=300.0, seed=51):
    """1 mV beats at 70 bpm, all labelled, but: no labels from 100 to 105 s (the beats are there), and beats of
    0.08 mV from 200 to 206 s (labelled)."""
    big, idx = T.ecg(sec, [1.0], seed=seed)
    small, idx2 = T.ecg(sec, [0.08], seed=seed + 1)
    assert np.array_equal(idx, idx2)
    x = big.copy()
    a, b = int(200 * FS), int(206 * FS)
    x[a:b] = small[a:b]
    labels = idx[(idx < 100 * FS) | (idx >= 105 * FS)]
    return x, labels


def main() -> int:
    print("\nThe sorting\n")
    check("not covered first", A.why_left(False, [0.05], [False]) == "not covered")
    check("most missed labels under the floor", A.why_left(True, [0.1, 0.12, 0.9], [False, False, False])
          == "under the floor")
    check("half under the floor is not most", A.why_left(True, [0.1, 0.9], [False, False]) == "beat model missed")
    check("a label over the floor the beat model missed too", A.why_left(True, [0.9, 0.8], [True, False])
          == "beat model missed")
    check("the beat model found every one over the floor: other", A.why_left(True, [0.9], [True]) == "other")
    check("no missed label: other", A.why_left(True, [], []) == "other")
    check("quiet gap, ours counted something inside", A.why_quiet(1, True) == "counted")
    check("quiet gap, ours alerted nearby", A.why_quiet(0, True) == "nearby")
    check("quiet gap, otherwise", A.why_quiet(0, False) == "other")
    check("brady: the gate held it", A.why_brady(False, 5, 5, True) == "gate")
    check("brady: T waves", A.why_brady(True, 4, 3, False) == "T waves")
    check("brady: extra beats elsewhere", A.why_brady(True, 4, 2, False) == "extra")
    check("brady: nearby", A.why_brady(True, 1, 0, True) == "nearby")
    check("brady: other", A.why_brady(True, 1, 0, False) == "other")
    al = [(100.0, "absence"), (300.0, "brady")]
    check("nearby: same family within 60 s only", A.nearby(150.0, "absence", al)
          and not A.nearby(170.0, "absence", al) and not A.nearby(100.0, "brady", al))
    n = 10000
    check("a gap trimmed as the engine trims; the window's edges are not",
          A.trimmed_gap([1000, 3000], n) == (1000 + BC.W.AFTER, 3000 - BC.W.BEFORE)
          and A.trimmed_gap([0, 3000], n) == (0, 3000 - BC.W.BEFORE)
          and A.trimmed_gap([1000, n - 1], n) == (1000 + BC.W.AFTER, n - 1))
    items = [("p1", i) for i in range(10)] + [("p2", 0), ("p3", 0)]
    pick = A.spread(items, 4)
    check("pictures spread over patients", [p for p, _ in pick] == ["p1", "p2", "p3", "p1"], str(pick))
    res = {"records": {
        "icentia_new/a": {"labelled": {"absence": 2}, "cand": {"ours": {"caught": {"absence": 1}, "false": {}},
                                                               "beat_check": {"false": {}}}},
        "icentia_new/b": {"labelled": {}, "cand": {"ours": {"caught": {}, "false": {"brady": 2}},
                                                   "beat_check": {"false": {"brady": 1}}}},
        "edb/c": {"labelled": {"brady": 1}, "cand": {"ours": {"caught": {"brady": 1}, "false": {}},
                                                     "beat_check": {"false": {"tachy": 3}}}},
        "cinc/d": {"labelled": {"absence": 1}, "cand": {"ours": {"caught": {}}, "beat_check": {"false": {}}}}}}
    check("records to explain: a missed label (no beat model), a false alert left (beat model), not the rest",
          A.to_explain(res) == {"icentia_new/a": False, "icentia_new/b": True})

    print("\nOne record, end to end (a stand-in beat model, no gate)\n")
    keep_seg = BC.segmenter
    BC.segmenter = lambda ckpt: TB.Sees()
    try:
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            x, labels = fake_ecg()
            pid = BM.candidates()[0]
            TM.write(tmp / "extra" / "icentia11k" / Path(BM.rel(pid)).parent, f"{pid}_s00", x, labels)
            tag, name, r, note = A.record_job(("icentia_new", "icentia11k", f"{pid}_s00", tmp / "extra", None, "x.pt",
                                               True))
            miss = [m for m in (r or {}).get("missed", []) if m["family"] == "absence"]
            left = [m for m in (r or {}).get("left", []) if m["family"] == "absence"]
            check("labels missing where the beats are: a labelled pause ours does not match, beats nobody labelled",
                  r is not None and any(m["class"] == "unlabelled" and 100 <= m["t"] <= 150 for m in miss),
                  note or str([(m["t"], m["class"]) for m in miss]))
            check("beats of 0.08 mV: a false pause the check leaves, the labels under the floor",
                  any(m["why"] == "under the floor" and m["whole"] and m["under_floor"] >= 3 for m in left),
                  str([(m["t"], m["why"], m["missed"], m["under_floor"]) for m in left]))
            check("every alert keeps what its picture needs", all({"labels", "ours", "start"} <= set(m)
                                                                  for m in miss + left)
                  and all("bm" in m for m in left))
            tag, name, r2, note = A.record_job(("icentia_new", "icentia11k", f"{pid}_s00", tmp / "extra", None,
                                                "x.pt", False))
            check("without the beat model: question 1 only", r2 is not None and r2["left"] == []
                  and len(r2["missed"]) == len(r["missed"]) and r2["with_bm"] is False, note)
    finally:
        BC.segmenter = keep_seg

    print("\nThe script\n")
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        before = TB.snapshot("checkpoints/beat_check")
        raw, extra, out = tmp / "raw", tmp / "extra", tmp / "out"
        gate, beat, results = tmp / "gate.pt", tmp / "beat.pt", tmp / "beat_check_more.json"
        x, labels = fake_ecg(seed=61)
        pid = BM.candidates()[1]
        TM.write(extra / "icentia11k" / Path(BM.rel(pid)).parent, f"{pid}_s00", x, labels)
        edb = TM.names_not_test("edb", [f"e0{k:03d}" for k in range(103, 200)], 1)[0]
        TM.write(raw / "edb", edb, x, labels, sig_name=("V5",))
        TM.write(raw / "nsrdb", "16420", x, labels, sig_name=("ECG1",))
        nothing = {"labelled": {}, "cand": {"ours": {"caught": {}, "false": {}}, "beat_check": {"false": {}}}}
        some = {"labelled": {"absence": 1}, "cand": {"ours": {"caught": {}, "false": {"absence": 1}},
                                                     "beat_check": {"false": {"absence": 1}}}}
        results.write_text(json.dumps({"records": {f"icentia_new/{pid}_s00": some, f"edb/{edb}": nothing}}))
        args = ["--raw", str(raw), "--extra", str(extra), "--results", str(results), "--gate-ckpt", str(gate),
                "--beat-ckpt", str(beat), "--workers", "1", "--out", str(out)]
        check("no quality gate: refused", A.main(args) == 1)
        gate.write_text("{}")
        beat.write_text("{}")
        keep = BC.RG.gate_blocks, BC.segmenter
        BC.RG.gate_blocks = lambda ckpt, sig: None
        BC.segmenter = lambda ckpt: TB.Sees()
        try:
            rc = A.main(args)
        finally:
            BC.RG.gate_blocks, BC.segmenter = keep
        got = json.loads((out / A.OUT_FILE).read_text()) if (out / A.OUT_FILE).exists() else {}
        recs = got.get("records", {})
        check("only the records with something to explain, and NSRDB for question 1",
              rc == 0 and set(recs) == {f"icentia_new/{pid}_s00", "nsrdb/16420"}
              and recs[f"icentia_new/{pid}_s00"]["with_bm"] is True and recs["nsrdb/16420"]["with_bm"] is False,
              f"rc {rc}, {sorted(recs)}, notes {got.get('notes')}")
        pics = got.get("pictures", [])
        check("pictures of the missed and the left, written only to --out",
              any("left_absence_under_the_floor" in p for p in pics) and all(Path(p).exists() for p in pics)
              and all(str(out) in p for p in pics) and TB.snapshot("checkpoints/beat_check") == before,
              str([Path(p).name for p in pics]))
        check("the summary names both questions", any(ln.startswith("1.") for ln in got.get("lines", []))
              and any(ln.startswith("2.") for ln in got.get("lines", [])))

    print("\n" + ("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
