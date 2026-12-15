"""experiments/beat_check_v3_eval.py: its checkpoint refusal and its bars, on made-up results (no data, no models).

    python tests/test_beat_check_v3_eval.py

Expected (written 14 December 2026, before the first run)
    exported        a checkpoint whose SHA-256 is the export's: True; another file: False
    per_24h         5 false alerts in 12 h: 10 per 24 h, by family as counted
    lost_labelled   a REAL alert hit without the check and missed with it is lost; an UNSURE one is listed apart; one
                    missed both ways or hit both ways is not lost
    weaker_pauses   asystole -> pause and pause -> none are weaker; none -> pause and the same are not
    judge           every source, CinC true alarms and 200 clean built pauses with a pause alert: PASS; then, each
                    alone, a REAL alert lost fails D, a CinC true alarm lost fails B, a synthetic answer lost fails C,
                    a record that failed fails A (a CinC record without signal does not), a built pause weaker fails I;
                    199 pause alerts: not judged; a source missing: not judged
"""

import copy
import hashlib
import importlib.util
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

spec = importlib.util.spec_from_file_location("beat_check_v3_eval", ROOT / "experiments" / "beat_check_v3_eval.py")
V = importlib.util.module_from_spec(spec)
sys.modules["beat_check_v3_eval"] = V
spec.loader.exec_module(V)

OURS, CHECK = V.OURS, V.CHECK
ok = True


def check(name, cond, detail=""):
    global ok
    ok = ok and bool(cond)
    print(f"  {'PASS' if cond else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))


def record(hits_o, hits_c, labelled, false_o=None, false_c=None, hours=12.0, pauses=()):
    return {"hours": hours, "size_mv": 1.0, "template": True, "errors": [], "labelled": labelled, "hr_ok": 9,
            "hr_n": 10, OURS: {"false": dict(false_o or {}), "hits": list(hits_o)},
            CHECK: {"false": dict(false_c or {}), "hits": list(hits_c)}, "pauses": list(pauses)}


def alert(t, family="absence", real=True, unsure=False):
    return {"t": t, "family": family, "real_new": real, "unsure": unsure}


def built(o, c, clean=True, centre=250 * 400):
    return {"built": True, "clean": clean, "centre": centre, "engines": {OURS: {"kind": o}, CHECK: {"kind": c}}}


def cinc(kind="asystole", true=True, o=True, c=True):
    return {"kind": kind, "true": true, "raised": {OURS: o, CHECK: c, "beat_check_asys": c}, "errors": [],
            "size_mv": 1.0, "template": True}


def full():
    """A run that passes: every source, CinC true alarms, 200 clean built pauses with a pause alert both ways."""
    per = {"cinc/a1": cinc(), "cinc/b2": cinc("bradycardia", True),
           "cinc/t3": cinc("tachycardia", False, o=False, c=False)}
    pauses = [built("pause", "pause", centre=250 * (400 + k)) for k in range(200)]
    per["icentia_new/p1_s00"] = record([True, False], [True, False], [alert(10.0), alert(20.0, real=False)],
                                       {"absence": 4}, {"absence": 2}, pauses=pauses)
    for key in ("edb/e1", "fantasia/f1", "ltstdb/s1"):
        per[key] = record([True], [True], [alert(30.0, "brady")])
    syn = {"case1": {"right": "brady", OURS: ["sustained_bradycardia"], CHECK: ["sustained_bradycardia"],
                     "errors": []}}
    return per, syn


def main() -> int:
    print("exported")
    tmp = Path(tempfile.mkdtemp())
    ck = tmp / "beat.pt"
    ck.write_bytes(b"made-up checkpoint")
    (tmp / "beat_segmenter.json").write_text(json.dumps(
        {"checkpoint": {"sha256": hashlib.sha256(ck.read_bytes()).hexdigest()}}))
    check("the export's checkpoint", V.exported("beat", ck, tmp)[0] is True)
    other = tmp / "other.pt"
    other.write_bytes(b"another")
    check("another file refused", V.exported("beat", other, tmp)[0] is False)

    print("per_24h")
    recs = {"x/a": record([], [], [], {"absence": 3, "brady": 2}, {}, hours=12.0)}
    got = V.per_24h(recs, OURS)
    check("5 in 12 h is 10 per 24 h", abs(got[0] - 10.0) < 1e-9 and got[1] == {"absence": 6.0, "brady": 4.0},
          str(got))

    print("lost_labelled")
    lab = [alert(1.0), alert(2.0, real=False, unsure=True), alert(3.0), alert(4.0)]
    real, unsure, counts = V.lost_labelled({"x/a": record([True, True, False, True], [False, False, False, True], lab)})
    check("the REAL one lost, the UNSURE apart, the others not", real == ["x/a absence at 1.0 s"]
          and unsure == ["x/a absence at 2.0 s"], f"{real} {unsure}")
    check("counts: 3 REAL, 2 without, 1 with", counts["absence"] == [3, 2, 1], str(counts))

    print("weaker_pauses")
    rows = [built("asystole", "pause"), built("pause", None), built(None, "pause"), built("pause", "pause"),
            built("asystole", "asystole")]
    w = V.weaker_pauses(rows)
    check("two weaker", [(p["engines"][OURS]["kind"], p["engines"][CHECK]["kind"]) for p in w]
          == [("asystole", "pause"), ("pause", None)], str(w))

    print("judge")
    per, syn = full()
    lines, passed, bars = V.judge(per, syn, [], True)
    check("the passing run passes", passed is True, "; ".join(x for x in lines if "->" in x or "LOST" in x))

    p2, s2 = full()
    p2["icentia_new/p1_s00"][CHECK]["hits"] = [False, False]
    check("a REAL alert lost fails D", V.judge(p2, s2, [], True)[2]["D"] is False
          and V.judge(p2, s2, [], True)[1] is False)

    p2, s2 = full()
    p2["cinc/a1"] = cinc(c=False)
    check("a CinC true alarm lost fails B", V.judge(p2, s2, [], True)[2]["B"] is False)

    p2, s2 = full()
    s2["case1"][CHECK] = []
    check("a synthetic answer lost fails C", V.judge(p2, s2, [], True)[2]["C"] is False)

    p2, s2 = full()
    check("a record that failed fails A", V.judge(p2, s2, [("edb/e2", "ValueError: x")], True)[2]["A"] is False)
    check("a CinC record without signal does not",
          V.judge(p2, s2, [("cinc/a2", "no signal in the 50 s before the alarm")], True)[2]["A"] is True)

    p2, s2 = full()
    p2["icentia_new/p1_s00"]["pauses"][0] = built("pause", None)
    check("a built pause weaker fails I", V.judge(p2, s2, [], True)[2]["I"] is False)

    p2, s2 = full()
    p2["icentia_new/p1_s00"]["pauses"] = p2["icentia_new/p1_s00"]["pauses"][:199]
    check("199 pause alerts: not judged", V.judge(p2, s2, [], True)[1] is None)

    p2, s2 = full()
    del p2["ltstdb/s1"]
    check("a source missing: not judged", V.judge(p2, s2, [], True)[1] is None)

    p2 = copy.deepcopy(full()[0])
    check("a quick look: not judged", V.judge(p2, full()[1], [], False)[1] is None)

    print("\nall passed" if ok else "\nSOME FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
