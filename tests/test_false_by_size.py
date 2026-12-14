"""False rate alerts a day by patch-on QRS size (experiments/false_by_size.py), on a built results file.

    python tests/test_false_by_size.py
"""

import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))

import false_by_size as F  # noqa: E402

ok = True


def check(name, cond, detail=""):
    global ok
    ok = ok and bool(cond)
    print(f"  {'PASS' if cond else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))


def rec(hours, size, false, group=None):
    r = {"hours": hours, "size_mv": size, F.VERSION: {F.CHECK: {"false": false}, "ours": {"false": {"brady": 99}}},
         "gap_p": {F.CHECK: {"false": {"brady": 99}}}}
    if group:
        r["group"] = group
    return r


def built(over_false: dict) -> dict:
    return {"records": {
        "icentia_new/a_s00": rec(1.0, 0.9, {}, "over"),
        "icentia_new/b_s00": rec(1.0, 0.7, over_false, "over"),
        "icentia_new/c_s00": rec(1.0, 0.2, {"absence": 6, "brady": 4}, "under"),
        "icentia_new/d_s00": rec(1.0, None, {"brady": 1}),
        "edb/e0103": rec(2.0, 1.5, {}),
        "icentia_seen/p02756_s00": rec(1.0, 0.1, {"absence": 50}),
        "cinc/a103l": {"kind": "alarm"}}}


def main() -> int:
    print("\nThe counts\n")
    m = F.measure(built({"absence": 1, "tachy": 1})["records"])
    ic = m["icentia_new"]
    check("every Icentia11k record: 13 false in 4 h, 78 a day, by family",
          ic["all"]["false"] == 13 and abs(ic["all"]["per_day"] - 78.0) < 1e-9
          and ic["all"]["by_family"] == {"absence": 7, "brady": 5, "tachy": 1}, str(ic["all"]["by_family"]))
    check("0.5 mV or more: 2 false in 2 h, 24 a day; one record with none; the worst make all",
          ic["over"]["false"] == 2 and abs(ic["over"]["per_day"] - 24.0) < 1e-9 and ic["over"]["no_false"] == 1
          and abs(ic["over"]["worst_share"] - 1.0) < 1e-9)
    check("under 0.5 mV: 240 a day; no template from the size when no group was stored: 24 a day",
          abs(ic["under"]["per_day"] - 240.0) < 1e-9 and ic["none"]["records"] == 1
          and abs(ic["none"]["per_day"] - 24.0) < 1e-9)
    check("the share from patients under 0.5 mV: 10 of 13", abs(ic["under_share"] - 10 / 13) < 1e-9)
    check("only now_p with the beat model check is read (not ours, not gap_p)", ic["all"]["false"] == 13)
    check("the seen patients and CinC are left out; a source with no records is skipped",
          set(m) == {"icentia_new", "edb", "over_all"})
    check("every source at 0.5 mV or more together: 3 records (EDB's from its size), 2 false in 4 h",
          m["over_all"]["records"] == 3 and m["over_all"]["false"] == 2 and abs(m["over_all"]["hours"] - 4.0) < 1e-9)
    check("the worst records listed, those with none left out",
          [w["record"] for w in m["over_all"]["worst"]] == ["icentia_new/b_s00"])
    check("above the aim: the signal size alone will not reach it", F.verdict(m).startswith(
        "patients with a normal-size QRS are above the aim"))
    m0 = F.measure(built({})["records"])
    check("at the aim (0 a day at 0.5 mV or more): the signal size is the lever",
          F.verdict(m0).startswith("patients with a normal-size QRS are at the aim"))
    check("no Icentia11k record at 0.5 mV or more: nothing to judge",
          F.verdict(F.measure({"edb/e0103": rec(2.0, 1.5, {})})).startswith("no Icentia11k"))
    lines = F.lines_of(m)
    check("the lines: sources, groups, the expectation and what follows", any(s.startswith("Icentia11k") for s in lines)
          and any("QRS 0.5 mV or more" in s for s in lines) and lines[-2].startswith("expected")
          and lines[-1].startswith("-> "))

    print("\nThe script\n")
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        res, out = tmp / "gap_search_eval.json", tmp / "out"
        check("no results file: refused", F.main(["--results", str(res), "--out", str(out)]) == 1)
        res.write_text(json.dumps({"records": {"cinc/a103l": {"kind": "alarm"}}}))
        check("no recording in it: refused", F.main(["--results", str(res), "--out", str(out)]) == 1)
        res.write_text(json.dumps({"records": {"edb/e0103": {"hours": 1.0, "size_mv": 1.0, "gap_p": {}}}}))
        check("another run's file (no now_p): refused", F.main(["--results", str(res), "--out", str(out)]) == 1)
        res.write_text(json.dumps(built({"absence": 1, "tachy": 1})))
        rc = F.main(["--results", str(res), "--out", str(out)])
        got = json.loads((out / F.OUT_FILE).read_text()) if (out / F.OUT_FILE).exists() else {}
        check("the run: results written in --out only", rc == 0 and got.get("verdict", "").startswith(
            "patients with a normal-size QRS are above the aim") and [p.name for p in out.iterdir()] == [F.OUT_FILE])
    print("\n" + ("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
