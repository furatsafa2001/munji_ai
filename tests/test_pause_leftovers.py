"""What the build left in the built pauses (experiments/pause_leftovers.py), on built records: the pauses taken from
the run's results, the alert due and the bands, a pause built clean and one with a leftover, the counts and the
expected answer, a record's job and the script.

    python tests/test_pause_leftovers.py
"""

import json
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import beat_check_eval as BC  # noqa: E402
import beat_check_more as BM  # noqa: E402
import carry_recheck_eval as G  # noqa: E402
import pause_leftovers as L  # noqa: E402
import test_beat_check_more as TM  # noqa: E402
import test_pause_miss_why as TP  # noqa: E402
import test_real_check_eval as TR  # noqa: E402

from munji_ai import config as C  # noqa: E402

FS = C.TARGET_FS
ok = True


def check(name, cond, detail=""):
    global ok
    ok = ok and bool(cond)
    print(f"  {'PASS' if cond else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))


def made(clean, now, gap_sec=4.5, gap_len=4.8, left=0.1, fixes=None, group="over", verdict="real", built=True):
    """A row as pause_left gives it, made up: now_p's alert now, the fixes' as now_p's unless given."""
    v = {"now_p": now, "carry_a": now, "carry_g": now, **(fixes or {})}
    return {"record": "edb/e1", "start_sec": 100.0, "kind": "asystole", "gap_sec": gap_sec, "gap_len_sec": gap_len,
            "verdict": verdict, "due": "asystole" if gap_len > 6 else "pause", "versions": v, "built_again": built,
            "why": "" if built else "built differently", "n_taken": 5, "noise_mv": 0.04, "left_max_mv": left,
            "left_max_share": left, "left_median_mv": left / 2, "clean": clean, "group": group}


def main() -> int:
    print("The built pauses\n")
    js = {"records": {
        "edb/e1": {"pauses": [{"built": True, "kind": "asystole"}, {"built": False, "why_not": "no median beat"}]},
        "fantasia/f1": {"pauses": [{"built": True, "kind": "block"}, {"built": True, "kind": "asystole"}]},
        "icentia_seen/p9_s00": {"pauses": [{"built": True}]}, "cinc/a1": {"true": True},
        "icentia_new/p1_s00": {"pauses": []}}}
    todo = L.todo_of(js)
    check("every built pause of the three sources, by record; the ones not built, the records looked at already and "
          "CinC left out", [(k, len(ps)) for k, ps in todo] == [("edb/e1", 1), ("fantasia/f1", 2)], f"{todo}")
    check("the alert due: an asystole over 6 s, else a pause; the largest leftover's bands",
          L.due_of({"gap_len_sec": 8.2}) == "asystole" and L.due_of({"gap_len_sec": 5.9}) == "pause"
          and L.band_of(0.05) == "0.00 to 0.10 mV" and L.band_of(0.1) == "0.10 to 0.15 mV"
          and L.band_of(0.149) == "0.10 to 0.15 mV" and L.band_of(0.3) == "0.25 to 0.50 mV"
          and L.band_of(0.9) == "0.50 mV or more" and L.CLEAN_MV == C.QRS_MIN_AMP_MV == 0.15)

    print("\nA pause built clean, and one with a leftover\n")
    sig, beats, _ = TR.record(minutes=12, qrs=1.0, p_mv=0.15, rr=0.85)
    skip = np.zeros(len(sig), bool)
    w = G.pause_windows(beats, skip, len(sig))
    c = w[1][0]
    p = TP.row_of(sig, beats, c, "asystole", 4.5, "pause")
    r = L.pause_left("edb/rec", p, sig, beats)
    check("built again, the same gap: the beats taken out each measured, what is left small next to them, every "
          "leftover under the floor: clean; each version's alert as the run had it",
          r["built_again"] and r["n_taken"] >= 4 and r["clean"] and r["left_max_mv"] < 0.15
          and r["left_max_share"] < 0.1 and 0 < r["noise_mv"] < 0.1 and r["due"] == "pause"
          and r["versions"] == dict.fromkeys(G.VERSIONS, "pause"), f"{r}")
    rem = beats[(beats > p["gap"][0]) & (beats < p["gap"][1])]
    G.build_pause = TP.with_added(lambda y_, g_: TP.spike(y_, int(rem[2]), 0.3))
    try:
        r2 = L.pause_left("edb/rec", p, sig, beats)
    finally:
        G.build_pause = TP.KEEP_BUILD
    r3 = L.pause_left("edb/rec", dict(p, gap=[1, 2]), sig, beats)
    check("0.3 mV left at one beat taken out: not clean, that leftover the largest; a gap built otherwise: named, not "
          "measured", not r2["clean"] and 0.3 <= r2["left_max_mv"] < 0.45 and r2["left_max_share"] > 0.2
          and not r3["built_again"] and r3["why"] == "built differently" and "clean" not in r3,
          f"{r2['left_max_mv']:.3f} mV, {r2['left_max_share']:.0%}")

    print("\nThe counts and the expected answer\n")
    rows = ([made(True, "pause", left=x) for x in (0.05, 0.12, 0.08)]
            + [made(True, "pause", gap_sec=8.0, gap_len=8.4, left=0.14, fixes={"carry_a": None})]
            + [made(False, k, left=x, group="under") for k in ("pause", None) for x in (0.2, 0.3, 0.6)]
            + [made(False, None, built=False)])
    t = L.tally(rows)
    e = {x["name"]: x for x in L.expected(t)}
    check("counted: clean 4, now_p alerting on 4, as strong as due on 3 (an 8 s one a pause only); not clean 6, "
          "alerting on 3; by group and band; carry_a's miss on a clean one named; the one not built again apart",
          t["built"] == 11 and t["built_again"] == 10
          and t["all"] == {"clean": {"pauses": 4, "alerted": 4, "strong": 3},
                           "not clean": {"pauses": 6, "alerted": 3, "strong": 3}}
          and t["by_group"]["under"]["not clean"]["pauses"] == 6 and t["by_group"]["over"]["clean"]["pauses"] == 4
          and list(t["by_band"]) == ["0.00 to 0.10 mV", "0.10 to 0.15 mV", "0.15 to 0.25 mV", "0.25 to 0.50 mV",
                                     "0.50 mV or more"]
          and t["by_band"]["0.50 mV or more"] == {"pauses": 2, "alerted": 1}
          and t["fixes_on_clean"]["carry_a"]["lost"] == 1 and t["fixes_on_clean"]["carry_g"]["lost"] == 0
          and t["fixes_on_clean"]["carry_a"]["which"] == ["e1 at 100 s (asystole 8.4 s)"], json.dumps(t["all"]))
    check("the expected answer: C1 4 of 10 clean, as expected; C2 all 4 alerted, as expected; C3 50 points lower, "
          "as expected; all clean: C1 not, C3 nothing to judge",
          [(x["name"], x["n"], x["as_expected"]) for x in e.values()]
          == [("C1", 10, True), ("C2", 4, True), ("C3", 6, True)]
          and np.isclose(e["C1"]["value"], 0.4) and np.isclose(e["C3"]["value"], 0.5)
          and [x["as_expected"] for x in L.expected(L.tally(rows[:4]))] == [False, True, None], json.dumps(e))
    lines = L.report(rows, t, L.expected(t), True)
    quick = L.report(rows, t, [], False)
    check("the report: clean and not, each split, the bands, the fixes, the one not built again, the expected answer; "
          "a quick look not checked",
          any("clean (every leftover under 0.15 mV): clean: 4 pauses, now_p alerted on 4 of 4 (100%)" in ln
              for ln in lines)
          and any("carry_a on the clean pauses: misses or sends less than now_p on 1 (e1 at 100 s" in ln
                  for ln in lines)
          and any("C3" in ln and "50 points lower -> as expected" in ln for ln in lines)
          and any("built differently" in ln for ln in lines)
          and any("not checked: a quick look" in ln for ln in quick)
          and not any(ln.strip().startswith("C1.") for ln in quick), "\n" + "\n".join(lines))

    print("\nA record's job, and the script\n")
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        pid = BM.candidates()[20]
        TM.write(tmp / "extra" / "icentia11k" / Path(BM.rel(pid)).parent, f"{pid}_s00", sig, beats)
        x, b, _ = BC.W.load(f"{pid}_s00", tmp / "extra", "icentia11k")
        b = np.sort(np.asarray(b, np.int64))
        ww = G.pause_windows(b, np.zeros(len(x), bool), len(x))
        ps = [TP.row_of(x, b, ww[k][0], kind, gs, was) for k, (kind, gs, was) in
              enumerate((("asystole", 4.5, "pause"), ("block", 8.0, "asystole"), ("asystole", 8.0, None)))]
        key = f"icentia_new/{pid}_s00"
        kk, jrows, note = L.record_job((key, "icentia11k", f"{pid}_s00", tmp / "extra",
                                        ps + [dict(ps[0], centre=10 ** 9)]))
        check("each built pause measured; one that cannot be built named, not counted",
              kk == key and note == "" and [r_["built_again"] for r_ in jrows] == [True, True, True, False]
              and all(r_["clean"] for r_ in jrows[:3]), f"{[(r_.get('clean'), r_.get('why')) for r_ in jrows]}")
        res = {"records": {key: {"group": "over", "size_mv": 1.0, "pauses": ps},
                           "icentia_seen/p9_s00": {"pauses": ps[:1]}}}
        (tmp / "res.json").write_text(json.dumps(res))
        args = ["--results", str(tmp / "res.json"), "--extra", str(tmp / "extra"), "--raw", str(tmp / "raw"),
                "--workers", "1", "--out", str(tmp / "out")]
        missing = L.main(["--results", str(tmp / "none.json")])
        rc = L.main(args)
        out = json.loads((tmp / "out" / L.OUT_FILE).read_text())
        rc2 = L.main(args + ["--limit", "1", "--out", str(tmp / "quick")])
        quick = json.loads((tmp / "quick" / L.OUT_FILE).read_text())
    check("the script: no results, refused; judged: the 3 pauses measured, clean, the group kept, the alerts as the "
          "run had them; a quick look of one, not checked",
          missing == 1 and rc == 0 and out["judged"] and len(out["rows"]) == 3
          and all(r_["clean"] and r_["group"] == "over" for r_ in out["rows"])
          and out["tally"]["all"]["clean"] == {"pauses": 3, "alerted": 2, "strong": 2} and len(out["expected"]) == 3
          and rc2 == 0 and not quick["judged"] and len(quick["rows"]) == 1 and quick["expected"] == [],
          f"rc {rc}\n" + "\n".join(out.get("lines", [])))

    print("\n" + ("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
