"""MEMORY_CARRY's bar D counted again with real_check's judge (experiments/real_recount.py), on a built record: a
hole in the labels where small beats go on is no pause, a real pause with P waves stays real, an alert of now that
only touches a labelled pause's gap stops matching it once gaps must overlap by over 150 ms, and bar D is counted
from it three ways.

    python tests/test_real_recount.py
"""

import json
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))

import memory_carry_eval as E  # noqa: E402
import real_check as RC  # noqa: E402
import real_recount as R  # noqa: E402

from munji_ai import config as C  # noqa: E402
from munji_ai.data.preprocess import bandpass  # noqa: E402

FS = C.TARGET_FS
CHECK = R.CHECK
SIZE = 0.35
ok = True


def check(name, cond, detail=""):
    global ok
    ok = ok and bool(cond)
    print(f"  {'PASS' if cond else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))


def at(times) -> np.ndarray:
    return np.round(np.asarray(times) * FS).astype(np.int64)


def record() -> tuple:
    """100 s of 0.3 mV beats every 0.8 s: the labels miss 25 to 32 s though the beats go on; 70 to 77.5 s holds no
    beat, only P waves (0.1 mV, about 100 ms). (signal, labels, the labelled alerts with their gaps)."""
    t = np.arange(0.5, 99.7, 0.8)
    hole, pause = (t > 25) & (t < 32), (t > 70) & (t < 77.5)
    x = E.ecg_at(100.0, t[~pause], np.full(int((~pause).sum()), 0.3), seed=7)
    k = np.arange(len(x))
    for tp in t[pause]:
        x = x + 0.1 * np.exp(-0.5 * ((k - (tp - 0.16) * FS) / (0.03 * FS)) ** 2)
    labels = at(t[~hole & ~pause])
    gap1 = [int(at([24.5])[0]), int(at([32.5])[0])]
    gap2 = [int(at([69.3])[0]), int(at([78.1])[0])]
    alerts = [{"t": 35.0, "family": "absence", "real": True, "why": "quiet", "gap": gap1},
              {"t": 60.0, "family": "brady", "real": True, "why": "labelled", "gap": [0, 1]},
              {"t": 80.0, "family": "absence", "real": True, "why": "quiet", "gap": gap2}]
    return bandpass(x, C.MODEL_BAND), labels, alerts


def engines(alerts: list) -> dict:
    """now: the label hole on its own gap, the brady, and the real pause only through a gap that ends 5 samples
    into it; carry: the brady alone."""
    g1, g2 = alerts[0]["gap"], alerts[2]["gap"]
    return {"now": [(35.0, "absence", (g1[0] + 5, g1[1] - 5)), (60.0, "brady", None),
                    (82.5, "absence", (g2[0] - 1000, g2[0] + 5))],
            "carry": [(60.0, "brady", None)]}


def verdict_json(alerts: list) -> dict:
    caught = {"now": {"absence": 2, "brady": 1}, "carry": {"brady": 1}}
    return {"records": {
        "cinc/b1": {"now": {"true": True}, "carry": {"true": True}},
        "icentia_new/p7": {"labelled": alerts, "size_mv": SIZE,
                           **{v: {CHECK: {"caught_real": caught[v]}} for v in R.VERSIONS}},
        "icentia_new/p8": {"labelled": [{"t": 50.0, "family": "absence", "real": False, "why": "noise", "gap": [0, 1]}],
                           "size_mv": 0.8, **{v: {CHECK: {"caught_real": {}}} for v in R.VERSIONS}},
        "edb/e1": {"labelled": [{"t": 50.0, "family": "brady", "real": True, "why": "labelled", "gap": [0, 1]}],
                   "size_mv": 1.0, **{v: {CHECK: {"caught_real": {"brady": 1}}} for v in R.VERSIONS}}}}


def main() -> int:
    x, labels, alerts = record()
    js = verdict_json(alerts)
    eng = engines(alerts)

    print("Which records\n")
    todo = R.to_judge(js)
    check("only the records with a labelled absence alert size05 called real (CinC aside)",
          [k for k, _ in todo] == ["icentia_new/p7"], f"{[k for k, _ in todo]}")

    print("\nEach alert judged on its window, the whole record given\n")
    got = R.judged(x, labels, alerts, SIZE)
    a1, b1, a2 = got
    check("the hole in the labels: no pause, the patient's beats found in it, the template from the window",
          a1["real_old"] and not a1["real_new"] and a1["why_new"] == RC.NOT_REAL and len(a1["look"]["beats"]) == 9
          and a1["look"]["template_from"] == "window" and not a1["size05_differs"] and a1["start"] == 0
          and a1["end"] == int(35.0 * FS), f"{a1['why_new']}, {len(a1['look']['beats'])} found")
    check("the real pause with P waves in it: still real, nothing found", a2["real_new"] and a2["why_new"] == "quiet"
          and not a2["look"]["beats"] and a2["look"]["longest_sec"] > RC.PAUSE_SEC,
          f"{a2['why_new']}, longest {a2['look']['longest_sec']:.1f} s")
    check("the brady alert left as the eval judged it", b1["real_new"] and "look" not in b1)

    print("\nGaps that only touch\n")
    check("shared samples: 10 for gaps that meet at a beat, none apart, 100 across it",
          R.overlap((1000, 2000), (500, 1010)) == 10 and R.overlap((1000, 2000), (2100, 2500)) == 0
          and R.overlap((1000, 2000), (500, 1100)) == 100 and R.OVERLAP == int(round(0.15 * FS)))
    check("the eval matches gaps that touch; the strict match only gaps that overlap by over 150 ms",
          E.caught(80.0, "absence", [1000, 2000], [(82.5, "absence", (500, 1010))])
          and not R.caught_strict(80.0, "absence", [1000, 2000], [(82.5, "absence", (500, 1010))])
          and R.caught_strict(80.0, "absence", [1000, 2000], [(82.5, "absence", (500, 1100))])
          and R.caught_strict(60.0, "brady", [0, 1], [(61.0, "brady", None)]))
    loose, strict = R.matched(got, eng), R.matched(got, eng, strict=True)
    check("now matches the real pause through a touching gap only: the eval's match yes, the strict one no",
          loose == {"now": [True, True, True], "carry": [False, True, False]}
          and strict == {"now": [True, True, False], "carry": [False, True, False]}, f"{loose}; {strict}")
    check("now's matching gap kept for the picture", R.now_gap(a2, eng["now"]) == [a2["gap"][0] - 1000,
                                                                                   a2["gap"][0] + 5])

    print("\nBar D three ways\n")
    old = R.counts(got, loose, "real_old")
    check("the eval's counts, as the eval matched them", old == {v: js["records"]["icentia_new/p7"][v][CHECK]
                                                                 ["caught_real"] for v in R.VERSIONS}, f"{old}")
    out = R.recount(js, {"icentia_new/p7": {"alerts": got, "hit": {"loose": loose, "strict": strict}}})
    ic, edb = out["icentia_new"]["variants"], out["edb"]["variants"]
    check("the eval: lost; the judge's verdicts: still lost (the real pause, through the touching gap); with gaps "
          "overlapping by over 150 ms: nothing lost",
          ic["eval"]["lost"] == ["p7"] and ic["judge"]["lost"] == ["p7"] and ic["judge_150ms"]["lost"] == []
          and ic["eval"]["real"] == {"absence": 2, "brady": 1} and ic["judge"]["real"] == {"absence": 1, "brady": 1}
          and ic["judge_150ms"]["matched"] == {"now": {"brady": 1}, "carry": {"brady": 1}}, f"{ic}")
    check("a record with no real labelled pause keeps the eval's counts every way",
          all(edb[n]["lost"] == [] and edb[n]["matched"] == {"now": {"brady": 1}, "carry": {"brady": 1}}
              for n, *_ in R.VARIANTS))

    print("\nThe run\n")
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        (tmp / "verdict.json").write_text(json.dumps(js))
        for f in ("gate.pt", "beat.pt"):
            (tmp / f).write_text("stub")
        (tmp / "out" / R.PIC_DIR).mkdir(parents=True)
        (tmp / "out" / R.PIC_DIR / "real_9.png").write_text("an earlier run's page")
        keep = R.load, R.run_again
        sym = np.asarray(["N"] * len(labels), dtype=object)
        try:
            R.load = lambda ds, name, raw: (x, labels, np.zeros(len(x), bool), sym)
            R.run_again = lambda ds, name, raw, gate, beat, sig, beats, skip, al: (eng, True)
            code = R.main(["--verdict", str(tmp / "verdict.json"), "--gate-ckpt", str(tmp / "gate.pt"),
                           "--beat-ckpt", str(tmp / "beat.pt"), "--out", str(tmp / "out")])
        finally:
            R.load, R.run_again = keep
        res = json.loads((tmp / "out" / R.OUT_FILE).read_text())
        rec = res["records"]["icentia_new/p7"]
        lost = {n: v["lost"] for n, v in res["bar_d"]["icentia_new"]["variants"].items()}
        pages = sorted(p.name for p in (tmp / "out" / R.PIC_DIR).glob("*.png"))
        check("judged, run again, counted three ways; one picture (the touching match: the label hole was taken "
              "with the window's own template, drawn before), the earlier run's page gone",
              code == 0 and rec["counts_as_eval"] and rec["same"] and not res["notes"]
              and lost == {"eval": ["p7"], "judge": ["p7"], "judge_150ms": []} and pages == ["real_1.png"]
              and len(res["pictures"]) == 1, f"{lost}, {pages}, notes {res['notes']}")
        check("the summary names the touching match and that bar B still keeps MEMORY_CARRY off",
              any("touch" in s and "p7 at 80 s" in s for s in res["lines"]) and res["lines"][-1].startswith("Bar B"),
              next((s for s in res["lines"] if "touch" in s), ""))

    print("\n" + ("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
