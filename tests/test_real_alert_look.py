"""The real labelled alerts, one by one (experiments/real_alert_look.py), on a fake record.

    python tests/test_real_alert_look.py
"""

import json
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import detector_compare as D  # noqa: E402
import real_alert_look as L  # noqa: E402
import test_rate_alert_why as T  # noqa: E402

from munji_ai import config as C  # noqa: E402

FS = C.TARGET_FS
ok = True


def check(name, cond, detail=""):
    global ok
    ok = ok and bool(cond)
    print(f"  {'PASS' if cond else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))


def f(**kw):
    base = {"caught": False, "inside": 0, "unreadable_sec": 0.0, "reports_family": False, "rate_within_ec13": True}
    return {**base, **kw}


def main() -> int:
    print("Why it was missed\n")
    check("caught first", L.sort_miss("absence", f(caught=True, inside=2)) == "caught")
    check("a beat inside the gap", L.sort_miss("absence", f(inside=1, unreadable_sec=5.0)) == "a beat inside")
    check("no beat inside, the gap called unreadable", L.sort_miss("absence", f(unreadable_sec=4.0)) == "unreadable")
    check("a 3 s unreadable gap is not over 3 s", L.sort_miss("absence", f(unreadable_sec=3.0)) == "other")
    check("the pause reported, no alert", L.sort_miss("absence", f(reports_family=True)) == "pause seen")
    check("brady: the rate outside EC13", L.sort_miss("brady", f(rate_within_ec13=False, reports_family=True)) == "rate differs")
    check("brady: the finding reported, no alert", L.sort_miss("brady", f(reports_family=True)) == "rate seen")
    check("otherwise other", L.sort_miss("tachy", f()) == "other")

    print("\nThe labelled gap\n")
    check("the longest gap between labelled beats", L.labelled_gap([100, 300, 1500, 1700], 2000) == (300, 1500))
    check("the window's edges count", L.labelled_gap([100, 300], 2000) == (300, 1999))
    x = np.zeros(2500)
    x[700] = 1.0                                                            # inside the trimmed part
    x[260] = 5.0                                                            # in the 0.45 s after the beat before
    check("peak to peak inside, trimmed as the engine", abs(L.trimmed_ptp(x, 200, 2000) - 1.0) < 1e-9)

    print("\nOne record, end to end\n")
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        raw = tmp / "raw"
        x, idx = T.ecg(600.0, [1.2], seed=11)
        q0, q1 = int(400 * FS), int(408 * FS)
        x[q0:q1] = np.random.default_rng(12).normal(0, 0.01, q1 - q0)       # a real 8 s asystole
        lab = idx[~((idx >= q0) & (idx < q1))]
        T.write_icentia(raw, "p00001_s00", x, lab)
        tag, name, r, note = D.holter_job(("sel", "icentia11k", "p00001_s00", raw, None, (D.OURS, D.ONEPASS)))
        check("the comparison's record runs", r is not None, note)
        res = tmp / "detector_compare_2.json"
        res.write_text(json.dumps({"records": {"sel/p00001_s00": r}}, default=float))
        out = tmp / "out"
        rc = L.main(["--raw", str(raw), "--results", str(res), "--gate-ckpt", str(tmp / "none.pt"),
                     "--other", D.ONEPASS, "--out", str(out)])
        check("runs", rc == 0)
        got = json.loads((out / "real_alerts.json").read_text()) if (out / "real_alerts.json").exists() else []
        n_real = sum(a["real"] for a in r["labelled"])
        check("every real labelled alert is shown", len(got) == n_real > 0, f"{len(got)} of {n_real}")
        check("ours caught the asystole; nothing inside the gap",
              got and all(g[D.OURS]["sort"] == "caught" and g[D.OURS]["inside"] == 0 for g in got),
              str([(g[D.OURS]["sort"], g[D.OURS]["inside"]) for g in got]))
        check("the labelled gaps: over 3 s, quiet inside, the longest the whole 8 s asystole",
              got and all(g["gap_sec"] > 3.0 and g["gap_ptp_mv"] < 0.5 for g in got)
              and 7.5 < max(g["gap_sec"] for g in got) < 9.5,
              str([(round(g["gap_sec"], 1), round(g["gap_ptp_mv"], 2)) for g in got]))
        text = (out / "summary.txt").read_text() if (out / "summary.txt").exists() else ""
        check("the same catches as the comparison", "same" in text and "DIFFERENT" not in text, text.splitlines()[-1:])
        check("the picture is drawn", (out / "real_alerts.png").exists() and (out / "real_alerts.png").stat().st_size > 10000)
        check("no results file: refused", L.main(["--results", str(tmp / "none.json"), "--out", str(out)]) == 1)
        check("only ours's rivals can be shown", L.main(["--results", str(res), "--other", "ours", "--out", str(out)]) == 1)

    print("\n" + ("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
