"""Where 69 of 76 and 180 of 187 AF episodes come from (experiments/af_episodes_why.py), on built kept results.

    python tests/test_af_episodes_why.py
"""

import json
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))

import af_episodes_why as W  # noqa: E402

ok = True


def check(name, cond, detail=""):
    global ok
    ok = ok and bool(cond)
    print(f"  {'PASS' if cond else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))


# 30 recordings; by name, "100" and "101" sort before "11", as af_alarm_rate's sorted keys put them
NAMES = ["00", "01", "03", "05", "06", "07", "08", "10", "100", "101", "11", "12", "13", "15", "16", "17", "18",
         "19", "20", "21", "22", "23", "24", "25", "26", "28", "30", "32", "33", "34"]


def build(folder: Path, first_caught=69, first_eps=76, rest=(111, 111), hours25=594.0, extra_files=True):
    """The first 25 by name hold first_caught of first_eps over hours25 h; the other 5 hold rest."""
    folder.mkdir(parents=True, exist_ok=True)
    first = sorted(NAMES)[:25]
    for i, n in enumerate(sorted(NAMES)):
        if n in first:
            caught = first_caught // 25 + (1 if i < first_caught % 25 else 0)
            eps = first_eps // 25 + (1 if i < first_eps % 25 else 0)
            hours = hours25 / 25
        else:
            j = i - 25
            caught = rest[0] // 5 + (1 if j < rest[0] % 5 else 0)
            eps = rest[1] // 5 + (1 if j < rest[1] % 5 else 0)
            hours = 24.0
        train = {"long_caught": caught, "long_episodes": eps, "caught": caught + 1, "episodes": eps + 2,
                 "false": 0, "true": 0}
        app = {"long_caught": 0, "long_episodes": eps, "caught": 0, "episodes": eps + 2}
        r = {"hours": hours, "train": train, "app": app}
        (folder / f"ltafdb__{n}.json").write_text(json.dumps({"signature": "x", "result": r}), encoding="utf-8")
    if extra_files:
        (folder / "nsrdb__16265.json").write_text(json.dumps({"signature": "x", "result": {"hours": 24.0}}))
        (folder / "ltafdb__broken.json").write_text("{not json")


print("Reading the kept results")
with tempfile.TemporaryDirectory() as tmp:
    d = Path(tmp) / "same"
    build(d)
    rows = W.read_kept(d)
    check("every LTAFDB recording read, other sets and a broken file left out", sorted(rows) == sorted(NAMES),
          str(len(rows)))
    first = sorted(rows)[:25]
    check("the first 25 are taken by name, as af_alarm_rate's sorted keys", "100" in first and "11" in first
          and "28" not in first, f"{first[0]} to {first[-1]}")
    t = W.totals(rows, sorted(rows))
    check("all of them: 180 of 187 episodes of 6 min or more, all episodes counted apart",
          (t["caught"], t["episodes"], t["all_episodes"]) == (180, 187, 187 + 2 * 30), str(t))

    print("\nThe verdicts")
    lines = W.report(rows)
    check("the first 25 give 594 h and 69 of 76: the card's number exactly", lines[-1].startswith(
        "-> the first 25 by name give the card's number exactly") and "of the 30 LTAFDB recordings" in lines[-1],
        lines[-1])
    check("the expected answer is printed beside the result",
          any(s.startswith("expected (before it ran)") for s in lines))

    d2 = Path(tmp) / "other25"
    build(d2, first_caught=70, first_eps=77, rest=(110, 110))
    last = W.report(W.read_kept(d2))[-1]
    check("totals as on 14 Dec but the first 25 hold 70 of 77: another 25 were read on 26 Oct",
          last.startswith("-> the first 25 by name do not hold the card's episodes"), last)

    d3 = Path(tmp) / "hours"
    build(d3, hours25=560.0)
    last = W.report(W.read_kept(d3))[-1]
    check("the same episodes over 560 h, not 594: not the card's 25", last.startswith(
        "-> the first 25 by name do not hold"), last)

    d5 = Path(tmp) / "models"
    build(d5, first_caught=68, rest=(112, 111))
    last = W.report(W.read_kept(d5))[-1]
    check("76 episodes over 594 h but 68 caught: the same recordings, other fold models",
          "the same recordings, other fold models" in last and "68 caught, not 69" in last, last)

    d4 = Path(tmp) / "notnow"
    build(d4, rest=(100, 100))
    last = W.report(W.read_kept(d4))[-1]
    check("kept results that do not give 180 of 187: nothing judged", last.startswith(
        "-> the kept results do not give 14 Dec's numbers"), last)

    print("\nThe out-of-fold file")
    oof = Path(tmp) / "rhythm_oof.npz"
    np.savez(oof, record=np.array(["r"] * 16263), fold=np.zeros(16263, dtype=int))
    check("its windows are counted", W.oof_windows(oof) == 16263, str(W.oof_windows(oof)))
    check("none there: not read, and nothing fails", W.oof_windows(Path(tmp) / "no.npz") is None)
    lines = W.report(rows, W.oof_windows(oof))
    check("printed beside the 4 Nov results' 16,263 and the card's 17,421",
          any("the out-of-fold file now: 16,263 windows" in s and "17,421" in s for s in lines))
    check("without it: 'not read'", any("the out-of-fold file now: not read" in s for s in W.report(rows)))

    print("\nThe command")
    check("no kept results: says so and returns 1", W.main(["--keep", str(Path(tmp) / "none")]) == 1)
    check("with kept results: returns 0", W.main(["--keep", str(d), "--oof", str(oof)]) == 0)

print("\nALL CHECKS PASSED" if ok else "\nFAILURES ABOVE")
sys.exit(0 if ok else 1)
