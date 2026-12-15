"""experiments/pause_check_off_eval.py: the three ways, reading a case's packets, and the expected answers judged on
made-up runs (no models, no data).

    python tests/test_pause_check_off_eval.py

Expected (written 15 December 2026, before the first run)
    ways        ON checks pauses, APP is the app (pauses not checked, brady and tachycardia checked), OFF checks nothing
    read_case   a case's packets and lead runs read back: the samples app_golden.packets wrote, lead off where the
                runs say
    judge       made-up runs as expected: every answer as written; then, each alone, an extra pause in a case other than
                synthetic/asystole fails E4, a bradycardia alert that differs fails E2, a recording that differs fails
                E2, a pause unlike OFF's fails E3, an alert unlike the old file's fails E1, a held pause fails E5, and
                `at` 1e-7 s apart is the same
    summary     17 cases as written: five lines "as expected"; 16 cases: not; the exit code 0 only then
"""

import base64
import copy
import importlib.util
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

spec = importlib.util.spec_from_file_location("pause_check_off_eval", ROOT / "experiments" / "pause_check_off_eval.py")
P = importlib.util.module_from_spec(spec)
spec.loader.exec_module(P)

from munji_ai.export import app_golden as G  # noqa: E402
from munji_ai.inference import ble_packets as BLE  # noqa: E402

ok = True


def check(name, cond, detail=""):
    global ok
    ok = ok and bool(cond)
    print(f"  {'PASS' if cond else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))


def ways():
    print("The three ways\n")
    on, app, off = (P.decision(w) for w in P.WAYS)
    check("ON checks pauses", on.beat_check and on.beat_check_pause)
    check("APP is the app: pauses not checked, brady and tachycardia checked", app.beat_check
          and not app.beat_check_pause and app.beat_check_tachy)
    check("OFF checks nothing", not off.beat_check)


def read_case():
    print("\nA case's packets, read back\n")
    rng = np.random.default_rng(3)
    raw = rng.normal(0, 0.5, 8 * 40)
    lead = np.zeros(raw.size, bool)
    lead[8 * 5:8 * 9] = True
    pk = G.packets({"raw": raw, "lead_off": lead})
    runs = [[5, 9]]
    case = {"packets_b64": base64.b64encode(pk["bytes"]).decode(), "lead_off_packets": runs}
    mv, got = P.read_case(case)
    check("the samples app_golden.packets wrote", np.array_equal(mv, pk["mv"]))
    check("lead off where the runs say, on elsewhere", np.array_equal(got, pk["lead"]) and got.sum() == 32)
    check("the scale is the app's", abs(BLE.MV_PER_COUNT - 0.0015258789) < 1e-15)


def made_up() -> tuple:
    """(runs, golden) for one case as expected: a bradycardia and a pause, the same three ways."""
    alerts = [[100.0, "sustained_bradycardia", "warning", "rate", 115.0], [150.0, "pause", "warning", "rate", 154.0]]
    rec = [[160.0, 150.0, 0, 1, "asystole", None]]
    run = {"alerts": alerts, "recordings": rec, "beat_check": {"held_pause": 0}}
    return {w: copy.deepcopy(run) for w in P.WAYS}, copy.deepcopy(alerts)


def judge():
    print("\nThe expected answers on made-up runs\n")
    runs, gold = made_up()
    j = P.judge("cinc/x", runs, gold)
    check("as expected: every answer as written", all(j.values()), f"{j}")
    runs, gold = made_up()
    runs["APP"]["alerts"].append([200.0, "pause", "warning", "rate", 204.0])
    runs["OFF"]["alerts"].append([200.0, "pause", "warning", "rate", 204.0])
    j = P.judge("cinc/x", runs, gold)
    check("an extra pause outside synthetic/asystole fails E4 (alone)", not j["E4"] and j["E1"] and j["E2"]
          and j["E3"] and j["E5"], f"{j}")
    runs, gold = made_up()
    for w in ("APP", "OFF"):
        runs[w]["alerts"] = sorted(runs[w]["alerts"] + [[125.0, "pause", "warning", "rate", 129.0]], key=lambda a: a[0])
    j = P.judge("synthetic/asystole", runs, gold)
    check("synthetic/asystole with its pause at 125.0 s (at 129.0 s): as expected", all(j.values()), f"{j}")
    runs, gold = made_up()
    runs["APP"]["alerts"][0][0] = 102.5
    j = P.judge("cinc/x", runs, gold)
    check("a bradycardia alert that differs fails E2", not j["E2"] and j["E3"], f"{j}")
    runs, gold = made_up()
    runs["APP"]["recordings"] = []
    check("a recording that differs fails E2", not P.judge("cinc/x", runs, gold)["E2"])
    runs, gold = made_up()
    runs["OFF"]["alerts"][1][4] = 155.0
    j = P.judge("cinc/x", runs, gold)
    check("a pause unlike OFF's fails E3", not j["E3"] and j["E2"], f"{j}")
    runs, gold = made_up()
    gold[0][1] = "profound_bradycardia"
    check("an alert unlike the old file's fails E1", not P.judge("cinc/x", runs, gold)["E1"])
    runs, gold = made_up()
    runs["APP"]["beat_check"]["held_pause"] = 1
    check("a held pause fails E5", not P.judge("cinc/x", runs, gold)["E5"])
    runs, gold = made_up()
    runs["APP"]["alerts"][1][4] += 1e-7
    check("`at` 1e-7 s apart: the same", all(P.judge("cinc/x", runs, gold).values()))


def summary():
    print("\nThe summary\n")
    good = {"E1": True, "E2": True, "E3": True, "E4": True, "E5": True}
    lines = P.summary({f"c{i}": {"judged": dict(good)} for i in range(17)})
    check("17 cases as written: five lines, as expected", len(lines) == 5
          and all(x.endswith("-> as expected") for x in lines), f"{lines}")
    lines = P.summary({f"c{i}": {"judged": dict(good)} for i in range(16)})
    check("16 cases: not as expected", all(x.endswith("NOT as expected") for x in lines))
    bad = {f"c{i}": {"judged": dict(good)} for i in range(17)}
    bad["c3"]["judged"]["E4"] = False
    lines = P.summary(bad)
    check("one case off on E4: named, and E4 not as expected", "not: c3" in lines[3]
          and lines[3].endswith("NOT as expected") and lines[0].endswith("-> as expected"), f"{lines[3]}")
    check("the exit code reads them: 0 only when every line is as expected (\"NOT as expected\" is not)",
          P.passed(P.summary({f"c{i}": {"judged": dict(good)} for i in range(17)})) and not P.passed(lines)
          and not P.passed([]))


def main() -> int:
    ways()
    read_case()
    judge()
    summary()
    print("\n" + ("ALL PASS" if ok else "SOME FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
