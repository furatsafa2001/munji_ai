"""The beat check switched off for pauses (config.BEAT_CHECK_PAUSE, 15 December 2026): the whole app path on the
golden file's 17 cases, three ways.

    python experiments/pause_check_off_eval.py         # before the golden file is made again: it reads the old one
    python experiments/pause_check_off_eval.py --golden exports/app_reference_golden.json \
        --out checkpoints/pause_check_off/pause_check_off_eval.json

Why
---
The team switched the beat model check off for pauses (docs/beat_check_pause.md). The change is in the decision
layer alone (DecisionConfig.beat_check_pause; tests/test_beat_check.py, pause_off_tests). This run checks it on the
adopted models and the whole app path, raw packets in and alerts out (inference/app_reference.py), before the golden
file for the Dart port is made again (export/app_golden.py): that the app now does what the decision says and
nothing else.

The ways
--------
Each case's packets as the golden file holds them (its packets_b64 and lead_off_packets, read back as the port reads
them), the same models (the PyTorch checkpoints, checkpoint_check passed, as the golden file is made), pushed one
packet at a time as the file's run, with the decision layer set three ways:

    ON     DecisionConfig(beat_check_pause=True): the pause check as measured until 15 December, the old file's
    APP    DecisionConfig(): the app now (the pause check off; brady and tachycardia keep the check)
    OFF    DecisionConfig(beat_check=False): no beat check at all

Expected answer (written 15 December 2026, before any run; ours)
----------------------------------------------------------------
    E1. ON gives the old golden file's alerts (t, kind, severity, source; `at` within 1e-6 s) on 17 of 17 cases.
    E2. APP and ON: the same alerts outside the pause and asystole family, and the same recording requests, on 17
        of 17 cases.
    E3. APP and OFF: the same pause and asystole alerts (t, kind, severity, source, at) on 17 of 17 cases.
    E4. The one change from ON to APP: synthetic/asystole gains a pause at 125.0 s (at 129.0 s), before its asystole
        at 127.5 s (at 131.5 s, as before); the 16 other cases' alerts as before. Predicted in the cloud with
        stand-in models: with the leads on, as in every case here, a pause or an asystole is counted whatever the
        gate says, and with the pause check off nothing the beat model says reaches it, so the models cannot change
        it. The pause before an asystole was held by the check's wait: the asystole went out at once, and the pause
        was not sent after it.
    E5. APP holds no pause (the report's beat_check held_pause is 0) on 17 of 17 cases.
If any is not as written, the team decides before the golden file is made again.

Result (15 December 2026, Safa's Mac, the PyTorch checkpoints, 61 s): E1 to E5 as expected, 17 of 17 cases each.
synthetic/asystole: a pause at 125.0 s, then its asystole at 127.5 s; every other case's alerts as in the old file
(cinc/a142s: its pause at 300.0 s, as before). The golden file was made again after it (export/app_golden.py).

Every number above is from config, the old golden file or a run named; nothing is tuned here.
"""

from __future__ import annotations

import argparse
import base64
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from munji_ai import config as C  # noqa: E402

GOLDEN = Path("exports/app_reference_golden.json")
OUT = Path("checkpoints/pause_check_off/pause_check_off_eval.json")
WAYS = ("ON", "APP", "OFF")
AT_TOL = 1e-6
E4_CASE, E4_PAUSE = "synthetic/asystole", (125.0, 129.0)


def decision(way: str):
    from munji_ai.decision.decision_layer import DecisionConfig

    return {"ON": DecisionConfig(beat_check_pause=True), "APP": DecisionConfig(),
            "OFF": DecisionConfig(beat_check=False)}[way]


def read_case(case: dict) -> tuple:
    """(samples in mV, lead off per sample) from a golden case's packets, read back as the port reads them."""
    from munji_ai.inference import ble_packets as BLE

    _, counts = BLE.unpack(base64.b64decode(case["packets_b64"]))
    lead = np.zeros(counts.size, bool)
    for a, b in case["lead_off_packets"]:
        lead[a * BLE.SAMPLES:b * BLE.SAMPLES] = True
    return BLE.to_mv(counts), lead


def absence(kind: str) -> bool:
    from munji_ai.eval.eval_rules_holter import FAMILY_OF

    return FAMILY_OF.get(kind) == "absence"


def run_way(mv, lead, models, way: str) -> dict:
    """One way's alerts [t, kind, severity, source, at], recording requests and the report's beat check counts."""
    from munji_ai.export import app_golden as G
    from munji_ai.inference import app_reference as A

    ref = A.run(mv, models, lead_off=lead, chunk=G.CHUNK, decision=decision(way))
    return {"alerts": [[float(a.t), a.kind, a.severity, a.source, float(a.at)] for a in ref.alerts],
            "recordings": [[float(at), float(r.t), int(r.start), int(r.end), r.reason, r.shadow_name]
                           for at, r in ref.recordings],
            "beat_check": dict(ref.report()["beat_check"])}


def same_alerts(a: list, b: list) -> bool:
    """The same alerts in the same order: t, kind, severity and source equal, `at` within AT_TOL."""
    return len(a) == len(b) and all(x[:4] == y[:4] and abs(x[4] - y[4]) <= AT_TOL for x, y in zip(a, b))


def judge(name: str, runs: dict, golden: list) -> dict:
    """Each expected answer for one case (module docstring)."""
    on, app, off = (runs[w] for w in WAYS)

    def family(r: dict, gap: bool) -> list:
        return [x for x in r["alerts"] if absence(x[1]) == gap]
    want = list(on["alerts"])
    if name == E4_CASE:
        t, at = E4_PAUSE
        want = sorted(want + [[t, "pause", "warning", "rate", at]], key=lambda x: x[0])
    return {"E1": same_alerts(on["alerts"], golden),
            "E2": same_alerts(family(app, False), family(on, False)) and app["recordings"] == on["recordings"],
            "E3": same_alerts(family(app, True), family(off, True)),
            "E4": same_alerts(app["alerts"], want),
            "E5": app["beat_check"].get("held_pause", 0) == 0}


def summary(per: dict) -> list:
    """One line per expected answer: how many cases as written, and which not."""
    lines = []
    for e in ("E1", "E2", "E3", "E4", "E5"):
        bad = [n for n, r in per.items() if not r["judged"][e]]
        lines.append(f"{e}. {len(per) - len(bad)} of {len(per)} cases as written"
                     + (f"; not: {', '.join(bad)}" if bad else "") + " -> "
                     + ("as expected" if not bad and len(per) == 17 else "NOT as expected"))
    return lines


def passed(lines: list) -> bool:
    """Every expected answer as written (a line ending "-> as expected", not "-> NOT as expected")."""
    return bool(lines) and all(line.endswith("-> as expected") for line in lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--golden", type=Path, default=GOLDEN, help="the golden file as it was before this change")
    ap.add_argument("--checkpoints", type=Path, default=Path("checkpoints"))
    ap.add_argument("--exports", type=Path, default=Path("exports"))
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args(argv)
    from munji_ai.inference import app_reference as A

    if C.BEAT_CHECK_PAUSE is not False:
        print("config.BEAT_CHECK_PAUSE is not False: this checks the change that switched it off")
        return 2
    gold = json.loads(a.golden.read_text(encoding="utf-8"))
    models = A.load_models("torch", a.checkpoints, a.exports)
    t0, per = time.time(), {}
    for case in gold["cases"]:
        mv, lead = read_case(case)
        runs = {w: run_way(mv, lead, models, w) for w in WAYS}
        golden = [[float(x[0]), x[1], x[2], x[3], float(x[4])] for x in case["expected"]["alerts"]]
        per[case["name"]] = {"judged": judge(case["name"], runs, golden), "runs": runs}
        j = per[case["name"]]["judged"]
        print(f"  {case['name']:<22} " + " ".join(f"{e} {'ok' if v else 'NO'}" for e, v in j.items())
              + f"   APP: {[(x[0], x[1]) for x in runs['APP']['alerts']]}", flush=True)
    lines = summary(per)
    print("\n" + "\n".join(lines) + f"\n\n{time.time() - t0:.0f} s; results in {a.out}")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps({"golden": str(a.golden), "expected_answer": lines, "cases": per}, indent=1),
                     encoding="utf-8")
    return 0 if passed(lines) else 1


if __name__ == "__main__":
    raise SystemExit(main())
