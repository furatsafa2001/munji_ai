"""exports/rate_engine_probe.json (munji_ai/export/rate_engine_probe.py) read back: its switches and filter are the
golden's, every reachable decision happens in it, every probe window gives its stored row and trace, and the golden's
windows give their stored traces. No model is needed.

    python -B tests/test_rate_engine_probe.py

Expected (written 17 December 2026, before the first run; ours)
  1. switches   the file's switches equal rate_engine_golden.SWITCHES; its filter block equals
                exports/rate_engine_golden.json's filter block, both as stored (the two files compared, not scipy:
                scipy's last digit differs between systems, task 7-6.0)
  2. reachable  every one of the file's 20 reachable decisions happens in at least one probe window
  3. probe      every one of the 264 probe windows: rate_engine.analyse on the case's signal[end - 10000:end], given
                the case's P wave where the window says p_wave (PWave.from_dict), gives its stored row and its stored
                trace (the decisions in the same order too), every field
  4. golden     20 golden windows drawn at random (numpy default_rng(20261218)) from every window of every golden
                case give their stored golden_trace, the decisions in the same order
  5. paths      no absolute path in the script
  ALL PASS.

Result (17 December 2026, the Mac): ALL PASS. The switches and the filter block as the golden's; the 20 reachable
decisions all happen; the 264 probe windows give their stored row and trace; the 20 golden windows (from 12 cases, 16
of them with a P wave) give their stored golden_trace; no absolute path.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from munji_ai.export import rate_engine_golden as G  # noqa: E402
from munji_ai.export import rate_engine_probe as P  # noqa: E402
from munji_ai.rules import p_wave as PW  # noqa: E402

FILE = ROOT / "exports" / "rate_engine_probe.json"
GOLDEN = ROOT / "exports" / "rate_engine_golden.json"
REACHABLE = 20
WINDOWS = 264
DRAWN = 20
SEED = 20261218
ok = True


def check(name, cond, detail=""):
    global ok
    ok = ok and bool(cond)
    print(f"  {'PASS' if cond else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))


def p_wave_of(case: dict):
    return None if case["p_wave"] is None else PW.PWave.from_dict(case["p_wave"])


def run(x: np.ndarray, end: int, pw) -> tuple:
    """(the report's row, the trace as [(decision, count)] in its order) of the window ending at end."""
    rep, trace = P.analysed(x[end - G.WINDOW:end], pw)
    return G.report_row(rep), list(trace.items())


def main() -> int:
    for f in (FILE, GOLDEN):
        if not f.exists():
            check("the file is there", False, str(f.relative_to(ROOT)))
            return 1
    doc = json.loads(FILE.read_text())
    gold = json.loads(GOLDEN.read_text())

    check("switches are rate_engine_golden.SWITCHES", doc["switches"] == G.SWITCHES)
    check("the filter block is the golden file's, both as stored", doc["filter"] == gold["filter"])

    seen = {e for c in doc["cases"] for w in c["windows"] for e in w["trace"]}
    never = [e for e in doc["reachable"] if e not in seen]
    check(f"every one of the {REACHABLE} reachable decisions happens in a probe window",
          len(doc["reachable"]) == REACHABLE and not never,
          f"{len(doc['reachable'])} reachable" + (f"; never: {', '.join(never)}" if never else ""))

    n, bad = 0, []
    for case in doc["cases"]:
        x = G.signal_of(case["signal_b64"])
        pw = p_wave_of(case)
        for w in case["windows"]:
            n += 1
            if w["p_wave"] and pw is None:
                bad.append(f"{case['name']} end {w['end']}: p_wave true and no P wave")
                continue
            row, trace = run(x, w["end"], pw if w["p_wave"] else None)
            diff = [f for f in G.FIELDS if row[f] != w[f]] + (["trace"] if trace != list(w["trace"].items()) else [])
            if diff:
                bad.append(f"{case['name']} end {w['end']}: " + ", ".join(diff))
    check(f"every one of the {WINDOWS} probe windows gives its stored row and trace", n == WINDOWS and not bad,
          f"{n} windows" + (f"; {'; '.join(bad[:3])}" if bad else ""))

    every = [(i, j) for i, case in enumerate(gold["cases"]) for j in range(len(case["windows"]))]
    rng = np.random.default_rng(SEED)
    picked = sorted(rng.choice(len(every), size=DRAWN, replace=False).tolist())
    signals, waves, gbad = {}, {}, []
    for k in picked:
        i, j = every[k]
        case, w = gold["cases"][i], gold["cases"][i]["windows"][j]
        if i not in signals:
            signals[i], waves[i] = G.signal_of(case["signal_b64"]), p_wave_of(case)
        stored = doc["golden_trace"].get(case["name"], [])
        if j >= len(stored):
            gbad.append(f"{case['name']} end {w['end']}: no stored trace")
            continue
        _, trace = run(signals[i], w["end"], waves[i] if w["p_wave"] else None)
        if trace != list(stored[j].items()):
            gbad.append(f"{case['name']} end {w['end']}")
    named = {gold["cases"][every[k][0]]["name"] for k in picked}
    with_p = sum(gold["cases"][i]["windows"][j]["p_wave"] for i, j in (every[k] for k in picked))
    check(f"{DRAWN} golden windows drawn at random give their stored golden_trace", not gbad,
          "; ".join(gbad[:3]) if gbad else f"from {len(named)} cases, {with_p} with a P wave")

    text = (ROOT / "munji_ai" / "export" / "rate_engine_probe.py").read_text()
    check("no absolute path in the script", not any(s in text for s in ("/Users/", "/home/", "/tmp/", "/mnt/", "C:\\")))

    print("ALL PASS" if ok else "SOME FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
