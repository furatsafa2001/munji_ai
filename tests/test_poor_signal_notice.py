"""The poor-signal notice (decision layer, code review I8), one rule per check.

These are the cases the Dart port in the app must reproduce exactly.

    python tests/test_poor_signal_notice.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from munji_ai import config as C  # noqa: E402
from munji_ai.decision.decision_layer import DecisionConfig, DecisionLayer  # noqa: E402
from munji_ai.rules.rate_engine import Finding, RateReport  # noqa: E402

ok = True
STEP = C.RULES_STRIDE_SEC


def check(name, cond, detail=""):
    global ok
    ok = ok and bool(cond)
    print(f"  {'PASS' if cond else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))


def feed(dl, flags, t0=0.0, lead_off=False, complete=True, rate=None):
    """One rate window per flag (True: the gate accepted it). Returns (window index, alert) pairs."""
    out = []
    for i, usable in enumerate(flags):
        for a in dl.on_rate(t0 + (i + 1) * STEP, rate or RateReport(), usable=usable, lead_off=lead_off,
                            complete=complete):
            out.append((i, a))
    return out


def poor(alerts):
    return [(i, a) for i, a in alerts if a.kind == "poor_signal"]


def main() -> int:
    print("\nThe rule\n")
    n, m = DecisionConfig().poor_signal_rule
    check("more than 2/3 of the windows ending in the last 30 s: 9 of 12 at 2.5 s",
          (n, m) == (9, 12) and m * STEP == 30.0 and n > 2 / 3 * m and n - 1 <= 2 / 3 * m)

    print("\nWhen it comes\n")
    check("a clean signal: never", not poor(feed(DecisionLayer(), [True] * 400)))
    check("8 of 12 rejected: no", not poor(feed(DecisionLayer(), [False] * 8 + [True] * 4)))
    got = poor(feed(DecisionLayer(), [False] * 9))
    check("9 rejected in a row: one notice, at the 9th", [i for i, _ in got] == [8])
    if got:
        a = got[0][1]
        check("an info notice from the device, for the patient",
              a.severity == "info" and a.source == "device" and a.evidence.get("audience") == "patient")
    got = poor(feed(DecisionLayer(), [False, True, False] * 4 + [False] * 3))
    check("rejected windows need not be in a row: 9 of the last 12", len(got) == 1, str([i for i, _ in got]))

    print("\nWhat it does not count\n")
    check("lead-off windows: that is check_patch's notice",
          not poor(feed(DecisionLayer(), [False] * 40, lead_off=True)))
    check("windows with missing samples: not counted", not poor(feed(DecisionLayer(), [False] * 40, complete=False)))
    check("lead status unknown: the gate decides, so it counts",
          len(poor(feed(DecisionLayer(), [False] * 9, lead_off=None))) == 1)

    print("\nEpisodes\n")
    got = poor(feed(DecisionLayer(), [False] * 400))
    check("a long poor stretch: still one notice", len(got) == 1)
    got = poor(feed(DecisionLayer(), [False] * 20 + [True] * 11 + [False] * 20))
    check("11 clean windows (under 30 s) do not end it", len(got) == 1)
    got = poor(feed(DecisionLayer(), [False] * 20 + [True] * 12 + [False] * 20))
    check("12 clean windows (30 s) end it; the next poor stretch is a new notice", [i for i, _ in got] == [8, 40],
          str([i for i, _ in got]))

    print("\nThe alerts around it\n")
    dl = DecisionLayer()
    feed(dl, [False] * 8)
    asy = RateReport(findings=[Finding("asystole", "critical", 8.0)], longest_gap_sec=8.0)
    got = dl.on_rate(9 * STEP, asy, usable=False, lead_off=False)
    check("asystole with the leads on still alerts in a rejected window, beside the notice",
          sorted(a.kind for a in got) == ["asystole", "poor_signal"], str([a.kind for a in got]))
    dl = DecisionLayer()
    brady = RateReport(findings=[Finding("profound_bradycardia", "critical", 25.0)])
    got = [a.kind for a in dl.on_rate(STEP, brady, usable=True, lead_off=False)]
    check("a gate-accepted window alerts as before", got == ["profound_bradycardia"], str(got))
    dl = DecisionLayer()
    feed(dl, [False] * 15 + [True] * 5)
    check("the doctor's report counts the rejected windows", dl.report()["poor_signal_windows"] == 15)

    print("\n" + ("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
