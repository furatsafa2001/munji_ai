"""exports/fast_narrow_golden.json (munji_ai/export/fast_narrow_golden.py) read back, and the SVT tracker run again on
its signals. No model and no dataset.

    python -B tests/test_fast_narrow_golden.py

Expected (written 18 December 2026, before the first run; the task's numbers, from its run on Linux)
  A. counts   31 cases. The learnt runs: 3,715 decisions, 486 of them fast, 5,027 beats matched; events: 29 template,
              8 alert, 13 report. 29 given runs: 3,505 decisions, 486 fast, their events the learnt run's without its
              template event in 29 of 29. Every case's learnt run as fast_narrow_golden.EXPECT_CASES (samples,
              decisions, fast decisions, template, the events other than the template): 31 of 31.
  B. v1       the 17 app cases against exports/app_reference_golden.json: the events (kind and t) are its fast_narrow
              events and [template start, template end, the template event's t] its patch_on.tracker_template, in
              17 of 17; cinc/a142s and cinc/a103l learn none.
  C. trace    the learnt run without a trace, on each case's stored signal: the stored events, in 31 of 31.
  D. chunks   tracker/svt pushed 250, 37 and 2,500 samples in turn: the stored events and trace.
  F. margins  over every beat matched in the learnt runs, within 1e-12: shape nearest 0.90 0.0832046406232001
              (synthetic/svt_jitter); shape nearest 0.60 0.15410867083107027 (tracker/vt_new_shape); size nearest 0.5
              0.12185610665756108 (synthetic/vf); size nearest 2.0 0.4945490584737362 (tracker/svt_with_run); and
              the file's margins field says the same.
  H. size     about 5.3 MB, at most 10 MB.
  Also        the app cases' signals are rate_engine_golden.json's (their sha256); 3 cases drawn at random (numpy
              default_rng(20261218)) give their stored trace, learnt and given; no absolute path in the script.
  E (tests/test_fast_narrow_tracker.py: ALL CHECKS PASSED, the same PASS lines as on main before the change) and
  G (python -B -m munji_ai.export.fast_narrow_golden --check: "same" for each case and the whole file) are run as
  commands; their results are in the script's docstring.

Result (18 December 2026, the Mac, 10 s): ALL PASS. A, B, C, D, F and H as expected (5.1 MB); the 31 signals read
back; the drawn cases (tracker/svt_hover_150, synthetic/pvc, synthetic/lead_off) give their stored runs, learnt and
given; no absolute path. E and G as expected (the script's docstring).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from munji_ai.export import fast_narrow_golden as G  # noqa: E402

FILE = ROOT / "exports" / "fast_narrow_golden.json"
RATE = ROOT / "exports" / "rate_engine_golden.json"
V1 = ROOT / "exports" / "app_reference_golden.json"
DRAWN = 3
SEED = 20261218
ok = True


def check(name, cond, detail=""):
    global ok
    ok = ok and bool(cond)
    print(f"  {'PASS' if cond else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))


def main() -> int:
    for p in (FILE, RATE, V1):
        if not p.exists():
            check("the files are there", False, str(p.relative_to(ROOT)))
            return 1
    doc = json.loads(FILE.read_text())
    golden, v1 = json.loads(RATE.read_text()), json.loads(V1.read_text())
    cases = doc["cases"]

    n = G.counts(cases)
    tot = {k: n[k] for k in G.EXPECT}
    check("A. the totals", tot == G.EXPECT and n["given_same_events"] == G.EXPECT["given"],
          f"{tot}, given runs' events the learnt run's in {n['given_same_events']}")
    rows = {c["name"]: G.row_of(c) for c in cases}
    bad = [k for k in G.EXPECT_CASES if rows.get(k) != G.EXPECT_CASES[k]] + [k for k in rows if k not in G.EXPECT_CASES]
    check("A. every case's learnt run as EXPECT_CASES", not bad and list(rows) == list(G.EXPECT_CASES),
          f"{len(G.EXPECT_CASES) - len(bad)} of {len(G.EXPECT_CASES)}" + (f"; not {bad[:3]}: {rows.get(bad[0])}"
                                                                           if bad else ""))

    v1cases = {c["name"]: c for c in v1["cases"]}
    app = [c for c in cases if not c["name"].startswith("tracker/")]
    agree = [c["name"] for c in app if c["name"] in v1cases and G.against_v1(c, v1cases[c["name"]])]
    check("B. the app cases' events and template as app_reference_golden.json", len(agree) == len(app) == 17
          and all(rows[k][3] is None for k in G.NO_TEMPLATE), f"{len(agree)} of {len(app)}")

    signals, failed = {}, []
    for c in cases:
        try:
            signals[c["name"]] = G.signal_of_case(c, golden)
        except Exception as e:                                  # noqa: BLE001 - any refusal is the failure
            failed.append(f"{c['name']}: {e}")
    check("the stored signals read back (the app cases' sha256 as rate_engine_golden.json's)",
          not failed and all(signals[c["name"]].size == c["samples"] for c in cases),
          failed[0] if failed else f"{len(signals)} signals")
    if failed:
        print("SOME FAILED")
        return 1

    same = []
    for c in cases:
        ev, _ = G.run(signals[c["name"]], c["step"], trace=False)
        if [G.event_row(e) for e in ev] == c["learnt"]["events"]:
            same.append(c["name"])
    check("C. the learnt run without a trace gives the stored events", len(same) == len(cases) == 31,
          f"{len(same)} of {len(cases)}")

    svt = next(c for c in cases if c["name"] == "tracker/svt")
    got = G.the_run(signals["tracker/svt"], svt["step"], chunks=G.CHUNKS)
    check("D. tracker/svt pushed 250, 37 and 2,500 samples in turn: the stored events and trace", got == svt["learnt"])

    m = G.margins(cases)
    check("F. the margins as expected, within 1e-12, and as the file says", G.margins_as_expected(m)
          and m == doc["margins"], "; ".join(f"{k} {v['margin']!r} ({v['case']})" for k, v in m.items()))

    mb = FILE.stat().st_size / 1e6
    check("H. the file at most 10 MB", mb <= G.MAX_MB, f"{mb:.1f} MB")

    rng = np.random.default_rng(SEED)
    picked = sorted(rng.choice(len(cases), size=DRAWN, replace=False).tolist())
    bad = []
    for i in picked:
        c = cases[i]
        x = signals[c["name"]]
        if G.the_run(x, c["step"]) != c["learnt"]:
            bad.append(f"{c['name']} learnt")
        if c["given"] is not None and G.the_run(x, c["step"], G.template_of(c["learnt"]["events"])) != c["given"]:
            bad.append(f"{c['name']} given")
    check(f"{DRAWN} cases drawn at random give their stored runs, trace and events", not bad,
          ", ".join(bad) if bad else ", ".join(cases[i]["name"] for i in picked))

    text = (ROOT / "munji_ai" / "export" / "fast_narrow_golden.py").read_text()
    check("no absolute path in the script", not any(s in text for s in ("/Users/", "/home/", "/tmp/", "/mnt/", "C:\\")))

    print("ALL PASS" if ok else "SOME FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
