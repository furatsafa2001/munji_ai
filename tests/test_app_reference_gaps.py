"""The app reference with gaps (munji_ai/inference/app_reference.py, "Gaps and new measurements"): the patch's
Bluetooth events through PhoneRun, on synthetic cases with the stand-in models of tests/test_app_reference.py.

    python tests/test_app_reference_gaps.py

Expected (written 16 December 2026, before the first run): G1 to G6 of the module docstring.
  G1  synthetic/svt and synthetic/clean fed as events, with no gap: the alerts (t, kind, `at`), the calls and the
      patch-on of run() on the packets' samples;
  G2  synthetic/clean, one packet lost at 100 s: one gap of 8 samples (bluetooth), the timeline as long as the case;
      no check_patch; one measurement; the patch-on found once;
  G3  synthetic/clean, the link down from 100 to 160 s: one check_patch (cause bluetooth, t and `at` inside the
      gap); no other alert the case without the gap does not send; one measurement;
  G4  synthetic/clean, a lead off at 100 s as the patch does it (the second before marked off, 35 s with no ECG and
      the status not streaming, the sequence + 1): one check_patch (cause patch); two measurements, the second from
      135 s, a second patch-on found; the second before 100 s marked off; no other alert the case without it sends
      not;
  G5  synthetic/clean, charging from 100 to 160 s: no check_patch; two measurements;
  G6  no stand-in model ever gets a sample that is not a number, in any of these runs.
  G7  (added 19 December 2026, before its first run) synthetic/svt, the link down from 165 s to past the end of the
      wear (the events after the end left out, so the link never comes back), the SVT tracker keeping a trace and
      counting what it is given: one tracker; finished once, pushed nothing after its finish and no sample that is
      not a number; its last decision at 162.5 s, 50 decisions in all; its events a template at 10.0 s; the alerts
      one check_patch, cause bluetooth. On the finish() of 068b3a6 (it pushed the gap's missing samples into the
      tracker that had ended at the gap, and finished it again) it fails: 40,616 samples pushed after the finish,
      all missing; finished twice; 115 decisions, the last at 325.0 s.
"""

import importlib.util
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from munji_ai.export import app_golden as G  # noqa: E402
from munji_ai.inference import app_reference as A  # noqa: E402
from munji_ai.inference import ble_packets as BLE  # noqa: E402

spec = importlib.util.spec_from_file_location("test_app_reference", ROOT / "tests" / "test_app_reference.py")
T = importlib.util.module_from_spec(spec)
sys.modules["test_app_reference"] = T
spec.loader.exec_module(T)

FS = A.FS
P = BLE.PERIOD_S
STREAMING = 1 << BLE.STATUS_BITS["streaming"]
CHARGING = 1 << BLE.STATUS_BITS["charging"]
OFF = 1 << BLE.LEAD_OFF_BIT
ok = True
nan_seen: list = []


def check(name, cond, detail=""):
    global ok
    ok = ok and bool(cond)
    print(f"  {'PASS' if cond else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))


def finite_models(case) -> A.Models:
    """The stand-ins, each refusing (noting) an input that is not a number (G6)."""
    m = T.oracle(case)

    def guard(name, f):
        def g(X, *a):
            if not np.isfinite(np.asarray(X, np.float64)).all():
                nan_seen.append(name)
            return f(X, *a)
        return g

    import dataclasses
    return dataclasses.replace(m, **{k: guard(k, getattr(m, k)) for k in ("gate", "beat", "rhythm", "shockable",
                                                                          "comparator", "wide")})


def events(mv, lost=(), down=None, lead_off=None, charging=None, seq0=G.SEQUENCE_START) -> list:
    """The case's packets as Bluetooth events on the phone's clock (t = the packet's last sample + 1, / fs).
    lost: packet numbers never received; down (a, b): the link down, no packet from a to b s; lead_off (a, b): the
    patch's lead off at a s, no ECG and not streaming until b s, then the sequence + 1; charging (a, b): the same,
    charging. A status every 2 s, the timer every 0.5 s."""
    counts, _ = BLE.to_counts(mv)
    n = counts.size // BLE.SAMPLES
    ev = [(0.0, "connected", None), (0.0, "lead", 0), (0.0, "status", STREAMING)]
    stop = lead_off or charging
    seq = seq0
    for j in range(n):
        t = (j + 1) * BLE.SAMPLES / FS
        if j in lost or (down and down[0] <= t < down[1]) or (stop and stop[0] < t <= stop[1]):
            if not stop or not (stop[0] < t <= stop[1]):
                seq += 1                                  # the patch counts what it could not send
            continue
        ev.append((t, "packet", BLE.pack(counts[j * BLE.SAMPLES:(j + 1) * BLE.SAMPLES], seq % BLE.SEQUENCE_MOD)))
        seq += 1
    end = n * BLE.SAMPLES / FS
    for k in range(1, int(end / 2.0) + 1):
        tk = 2.0 * k
        streaming = not (stop and stop[0] < tk < stop[1])
        byte = STREAMING if streaming else (CHARGING if charging else 0)
        ev.append((tk + 1e-6, "status", byte))                # after a packet at the same time
    ev += [(0.5 * k + 2e-6, "clock", None) for k in range(1, int(end / 0.5) + 1)]
    if down:
        ev += [(down[0] + 0.05, "disconnected", None), (down[1] - 0.01, "connected", None)]
    if lead_off:
        ev += [(lead_off[0], "lead", OFF), (lead_off[1] - 5.0, "lead", 0)]
    return sorted(ev, key=lambda e: e[0])


def case_named(name):
    return next(c for c in G.synthetic_cases() if c["name"] == name)


def decoded(c):
    counts, _ = BLE.to_counts(c["raw"])
    n = counts.size // BLE.SAMPLES * BLE.SAMPLES
    return BLE.to_mv(counts[:n])


def rows(ref):
    return [(round(a.t, 6), a.kind, round(a.at, 6)) for a in ref.alerts]


def main() -> int:
    print("G1: no gap, as events")
    for name in ("synthetic/svt", "synthetic/clean"):
        c = case_named(name)
        mv = decoded(c)
        r0 = A.run(mv, finite_models(c["case"]), lead_off=False, chunk=FS)
        r1 = A.run_events(events(mv), finite_models(c["case"]))
        check(f"{name}: the same alerts (t, kind, at), calls and patch-on as run()",
              rows(r1) == rows(r0) and r1.calls == r0.calls and r1.patch_on == r0.patch_on
              and not r1.gaps and r1.measurements == [0], f"{rows(r1)[:3]} vs {rows(r0)[:3]}")

    c = case_named("synthetic/clean")
    mv = decoded(c)
    base = A.run(mv, finite_models(c["case"]), lead_off=False, chunk=FS)
    base_kinds = {a.kind for a in base.alerts}
    print(f"  (synthetic/clean without a gap: {sorted(base_kinds) or 'no alert'})")

    print("G2: one packet lost at 100 s")
    j = int(100 * FS / BLE.SAMPLES)
    r = A.run_events(events(mv, lost={j}), finite_models(c["case"]))
    check("one gap of 8 samples, bluetooth; the timeline as long", r.gaps == [[j * 8, j * 8 + 8, "bluetooth"]]
          and r._n_raw == mv.size, f"{r.gaps}, {r._n_raw} of {mv.size}")
    check("no check_patch; one measurement; the patch-on found once",
          "check_patch" not in {a.kind for a in r.alerts} and r.measurements == [0] and r.patch_on["found"]
          and not r.patch_ons, str([(a.t, a.kind) for a in r.alerts]))
    check("the windows holding it ran no model", r.no_data_windows > 0, str(r.no_data_windows))

    print("G3: the link down from 100 to 160 s")
    r = A.run_events(events(mv, down=(100.0, 160.0)), finite_models(c["case"]))
    cp = [a for a in r.alerts if a.kind == "check_patch"]
    check("one check_patch, cause bluetooth, sent during the gap", len(cp) == 1
          and cp[0].evidence.get("cause") == "bluetooth" and 100 < cp[0].t < 160 and 100 < cp[0].at < 160,
          str([(a.t, a.at, a.evidence) for a in cp]))
    new = {a.kind for a in r.alerts} - base_kinds - {"check_patch"}
    check("no other alert the case without the gap does not send", not new, str(sorted(new)))
    check("one measurement; the gap on the timeline", r.measurements == [0] and r.gaps
          and abs(r.gaps[0][0] / FS - 100.0) < 0.05 and r._n_raw == mv.size, f"{r.gaps}, {r._n_raw}")

    print("G4: a lead off at 100 s, as the patch does it")
    r = A.run_events(events(mv, lead_off=(100.0, 135.0)), finite_models(c["case"]))
    cp = [a for a in r.alerts if a.kind == "check_patch"]
    check("one check_patch, cause patch", len(cp) == 1 and cp[0].evidence.get("cause") == "patch",
          str([(a.t, a.at, a.evidence) for a in cp]))
    check("two measurements, the second from 135 s", len(r.measurements) == 2
          and abs(r.measurements[1] / FS - 135.0) < 0.05, str([m / FS for m in r.measurements]))
    check("a second patch-on, found", len(r.patch_ons) == 1 and r.patch_ons[0]["found"] and r.patch_on["found"]
          and r.patch_on.get("measurement") == 1, str(r.patch_on))
    lo = int(round(99.0 * FS))
    check("the second before the lead off marked off", (r._lead.a[lo + 8:int(100 * FS)] == 1).all())
    new = {a.kind for a in r.alerts} - base_kinds - {"check_patch"}
    check("no other alert the case without it does not send", not new, str(sorted(new)))

    print("G5: charging from 100 to 160 s")
    r = A.run_events(events(mv, charging=(100.0, 160.0)), finite_models(c["case"]))
    check("no check_patch; two measurements", "check_patch" not in {a.kind for a in r.alerts}
          and len(r.measurements) == 2, f"{[(a.t, a.kind) for a in r.alerts]}, {r.measurements}")
    check("the gap is intended", r.gaps and all(g[2] == "intended" for g in r.gaps), str(r.gaps))

    print("G6: no model got a sample that is not a number")
    check("none", not nan_seen, str(sorted(set(nan_seen))))

    print("G7: synthetic/svt, the link down from 165 s to the end of the wear")
    c = case_named("synthetic/svt")
    mv = decoded(c)
    ev = [e for e in events(mv, down=(165.0, 400.0)) if e[0] <= mv.size / FS]
    made = []

    class Tracker(A.FastNarrowTracker):
        """The app's tracker with a trace, counting what it is given and how often it is finished."""

        def __init__(self, *a, **kw):
            super().__init__(*a, trace=[], **kw)
            self.finished = self.after = self.nan = 0
            self.events = []
            made.append(self)

        def push(self, samples):
            x = np.asarray(samples, float)
            self.after += x.size if self.finished else 0
            self.nan += int(np.isnan(x).sum())
            out = super().push(samples)
            self.events += out
            return out

        def finish(self):
            self.finished += 1
            out = super().finish()
            self.events += out
            return out

    original = A.FastNarrowTracker
    A.FastNarrowTracker = Tracker
    try:
        r = A.run_events(ev, finite_models(c["case"]))
    finally:
        A.FastNarrowTracker = original
    check("one tracker", len(made) == 1, f"{len(made)} made")
    k = made[0]
    check("finished once, pushed nothing after its finish, and no NaN",
          k.finished == 1 and k.after == 0 and k.nan == 0,
          f"finished {k.finished} times, {k.after:,} samples after, {k.nan:,} NaN")
    dec = [s["t"] for s in k.trace if s["stage"] == "decide"]
    check("its last decision at 162.5 s, 50 decisions in all", len(dec) == 50 and dec[-1] == 162.5,
          f"{len(dec)} decisions, the last at {dec[-1] if dec else None} s")
    seen = [(e.kind, e.t) for e in k.events]
    check("its events [('template', 10.0)]", seen == [("template", 10.0)], str(seen))
    check("the alerts one check_patch, cause bluetooth", len(r.alerts) == 1 and r.alerts[0].kind == "check_patch"
          and r.alerts[0].evidence.get("cause") == "bluetooth",
          str([(a.t, a.kind, a.at, a.evidence.get("cause")) for a in r.alerts]))

    print("ALL PASS" if ok else "SOME FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
