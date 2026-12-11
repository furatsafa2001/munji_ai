"""The size memory that goes on from one window to the next (qrs_detect.MEMORY_CARRY, off until
experiments/memory_carry_eval.py passes): off it is not used; on, an odd beat or an artifact first in a window no
longer starts the memory, a remembered beat leaves it one window after its R, and the standstill, the heart block
and the alternating beats are read as before.

    python tests/test_memory_carry.py
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import memory_carry_eval as E  # noqa: E402
import missed_beats_why as M  # noqa: E402
import test_qrs_trace as TQ  # noqa: E402
import test_rules as TR  # noqa: E402

from munji_ai import config as C  # noqa: E402
from munji_ai.rules import qrs_detect as Q  # noqa: E402
from munji_ai.rules import rate_engine as R  # noqa: E402

FS = C.TARGET_FS
WIN = C.RULES_WINDOW_SEC
STEP = int(C.RULES_STRIDE_SEC * FS)
ok = True


def check(name, cond, detail=""):
    global ok
    ok = ok and bool(cond)
    print(f"  {'PASS' if cond else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))


def both(x) -> tuple:
    """(now, carry): each the alerts streamed at the app's stride; the switch is put back."""
    keep = Q.MEMORY_CARRY
    try:
        Q.MEMORY_CARRY = False
        a = E.streamed(x)
        Q.MEMORY_CARRY = True
        b = E.streamed(x)
    finally:
        Q.MEMORY_CARRY = keep
    return a, b


def detect(x, **kw):
    return Q.detect_qrs(x, FS, min_amp_mv=C.QRS_MIN_AMP_MV, **kw)


def main() -> int:
    print("The switch\n")
    check("off by default: the app's detector is the one every result so far was measured with",
          Q.MEMORY_CARRY is False and all(rep.carry is None for _, rep in R.sliding_reports(TR.ecg(seconds=60))))
    check("a beat leaves the memory one rate window after its R", Q.MEMORY_AGE_SEC == C.RULES_WINDOW_SEC == 40.0)
    strips = [TR.ecg(bpm=72), TR.ecg(bpm=40), TR.ecg(bpm=150), TR.ecg(bpm=80, r_mv=1.0, t_mv=1.2),
              TR.ecg(bpm=60, p_mv=0.15), TR.quiet()]
    t = np.arange(0.5, WIN, 60 / 70)
    x = TQ.ecg(WIN, t, np.full(len(t), 0.3), np.random.default_rng(0))
    x[int(0.2 * FS):int(0.8 * FS)] += 2.0 * np.sin(2 * np.pi * 3 * np.arange(int(0.6 * FS)) / FS)
    strips.append(x)
    same = all(np.array_equal(detect(s), detect(s, carry=[])) and np.array_equal(detect(s), detect(s, carry=None))
               for s in strips)
    check("nothing carried yet (the first window): the same beats as the per-window memory", same)
    try:
        detect(TR.ecg(bpm=72), carry=[], ref_amp_mv=1.0)
        refused = False
    except ValueError:
        refused = True
    check("not used with a patch-on size (not adopted): refused", refused)

    print("\nWhat it hands on\n")
    x = TQ.ecg(WIN, np.arange(0.5, WIN, 1.0), np.full(39, 1.0), np.random.default_rng(1))
    out, trace = [], []
    peaks = detect(x, carry=[], carry_at=STEP, carry_out=out, trace=trace)
    went_in = [(r, s) for c, r, what, s, _ in trace if what in M.MEMORY_IN and c < STEP]
    check("the memory as it stood where the next window starts: only beats remembered before it, counted from it",
          out == [(r - STEP, s) for r, s in went_in] and len(out) == 2, f"{out}")
    out = []
    detect(x, carry=[], carry_out=out)
    check("by default where the window ends: its last 8 beats", len(out) == Q.MEMORY_LEN
          and out[-1][0] == int(peaks[-1]) - len(x), f"{out[-3:]}")
    old = [(-int(38 * FS), 2.0), (-int(36 * FS), 1.0), (-int(5 * FS), 1.0)]
    check("handed on across a window not analysed: one stride older, a beat then over 40 s old gone",
          Q.carry_on(old, STEP, FS) == [(-int(36 * FS) - STEP, 1.0), (-int(5 * FS) - STEP, 1.0)],
          f"{Q.carry_on(old, STEP, FS)}")
    rep = R.analyse(np.zeros(int(WIN * FS)), FS, carry=old)
    check("a flat window hands it on the same way", rep.flat and rep.carry == Q.carry_on(old, STEP, FS))

    print("\nWhat it is for: an odd beat or an artifact first in a window, after the patient's beats\n")
    named = {n: (x, e) for n, x, e in E.streams()}
    for n in ("an odd 2.5 mV beat at 50.05 s among 0.35 mV beats", "a 2 mV artifact at 50 s among 0.35 mV beats",
              "a 2 mV artifact at 51 s among 0.35 mV beats"):
        a, b = both(named[n][0])
        check(f"{n}: now a false asystole alert (it went in first in a window), carry none",
              [k for _, k in a["alerts"]] == ["asystole"] and not b["alerts"],
              f"now {a['alerts']}, carry {b['alerts']}")

    print("\nWhat it must keep\n")
    for n, (x, event) in named.items():
        if not event:
            continue
        a, b = both(x)
        check(f"{n}: the same alerts at the same moments", a["alerts"] == b["alerts"] and a["alerts"],
              f"now {a['alerts']}, carry {b['alerts']}")
    for n in ("an artifact first, then 0.35 mV beats", "an odd 2.5 mV beat at 0.5 s among 0.35 mV beats",
              "an odd 2.5 mV beat at 51.3 s among 0.35 mV beats",
              "the QRS shrinks from 1.0 to 0.4 mV at 60 s and stays",
              "the QRS shrinks from 1.0 to 0.3 mV at 60 s and stays",
              "one 1.5 mV beat, then 0.35 mV beats", "a 3 mV artifact at 60 s among 1 mV beats"):
        a, b = both(named[n][0])
        check(f"{n}: no more alerts than now (the first window and a real change in size: as now)",
              len(b["alerts"]) <= len(a["alerts"]), f"now {a['alerts']}, carry {b['alerts']}")

    print("\nThe memory ages, and the trace says so\n")
    big = TQ.ecg(WIN, np.arange(0.5, WIN, 60 / 70), np.full(46, 1.0), np.random.default_rng(2))
    out = []
    detect(big, carry=[], carry_out=out)
    small = TQ.ecg(WIN, np.arange(0.5, WIN, 60 / 70), np.full(46, 0.35), np.random.default_rng(3))
    trace = []
    p1 = detect(small, carry=out, trace=trace)
    p2 = detect(small, carry=out)
    events = [e[2] for e in trace]
    aged = [e for e in trace if e[2] == "memory: aged out"]
    check("0.35 mV beats after 1 mV ones: each 1 mV beat leaves the memory 40 s after its R",
          events.count("memory: carried") == len(out) == len(aged)
          and all(e[0] - e[1] > Q.MEMORY_AGE_SEC * FS for e in aged), f"{len(out)} carried, {len(aged)} aged out")
    check("... and the 0.35 mV beats go in once it is empty", events.index("memory: first") > trace.index(aged[-1])
          if "memory: first" in events and aged else False)
    check("the trace changes no beat, its events are named, and the memory replayed from it is the detector's",
          np.array_equal(p1, p2) and set(events) <= set(Q.TRACE_EVENTS) and M.memory_at(trace)[1])

    print("\nThe report\n")
    x = TR.ecg(bpm=70, times=TR.regular(0.5, 60 / 70, 15.0) + TR.regular(20.0, 60 / 70, WIN - 0.4))
    rep = R.analyse(x)
    check("the longest quiet gap is placed: from the beat before the pause (14.2 s) to the beat after (20.0 s)",
          rep.gap_at and abs(rep.gap_at[0] / FS - 14.21) < 0.1 and abs(rep.gap_at[1] / FS - 20.0) < 0.1
          and "pause" in rep.kinds(), f"{rep.gap_at} {sorted(rep.kinds())}")
    keep = Q.MEMORY_CARRY
    try:
        Q.MEMORY_CARRY = True
        reps = [r for _, r in R.sliding_reports(TR.ecg(seconds=60))]
    finally:
        Q.MEMORY_CARRY = keep
    check("sliding_reports hands each window's memory to the next when the switch is on",
          all(r.carry for r in reps) and Q.MEMORY_CARRY is False, f"{len(reps)} windows")

    print("\n" + ("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
