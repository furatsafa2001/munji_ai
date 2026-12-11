"""The size memory that must earn its say (qrs_detect.MEMORY_TRUST, off until experiments/memory_trust_eval.py
passes): off it is not used; on, one odd beat first in a window no longer locks the size rule, and the P waves of
a standstill that comes after the patient's beats are still turned down.

    python tests/test_memory_trust.py
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import missed_beats_why as M  # noqa: E402
import test_qrs_trace as TQ  # noqa: E402
import test_rules as TR  # noqa: E402

from munji_ai import config as C  # noqa: E402
from munji_ai.decision.decision_layer import DecisionLayer  # noqa: E402
from munji_ai.rules import qrs_detect as Q  # noqa: E402
from munji_ai.rules import rate_engine as R  # noqa: E402

FS = C.TARGET_FS
WIN = C.RULES_WINDOW_SEC
ok = True


def check(name, cond, detail=""):
    global ok
    ok = ok and bool(cond)
    print(f"  {'PASS' if cond else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))


def both(fn):
    """(fn() with the switch off, fn() with it on); the switch is put back."""
    keep = Q.MEMORY_TRUST
    try:
        Q.MEMORY_TRUST = False
        a = fn()
        Q.MEMORY_TRUST = True
        b = fn()
    finally:
        Q.MEMORY_TRUST = keep
    return a, b


def standstill(p_mv: float, onset: float, seconds: float, seed: int = 5) -> np.ndarray:
    """1 mV beats at 75 bpm, then from onset only the P waves of p_mv (ventricular standstill), as tests/test_rules
    section 8b builds it."""
    x = TR.ecg(times=TR.regular(0.4, 0.8, onset), seconds=seconds)
    p_only = TR.ecg(times=TR.regular(onset + 0.4, 0.8, seconds - 0.4), seconds=seconds, r_mv=0.0, t_mv=0.0,
                    p_mv=p_mv, seed=seed)
    x[int((onset + 0.3) * FS):] = p_only[int((onset + 0.3) * FS):]
    return x


def windows(x) -> list:
    """(t_end, kinds) of every window at the app's stride."""
    return [(t, rep.kinds()) for t, rep in R.sliding_reports(x)]


def first_asystole_alert(x):
    """When the decision layer sends the first asystole alert (leads on), or None."""
    dl = DecisionLayer()
    for t, rep in R.sliding_reports(x):
        if any(a.kind == "asystole" for a in dl.on_rate(t, rep, usable=True, lead_off=False)):
            return t
    return None


def main() -> int:
    print("The switch\n")
    check("off by default: the app's detector is the one every result so far was measured with",
          Q.MEMORY_TRUST is False)
    check("three beats over Pan-Tompkins' 2 s learning phase", Q.MEMORY_MIN_BEATS == 3
          and Q.MEMORY_MIN_SEC == Q.LEARN_SEC == 2.0)
    for name, x in (("72 bpm", TR.ecg(bpm=72)), ("40 bpm", TR.ecg(bpm=40)), ("150 bpm", TR.ecg(bpm=150)),
                    ("tall T waves", TR.ecg(bpm=80, r_mv=1.0, t_mv=1.2)), ("P and T waves", TR.ecg(bpm=60, p_mv=0.15)),
                    ("quiet", TR.quiet())):
        a, b = both(lambda: R.analyse(x))
        check(f"an ordinary strip, the same beats and findings either way ({name})",
              a.n_beats == b.n_beats and a.kinds() == b.kinds(), f"{a.n_beats} vs {b.n_beats}")
    a, b = both(lambda: R.analyse(TR.ecg(bpm=72), ref_amp_mv=1.0))
    check("with a patch-on size, the switch changes nothing", a.n_beats == b.n_beats and a.kinds() == b.kinds())

    print("\nWhat it is for: one odd beat first in the window\n")
    t = np.arange(0.5, WIN, 60 / 70)
    x = TQ.ecg(WIN, t, np.full(len(t), 0.3), np.random.default_rng(0))
    x[int(0.2 * FS):int(0.8 * FS)] += 2.0 * np.sin(2 * np.pi * 3 * np.arange(int(0.6 * FS)) / FS)
    a, b = both(lambda: R.analyse(x))
    check("a 2 mV artifact first, then 0.3 mV beats: off, a false asystole; on, the beats (70 bpm), no asystole",
          "asystole" in a.kinds() and "asystole" not in b.kinds() and abs(b.bpm - 70) <= 5
          and b.n_beats >= 0.9 * len(t), f"off {a.n_beats} beats {sorted(a.kinds())}; on {b.n_beats} beats, "
          f"{b.bpm:.0f} bpm {sorted(b.kinds())}")
    times = TR.regular(0.5, 0.8, WIN - 0.4)
    x = TR.ecg(times=times[:1], r_mv=1.5, t_mv=0.3) + TR.ecg(times=times[1:], r_mv=0.35, t_mv=0.1, seed=2,
                                                            noise_mv=0.0)
    a, b = both(lambda: R.analyse(x))
    check("one large beat, then small (paced-like) beats (tests/test_rules section 11, no patch-on size): on, "
          "75 bpm and no asystole", "asystole" not in b.kinds() and abs(b.bpm - 75) <= 7.5,
          f"off {a.n_beats} beats {sorted(a.kinds())}; on {b.n_beats} beats, {b.bpm:.0f} bpm")
    t = np.arange(0.5, WIN, 60 / 70)
    x = TQ.ecg(WIN, t, np.where(np.arange(len(t)) == 0, 2.5, 0.35), np.random.default_rng(5))
    a, b = both(lambda: R.analyse(x))
    check("a 2.5 mV odd beat first, then 0.35 mV beats: on, no false asystole", "asystole" not in b.kinds()
          and "asystole" in a.kinds(), f"off {sorted(a.kinds())}; on {b.n_beats} beats {sorted(b.kinds())}")

    print("\nWhat it must keep: the standstill after the patient's beats\n")
    for p_mv in (0.12, 0.20, 0.25, 0.30):
        x = standstill(p_mv, 8.0, WIN)
        a, b = both(lambda: R.analyse(x))
        check(f"8 s of beats, then P waves {p_mv:.2f} mV only (tests/test_rules section 8b): asystole either way",
              "asystole" in a.kinds() and "asystole" in b.kinds(), f"on {b.n_beats} beats {sorted(b.kinds())}")
    for p_mv in (0.20, 0.25, 0.30):
        x = standstill(p_mv, 60.0, 120.0)
        (fa, wa), (fb, wb) = both(lambda: (first_asystole_alert(x), windows(x)))
        na = sum("asystole" in k for _, k in wa)
        nb = sum("asystole" in k for _, k in wb)
        check(f"streaming, standstill at 60 s with P waves {p_mv:.2f} mV: the first asystole alert at the same moment",
              fa is not None and fa == fb, f"off {fa} s, on {fb} s")
        check("... and it reads asystole in as many windows, less at most the one starting within the memory's "
              "2 s before the standstill", na - 1 <= nb <= na, f"off {na} windows, on {nb}")
    for p_mv in (0.20, 0.25, 0.30):
        x = TR.ecg(bpm=60, r_mv=0.0, t_mv=0.0, p_mv=p_mv, seed=5)
        a, b = both(lambda: R.analyse(x))
        check(f"a whole window of P waves {p_mv:.2f} mV: the same either way (the known limit, docs/rules_engine.md)",
              a.n_beats == b.n_beats and a.kinds() == b.kinds(), f"{a.n_beats} vs {b.n_beats}")
    x = standstill(0.25, 1.5, WIN)
    a, b = both(lambda: R.analyse(x))
    print("  (reported) its cost: a window holding only 2 beats before a standstill of 0.25 mV P waves reads "
          f"{sorted(a.kinds())} off, {sorted(b.kinds())} on; at the app's 2.5 s stride, the windows before it "
          "held the beats that send the alert")

    print("\nThe trace with the switch on\n")
    rng = np.random.default_rng(5)
    n = replayed = restarts = 0
    seen = set()
    keep = Q.MEMORY_TRUST
    Q.MEMORY_TRUST = True
    try:
        for _ in range(200):
            bpm = rng.uniform(30, 180)
            t = np.arange(rng.uniform(0.1, 1.0), WIN, 60 / bpm)
            amps = rng.choice([1.0, 0.5, 0.3]) * rng.uniform(0.5, 1.5, len(t)) ** rng.choice([0, 1, 2])
            x = TQ.ecg(WIN, t, amps, rng, rng.choice([0.005, 0.02, 0.06]))
            if rng.random() < 0.7:
                a0 = int(rng.uniform(0, 5) * FS)
                x[a0:a0 + int(0.6 * FS)] += rng.uniform(1, 6) * np.sin(2 * np.pi * 3 * np.arange(int(0.6 * FS)) / FS)
            trace = []
            p1 = Q.detect_qrs(x, FS, min_amp_mv=C.QRS_MIN_AMP_MV, trace=trace)
            p2 = Q.detect_qrs(x, FS, min_amp_mv=C.QRS_MIN_AMP_MV)
            n += 1
            seen |= {e[2] for e in trace}
            restarts += any(e[2] == "memory: restarted" for e in trace)
            replayed += bool(M.memory_at(trace)[1] and np.array_equal(p1, p2))
    finally:
        Q.MEMORY_TRUST = keep
    check("the trace changes no beat, and the memory replayed from it (restarts included) is the detector's",
          replayed == n, f"{replayed} of {n}")
    check("restarts happen and are traced", restarts > 0 and "memory: restarted" in seen
          and seen <= set(Q.TRACE_EVENTS), f"{restarts} windows")

    print("\n" + ("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
