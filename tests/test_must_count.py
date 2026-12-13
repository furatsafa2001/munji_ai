"""EC13's must-count size in the detector's size rule (qrs_detect.MUST_COUNT), on built windows: s30771's case counted,
P waves and tall T waves still not, nothing else changed.

    python tests/test_must_count.py
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import test_rules as TR  # noqa: E402

from munji_ai import config as C  # noqa: E402
from munji_ai.rules import qrs_detect as Q  # noqa: E402
from munji_ai.rules import rate_engine as R  # noqa: E402

FS = C.TARGET_FS
WIN = C.RULES_WINDOW_SEC
ok = True


def check(name, cond, detail=""):
    global ok
    ok = ok and bool(cond)
    print(f"  {'PASS' if cond else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))


def both(x) -> dict:
    """The rate engine on x with MUST_COUNT off and on: {on: (beats, findings' kinds, unreadable gap s)}."""
    out = {}
    keep = Q.MUST_COUNT
    try:
        for on in (False, True):
            Q.MUST_COUNT = on
            r = R.analyse(x, FS)
            out[on] = (tuple(int(p) for p in r.peaks), r.kinds(), float(r.unreadable_gap_sec))
    finally:
        Q.MUST_COUNT = keep
    return out


def events_at(x, t: float, on: bool) -> list:
    """The detector's trace events of the candidate at t s (within 150 ms), memory events left out."""
    keep = Q.MUST_COUNT
    trace = []
    try:
        Q.MUST_COUNT = on
        Q.detect_qrs(x, FS, min_amp_mv=C.QRS_MIN_AMP_MV, count_rejected=True, trace=trace)
    finally:
        Q.MUST_COUNT = keep
    return list(dict.fromkeys(e[2] for e in trace if abs(e[1] / FS - t) < 0.15 and not e[2].startswith("memory")))


def s30771(small_mv=0.7, r_mv=2.5, rr=0.7, pause=3.5) -> tuple:
    """s30771's case: the patient's beats of r_mv every rr s, then one of small_mv on time, a true pause of pause s,
    then the patient's beats again (T waves a fifth of each beat). (window, the small beat's time)."""
    before = TR.regular(0.4, rr, 20.0)
    at = before[-1] + rr
    after = TR.regular(at + pause, rr, WIN - 0.4)
    x = TR.ecg(times=before + after, r_mv=r_mv, t_mv=0.2 * r_mv)
    return x + TR.ecg(times=[at], r_mv=small_mv, t_mv=0.2 * small_mv, noise_mv=0.0, seed=9), at


def counted(beats, t: float) -> bool:
    return bool(np.any(np.abs(np.asarray(beats) / FS - t) < 0.15))


def main() -> int:
    print("The switch\n")
    check("off as imported; EC13's must-count size 0.5 mV", Q.MUST_COUNT is False and C.QRS_MUST_COUNT_MV == 0.5)

    print("\ns30771's case\n")
    x, at = s30771()
    r = both(x)
    size = float(R.qrs_amplitudes_mv(x, np.array([int(round(at * FS))]), FS)[0])
    off_ev, on_ev = events_at(x, at, False), events_at(x, at, True)
    check("off: a beat of 0.74 mV after beats of 2.5 mV is turned down by the size rule in the search-back, the gap "
          "then holds it: not quiet, no pause", 0.5 <= size < 1.0 and not counted(r[False][0], at)
          and "search-back: size rule" in off_ev and "pause" not in r[False][1] and r[False][2] > 3.5,
          f"{size:.2f} mV; {off_ev}; {r[False][1]}; unreadable {r[False][2]:.1f} s")
    check("on: the same beat is taken by the search-back and the 3.5 s pause found", counted(r[True][0], at)
          and "accepted: search-back" in on_ev and "pause" in r[True][1], f"{on_ev}; {r[True][1]}")
    sizes = {}
    for small in (0.55, 0.9):
        y, t = s30771(small_mv=small)
        q = both(y)
        sizes[small] = (counted(q[False][0], t), counted(q[True][0], t), "pause" in q[True][1])
    check("beats of 0.55 and 0.9 mV: turned down off, counted on, the pause found",
          sizes == {0.55: (False, True, True), 0.9: (False, True, True)}, str(sizes))
    y, t = s30771(small_mv=0.38)
    q = both(y)
    check("a beat under 0.5 mV (0.42 mV): the rule as it was, the same beats on and off", q[False] == q[True],
          f"{R.qrs_amplitudes_mv(y, np.array([int(round(t * FS))]), FS)[0]:.2f} mV")
    check("off again after", Q.MUST_COUNT is False)

    print("\nWhat it must not change\n")
    stand = {}
    for r_mv in (1.0, 2.0, 3.0):
        for p_mv in (0.20, 0.25, 0.30):
            y = TR.ecg(times=TR.regular(0.4, 0.8, 8.0), r_mv=r_mv, t_mv=0.2 * r_mv)
            p_only = TR.ecg(times=TR.regular(8.4, 0.8, WIN - 0.4), r_mv=0.0, t_mv=0.0, p_mv=p_mv, seed=5)
            y[int(8.3 * FS):] = p_only[int(8.3 * FS):]
            q = both(y)
            stand[(r_mv, p_mv)] = q[False] == q[True] and "asystole" in q[True][1]
    check("ventricular standstill after the patient's beats (QRS 1, 2, 3 mV), P waves of 0.20, 0.25, 0.30 mV only: "
          "asystole, the same beats on and off", all(stand.values()), str([k for k, v in stand.items() if not v]))
    tall = {}
    for t_frac in (0.4, 0.6):
        before = TR.regular(0.4, 0.7, 20.0)
        after = TR.regular(before[-1] + 3.5, 0.7, WIN - 0.4)
        q = both(TR.ecg(times=before + after, r_mv=2.5, t_mv=t_frac * 2.5))
        tall[t_frac] = q[False] == q[True] and "pause" in q[True][1]
    check("a true 3.5 s pause after beats of 2.5 mV with tall T waves (0.4 and 0.6 of the QRS): the pause, the same "
          "beats on and off", all(tall.values()), str(tall))
    same = {}
    for r_mv in (0.3, 1.0, 2.5):
        for bpm in (50, 75, 120):
            q = both(TR.ecg(bpm=bpm, r_mv=r_mv, t_mv=0.3 * r_mv, p_mv=0.1 * r_mv, seed=3))
            same[(r_mv, bpm)] = q[False] == q[True]
    check("steady rhythms (QRS 0.3, 1, 2.5 mV at 50, 75, 120 bpm): the same beats on and off", all(same.values()),
          str([k for k, v in same.items() if not v]))
    check("off after all of it", Q.MUST_COUNT is False)

    print("\nALL CHECKS PASSED" if ok else "\nSOME CHECKS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
