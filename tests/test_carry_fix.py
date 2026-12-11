"""The two fixes for the memory that goes on (qrs_detect.SHAPE_CHECK and GAP_ANCHOR), on built signals: off by
default and nothing changes; on, a real pause with P waves going on in it is kept though a small memory was handed in;
real beats after a large artifact are still found; a ventricular beat still counts; and their limits.

    python tests/test_carry_fix.py
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))

import memory_carry_eval as E  # noqa: E402
import p_wave_eval as PE  # noqa: E402

from munji_ai import config as C  # noqa: E402
from munji_ai.data import template_pairs as TP  # noqa: E402
from munji_ai.data.preprocess import bandpass  # noqa: E402
from munji_ai.rules import beat_match as BMT  # noqa: E402
from munji_ai.rules import qrs_detect as Q  # noqa: E402
from munji_ai.rules import rate_engine as R  # noqa: E402

FS = C.TARGET_FS
WIN = int(C.RULES_WINDOW_SEC * FS)
STEP = int(C.RULES_STRIDE_SEC * FS)
ABSENCE = {"pause", "asystole"}
ok = True


def check(name, cond, detail=""):
    global ok
    ok = ok and bool(cond)
    print(f"  {'PASS' if cond else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))


def switched(fn, shape=False, anchor=False):
    """fn() with the fixes set, then back as imported."""
    keep = Q.SHAPE_CHECK, Q.GAP_ANCHOR
    Q.SHAPE_CHECK, Q.GAP_ANCHOR = shape, anchor
    try:
        return fn()
    finally:
        Q.SHAPE_CHECK, Q.GAP_ANCHOR = keep


def report(x, carry=None, tpl=None):
    """The window's report, with the memory handed in (None: none)."""
    return R.analyse(x, FS, carry=carry, carry_at=None if carry is None else STEP, template=tpl)


def traced(x, carry=None, tpl=None) -> list:
    trace = []
    Q.detect_qrs(x, FS, min_amp_mv=C.QRS_MIN_AMP_MV, trace=trace, carry=carry, template=tpl)
    return [e[2] for e in trace]


def pause_record() -> np.ndarray:
    """100 s: beats of 0.6 mV at 75 bpm, each with a P wave of 0.2 mV; a real pause from 54.8 to 61.2 s in which the
    P waves go on (tests/test_p_wave_lost_why.py's)."""
    t = np.r_[np.arange(0.4, 55.0, 0.8), np.arange(61.2, 99.6, 0.8)]
    return bandpass(E.ecg_at(100.0, t, np.full(len(t), 0.6), seed=1)
                    + E.p_at(100.0, np.arange(0.4, 99.6, 0.8), 0.2), C.MODEL_BAND)


def block_from_start() -> np.ndarray:
    """300 s of complete heart block from the start: QRS of 1.0 mV at 20 bpm, P waves of 0.4 mV at 75 bpm."""
    q = np.arange(0.6, 299.4, 3.0)
    return bandpass(E.ecg_at(300.0, q, np.full(len(q), 1.0), seed=2)
                    + E.p_at(300.0, np.arange(0.5, 299.6, 0.8), 0.4), C.MODEL_BAND)


def artifact_record(at: float) -> np.ndarray:
    """100 s: beats of 0.3 mV at 70 bpm, a smooth 3 mV artifact of 150 ms at `at` s."""
    t = np.arange(0.5, 99.5, 60 / 70)
    x = E.ecg_at(100.0, t, np.full(len(t), 0.3), seed=5)
    a = int(at * FS)
    x[a:a + int(0.15 * FS)] += 3.0 * np.hanning(int(0.15 * FS))
    return bandpass(x, C.MODEL_BAND)


def main() -> int:
    print("Off by default, and nothing changes while off\n")
    check("both fixes off as imported; the P-wave check on, the memory that goes on off",
          (Q.SHAPE_CHECK, Q.GAP_ANCHOR, Q.P_WAVE_CHECK, Q.MEMORY_CARRY) == (False, False, True, False))
    xr = pause_record()
    tpl = TP.templates_from_signal(xr, FS)[0]
    rng = np.random.default_rng(11)
    same = n = 0
    for _ in range(40):
        s = int(rng.integers(0, len(xr) - WIN))
        w = xr[s:s + WIN] + rng.normal(0, rng.choice([0.0, 0.03]), WIN)
        carry = [(int(-(10 - k) * FS), float(rng.uniform(0.1, 1.0))) for k in range(8)] if rng.random() < 0.5 else None
        a = Q.detect_qrs(w, FS, min_amp_mv=C.QRS_MIN_AMP_MV, count_rejected=True, carry=carry)
        b = Q.detect_qrs(w, FS, min_amp_mv=C.QRS_MIN_AMP_MV, count_rejected=True, carry=carry, template=tpl)
        n += 1
        same += bool(np.array_equal(a[0], b[0]) and a[1] == b[1])
    check("40 windows, a memory handed in or not: the same beats with the template given and the fixes off",
          same == n, f"{same} of {n}")
    check("a template at another rate, or of another length, is refused once SHAPE_CHECK reads it",
          all(_refused(lambda t=t: switched(lambda: Q.detect_qrs(xr[:WIN], FS, template=t), shape=True))
              for t in (BMT.Template(waveform=tpl.waveform, fs=500, start=0.0, end=10.0), tpl.waveform[:-1])))

    print("\nA real pause, P waves going on in it, a small memory handed in (the way p02161 was lost)\n")
    s = int(30 * FS)
    xw = xr[s:s + WIN]
    small = [(int(-(10 - k) * FS), 0.18) for k in range(8)]
    off = report(xw, small, tpl)
    shape = switched(lambda: report(xw, small, tpl), shape=True)
    blind = switched(lambda: report(xw, small), shape=True)
    anchor = switched(lambda: report(xw, small), anchor=True)
    check("off: the memory takes the P waves for beats and the pause goes", not ABSENCE & off.kinds(),
          f"{sorted(off.kinds())}, {off.n_beats} beats")
    check("SHAPE_CHECK with the patient's template: the P waves are not like it, the pause is kept",
          ABSENCE & shape.kinds() and shape.n_beats < off.n_beats, f"{sorted(shape.kinds())}, {shape.n_beats} beats")
    check("... without a template it changes nothing", blind.n_beats == off.n_beats and blind.kinds() == off.kinds())
    both = switched(lambda: report(xw, small, tpl), shape=True, anchor=True)
    ev_s = switched(lambda: traced(xw, small, tpl), shape=True)
    ev_a = switched(lambda: traced(xw, small), anchor=True)
    check("GAP_ANCHOR's limit: search-back turns the P waves down (under half the beat before the gap), but "
          "re-learning, not anchored, takes them under the sunk memory and the pause goes",
          not ABSENCE & anchor.kinds() and "search-back: anchor" in ev_a and "accepted: relearn" in ev_a,
          f"{sorted(anchor.kinds())}")
    check("both: the pause is kept", ABSENCE & both.kinds(), f"{sorted(both.kinds())}")
    check("... and the trace says why: search-back: shape, relearn: shape",
          {"search-back: shape", "relearn: shape"} <= set(ev_s) and set(ev_s + ev_a) <= set(Q.TRACE_EVENTS))
    check("... and with the switch on, the P waves taken the normal way stay out of the memory (memory: not added, "
          "shape), never a beat like the template", "memory: not added, shape" in switched(
              lambda: traced(xr[int(56 * FS):int(56 * FS) + WIN], [], tpl), shape=True)
          and "memory: not added, shape" not in switched(lambda: traced(xr[:WIN], [], tpl), shape=True))

    print("\nA complete heart block from patch-on, no P wave learnt, a memory of the P waves' size handed in (as "
          "b187l)\n")
    hb = block_from_start()
    tpl_hb = TP.templates_from_signal(hb, FS)[0]
    w = hb[int(200 * FS):int(200 * FS) + WIN]
    pmem = [(int(-(10 - k) * FS), 0.4) for k in range(8)]
    r_off, r_a, r_b, r_ab = (switched(lambda: report(w, pmem, tpl_hb), shape=sh, anchor=an)
                             for sh, an in ((False, False), (True, False), (False, True), (True, True)))
    check("off: the P waves are counted, 75 bpm, no bradycardia", abs(r_off.bpm - 75) < 3
          and not any(R.KINDS[k][0] == "brady" for k in r_off.kinds()), f"{r_off.bpm:.1f} bpm")
    check("GAP_ANCHOR, alone or with SHAPE_CHECK: the ventricles' rate, 20 bpm, with a bradycardia finding",
          all(abs(r.bpm - 20) < 2 and any(R.KINDS[k][0] == "brady" for k in r.kinds()) for r in (r_b, r_ab)),
          f"{r_b.bpm:.1f}, {r_ab.bpm:.1f} bpm, {sorted(r_b.kinds())}")
    check("SHAPE_CHECK's limit: the template learnt at patch-on in such a block is the P waves' shape (at 75 bpm, they "
          "are most of the stretch's beats), so it lets them in", tpl_hb is not None and abs(r_a.bpm - 75) < 3,
          f"{r_a.bpm:.1f} bpm")

    print("\nA large artifact before small real beats, a sane memory handed in (where the memory that goes on helps)\n")
    for at, where in ((10.2, "at the window's start"), (25.0, "mid-window")):
        xa = artifact_record(at)
        tpl_a = TP.templates_from_signal(xa[int(40 * FS):], FS)[0]
        w = xa[int(10 * FS):int(10 * FS) + WIN]
        sane = [(int(-(10 - k) * FS), 0.33) for k in range(8)]
        n_off = report(w, sane, tpl_a).n_beats
        n_a = switched(lambda: report(w, sane, tpl_a).n_beats, shape=True)
        n_b = switched(lambda: report(w, sane).n_beats, anchor=True)
        now_off, now_a = report(w).n_beats, switched(lambda: report(w, None, tpl_a).n_beats, shape=True)
        check(f"{where}: SHAPE_CHECK finds every beat; GAP_ANCHOR at most 2 fewer (they wait for re-learning, which "
              "is not anchored)", n_a == n_off and n_off - 2 <= n_b < n_off + 1, f"{n_off}, {n_a}, {n_b}")
        if at < 11:
            check("... and with no memory handed in, the artifact first in the window: SHAPE_CHECK keeps it out of "
                  "the memory, so the beats after it are found", now_a >= n_off - 1 > now_off + 10,
                  f"{now_off} -> {now_a}")
    xb = artifact_record(70.0)
    for k in range(4):
        a = int((10.3 + 0.5 * k) * FS)
        xb[a:a + int(0.12 * FS)] += bandpass(3.0 * np.hanning(int(0.12 * FS)), C.MODEL_BAND)
    tpl_b = TP.templates_from_signal(xb[int(40 * FS):], FS)[0]
    w = xb[int(10 * FS):int(10 * FS) + WIN]
    sane = [(int(-(10 - k) * FS), 0.33) for k in range(8)]
    got = {(sh, an, c is not None): switched(lambda c=c: report(w, c, tpl_b), shape=sh, anchor=an)
           for sh in (False, True) for an in (False, True) for c in (None, sane)}
    check("a burst of 4 artifact peaks first in the window: the window's own memory locks on it (no beats after, a "
          "false asystole); SHAPE_CHECK keeps it out even with no memory handed in; with the memory handed in, "
          "every version finds the beats", ABSENCE & got[(False, False, False)].kinds()
          and not ABSENCE & got[(True, False, False)].kinds()
          and all(not ABSENCE & got[(sh, an, True)].kinds() and got[(sh, an, True)].n_beats >= 45
                  for sh in (False, True) for an in (False, True)),
          str({k: (sorted(r.kinds()), r.n_beats) for k, r in got.items()}))

    print("\nA ventricular beat still counts\n")
    t = np.arange(0.5, 119.5, 60 / 70)
    v = t[60::7] + 0.35
    xv = bandpass(E.ecg_at(120.0, t, np.ones(len(t)), seed=6) + PE.wide_at(120.0, v, np.full(len(v), 1.4)),
                  C.MODEL_BAND)
    tpl_v = TP.templates_from_signal(xv, FS)[0]
    w = xv[int(60 * FS):int(60 * FS) + WIN]
    beats = [switched(lambda: Q.detect_qrs(w, FS, min_amp_mv=C.QRS_MIN_AMP_MV, carry=[], template=tpl_v), shape=sh,
                      anchor=an) for sh, an in ((False, False), (True, False), (False, True), (True, True))]
    check("wide beats of 1.4 mV among 1.0 mV narrow ones: the same beats with each fix on as off",
          all(np.array_equal(b, beats[0]) for b in beats), f"{[len(b) for b in beats]}")

    print("\nThe rate engine hands the template on\n")
    reps = switched(lambda: [rep for _, rep in R.sliding_reports(xr, template=tpl)], shape=True)
    plain = switched(lambda: [rep for _, rep in R.sliding_reports(xr)], shape=True)
    check("sliding_reports with template: the same beats here (no memory handed on), and a report for every window",
          len(reps) == len(plain) and all(a.n_beats == b.n_beats for a, b in zip(reps, plain)))
    check("... and the switches put back as imported", (Q.SHAPE_CHECK, Q.GAP_ANCHOR) == (False, False))

    print("\n" + ("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED"))
    return 0 if ok else 1


def _refused(fn) -> bool:
    try:
        fn()
    except ValueError:
        return True
    return False


if __name__ == "__main__":
    raise SystemExit(main())
