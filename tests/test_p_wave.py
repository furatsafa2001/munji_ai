"""The patient's own P wave (rules/p_wave.py) and the P-wave check (qrs_detect.P_WAVE_CHECK, on since
experiments/p_wave_eval.py's step 1 passed, 6 Dec 2026): learnt from a normal rhythm at patch-on; on, a P wave is not
counted as a beat, so a heart block reads at the ventricles' rate; off, or with no P wave learnt, nothing changes.

    python tests/test_p_wave.py
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import memory_carry_eval as E  # noqa: E402
import p_wave_eval as PE  # noqa: E402
import test_rules as TR  # noqa: E402

from munji_ai import config as C  # noqa: E402
from munji_ai.data.preprocess import bandpass  # noqa: E402
from munji_ai.rules import beat_match as BMT  # noqa: E402
from munji_ai.rules import p_wave as PW  # noqa: E402
from munji_ai.rules import qrs_detect as Q  # noqa: E402
from munji_ai.rules import rate_engine as R  # noqa: E402

FS = C.TARGET_FS
WIN = C.RULES_WINDOW_SEC
ok = True


def check(name, cond, detail=""):
    global ok
    ok = ok and bool(cond)
    print(f"  {'PASS' if cond else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))


def switched(fn, p=False, carry=False):
    """fn() with the switches set as given; both put back."""
    keep = Q.P_WAVE_CHECK, Q.MEMORY_CARRY
    try:
        Q.P_WAVE_CHECK, Q.MEMORY_CARRY = p, carry
        return fn()
    finally:
        Q.P_WAVE_CHECK, Q.MEMORY_CARRY = keep


def detect(x, **kw):
    return Q.detect_qrs(x, FS, min_amp_mv=C.QRS_MIN_AMP_MV, **kw)


def in_block(x, pw, p=False, carry=False) -> tuple:
    """(the median rate of the windows wholly in the block, a window with no rate counting as the furthest off; their
    findings), streamed at the app's stride."""
    reps = switched(lambda: [rep for t, rep in R.sliding_reports(x, p_wave=pw) if t - WIN >= PE.SINUS_SEC], p, carry)
    return PE.block_rate([rep.bpm for rep in reps]), set().union(*(rep.kinds() for rep in reps))


def apart(times, others, before: float, after: float) -> list:
    """The times with none of others within before seconds ahead of them or after seconds behind."""
    o = np.asarray(others, float)
    return [t for t in times if not np.any((o > t - before) & (o < t + after))]


def main() -> int:
    print("The switch\n")
    check("on: experiments/p_wave_eval.py's step 1 passed (6 Dec 2026); the memory that goes on stays off (its "
          "step 2 failed)", Q.P_WAVE_CHECK is True and Q.MEMORY_CARRY is False)
    check("the search area is Philips' (200 ms, ending 120 ms before R), the P wave 120 ms, at least 1/32 of the R",
          np.isclose(PW.SEARCH_FROM_SEC - PW.SEARCH_TO_SEC, 0.20) and PW.SEARCH_TO_SEC == 0.12
          and np.isclose(2 * PW.P_HALF_SEC, 0.12) and PW.MIN_SHARE_OF_R == 1 / 32)

    print("\nThe P wave, learnt at patch-on\n")
    x = PE.sinus(0.15, sec=60.0)
    pw = PW.from_signal(x, FS)
    check("sinus rhythm with P waves of 0.15 mV: learnt, its peak 160 ms before R as built, its sizes as stored",
          pw is not None and abs(pw.before_r_sec - 0.16) <= 3.0 / FS and pw.p.size == PW.p_len(FS)
          and pw.qrs.size == BMT.sizes(FS)[1], "none" if pw is None else f"{1000 * pw.before_r_sec:.0f} ms")
    t = np.arange(0.5, 59.5, 60.0 / 70.0)
    faint = bandpass(E.ecg_at(60.0, t, np.ones(len(t)), seed=2, noise=0.001) + E.p_at(60.0, t, 0.02), C.MODEL_BAND)
    keep = PW.MIN_SHARE_OF_R
    try:
        PW.MIN_SHARE_OF_R = 0.0
        without_rule = PW.from_signal(faint, FS)
    finally:
        PW.MIN_SHARE_OF_R = keep
    check("P waves of 0.02 mV beside a QRS of 1 mV: none, and it is the 1/32 rule that turns them down",
          PW.from_signal(faint, FS) is None and without_rule is not None)
    check("no P waves (sinus beats without them; irregular beats, as atrial fibrillation): none",
          PW.from_signal(PE.sinus(0.0, sec=60.0), FS) is None and PW.from_signal(PE.irregular(sec=60.0), FS) is None)
    check("too few beats, or no beat template: none", PW.from_signal(PE.sinus(0.15, sec=4.0), FS) is None
          and PW.learn(x, FS, np.array([], np.int64), None) is None)
    d = json.loads(json.dumps(pw.to_dict()))
    back = PW.PWave.from_dict(d)
    check("kept on the phone as JSON and read back the same", np.array_equal(back.p, pw.p)
          and np.array_equal(back.qrs, pw.qrs) and (back.fs, back.before_r_sec, back.start, back.end)
          == (pw.fs, pw.before_r_sec, pw.start, pw.end))
    refused = 0
    for bad in ({**d, "version": PW.P_VERSION + 1}, {**d, "p": d["p"][:-1]}, {**d, "fs": 2 * FS},
                {**d, "qrs": [float("nan")] * len(d["qrs"])}):
        try:
            PW.PWave.from_dict(bad)
        except ValueError:
            refused += 1
    check("another version, lengths that do not fit its rate, or values that are not numbers: refused", refused == 4)

    print("\nThe check\n")
    x, beats = PE.heart_block(0.5)
    pw = PW.from_signal(x, FS)
    sinus_r = beats[beats < PE.SINUS_SEC]
    escape = beats[beats > PE.SINUS_SEC]
    p_peaks = np.arange(PE.SINUS_SEC + 0.37, 240.0 - 0.4, 60.0 / PE.P_RATE_BPM) - 0.16
    free_p = apart(p_peaks, escape, 0.45, 0.3)
    free_q = apart(escape, p_peaks, 0.2, 0.2)
    check("complete heart block, P waves of 0.5 mV: the P wave learnt in the 60 s of sinus rhythm before it",
          pw is not None and pw.start < PE.SINUS_SEC)
    check("every P wave of the block clear of the QRS is the patient's P wave", len(free_p) >= 20
          and all(PW.is_p(x, int(round(s * FS)), pw, FS) for s in free_p), f"{len(free_p)} P waves")
    check("no escape QRS clear of the P waves is, nor any beat of the sinus rhythm", len(free_q) >= 20
          and not any(PW.is_p(x, int(round(s * FS)), pw, FS) for s in list(free_q) + list(sinus_r)),
          f"{len(free_q)} escape beats")
    xw, bw = PE.heart_block(0.15, escape="wide", escape_mv=0.8)
    pww = PW.from_signal(xw, FS)
    wide = apart(bw[bw > PE.SINUS_SEC], p_peaks, 0.2, 0.2)
    check("wide escape beats of 0.8 mV (P waves of 0.15 mV): not P waves",
          pww is not None and not any(PW.is_p(xw, int(round(s * FS)), pww, FS) for s in wide))
    xk, bk = PE.heart_block(0.5, escape="wide", escape_mv=0.4)
    pwk = PW.from_signal(xk, FS)
    small_wide = apart(bk[bk > PE.SINUS_SEC], p_peaks, 0.2, 0.2)
    check("the known limit (rules/p_wave.py): wide escape beats of 0.4 mV, as smooth, under P waves of 0.5 mV, are "
          "taken for P waves", pwk is not None and all(PW.is_p(xk, int(round(s * FS)), pwk, FS) for s in small_wide))
    try:
        PW.is_p(x, int(70 * FS), PW.PWave(pw.p, pw.qrs, 2 * FS, pw.before_r_sec, pw.start, pw.end), FS)
        other_rate = False
    except ValueError:
        other_rate = True
    check("no P wave, or a wave too near the signal's ends to compare: not one; a P wave of another rate: refused",
          not PW.is_p(x, int(round(free_p[0] * FS)), None, FS) and not PW.is_p(x, 2, pw, FS)
          and not PW.is_p(x, len(x) - 2, pw, FS) and other_rate)

    print("\nThe detector\n")
    for name, args, kw, rate in (("QRS 1.0 mV at 30 bpm, P waves 0.6 mV", (0.6,), {}, 30.0),
                                 ("QRS 1.0 mV at 21 bpm, P waves 0.5 mV", (0.5,), {"escape_bpm": 21.0}, 21.0),
                                 ("wide escape beats 0.4 mV at 30 bpm, P waves 0.15 mV", (0.15,),
                                  {"escape": "wide", "escape_mv": 0.4}, 30.0)):
        xb, _ = PE.heart_block(*args, **kw)
        pb = PW.from_signal(xb, FS)
        off, on, both = (in_block(xb, pb, *s)[0] for s in ((False, False), (True, False), (True, True)))
        check(f"complete heart block, {name}: off, the P waves counted; on, the ventricles' rate; with the memory "
              "carried too, the same", off > 60.0 and PE.within(on, rate) and PE.within(both, rate),
              f"{off:.1f} / {on:.1f} / {both:.1f} bpm")
    rate, kinds = in_block(xk, pwk, True)
    check("the known limit, on: no rate in the block, and no alert from it (its windows unreadable)",
          not np.isfinite(rate) and not kinds, f"{rate} {sorted(kinds)}")
    same = True
    for p in (0.3, 0.5):
        xs = PE.sinus(p, sec=120.0)
        ps = PW.from_signal(xs, FS)
        for s in (0, int(40 * FS), int(80 * FS)):
            w = xs[s:s + int(WIN * FS)]
            same = same and ps is not None and np.array_equal(switched(lambda: detect(w, p_wave=ps), p=True),
                                                              detect(w))
    check("on, sinus rhythm with P waves of 0.3 and 0.5 mV: the same beats as off", same)
    x6, _ = PE.heart_block(0.6)
    p6 = PW.from_signal(x6, FS)
    w = x6[int(110 * FS):int(150 * FS)]              # a window the P waves lead: off, they are counted
    strips = [TR.ecg(bpm=72), TR.ecg(bpm=40), TR.ecg(bpm=150), TR.ecg(bpm=60, p_mv=0.15), TR.quiet(), w]
    check("on with no P wave learnt, or off with one: the same beats as before, on every strip",
          all(np.array_equal(switched(lambda: detect(s, p_wave=None), p=True), detect(s))
              and np.array_equal(switched(lambda: detect(s, p_wave=p6)), detect(s)) for s in strips))
    trace = []
    with_trace = switched(lambda: detect(w, p_wave=p6, trace=trace), p=True)
    events = [e[2] for e in trace]
    off = switched(lambda: R.analyse(w, FS, p_wave=p6).bpm)
    check("P waves of 0.6 mV leading a window of the block: off, counted; on, the trace names those turned down, "
          "changes no beat, its events are named", off > 60.0 and any(e.endswith("P wave") for e in events)
          and set(events) <= set(Q.TRACE_EVENTS)
          and np.array_equal(with_trace, switched(lambda: detect(w, p_wave=p6), p=True)),
          f"{dict((e, events.count(e)) for e in set(events) if 'P wave' in e)}")

    print("\nThe rate engine\n")
    seen = []

    def old_style(x, fs, ref_amp_mv=None):
        seen.append(ref_amp_mv)
        return np.zeros(0, np.int64), 0

    def new_style(x, fs, ref_amp_mv=None, **kw):
        seen.append(kw.get("p_wave"))
        return np.zeros(0, np.int64), 0

    keep = R.detect_beats
    try:
        R.detect_beats = old_style
        R.analyse(TR.ecg())
        list(R.sliding_reports(TR.ecg(seconds=60)))
        works = len(seen) > 1
        seen.clear()
        R.detect_beats = new_style
        R.analyse(TR.ecg(), p_wave=pw)
        list(R.sliding_reports(TR.ecg(seconds=60), p_wave=pw))
    except TypeError:
        works = False
    finally:
        R.detect_beats = keep
    check("with no P wave, analyse calls the detector as before (the experiments' stand-ins still fit)", works)
    check("with one, analyse and sliding_reports hand it to the detector in every window",
          len(seen) > 1 and all(s is pw for s in seen))

    print("\n" + ("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
