"""The judge of a real labelled pause (experiments/real_check.py) on built windows: a hole in the labels where small
beats go on is no pause; a real pause stays real with P waves in it, with one beat in its middle, with too few
labels to learn the patient's beat from, and at the window's end.

    python tests/test_real_check.py
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))

import memory_carry_eval as E  # noqa: E402
import real_check as RC  # noqa: E402
import size05_real_eval as S5  # noqa: E402

from munji_ai import config as C  # noqa: E402
from munji_ai.data.preprocess import bandpass  # noqa: E402
from munji_ai.rules import beat_match as BMT  # noqa: E402

FS = C.TARGET_FS
SEC = C.RULES_WINDOW_SEC
QRS_MV = 0.3                    # a small patient: the beats under the 0.5 mV quiet line
SIZE = 0.35                     # the patient-on QRS size the size05 check is given
ok = True


def check(name, cond, detail=""):
    global ok
    ok = ok and bool(cond)
    print(f"  {'PASS' if cond else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))


def window(beats, p_times=(), p_mv=0.0, p_sd=0.03, seed=1) -> np.ndarray:
    """40 s on the model path: ecg_at's beat (R, S, T) of QRS_MV at the times; P waves of p_mv, a Gaussian of p_sd s
    (a P wave of about 100 ms), 160 ms before the given times."""
    x = E.ecg_at(SEC, beats, np.full(len(beats), QRS_MV), seed=seed)
    k = np.arange(len(x))
    for t in p_times:
        x = x + p_mv * np.exp(-0.5 * ((k - (t - 0.16) * FS) / (p_sd * FS)) ** 2)
    return bandpass(x, C.MODEL_BAND)


def at(times) -> np.ndarray:
    return np.round(np.asarray(times) * FS).astype(np.int64)


def noisy_record(sec: float, early_mv: float, seed: int = 8) -> tuple:
    """A record of beats every 0.8 s, early_mv before 100 s and QRS_MV after, with heavy noise from 100 to 128 s
    (the labelled beats there unreadable for a template) and a hole in the labels from 130 to 137 s where the beats
    go on, clean: (signal, labels)."""
    t = np.arange(0.5, sec - 0.3, 0.8)
    x = E.ecg_at(sec, t, np.where(t < 100.0, early_mv, QRS_MV), seed=seed)
    a, b = int(100 * FS), int(128 * FS)
    x[a:b] += np.random.default_rng(seed).normal(0, 0.3, b - a)
    hole = (t > 130.0) & (t < 137.0)
    return bandpass(x, C.MODEL_BAND), at(t[~hole])


def main() -> int:
    t = np.arange(0.5, SEC - 0.3, 0.8)
    hole = (t > 20.0) & (t < 27.0)

    print("A hole in the labels, the small beats going on in it\n")
    x = window(t)
    ann = at(t[~hole])
    old = S5.is_real("absence", x, ann, SIZE)
    real, why, d = RC.judge("absence", x, ann, SIZE)
    near = all(np.min(np.abs(at(t[hole]) - e["at"])) <= 3 for e in d["beats"])
    check("size05 calls it a real pause (the beats are under its 0.5 mV line); the judge finds the patient's own "
          "beats in it, every one, and calls it no pause", old[0] and not real and why == RC.NOT_REAL
          and len(d["beats"]) == int(hole.sum()) and near and d["longest_sec"] <= RC.PAUSE_SEC,
          f"size05 {old}; {len(d['beats'])} of {int(hole.sum())} found, longest {d['longest_sec']:.2f} s")
    check("... each alike: shape and wide span at a correlation of 0.90 or more, size half to twice",
          all(e["shape"] >= BMT.ALIKE_C and e["wide"] >= BMT.ALIKE_C and 0.5 <= e["size"] <= 2.0
              for e in d["beats"]),
          f"{[(round(e['shape'], 3), round(e['wide'], 3), round(e['size'], 2)) for e in d['beats']]}")
    check("is_real gives judge's verdict", RC.is_real("absence", x, ann, SIZE) == (real, why))

    print("\nA real pause: no beat in it, P waves going on (ventricular standstill)\n")
    pre, L, _ = BMT.sizes(FS)
    shape_alone = False
    for p_mv, p_sd in ((0.1, 0.03), (0.2, 0.03), (0.2, 0.02), (0.3, 0.015), (0.1, 0.012), (0.3, 0.012)):
        x2 = window(t[~hole], p_times=t, p_mv=p_mv, p_sd=p_sd, seed=2)
        real2, why2, d2 = RC.judge("absence", x2, at(t[~hole]), SIZE)
        w = np.stack([x2[p - pre:p - pre + L] for p in at(t[hole] - 0.16)])
        tpl = np.asarray(d2["template"], float)
        r_p, s_p = BMT.best_corr(w, tpl), np.ptp(w, axis=1) / np.ptp(tpl)
        passes = bool(np.any(BMT.alike(r_p, s_p)))
        what = (f"P waves of {p_mv} mV ({p_mv / QRS_MV:.1f} of the QRS), a Gaussian of {p_sd * 1000:.0f} ms")
        seen = (f"{why2}; against the patient's beat: shape {r_p.min():.2f} to {r_p.max():.2f}, size "
                f"{s_p.min():.2f} to {s_p.max():.2f}")
        if (p_mv, p_sd) == (0.3, 0.012):
            check(f"known limit: {what}, the R wave's own width and size, are taken for beats (the check cannot "
                  "tell them from the patient's QRS)", not real2 and why2 == RC.NOT_REAL and passes, seen)
            continue
        shape_alone = shape_alone or passes
        check(f"{what}: the pause stays real, no beat found" + (" (they pass the shape alone; the wide span, no T "
                                                                "wave after them, turns them down)" if passes else ""),
              real2 and why2 == "quiet" and not d2["beats"] and d2["longest_sec"] > RC.PAUSE_SEC, seen)
    check("... P waves that pass the shape alone are there: the wide span is what keeps those pauses", shape_alone)

    print("\nOne beat in the middle of a 7 s pause: two pieces, each longer than 3 s\n")
    mid = 23.7
    x3 = window(np.r_[t[~hole], mid], seed=3)
    real3, why3, d3 = RC.judge("absence", x3, at(t[~hole]), SIZE)
    check("it is found, and the pause stays real", real3 and why3 == "quiet" and len(d3["beats"]) == 1
          and abs(d3["beats"][0]["at"] - at([mid])[0]) <= 3 and d3["longest_sec"] > RC.PAUSE_SEC,
          f"{why3}; found {[(round(e['at'] / FS, 2), round(e['shape'], 3)) for e in d3['beats']]}, longest "
          f"{d3['longest_sec']:.2f} s")

    print("\nToo few labels to learn the patient's beat from\n")
    few = t[t < 3.6]
    x4 = window(few, seed=4)
    real4, why4, d4 = RC.judge("absence", x4, at(few), SIZE)
    check(f"{len(few)} labelled beats, then nothing: no template, the verdict kept",
          real4 and why4 == RC.NO_TEMPLATE and d4["template"] is None and not d4["beats"], f"{why4}")

    print("\nThe labels stop before the window's end, the beats go on\n")
    end = t > 33.0
    x5 = window(t, seed=5)
    real5, why5, d5 = RC.judge("absence", x5, at(t[~end]), SIZE)
    check("the gap runs to the window's end (not trimmed there); the beats in it found, no pause",
          not real5 and why5 == RC.NOT_REAL and d5["gap"][1] == len(x5) - 1 and d5["searched"][1] == len(x5) - 1
          and len(d5["beats"]) == int(end.sum()), f"{why5}; {len(d5['beats'])} of {int(end.sum())} found")

    print("\nWhat size05 already settles is left as it is\n")
    big = E.ecg_at(SEC, t, np.full(len(t), 0.8), seed=6)
    xb = bandpass(big, C.MODEL_BAND)
    rb = RC.judge("absence", xb, at(t[~hole]), 0.9)
    check("beats over the 0.5 mV line in the hole: size05 already says no, nothing searched",
          rb[:2] == S5.is_real("absence", xb, at(t[~hole]), 0.9) and not rb[0] and rb[2] is None, f"{rb[:2]}")
    rr = RC.judge("brady", x, at(t), SIZE)
    check("another family: size05's verdict, nothing searched", rr[:2] == S5.is_real("brady", x, at(t), SIZE)
          and rr[2] is None, f"{rr[:2]}")

    print("\nThe window's labels in noise: the patient's beat from the record's nearest clean stretch\n")
    st = [(0.0, 10.0, "a"), (20.0, 30.0, "b"), (50.0, 60.0, "c"), (30.0, 40.0, "d")]
    check("the nearest stretch that does not overlap the gap, the earlier of two as near",
          RC.nearest(st, 32.0, 45.0)[2] == "b" and RC.nearest(st, 40.0, 45.0)[2] == "d"
          and RC.nearest(st, 41.0, 49.0)[2] == "d" and RC.nearest([(0.0, 10.0, "a")], 5.0, 8.0) is None)
    for sec, early, near_from in ((160.0, QRS_MV, 140.0), (138.3, 0.9, 90.0)):
        sig, labels = noisy_record(sec, early)
        s = int(98 * FS)
        xr, ann_r = sig[s:int(138 * FS)], labels[(labels >= s) & (labels < int(138 * FS))] - s
        alone = RC.judge("absence", xr, ann_r, SIZE)
        rec = RC.record_of(sig, labels, s)
        real6, why6, d6 = RC.judge("absence", xr, ann_r, SIZE, rec)
        if early == QRS_MV:
            check("the window alone (its labelled beats in noise) has no template; with the record, the stretch "
                  "nearest the gap (after it, 140 to 150 s) gives one, and the beats in the hole are found: no pause",
                  alone[1] == RC.NO_TEMPLATE and not real6 and why6 == RC.NOT_REAL
                  and tuple(d6["template_from"]) == (near_from, near_from + 10.0) and len(d6["beats"]) == 9,
                  f"alone {alone[1]}; with the record {why6}, beat from {d6['template_from']}, "
                  f"{len(d6['beats'])} found")
        else:
            check("the nearest clean stretch (90 to 100 s) holds beats three times the size of the ones in the "
                  "hole: they fail the size check, the pause stays real",
                  alone[1] == RC.NO_TEMPLATE and real6 and why6 == "quiet" and not d6["beats"]
                  and tuple(d6["template_from"]) == (near_from, near_from + 10.0),
                  f"with the record {why6}, beat from {d6['template_from']}, {len(d6['beats'])} found")

    print("\n" + ("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
