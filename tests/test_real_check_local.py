"""The local check of a real labelled pause (experiments/real_check.py, judge_local) on built windows: a hole in the
labels where small beats go on is no pause; a real pause stays real, P waves going on in it, one beat in its
middle; with too few labels close to the gap, or where the signal could hide the patient's beat, it is UNSURE, never
real; the beats close to the gap come from the record past the window's ends; and its parts.

    python tests/test_real_check_local.py
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import memory_carry_eval as E  # noqa: E402
import real_check as RC  # noqa: E402
import size05_real_eval as S5  # noqa: E402
import test_real_check as T  # noqa: E402

from munji_ai import config as C  # noqa: E402
from munji_ai.data.preprocess import bandpass  # noqa: E402
from munji_ai.rules import beat_match as BMT  # noqa: E402

FS = C.TARGET_FS
ok = True


def check(name, cond, detail=""):
    global ok
    ok = ok and bool(cond)
    print(f"  {'PASS' if cond else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))


def small(beats, qrs, noise, seed) -> np.ndarray:
    return bandpass(E.ecg_at(T.SEC, beats, np.full(len(beats), qrs), seed=seed, noise=noise), C.MODEL_BAND)


def main() -> int:
    t = np.arange(0.5, T.SEC - 0.3, 0.8)
    hole = (t > 20.0) & (t < 27.0)
    ann = T.at(t[~hole])

    print("A hole in the labels, the small beats going on in it\n")
    x = T.window(t)
    v, why, d = RC.judge_local("absence", x, ann, T.SIZE)
    check("no pause: the patient's beat from the beats close to the gap (both sides), every beat in the hole found",
          v == RC.NOT and why == RC.NOT_REAL and d["local_from"] == "both" and len(d["beats"]) == int(hole.sum())
          and d["longest_sec"] <= RC.PAUSE_SEC, f"{v}; from {d['local_from']}, {len(d['beats'])} found")

    print("\nA real pause: no beat in it, P waves going on (ventricular standstill), as judge's test\n")
    for p_mv, p_sd in ((0.1, 0.03), (0.2, 0.03), (0.2, 0.02), (0.3, 0.015), (0.1, 0.012), (0.3, 0.012)):
        x2 = T.window(t[~hole], p_times=t, p_mv=p_mv, p_sd=p_sd, seed=2)
        v2, why2, d2 = RC.judge_local("absence", x2, ann, T.SIZE)
        old = RC.judge("absence", x2, ann, T.SIZE)
        what = f"P waves of {p_mv} mV, a Gaussian of {p_sd * 1000:.0f} ms"
        if (p_mv, p_sd) == (0.3, 0.012):
            check(f"known limit, as judge's: {what}, the R wave's own width and size, taken for beats",
                  v2 == RC.NOT and not old[0], f"{v2}; judge {old[:2]}")
            continue
        check(f"{what}: REAL, as judge; the search finds all it learnt from, and the copies added in the pause again",
              v2 == RC.REAL and old[0] and not d2["beats"] and d2["recall"] >= RC.RECALL_MIN
              and d2["pieces"] and all(p["seen"] for p in d2["pieces"]),
              f"{v2}; recall {d2['recall']:.2f}; {d2['pieces']}")

    print("\nOne beat in the middle of a 7 s pause: two pieces, each longer than 3 s\n")
    x3 = T.window(np.r_[t[~hole], 23.7], seed=3)
    v3, _, d3 = RC.judge_local("absence", x3, ann, T.SIZE)
    check("the beat found, both pieces tested; REAL", v3 == RC.REAL and len(d3["beats"]) == 1
          and len(d3["pieces"]) == 2 and abs(d3["beats"][0]["at"] - T.at([23.7])[0]) <= 3, f"{v3}; {d3['pieces']}")

    print("\nToo few labels close to the gap\n")
    few = t[t < 3.6]
    x4 = T.window(few, seed=4)
    v4, why4, d4 = RC.judge_local("absence", x4, T.at(few), T.SIZE)
    check(f"{len(few)} labelled beats, then nothing: UNSURE (judge kept it real)",
          v4 == RC.UNSURE and why4 == RC.NO_LOCAL and d4["local_from"] is None
          and RC.judge("absence", x4, T.at(few), T.SIZE)[:2] == (True, RC.NO_TEMPLATE), f"{v4}: {why4}")

    print("\nThe labels stop before the window's end, the beats go on\n")
    end = t > 33.0
    v5, why5, d5 = RC.judge_local("absence", T.window(t, seed=5), T.at(t[~end]), T.SIZE)
    check("the gap runs to the window's end (not trimmed there); the beats in it found, no pause",
          v5 == RC.NOT and d5["gap"][1] == int(T.SEC * FS) - 1 and d5["searched"][1] == d5["gap"][1]
          and len(d5["beats"]) == int(end.sum()), f"{v5}; {len(d5['beats'])} of {int(end.sum())} found")

    print("\nWhat size05's sort settles stays as it is\n")
    xb = bandpass(E.ecg_at(T.SEC, t, np.full(len(t), 0.8), seed=6), C.MODEL_BAND)
    vb = RC.judge_local("absence", xb, ann, 0.9)
    check("beats over the 0.5 mV line in the hole: not quiet, NOT with size05's sort, nothing searched",
          vb[0] == RC.NOT and vb[1] == "unlabelled" and vb[2] is None, f"{vb[:2]}")
    vr = RC.judge_local("brady", x, T.at(t), T.SIZE)
    real, why_r = S5.is_real("brady", x, T.at(t), T.SIZE)
    check("another family: size05's verdict", vr[:2] == ((RC.REAL if real else RC.NOT), why_r) and vr[2] is None,
          f"{vr[:2]}")

    print("\nThe beats close to the gap, past the window's ends: the whole record\n")
    for sec, early in ((160.0, T.QRS_MV), (138.3, 0.9)):
        sig, labels = T.noisy_record(sec, early)
        s = int(98 * FS)
        xr, ann_r = sig[s:int(138 * FS)], labels[(labels >= s) & (labels < int(138 * FS))] - s
        rec = RC.record_of(sig, labels, s)
        old = RC.judge("absence", xr, ann_r, T.SIZE, rec)
        alone = RC.judge_local("absence", xr, ann_r, T.SIZE)
        v6, why6, d6 = RC.judge_local("absence", xr, ann_r, T.SIZE, rec)
        if early == T.QRS_MV:
            check("the window alone: no clean beat close to the gap, UNSURE; with the record, the beats after the "
                  "window give it, and the beats in the hole are found: no pause",
                  alone[0] == RC.UNSURE and v6 == RC.NOT and d6["local_from"] == "after" and len(d6["beats"]) == 9,
                  f"alone {alone[:2]}; with the record {v6}, from {d6['local_from']}, {len(d6['beats'])} found")
        else:
            check("judge's known limit (the nearest clean stretch three times the size of the beats in the hole: the "
                  "pause called real): no clean beat close to the gap, UNSURE, never real",
                  old[0] and v6 == RC.UNSURE and why6 == RC.NO_LOCAL, f"judge {old[:2]}; judge_local {v6}: {why6}")

    print("\nNoise on the side before the gap: the beat from the side after\n")
    t2 = np.arange(0.5, T.SEC - 0.3, 0.8)
    hole2 = (t2 > 14.0) & (t2 < 22.0)
    for case, keep in (("hole", np.ones(len(t2), bool)), ("pause", ~hole2)):
        x7 = E.ecg_at(T.SEC, t2[keep], np.full(int(keep.sum()), T.QRS_MV), seed=5)
        x7[:int(12 * FS)] += np.random.default_rng(5).normal(0, 0.3, int(12 * FS))
        v7, _, d7 = RC.judge_local("absence", bandpass(x7, C.MODEL_BAND), T.at(t2[~hole2]), T.SIZE)
        want = RC.NOT if case == "hole" else RC.REAL
        check(f"{case}: {want}, the beat from the side after", v7 == want and d7["local_from"] == "after",
              f"{v7}, from {d7['local_from']}")

    print("\nSmall beats in noise: the search misses some of them\n")
    for seed in (1, 11, 12, 13):
        x8 = small(t, 0.15, 0.03, seed=seed)
        v8, why8, d8 = RC.judge_local("absence", x8, ann, T.SIZE)
        old = RC.judge("absence", x8, ann, T.SIZE)
        check(f"a hole, 0.15 mV beats in noise of 0.03 mV (seed {seed}): never REAL", v8 != RC.REAL,
              f"{v8}; {len(d8['beats'])} found; judge {old[:2]}")
        x8 = small(t[~hole], 0.15, 0.03, seed=seed)
        v8, why8, d8 = RC.judge_local("absence", x8, ann, T.SIZE)
        check(f"... a real pause there: UNSURE, the search finding under {RC.RECALL_MIN} of the beats it learnt from",
              v8 == RC.UNSURE and why8 == RC.HIDDEN and d8["recall"] is not None and d8["recall"] < RC.RECALL_MIN,
              f"{v8}; recall {d8['recall']}")

    print("\nNoise inside a real pause\n")
    for sd, want in ((0.02, RC.REAL), (0.06, RC.UNSURE)):
        x9 = E.ecg_at(T.SEC, t[~hole], np.full(int((~hole).sum()), T.QRS_MV), seed=6)
        a, b = int(20.4 * FS), int(26.8 * FS)
        x9[a:b] += np.random.default_rng(6).normal(0, sd, b - a)
        v9, _, d9 = RC.judge_local("absence", bandpass(x9, C.MODEL_BAND), ann, T.SIZE)
        p = d9["pieces"][0]
        check(f"noise of {sd} mV in it: {want} (copies of the beat added there found again: {p['found']} of "
              f"{p['added']})", v9 == want and p["seen"] == (want == RC.REAL) and d9["recall"] >= RC.RECALL_MIN,
              f"{v9}; {p}")

    print("\nThe parts\n")
    b, a = RC.local_beats(ann, int(T.at([19.7])[0]), int(T.at([27.7])[0]), True, True)
    w = int(RC.LOCAL_SEC * FS)
    check("local_beats: within LOCAL_SEC either side, the gap's own edges with them; a side at the window's edge empty",
          b.min() >= T.at([19.7])[0] - w and b.max() == T.at([19.7])[0] and a.min() == T.at([27.7])[0]
          and a.max() <= T.at([27.7])[0] + w and RC.local_beats(ann, 0, int(T.at([0.5])[0]), False, True)[0].size == 0)
    loc = RC.local_templates(x, ann, int(T.at([19.7])[0]), int(T.at([27.7])[0]), True, True)
    pre, L, _ = BMT.sizes(FS)
    wh = loc["whole"]
    check("whole_of: from the shape window's start to 0.45 s after R, its ends at zero",
          len(wh) == pre + RC.WHOLE_AFTER + 1 and abs(wh[0]) < 1e-12 and abs(wh[-1]) < 1e-12
          and np.argmax(wh) in range(pre - 3, pre + 4), f"{len(wh)} samples, peak at {int(np.argmax(wh))}")
    check("local_templates: the interval of the labels close to the gap (0.8 s), never across it",
          abs(loc["step"] / FS - 0.8) < 0.01 and loc["side"] == "both", f"{loc['step'] / FS} s, {loc['side']}")
    check("recall: every labelled beat it learnt from found on a clean window", RC.recall(x, loc) == 1.0)
    g0, g1 = int(T.at([19.7])[0]), int(T.at([27.7])[0])
    x0 = T.window(t[~hole], seed=7)
    ws = RC.would_see(x0, loc, g0, g1, True, True)
    check("would_see from the beat before: a copy every interval where the search looks, all found",
          ws["added"] == 9 and ws["found"] == 9 and ws["seen"], f"{ws}")
    late = t[t > 8.0]
    xe, ann_e = T.window(late, seed=8), T.at(late)
    loc_e = RC.local_templates(xe, ann_e, 0, int(ann_e[0]), False, True)
    wb = RC.would_see(xe, loc_e, 0, int(ann_e[0]), False, True)
    check("... a pause from the window's start: the beat from the side after, copies back from the beat after it",
          loc_e["side"] == "after" and wb["added"] == 10 and wb["found"] == 10 and wb["seen"], f"{wb}")

    print("\n" + ("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
