"""The template guard (beat_match.TemplateGuard, qrs_detect.TEMPLATE_GUARD, rate_engine.sliding_reports), on built
signals. A template the patient's beats fit stays; one they do not fit goes stale once more than 30 of the last 100
usable beats are not alike it, and stands again after 70 alike; only steady beats between 40 and 100 bpm are checked,
each once, on the shape check's own line. With the switch on, a window gets the template and the memory handed on only
while the template stands (never with no template): the real pause the shape check lost with a template the beats do
not fit is kept, as the app today keeps it, and where the beats fit nothing changes.

    python tests/test_template_guard.py
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))

import memory_carry_eval as E  # noqa: E402

from munji_ai import config as C  # noqa: E402
from munji_ai.data.preprocess import bandpass  # noqa: E402
from munji_ai.rules import beat_match as BMT  # noqa: E402
from munji_ai.rules import p_wave as PW  # noqa: E402
from munji_ai.rules import qrs_detect as Q  # noqa: E402
from munji_ai.rules import rate_engine as R  # noqa: E402

FS = C.TARGET_FS
WIN, STEP = int(C.RULES_WINDOW_SEC * FS), int(C.RULES_STRIDE_SEC * FS)
SWITCHES = ("P_WAVE_CHECK", "MEMORY_CARRY", "SHAPE_CHECK", "GAP_ANCHOR", "TEMPLATE_GUARD")
DEFAULTS = tuple(getattr(Q, s) for s in SWITCHES)
CARRY_A = {"memory_carry": True, "shape_check": True}       # carry_fix_eval's carry_a
ABSENCE = {"pause", "asystole"}
ANALYSE = R.analyse
ok = True


def check(name, cond, detail=""):
    global ok
    ok = ok and bool(cond)
    print(f"  {'PASS' if cond else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))


def median_shape(x: np.ndarray, at: np.ndarray) -> np.ndarray:
    """The median of the beat windows (beat_match.sizes) at the given samples: a template of what is there."""
    pre, n, _ = BMT.sizes(FS)
    at = at[(at - pre >= 0) & (at - pre + n <= len(x))]
    return np.median(x[(at - pre)[:, None] + np.arange(n)[None, :]], axis=0)


def turned_record(sec: float = 240.0, turn: float = 120.0, rr: float = 0.8) -> tuple:
    """0.6 mV beats every rr s from 0.4 s, upside down before `turn` s and upright after (as when the lead is turned);
    (signal on the model path, beat samples, the template of the upright beats)."""
    t = np.arange(0.4, sec - 0.4, rr)
    x = bandpass(E.ecg_at(sec, t, np.where(t < turn, -0.6, 0.6), seed=2), C.MODEL_BAND)
    b = np.round(t * FS).astype(np.int64)
    return x, b, median_shape(x, b[t >= turn])


RR = 0.625                                       # 96 bpm: at 0.3 s past the app's 2.5 s grid, no beat near an edge
GAP = (147.175, 154.675)                         # the real pause: 0.3 + 0.625 x 235 to x 247, 7.5 s


def pause_record(sec: float = 200.0) -> tuple:
    """tests/test_carry_fix_lost_why.py's record, 200 s with the pause at 147 s: 0.6 mV beats at 96 bpm, each with a
    P wave of 0.2 mV 160 ms before it, which go on alone in the pause (a heart block's pause); (signal on the model
    path, beat samples, P-wave samples)."""
    grid = np.arange(0.3, sec - 0.4, RR)
    t = grid[(grid <= GAP[0] + 1e-6) | (grid >= GAP[1] - 1e-6)]
    x = E.ecg_at(sec, t, np.full(len(t), 0.6), seed=1) + E.p_at(sec, grid, 0.2)
    return (bandpass(x, C.MODEL_BAND), np.round(t * FS).astype(np.int64),
            np.round((grid - 0.16) * FS).astype(np.int64))


def setting(**on) -> None:
    """The switches named on (lower case), the rest as imported."""
    for s, d in zip(SWITCHES, DEFAULTS):
        setattr(Q, s, on.get(s.lower(), d))


def restore() -> None:
    for s, d in zip(SWITCHES, DEFAULTS):
        setattr(Q, s, d)


def windows(x: np.ndarray, tpl, **switches) -> tuple:
    """rate_engine.sliding_reports with the switches set, put back after: ([(t_end, report)], and for each window
    what analyse was given: (the template or not, the memory handed on: None, or how many beats it held))."""
    given = []

    def spy(*a, **k):
        given.append((k.get("template") is not None, None if k.get("carry") is None else len(k["carry"])))
        return ANALYSE(*a, **k)

    try:
        setting(**switches)
        R.analyse = spy
        out = list(R.sliding_reports(x, FS, template=tpl))
    finally:
        R.analyse = ANALYSE
        restore()
    return out, given


def old_windows(x: np.ndarray, tpl, **switches) -> list:
    """sliding_reports as it was before the guard (6 Dec 2026), to compare with."""
    try:
        setting(**switches)
        carry, out = ([] if Q.MEMORY_CARRY else None), []
        for s in range(0, len(x) - WIN + 1, STEP):
            rep = R.analyse(x[s:s + WIN], FS, None, carry=carry, carry_at=STEP, p_wave=None, template=tpl)
            carry = rep.carry
            out.append(((s + WIN) / FS, rep))
    finally:
        restore()
    return out


def found(reps: list) -> list:
    """What each window found: (t_end, kinds, bpm, the longest gap)."""
    return [(t, sorted(r.kinds()), round(float(r.bpm), 6) if np.isfinite(r.bpm) else None, r.gap_at)
            for t, r in reps]


def absent(reps: list) -> list:
    """The windows that found a pause or an asystole, by their end."""
    return [t for t, r in reps if ABSENCE & r.kinds()]


def main() -> int:
    pre, _, lag = BMT.sizes(FS)
    print("The switch as imported\n")
    check("off, the other switches as the app has them (the P-wave check on, the rest off)",
          DEFAULTS == (True, False, False, False, False))

    print("\nThe guard, beat by beat\n")
    xt, bt, tpl_t = turned_record()
    n_turn = int(np.sum(bt < 120 * FS))
    g = BMT.TemplateGuard(tpl_t, FS)
    stale = []
    for r in bt:
        g.feed(xt, [r], 0, 0, len(xt))
        stale.append(g.stale)
    first = stale.index(True)
    back = first + stale[first:].index(False)
    check("150 upside-down beats against the template of the upright ones: stale at the 31st check, the 33rd beat (the "
          "first two have no steady interval before them), as more than 30 are not alike",
          n_turn == 150 and first == 32, f"stale from beat {first}")
    check("... then upright beats: stale up to the 70th alike check, when the last 100 first hold 30 not alike; it "
          "stands to the end", back == n_turn + 69 and all(stale[first:back]) and not any(stale[back:]),
          f"stands again at beat {back}")
    up = bt[bt >= 120 * FS]
    g2 = BMT.TemplateGuard(BMT.Template(tpl_t, FS, 120.0, 130.0))
    n2 = g2.feed(xt, up, 0, 0, len(xt))
    check("the upright beats alone, the template given as a beat_match.Template: all but the first two checked, every "
          "one alike, never stale, the last 100 kept", n2 == len(up) - 2 and g2.bad == 0 and not g2.stale
          and len(g2.monitor) == BMT.UPD_MONITOR_N, f"{n2} checked")
    refused = []
    for bad in ((tpl_t[:-1], FS), (BMT.Template(tpl_t, FS, 0.0, 10.0), 360)):
        try:
            BMT.TemplateGuard(*bad)
            refused.append(False)
        except ValueError:
            refused.append(True)
    check("a template whose length does not fit the rate, or learnt at another rate than the signal's: refused",
          all(refused), f"{refused}")

    xp, bp, p_all = pause_record()
    tpl_p = median_shape(xp, p_all[p_all < int(50 * FS)])   # learnt on the wrong wave: the beats do not fit it
    tpl_q = median_shape(xp, bp[bp < int(50 * FS)])          # the beats' own shape
    k = int(np.sum(bp < GAP[0] * FS))
    same, corr = [], {}
    for name, tp, alike in (("P", tpl_p, False), ("QRS", tpl_q, True)):
        gg = BMT.TemplateGuard(tp, FS)
        gg.feed(xp, bp[:k], 0, 0, len(xp))
        c = [PW.fit(xp, int(r), tp, pre, lag)[0] for r in bp[2:k]]
        want = [v >= BMT.ALIKE_C for v in c]
        same.append(list(gg.monitor) == want[-BMT.UPD_MONITOR_N:] and set(want) == {alike})
        corr[name] = round(float(np.median(c)), 3)
    check("each verdict the shape check's own (p_wave.fit's correlation, alike at ALIKE_C): the beats not alike a "
          "template learnt on their P waves, alike their own", all(same), f"median correlation {corr}")

    print("\nWhich beats are checked\n")

    def checked(times, cut=None) -> int:
        """How many of these beats a new guard checks (0.6 mV beats at the times, their own template; cut: the signal
        ends there, s)."""
        times = np.asarray(times, float)
        xx = bandpass(E.ecg_at(float(times[-1]) + 1.0, times, np.full(len(times), 0.6), seed=3), C.MODEL_BAND)
        bb = np.round(times * FS).astype(np.int64)
        if cut is not None:
            xx = xx[:int(cut * FS)]
        return BMT.TemplateGuard(median_shape(xx, bb), FS).feed(xx, bb, 0, 0, len(xx))

    def train(*rrs, n=20):
        return 1.0 + np.r_[0.0, np.cumsum(np.resize(rrs, n - 1))]

    got = {"75 bpm": checked(train(0.8)), "109 bpm": checked(train(0.55)), "39 bpm": checked(train(1.55)),
           "0.72 and 0.88 s in turn": checked(train(0.72, 0.88)), "0.76 and 0.84 s": checked(train(0.76, 0.84))}
    check("of 20 beats, the 18 with two intervals before them, steady and between 40 and 100 bpm (over 0.6 s, under "
          "1.5 s, within 0.1 s of the one before); none too fast, too slow, or changing by more than 0.1 s",
          got == {"75 bpm": 18, "109 bpm": 0, "39 bpm": 0, "0.72 and 0.88 s in turn": 0, "0.76 and 0.84 s": 18},
          f"{got}")
    t20 = train(0.8)
    n_cut = checked(t20, cut=t20[-1] + 0.05)
    check("the last beat 50 ms from the end of the signal: not checked, its window does not fit", n_cut == 17,
          f"{n_cut}")

    xs, bs, tpl_s = turned_record(sec=120.0, turn=0.0)       # upright throughout
    lo, hi = int(20 * FS), int(30 * FS)
    n = BMT.TemplateGuard(tpl_s, FS).feed(xs, bs, 0, lo, hi)
    inside = int(np.sum((bs >= lo) & (bs < hi)))
    check("only the beats from lo up to hi", n == inside - 2, f"{n} of {inside}")
    a, z, half = BMT.TemplateGuard(tpl_s, FS), BMT.TemplateGuard(tpl_s, FS), len(xs) // 2
    na = a.feed(xs, bs, 0, 0, half)
    na += a.feed(xs, bs, 0, half, len(xs))
    nz = z.feed(xs, bs, 0, 0, half)
    z.new_stream()
    nz += z.feed(xs, bs, 0, half, len(xs))
    check("fed in two parts, the intervals run on (all but the first two checked); after new_stream, a gap in the "
          "signal, they start again (two more not)", na == len(bs) - 2 and nz == len(bs) - 4, f"{na} and {nz}")
    glo, ghi = R.guard_span(WIN, STEP, FS)
    check("rate_engine.guard_span: each window's newest stride, ending 1 s before its end (36.5 to 39 s)",
          (glo, ghi) == (int(36.5 * FS), int(39.0 * FS)) and ghi - glo == STEP)
    w, nw = BMT.TemplateGuard(tpl_s, FS), 0
    starts = range(0, len(xs) - WIN + 1, STEP)
    for s in starts:
        nw += w.feed(xs[s:s + WIN], bs[(bs >= s) & (bs < s + WIN)] - s, s, glo, ghi)
    whole = BMT.TemplateGuard(tpl_s, FS)
    whole.feed(xs, bs, 0, glo, starts[-1] + ghi)
    span = int(np.sum((bs >= glo) & (bs < starts[-1] + ghi)))
    check("window by window, a stride apart, each from where it starts: the spans follow one another, every beat in "
          "them checked once, the intervals running across windows; the same as fed whole",
          nw == span - 2 and list(w.monitor) == list(whole.monitor), f"{nw} checked of {span}")

    print("\nThe switch (rate_engine.template_guard, template_stands)\n")
    stale_g = BMT.TemplateGuard(tpl_t, FS)
    stale_g.feed(xt, bt[:60], 0, 0, len(xt))
    try:
        off = (R.template_guard(tpl_t, FS), R.template_stands(None), R.template_stands(stale_g))
        setting(template_guard=True)
        on = (R.template_guard(tpl_t, FS), R.template_guard(None, FS), R.template_stands(None),
              R.template_stands(BMT.TemplateGuard(tpl_t, FS)), R.template_stands(stale_g))
    finally:
        restore()
    check("off: no guard, and the template always stands (as before)", off == (None, True, True))
    check("on: a guard for a template, none without; the template stands only with a guard that is not stale",
          isinstance(on[0], BMT.TemplateGuard) and on[1:] == (None, False, True, False) and stale_g.stale)

    print("\nThe switch, window by window (rate_engine.sliding_reports)\n")
    before = old_windows(xt, tpl_t, **CARRY_A)
    offw, given_off = windows(xt, tpl_t, **CARRY_A)
    check("off, carry_a's switches: every window has the template and a memory handed on, each finding the same as "
          "before the guard", found(offw) == found(before) and all(t and m is not None for t, m in given_off))
    onw, given_on = windows(xt, tpl_t, template_guard=True, **CARRY_A)
    has = [t for t, _ in given_on]
    i0 = has.index(False)
    i1 = i0 + has[i0:].index(True)
    t0, t1 = onw[i0][0], onw[i1][0]
    check("on, the lead turned at 120 s: the template and the memory until the guard calls the template stale, then "
          "neither (no memory handed on), then both again once 70 upright beats are alike, to the end",
          all(given_on[i] == (False, None) for i in range(i0, i1)) and all(has[:i0]) and all(has[i1:])
          and 50 <= t0 <= 80 and 165 <= t1 <= 195, f"none from the window ending at {t0:.1f} s, again at {t1:.1f} s")
    check("... the memory starting again empty when the template stands again, then handed on",
          given_on[i1] == (True, 0) and any(m for _, m in given_on[i1:]), f"{given_on[i1:i1 + 4]}")

    lost, _ = windows(xp, tpl_p, **CARRY_A)
    now, _ = windows(xp, tpl_p)
    kept, given_p = windows(xp, tpl_p, template_guard=True, **CARRY_A)
    has = [t for t, _ in given_p]
    i0 = has.index(False)
    check("the pause, the template learnt on the P waves, the guard off: carry_a loses it (no window finds it), where "
          "the app today finds it", not absent(lost) and absent(now), f"today: windows ending {absent(now)[:3]}...")
    check("... the guard on: the template stale long before the pause; from then every window is the app today's, "
          "so the pause is found as today finds it", kept[i0][0] < GAP[0] and not any(has[i0:])
          and found(kept[i0:]) == found(now[i0:]) and absent(kept) == absent(now),
          f"stale from the window ending at {kept[i0][0]:.1f} s")
    fit, given_q = windows(xp, tpl_q, template_guard=True, **CARRY_A)
    fit_off, _ = windows(xp, tpl_q, **CARRY_A)
    check("the beats' own template: never stale, every window as carry_a without the guard, and the pause kept",
          all(t for t, _ in given_q) and found(fit) == found(fit_off) and absent(fit))
    none, given_n = windows(xp, None, template_guard=True, **CARRY_A)
    check("the switch on with no template: no memory handed on, every window the app today's",
          all(g == (False, None) for g in given_n) and found(none) == found(now))
    check("the switches and rate_engine.analyse put back after every run",
          tuple(getattr(Q, s) for s in SWITCHES) == DEFAULTS and R.analyse is ANALYSE)

    print("\n" + ("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
