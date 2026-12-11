"""The second search for missed beats before a pause or bradycardia alert (munji_ai/rules/gap_search.py, switch
GAP_SEARCH, off until experiments/gap_search_eval.py passes) on built windows: off, nothing changes; beats the detector
missed inside a long interval are found and the alert withheld, or a profound bradycardia lowered when the rate is
still under 40; a true pause keeps its alert, with noise just under 0.5 mV inside it too; heart blocks with P waves
keep theirs, their P waves turned down; a true sinus bradycardia of 30 to 39 bpm keeps its alert with a long QT and a
long PR; UNSURE in any form sends; the decision layer keeps each finding withheld for the doctor's report data and
sends nothing for it; the search is one copy, shared with experiments/real_check.py.

A missed beat, built: the window holds every beat, and a stand-in for the detector runs the real one and drops the
beats near given times (the experiments' way of giving the engine other beats, as detector_compare.py does). "The
search alone": a stand-in that gives the engine exactly the built QRS complexes, so the window's finding is there
whatever the detector would do, and only the search decides.

    python tests/test_gap_search.py
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))

import rate_alert_why as W  # noqa: E402
import real_check as RC  # noqa: E402
import template_wct as TW  # noqa: E402

from munji_ai import config as C  # noqa: E402
from munji_ai.data.preprocess import bandpass  # noqa: E402
from munji_ai.decision.decision_layer import DecisionLayer  # noqa: E402
from munji_ai.rules import beat_match as BMT  # noqa: E402
from munji_ai.rules import gap_search as GS  # noqa: E402
from munji_ai.rules import p_wave as PW  # noqa: E402
from munji_ai.rules import qrs_detect as Q  # noqa: E402
from munji_ai.rules import rate_engine as R  # noqa: E402

FS = C.TARGET_FS
WIN = C.RULES_WINDOW_SEC
DETECT = R.detect_beats                    # the real detector, put back after every stand-in
SEARCH = GS.search
ok = True


def check(name, cond, detail=""):
    global ok
    ok = ok and bool(cond)
    print(f"  {'PASS' if cond else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))


# ------------------------------------------------------------------ built signals
def ecg(sec, r_times, qrs=1.0, p_mv=0.15, pr=0.16, p_sd=0.02, t_mv=0.25, qt=0.28, t_sd=0.06, p_times=None, seed=0,
        noise=0.01, r_sd=0.012) -> np.ndarray:
    """sec seconds on the model path, in mV: at each R time a narrow QRS of qrs mV (R and S as memory_carry_eval's
    beat: Gaussians of r_sd, 12 ms), its T wave (t_mv of the QRS, its peak qt s after R, a Gaussian of t_sd s) and its
    P wave (p_mv, its peak pr s before R, a Gaussian of p_sd s); with p_times, the P waves at those times instead (a
    heart block); over Gaussian noise."""
    n = int(round(sec * FS))
    k = np.arange(n)
    x = np.random.default_rng(seed).normal(0, noise, n)

    def g(c, sd, a):
        return a * np.exp(-0.5 * ((k - c * FS) / (sd * FS)) ** 2)

    for t in r_times:
        x += g(t, r_sd, qrs) - g(t + 0.03, r_sd, 0.25 * qrs) + g(t + qt, t_sd, t_mv * qrs)
        if p_mv and p_times is None:
            x += g(t - pr, p_sd, p_mv)
    for t in (() if p_times is None else p_times):
        x += g(t, p_sd, p_mv)
    return bandpass(x, C.MODEL_BAND)


def at(times) -> np.ndarray:
    return np.round(np.asarray(times, float) * FS).astype(np.int64)


_ON: dict = {}


def patch_on(qrs, **morph) -> tuple:
    """(QRS template, P wave or None) learnt at patch-on (beat_match.first_template, p_wave.learn) from 60 s of sinus
    rhythm at 70 bpm with the patient's morphology."""
    key = (qrs, tuple(sorted(morph.items())))
    if key not in _ON:
        t = np.arange(0.5, 59.5, 60.0 / 70.0)
        x = ecg(60.0, t, qrs, seed=11, **{k: v for k, v in morph.items() if k != "p_times"})
        p, ext = BMT.beat_windows(x, at(t), FS)
        tpl = BMT.first_template(p / FS, ext, FS)
        _ON[key] = (tpl, PW.learn(x, FS, p, tpl))
    return _ON[key]


def missing(times):
    """A stand-in detector: the real one, without the beats within 150 ms of these times."""
    gone = at(times)

    def det(x, fs, ref_amp_mv=None, **kw):
        p, n = DETECT(x, fs, ref_amp_mv, **kw)
        keep = np.array([gone.size == 0 or np.min(np.abs(gone - q)) > 0.15 * FS for q in p], bool)
        return np.asarray(p, np.int64)[keep] if len(p) else np.asarray(p, np.int64), n
    return det


def given(beats):
    """A stand-in detector that gives exactly these beats (the built QRS complexes)."""
    def det(x, fs, ref_amp_mv=None, **kw):
        return np.asarray(beats, np.int64), 0
    return det


def run(x, tpl, pw, detector=None, on=True):
    """rate_engine.analyse with the switch on or off and the detector given (the real one when None); both put back."""
    keep = GS.GAP_SEARCH
    try:
        GS.GAP_SEARCH = on
        if detector is not None:
            R.detect_beats = detector
        return R.analyse(x, FS, template=tpl, p_wave=pw)
    finally:
        GS.GAP_SEARCH, R.detect_beats = keep, DETECT


def both(x, tpl, pw, detector=None) -> tuple:
    return run(x, tpl, pw, detector, on=False), run(x, tpl, pw, detector, on=True)


def sent(rep) -> list:
    return sorted(f.kind for f in rep.findings if f.notify)


def found_all(rep) -> list:
    return [] if rep.gap_search is None else [e for iv in rep.gap_search.intervals for e in iv.found]


def old_gaps(x, peaks, fs) -> tuple:
    """The quiet-gap loop of rate_engine.analyse as it was before 8 Dec 2026, copied: (quiet, gap_at, unreadable,
    longest)."""
    edges = np.concatenate([[0], peaks, [len(x) - 1]])
    after, before = int(0.45 * fs), int(0.25 * fs)
    quiet, unreadable, gap_at = 0.0, 0.0, ()
    for i in range(len(edges) - 1):
        g = (edges[i + 1] - edges[i]) / fs
        if g <= C.PAUSE_WARNING_SEC:
            continue
        a = edges[i] + (after if i > 0 else 0)
        b = edges[i + 1] - (before if i + 1 < len(edges) - 1 else 0)
        inner = x[a:b] if b > a else x[edges[i]:edges[i + 1]]
        if inner.size and float(np.ptp(inner)) >= C.ABSENCE_MAX_PTP_MV:
            unreadable = max(unreadable, g)
        elif g > quiet:
            quiet, gap_at = g, (int(edges[i]), int(edges[i + 1]))
    return quiet, gap_at, unreadable, (quiet if quiet else float(np.diff(edges).max() / fs))


def noise(kind: str, n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(1000 + seed)
    if kind == "Gaussian":
        return rng.normal(0, 1, n)
    if kind == "muscle (20-40 Hz)":
        return bandpass(rng.normal(0, 1, n + 500), (20.0, 40.0))[250:250 + n]
    if kind == "baseline wander (0.4 Hz)":
        return np.sin(2 * np.pi * 0.4 * np.arange(n) / FS + seed)
    return bandpass(rng.normal(0, 1, n + 500), (1.0, 8.0))[250:250 + n]          # motion (1-8 Hz)


def to_049(base: np.ndarray, z: np.ndarray) -> np.ndarray:
    """z scaled so base + z reads just under 0.5 mV peak to peak (0.49)."""
    lo, hi = 0.0, 2.0 / np.ptp(z)
    for _ in range(50):
        s = (lo + hi) / 2
        lo, hi = (s, hi) if np.ptp(base + s * z) < 0.49 else (lo, s)
    return lo * z


NOISES = ("Gaussian", "muscle (20-40 Hz)", "baseline wander (0.4 Hz)", "motion (1-8 Hz)")


def block(kind: str, qrs: float, p_mv: float, p_sd: float) -> tuple:
    """(window, QRS times): a heart block, the P waves at 70 to 75 bpm: 2:1 (ventricles 35 bpm), paroxysmal (75 bpm,
    then 5 P waves blocked: a pause), complete at 33 or 28 bpm (P waves and QRS apart)."""
    if kind == "2:1":
        p_t = np.arange(0.3, WIN - 0.2, 60.0 / 70.0)
        r_t = p_t[::2] + 0.16
    elif kind == "paroxysmal":
        p_t = np.arange(0.3, WIN - 0.2, 0.8)
        r_t = p_t[~((p_t > 17.5) & (p_t < 21.6))] + 0.16
    else:
        p_t = np.arange(0.37, WIN - 0.2, 0.8)
        r_t = np.arange(1.0, WIN - 0.5, 60.0 / float(kind.split()[1]))
    return ecg(WIN, r_t, qrs, p_mv, p_sd=p_sd, p_times=p_t), r_t


# ------------------------------------------------------------------ the checks
def main() -> int:
    print("The switch and its settings\n")
    check("off: on only after experiments/gap_search_eval.py passes its bars and the team approves",
          GS.GAP_SEARCH is False)
    check("the trims as the engine always had them (0.45 s after a beat, 0.25 s before one: 112 and 62 samples), "
          "and as the experiments' copy (rate_alert_why)",
          (C.GAP_TRIM_AFTER_SEC, C.GAP_TRIM_BEFORE_SEC) == (0.45, 0.25) and (GS.AFTER, GS.BEFORE) == (112, 62)
          and (GS.AFTER, GS.BEFORE) == (W.AFTER, W.BEFORE))
    check("the wide span to 250 ms after R from 3 beats (template_wct's), the whole beat to 0.45 s, its taper 20 ms",
          C.GAP_WIDE_AFTER_SEC == TW.WIDE_POST_SEC == 0.25 and GS.WIDE_AFTER == 62 and GS.WIDE_MIN_BEATS == 3
          and GS.WHOLE_AFTER == 112 and GS.TAPER_SEC == 0.02)
    check("brady intervals over 60 / 40 s = 1.5 s; the brady findings searched are the brady ones sent",
          C.GAP_BRADY_RR_SEC == 1.5 and set(GS.BRADY_ALERTS) == {k for k in R.NOTIFY if R.KINDS[k][0] == "brady"})
    check("the beats next to a gap: 10 s (beat_match.CAL_SEC); one beat per 231 ms (qrs_detect.REFRACTORY_MS); the "
          "local interval within 0.6 to 1.5 s (beat_match.CAL_BPM)",
          GS.LOCAL_SEC == BMT.CAL_SEC == 10.0 and GS.REFRACTORY == int(Q.REFRACTORY_MS / 1000.0 * FS) == 57
          and GS.RR_RANGE == (0.6, 1.5))
    moved = ("found", "wide_of", "whole_of", "local_beats", "local_templates", "REFRACTORY", "WIDE_AFTER",
             "WIDE_MIN_BEATS", "LOCAL_SEC", "RR_RANGE", "WHOLE_AFTER", "TAPER_SEC")
    check("one copy: experiments/real_check.py runs the app's search (the same objects, defined in rules/gap_search)",
          all(getattr(RC, k) is getattr(GS, k) for k in moved)
          and all(getattr(RC, k).__module__ == GS.__name__ for k in moved[:5]))

    print("\nOff: the engine as before\n")
    t = np.arange(0.5, WIN - 0.4, 0.8)
    gone = t[(t > 20.0) & (t < 24.0)]
    x = ecg(WIN, t, 0.3, 0.05)
    tpl, pw = patch_on(0.3, p_mv=0.05)
    calls = []
    try:
        GS.search = lambda *a, **k: calls.append(1)
        rep = run(x, tpl, pw, missing(gone), on=False)
    finally:
        GS.search = SEARCH
    check("the search is never called, the report says none ran, and the pause the missed beats make is there",
          not calls and rep.gap_search is None and sent(rep) == ["pause"], f"{rep.findings}")
    same, n_win, kinds = True, 0, set()
    for seed, (qrs, beats, extra) in enumerate([
            (1.0, np.arange(0.5, WIN - 0.4, 0.8), None), (0.3, t[(t < 18) | (t > 22.5)], None),
            (0.4, t[(t < 12) | (t > 19)], None), (1.0, t[t > 4.2], None), (1.0, t[t < 35.0], None),
            (0.3, np.arange(0.6, WIN - 0.4, 60 / 33), None), (1.0, np.array([20.0]), None), (1.0, np.array([]), None),
            (0.3, t[(t < 18) | (t > 22.5)], 0.6), (1.0, t[(t < 10) | (t > 13.5) & (t < 25) | (t > 29)], 0.3)]):
        y = ecg(WIN, beats, qrs, seed=seed)
        if extra:
            y[int(19 * FS):int(21 * FS)] += extra * np.sin(2 * np.pi * 3 * np.arange(int(2 * FS)) / FS)
        for det in (None, missing(t[(t > 25) & (t < 30)])):
            r = run(y, None, None, det, on=False)
            q, gap_at, unr, longest = old_gaps(y, r.peaks, FS)
            f = R.classify_gap(q) if q else None
            gap_kinds = [g.kind for g in r.findings if g.family == "absence"]
            same &= (np.isclose(r.longest_gap_sec, longest) and tuple(r.gap_at) == tuple(gap_at)
                     and np.isclose(r.unreadable_gap_sec, unr) and gap_kinds == ([f.kind] if f else []))
            n_win += 1
            kinds |= set(gap_kinds) | ({"unreadable"} if unr else set())
    check(f"the quiet-gap rule moved to rate_engine.long_gaps reads every gap as the loop it replaced: {n_win} "
          f"windows (no beat, one beat, edges, quiet and unreadable gaps)",
          same and {"pause", "asystole", "unreadable"} <= kinds, f"{sorted(kinds)}")
    gaps = R.long_gaps(x, np.array([1000, 1500, 9000]), FS)
    check("long_gaps says which end of each gap is a beat (the window's edges are not)",
          [g[:2] for g in gaps] == [(0, 1000), (1500, 9000), (9000, len(x) - 1)]
          and [(g[3], g[4]) for g in gaps] == [(False, True), (True, True), (True, False)])

    print("\nBeats the detector missed inside a gap: found, the alert withheld\n")
    for qrs in (0.3, 0.4):
        tpl, pw = patch_on(qrs, p_mv=0.05)
        x = ecg(WIN, t, qrs, 0.05, seed=3)
        off, on = both(x, tpl, pw, missing(gone))
        gs = on.gap_search
        got = [e["at"] for e in found_all(on) if e["kept"]]
        w = gs.withheld[0] if gs and gs.withheld else None
        check(f"QRS {qrs} mV, the detector missing {len(gone)} beats (a pause of {off.longest_gap_sec:.1f} s): every "
              "beat found where it was, the pause withheld",
              sent(off) == ["pause"] and sent(on) == [] and gs.outcome == {"pause": GS.WITHHELD}
              and len(got) == len(gone) and all(np.min(np.abs(at(gone) - g)) <= 3 for g in got),
              f"{sent(off)} -> {sent(on)}, {len(got)} of {len(gone)} found")
        check("... each alike the beat learnt next to the gap (both sides), over the EC13 floor, not a P wave",
              all(e["shape"] >= BMT.ALIKE_C and e["wide"] >= BMT.ALIKE_C and 0.5 <= e["size"] <= 2.0
                  and e["amp_mv"] > C.QRS_MIN_AMP_MV and e["why"] == "" for e in found_all(on))
              and [iv.side for iv in gs.intervals] == ["both"])
        check("... kept for the doctor: the pause as the detector gave it, nothing sent instead, the re-run's gap, "
              "the beats found (s in the window)",
              w is not None and w.finding.kind == "pause" and w.sent is None and w.rerun <= C.PAUSE_WARNING_SEC
              and np.allclose(sorted(w.beats_sec), gone, atol=0.02) and w.window_sec == WIN
              and w.as_dict()["kind"] == "pause")
        check("... every other field of the report as the detector gave it",
              (on.longest_gap_sec, on.gap_at, on.bpm, on.n_beats, on.slow_sustained_bpm)
              == (off.longest_gap_sec, off.gap_at, off.bpm, off.n_beats, off.slow_sustained_bpm)
              and [f.kind for f in on.findings] == [f.kind for f in off.findings if f.kind != "pause"])
    for qrs in (1.0, 0.4, 0.3):
        tpl, pw = patch_on(qrs, p_mv=0.1)
        b = np.arange(0.5, WIN - 0.4, 1.0)
        off, on = both(ecg(WIN, b, qrs, 0.1), tpl, pw, missing(b[1::2]))
        w = on.gap_search.withheld
        inside = [s for s in b[1::2] if b[0] < s < b[::2][-1]]            # the missed beats between two seen ones
        check(f"QRS {qrs} mV at 60 bpm, every other beat missed: the profound bradycardia withheld, the re-run at 60 "
              f"bpm", sent(off) == ["profound_bradycardia"] and sent(on) == []
              and on.gap_search.outcome == {"profound_bradycardia": GS.WITHHELD}
              and len(w) == 1 and abs(w[0].rerun - 60.0) < 1.0 and np.allclose(w[0].beats_sec, inside, atol=0.02),
              f"{sent(off)} -> {sent(on)}, {[x.as_dict()['rerun'] for x in w]}")
        b = np.arange(0.5, WIN - 0.4, 60.0 / 36.0)
        off, on = both(ecg(WIN, b, qrs, 0.1), tpl, pw, missing(b[2::3]))
        new = next((f for f in on.findings if f.notify), None)
        w = {x.finding.kind: x for x in on.gap_search.withheld}
        check(f"QRS {qrs} mV at 36 bpm, every third beat missed: the profound bradycardia lowered to the re-run's "
              "sustained one (team decision); a pause the gaps made, withheld",
              "profound_bradycardia" in sent(off) and sent(on) == ["sustained_bradycardia"]
              and abs(new.value - 36.0) < 1.0
              and on.gap_search.outcome["profound_bradycardia"] == GS.LOWERED
              and w["profound_bradycardia"].sent is new
              and ("pause" not in sent(off) or on.gap_search.outcome["pause"] == GS.WITHHELD),
              f"{sent(off)} -> {sent(on)} at {new.value if new else float('nan'):.1f} bpm")

    print("\nThrough the decision layer: no pause alert for the missed beats with the switch on\n")
    tpl, pw = patch_on(0.4, p_mv=0.05)
    sec = 90.0
    b = np.arange(0.5, sec - 0.4, 0.8)
    x = ecg(sec, b, 0.4, 0.05, seed=5)
    gone90 = b[(b > 40.5) & (b < 44.5)]
    win, step = int(WIN * FS), int(C.RULES_STRIDE_SEC * FS)
    alerts = {}
    for on in (False, True):
        dl = DecisionLayer()
        for start in range(0, len(x) - win + 1, step):          # as sliding_reports, the misses placed per window
            rep = run(x[start:start + win], tpl, pw, missing(gone90 - start / FS), on=on)
            dl.on_rate((start + win) / FS, rep, usable=True, lead_off=False)
        alerts[on] = ([a.kind for a in dl.alerts], dl.report()["gap_search_withheld"])
    check("off: the pause alert is sent; on: no alert, and each window's withheld pause is kept for the doctor's "
          "report data", "pause" in alerts[False][0] and alerts[True][0] == [] and not alerts[False][1]
          and len(alerts[True][1]) > 0 and all(d["kind"] == "pause" and d["sent"] is None for _, d in alerts[True][1]),
          f"off {alerts[False][0]}, on {alerts[True][0]}, {len(alerts[True][1])} windows withheld")

    print("\nA true pause keeps its alert\n")
    for qrs in (1.0, 0.4, 0.3):
        tpl, pw = patch_on(qrs)
        b = t[(t < 18) | (t > 21.6)]
        off, on = both(ecg(WIN, b, qrs, seed=7), tpl, pw)
        check(f"QRS {qrs} mV, no beat for {off.longest_gap_sec:.1f} s: sent, nothing found in it",
              sent(off) == sent(on) == ["pause"] and on.gap_search.outcome == {"pause": GS.KEPT}
              and not found_all(on), f"{sent(off)} -> {sent(on)}")
    kept_alone = kept_real = real_paused = n_alone = 0
    found_any = []
    for qrs in (1.0, 0.4, 0.3, 0.2):
        tpl, pw = patch_on(qrs)
        b = t[(t < 18) | (t > 21.6)]
        x = ecg(WIN, b, qrs, seed=7)
        lo, hi = int(at(b[b < 18]).max()) + GS.AFTER, int(at(b[b > 21.6]).min()) - GS.BEFORE
        for kind in NOISES:
            for seed in range(5):
                y = x.copy()
                y[lo:hi] += to_049(x[lo:hi], noise(kind, hi - lo, seed))
                on = run(y, tpl, pw, given(at(b)))
                n_alone += 1
                kept_alone += sent(on) == ["pause"] and on.gap_search.outcome == {"pause": GS.KEPT}
                found_any += found_all(on)
                off, on = both(y, tpl, pw)
                real_paused += sent(off) == ["pause"]
                kept_real += sent(off) == ["pause"] and sent(on) == ["pause"]
    check(f"noise just under 0.5 mV inside the pause (the whole inside 0.49 mV peak to peak: {', '.join(NOISES)}; "
          f"5 seeds each; QRS 1.0 to 0.2 mV), the search alone: every pause kept, not one beat found in the noise",
          kept_alone == n_alone and not found_any, f"{kept_alone} of {n_alone} kept, {len(found_any)} found")
    check("... through the real detector: every pause the engine gives with the switch off is sent with it on "
          "(where the detector counts the noise itself, there is no pause to keep)",
          kept_real == real_paused and real_paused > 0, f"{kept_real} of {real_paused}")

    print("\nHeart blocks with P waves keep their alert\n")
    n_cases = n_alerting = n_same = 0
    changed = []
    for kind in ("2:1", "paroxysmal", "complete 33", "complete 28"):
        for qrs in (1.0, 0.4, 0.3):
            for share in (0.3, 0.5, 0.8):
                for p_sd in (0.012, 0.02):
                    x, _ = block(kind, qrs, share * qrs, p_sd)
                    tpl, pw = patch_on(qrs, p_mv=share * qrs, p_sd=p_sd)
                    for p in (pw, None):
                        off, on = both(x, tpl, p)
                        n_cases += 1
                        n_alerting += bool(sent(off))
                        n_same += bool(sent(off)) and sent(off) == sent(on)
                        if sent(off) and sent(off) != sent(on):
                            changed.append((kind, qrs, share, p_sd, p is not None, sent(off), sent(on)))
    check(f"2:1, paroxysmal and complete blocks (QRS 1.0 to 0.3 mV, P waves 0.3 to 0.8 of it, 12 and 20 ms wide, with "
          f"and without a P wave from patch-on; {n_cases} windows, real detector): every alert sent with the switch "
          f"off is sent with it on", n_same == n_alerting and n_alerting > 0 and not changed,
          f"{n_same} of {n_alerting}; changed {changed}")
    for kind in ("2:1", "paroxysmal"):
        x, r_t = block(kind, 0.3, 0.3, 0.012)
        tpl, _ = patch_on(0.3, p_mv=0.3, p_sd=0.012)
        on = run(x, tpl, None, given(at(r_t)))
        ps = found_all(on)
        check(f"{kind}, P waves as narrow (12 ms) and as big as a 0.3 mV QRS, no P wave from patch-on, the search "
              "alone: it finds the blocked P waves and the P wave learnt next to them turns every one down",
              len(ps) > 0 and all(e["why"] == GS.P_HERE for e in ps) and on.gap_search.outcome
              and all(v == GS.KEPT for v in on.gap_search.outcome.values()),
              f"{len(ps)} found, {sorted({e['why'] for e in ps})}, {on.gap_search.outcome}")
    x, r_t = block("2:1", 0.3, 0.3, 0.012)
    tpl, pw = patch_on(0.3, p_mv=0.3, p_sd=0.012)
    on = run(x, tpl, pw)
    ps = found_all(on)
    check("... with the P wave from patch-on, the same P waves turned down by it first",
          len(ps) > 0 and all(e["why"] == GS.P_PATCH_ON for e in ps) and sent(on) == ["sustained_bradycardia"],
          f"{len(ps)} found, {sorted({e['why'] for e in ps})}")
    took, pairs = 0, []
    for kind in ("complete 33", "complete 28"):
        for qrs, p_mv in ((0.3, 0.3), (0.3, 0.2), (1.0, 0.6)):
            x, r_t = block(kind, qrs, p_mv, 0.012)
            tpl, _ = patch_on(qrs, p_mv=p_mv, p_sd=0.012)
            took += sum(e["kept"] for e in found_all(run(x, tpl, None, given(at(r_t)))))
            pairs.append(tuple(sent(r) for r in both(x, tpl, None)))
    check("known limit, as judge_local's: a complete heart block with P waves as narrow as the R (12 ms) and over "
          "half its size, no P wave from patch-on (none stands before the beats to learn here), the search alone: "
          "it takes those P waves for beats", took > 0, f"{took} taken")
    check("... through the real detector those windows lose no alert (the detector, with no P wave from patch-on, "
          "counts such P waves itself: today's limit, not the search's)",
          all(a == b for a, b in pairs), f"{pairs}")

    print("\nA true sinus bradycardia of 30 to 39 bpm keeps its alert\n")
    shapes = (("normal", {}),
              ("long QT, the T wave past the 0.45 s trim (its peak 0.50 s after R)",
               dict(qt=0.50, t_sd=0.07, t_mv=0.35)),
              ("long QT, a T wave of 0.6 of the QRS", dict(qt=0.52, t_sd=0.06, t_mv=0.6)),
              ("long PR, the P wave inside the part searched (its peak 0.32 s before R)", dict(pr=0.32)),
              ("long PR, a P wave of 0.6 of the QRS", dict(pr=0.34, p_mv="0.6")),
              ("long PR, a P wave half the QRS and 15 ms wide", dict(pr=0.32, p_mv="0.5", p_sd=0.015)),
              ("long PR and long QT", dict(pr=0.32, qt=0.50, t_sd=0.07, t_mv=0.35)))
    for name, morph in shapes:
        n_alert = n_kept = n_alone = n_kept_alone = 0
        hits = []
        for bpm in (30, 33, 36, 39):
            for qrs in (1.0, 0.4, 0.3):
                m = {"p_mv": 0.15, **morph}
                if isinstance(m["p_mv"], str):
                    m["p_mv"] = float(m["p_mv"]) * qrs
                tpl, pw = patch_on(qrs, **m)
                r_t = np.arange(0.6, WIN - 0.4, 60.0 / bpm)
                x = ecg(WIN, r_t, qrs, seed=bpm, **m)
                for p in (pw, None):
                    off, on = both(x, tpl, p)
                    n_alert += bool(sent(off))
                    n_kept += bool(sent(off)) and sent(off) == sent(on)
                    alone = run(x, tpl, p, given(at(r_t)))
                    n_alone += 1
                    n_kept_alone += (bool(sent(alone)) and alone.gap_search is not None
                                     and all(v == GS.KEPT for v in alone.gap_search.outcome.values()))
                    hits += found_all(alone)
        check(f"{name}: every alert the engine sends with the switch off is sent with it on (30, 33, 36, 39 bpm; "
              "QRS 1.0, 0.4, 0.3 mV; with and without a P wave from patch-on); the search alone keeps every one and "
              "finds no beat", n_kept == n_alert and n_alert > 0 and n_kept_alone == n_alone and not hits,
              f"{n_kept} of {n_alert}; alone {n_kept_alone} of {n_alone}, {len(hits)} found")

    print("\nUNSURE in any form sends\n")
    tpl, pw = patch_on(0.3, p_mv=0.05)
    x = ecg(WIN, t, 0.3, 0.05, seed=3)
    off = run(x, tpl, pw, missing(gone), on=False)
    on = run(x, None, pw, missing(gone))
    check("no patch-on template: the pause sent, not judged", sent(on) == sent(off) == ["pause"]
          and on.gap_search.why == GS.NO_TEMPLATE and on.gap_search.outcome == {"pause": GS.NOT_JUDGED})
    on = run(x, BMT.Template(np.tile(tpl.waveform, 2)[:BMT.sizes(2 * FS)[1]], 2 * FS, 0.0, 10.0), pw, missing(gone))
    check("a template at another rate: sent, not judged", sent(on) == ["pause"] and on.gap_search.why == GS.OTHER_RATE)
    wide = ecg(60.0, np.arange(0.5, 59.5, 60 / 70), 0.3, 0.05, seed=2, r_sd=0.04)
    p_w, ext = BMT.beat_windows(wide, at(np.arange(0.5, 59.5, 60 / 70)), FS)
    other = BMT.first_template(p_w / FS, ext, FS)
    flipped = BMT.Template(-tpl.waveform, FS, 0.0, 10.0)
    for name, tp in (("a wide beat, its R 40 ms", other), ("the template upside down", flipped)):
        on = run(x, tp, pw, missing(gone))
        check(f"a template the beats are not alike ({name}): nothing learnt next to the gap, the pause sent",
              tp is not None and sent(on) == ["pause"] and on.gap_search.outcome == {"pause": GS.NOT_JUDGED}
              and all(iv.unsure == GS.NO_LOCAL for iv in on.gap_search.intervals) and on.gap_search.intervals)
    b = np.arange(0.6, WIN - 0.4, 60.0 / 33.0)
    b = b[(b < 15.0) | (b > 22.5)]
    tpl3, pw3 = patch_on(0.3)
    off, on = both(ecg(WIN, b, 0.3, seed=9), tpl3, pw3)
    check("an asystole in the window (out of scope): not searched, its brady finding sent as given",
          "asystole" in sent(off) and sent(on) == sent(off) and on.gap_search.why == GS.ASYSTOLE_HERE,
          f"{sent(off)} -> {sent(on)}")
    tpl1, pw1 = patch_on(0.4, p_mv=0.1)
    b = np.arange(0.5, WIN - 0.4, 1.0)
    x1 = ecg(WIN, b, 0.4, 0.1)
    learn = GS.local_templates
    try:
        first = []

        def one_unsure(sig, beats_all, g0, g1, before, after):
            first.append(g0)
            return None if g0 == first[0] else learn(sig, beats_all, g0, g1, before, after)
        GS.local_templates = one_unsure
        on = run(x1, tpl1, pw1, missing(b[1::2]))
    finally:
        GS.local_templates = learn
    check("one brady interval with nothing learnt next to it, the beats found in all the others: the whole "
          "bradycardia sent (team decision)", sent(on) == ["profound_bradycardia"]
          and on.gap_search.outcome == {"profound_bradycardia": GS.NOT_JUDGED}
          and sum(bool(iv.unsure) for iv in on.gap_search.intervals) == 1 and len(on.gap_search.added) > 10)
    find = GS.found
    try:
        def broken(*a, **k):
            raise RuntimeError("built to fail")
        GS.found = broken
        on = run(x, tpl, pw, missing(gone))
    finally:
        GS.found = find
    check("an error: every finding as the detector gave it, the error written down",
          sent(on) == ["pause"] and on.gap_search.why.startswith("error: RuntimeError")
          and on.gap_search.outcome == {"pause": GS.NOT_JUDGED} and not on.gap_search.withheld)

    print("\nThe decision layer keeps each finding withheld for the doctor's report, and sends nothing for it\n")
    on = run(x, tpl, pw, missing(gone))
    off = run(x, tpl, pw, missing(gone), on=False)
    dl = DecisionLayer()
    out = dl.on_rate(40.0, on, usable=True, lead_off=False)
    kept = dl.report()["gap_search_withheld"]
    check("leads on: no alert; the withheld pause kept with its time", out == [] and len(kept) == 1
          and kept[0][0] == 40.0 and kept[0][1]["kind"] == "pause")
    check("the same window with the switch off: the pause alert sent, as the layer always did",
          [a.kind for a in DecisionLayer().on_rate(40.0, off, usable=True, lead_off=False)] == ["pause"])
    dl = DecisionLayer()
    dl.on_rate(40.0, on, usable=True, lead_off=True)
    dl.on_rate(42.5, on, usable=True, lead_off=False, complete=False)
    check("leads off, or samples missing: not kept (the finding would not have counted)",
          dl.report()["gap_search_withheld"] == [])
    b = np.arange(0.5, WIN - 0.4, 1.0)
    on_b = run(x1, tpl1, pw1, missing(b[1::2]))
    dl = DecisionLayer()
    dl.on_rate(40.0, on_b, usable=False, lead_off=False)
    dl.on_rate(42.5, on_b, usable=True, lead_off=False)
    kept = dl.report()["gap_search_withheld"]
    check("a withheld bradycardia: not kept from a window the gate turned down, kept from one it passed",
          len(kept) == 1 and kept[0][0] == 42.5 and kept[0][1]["kind"] == "profound_bradycardia")

    print("\nIts parts\n")
    on = run(x, tpl, pw, missing(gone))
    iv = on.gap_search.intervals[0]
    check("the part searched is the gap trimmed as the engine trims it", iv.pause and not iv.brady
          and (iv.lo, iv.hi) == (iv.start + GS.AFTER, iv.end - GS.BEFORE))
    raw = run(x, tpl.waveform, pw, missing(gone))
    check("the template given as its waveform does what the Template does (qrs_detect takes both)",
          sent(raw) == sent(on) and np.array_equal(raw.gap_search.added, on.gap_search.added))
    check("a window with no pause and no sustained or profound bradycardia: nothing searched",
          run(ecg(WIN, np.arange(0.5, WIN - 0.4, 0.8), 0.3, 0.05), tpl, pw).gap_search is None)

    print("\nALL CHECKS PASSED" if ok else "\nSOME CHECKS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
