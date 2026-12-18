"""The beat model's check before brady, pause and tachycardia alerts (rules/beat_check.py,
DecisionLayer.on_beat_check).

The pause check is off in the app since 15 December 2026 (config.BEAT_CHECK_PAUSE; docs/beat_check_pause.md):
pause_off_tests is what the app does, and the pause tests in layer_tests run with it on (PAUSE_ON), the rule as
measured until then.

These are the cases the Dart port in the app must reproduce. No model and no data: beats and signals are built
here; the evaluations' own functions (experiments/beat_check_eval.py, tachy_check_eval.py, detector_compare.py) are
the reference.

    python tests/test_beat_check.py

The beat check next to a gap (task 7-6b.0; rules/beat_check.py, "The beat check next to a gap"). Expected, written
17 December 2026 before the first run:
  The 4 new checks pass (missing_tests):
    1. a 60 s record with 2 s of NaN after 30 s: place_and_floor on the whole record gives, beat for beat, the
       union of place_and_floor on each side alone (with its x_start);
    2. a NaN run 0.5 s after the last beat of a stretch: before, detector_compare.place_and_floor (the same
       algorithm) puts every R at its centre - 18; now every R is the band-pass maximum of its own run, within 18
       samples of its centre, and none at centre - 18 where the band-pass maximum is not;
    3. a centre on a missing sample is dropped, never placed;
    4. with no missing sample, the result is the old one: the existing check against
       detector_compare.place_and_floor still passes, and the same on the 60 s record before its NaN.
  E. This file ALL CHECKS PASSED; tests/test_beat_check_level.py, tests/test_detector_compare.py and
     tests/test_app_reference_gaps.py pass.
  The v2 goldens made again (python -m munji_ai.export.app_golden_v2 --tflite):
  A. 11 of the 778 on_beat_check updates change, in 7 cases (synthetic/lead_off and the six gap/ cases): 125 beats
     placed elsewhere or added, 3 of them new; each beat that moved within 18 samples of its centre, at the
     band-pass maximum, not at centre - 18. The other 19 cases: every update the same.
  B. Every alert row of every call, and the decision layer's report, the same in 26 of 26 cases.
  C. decision_golden_v2.json differs only in those 11 updates, its date and its result lines;
     app_reference_golden_v2.json only in its date and result lines.
  D. V1 to V7 as expected, TFLite the same in 26 of 26.
  F. Only rules/beat_check.py, this file and the two v2 golden files change.
Result (18 December 2026, a Mac): as expected. ALL CHECKS PASSED, the 4 new checks among them: 1, 35 + 32 beats,
the union beat for beat; 2, before 37 of 37 R at centre - 18, now 67 R, each its run's band-pass maximum, none at
centre - 18; 3, dropped (three centres in a NaN run, one on a single NaN at an R peak); 4, the old result (69
centres), and the existing check passes. A to F as expected (rules/beat_check.py, "The beat check next to a gap").
"""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))

import beat_check_eval as BC  # noqa: E402
import detector_compare as D  # noqa: E402
import tachy_check_eval as TC  # noqa: E402

from munji_ai import config as C  # noqa: E402
from munji_ai.decision.decision_layer import DecisionConfig, DecisionLayer  # noqa: E402
from munji_ai.eval.eval_rules_holter import FAMILY_OF, reference_report  # noqa: E402
from munji_ai.rules import beat_check as B  # noqa: E402
from munji_ai.rules.qrs_detect import LOCATE_MS, _preprocess  # noqa: E402
from munji_ai.rules.rate_engine import Finding, RateReport, qrs_amplitudes_mv  # noqa: E402

FS = C.TARGET_FS
PAUSE_ON = DecisionConfig(beat_check_pause=True)    # the pause check as measured until 15 Dec 2026
WIN, STEP = int(C.RULES_WINDOW_SEC * FS), int(C.RULES_STRIDE_SEC * FS)
BLEN, BSTRIDE = C.window_samples("beat"), C.stride_samples("beat")
ok = True


def check(name, cond, detail=""):
    global ok
    ok = ok and bool(cond)
    print(f"  {'PASS' if cond else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))


# ------------------------------------------------------------------ building blocks
def rhythm(parts, t0=0.6) -> np.ndarray:
    """[(bpm, seconds) | ("gap", seconds)] -> beat times (s); a gap: the next beat comes that long after the last."""
    out, t = [], t0
    for a, sec in parts:
        if a == "gap":
            t = (out[-1] if out else t) + sec
            continue
        end = t + sec
        while t < end:
            out.append(t)
            t += 60.0 / a
    return np.asarray(out)


def ecg_at(sec, times, seed=0, amp=1.0) -> np.ndarray:
    """Narrow beats in mV at the given times, over sensor noise."""
    n = int(round(sec * FS))
    x = np.random.default_rng(seed).normal(0, 0.01, n)
    k = np.arange(-int(0.2 * FS), int(0.6 * FS))
    for t in times:
        i = int(round(t * FS)) + k
        m = (i >= 0) & (i < n)
        d = k[m] / FS
        x[i[m]] += amp * (np.exp(-0.5 * (d / 0.012) ** 2) - 0.25 * np.exp(-0.5 * ((d - 0.03) / 0.012) ** 2)
                          + 0.25 * np.exp(-0.5 * ((d - 0.28) / 0.06) ** 2))
    return x


def idx(times) -> np.ndarray:
    return np.round(np.asarray(times) * FS).astype(np.int64)


def ours_reports(beats, n) -> dict:
    """The rate engine's report on every rate window, from the beats it found (its own rules)."""
    return {(s + WIN) / FS: B.report_from_beats(beats, s, s + WIN) for s in range(0, n - WIN + 1, STEP)}


def updates(bm, n, analysed=lambda s: True, stop=None) -> list:
    """(t, BeatUpdate) as a BeatTrack sends them, for beats already placed: one per beat window."""
    out, prev = [], 0
    for s in range(0, n - BLEN + 1, BSTRIDE):
        if stop is not None and s >= stop:
            break
        final = s + BSTRIDE
        b = bm[(bm >= prev) & (bm < final)]
        prev = final
        out.append(((s + BLEN) / FS, B.BeatUpdate((s + BLEN) / FS, b, [(s, s + BLEN)] if analysed(s) else [],
                                                  final)))
    return out


def drive(dl, reports, ups, beat_first=True, flush=True) -> list:
    """Every input in time order (at the same time: the beat window first, or the rate window first)."""
    ev = [(t, 0 if beat_first else 1, "b", u) for t, u in ups] + [(t, 1 if beat_first else 0, "r", r)
                                                                   for t, r in reports.items()]
    out = []
    for t, _, kind, p in sorted(ev, key=lambda e: (e[0], e[1])):
        out += dl.on_beat_check(p) if kind == "b" else dl.on_rate(t, p, usable=True, lead_off=False)
    if flush:
        out += dl.flush()
    return out


def in_order(reports, bm=None, covered=None, rule=BC.checked) -> list:
    """The evaluated rule: every window checked (beat_check_eval.checked; tachy_check_eval.tachy_checked for the
    tachycardia check) where covered whole, then the decision layer in window order, nothing waiting
    (beat_check_eval.alert_run)."""
    dl = DecisionLayer(DecisionConfig(beat_check=False))
    out = []
    for t, rep in sorted(reports.items()):
        end = int(round(t * FS))
        if bm is not None and covered[end - WIN:end].all():
            rep = rule(rep, reference_report(bm, end - WIN, end), False)
        out += dl.on_rate(t, rep, usable=True, lead_off=False)
    return out


def sent(alerts) -> list:
    return [(round(a.t, 3), a.kind) for a in alerts if a.severity != "info"]


def kinds(alerts) -> list:
    return [a.kind for a in alerts if a.severity != "info"]


def delays(alerts, kind) -> list:
    return [a.evidence.get("delay_s") for a in alerts if a.kind == kind]


# ------------------------------------------------------------------ the rule
def rule_tests():
    print("The rule: the rate engine's own rules on the beat model's beats\n")
    rng = np.random.default_rng(1)
    same, n_cases = True, 0
    for case in range(300):
        n = int(rng.integers(2, 80))
        beats = np.sort(rng.choice(np.arange(-500, WIN + 500), n, replace=False))
        s0 = int(rng.integers(0, 3)) * STEP
        a = B.report_from_beats(beats + s0, s0, s0 + WIN)
        b = reference_report(beats + s0, s0, s0 + WIN)
        fa = [(f.kind, f.severity, round(f.value, 9)) for f in a.findings]
        fb = [(f.kind, f.severity, round(f.value, 9)) for f in b.findings]
        same &= fa == fb and a.longest_gap_sec == b.longest_gap_sec and np.array_equal(a.bpm, b.bpm, equal_nan=True)
        n_cases += 1
    check("report_from_beats gives eval_rules_holter.reference_report's findings, gap and rate", same,
          f"{n_cases} random windows")
    kinds_ = ["bradycardia", "extreme_bradycardia", "sustained_bradycardia", "profound_bradycardia", "pause",
              "asystole", "tachycardia", "extreme_tachycardia", "sustained_tachycardia", "fast_narrow"]
    same = True
    for case in range(400):
        rep = RateReport(findings=[Finding(k, "warning", 1.0) for k in rng.choice(kinds_, int(rng.integers(0, 5)))])
        bm_rep = RateReport(findings=[Finding(k, "warning", 1.0) for k in rng.choice(kinds_, int(rng.integers(0, 3)))])
        kept, held = B.check_findings(rep.findings, bm_rep)
        want = BC.checked(rep, bm_rep, False).findings
        same &= kept == want and len(kept) + len(held) == len(rep.findings)
    check("check_findings keeps exactly what beat_check_eval.checked keeps (the rule judged)", same)
    same = True
    for case in range(400):
        rep = RateReport(findings=[Finding(k, "warning", 1.0) for k in rng.choice(kinds_, int(rng.integers(0, 5)))])
        bm_rep = RateReport(findings=[Finding(k, "warning", 1.0) for k in rng.choice(kinds_, int(rng.integers(0, 3)))])
        kept, held = B.check_findings(rep.findings, bm_rep, tachy=True)
        want = TC.tachy_checked(rep, bm_rep, False).findings
        same &= kept == want and len(kept) + len(held) == len(rep.findings)
    check("with tachy, check_findings keeps exactly what tachy_check_eval.tachy_checked keeps (the rule judged)",
          same)
    rep = RateReport(findings=[Finding("sustained_bradycardia", "critical", 35), Finding("pause", "warning", 4),
                               Finding("asystole", "critical", 8), Finding("sustained_tachycardia", "critical", 190)])
    kept, held = B.check_findings(rep.findings, RateReport(bpm=70))
    check("beats at a normal rate: brady and pause held; asystole and tachycardia kept",
          [f.kind for f in kept] == ["asystole", "sustained_tachycardia"]
          and [f.kind for f in held] == ["sustained_bradycardia", "pause"])
    kept, held = B.check_findings(rep.findings, RateReport(bpm=70), tachy=True)
    check("... with tachy: the tachycardia held too; the asystole still kept",
          [f.kind for f in kept] == ["asystole"]
          and [f.kind for f in held] == ["sustained_bradycardia", "pause", "sustained_tachycardia"])
    fast = rhythm([(120, 40)], t0=0.3)
    bm_rep = B.report_from_beats(idx(fast), 0, WIN)
    kept, held = B.check_findings(rep.findings, bm_rep, tachy=True)
    check("beats at 120 bpm: a tachycardia finding of the family (over 100 held 17 beats), so the sustained "
          "tachycardia is kept, whatever rate the rate engine read",
          "sustained_tachycardia" in [f.kind for f in kept] and "tachy" in {f.family for f in bm_rep.findings},
          f"{[f.kind for f in bm_rep.findings]}")


# ------------------------------------------------------------------ the beats
def beat_tests():
    print("\nThe beats: placed and floored as the evaluation placed them\n")
    sec = 300.0
    true = rhythm([(70, 100), ("gap", 4.5), (45, 60), ("gap", 8.0), (90, 130)])
    true = true[true < sec - 1]
    x = ecg_at(sec, true, seed=3)
    n = len(x)
    full = _preprocess(x, FS)[0]
    worst = 0.0
    for c in range(3000, n - 3000, 997):
        pad = int(C.BEAT_CHECK_PAD_SEC * FS)
        seg = _preprocess(x[c - pad:c + pad + 1], FS)[0]
        ref = full[c - 18:c + 19]
        worst = max(worst, float(np.max(np.abs(seg[pad - 18:pad + 19] - ref)) / np.max(np.abs(ref))))
    check(f"the band-pass over {C.BEAT_CHECK_PAD_SEC:.0f} s either side equals the one over the whole recording",
          worst < 1e-12, f"largest relative difference {worst:.1e}")
    rng = np.random.default_rng(4)
    cen = np.concatenate([idx(true) + rng.integers(-15, 16, len(true)),                  # beats, centres off
                          rng.integers(0, n, 60)])                                        # and marks anywhere
    want = D.place_and_floor(x, np.sort(cen))
    got = B.place_and_floor(x, np.sort(cen))
    check("place_and_floor gives detector_compare.place_and_floor's beats (the evaluation's)",
          np.array_equal(got, want), f"{len(got)} beats")
    part = B.place_and_floor(x[20000:60000], np.sort(cen[(cen >= 23000) & (cen < 57000)]), x_start=20000)
    whole = want[(want >= 23000 - 18) & (want < 57000 + 18)]
    check("... and from a part of the signal (the app's buffer), the same beats there", np.array_equal(part, whole))

    print("\nThe beat track: the beat windows' beats, final as they come\n")
    windows = []
    for s in range(0, n - BLEN + 1, BSTRIDE):
        an = s not in (int(60 * FS), int(200 * FS))                       # two windows the gate fails
        inside = idx(true)[(idx(true) >= s) & (idx(true) < s + BLEN)]
        c = inside + rng.integers(-5, 6, len(inside))                    # each window sees each beat a bit apart
        c = c[(c >= s) & (c < s + BLEN)]
        c = c[rng.random(len(c)) > 0.03]                                 # and misses a few
        windows.append((s, an, np.sort(c)))
    found = sorted(int(v) for s, an, c in windows if an for v in c)
    kept, last = [], -np.inf
    for b in found:                                                      # beat_check_eval.beat_model_beats
        if b > last + C.BEAT_DEDUP_SEC * FS:
            kept.append(b)
            last = b
    want = D.place_and_floor(x, np.asarray(kept, np.int64))
    track, got, finals, spans = B.BeatTrack(), [], [], []
    for s, an, c in windows:
        u = track.add_window(x[:s + BLEN], s, an, c)
        got += u.beats.tolist()
        finals.append(u.final)
        spans += u.spans
        check_final = all(b < u.final for b in u.beats)
        if not check_final:
            break
    u = track.flush(x)
    got += u.beats.tolist()
    check("every beat window in turn, then the flush: the evaluation's beats, each once",
          np.array_equal(np.asarray(got, np.int64), want), f"{len(got)} beats")
    check("each update's beats are before its final sample, which is the window start + 10 s",
          check_final and finals == [s + BSTRIDE for s, _, _ in windows])
    check("the spans are the analysed windows", spans == [(s, s + BLEN) for s, an, _ in windows if an])
    t2 = B.BeatTrack()
    t2.add_window(x[:BLEN + BSTRIDE], BSTRIDE, True, [])
    try:
        t2.add_window(x[:BLEN], 0, True, [])
        bad = False
    except ValueError:
        bad = True
    check("a beat window out of order is refused", bad)
    try:
        B.BeatTrack().add_window(x[:BLEN], 0, True, [BLEN + 3])
        bad = False
    except ValueError:
        bad = True
    check("a beat centre outside its window is refused", bad)


# ------------------------------------------------------------------ missing samples (the app's gaps)
def missing_tests():
    print("\nMissing samples (NaN, the app's gaps): each measured run placed on its own\n")
    sec = 60.0
    true = rhythm([(70, sec)])
    true = true[true < sec - 1]
    clean = ecg_at(sec, true, seed=7)
    n = len(clean)
    half = int(LOCATE_MS / 1000.0 * FS)                                  # 18 samples
    beats = idx(true)
    rng = np.random.default_rng(8)
    cen = np.sort(beats + rng.integers(-15, 16, len(beats)))             # the beat model's centres, a bit off

    a0, b0 = int(30 * FS), int(32 * FS)                                  # 2 s of NaN after 30 s
    x = clean.copy()
    x[a0:b0] = np.nan
    c1 = cen[(cen < a0) | (cen >= b0)]
    whole = B.place_and_floor(x, c1)
    left = B.place_and_floor(x[:a0], c1[c1 < a0])
    right = B.place_and_floor(x[b0:], c1[c1 >= b0], x_start=b0)
    check("2 s of NaN after 30 s: the whole record gives the union of each side placed alone (with its x_start), "
          "beat for beat", left.size and right.size and np.array_equal(whole, np.union1d(left, right)),
          f"{left.size} + {right.size} beats")

    last = beats[beats < a0][-1]                                         # a NaN run 0.5 s after a stretch's last beat
    g0 = int(last + 0.5 * FS)
    g1 = g0 + int(2 * FS)
    y = clean.copy()
    y[g0:g1] = np.nan
    c2 = cen[(cen < g0) | (cen >= g1)]
    before = D.place_and_floor(y, c2)
    got = B.place_and_floor(y, c2)
    want = []
    for a, b in ((0, g0), (g1, n)):                                      # the band-pass maximum of each run
        seg = y[a:b]
        bp = np.abs(_preprocess(seg, FS)[0])
        r = np.unique([max(0, k - half) + int(np.argmax(bp[max(0, k - half):min(len(seg), k + half + 1)]))
                       for k in c2[(c2 >= a) & (c2 < b)] - a])
        want += (r[qrs_amplitudes_mv(seg, r, FS) > C.QRS_MIN_AMP_MV] + a).tolist()
    near = np.array([np.min(np.abs(c2 - r)) for r in got]) if got.size else np.array([])
    fault = before.size > 0 and bool(np.isin(before, c2 - half).all())
    check("the fault is gone: every R is the band-pass maximum of its own run, within 18 samples of its centre, "
          "none at centre - 18 where that maximum is not",
          fault and np.array_equal(got, np.asarray(want, np.int64)) and near.size and near.max() <= half,
          f"before, detector_compare.place_and_floor (the same algorithm): {np.isin(before, c2 - half).sum()} of "
          f"{before.size} R at centre - 18; now {got.size} R, {np.isin(got, c2 - half).sum()} at centre - 18")

    on = np.array([g0, (g0 + g1) // 2, g1 - 1])                          # the first, a middle and the last NaN
    got3 = B.place_and_floor(y, np.sort(np.concatenate([c2, on])))
    z = clean.copy()
    z[beats[10]] = np.nan                                                # one NaN on an R peak, real samples round it
    lone = B.place_and_floor(z, [beats[10]])
    check("a centre on a missing sample is dropped, never placed", np.array_equal(got3, got)
          and B.place_and_floor(y, on).size == 0 and lone.size == 0,
          "three in a NaN run; one on a single NaN at an R peak")

    check("with no missing sample, the old result: detector_compare.place_and_floor's beats on this record before "
          "its NaN", np.array_equal(B.place_and_floor(clean, cen), D.place_and_floor(clean, cen)),
          f"{cen.size} centres")


# ------------------------------------------------------------------ the decision layer
def layer_tests():
    print("\nThe decision layer: what is held, what is sent, and when\n")
    sec = 200.0
    n = int(sec * FS)
    normal = idx(rhythm([(70, sec)]))
    normal = normal[normal < n]

    # ours misses every other beat from 40 to 120 s: a false sustained bradycardia
    miss = normal[(normal >= 40 * FS) & (normal < 120 * FS)][::2]
    ours = np.setdiff1d(normal, miss)
    rep = ours_reports(ours, n)
    plain = in_order(rep)
    dl = DecisionLayer()
    app = drive(dl, rep, updates(normal, n))
    check("ours alone, as before: the false bradycardia is sent", "sustained_bradycardia" in kinds(plain))
    check("the beat model sees 70 bpm: the bradycardia is held, nothing sent", kinds(app) == [],
          f"{dl.report()['beat_check']}")
    check("... the held windows are counted", dl.report()["beat_check"]["held_brady"] > 0
          and dl.report()["beat_check"]["waiting"] == 0)

    slow = idx(rhythm([(70, 50), (34, 80), (70, 70)]))
    slow = slow[slow < n]
    rep = ours_reports(slow, n)
    plain = in_order(rep)
    app = drive(DecisionLayer(), rep, updates(slow, n))
    d = delays(app, "sustained_bradycardia")
    check("a true bradycardia the beat model sees too: sent, at the same window time as ours alone",
          sent(app) == sent(plain) and "sustained_bradycardia" in kinds(app), f"{sent(app)}")
    check("... 10 to 17.5 s after its window (delay_s)", d and all(10.0 <= v <= 17.5 for v in d), f"{d}")

    # the pause check on (DecisionConfig.beat_check_pause, off in the app since 15 Dec 2026): the rule as
    # measured, kept for a team that switches it on again
    # a false pause: ours misses 3 beats at 100 s
    gone = normal[(normal >= 100 * FS) & (normal < 103.2 * FS)]
    rep = ours_reports(np.setdiff1d(normal, gone), n)
    check("ours alone: a false pause", kinds(in_order(rep)) == ["pause"])
    held = drive(DecisionLayer(PAUSE_ON), rep, updates(normal, n))
    check("the beat model sees the beats: the pause is held", kinds(held) == [])
    paused = idx(rhythm([(70, 100), ("gap", 4.5), (70, 100)]))
    paused = paused[paused < n]
    rep = ours_reports(paused, n)
    app = drive(DecisionLayer(PAUSE_ON), rep, updates(paused, n))
    d = delays(app, "pause")
    check("a true 4.5 s pause the beat model sees too: sent once, 10 to 17.5 s after its window",
          kinds(app) == ["pause"] and sent(app) == sent(in_order(rep)) and all(10 <= v <= 17.5 for v in d), f"{d}")

    print("\nAsystole: never held, never waits (the pause check on)\n")
    flat = idx(rhythm([(70, 100), ("gap", 9.0), (70, 100)]))
    flat = flat[flat < n]
    rep = ours_reports(flat, n)
    plain = in_order(rep)
    app = drive(DecisionLayer(PAUSE_ON), rep, updates(flat, n))
    asy = [a for a in app if a.kind == "asystole"]
    t_plain = [t for t, k in sent(plain) if k == "asystole"]
    check("ours alone: the pause, then the asystole as the gap grows", kinds(plain) == ["pause", "asystole"],
          f"{sent(plain)}")
    check("with the check: the asystole once, at the same window time, sent when that window came (delay 0)",
          kinds(app) == ["asystole"] and [round(a.t, 3) for a in asy] == t_plain
          and asy[0].evidence["delay_s"] == 0.0)
    check("... the pause before it is not sent after it (the person was told the more urgent thing)",
          "pause" not in kinds(app))
    dl = DecisionLayer(PAUSE_ON)
    got_at = []
    for t, u in updates(flat, n):
        dl.on_beat_check(u)
        if t >= 60:
            break
    for t, r in sorted(rep.items()):
        out = dl.on_rate(t, r, usable=True, lead_off=False)
        got_at += [(t, a.kind, a.t) for a in out if a.kind == "asystole"]
    check("... it comes out of the on_rate call of its own window", got_at and got_at[0][0] == got_at[0][2],
          f"{got_at[:1]}")
    rep_fill = {t: r for t, r in rep.items()}
    app = drive(DecisionLayer(PAUSE_ON), rep_fill, updates(normal, n))       # the beat model 'sees' beats in the gap
    check("the beat model gives beats in the gap: asystole still sent (never held)",
          "asystole" in kinds(app) and [round(a.t, 3) for a in app if a.kind == "asystole"] == t_plain)

    two = idx(rhythm([(70, 50), ("gap", 8.0), (70, 60), ("gap", 8.0), (70, 90)]))
    two = two[two < n]
    rep = ours_reports(two, n)
    app = drive(DecisionLayer(PAUSE_ON), rep, updates(two, n))
    check("two asystoles a minute apart: two alerts, as ours alone gives",
          kinds(app) == ["asystole", "asystole"] and [s for s in sent(app)] == [s for s in sent(in_order(rep))
                                                                                if s[1] == "asystole"],
          f"{sent(app)}")

    # the told-twice case, built by hand: asystole told, then 6 waiting windows of pauses the check keeps
    asy_r = RateReport(findings=[Finding("asystole", "critical", 7.0)])
    pause_r = RateReport(findings=[Finding("pause", "warning", 4.0)])
    seq = {40 + 2.5 * i: (asy_r if i in (0, 7) else pause_r if 1 <= i <= 6 else RateReport()) for i in range(40)}
    gap_beats = np.array([], np.int64)                                # the beat model sees no beat: pauses kept
    plain = in_order(seq)
    dl = DecisionLayer(PAUSE_ON)
    out = []
    ups = updates(gap_beats, int(160 * FS))
    first = [u for t, u in ups if t <= 40]
    for u in first:
        out += dl.on_beat_check(u)
    rest = [(t, u) for t, u in ups if t > 40]
    out += drive(dl, seq, rest)
    check("ours alone: one asystole, the episode held open by the pauses", kinds(plain) == ["asystole"])
    check("with the check, the pauses still waiting when the second asystole comes: told twice (the documented "
          "worst case)", kinds(out) == ["asystole", "asystole"], f"{sent(out)}")
    seq_q = {t: (r if r is not pause_r else RateReport()) for t, r in seq.items()}
    out = []
    dl = DecisionLayer(PAUSE_ON)
    for u in first:
        out += dl.on_beat_check(u)
    out += drive(dl, seq_q, rest)
    check("... the same with no finding in between: two, as ours alone gives (a new episode)",
          kinds(out) == kinds(in_order(seq_q)) == ["asystole", "asystole"])
    seq_s = {t: (asy_r if 40 <= t <= 57.5 else RateReport()) for t, r in seq.items()}
    out = []
    dl = DecisionLayer(PAUSE_ON)
    for u in first:
        out += dl.on_beat_check(u)
    out += drive(dl, seq_s, rest)
    check("asystole in 8 windows in a row: told once", kinds(out) == ["asystole"])

    print("\nWhat the check does not touch, and its limits\n")
    tachy = RateReport(findings=[Finding("sustained_tachycardia", "critical", 190)])
    rep = {40 + 2.5 * i: (tachy if 10 <= i < 20 else RateReport()) for i in range(40)}
    got = {}
    for on in (False, True):
        dl = DecisionLayer(DecisionConfig(beat_check_tachy=on))
        for t, u in updates(normal, n):
            if t > 40:
                break
            dl.on_beat_check(u)
        got[on] = []
        for t, r in sorted(rep.items()):
            new = dl.on_rate(t, r, usable=True, lead_off=False)
            got[on] += [(t, a.t, a.kind, a.evidence.get("delay_s")) for a in new]
    g = got[False]
    check("the tachycardia check off: sustained tachycardia sent from its own window's call, never waits",
          g and g[0][0] == g[0][1] and g[0][2] == "sustained_tachycardia" and g[0][3] is None, f"{g}")
    g = got[True]
    check("on, the beat model stalled at 40 s: the tachycardia goes out unchecked, BEAT_CHECK_MAX_WAIT_SEC after "
          "its window, at its window's time", g and g[0][2] == "sustained_tachycardia" and g[0][1] == got[False][0][1]
          and g[0][3] == C.BEAT_CHECK_MAX_WAIT_SEC and g[0][0] - g[0][1] == C.BEAT_CHECK_MAX_WAIT_SEC, f"{g[:1]}")

    miss = normal[(normal >= 40 * FS) & (normal < 120 * FS)][::2]
    rep = ours_reports(np.setdiff1d(normal, miss), n)
    one = drive(DecisionLayer(), rep, updates(normal, n, analysed=lambda s: s != int(80 * FS)))
    check("one beat window the gate failed: its neighbours still cover every sample (20 s every 10 s), held",
          kinds(one) == [])
    dl = DecisionLayer()
    holes = drive(dl, rep, updates(normal, n, analysed=lambda s: s not in (int(80 * FS), int(90 * FS))))
    check("two in a row: the rate windows over the hole keep their finding (sent unchecked)",
          "sustained_bradycardia" in kinds(holes) and dl.report()["beat_check"]["unchecked"] > 4)
    dl = DecisionLayer()
    stalled = drive(dl, rep, updates(normal, n, stop=int(70 * FS)), flush=False)
    d = delays(stalled, "sustained_bradycardia")
    check("the beat model stops at 90 s: later windows go out unchecked, none waits over 20 s",
          "sustained_bradycardia" in kinds(stalled) and d and max(d) <= C.BEAT_CHECK_MAX_WAIT_SEC
          and dl.report()["beat_check"]["unchecked"] > 0, f"{d}")
    a1 = drive(DecisionLayer(), rep, updates(normal, n, analysed=lambda s: s != int(80 * FS)), beat_first=True)
    a2 = drive(DecisionLayer(), rep, updates(normal, n, analysed=lambda s: s != int(80 * FS)), beat_first=False)
    check("the beat window before or after the rate window of the same time: the same alerts", sent(a1) == sent(a2))
    off = DecisionLayer(DecisionConfig(beat_check=False))
    a3 = drive(off, rep, updates(normal, n))
    check("the check switched off (config): on_beat_check is ignored, every alert as ours alone",
          sent(a3) == sent(in_order(rep)) and off.report()["beat_check"]["checked"] == 0)
    dl = DecisionLayer()
    a4 = drive(dl, rep, updates(normal, n), flush=False)
    w = dl.report()["beat_check"]["waiting"]
    a4 += dl.flush()
    check("at the end of a session flush() decides what still waits",
          w > 0 and dl.report()["beat_check"]["waiting"] == 0, f"{w} waiting before")
    before = DecisionLayer()
    plain_first = []
    for t, r in sorted(rep.items()):
        plain_first += before.on_rate(t, r, usable=True, lead_off=False)
    check("no beat window ever sent: decided at once, as before the check", sent(plain_first) == sent(in_order(rep)))


# ------------------------------------------------------------------ the pause check off (the app since 15 Dec 2026)
def family_alerts(alerts, families) -> list:
    """(t, kind, severity, delay_s) of the alerts of these families (eval_rules_holter.FAMILY_OF), in order."""
    return [(round(a.t, 3), a.kind, a.severity, a.evidence.get("delay_s")) for a in alerts
            if FAMILY_OF.get(a.kind) in families]


def mixed_stream(rng, n_windows: int) -> dict:
    """Random rate windows, every 2.5 s from 40 s: runs of pause, asystole, bradycardia and tachycardia findings."""
    pool = [[Finding("pause", "warning", 4.0)], [Finding("asystole", "critical", 7.0)],
            [Finding("sustained_bradycardia", "warning", 36.0)], [Finding("profound_bradycardia", "critical", 28.0)],
            [Finding("pause", "warning", 4.5), Finding("sustained_bradycardia", "warning", 35.0)],
            [Finding("sustained_tachycardia", "critical", 190.0)]]
    out, i = {}, 0
    while i < n_windows:
        found = pool[int(rng.integers(0, len(pool)))] if rng.random() < 0.6 else []
        for _ in range(int(rng.integers(1, 12))):
            out[40 + 2.5 * i] = RateReport(findings=list(found))
            i += 1
    return out


def mixed_beats(rng, sec: float) -> np.ndarray:
    """The beat model's beats for a mixed stream: runs at 70, 34 and 190 bpm with 4 s and 8 s gaps."""
    parts, t = [], 0.0
    while t < sec:
        a = [(70, 20.0), (34, 35.0), (190, 35.0), ("gap", 4.0), ("gap", 8.0)][int(rng.integers(0, 5))]
        parts.append(a)
        t += a[1]
    b = idx(rhythm(parts))
    return b[b < int(sec * FS)]


def pause_off_tests():
    print("\nThe pause check off (config.BEAT_CHECK_PAUSE, the app since 15 Dec 2026): pauses decided at once\n")
    check("off as imported", C.BEAT_CHECK_PAUSE is False and DecisionConfig().beat_check_pause is False)
    sec = 200.0
    n = int(sec * FS)
    normal = idx(rhythm([(70, sec)]))
    normal = normal[normal < n]

    gone = normal[(normal >= 100 * FS) & (normal < 103.2 * FS)]
    rep = ours_reports(np.setdiff1d(normal, gone), n)
    dl = DecisionLayer()
    app = drive(dl, rep, updates(normal, n))
    check("a pause the beat model has beats in: sent, as ours alone (the check does not hold it)",
          sent(app) == sent(in_order(rep)) and kinds(app) == ["pause"], f"{sent(app)}")
    check("... decided when its window came: no delay_s", delays(app, "pause") == [None], f"{delays(app, 'pause')}")
    check("... no pause held", dl.report()["beat_check"]["held_pause"] == 0)
    held = drive(DecisionLayer(PAUSE_ON), rep, updates(normal, n))
    check("with the check on (PAUSE_ON): the same pause is held", kinds(held) == [])

    paused = idx(rhythm([(70, 100), ("gap", 4.5), (70, 100)]))
    paused = paused[paused < n]
    rep = ours_reports(paused, n)
    k = int(np.argmax(np.diff(paused)))
    wave = np.sort(np.append(paused, (paused[k] + paused[k + 1]) // 2))      # a P wave counted in the gap
    app = drive(DecisionLayer(), rep, updates(wave, n))
    check("a real 4.5 s pause with one wave in it the beat model counts (as a P wave): sent",
          kinds(app) == ["pause"] and sent(app) == sent(in_order(rep)), f"{sent(app)}")
    held = drive(DecisionLayer(PAUSE_ON), rep, updates(wave, n))
    check("... with the check on, held (why it is off)", kinds(held) == [])

    flat = idx(rhythm([(70, 100), ("gap", 9.0), (70, 100)]))
    flat = flat[flat < n]
    rep = ours_reports(flat, n)
    app = drive(DecisionLayer(), rep, updates(flat, n))
    check("a 9 s gap: the pause, then the asystole as the gap grows, as ours alone",
          kinds(app) == ["pause", "asystole"] and sent(app) == sent(in_order(rep)), f"{sent(app)}")
    check("... both from their own window's call (no delay_s)", delays(app, "pause") == [None]
          and delays(app, "asystole") == [None])

    miss = normal[(normal >= 40 * FS) & (normal < 120 * FS)][::2]
    rep = ours_reports(np.setdiff1d(normal, miss), n)
    check("bradycardia keeps the check: the false one held", kinds(drive(DecisionLayer(), rep, updates(normal, n)))
          == [])
    slow = idx(rhythm([(70, 50), (34, 80), (70, 70)]))
    slow = slow[slow < n]
    rep = ours_reports(slow, n)
    app = drive(DecisionLayer(), rep, updates(slow, n))
    d = delays(app, "sustained_bradycardia")
    check("... the true one sent, 10 to 17.5 s after its window", "sustained_bradycardia" in kinds(app)
          and d and all(10.0 <= v <= 17.5 for v in d), f"{d}")

    rng = np.random.default_rng(15)
    same_abs = same_rest = True
    differ = 0
    for k in range(60):
        seq = mixed_stream(rng, 70)
        bm = mixed_beats(rng, 230.0)
        ups = updates(bm, int(230.0 * FS))
        new, old = drive(DecisionLayer(), seq, ups), drive(DecisionLayer(PAUSE_ON), seq, ups)
        off = drive(DecisionLayer(DecisionConfig(beat_check=False)), seq, ups)
        same_abs &= family_alerts(new, ("absence",)) == family_alerts(off, ("absence",))
        same_rest &= family_alerts(new, ("brady", "tachy")) == family_alerts(old, ("brady", "tachy"))
        differ += family_alerts(new, ("absence",)) != family_alerts(old, ("absence",))
    check("60 mixed streams: every pause and asystole alert as with the check off (t, kind, severity, delay)",
          same_abs)
    check("... every bradycardia and tachycardia alert as with the pause check on (t, kind, severity, delay)",
          same_rest)
    check("... and the pause alerts differ from the pause check on's in some streams (the test sees a change)",
          differ > 0, f"{differ} of 60")


# ------------------------------------------------------------------ the tachycardia check
def t_waves(beats, lo_s: float, hi_s: float, after_s: float = 0.30) -> np.ndarray:
    """The beats with a T wave counted after each one from lo_s to hi_s: the false tachycardia
    experiments/tachy_false_why.py found (beats on top of the real ones)."""
    b = np.asarray(beats, np.int64)
    extra = b[(b >= lo_s * FS) & (b < hi_s * FS)] + int(round(after_s * FS))
    return np.union1d(b, extra)


def tachy_tests():
    print("\nThe tachycardia check (DecisionConfig.beat_check_tachy, config.BEAT_CHECK_TACHY)\n")
    check("on as imported", C.BEAT_CHECK_TACHY is True and DecisionConfig().beat_check_tachy is True)
    sec = 200.0
    n = int(sec * FS)
    every = np.ones(n, bool)
    calm = idx(rhythm([(95, sec)]))
    calm = calm[calm < n]
    rep = ours_reports(t_waves(calm, 40, 120), n)
    plain = in_order(rep)
    check("ours alone: the T waves counted give a false sustained tachycardia",
          kinds(plain) == ["sustained_tachycardia"], f"{sent(plain)}")
    dl = DecisionLayer()
    app = drive(dl, rep, updates(calm, n))
    bc = dl.report()["beat_check"]
    check("the beat model sees 95 bpm: the tachycardia is held, nothing sent", kinds(app) == [], f"{sent(app)}")
    check("... the held windows are counted (held_tachy)", bc["held_tachy"] > 0 and bc["waiting"] == 0, f"{bc}")
    check("... as tachy_check_eval's rule gives it", sent(app) == sent(in_order(rep, calm, every, TC.tachy_checked)))
    off = drive(DecisionLayer(DecisionConfig(beat_check_tachy=False)), rep, updates(calm, n))
    check("the tachycardia check off: sent, as ours alone", sent(off) == sent(plain))

    fast = idx(rhythm([(80, 50), (190, 70), (80, 80)]))
    fast = fast[fast < n]
    rep = ours_reports(fast, n)
    plain = in_order(rep)
    app = drive(DecisionLayer(), rep, updates(fast, n))
    d = delays(app, "sustained_tachycardia")
    check("a true tachycardia the beat model sees too: sent, at the same window time as ours alone",
          sent(app) == sent(plain) and "sustained_tachycardia" in kinds(app), f"{sent(app)}")
    check("... 10 to 17.5 s after its window (delay_s), as brady and pause", d and all(10 <= v <= 17.5 for v in d),
          f"{d}")

    rep = ours_reports(t_waves(calm, 40, 120), n)
    dl = DecisionLayer()
    holes = drive(dl, rep, updates(calm, n, analysed=lambda s: s not in (int(80 * FS), int(90 * FS))))
    check("two beat windows in a row the gate failed: the rate windows over the hole keep their finding, the "
          "false tachycardia is sent unchecked (UNSURE sends)",
          kinds(holes) == ["sustained_tachycardia"] and holes[0].t > 90 and dl.report()["beat_check"]["unchecked"] > 4,
          f"{sent(holes)}")

    print("\nA fast-narrow event while a sustained tachycardia waits for the check\n")
    rep = ours_reports(fast, n)
    t_alert = sent(in_order(rep))[0][0]
    ups = updates(fast, n)
    ev = sorted([(t, 0, "b", u) for t, u in ups] + [(t, 1, "r", r) for t, r in rep.items()], key=lambda e: e[:2])
    event = SimpleNamespace(kind="alert", t=t_alert + STEP / FS, info={"bpm": 190.0})
    out = {}
    for on in (True, False):
        dl, got = DecisionLayer(DecisionConfig(beat_check_tachy=on)), []
        for t, _, kind, p in ev:
            if t > event.t:
                break
            got += dl.on_beat_check(p) if kind == "b" else dl.on_rate(t, p, usable=True, lead_off=False)
        fn = dl.on_fast_narrow([event], usable=True, lead_off=False)
        for t, _, kind, p in ev:
            if t > event.t:
                got += dl.on_beat_check(p) if kind == "b" else dl.on_rate(t, p, usable=True, lead_off=False)
        out[on] = (kinds(fn), dl.fast_narrow_log[-1][2], kinds(got + dl.flush()))
    check("check off: the tachycardia alert is out, the event is entered under it",
          out[False][:2] == ([], "entered: rate alert open") and out[False][2] == ["sustained_tachycardia"],
          f"{out[False]}")
    check("check on: the tachycardia alert still waits, the event is sent (UNSURE sends); the tachycardia alert "
          "follows, so both go out for one episode",
          out[True][:2] == (["fast_narrow"], "sent") and out[True][2] == ["sustained_tachycardia"], f"{out[True]}")


# ------------------------------------------------------------------ the whole chain against the evaluated rule
def brady_parts(rng, sec: float) -> list:
    """Normal, slow and very slow stretches, pauses and gaps over an asystole's length."""
    parts, tot = [], 0.0
    while tot < sec - 20:
        r = rng.random()
        part = ((70.0, rng.uniform(20, 60)) if r < 0.5 else (34.0, rng.uniform(32, 60)) if r < 0.62 else
                (28.0, rng.uniform(32, 50)) if r < 0.72 else ("gap", rng.uniform(3.3, 5.8)) if r < 0.86 else
                ("gap", rng.uniform(6.3, 10.0)))
        parts.append(part)
        tot += part[1]
    return parts


def brady_ours(rng, tb, sec: float) -> np.ndarray:
    """Ours misses beats in bursts, and every other beat for a while."""
    ours = tb.copy()
    for _ in range(8):
        k = int(rng.integers(0, len(ours) - 8))
        ours = np.delete(ours, range(k, k + int(rng.integers(2, 6))))
    for _ in range(2):
        a = float(rng.uniform(60, sec - 120))
        sel = np.flatnonzero((ours >= a * FS) & (ours < (a + 70) * FS))[::2]
        ours = np.delete(ours, sel)
    return ours


def tachy_parts(rng, sec: float) -> list:
    """Normal and slow stretches, true fast ones (130 and 190 bpm) and pauses."""
    parts, tot = [], 0.0
    while tot < sec - 20:
        r = rng.random()
        part = ((70.0, rng.uniform(20, 60)) if r < 0.3 else (95.0, rng.uniform(40, 90)) if r < 0.55 else
                (190.0, rng.uniform(32, 70)) if r < 0.7 else (130.0, rng.uniform(30, 60)) if r < 0.82 else
                (34.0, rng.uniform(32, 50)) if r < 0.92 else ("gap", rng.uniform(3.3, 5.8)))
        parts.append(part)
        tot += part[1]
    return parts


def tachy_ours(rng, tb, sec: float) -> np.ndarray:
    """Ours counts the T waves for a while (where the next beat is over 0.5 s away), three times, and misses beats in
    bursts."""
    ours = tb.copy()
    for _ in range(3):
        a = float(rng.uniform(40, sec - 120))
        b = tb[(tb >= a * FS) & (tb < (a + 80) * FS)]
        far = b[:-1][np.diff(b) > 0.5 * FS]
        ours = np.union1d(ours, far + int(round(0.30 * FS)))
    for _ in range(4):
        k = int(rng.integers(0, len(ours) - 8))
        ours = np.delete(ours, range(k, k + int(rng.integers(2, 6))))
    return ours


def chain(seed0: int, parts_of, ours_of, rule, records: int = 6, sec: float = 900.0) -> dict:
    """Random records: the rule as evaluated (beat_check_eval.beat_model_beats's beats and cover, each window
    checked by rule, then alert_run's order) against the app (beat windows -> BeatTrack -> DecisionLayer, every
    input as it comes), and ours alone. What differs, sorted into the documented differences and the rest."""
    st = {"total": 0, "same": 0, "pause_told": 0, "extra_asy": 0, "late": 0, "worst": 0.0, "exact": True,
          "rule": [], "plain": []}
    for seed in range(records):
        rng = np.random.default_rng(seed0 + seed)
        true = rhythm(parts_of(rng, sec))
        true = true[true < sec - 1]
        x = ecg_at(sec, true, seed=seed)
        n = len(x)
        tb = idx(true)
        ours = ours_of(rng, tb, sec)
        seen = tb[rng.random(len(tb)) > 0.02]              # the beat model misses a few
        windows = []
        for s in range(0, n - BLEN + 1, BSTRIDE):
            inside = seen[(seen >= s) & (seen < s + BLEN)]
            c = inside + rng.integers(-5, 6, len(inside))
            windows.append((s, bool(rng.random() > 0.05), np.sort(c[(c >= s) & (c < s + BLEN)])))
        reports = ours_reports(ours, n)
        found = sorted(int(v) for s, an, c in windows if an for v in c)
        kept, last = [], -np.inf
        for b in found:
            if b > last + C.BEAT_DEDUP_SEC * FS:
                kept.append(b)
                last = b
        bm = D.place_and_floor(x, np.asarray(kept, np.int64))
        covered = np.zeros(n, bool)
        for s, an, _ in windows:
            if an:
                covered[s:s + BLEN] = True
        want = in_order(reports, bm, covered, rule)
        st["rule"] += kinds(want)
        st["plain"] += kinds(in_order(reports, bm, covered))
        track, dl, got = B.BeatTrack(), DecisionLayer(PAUSE_ON), []      # the rule as evaluated holds pauses
        ev = sorted([((s + BLEN) / FS, 0, ("b", s, an, c)) for s, an, c in windows]
                    + [(t, 1, ("r", r)) for t, r in reports.items()], key=lambda e: (e[0], e[1]))
        for t, _, p in ev:
            if p[0] == "b":
                got += dl.on_beat_check(track.add_window(x[:p[1] + BLEN], p[1], p[2], p[3]))
            else:
                got += dl.on_rate(t, p[1], usable=True, lead_off=False)
        got += dl.on_beat_check(track.flush(x)) + dl.flush()
        w, g = sent(want), sent(got)
        st["total"] += len(w)
        st["same"] += len(set(w) & set(g))
        asy_sent = [a.t for a in got if a.kind == "asystole"]
        for t, k in set(w) - set(g):
            if k == "pause" and any(t <= ta <= t + C.BEAT_CHECK_MAX_WAIT_SEC for ta in asy_sent):
                st["pause_told"] += 1
            else:
                st["exact"] = False
                print(f"    seed {seed0 + seed}: the rule sends {k} at {t}, the app does not")
        for t, k in set(g) - set(w):
            if k == "asystole":
                st["extra_asy"] += 1
            else:
                st["exact"] = False
                print(f"    seed {seed0 + seed}: the app sends {k} at {t}, the rule does not")
        st["late"] += sum(a.kind == "asystole" and a.evidence.get("delay_s") != 0.0 for a in got)
        st["worst"] = max([st["worst"]] + [a.evidence.get("delay_s", 0.0) for a in got if a.kind != "asystole"])
        st["exact"] &= not [t for t, k in w if k == "asystole" and (t, k) not in set(g)]
    return st


def chain_tests():
    print("\nThe whole chain (beat windows -> beat track -> decision layer) against the rule as evaluated\n")
    st = chain(100, brady_parts, brady_ours, BC.checked)
    check("6 random 15-minute records: every alert the rule sends, the app sends at the same window time, except "
          "a pause right before an asystole already sent", st["exact"],
          f"{st['same']} of {st['total']} the same; {st['pause_told']} such pauses")
    check("every asystole sent when its window came (delay 0)", not st["late"])
    check("no alert waited longer than BEAT_CHECK_MAX_WAIT_SEC", st["worst"] <= C.BEAT_CHECK_MAX_WAIT_SEC,
          f"longest {st['worst']:.1f} s")
    print(f"  (reported: {st['extra_asy']} asystole alerts sent twice in an episode, the documented worst case)")

    print("\n... with the tachycardia check, against tachy_check_eval's rule (T waves counted, true fast runs)\n")
    st = chain(200, tachy_parts, tachy_ours, TC.tachy_checked)
    rule, plain = st["rule"].count("sustained_tachycardia"), st["plain"].count("sustained_tachycardia")
    check("6 random 15-minute records: every alert the rule sends, the app sends at the same window time, except "
          "a pause right before an asystole already sent", st["exact"],
          f"{st['same']} of {st['total']} the same; {st['pause_told']} such pauses")
    check("... the records hold both: true tachycardia alerts sent, and false ones the check held",
          0 < rule < plain, f"sustained tachycardia alerts: {plain} without the tachycardia check, {rule} with it")
    check("every asystole sent when its window came (delay 0); no alert waited longer than BEAT_CHECK_MAX_WAIT_SEC",
          not st["late"] and st["worst"] <= C.BEAT_CHECK_MAX_WAIT_SEC, f"longest {st['worst']:.1f} s")


def main() -> int:
    rule_tests()
    beat_tests()
    missing_tests()
    layer_tests()
    pause_off_tests()
    tachy_tests()
    chain_tests()
    print("\n" + ("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
