"""The beat model's check before brady and pause alerts (rules/beat_check.py, DecisionLayer.on_beat_check).

These are the cases the Dart port in the app must reproduce. No model and no data: beats and signals are built
here; the evaluation's own functions (experiments/beat_check_eval.py, detector_compare.py) are the reference.

    python tests/test_beat_check.py
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))

import beat_check_eval as BC  # noqa: E402
import detector_compare as D  # noqa: E402

from munji_ai import config as C  # noqa: E402
from munji_ai.decision.decision_layer import DecisionConfig, DecisionLayer  # noqa: E402
from munji_ai.eval.eval_rules_holter import reference_report  # noqa: E402
from munji_ai.rules import beat_check as B  # noqa: E402
from munji_ai.rules.qrs_detect import _preprocess  # noqa: E402
from munji_ai.rules.rate_engine import Finding, RateReport  # noqa: E402

FS = C.TARGET_FS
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


def in_order(reports, bm=None, covered=None) -> list:
    """The evaluated rule: every window checked (beat_check_eval.checked) where covered whole, then the decision
    layer in window order, nothing waiting (beat_check_eval.alert_run)."""
    dl = DecisionLayer(DecisionConfig(beat_check=False))
    out = []
    for t, rep in sorted(reports.items()):
        end = int(round(t * FS))
        if bm is not None and covered[end - WIN:end].all():
            rep = BC.checked(rep, reference_report(bm, end - WIN, end), False)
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
    rep = RateReport(findings=[Finding("sustained_bradycardia", "critical", 35), Finding("pause", "warning", 4),
                               Finding("asystole", "critical", 8), Finding("sustained_tachycardia", "critical", 190)])
    kept, held = B.check_findings(rep.findings, RateReport(bpm=70))
    check("beats at a normal rate: brady and pause held; asystole and tachycardia kept",
          [f.kind for f in kept] == ["asystole", "sustained_tachycardia"]
          and [f.kind for f in held] == ["sustained_bradycardia", "pause"])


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

    # a false pause: ours misses 3 beats at 100 s
    gone = normal[(normal >= 100 * FS) & (normal < 103.2 * FS)]
    rep = ours_reports(np.setdiff1d(normal, gone), n)
    check("ours alone: a false pause", kinds(in_order(rep)) == ["pause"])
    held = drive(DecisionLayer(), rep, updates(normal, n))
    check("the beat model sees the beats: the pause is held", kinds(held) == [])
    paused = idx(rhythm([(70, 100), ("gap", 4.5), (70, 100)]))
    paused = paused[paused < n]
    rep = ours_reports(paused, n)
    app = drive(DecisionLayer(), rep, updates(paused, n))
    d = delays(app, "pause")
    check("a true 4.5 s pause the beat model sees too: sent once, 10 to 17.5 s after its window",
          kinds(app) == ["pause"] and sent(app) == sent(in_order(rep)) and all(10 <= v <= 17.5 for v in d), f"{d}")

    print("\nAsystole: never held, never waits\n")
    flat = idx(rhythm([(70, 100), ("gap", 9.0), (70, 100)]))
    flat = flat[flat < n]
    rep = ours_reports(flat, n)
    plain = in_order(rep)
    app = drive(DecisionLayer(), rep, updates(flat, n))
    asy = [a for a in app if a.kind == "asystole"]
    t_plain = [t for t, k in sent(plain) if k == "asystole"]
    check("ours alone: the pause, then the asystole as the gap grows", kinds(plain) == ["pause", "asystole"],
          f"{sent(plain)}")
    check("with the check: the asystole once, at the same window time, sent when that window came (delay 0)",
          kinds(app) == ["asystole"] and [round(a.t, 3) for a in asy] == t_plain
          and asy[0].evidence["delay_s"] == 0.0)
    check("... the pause before it is not sent after it (the person was told the more urgent thing)",
          "pause" not in kinds(app))
    dl = DecisionLayer()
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
    app = drive(DecisionLayer(), rep_fill, updates(normal, n))       # the beat model 'sees' beats in the gap
    check("the beat model gives beats in the gap: asystole still sent (never held)",
          "asystole" in kinds(app) and [round(a.t, 3) for a in app if a.kind == "asystole"] == t_plain)

    two = idx(rhythm([(70, 50), ("gap", 8.0), (70, 60), ("gap", 8.0), (70, 90)]))
    two = two[two < n]
    rep = ours_reports(two, n)
    app = drive(DecisionLayer(), rep, updates(two, n))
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
    dl = DecisionLayer()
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
    dl = DecisionLayer()
    for u in first:
        out += dl.on_beat_check(u)
    out += drive(dl, seq_q, rest)
    check("... the same with no finding in between: two, as ours alone gives (a new episode)",
          kinds(out) == kinds(in_order(seq_q)) == ["asystole", "asystole"])
    seq_s = {t: (asy_r if 40 <= t <= 57.5 else RateReport()) for t, r in seq.items()}
    out = []
    dl = DecisionLayer()
    for u in first:
        out += dl.on_beat_check(u)
    out += drive(dl, seq_s, rest)
    check("asystole in 8 windows in a row: told once", kinds(out) == ["asystole"])

    print("\nWhat the check does not touch, and its limits\n")
    tachy = RateReport(findings=[Finding("sustained_tachycardia", "critical", 190)])
    rep = {40 + 2.5 * i: (tachy if 10 <= i < 20 else RateReport()) for i in range(40)}
    dl = DecisionLayer()
    for t, u in updates(normal, n):
        if t > 40:
            break
        dl.on_beat_check(u)
    got = []
    for t, r in sorted(rep.items()):
        got += [(t, a.t, a.kind, "delay_s" in a.evidence) for a in dl.on_rate(t, r, usable=True, lead_off=False)]
    check("sustained tachycardia: sent from its own window's call, never waits", got and got[0][0] == got[0][1]
          and got[0][2] == "sustained_tachycardia" and not got[0][3], f"{got}")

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


# ------------------------------------------------------------------ the whole chain against the evaluated rule
def chain_tests():
    print("\nThe whole chain (beat windows -> beat track -> decision layer) against the rule as evaluated\n")
    total, same_n, pause_told, extra_asy, late, worst_delay = 0, 0, 0, 0, [], 0.0
    exact = True
    for seed in range(6):
        rng = np.random.default_rng(100 + seed)
        sec = 900.0
        parts, tot = [], 0.0
        while tot < sec - 20:
            r = rng.random()
            part = ((70.0, rng.uniform(20, 60)) if r < 0.5 else (34.0, rng.uniform(32, 60)) if r < 0.62 else
                    (28.0, rng.uniform(32, 50)) if r < 0.72 else ("gap", rng.uniform(3.3, 5.8)) if r < 0.86 else
                    ("gap", rng.uniform(6.3, 10.0)))
            parts.append(part)
            tot += part[1]
        true = rhythm(parts)
        true = true[true < sec - 1]
        x = ecg_at(sec, true, seed=seed)
        n = len(x)
        tb = idx(true)
        ours = tb.copy()                                   # ours misses beats in bursts, and every other for a while
        for _ in range(8):
            k = int(rng.integers(0, len(ours) - 8))
            ours = np.delete(ours, range(k, k + int(rng.integers(2, 6))))
        for _ in range(2):
            a = float(rng.uniform(60, sec - 120))
            sel = np.flatnonzero((ours >= a * FS) & (ours < (a + 70) * FS))[::2]
            ours = np.delete(ours, sel)
        seen = tb[rng.random(len(tb)) > 0.02]              # the beat model misses a few
        windows = []
        for s in range(0, n - BLEN + 1, BSTRIDE):
            inside = seen[(seen >= s) & (seen < s + BLEN)]
            c = inside + rng.integers(-5, 6, len(inside))
            windows.append((s, bool(rng.random() > 0.05), np.sort(c[(c >= s) & (c < s + BLEN)])))
        reports = ours_reports(ours, n)
        # the rule as evaluated: beat_check_eval.beat_model_beats's beats and cover, then alert_run's order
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
        want = in_order(reports, bm, covered)
        # the app: a beat track and the decision layer, every input as it comes
        track, dl, got = B.BeatTrack(), DecisionLayer(), []
        ev = sorted([((s + BLEN) / FS, 0, ("b", s, an, c)) for s, an, c in windows]
                    + [(t, 1, ("r", r)) for t, r in reports.items()], key=lambda e: (e[0], e[1]))
        for t, _, p in ev:
            if p[0] == "b":
                got += dl.on_beat_check(track.add_window(x[:p[1] + BLEN], p[1], p[2], p[3]))
            else:
                got += dl.on_rate(t, p[1], usable=True, lead_off=False)
        got += dl.on_beat_check(track.flush(x)) + dl.flush()
        w, g = sent(want), sent(got)
        total += len(w)
        same_n += len(set(w) & set(g))
        asy_sent = [a.t for a in got if a.kind == "asystole"]
        for t, k in set(w) - set(g):
            if k == "pause" and any(t <= ta <= t + C.BEAT_CHECK_MAX_WAIT_SEC for ta in asy_sent):
                pause_told += 1
            else:
                exact = False
                print(f"    seed {seed}: the rule sends {k} at {t}, the app does not")
        for t, k in set(g) - set(w):
            if k == "asystole":
                extra_asy += 1
            else:
                exact = False
                print(f"    seed {seed}: the app sends {k} at {t}, the rule does not")
        late += [a for a in got if a.kind == "asystole" and a.evidence.get("delay_s") != 0.0]
        worst_delay = max([worst_delay] + [a.evidence.get("delay_s", 0.0) for a in got if a.kind != "asystole"])
        missing_asy = [t for t, k in w if k == "asystole" and (t, k) not in set(g)]
        exact &= not missing_asy
    check("6 random 15-minute records: every alert the rule sends, the app sends at the same window time, except "
          "a pause right before an asystole already sent", exact,
          f"{same_n} of {total} the same; {pause_told} such pauses")
    check("every asystole sent when its window came (delay 0)", not late)
    check("no alert waited longer than BEAT_CHECK_MAX_WAIT_SEC", worst_delay <= C.BEAT_CHECK_MAX_WAIT_SEC,
          f"longest {worst_delay:.1f} s")
    print(f"  (reported: {extra_asy} asystole alerts sent twice in an episode, the documented worst case)")


def main() -> int:
    rule_tests()
    beat_tests()
    layer_tests()
    chain_tests()
    print("\n" + ("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
