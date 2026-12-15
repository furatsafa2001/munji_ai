"""Window agreement before a pause or bradycardia alert (config.RATE_VOTE, DecisionConfig.rate_vote), one rule per
check. These are the cases the Dart port must reproduce if the switch goes on.

    python tests/test_rate_vote.py
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from munji_ai import config as C  # noqa: E402
from munji_ai.decision.decision_layer import DecisionConfig, DecisionLayer  # noqa: E402
from munji_ai.rules.beat_check import BeatUpdate  # noqa: E402
from munji_ai.rules.rate_engine import Finding, RateReport  # noqa: E402

ok = True
STRIDE = C.RULES_STRIDE_SEC
FS = C.TARGET_FS
EMPTY = np.array([], np.int64)


def check(name, cond, detail=""):
    global ok
    ok = ok and bool(cond)
    print(f"  {'PASS' if cond else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))


def rate(*findings):
    return RateReport(findings=list(findings))


def pause():
    return Finding("pause", "warning", 4.0)


def asystole():
    return Finding("asystole", "critical", 7.0)


def sustained():
    return Finding("sustained_bradycardia", "critical", 35.0)


def profound():
    return Finding("profound_bradycardia", "critical", 28.0)


def tachy():
    return Finding("sustained_tachycardia", "critical", 190.0)


def layer(rule=(3, 4), pause=False):
    """pause: the beat check holds pauses too (DecisionConfig.beat_check_pause; off in the app since 15 Dec 2026)."""
    return DecisionLayer(DecisionConfig(rate_vote=rule, beat_check_pause=pause))


def run(dl, windows, t0=40.0):
    """Feed windows [(report, kwargs for on_rate)] every stride from t0: [(t, kind)] of the rate alerts."""
    out = []
    for i, (r, kw) in enumerate(windows):
        out += [(a.t, a.kind) for a in dl.on_rate(t0 + i * STRIDE, r, **{"lead_off": False, **kw})]
    return out


def w(*findings, **kw):
    return rate(*findings), kw


def switch_tests() -> None:
    print("\nThe switch\n")
    check("off as imported: config.RATE_VOTE is False, a new config has no rule",
          C.RATE_VOTE is False and DecisionConfig().rate_vote is None)
    keep = C.RATE_VOTE
    try:
        C.RATE_VOTE = True
        on = DecisionConfig().rate_vote
    finally:
        C.RATE_VOTE = keep
    check("set at run time, it holds for a config made after it: config.RATE_VOTE_RULE",
          on == tuple(C.RATE_VOTE_RULE) == (3, 4), str(on))
    check("a layer made after the switch is put back has no rule again", DecisionLayer().cfg.rate_vote is None)


def rule_tests() -> None:
    print("\nThe vote, 3 of the last 4 windows\n")
    got = run(DecisionLayer(DecisionConfig(rate_vote=None)), [w(pause()), w(), w(), w()])
    check("off: one window with a pause sends it at once", got == [(40.0, "pause")], str(got))
    dl = layer()
    got = run(dl, [w(pause()), w(), w(), w(), w()])
    check("on: a pause in one window only is not sent, and counted as held",
          got == [] and dl.rate_vote_held["absence"] == 1, f"{got}, {dl.rate_vote_held}")
    got = run(layer(), [w(pause()), w(pause()), w(pause()), w(pause())])
    check("on: a pause in three windows in a row is sent at the third, two strides later",
          got == [(45.0, "pause")], str(got))
    got = run(layer(), [w(pause()), w(), w(pause()), w(pause())])
    check("on: one window of four may miss: sent at the fourth", got == [(47.5, "pause")], str(got))
    got = run(layer(), [w(pause()), w(), w(), w(pause())])
    check("on: two windows of four are not enough", got == [], str(got))
    got = run(layer(), [w(asystole())])
    check("on: an asystole is sent at once, with nothing before it", got == [(40.0, "asystole")], str(got))
    got = run(layer(), [w(pause()), w(pause()), w(asystole())])
    check("on: an asystole after two waiting pauses is sent at once, as itself",
          got == [(45.0, "asystole")], str(got))
    got = run(layer(), [w(sustained()), w(sustained()), w(sustained()), w(profound())])
    check("on: a sustained bradycardia in three windows is sent; profound after it escalates at once",
          got == [(45.0, "sustained_bradycardia"), (47.5, "profound_bradycardia")], str(got))
    got = run(layer(), [w(sustained()), w(profound()), w(sustained())])
    check("on: the most urgent finding of those waiting is the one sent", got == [(45.0, "profound_bradycardia")],
          str(got))
    got = run(layer(), [w(tachy())])
    check("on: a sustained tachycardia is not voted: sent at once", got == [(40.0, "sustained_tachycardia")],
          str(got))
    dl = layer()
    got = run(dl, [w(pause()), w(pause()), w(pause())] + [w()] * 6 + [w(pause()), w(pause())])
    check("on: once sent, the episode runs as before; after it ends a new pause needs the vote again",
          got == [(45.0, "pause")], str(got))
    got = run(dl, [w(pause())], t0=40.0 + 11 * STRIDE)
    check("... and the third window of the new run sends it", got == [(67.5, "pause")], str(got))
    dl = layer()
    run(dl, [w(pause()), w(pause())])
    a = dl.on_rate(45.0, rate(pause()), lead_off=False)
    check("the alert says how it was voted", a and a[0].evidence.get("vote") == {"found": 3, "unsure": 0},
          str(a[0].evidence if a else None))


def unsure_tests() -> None:
    print("\nUNSURE sends: a window that could not judge the family cannot disagree\n")
    dl = layer()
    got = run(dl, [w(pause()), w(lead_off=True), w(lead_off=True)])
    check("a pause, then the leads off for two windows: sent at the third window",
          got == [(45.0, "pause")] and dl.rate_vote_unsure["absence"] == 1, f"{got}, {dl.rate_vote_unsure}")
    got = run(layer(), [w(pause()), w(complete=False), w(complete=False)])
    check("a pause, then two windows with samples missing: sent", got == [(45.0, "pause")], str(got))
    got = run(layer(), [w(sustained()), w(usable=False), w(usable=False)])
    check("a bradycardia, then two windows the gate rejects: sent", got == [(45.0, "sustained_bradycardia")],
          str(got))
    got = run(layer(), [w(pause()), w(usable=False), w(usable=False), w(usable=False)])
    check("a pause, then windows the gate rejects with the leads on: they judge the pause (no finding): not sent",
          got == [], str(got))
    got = run(layer(), [w(lead_off=True), w(lead_off=True), w(lead_off=True), w(pause()), w(), w()])
    check("unsure windows with nothing waiting join nothing: a pause after them alone is not sent", got == [],
          str(got))
    got = run(layer(), [w(pause(), lead_off=True), w(pause(), lead_off=True), w(pause(), lead_off=True)])
    check("findings in windows that could not judge them do not count (the leads off)", got == [], str(got))


def three_pauses(dl) -> list:
    """Three pause windows and a quiet one, each followed by the beat window that makes its beats final."""
    dl.on_beat_check(BeatUpdate(0.0, EMPTY, [], -1))
    got = []
    for i, fs in enumerate([[pause()], [pause()], [pause()], []]):
        t = 40.0 + i * STRIDE
        got += [(a.t, a.kind, a.evidence.get("delay_s")) for a in dl.on_rate(t, rate(*fs), lead_off=False)]
        got += [(a.t, a.kind, a.evidence.get("delay_s"))
                for a in dl.on_beat_check(BeatUpdate(t, EMPTY, [], int(round(t * FS)) + 1))]
    return got


def beat_check_tests() -> None:
    print("\nWith the beat check on: voted in the order the windows are decided\n")
    got = three_pauses(layer(pause=True))
    check("the pause check on: three pause windows decided unchecked: sent at the third window's time, with its "
          "delay", [(t, k) for t, k, _ in got] == [(45.0, "pause")] and got[0][2] is not None, str(got))
    got = three_pauses(layer())
    check("the pause check off (the app): sent at the third window's time, decided when it came (no delay)",
          [(t, k) for t, k, _ in got] == [(45.0, "pause")] and got[0][2] is None, str(got))
    dl = layer()
    dl.on_beat_check(BeatUpdate(0.0, EMPTY, [], -1))
    now = dl.on_rate(40.0, rate(asystole()), lead_off=False)
    later = dl.on_beat_check(BeatUpdate(40.0, EMPTY, [], int(40.0 * FS) + 1))
    check("an asystole is sent when its window comes, and not again when the window is decided",
          [a.kind for a in now] == ["asystole"] and later == [], f"{[a.kind for a in now]}, {later}")
    for on in (True, False):
        dl = layer(pause=on)
        dl.on_beat_check(BeatUpdate(0.0, EMPTY, [], -1))
        got = []
        for i, kw in enumerate([{}, {"lead_off": True}, {"lead_off": True}]):
            t = 40.0 + i * STRIDE
            got += [a.kind for a in dl.on_rate(t, rate(pause()) if i == 0 else rate(), **{"lead_off": False, **kw})]
            got += [a.kind for a in dl.on_beat_check(BeatUpdate(t, EMPTY, [], int(round(t * FS)) + 1))]
        check("a waiting pause, then the leads off: sent (the unsure windows carried through the wait)" if on else
              "the pause check off: a pause, then the leads off: sent (decided at once, unsure as with the check off)",
              got == ["pause"], str(got))


def same_as_off_tests() -> None:
    print("\nAt 1 of 1 the vote is the layer as it was\n")
    rng = np.random.default_rng(7)
    choices = [lambda: (), lambda: (pause(),), lambda: (asystole(),), lambda: (sustained(),),
               lambda: (profound(),), lambda: (tachy(),), lambda: (pause(), sustained())]
    kws = [{}, {}, {}, {"lead_off": True}, {"complete": False}, {"usable": False}]
    seq = [(int(rng.integers(len(choices))), int(rng.integers(len(kws)))) for _ in range(600)]

    def alerts(cfg):
        dl = DecisionLayer(cfg)
        return [(a.t, a.kind, a.severity) for i, (c, k) in enumerate(seq)
                for a in dl.on_rate(i * STRIDE, rate(*choices[c]()), **{"lead_off": False, **kws[k]})]

    off, one = alerts(DecisionConfig(rate_vote=None)), alerts(DecisionConfig(rate_vote=(1, 1)))
    check("600 random windows (findings, leads off, samples missing, the gate's rejection): the same alerts",
          off == one and len(off) > 10, f"{len(off)} alerts")
    voted = alerts(DecisionConfig(rate_vote=(3, 4)))
    asy = [a for a in off if a[1] == "asystole"]
    check("... and at 3 of 4, every asystole sent at once is still sent, at the same time",
          all(a in voted for a in asy) and len(asy) > 0, f"{len(asy)} asystoles")
    r = layer().report()["rate_vote"]
    want = {"rule": [3, 4], "held": {"absence": 0, "brady": 0}, "unsure": {"absence": 0, "brady": 0}}
    check("report() carries the rule and the counts", r == want, str(r))


def main() -> int:
    switch_tests()
    rule_tests()
    unsure_tests()
    beat_check_tests()
    same_as_off_tests()
    print("\nALL CHECKS PASSED" if ok else "\nSOME CHECKS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
