"""Bar S's pieces (experiments/own_beat_safety.py), on synthetic inputs.

    python tests/test_own_beat_safety.py
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))

import own_beat_safety as S  # noqa: E402

ok = True


def check(name, cond, detail=""):
    global ok
    ok = ok and bool(cond)
    print(f"  {'PASS' if cond else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))


def main() -> int:
    print("Episodes and the template's forbidden stretches\n")
    truth = np.zeros(100, bool)
    truth[10:15] = True
    truth[40:60] = True
    check("episodes: runs of shockable windows", S.episodes(truth) == [(10, 15), (40, 60)])
    check("sustained means 30 s: 11 windows at 2.5 s", S.SUSTAINED_WINDOWS == 11)
    sp = S.blocked_spans(truth, [(0, 250 * 20, "NSR"), (250 * 300, 250 * 320, "VF"), (250 * 400, 250 * 410, "NOISE")])
    check("blocked: flagged windows, VT/VF and noise intervals, each with 10 s around",
          (15, 40) in [(round(a), round(b)) for a, b in sp] and (290.0, 330.0) in sp and (390.0, 420.0) in sp
          and not any(a < 0 and b == 30 for a, b in sp), str(sp[:3]))

    import tempfile
    with tempfile.TemporaryDirectory() as td:
        f = Path(td) / "oof.npz"
        np.savez(f, record=np.array(["cu01", "cu01", "418", "e0103", "x1"]), fold=np.array([2, 2, 4, 1, 3]))
        names = {"cudb": ["cu01", "cu02"], "vfdb": ["418", "419"], "edb": ["e0103", "x1"], "other": ["x1"]}
        got, amb = S.folds_from_oof(f, ["cudb", "vfdb"], lambda ds: names[ds])
        check("folds from the out-of-fold file: record to its dataset and fold, no cache needed",
              got == {("cudb", "cu01"): 2, ("vfdb", "418"): 4} and amb == 0, str(got))
        got, amb = S.folds_from_oof(f, ["edb", "other"], lambda ds: names[ds])
        check("a record name two datasets list is left out and counted", got == {("edb", "e0103"): 1} and amb == 1,
              f"{got} {amb}")

    print("\nThe decision layer with and without the check\n")
    n = 80
    scores = np.where((np.arange(n) >= 20) & (np.arange(n) < 40), 0.9, 0.1)
    tt = S.window_times(n)
    own = [(t, False, True) for t in np.arange(0.4, tt[-1], 0.8)]                # 75 bpm, own shape
    on0, al0, h0 = S.run_layer(scores, own, check=False)
    on1, al1, h1 = S.run_layer(scores, own, check=True)
    check("own beats all through: without the check one alert; with it none, one held",
          len(al0) == 1 and al1 == [] and h1 == 1 and not on1.any(), f"{al0} {al1} {h1}")
    vf = [b for b in own if b[0] < tt[20] - 5]                                     # beats stop: VF
    on1, al1, h1 = S.run_layer(scores, vf, check=True)
    check("own beats stop when the windows turn positive (VF): the alert, at the same window",
          al1 == al0 and h1 == 0, f"{al0} {al1}")
    on1, al1, _ = S.run_layer(scores, None, check=True)
    check("no template: nothing can be held", al1 == al0)

    print("\nScoring and the bar\n")
    truth = np.zeros(n, bool)
    truth[20:40] = True
    inter = np.zeros(n, bool)
    w0 = S.score(on0, al0, truth, inter)
    on_late = np.zeros(n, bool)
    on_late[30:45] = True
    w1 = S.score(on_late, [30], truth, inter)
    check("caught and its delay in seconds", w0["episodes"][0]["caught"] and w0["episodes"][0]["delay_s"] == 7.5
          and w1["episodes"][0]["delay_s"] == 25.0, str(w0["episodes"]))
    ch = S.compare(w0, w1)
    check("compare: no loss, 17.5 s added", ch["lost"] == [] and ch["added_delay"] == [17.5], str(ch))
    w_none = S.score(np.zeros(n, bool), [], truth, inter)
    ch2 = S.compare(w0, w_none)
    check("compare: a caught episode no longer caught is lost", len(ch2["lost"]) == 1 and ch2["lost"][0]["sustained"])
    fa = S.score(on0, [5], np.zeros(n, bool), inter)
    check("an alert with no shockable or intermediate window in its 6 is outside", fa["false"] == 1)
    row = {"record": "x", "hours": 1.0, "template": True, "held": 0}
    check("the largest delay the check may add: 3 s gap and one 2.5 s window", S.MAX_ADDED_DELAY_S == 5.5)
    on_ok = np.zeros(n, bool)
    on_ok[25:45] = True
    w_ok = S.score(on_ok, [25], truth, inter)
    ch_ok = S.compare(w0, w_ok)
    _, okk = S.summarise([dict(row, without=w0, changes=ch_ok, **{"with": w_ok})])
    check("bar S passes: nothing lost, 5 s later", okk and ch_ok["added_delay"] == [5.0], str(ch_ok))
    _, okk = S.summarise([dict(row, without=w0, with_=w1, changes=ch, **{"with": w1})])
    check("bar S fails: nothing lost but 17.5 s later", not okk)
    _, okk = S.summarise([dict(row, without=w0, changes=ch2, **{"with": w_none})])
    check("bar S fails when a sustained episode is lost", not okk)
    short = np.zeros(n, bool)
    short[20:24] = True
    s0 = S.score(on0, al0, short, inter)
    s1 = S.score(np.zeros(n, bool), [], short, inter)
    long_ok = S.score(on0, al0, truth, inter)
    rows = [dict(row, without=s0, changes=S.compare(s0, s1), **{"with": s1}),
            dict(row, record="y", without=long_ok, changes=S.compare(long_ok, long_ok), **{"with": long_ok})]
    _, okk = S.summarise(rows)
    check("bar S fails when a shorter episode is lost too", not okk and not s0["episodes"][0]["sustained"])

    print("\nBeats sent per window (the notch sign's way)\n")
    wb = [[b for b in own if t - 5 < b[0] <= t] for t in tt]
    on2, al2, h2 = S.run_layer(scores, None, check=True, wbeats=wb)
    _, al_rec, h_rec = S.run_layer(scores, own, check=True)
    check("the same beats sent per window: the same result as from the record's list (held, no alert)",
          al2 == al_rec == [] and h2 == h_rec == 1, f"{al2} {h2} / {al_rec} {h_rec}")

    print("\n" + ("ALL CHECKS PASSED" if ok else "FAILURES ABOVE"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
