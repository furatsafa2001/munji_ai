"""Why the app today missed built true pauses (experiments/pause_miss_why.py), on built records and a stand-in beat
model: the pauses taken from the run's results, the places among the gap's beats, the quiet rule measured as the
rate engine measures it, now_p run again as the run ran it, each cause found on a pause built for it, the causes'
order, the counts and the expected answer, the pictures, a record's job and the script.

    python tests/test_pause_miss_why.py
"""

import json
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import beat_check_eval as BC  # noqa: E402
import beat_check_more as BM  # noqa: E402
import carry_fix_eval as CF  # noqa: E402
import carry_recheck_eval as G  # noqa: E402
import pause_miss_why as W  # noqa: E402
import template_guard_eval as TG  # noqa: E402
import test_beat_check_eval as TB  # noqa: E402
import test_beat_check_more as TM  # noqa: E402
import test_real_check_eval as TR  # noqa: E402
import test_template_guard_eval as TGT  # noqa: E402

from munji_ai import config as C  # noqa: E402
from munji_ai.rules import qrs_detect as Q  # noqa: E402
from munji_ai.rules import rate_engine as R  # noqa: E402

FS = C.TARGET_FS
WIN = int(C.RULES_WINDOW_SEC * FS)
KEEP_BUILD = G.build_pause
BM_KEYS = ("pauses", "beats", "near", "over_twice_noise", "taken", "taken_counted")
ok = True


def check(name, cond, detail=""):
    global ok
    ok = ok and bool(cond)
    print(f"  {'PASS' if cond else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))


def spike(y, at, mv=1.0, sd=0.008):
    """y with a narrow wave of mv at sample at."""
    t = (np.arange(len(y)) - at) / FS
    return y + mv * np.exp(-0.5 * (t / sd) ** 2)


def with_added(add):
    """carry_recheck_eval.build_pause with add(y, gap) done to the record it builds (a wave the build would take
    out with the beat, put in after it)."""
    def build(x, beats, c, kind, gap_sec):
        y, kept, gap = KEEP_BUILD(x, beats, c, kind, gap_sec)
        return (add(y.copy(), gap) if y is not None else y), kept, gap
    return build


def row_of(sig, beats, c, kind, gap_sec, was) -> dict:
    """A built pause's row as carry_recheck_eval.pause_case gives it, now_p's alert on it given."""
    _, _, gap = KEEP_BUILD(sig, beats, c, kind, gap_sec)
    return {"centre": int(c), "start": int(c - WIN // 2), "kind": kind, "gap_sec": gap_sec, "built": True,
            "gap": [int(gap[0]), int(gap[1])], "gap_len_sec": (gap[1] - gap[0]) / FS,
            "local": {"verdict": "real", "why": "quiet"},
            "versions": {v: {"kind": was, "t": None, "in_window": None} for v in G.VERSIONS}}


def look_of(start=0, whole=True, pieces=(), ours=None, check_=None, flat=False, inside=(), bm=(), opened=False):
    """A window's look, made up: pieces [(sec, quiet)]."""
    return {"start": start, "whole": whole, "flat": flat, "ours": ours, "check": check_, "inside": list(inside),
            "bm_inside": list(bm), "covered": True, "agree": True, "gap_at_sec": 7.0, "open": opened,
            "level": None, "last": None, "peaks": [],
            "pieces": [{"lo": 0, "hi": int(s * FS), "sec": s, "a": 0, "b": int(s * FS), "ptp": None if q is None else
                        (0.1 if q else 0.8), "quiet": q} for s, q in pieces]}


def made_row(target, cause, kind="asystole", gap_sec=4.5, how="accepted: search-back", place="P", group="under",
             verdict="real", p_wave=True, offs=(4.0, 400.0), beat_mv=1.0) -> dict:
    """A row as pause_why gives it, made up."""
    return {"record": "icentia_new/p1_s00", "start_sec": 100.0, "kind": kind, "gap_sec": gap_sec, "target": target,
            "cause": cause, "why": "", "verdict": verdict, "group": group, "p_wave": p_wave, "agree": True,
            "waves": [{"at": 1, "how": how, "place": place, "amp": 0.3}] if cause == "cut" else [],
            "bm_inside": [{"at": 1, "place": "between", "off_ms": off, "size_mv": 0.3} for off in offs]
            if cause == "beat model check" else [],
            "noise_mv": 0.1, "taken": [{"at": 1, "size_mv": 0.3, "beat_mv": beat_mv, "counted": True}]
            if cause == "beat model check" else [],
            "more": {"same_trace": True, **({"ptp": 0.9, "where": "off them too"} if cause == "unreadable" else {}),
                     **({"open": True} if cause == "decision layer" else {})}}


def main() -> int:
    print("The pauses to explain\n")
    js = {"records": {
        "edb/e1": {"pauses": [{"built": True, "gap_len_sec": 5.0, "versions": {"now_p": {"kind": None}}},
                              {"built": True, "gap_len_sec": 8.4, "versions": {"now_p": {"kind": "pause"}}},
                              {"built": True, "gap_len_sec": 5.1, "versions": {"now_p": {"kind": "pause"}}},
                              {"built": True, "gap_len_sec": 8.4, "versions": {"now_p": {"kind": "asystole"}}},
                              {"built": False, "why_not": "no median beat"}]},
        "edb/e2": {"pauses": [{"built": True, "gap_len_sec": 4.6, "versions": {"now_p": {"kind": "pause"}}}]},
        "icentia_seen/p9_s00": {"labelled": []}}}
    todo = W.todo_of(js)
    check("no alert from now_p: due a pause; a pause only over 6 s: due an asystole; the rest, the pauses not built "
          "and the records with none left out",
          [(k, [(p["gap_len_sec"], t) for p, t in ps]) for k, ps in todo]
          == [("edb/e1", [(5.0, "pause"), (8.4, "asystole")])], f"{todo}")
    check("the line for each: over 3 s and over 6 s; the sources with built pauses; the detector's ways to take a "
          "beat", W.LINES == {"pause": 3.0, "asystole": 6.0} and set(W.DS_OF) == {t for t, _ in G.SOURCES}
          and set(W.HOWS) <= set(Q.TRACE_EVENTS) and W.CAUSES[0] == "not found again" and W.CAUSES[-1] == "other")

    print("\nThe places among the gap's beats\n")
    refs = np.array([1000, 1250, 1430])
    codes = W.places(2000, refs)
    at = {d: W.PLACES[codes[1250 + int(round(d * FS))]] for d in (-0.40, -0.25, -0.10, -0.03, 0.0, 0.2, 0.44)}
    check("from an R: its QRS and T from 60 ms before to 450 ms after, its P wave up to 300 ms before, the rest "
          "between; a QRS or T place wins over the next beat's P (0.44 s after one R, 0.28 s before the next)",
          at == {-0.40: "between", -0.25: "P", -0.10: "P", -0.03: "QRS or T", 0.0: "QRS or T", 0.2: "QRS or T",
                 0.44: "QRS or T"} and W.PLACES[codes[1430 + int(0.5 * FS)]] == "between"
          and W.PLACES[codes[1000 - int(0.35 * FS)]] == "between" and W.PLACES[codes[1430 - int(0.2 * FS)]] == "P",
          f"{at}")

    print("\nThe quiet rule, as the rate engine measures it\n")
    sig, beats, _ = TR.record(minutes=12, qrs=1.0, p_mv=0.15, rr=0.85)
    skip, valid = np.zeros(len(sig), bool), np.ones(len(sig), bool)
    tpl, _, pw = CF.learnt(sig)
    w = G.pause_windows(beats, skip, len(sig))
    c, c8 = w[1][0], w[2][0]
    y, kept, gap = KEEP_BUILD(sig, beats, c, "asystole", 4.5)
    k = np.arange(int(0.6 * FS))
    mid = (gap[0] + gap[1]) // 2
    yu = y.copy()
    yu[mid - len(k) // 2:mid - len(k) // 2 + len(k)] += 1.0 * np.sin(np.pi * k / len(k))
    agree = []
    for x in (y, yu):
        for s in (gap[0] - int(10 * FS), gap[0] - int(37.5 * FS), gap[0] + int(1 * FS)):
            rep = R.analyse(x[s:s + WIN], FS, p_wave=pw, template=tpl)
            pcs = W.pieces_of(x[s:s + WIN], rep.peaks)
            quiet = max((p for p in pcs if p["quiet"]), key=lambda p: p["sec"], default=None)
            unread = max((p["sec"] for p in pcs if p["quiet"] is False), default=0.0)
            agree.append(((quiet["lo"], quiet["hi"]) if quiet else ()) == tuple(rep.gap_at)
                         and np.isclose(unread, rep.unreadable_gap_sec))
    check("the longest quiet piece is the engine's gap, the longest unreadable its unreadable gap: a quiet built gap "
          "and one with a 1 mV bump, the window holding it, the window's left edge and its right edge in it",
          all(agree) and len(agree) == 6, f"{agree}")

    print("\nnow_p run again, as the run ran it\n")
    s = c - WIN // 2
    s0, s1 = s - int(G.HISTORY_SEC * FS), s + WIN + int(G.AFTER_SEC * FS)
    ys = y[s0:s1]
    model = TB.Sees(thr=1e9)
    bm, covered, _ = BC.beat_model_beats(ys, None, valid[s0:s1], model)
    g = (gap[0] - s0, gap[1] - s0)
    TG.set_version("now_p")
    try:
        alerts, looks = W.watched(ys, skip[s0:s1], None, bm, covered, pw, tpl, g)
        ran = G.version_run(ys, kept[(kept >= s0) & (kept < s1)] - s0, skip[s0:s1], None, bm, covered, pw, tpl)
    finally:
        TG.restore()
    check("the same alerts as carry_recheck_eval.version_run's, with the beat model check; a look at each window "
          "on the gap, every one measured as the engine measures it",
          alerts == ran["eng"][BC.CHECK] and G.on_gap(alerts, g)["kind"] == "pause" and len(looks) >= 15
          and all(lk["agree"] for lk in looks) and any(lk["check"] == "pause" for lk in looks)
          and TGT.switches() == TG.DEFAULTS, f"{len(looks)} windows, {G.on_gap(alerts, g)}")

    print("\nEach cause, on a pause built for it\n")

    def run(c_, kind, gap_sec, was, target, add=None, mdl=model, bmb=None):
        G.build_pause = with_added(add) if add else KEEP_BUILD
        keep_bmb = BC.beat_model_beats
        if bmb:
            BC.beat_model_beats = bmb
        try:
            p = row_of(sig, beats, c_, kind, gap_sec, was)
            return W.pause_why("edb/rec", p, target, sig, beats, skip, valid, pw, tpl, None, mdl)
        finally:
            G.build_pause = KEEP_BUILD
            BC.beat_model_beats = keep_bmb

    def mid_beat(g_, shift=0.0):
        rem = beats[(beats > g_[0]) & (beats < g_[1])]
        return int(rem[np.argmin(np.abs(rem + shift * FS - (g_[0] + g_[1]) / 2))] + shift * FS)

    r, st = run(c, "asystole", 4.5, None, "pause", lambda y_, g_: spike(y_, mid_beat(g_)))
    check("cut: a 1 mV wave at a beat taken out, in the gap's middle: no piece over 3 s; the wave, taken the normal "
          "way, at a QRS or T place; the trace gives the window's beats; a picture of the best window",
          r["now"] is None and r["cause"] == "cut" and r["why"] == "1 wave counted inside"
          and [(v["how"], v["place"]) for v in r["waves"]] == [("accepted: normal", "QRS or T")]
          and r["more"]["same_trace"] and r["agree"] and r["with_piece_over"] == 0 and r["best"]["whole"]
          and st is not None and len(st["x"]) == WIN and st["cause"] == "cut"
          and st["marks"]["accepted: normal"] and "cut: 1 wave counted inside" in st["title"],
          f"{r['cause']}: {r['why']}; {r['waves']}")

    def between(y_, g_):
        for b_ in beats[(beats > g_[0]) & (beats < g_[1] - int(0.8 * FS))]:
            y_ = spike(y_, b_ + int(0.5 * FS))
        return y_

    r, _ = run(c, "block", 4.5, None, "pause", between)
    check("... half a second after each beat taken out (a block, its P waves going on): between",
          r["cause"] == "cut" and len(r["waves"]) >= 3 and {v["place"] for v in r["waves"]} == {"between"},
          f"{r['cause']}: {r['waves']}")

    def bump(y_, g_):
        m = (g_[0] + g_[1]) // 2
        y_[m - len(k) // 2:m - len(k) // 2 + len(k)] += 1.0 * np.sin(np.pi * k / len(k))
        return y_

    r, st = run(c, "asystole", 4.5, None, "pause", bump)
    check("unreadable: a slow 1 mV bump in the gap, not counted: a piece over 3 s, 0.5 mV or more inside, off the "
          "QRS and T places too",
          r["now"] is None and r["cause"] == "unreadable" and r["more"]["where"] == "off them too"
          and r["more"]["ptp"] >= 0.5 and r["waves"] == [] and r["with_piece_over"] >= 1
          and r["with_quiet_over"] == 0 and st is not None, f"{r['cause']}: {r['why']}")

    def bm_every(x, p5=None, valid=None, model=None):
        _, cov, err = KEEP_BMB(x, p5, valid, model)
        return beats[(beats >= s0) & (beats < s1)] - s0, cov, err

    r, _ = run(c, "asystole", 4.5, None, "pause", bmb=bm_every)
    n_in = len(r["bm_inside"])
    check("beat model check: the beat model's beats go on through the gap, where the beats were taken out: ours "
          "finds the pause, the check drops it in every window; the beats it counted inside, at QRS places, each on "
          "the R of a beat taken out",
          r["now"] is None and r["cause"] == "beat model check" and r["ours_on"] >= 10 and r["check_on"] == 0
          and n_in >= 4 and r["why"] == f"the beat model counted {n_in} beats inside, {n_in} within 60 ms of a beat "
          "taken out" and {b["place"] for b in r["bm_inside"]} == {"QRS or T"}
          and all(abs(b["off_ms"]) <= 4 for b in r["bm_inside"]), f"{r['cause']}: {r['why']}")
    tk = r["taken"]
    check("... what the build left of each beat taken out: counted by the beat model, small next to the beat it was; "
          "the gap's noise measured",
          len(tk) == n_in and all(t_["counted"] and t_["beat_mv"] > 0.5 and t_["size_mv"] < 0.5 * t_["beat_mv"]
                                  for t_ in tk) and 0 < r["noise_mv"] < 0.5,
          f"left {[round(t_['size_mv'], 3) for t_ in tk]} of {[round(t_['beat_mv'], 2) for t_ in tk]} mV; noise "
          f"{r['noise_mv']:.3f} mV")

    def before(y_, g_):
        a1 = g_[0] - int(12 * FS)
        a0 = a1 - int(5.5 * FS)
        y_[a0:a1] = np.random.default_rng(4).normal(0, 0.01, a1 - a0)
        return y_

    r, _ = run(c, "asystole", 4.5, None, "pause", before)
    check("decision layer: a longer quiet gap 12 s before it opens the absence episode, which stays open through "
          "the gap: found by the check, not sent; the alert that opened it before the gap, on another gap",
          r["now"] is None and r["cause"] == "decision layer" and r["why"] == "an absence episode already open"
          and r["check_on"] >= 1 and r["more"]["opened"]["t_from_gap_sec"] < 0
          and r["more"]["opened"]["gap"][1] <= r["gap"][0], f"{r['cause']}: {r['why']}; {r['more']}")
    r, _ = run(c8, "asystole", 8.0, "pause", "asystole", lambda y_, g_: spike(y_, mid_beat(g_)))
    check("8 s with a wave in the middle: a pause only, due an asystole: cut, no piece over 6 s",
          r["now"] == "pause" and r["target"] == "asystole" and r["cause"] == "cut" and len(r["waves"]) == 1
          and max(p["sec"] for p in r["best"]["pieces"]) <= 6.0, f"{r['cause']}: {r['best']}")
    r, st = run(c, "asystole", 4.5, None, "pause")
    p_off = dict(row_of(sig, beats, c, "asystole", 4.5, None), gap=[1, 2])
    r2, st2 = W.pause_why("edb/rec", p_off, "pause", sig, beats, skip, valid, pw, tpl, None, model)
    check("not found again: the run said none, now_p alerts on it; a gap built otherwise; no picture",
          r["now"] == "pause" and r["cause"] == "not found again" and st is None
          and r2["cause"] == "not found again" and r2["why"] == "built differently" and st2 is None
          and TGT.switches() == TG.DEFAULTS, f"{r['now']}, {r2['why']}")

    print("\nWhat the build left\n")
    rng = np.random.default_rng(1)
    base3 = rng.normal(0, 0.01, 3000)
    taken3 = np.arange(800, 2400, 212)
    ys3 = spike(base3, taken3[2], 0.4)                    # built: 0.4 mV left of one beat taken out
    orig3 = base3.copy()                                  # as recorded: the beats, 1 mV
    for b_ in taken3:
        orig3 = spike(orig3, b_, 1.0)
    lo3 = W.leftovers(ys3, orig3, (500, 2500), taken3, [taken3[2] + 3, 1540, 510])
    check("the beat model's beats inside: one 12 ms from a beat taken out, the size left there; one between two; one "
          "at the gap's edge left out; each beat taken out, its size before, the left one the only counted; the gap's "
          "noise away from every R",
          [b_["off_ms"] for b_ in lo3["bm"]] == [12.0, 1000.0 * (1540 - 1436) / FS]
          and 0.35 < lo3["bm"][0]["size_mv"] < 0.5 and lo3["bm"][1]["size_mv"] < 0.1
          and [t_["counted"] for t_ in lo3["taken"]] == [False, False, True] + [False] * (len(taken3) - 3)
          and all(0.9 < t_["beat_mv"] < 1.2 for t_ in lo3["taken"]) and lo3["noise_mv"] < 0.1,
          json.dumps(lo3)[:300])

    print("\nThe causes' order\n")
    L = look_of
    check("the first that holds: the decision layer, the beat model check, a longer gap, unreadable, cut; other with "
          "a flat window; not found again first of all",
          W.cause_of([L(check_="pause", ours="pause", pieces=[(4.0, True)])], "pause", True)[0] == "decision layer"
          and W.cause_of([L(ours="pause", pieces=[(4.0, True)])], "pause", True)[0] == "beat model check"
          and W.cause_of([L(pieces=[(4.0, True)]), L(pieces=[(4.0, False)])], "pause", True)[0] == "longer gap"
          and W.cause_of([L(pieces=[(2.0, None)]), L(pieces=[(4.0, False)])], "pause", True)[0] == "unreadable"
          and W.cause_of([L(pieces=[(2.5, None), (2.5, None)])], "pause", True)[0] == "cut"
          and W.cause_of([L(pieces=[(2.5, None)], flat=True)], "pause", True)[0] == "other"
          and W.cause_of([L(check_="pause")], "pause", False) == ("not found again", []))
    check("longer gap, unreadable and cut on the windows holding the gap whole: a window holding a bit of it, its "
          "long piece unreadable or quiet, does not speak for it; none holding it whole, other",
          W.cause_of([L(whole=False, pieces=[(38.0, False)]), L(pieces=[(2.5, None), (2.6, None)])], "pause",
                     True)[0] == "cut"
          and W.cause_of([L(whole=False, pieces=[(5.0, True)]), L(pieces=[(2.5, None)])], "pause", True)[0] == "cut"
          and W.cause_of([L(whole=False, pieces=[(2.0, None)])], "pause", True)[0] == "other"
          and W.cause_of([L(whole=False, ours="pause", pieces=[(5.0, True)]), L(pieces=[(2.5, None)])], "pause",
                         True)[0] == "beat model check")
    check("due an asystole: a pause found is not enough, a quiet piece of 4 s is under the line",
          W.cause_of([L(check_="pause", ours="pause", pieces=[(4.0, True), (4.0, True)])], "asystole", True)[0]
          == "cut"
          and W.cause_of([L(check_="asystole", pieces=[(7.0, True)])], "asystole", True)[0] == "decision layer"
          and W.cause_of([L(pieces=[(7.0, False)])], "asystole", True)[0] == "unreadable")
    a, b = L(start=0, whole=False, pieces=[(2.9, None)]), L(start=5, pieces=[(2.5, None)])
    d = L(start=9, pieces=[(2.6, None)])
    u1, u2 = L(start=0, pieces=[(3.5, False)]), L(start=4, pieces=[(4.5, False), (3.1, False)])
    e1, e2, e3 = (L(start=st_, pieces=[(2.6, None)]) for st_ in (0, WIN // 2, WIN))
    check("the best window: cut, holding the gap whole with its longest piece; unreadable, its longest piece over "
          "the line; of those that show as much, the one centred nearest the gap; the others, the first",
          W.best_of("cut", [a, b, d], 3.0) is d and W.best_of("unreadable", [u1, u2], 3.0) is u2
          and W.best_of("cut", [e1, e2, e3], 3.0, (WIN, WIN + 1000)) is e2
          and W.best_of("decision layer", [u1, u2], 3.0) is u1 and W.best_of("cut", [], 3.0) is None)
    ys2 = np.zeros(3000)
    ys2[1000:1010] = 0.7
    codes2 = W.places(3000, [1000, 1800])
    best = {**L(start=0, pieces=[(8.0, False)]), "pieces": [{"lo": 500, "hi": 2500, "sec": 8.0, "a": 612,
                                                             "b": 2437, "ptp": 0.7, "quiet": False}]}
    at_qrs = W.why_of("unreadable", best, ys2, (500, 2500), codes2, 3.0, 0)
    ys2[1400:1410] = -0.6
    off = W.why_of("unreadable", best, ys2, (500, 2500), codes2, 3.0, 0)
    ys4 = np.zeros(3000)
    ys4[300:310] = 0.8
    best4 = {**L(start=0), "pieces": [{"lo": 50, "hi": 2500, "sec": 9.8, "a": 162, "b": 2437, "ptp": 0.8,
                                       "quiet": False}]}
    outside = W.why_of("unreadable", best4, ys4, (500, 2500), codes2, 3.0, 0)
    check("unreadable: 0.5 mV at a beat's QRS only; off them too when it is between; outside the gap when it lies "
          "before the gap's edge beat (missed, its piece reaching back)",
          at_qrs[1]["where"] == "at the QRS or T places only" and off[1]["where"] == "off them too"
          and outside[1]["where"] == "outside the gap" and outside[1]["ptp_off"] is None,
          f"{at_qrs[0]}; {off[0]}; {outside[0]}")

    print("\nThe counts and the expected answer\n")
    rows = ([made_row("pause", "cut", gap_sec=4.5) for _ in range(3)]
            + [made_row("pause", "cut", gap_sec=4.5, how="accepted: normal", place="QRS or T") for _ in range(2)]
            + [made_row("pause", "beat model check", gap_sec=4.5)]
            + [made_row("pause", "unreadable", gap_sec=8.0, kind="block") for _ in range(2)]
            + [made_row("pause", "cut", gap_sec=8.0, group="over", p_wave=False)]
            + [made_row("asystole", "cut", gap_sec=8.0), made_row("asystole", "decision layer", gap_sec=8.0)]
            + [dict(made_row("pause", "not found again"), why="built differently")])
    t = W.tally(rows)
    e = {x["name"]: x for x in W.expected(rows)}
    check("counted: the causes, by case and group; the waves that cut by how and where; the unreadable where; "
          "the not found again apart",
          t["pause"]["pauses"] == 10 and t["pause"]["found_again"] == 9
          and t["pause"]["causes"] == {"cut": 6, "beat model check": 1, "unreadable": 2, "not found again": 1}
          and t["pause"]["by_case"]["asystole 4.5"] == {"cut": 5, "beat model check": 1, "not found again": 1}
          and t["pause"]["by_group"]["over"] == {"cut": 1}
          and t["pause"]["cut"]["how"] == {"accepted: search-back": 4, "accepted: normal": 2}
          and t["pause"]["cut"]["place"]["asystole"] == {"P": 4, "QRS or T": 2}
          and t["pause"]["unreadable"]["where"] == {"off them too": 2}
          and t["asystole"]["decision_layer"] == {"pauses": 1, "open": 1}
          and [t["pause"]["beat_model"][k] for k in BM_KEYS] == [1, 2, 1, 1, 1, 1]
          and np.isclose(t["pause"]["beat_model"]["counted_share_median"], 0.3), json.dumps(t["pause"]["causes"]))
    check("the expected answer on the pauses found again: E1 5 of 6 cut, as expected; E2 3 of 5 waves by the "
          "search-back, as expected; E3 2 of 3 unreadable, as expected; E4 1 of 9, NOT (not under a tenth); E5 1 of 2,"
          " NOT (not more than half); E6 1 of 2 beats near a beat taken out, NOT; E7 that one over twice the noise, "
          "as expected; E8 the leftover a median 30% of its beat, NOT",
          (e["E1"]["n"], e["E1"]["as_expected"]) == (6, True) and (e["E2"]["n"], e["E2"]["as_expected"]) == (5, True)
          and (e["E3"]["n"], e["E3"]["as_expected"]) == (3, True)
          and (e["E4"]["n"], e["E4"]["as_expected"]) == (9, False)
          and (e["E5"]["n"], e["E5"]["as_expected"]) == (2, False)
          and (e["E6"]["n"], e["E6"]["value"], e["E6"]["as_expected"]) == (2, 0.5, False)
          and (e["E7"]["n"], e["E7"]["value"], e["E7"]["as_expected"]) == (1, 1.0, True)
          and (e["E8"]["n"], e["E8"]["median"], e["E8"]["as_expected"]) == (1, True, False)
          and np.isclose(e["E8"]["value"], 0.3)
          and all(x["as_expected"] is None for x in W.expected([])), json.dumps(e))
    lines = W.report(rows, t, W.expected(rows), True)
    quick = W.report(rows, t, [], False)
    check("the report: each line due, the expected answer; a quick look says it is not checked",
          any("no absence alert" in ln for ln in lines) and any("E4" in ln and "NOT as expected" in ln for ln in lines)
          and any("not checked: a quick look" in ln for ln in quick)
          and not any(ln.strip().startswith("E1.") for ln in quick)
          and any("built differently" in ln for ln in lines)
          and any("1 within 60 ms of the R of a beat taken out, 1 of those over twice" in ln for ln in lines)
          and any("E8" in ln and "median 30%, of 1 -> NOT as expected" in ln for ln in lines),
          "\n" + "\n".join(lines))

    print("\nThe pictures\n")
    strips = [{"target": "pause", "cause": "cut", "record": f"edb/r{i}", "at": 10.0 * i, "x": np.zeros(WIN, np.float32),
               "start": 0, "ann": np.array([10, 20]), "taken": np.array([1500]), "gap": (1000, 2200),
               "marks": {"beat model": [5], "accepted: normal": [10], "accepted: search-back": [1600]},
               "title": f"r{i}\ncut: 1 wave counted inside"} for i in range(5)]
    strips.append(dict(strips[0], cause="unreadable"))
    picked = W.chosen(strips)
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / "p").mkdir()
        (Path(tmp) / "p" / "page_7.png").write_text("an earlier run's")
        files = W.draw(picked, Path(tmp) / "p")
        drawn = all(Path(f).exists() for f in files) and not (Path(tmp) / "p" / "page_7.png").exists()
    check("up to PER_CAUSE of each cause, spread through the records; drawn PER_PAGE to a page, an earlier run's "
          "pages removed",
          [(s["cause"], s["record"]) for s in picked] == [("unreadable", "edb/r0"), ("cut", "edb/r0"),
                                                          ("cut", "edb/r4")]
          and len(files) == 1 and drawn and W.draw([], Path("unused")) == [])

    print("\nA record's job, and the script\n")
    keep = BC.segmenter, BC.RG.gate_blocks
    BC.segmenter = lambda ckpt: TB.Sees(thr=1e9)
    BC.RG.gate_blocks = lambda ckpt, x: None
    try:
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            pid = BM.candidates()[20]
            folder = tmp / "extra" / "icentia11k" / Path(BM.rel(pid)).parent
            TM.write(folder, f"{pid}_s00", sig, beats)
            x, b, _ = BC.W.load(f"{pid}_s00", tmp / "extra", "icentia11k")
            b = np.sort(np.asarray(b, np.int64))
            ww = G.pause_windows(b, np.zeros(len(x), bool), len(x))
            p1 = row_of(x, b, ww[1][0], "asystole", 4.5, None)
            p2 = row_of(x, b, ww[2][0], "block", 8.0, "pause")
            p3 = dict(row_of(x, b, ww[3][0], "asystole", 4.5, "pause"), centre=10 ** 9)
            key = f"icentia_new/{pid}_s00"
            G.build_pause = with_added(lambda y_, g_: spike(y_, (g_[0] + g_[1]) // 2))
            job = (key, "icentia11k", f"{pid}_s00", tmp / "extra", None, "x.pt",
                   [(p1, "pause"), (p2, "asystole"), (p3, "pause")])
            kk, jrows, jstrips, note = W.record_job(job)
            check("each pause explained; one that cannot be built is named, not counted; a picture for each found "
                  "again", kk == key and note == "" and [r_["cause"] for r_ in jrows][:2] == ["cut", "cut"]
                  and jrows[2]["cause"] in ("error", "not found again") and len(jstrips) == 2
                  and TGT.switches() == TG.DEFAULTS, f"{[(r_['cause'], r_['why']) for r_ in jrows]} {note}")
            res = {"records": {key: {"group": "over", "size_mv": 1.0, "p_wave": {"found": True}, "template": True,
                                     "pauses": [p1, p2]},
                               "edb/e0103": {"group": "over", "pauses": [dict(p1, built=False)]}}}
            (tmp / "res.json").write_text(json.dumps(res))
            gate, beat = tmp / "gate.pt", tmp / "beat.pt"
            args = ["--results", str(tmp / "res.json"), "--extra", str(tmp / "extra"), "--raw", str(tmp / "raw"),
                    "--gate-ckpt", str(gate), "--beat-ckpt", str(beat), "--workers", "1", "--out", str(tmp / "out")]
            refused = W.main(args)
            gate.write_text("{}")
            beat.write_text("{}")
            rc = W.main(args)
            out = json.loads((tmp / "out" / W.OUT_FILE).read_text())
            rc2 = W.main(args + ["--limit", "1", "--out", str(tmp / "quick")])
            quick = json.loads((tmp / "quick" / W.OUT_FILE).read_text())
            pics = out["pictures"]
            pics_there = all(Path(f).exists() for f in pics)
    finally:
        BC.segmenter, BC.RG.gate_blocks = keep
        G.build_pause = KEEP_BUILD
    check("the script: refused without the checkpoints; judged: both pauses cut, the record's group and P wave kept, "
          "the expected answer checked, pictures drawn; a quick look of one pause, not checked",
          refused == 1 and rc == 0 and out["judged"] and [r_["cause"] for r_ in out["rows"]] == ["cut", "cut"]
          and all(r_["group"] == "over" and r_["p_wave"] for r_ in out["rows"])
          and len(out["expected"]) == 8 and len(pics) == 1 and pics_there and rc2 == 0 and not quick["judged"]
          and len(quick["rows"]) == 1
          and quick["expected"] == [] and TGT.switches() == TG.DEFAULTS,
          f"rc {rc}; {[(r_['cause'], r_['why']) for r_ in out.get('rows', [])]}\n" + "\n".join(out.get("lines", [])))

    print("\n" + ("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED"))
    return 0 if ok else 1


KEEP_BMB = BC.beat_model_beats

if __name__ == "__main__":
    raise SystemExit(main())
