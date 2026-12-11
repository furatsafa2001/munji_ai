"""Window agreement's evaluation (experiments/rate_vote_eval.py), on built records, a fake PhysioNet and a stand-in
beat model: what it switches and puts back, the patients already used, an alert kept and how much later, the layer
that makes the labels, an alert sent in a window left out, a record's job and a CinC alarm's over now_p and vote_p,
bar L, J's and K's streams, the verdict and the script.

    python tests/test_rate_vote_eval.py
"""

import copy
import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import beat_check_eval as BC  # noqa: E402
import beat_check_more as BM  # noqa: E402
import carry_fix_eval as CF  # noqa: E402
import carry_recheck_eval as G  # noqa: E402
import gap_search_eval as M  # noqa: E402
import p_wave_eval as PE  # noqa: E402
import rate_vote_eval as V  # noqa: E402
import real_recount as RR  # noqa: E402
import template_guard_eval as TG  # noqa: E402
import test_beat_check_eval as TB  # noqa: E402
import test_beat_check_more as TM  # noqa: E402
import test_carry_recheck_eval as TC  # noqa: E402
import test_gap_search as TGS  # noqa: E402
import test_gap_search_eval as TGSE  # noqa: E402
import test_rate_alert_why as T  # noqa: E402
import test_template_guard_eval as TGT  # noqa: E402

from munji_ai import config as C  # noqa: E402
from munji_ai.decision.decision_layer import DecisionLayer  # noqa: E402
from munji_ai.rules import gap_search as GS  # noqa: E402

FS = C.TARGET_FS
CHECK, OURS = BC.CHECK, BC.OURS
EARLIER = TGSE.EARLIER + (M.SELECTION_FILE,)              # the ten earlier runs' selection files
AS_IMPORTED = {k: getattr(M, k) for k in ("GAP", "RUN", "WHAT", "STEPS", "set_version", "restore", "AFTER",
                                          "SELECTION_FILE", "lost_in", "synthetic_bar", "search_lines",
                                          "group_lines")}
MATCHES_LOCAL, LOST_SYNTHETIC = G.matches_local, PE.lost_synthetic
FAILING = TGSE.FAILING
ok = True


def check(name, cond, detail=""):
    global ok
    ok = ok and bool(cond)
    print(f"  {'PASS' if cond else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))


def unchanged() -> bool:
    """gap_search_eval and what it changes, as imported (test_gap_search_eval.unchanged), and what this run changes
    too: the vote off, gap_search_eval's names, carry_recheck_eval.matches_local and p_wave_eval.lost_synthetic."""
    return (TGSE.unchanged() and C.RATE_VOTE is False and GS.GAP_SEARCH is False and not V._KEEP
            and all(getattr(M, k) is v or getattr(M, k) == v for k, v in AS_IMPORTED.items())
            and G.matches_local is MATCHES_LOCAL and PE.lost_synthetic is LOST_SYNTHETIC)


def record(sec=320.0, pause=(200.0, 204.5), skip_from=None, skip_to=260.0, qrs=1.0, seed=0) -> tuple:
    """(x, the beats labelled, the samples left out): beats of qrs mV at 70 bpm, a true pause (no beat, no label),
    and the samples from skip_from to skip_to left out (none without skip_from)."""
    x, idx = T.ecg(sec, [qrs], seed=seed)
    k0, k1 = int(pause[0] * FS), int(pause[1] * FS)
    x[k0:k1] = np.random.default_rng(4).normal(0, 0.01, k1 - k0)
    skip = np.zeros(len(x), bool)
    if skip_from is not None:
        skip[int(skip_from * FS):int(skip_to * FS)] = True
    return x, np.sort(idx[(idx < k0) | (idx >= k1)]), skip


def runs_of(x, beats, skip) -> dict:
    """carry_recheck_eval.version_run in each version, the beat model's beats the labelled ones."""
    tpl, _, pw = CF.learnt(x)
    out = {}
    with V.vote():
        for v in V.RUN:
            V.set_version(v)
            out[v] = G.version_run(x, beats, skip, None, beats, np.ones(len(x), bool), pw, tpl)
    return out


def write_cinc(folder: Path, name: str, alarm: str, true: bool, sec: float, flat=None, seed=0) -> None:
    """A CinC 2015 record (test_detector_compare.write_cinc's), sec seconds long, flat over the span flat (s)."""
    import wfdb

    x, _ = T.ecg(sec, [1.2], seed=seed)
    if flat is not None:
        a, b = int(flat[0] * FS), int(min(flat[1], sec) * FS)
        x[a:b] = np.random.default_rng(3).normal(0, 0.01, b - a)
    wfdb.wrsamp(name, fs=FS, units=["mV", "mV"], sig_name=["II", "V"], p_signal=np.c_[x, x], fmt=["16", "16"],
                comments=[alarm, "True alarm" if true else "False alarm"], write_dir=str(folder))


def sent_rec(kind: str, true: bool, long_rec: bool, now, vote, errors=()) -> dict:
    """A CinC alarm's job result as cinc_job gives it, its first alert sent with the beat model check given."""
    raised = {c: False for c in BC.CANDS}
    return {"now_p": {"kind": kind, "true": true, "raised": raised, "errors": []},
            "vote_p": {"kind": kind, "true": true, "raised": raised, "errors": []},
            "sent": {"long": long_rec, "family": V.ALARM_FAMILY[kind], "end_sec": 330.0 if long_rec else 300.0,
                     "errors": list(errors), "now_p": {c: now for c in BC.CANDS},
                     "vote_p": {c: vote for c in BC.CANDS}}}


def sent_per() -> dict:
    """Long records: a true asystole and a true bradycardia both alert on (vote_p 5 s later), a false one neither
    does; short: a true asystole only now_p alerts on (the alert after the alarm cannot be seen)."""
    return {"cinc/a1l": sent_rec("asystole", True, True, 292.5, 297.5),
            "cinc/b1l": sent_rec("bradycardia", True, True, 295.0, 300.0),
            "cinc/a2l": sent_rec("asystole", False, True, None, None),
            "cinc/a3s": sent_rec("asystole", True, False, 297.5, None)}


def boom(*a, **k):
    raise RuntimeError("boom")


def main() -> int:
    print("What it runs, and what it switches\n")
    check("now_p and vote_p; 3 of 4 windows (config.RATE_VOTE_RULE), so the alert 5 s later at the soonest, 7.5 s with "
          "a window missed; after the ten earlier runs (gap_search_eval.py's nine and itself), its own selection file; "
          "300 new patients; the rest as imported",
          V.RUN == ("now_p", "vote_p") and [v for v, _, _ in V.STEPS] == ["vote_p"] and V.RULE == (3, 4)
          == tuple(C.RATE_VOTE_RULE) and V.SOON_SEC == 5.0 and V.MAX_LATE_SEC == 7.5 and V.AFTER == EARLIER
          and len(set(V.AFTER)) == 10 and V.SELECTION_FILE not in V.AFTER and V.N_ICENTIA == 300
          and V.STRENGTH == {"sustained_bradycardia": 0, "profound_bradycardia": 1, "sustained_tachycardia": 0,
                             "pause": 0, "asystole": 1} and unchanged())
    with V.vote():
        inside = (M.GAP == "vote_p" and M.RUN == V.RUN and M.STEPS == V.STEPS and M.set_version is V.set_version
                  and M.restore is V.restore and M.AFTER == V.AFTER and M.SELECTION_FILE == V.SELECTION_FILE
                  and M.lost_in is V.lost_in and M.synthetic_bar is V.synthetic_bar and M.search_lines({}) == []
                  and G.matches_local is V.matches_timed and PE.lost_synthetic is V.lost_synthetic)
        V.set_version("vote_p")
        on = C.RATE_VOTE, GS.GAP_SEARCH, TGT.switches(), DecisionLayer().cfg.rate_vote
        V.set_version("now_p")
        off = C.RATE_VOTE, GS.GAP_SEARCH, TGT.switches(), DecisionLayer().cfg.rate_vote
        V.set_version("vote_p")
        V.restore()
        back = C.RATE_VOTE, GS.GAP_SEARCH, TGT.switches()
        with V.vote():
            nested = M.GAP == "vote_p"
        still = M.GAP == "vote_p" and G.matches_local is V.matches_timed
        with M.versions():
            both = (TG.RUN == V.RUN and G.VERSIONS == V.RUN and TG.REPORTED == "vote_p"
                    and TG.set_version is V.set_version)
    now_p = (True, False, False, False, False)                  # P_WAVE_CHECK on, every memory switch off
    check("inside: gap_search_eval runs vote_p in gap_p's place, after the ten runs, the alerts kept as kept() keeps "
          "them, the search's lines left out, the labelled alerts' first match timed; vote_p is now_p with the vote on "
          "and the search off, a decision layer made then voting 3 of 4; restore puts the switches back; a second "
          "vote() inside changes nothing; gap_search_eval.versions() inside it runs now_p and vote_p; all put back "
          "after",
          inside and on == (True, False, now_p, (3, 4)) and off == (False, False, now_p, None)
          and back == (False, False, TG.DEFAULTS) and nested and still and both and unchanged(), f"{on} {off} {back}")
    try:
        with V.vote():
            V.set_version("vote_p")
            raise RuntimeError("inside")
    except RuntimeError:
        pass
    check("an error inside: all put back, the vote off", unchanged())

    print("\nThe new patients\n")
    order = CF.pool()
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        extra, raw = tmp / "extra", tmp / "raw"
        (extra / "icentia11k").mkdir(parents=True)
        for k, name in enumerate(EARLIER[:9]):
            (extra / "icentia11k" / name).write_text(json.dumps({"accepted": order[k:k + 1], "skipped": {}}))
        fetched = []

        def stub(p, ex):
            fetched.append(p)
            return ""

        try:
            V.select_new(extra, 2, raw, set(), log=lambda m: None, fetcher=stub)
            refused = False
        except FileNotFoundError:
            refused = True
        check("without gap_search_eval.py's selection: refused (no knowing which patients are new)",
              refused and not fetched and unchanged())
        mine = {"accepted": order[9:10], "skipped": {order[10]: "PhysioNet has no .atr"}}
        (extra / "icentia11k" / M.SELECTION_FILE).write_text(json.dumps(mine))
        sel = V.select_new(extra, 2, raw, set(), log=lambda m: None, fetcher=stub)
        saved = json.loads((extra / "icentia11k" / V.SELECTION_FILE).read_text())
        check("the next in carry_fix_eval.pool()'s order after all ten took or skipped, kept in its own file; the "
              "earlier selection files as they were",
              sel["accepted"] == order[11:13] and sel["left_out"] == 11 and saved["accepted"] == order[11:13]
              and saved["after"] == list(V.AFTER)
              and json.loads((extra / "icentia11k" / M.SELECTION_FILE).read_text()) == mine and unchanged(), f"{sel}")

    print("\nAn alert kept, and how much later\n")
    check("a voted family: kept by one of the same family as strong up to 7.5 s later, or by a stronger one; not 7.6 s "
          "later, not by a weaker one, not by another family",
          V.kept("pause", 100.0, [(107.5, "pause")]) and V.kept("pause", 100.0, [(105.0, "asystole")])
          and V.kept("sustained_bradycardia", 100.0, [(105.0, "profound_bradycardia")])
          and V.kept("pause", 100.0, [(90.0, "pause")]) and not V.kept("pause", 100.0, [(107.6, "pause")])
          and not V.kept("asystole", 100.0, [(100.0, "pause")])
          and not V.kept("profound_bradycardia", 100.0, [(100.0, "sustained_bradycardia")])
          and not V.kept("pause", 100.0, [(100.0, "sustained_bradycardia")]))
    check("a family the vote does not hold (tachycardia, fast narrow): the same kind, no later",
          V.kept("sustained_tachycardia", 100.0, [(100.0, "sustained_tachycardia")])
          and not V.kept("sustained_tachycardia", 100.0, [(100.1, "sustained_tachycardia")])
          and V.kept("fast_narrow", 50.0, [(40.0, "fast_narrow")]) and not V.kept("fast_narrow", 50.0, []))
    a = [(85.0, "sustained_bradycardia"), (90.0, "profound_bradycardia")]
    check("each kind's first alert lost or kept (a profound bradycardia 5 s after now_p's first keeps both kinds); "
          "how much later, per family; said in a few numbers",
          V.lost_from(a, [(90.0, "profound_bradycardia")]) == [] and V.lost_from(a, [(92.5, "sustained_bradycardia")])
          == [("profound_bradycardia", 90.0)] and V.later_by(a, [(90.0, "profound_bradycardia")]) == [5.0]
          and V.later_by([(65.0, "pause"), (67.5, "asystole")], [(67.5, "asystole")]) == [2.5]
          and V.later_by(a, []) == [] and V.delay_text([]) == "none to compare"
          and V.delay_text([5.0, 5.0, 10.0, -2.5])
          == "4: later by 5.0 s at the median, 10.0 s at most; later by more than 7.5 s in 1, earlier in 1")
    syn = {"cases": {"now_p": {"c": {CHECK: ["pause"]}}, "vote_p": {"c": {CHECK: ["pause"]}}},
           "event": {"e": True, "quiet": False, "limit": True}, "block": {"limit": {"rate": 30, "judged": False}},
           "streams": {"now_p": {"e": {"alerts": [[100.0, "pause"]]}, "quiet": {"alerts": []},
                                 "limit": {"alerts": [[50.0, "pause"]]}},
                       "vote_p": {"e": {"alerts": [[105.0, "pause"]]}, "quiet": {"alerts": []},
                                  "limit": {"alerts": []}}}}
    late, more, gone = copy.deepcopy(syn), copy.deepcopy(syn), copy.deepcopy(syn)
    late["streams"]["vote_p"]["e"]["alerts"] = [[110.0, "pause"]]
    more["streams"]["vote_p"]["quiet"]["alerts"] = [[10.0, "pause"]]
    gone["cases"]["vote_p"]["c"][CHECK] = []
    check("bar C: an event stream's alert 5 s later kept; 10 s later lost; a stream with no event alerting more, or a "
          "case's right answer gone: lost; the known limit apart",
          V.lost_synthetic(syn, "now_p", "vote_p") == [] and V.lost_synthetic(late, "now_p", "vote_p")
          == ["e: pause at 100.0 s"] and V.lost_synthetic(more, "now_p", "vote_p") == ["quiet: 0 -> 1 alerts"]
          and V.lost_synthetic(gone, "now_p", "vote_p") == ["c"]
          and LOST_SYNTHETIC(syn, "now_p", "vote_p") == ["e: pause at 100.0 s"])
    lab = [dict(t=202.5, family="absence", gap=[100, 900]), dict(t=300.0, family="brady"),
           dict(t=400.0, family="absence", gap=[5000, 6000])]
    for a_ in lab:
        a_.update(real_new=True, real_old=True, unsure=False)
    eng = [(205.0, "absence", (600, 800)), (207.5, "absence", (100, 900)), (231.0, "brady", None),
           (420.0, "absence", (6100, 6500)), (330.0, "brady", None)]
    got = V.matches_timed(lab, eng, [])
    out = {"labelled": lab, "now_p": {CHECK: {"first_t": [202.5, 300.0, None]}},
           "vote_p": {CHECK: {"first_t": [207.5, 305.0, 410.0]}}}
    check("each labelled alert's first match, as real_recount.caught_strict matches (an absence on its gap, by more "
          "than 150 ms; within 30 s); carry_recheck_eval.matches_local's counts kept; how much later, by family, where "
          "both match",
          got["first_t"] == [205.0, 330.0, None] and got["hits"] == [True, True, False]
          and all(RR.caught_strict(x["t"], x["family"], x.get("gap"), eng) == h for x, h in zip(lab, got["hits"]))
          and V.delays_of(out) == [["absence", 5.0], ["brady", 5.0]], f"{got['first_t']}")

    print("\nThe layer that makes the labels, and an alert sent in a window left out\n")
    t0 = time.time()
    x, beats, skip = record(skip_from=204.0)
    runs = runs_of(x, beats, skip)
    xs, beats_s, skip0 = record()
    plain = runs_of(xs, beats_s, skip0)
    cum = np.concatenate([[0], np.cumsum(skip)])
    win = int(C.RULES_WINDOW_SEC * FS)

    def left_out_at(t):                                       # the window ending at t has samples left out
        e = int(round(t * FS))
        return bool(cum[e] - cum[e - win])

    left_out = [t for t, _, _ in runs["vote_p"]["eng"][CHECK] if left_out_at(t)]
    first_gap = runs["now_p"]["eng"][CHECK][0][2] if runs["now_p"]["eng"][CHECK] else None
    lab = [{"t": t, "family": f, "gap": list(g)} for t, f, g in runs["now_p"]["ref"]]
    check("the labels the same in both versions, the first window's (the layer that makes them never votes)",
          runs["vote_p"]["ref"] == runs["now_p"]["ref"] == [(202.5, "absence", runs["now_p"]["ref"][0][2])]
          and plain["vote_p"]["ref"] == plain["now_p"]["ref"] and unchanged(), f"{runs['now_p']['ref']}")
    check("a true 4.5 s pause, the samples after 204 s left out: now_p sends it in the first window; vote_p in the "
          "third, a window left out (two unsure windows agree with the one that found it), on the gap it saw last; "
          "the labelled pause matched in both",
          runs["now_p"]["eng"][CHECK] == [(202.5, "absence", first_gap)]
          and runs["vote_p"]["eng"][CHECK] == [(207.5, "absence", first_gap)] and left_out == [207.5]
          and all(RR.caught_strict(a_["t"], a_["family"], a_["gap"], runs[v]["eng"][CHECK]) for v in V.RUN
                  for a_ in lab) and unchanged(), f"{runs['vote_p']['eng'][CHECK]}; {time.time() - t0:.0f} s")
    check("nothing left out: vote_p in the third window too, on that window's gap; now_p as before",
          plain["now_p"]["eng"][CHECK][0][0] == 202.5 and plain["vote_p"]["eng"][CHECK][0][0] == 207.5,
          f"{plain['vote_p']['eng'][CHECK]}")

    print("\nA record's job and a CinC alarm's\n")
    keep_seg = BC.segmenter
    BC.segmenter = lambda ckpt: TB.Sees(thr=1e9)
    t0 = time.time()
    cinc = {}
    try:
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            pid = BM.candidates()[20]
            xr, ir = TC.long_record(sec=900.0)
            TM.write(tmp / "extra" / "icentia11k" / Path(BM.rel(pid)).parent, f"{pid}_s00", xr, ir)
            job = ("icentia_new", "icentia11k", f"{pid}_s00", tmp / "extra", None, "x.pt", 0, True)
            tag, name, r, note = V.record_job(job)
            for n, (al, tr, sec, flat) in {"a100l": ("Asystole", True, 330.0, (288.0, 330.0)),
                                           "a102l": ("Asystole", True, 330.0, (294.0, 298.5)),
                                           "a103s": ("Asystole", True, 300.0, (294.0, 298.5)),
                                           "a104l": ("Asystole", False, 330.0, None)}.items():
                write_cinc(tmp, n, al, tr, sec, flat, seed=len(n))
                cinc[n] = V.cinc_job((str(tmp / f"{n}.hea"), None, "x.pt"))[2]
            keep_sent = V.sent_job
            V.sent_job = boom
            try:
                broken = V.cinc_job((str(tmp / "a100l.hea"), None, "x.pt"))[2]
            finally:
                V.sent_job = keep_sent
    finally:
        BC.segmenter = keep_seg
    check("run", r is not None and all(v is not None for v in cinc.values()), f"{note}; {time.time() - t0:.0f} s")
    ps = r["pauses"]
    check("a 15 min record, 0.3 mV beats, a 2 mV artifact and a real 8 s pause: now_p and vote_p run, the labels the "
          "same; the real pause matched by both, vote_p's 5 s later; the same false alerts (the artifact's an "
          "asystole, never held); eight pauses built, CASES in turn; the rest as it was",
          {"now_p", "vote_p"} <= set(r) and "gap_p" not in r and r["same_ref"]
          and r["now_p"][CHECK]["caught_real"] == r["vote_p"][CHECK]["caught_real"] == {"absence": 2}
          and r["delay"] == [["absence", 5.0], ["absence", 5.0]]
          and r["now_p"][CHECK]["false"] == r["vote_p"][CHECK]["false"]
          and len(ps) == 8 and [(p["kind"], p["gap_sec"]) for p in ps] == [G.CASES[k % 4] for k in range(8)]
          and unchanged(), f"{r['delay']} false {r['now_p'][CHECK]['false']} -> {r['vote_p'][CHECK]['false']}")
    later = [p["versions"]["vote_p"]["t"] - p["versions"]["now_p"]["t"] for p in ps]
    check("the built pauses: vote_p's alert as strong as now_p's on every one, 5 s later on a 4.5 s pause, 2.5 s on "
          "an 8 s one (the asystole goes at once)",
          all(p["versions"]["vote_p"]["kind"] == p["versions"]["now_p"]["kind"] is not None for p in ps)
          and later == [5.0, 5.0, 2.5, 2.5] * 2,
          "; ".join(f"{p['kind']} {p['gap_sec']}: {p['versions']['now_p']['kind']} "
                    f"{p['versions']['now_p']['t']} -> {p['versions']['vote_p']['t']}" for p in ps))
    s = {n: c_["sent"] for n, c_ in cinc.items()}
    check("CinC, alerts sent with the beat model check: an asystole to the end of a long record, now_p at 292.5 s (a "
          "pause), vote_p at 295 s (the asystole, at once); a 4.5 s pause just before the alarm, vote_p 5 s after it "
          "in a long record, none in a short one (it would come after the end); a false alarm, none; the findings "
          "raised the same in both versions",
          s["a100l"]["long"] and s["a100l"]["now_p"][CHECK] == 292.5 and s["a100l"]["vote_p"][CHECK] == 295.0
          and s["a102l"]["now_p"][CHECK] == 297.5 and s["a102l"]["vote_p"][CHECK] == 302.5
          and not s["a103s"]["long"] and s["a103s"]["now_p"][CHECK] == 297.5 and s["a103s"]["vote_p"][CHECK] is None
          and s["a104l"]["now_p"][CHECK] is None is s["a104l"]["vote_p"][CHECK]
          and all(c_["now_p"]["raised"] == c_["vote_p"]["raised"] for c_ in cinc.values())
          and s["a100l"]["errors"] == [] and unchanged(), f"{s}")
    check("CinC's alerts sent that did not run: named, the findings still there (bar A counts it)",
          broken is not None and broken["sent"] == {"error": "RuntimeError: boom"} and "now_p" in broken
          and V.sent_errors({"cinc/a100l": broken}) == (1, ["a100l: RuntimeError: boom"]) and unchanged())

    print("\nBar L\n")
    lines, passed, judged = V.sent_bar(sent_per())
    check("long records, true alarms all alerted by both, the false one by neither: ok, judged; the short one vote_p "
          "cannot alert on in time reported apart, not judged; how much later",
          passed and judged and lines[1] == "  asystole     true 1 -> 1 of 1   false 0 -> 0 of 1   ok"
          and lines[2] == "  bradycardia  true 1 -> 1 of 1   false 0 -> 0 of 0   ok"
          and "asystole true 1 -> 0 of 1, false 0 -> 0 of 0 (now_p alerts, vote_p does not: a3s)" in lines[-2]
          and lines[-1].endswith("2: later by 5.0 s at the median, 5.0 s at most; later by more than 7.5 s in 0, "
                                 "earlier in 0"), "\n".join(lines))
    bad = sent_per()
    bad["cinc/b1l"] = sent_rec("bradycardia", True, True, 295.0, None)
    worse = sent_per()
    worse["cinc/a2l"] = sent_rec("asystole", False, True, None, 300.0)
    only_short = {k: v for k, v in sent_per().items() if k.endswith("s")}
    tachy_only = {"cinc/t1l": sent_rec("tachycardia", True, True, 290.0, 290.0)}
    check("a long true bradycardia vote_p does not alert on: WORSE, named; a long false alarm only vote_p alerts on: "
          "WORSE; only short records, or a long true tachycardia alone (not voted): not judged",
          not V.sent_bar(bad)[1] and "WORSE   (now_p alerts, vote_p does not: b1l)" in V.sent_bar(bad)[0][2]
          and not V.sent_bar(worse)[1] and V.sent_bar(only_short)[2] is False and V.sent_bar(tachy_only)[1:] ==
          (True, False), V.sent_bar(bad)[0][2])

    print("\nJ's and K's streams\n")
    keep_lists = M.SHAPES, M.SLOW_BPM, M.SLOW_QRS_MV, M.NOISES, M.NOISE_QRS_MV, M.NOISE_GAP_SEC, M.NOISE_SEEDS
    t0 = time.time()
    try:
        M.SHAPES = (M.SHAPES[0], M.SHAPES[4])
        M.SLOW_BPM, M.SLOW_QRS_MV = (30.0, 39.0), (1.0, 0.3)
        M.NOISES, M.NOISE_QRS_MV, M.NOISE_GAP_SEC, M.NOISE_SEEDS = (TGS.NOISES[0], TGS.NOISES[2]), (1.0, 0.3), \
            (4.5, 8.0), (1,)
        gsyn = V.vote_synthetic()
    finally:
        M.SHAPES, M.SLOW_BPM, M.SLOW_QRS_MV, M.NOISES, M.NOISE_QRS_MV, M.NOISE_GAP_SEC, M.NOISE_SEEDS = keep_lists
    with V.vote():
        jl, jok = M.slow_bar(gsyn)
        kl, kok = M.noise_bar(gsyn)
    slow, noise = gsyn["slow"], gsyn["noise"]
    late = [d for r_ in list(slow.values()) + list(noise.values())
            for d in V.later_by(r_["alerts"]["now_p"], r_["alerts"]["vote_p"])]
    check("J and K, fewer of them: now_p alerts in every normal J stream and in some K ones; vote_p keeps every "
          "alert, 5 s later at most here (2.5 s where the asystole goes at once): ok",
          len(slow) == 16 and len(noise) == 8 and jok and kok and jl[0].endswith("ok") and kl[0].endswith("ok")
          and all(r_["alerts"]["now_p"] for n, r_ in slow.items() if n.startswith("normal,"))
          and late and max(late) == 5.0 and min(late) >= 2.5
          and not gsyn["errors"] and unchanged(), f"{time.time() - t0:.0f} s\n" + "\n".join(jl[:2] + kl[:2]))
    first = next(n for n, r_ in slow.items() if r_["alerts"]["now_p"])
    k0 = slow[first]["alerts"]["now_p"][0]
    lost, weak = copy.deepcopy(gsyn), copy.deepcopy(gsyn)
    lost["slow"][first]["alerts"]["vote_p"] = [[t_ + 5.0, k] for t_, k in lost["slow"][first]["alerts"]["vote_p"]]
    asys = next(n for n, r_ in noise.items() if any(k == "asystole" for _, k in r_["alerts"]["now_p"]))
    weak["noise"][asys]["alerts"]["vote_p"] = [[t_, "pause"] for t_, _ in weak["noise"][asys]["alerts"]["vote_p"]]
    with V.vote():
        ll, lok = M.slow_bar(lost)
        wl, wok = M.noise_bar(weak)
    check("vote_p's alerts 5 s later still in a J stream (10 s after now_p's): LOST, named with now_p's alert; an "
          "asystole sent as a pause in a K stream: LOST",
          not lok and f"LOST: {first}: {k0[1]} at {k0[0]:g} s" in ll[0] and not wok and "LOST: " in wl[0]
          and f"{asys}: asystole at" in wl[0] and unchanged(), ll[0])

    print("\nThe verdict\n")
    t0 = time.time()
    with V.vote(), M.versions():
        syn = TG.synthetic(TB.Sees(thr=1e9))
    big = copy.deepcopy(r)
    big["strips"] = []
    big["pauses"] = [TGSE.gap_row("pause", "pause") for _ in range(110)]
    for p in big["pauses"]:
        p["versions"]["vote_p"] = p["versions"].pop("gap_p")
    per = {"icentia_new/a": big, "icentia_new/b": copy.deepcopy(big), "edb/e": copy.deepcopy(big),
           "fantasia/f": copy.deepcopy(big), "cinc/a100l": cinc["a100l"], "cinc/a103s": cinc["a103s"],
           "cinc/a104l": cinc["a104l"]}
    for k in ("icentia_new/a", "icentia_new/b"):
        per[k]["now_p"][CHECK]["false"] = {"absence": 3}
        per[k]["vote_p"][CHECK]["false"] = {}
    lines, passed, chosen = V.verdict(per, syn, gsyn, True)
    flagged = [ln for ln in lines if any(w in ln for w in FAILING)]
    check("losing nothing, fewer false alerts on the new patients, every clean pause kept, J, K and the synthetic "
          "streams kept as kept() keeps them, CinC's long true alarm alerted, no error: PASS, it goes on once agreed; "
          "how much later reported; the search's lines left out",
          passed == {"vote_p": True} and chosen == "vote_p" and not flagged
          and lines[-1] == f"-> vote_p passes: it goes on once agreed ({V.WHAT})"
          and "  A. errors (beat model, records, built pauses' stretches and leftovers, J's and K's streams, CinC's "
              "alerts sent): 0" in lines
          and "     (C: an alert of vote_p's keeps now_p's when it is of the same family, as strong, at most 7.5 s "
              "later)" in lines
          and any(ln.startswith("  L. CinC 2015, alerts sent") for ln in lines)
          and any(ln.startswith("(reported) vote_p's alert against now_p's") for ln in lines)
          and not any("the search in" in ln for ln in lines) and "(reported) false alerts with the beat model "
          "check, by patch-on QRS (under 0.5 mV, at it or more, no template): records, now_p -> vote_p" in lines
          and unchanged(),
          f"{time.time() - t0:.0f} s\n" + "\n".join(lines))
    fails = {}
    bad = copy.deepcopy(per)
    bad["icentia_new/a"]["pauses"][0]["versions"]["vote_p"] = {"kind": None, "t": None, "in_window": None}
    fails["a clean built pause of the new patients missed (bar I)"] = bad
    bad = copy.deepcopy(per)
    for k in ("icentia_new/a", "icentia_new/b"):
        bad[k]["vote_p"][CHECK]["false"] = dict(bad[k]["now_p"][CHECK]["false"])
    fails["no cut on the new patients (bar F)"] = bad
    bad = copy.deepcopy(per)
    bad["cinc/a100l"]["sent"]["vote_p"][CHECK] = None
    fails["a long CinC true asystole vote_p does not alert on (bar L)"] = bad
    bad = copy.deepcopy(per)
    bad["cinc/a104l"] = broken
    fails["CinC's alerts sent that did not run (bar A)"] = bad
    for what, p in fails.items():
        lines, passed, chosen = V.verdict(p, syn, gsyn, True)
        check(f"{what}: FAIL, the vote stays off and the work on false alerts stops", passed == {"vote_p": False}
              and chosen is None and lines[-1] == "-> it does not pass: RATE_VOTE stays off, and the technical work "
                                                  "on the false alerts stops" and unchanged(), lines[-1])
    check("a J stream lost (bar J): FAIL", V.verdict(per, syn, lost, True)[1] == {"vote_p": False})
    late_syn = copy.deepcopy(syn)
    event = next(n for n, e in syn["event"].items() if e and syn["streams"]["now_p"][n]["alerts"]
                 and n not in PE.known_limit(syn) and any(V.FAMILY_OF.get(k) in V.VOTED_FAMILIES
                                                          for _, k in syn["streams"]["now_p"][n]["alerts"]))
    late_syn["streams"]["vote_p"][event]["alerts"] = [[t_ + 10.0, k] for t_, k in
                                                      late_syn["streams"]["vote_p"][event]["alerts"]]
    check("a synthetic event stream's alert 10 s later (bar C): FAIL", V.verdict(per, late_syn, gsyn, True)[1]
          == {"vote_p": False}, event)
    few = copy.deepcopy(per)
    for k in ("icentia_new/a", "icentia_new/b"):
        few[k]["pauses"] = few[k]["pauses"][:99]
    short_only = {k: v for k, v in per.items() if k not in ("cinc/a100l", "cinc/a104l")}
    for what, p, why in (("now_p sending a pause alert on 198 clean ones only", few, "now_p sends a pause alert on "
                          "fewer than 200 clean built pauses of the new patients"),
                         ("no long CinC record with a true alarm", short_only, "no long CinC record with a true "
                          "asystole or bradycardia alarm")):
        lines, passed, chosen = V.verdict(p, syn, gsyn, True)
        check(f"{what}: not judged, the vote stays off", passed == {"vote_p": None} and chosen is None
              and lines[-1] == "-> not judged: RATE_VOTE stays off" and f"  -> not judged ({why})" in lines,
              lines[-2])
    check("a quick look is not judged", V.verdict(per, syn, gsyn, False)[1:] == ({"vote_p": None}, None)
          and unchanged())

    print("\nThe script\n")
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        before = {d: TB.snapshot(d) for d in ("checkpoints/rate_vote", "checkpoints/gap_search",
                                              "data/beat_check_extra")}
        raw, extra, out, cdir = tmp / "raw", tmp / "extra", tmp / "out", tmp / "cinc"
        gate, beat = tmp / "gate.pt", tmp / "beat.pt"
        cdir.mkdir()
        x, idx = TC.long_record(sec=900.0, seed=3)
        for nme in TM.names_not_test("edb", [f"e0{k:03d}" for k in range(103, 200)], 1):
            TM.write(raw / "edb", nme, x, idx, sig_name=("V5",))
        for nme in TM.names_not_test("fantasia", [f"f{g}{a_}{k:02d}" for g in (1, 2) for a_ in "oy"
                                                  for k in range(1, 11)], 1):
            TM.write(raw / "fantasia", nme, x, idx, sig_name=("RESP", "ECG"), ann="ecg", other=np.zeros(len(x)))
        write_cinc(cdir, "a100l", "Asystole", True, 330.0, (288.0, 330.0), seed=5)
        (extra / "icentia11k").mkdir(parents=True)
        for k, name in enumerate(EARLIER):
            (extra / "icentia11k" / name).write_text(json.dumps({"accepted": order[k:k + 1], "skipped": {}}))
        for p in G.SEEN[:1]:
            TM.write(extra / "icentia11k" / Path(BM.rel(p)).parent, f"{p}_s00", x, idx)

        def fetch(p, ex):
            TM.write(Path(ex) / "icentia11k" / Path(BM.rel(p)).parent, f"{p}_s00", x, idx)
            return ""

        keep = (BM.fetch, V.N_ICENTIA, BC.RG.gate_blocks, BC.segmenter, TG.synthetic, V.vote_synthetic,
                M.MIN_PAUSE_ALERTED)
        BM.fetch, V.N_ICENTIA, TG.synthetic, V.vote_synthetic, M.MIN_PAUSE_ALERTED = (fetch, 2, (lambda model: syn),
                                                                                      (lambda: gsyn), 8)
        args = ["--raw", str(raw), "--extra", str(extra), "--cinc", str(cdir), "--gate-ckpt", str(gate),
                "--beat-ckpt", str(beat), "--cache-dir", str(tmp), "--workers", "1", "--out", str(out)]
        t0 = time.time()
        try:
            check("download only: the 2 new patients after the ten runs' fetched, then stops",
                  V.main(args + ["--download-only"]) == 0
                  and json.loads((extra / "icentia11k" / V.SELECTION_FILE).read_text())["accepted"]
                  == [order[10], order[11]] and unchanged())
            check("no quality gate: refused", V.main(args) == 1)
            gate.write_text("{}")
            beat.write_text("{}")
            BC.RG.gate_blocks = lambda ckpt, sig: None
            BC.segmenter = lambda ckpt: TB.Sees(thr=1e9)
            rc = V.main(args)
        finally:
            (BM.fetch, V.N_ICENTIA, BC.RG.gate_blocks, BC.segmenter, TG.synthetic, V.vote_synthetic,
             M.MIN_PAUSE_ALERTED) = keep
        res = json.loads((out / V.OUT_FILE).read_text()) if (out / V.OUT_FILE).exists() else {}
        recs = res.get("records", {})
        ps = [p for r_ in recs.values() for p in r_.get("pauses", []) if p["built"]]
        lines = res.get("lines", [])
        f_line = [ln for ln in lines if "F. false alerts per 24 h" in ln]
        flagged = [ln for ln in lines if any(w in ln for w in FAILING)]
        check("a judged run on fake data, every record 0.3 mV with a 2 mV artifact: eight pauses built in each; the "
              "artifact's only false alert is an asystole, which the vote never holds, so no cut: FAIL by bar F alone, "
              "the vote stays off; CinC's alerts sent kept; the one looked at reported; written only to --out; the "
              "rest as it was",
              rc == 0 and len(recs) == 6 and res.get("judged") is True and res.get("passed") == {"vote_p": False}
              and res.get("chosen") is None and res.get("rule") == [3, 4]
              and lines[-1] == "-> it does not pass: RATE_VOTE stays off, and the technical work on the false alerts "
                               "stops"
              and len(f_line) == 1 and f_line[0].endswith("NOT LOWER") and flagged == f_line
              and res.get("seen") == list(G.SEEN[:1]) and len(ps) == 32
              and res.get("cinc_sent", {}).get("long", {}).get("asystole", {}).get("true") == 1
              and all("delay" in r_ for k, r_ in recs.items() if not k.startswith("cinc/"))
              and res.get("vote_synthetic", {}).get("slow") and res.get("pictures") == [] and unchanged()
              and all(TB.snapshot(d) == v for d, v in before.items()),
              f"rc {rc}, notes {res.get('notes')}, built {len(ps)}, {time.time() - t0:.0f} s\n" + "\n".join(lines))

    print("\n" + ("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
