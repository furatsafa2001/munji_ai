"""The second search's evaluation (experiments/gap_search_eval.py), on built records, a fake PhysioNet and a stand-in
beat model: what it switches and puts back, the patients already used, the search's tally, a record's and a CinC
alarm's job over now_p and gap_p, bar I, J's and K's streams and their bars, the verdict, the pictures and the script.

    python tests/test_gap_search_eval.py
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
import carry_final_eval as CFIN  # noqa: E402
import carry_fix_eval as CF  # noqa: E402
import carry_recheck_eval as G  # noqa: E402
import gap_search_eval as M  # noqa: E402
import p_wave_eval as PE  # noqa: E402
import real_check as RC  # noqa: E402
import template_guard_eval as TG  # noqa: E402
import test_beat_check_eval as TB  # noqa: E402
import test_beat_check_more as TM  # noqa: E402
import test_carry_final_eval as TCF  # noqa: E402
import test_carry_recheck_eval as TC  # noqa: E402
import test_detector_compare as TD  # noqa: E402
import test_gap_search as TGS  # noqa: E402
import test_template_guard_eval as TGT  # noqa: E402

from munji_ai import config as C  # noqa: E402
from munji_ai.rules import gap_search as GS  # noqa: E402
from munji_ai.rules import rate_engine as R  # noqa: E402

FS = C.TARGET_FS
WIN = int(C.RULES_WINDOW_SEC * FS)
STEP = int(C.RULES_STRIDE_SEC * FS)
CHECK, OURS = BC.CHECK, BC.OURS
EARLIER = TCF.EARLIER + (CFIN.SELECTION_FILE,)              # the nine earlier runs' selection files
AS_IMPORTED = {"set_version": TG.set_version, "restore": TG.restore, "reports": CF.reports,
               "pause_case": G.pause_case, "steps": G.STEPS, "draw": G.draw}
SHAPES = ({}, dict(qt=0.50, t_sd=0.07, t_mv=0.35), dict(qt=0.52, t_sd=0.06, t_mv=0.6), dict(pr=0.32),
          dict(pr=0.34, p_share=0.6), dict(pr=0.32, p_share=0.5, p_sd=0.015),
          dict(pr=0.32, qt=0.50, t_sd=0.07, t_mv=0.35))      # tests/test_gap_search.py's seven
FAILING = ("WORSE", "LOST", "LOWER", "HIGHER", "REACHES ZERO", "MISSED OR WEAKER", "FAILED")   # a bar's words
ok = True


def check(name, cond, detail=""):
    global ok
    ok = ok and bool(cond)
    print(f"  {'PASS' if cond else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))


def unchanged() -> bool:
    """template_guard_eval, carry_recheck_eval, carry_fix_eval and the app's switches as imported."""
    return (TG.set_version is AS_IMPORTED["set_version"] and TG.restore is AS_IMPORTED["restore"]
            and CF.reports is AS_IMPORTED["reports"] and TG.RUN == tuple(TG.FLAGS)
            and TG.VERSIONS == TG.RUN + (TG.SIZED,) and TG.REPORTED == "carry_a" and G.VERSIONS == TG.RUN
            and G.STEPS == AS_IMPORTED["steps"] and G.MARKS == ("judge_local",) + TG.RUN
            and G.PAUSES_PER_RECORD == 4 and G.pause_case is AS_IMPORTED["pause_case"] is CFIN.KEEP_CASE
            and G.draw is AS_IMPORTED["draw"] and TGT.switches() == TG.DEFAULTS and GS.GAP_SEARCH is False
            and not M._KEEP)


def gap_row(now, gap, clean=True, kind="block", gap_sec=4.5, t=100.0, t_gap=None) -> dict:
    """A built pause's row as carry_final_eval.pause_case gives it, now_p's and gap_p's alert on it given."""
    got = {"now_p": {"kind": now, "t": None if now is None else t, "in_window": now},
           "gap_p": {"kind": gap, "t": None if gap is None else (t if t_gap is None else t_gap), "in_window": gap}}
    return {"centre": 1000, "start": 0, "kind": kind, "gap_sec": gap_sec, "built": True, "gap": [0, 1200],
            "gap_len_sec": gap_sec, "errors": [], "local": {"verdict": RC.REAL, "why": "quiet"}, "labels": now,
            "versions": got, "same_ref": True, "clean": clean, "left_max_mv": 0.05 if clean else 0.4,
            "left_max_share": 0.05 if clean else 0.4, "n_taken": 5, "noise_mv": 0.03}


def rec(rows: list, group="under") -> dict:
    return {"group": group, "pauses": rows}


def the_pauses(n_pause=200, n_asys=50) -> dict:
    """The new patients' clean built pauses (n_pause a pause alert, n_asys an asystole, gap_p as now_p), EDB's clean
    and Fantasia's not."""
    return {"icentia_new/a": rec([gap_row("pause", "pause") for _ in range(n_pause)]),
            "icentia_new/b": rec([gap_row("asystole", "asystole", kind="asystole", gap_sec=8.0)
                                  for _ in range(n_asys)], group="over"),
            "edb/e": rec([gap_row("asystole", "asystole", kind="asystole", gap_sec=8.0) for _ in range(30)]),
            "fantasia/f": rec([gap_row("pause", "pause", clean=False) for _ in range(30)])}


def missed_window(qrs=0.4) -> tuple:
    """(x, the stand-in detector, template, P wave): a 40 s window at 70 bpm whose beats from 18 to 22 s the detector
    misses (test_gap_search.missing): a pause the search can take away."""
    t = np.arange(0.5, C.RULES_WINDOW_SEC - 0.3, 60.0 / 70.0)
    tpl, pw = TGS.patch_on(qrs)
    return TGS.ecg(C.RULES_WINDOW_SEC, t, qrs, seed=7), TGS.missing(t[(t > 18) & (t < 22)]), tpl, pw


def boom(*a, **k):
    raise RuntimeError("boom")


def main() -> int:
    print("What it runs, and what it switches\n")
    check("now_p and gap_p; after the nine earlier runs (carry_final_eval.py's eight and itself), its own selection "
          "file; eight pauses a record; clean under 0.15 mV; bar I judged from 200 pause alerts of now_p on the new "
          "patients' clean built pauses (none missed of 200: the share missed under 1.5% at 95%, 3 / 200); the rest "
          "as imported",
          M.RUN == ("now_p", "gap_p") and [v for v, _, _ in M.STEPS] == ["gap_p"]
          and M.AFTER == CFIN.AFTER + (CFIN.SELECTION_FILE,) == EARLIER and len(set(M.AFTER)) == 9
          and M.SELECTION_FILE not in M.AFTER and M.PAUSES_PER_RECORD == 8 and M.CLEAN_MV == CFIN.CLEAN_MV == 0.15
          and M.MIN_PAUSE_ALERTED == 200 and 3 / M.MIN_PAUSE_ALERTED <= 0.015 and M.JUDGED_TAG == "icentia_new"
          and unchanged())
    check("J: 30 to 39 bpm (under the urgent line, 40), every slow interval longer than the search's 1.5 s; "
          "test_gap_search.py's seven shapes; QRS 1.0, 0.4, 0.3 mV; 168 streams with the P wave and without",
          all(30 <= b < C.NOTIFY_BRADY_URGENT_BPM for b in M.SLOW_BPM) and 60.0 / max(M.SLOW_BPM) > C.GAP_BRADY_RR_SEC
          and min(M.SLOW_BPM) == 30 and max(M.SLOW_BPM) == 39 and tuple(m for _, m in M.SHAPES) == SHAPES
          and M.SLOW_QRS_MV == (1.0, 0.4, 0.3) and M.SLOW_SEC >= 4 * C.NOTIFY_SUSTAIN_SEC
          and 2 * len(M.SHAPES) * len(M.SLOW_BPM) * len(M.SLOW_QRS_MV) == 168)
    check("K: test_gap_search.py's four noises, read just under the quiet line (0.49 of 0.5 mV); a pause and an "
          "asystole (4.5 and 8 s); QRS 1.0 to 0.2 mV; 3 seeds; 96 streams",
          M.NOISES == TGS.NOISES and M.NOISE_PTP_MV == 0.49 < C.ABSENCE_MAX_PTP_MV
          and C.PAUSE_WARNING_SEC < M.NOISE_GAP_SEC[0] < C.ASYSTOLE_CRITICAL_SEC < M.NOISE_GAP_SEC[1]
          and M.NOISE_QRS_MV == (1.0, 0.4, 0.3, 0.2)
          and len(M.NOISES) * len(M.NOISE_QRS_MV) * len(M.NOISE_GAP_SEC) * len(M.NOISE_SEEDS) == 96)

    with M.versions():
        inside = (TG.RUN == TG.VERSIONS == G.VERSIONS == M.RUN and TG.REPORTED == "gap_p" and G.STEPS == M.STEPS
                  and G.MARKS == ("judge_local", "now_p", "gap_p") and G.PAUSES_PER_RECORD == 8
                  and G.pause_case is M.pause_case and CF.reports is M.reports and TG.set_version is M.set_version
                  and TG.restore is M.restore)
        TG.set_version("gap_p")
        on = GS.GAP_SEARCH, TGT.switches()
        TG.set_version("now_p")
        off = GS.GAP_SEARCH, TGT.switches()
        TG.set_version("gap_p")
        TG.restore()
        back = GS.GAP_SEARCH, TGT.switches()
        with M.versions():
            nested = TG.RUN == M.RUN
        still = TG.RUN == M.RUN and CF.reports is M.reports and G.pause_case is M.pause_case
    now_p = (True, False, False, False, False)                  # P_WAVE_CHECK on, every memory switch off
    check("inside: carry_recheck_eval and template_guard_eval run now_p and gap_p, eight pauses a record measured as "
          "carry_final_eval measures them, carry_fix_eval.reports tallied; gap_p is now_p with the search on; restore "
          "puts the switches back, the search's too; a second versions() inside changes nothing; all put back after",
          inside and on == (True, now_p) and off == (False, now_p) and back == (False, TG.DEFAULTS) and nested
          and still and unchanged(), f"{on} {off} {back}")
    try:
        with M.versions():
            TG.set_version("gap_p")
            raise RuntimeError("inside")
    except RuntimeError:
        pass
    check("an error inside: all put back, the search off", unchanged())

    print("\nThe new patients\n")
    order = CF.pool()
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        extra, raw = tmp / "extra", tmp / "raw"
        (extra / "icentia11k").mkdir(parents=True)
        for k, name in enumerate(EARLIER[:8]):
            (extra / "icentia11k" / name).write_text(json.dumps({"accepted": order[k:k + 1], "skipped": {}}))
        fetched = []

        def stub(p, ex):
            fetched.append(p)
            return ""

        try:
            M.select_new(extra, 2, raw, set(), log=lambda m: None, fetcher=stub)
            refused = False
        except FileNotFoundError:
            refused = True
        check("without carry_final_eval.py's selection: refused (no knowing which patients are new)",
              refused and not fetched and unchanged())
        mine = {"accepted": order[8:9], "skipped": {order[9]: "PhysioNet has no .atr"}}
        (extra / "icentia11k" / CFIN.SELECTION_FILE).write_text(json.dumps(mine))
        sel = M.select_new(extra, 2, raw, set(), log=lambda m: None, fetcher=stub)
        saved = json.loads((extra / "icentia11k" / M.SELECTION_FILE).read_text())
        check("the next in carry_fix_eval.pool()'s order after all nine took or skipped, kept in its own file; the "
              "earlier selection files as they were",
              sel["accepted"] == order[10:12] and sel["left_out"] == 10 and saved["accepted"] == order[10:12]
              and saved["after"] == list(M.AFTER)
              and json.loads((extra / "icentia11k" / CFIN.SELECTION_FILE).read_text()) == mine
              and TG.SELECTION_FILE == "selection_template_guard.json" and unchanged(), f"{sel}")

    print("\nWhat the search did, tallied\n")
    x, det, tpl, pw = missed_window()
    M._TALLY.clear()
    reps = {}
    try:
        R.detect_beats = det
        with M.versions():
            for v in M.RUN:
                TG.set_version(v)
                reps[v], _ = CF.reports(x, np.zeros(0, np.int64), False, None, STEP, pw, tpl)
            TG.restore()
    finally:
        R.detect_beats = TGS.DETECT
    t = M.plain(M._TALLY["record"])
    gs = reps["gap_p"][OURS].gap_search
    check("a window whose beats from 18 to 22 s the detector misses: now_p sends the pause; gap_p finds the beats "
          "and takes it away; one window each tallied, timed, the search's verdict and the beats kept counted",
          TGS.sent(reps["now_p"][OURS]) == ["pause"] and reps["now_p"][OURS].gap_search is None
          and TGS.sent(reps["gap_p"][OURS]) == [] and gs.outcome == {"pause": GS.WITHHELD}
          and t["windows"] == {"now_p": 1, "gap_p": 1} and t["seconds"]["now_p"] > 0 and t["seconds"]["gap_p"] > 0
          and t["searched"] == 1 and t["outcome"] == {f"pause: {GS.WITHHELD}": 1} and t["added"] == len(gs.added) >= 3
          and t["errors"] == 0 and t["why"] == {} and unchanged(), f"{t}")
    M._TALLY.clear()
    keep_judge = GS._judge
    try:
        R.detect_beats, GS._judge = det, boom
        with M.versions():
            TG.set_version("gap_p")
            rep, _ = CF.reports(x, np.zeros(0, np.int64), False, None, STEP, pw, tpl)
            TG.restore()
    finally:
        R.detect_beats, GS._judge = TGS.DETECT, keep_judge
    te = M.plain(M._TALLY["record"])
    per_e = {"icentia_new/a": {"gap_search": {"record": te}}, "edb/e": {"gap_search": {"built": copy.deepcopy(te)}}}
    check("a search that ends in an error: the pause sent; the error counted and kept by name, for bar A, wherever "
          "it came from", TGS.sent(rep[OURS]) == ["pause"] and te["errors"] == 1 and te["why"] == {"error": 1}
          and te["error_text"] == ["error: RuntimeError: boom"] and te["outcome"] == {f"pause: {GS.NOT_JUDGED}": 1}
          and M.search_errors(per_e) == 2 and M.merged([t, te])["windows"] == {"now_p": 1, "gap_p": 2}
          and unchanged(), f"{te}")

    print("\nA record's job and a CinC alarm's\n")
    keep_seg = BC.segmenter
    BC.segmenter = lambda ckpt: TB.Sees(thr=1e9)
    t0 = time.time()
    try:
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            pid = BM.candidates()[20]
            xr, ir = TC.long_record(sec=900.0)
            TM.write(tmp / "extra" / "icentia11k" / Path(BM.rel(pid)).parent, f"{pid}_s00", xr, ir)
            job = ("icentia_new", "icentia11k", f"{pid}_s00", tmp / "extra", None, "x.pt", 0, True)
            tag, name, r, note = M.record_job(job)
            TD.write_cinc(tmp, "a100l", "Asystole", True, stop_at=288.0)
            ctag, cname, cinc, cnote = M.cinc_job((str(tmp / "a100l.hea"), None, "x.pt"))
    finally:
        BC.segmenter = keep_seg
    check("run", r is not None and cinc is not None, f"{note} {cnote}; {time.time() - t0:.0f} s")
    ps = r["pauses"]
    gr, gb = r["gap_search"]["record"], r["gap_search"]["built"]
    check("a 15 min record, 0.3 mV beats, a 2 mV artifact and a real 8 s pause: now_p and gap_p run; eight pauses, "
          "CASES in turn, each built one measured; the search's tally: every analysed window of each version, the "
          "real pause and the built ones searched; template_guard_eval and the rest as they were after",
          {"now_p", "gap_p"} <= set(r) and "carry_a" not in r and len(ps) == 8
          and [(p["kind"], p["gap_sec"]) for p in ps] == [G.CASES[k % 4] for k in range(8)]
          and all(p["built"] and p["clean"] in (True, False) for p in ps)
          and gr["windows"] == {"now_p": r["now_p"]["used"], "gap_p": r["gap_p"]["used"]}
          and gb["windows"]["now_p"] == gb["windows"]["gap_p"] > 0 and gr["searched"] > 0 and gb["searched"] > 0
          and gr["errors"] == gb["errors"] == 0 and unchanged(),
          f"record {gr['windows']} searched {gr['searched']} {gr['outcome']}; built {gb['windows']} searched "
          f"{gb['searched']} {gb['outcome']}")
    check("the built pauses' alerts: gap_p as now_p on every one (a true pause: nothing to find)",
          all(p["versions"]["gap_p"]["kind"] == p["versions"]["now_p"]["kind"] is not None for p in ps),
          "; ".join(f"{p['kind']} {p['gap_sec']}: {p['versions']['now_p']['kind']} -> {p['versions']['gap_p']['kind']}"
                    for p in ps))
    every = {v: cinc[v]["windows"] for v in M.RUN}
    check("CinC 2015, a true asystole: raised in both, every window of each version tallied",
          cinc["now_p"]["raised"][CHECK] and cinc["gap_p"]["raised"][CHECK]
          and cinc["gap_search"]["cinc"]["windows"] == every and unchanged(), f"{every}")

    print("\nBar I, on the new patients' clean built pauses\n")
    per = the_pauses()
    lines, passed, judged = M.pause_bar(per)
    check("200 pause alerts and 50 asystoles of now_p on clean ones of the new patients, gap_p on every one as strong: "
          "ok, judged; each case reported",
          passed and judged and lines[0] == "I. built true pauses, clean (every leftover under 0.15 mV), of the new "
                                            "patients: 250 of the 250 built in 2 records; now_p alerts on 250 (200 as "
                                            "a pause, 50 as an asystole); gap_p on every one, as strong   ok"
          and "   (reported) built block of 4.5 s: now_p alerts on 200 clean ones, gap_p misses or sends less on 0"
              in lines and unchanged(), "\n".join(lines))
    bad = copy.deepcopy(per)
    bad["icentia_new/a"]["pauses"][7] = gap_row("pause", None)
    bad["icentia_new/b"]["pauses"][0] = gap_row("asystole", "pause", kind="asystole", gap_sec=8.0)
    lines, passed, judged = M.pause_bar(bad)
    check("a pause missed, and an asystole sent as a pause, on clean ones of the new patients: FAIL, both named",
          not passed and judged and "MISSED OR WEAKER (2): a at 0 s (block 4.5 s: pause -> none), b at 0 s (asystole "
                                    "8.0 s: asystole -> pause)" in lines[0], lines[0])
    bad = copy.deepcopy(per)
    bad["edb/e"]["pauses"][0] = gap_row("asystole", None, kind="asystole", gap_sec=8.0)
    bad["fantasia/f"]["pauses"][0] = gap_row("pause", None, clean=False)
    bad["icentia_new/a"]["pauses"] += [gap_row(None, "pause"), gap_row("pause", None, clean=False)]
    bad["icentia_new/a"]["pauses"][0] = gap_row("pause", "pause", t_gap=102.5)
    lines, passed, judged = M.pause_bar(bad)
    check("missed on a pause not clean, or on a clean one of EDB; an alert where now_p sends none; one 2.5 s later: "
          "reported, not judged",
          passed and judged and "gap_p misses or sends less than now_p on 2 of the 31 pauses not clean now_p alerts "
                                "on, and on 1 of the 30 clean ones of EDB and Fantasia; it alerts on 1 clean pauses "
                                "of the new patients now_p does not; its first alert on a clean one now_p alerts on: "
                                "later in 1 (by up to 2.5 s)" in lines[-1], lines[-1])
    few = the_pauses(n_pause=199, n_asys=120)
    lines, passed, judged = M.pause_bar(few)
    check("199 pause alerts (and 120 asystoles): not judged, so not passed; the asystoles do not count, the search "
          "never looks at them", not passed and not judged
          and "not judged (now_p sends a pause alert on fewer than 200)" in lines[0], lines[0])

    print("\nJ's and K's streams\n")
    keep_lists = M.SHAPES, M.SLOW_BPM, M.SLOW_QRS_MV, M.NOISES, M.NOISE_QRS_MV, M.NOISE_GAP_SEC, M.NOISE_SEEDS
    try:
        M.NOISES, M.NOISE_QRS_MV, M.NOISE_GAP_SEC, M.NOISE_SEEDS = ("muscle (20-40 Hz)",), (0.4,), (4.5,), (2,)
        (name, kind, xk, qrs, gap), = M.noise_streams()
        before = M.sinus_times(0.5, M.SINUS_SEC)
        nxt = before[-1] + gap
        after = M.sinus_times(nxt, nxt + M.AFTER_PAUSE_SEC)
        clean = PE.on_path(M.beats_mv(after[-1] + 1.0, np.r_[before, after], qrs, seed=2))
        a = int(round((before[-1] + C.GAP_TRIM_AFTER_SEC) * FS))
        b = int(round((nxt - C.GAP_TRIM_BEFORE_SEC) * FS))
        inside = float(np.ptp(xk[a:b]))
        check("a K stream: a true pause of 4.5 s, its noise read just under 0.49 mV peak to peak between the engine's "
              "trims and nowhere else",
              name == "muscle (20-40 Hz), QRS 0.4 mV, a true pause of 4.5 s, seed 2" and 0.47 < inside < 0.49
              and np.array_equal(xk[:a], clean[:a]) and np.array_equal(xk[b:], clean[b:])
              and float(np.ptp(clean[a:b])) < 0.1, f"{inside:.4f} mV inside, {float(np.ptp(clean[a:b])):.3f} without")
        M.SHAPES = (M.SHAPES[0], M.SHAPES[4])
        M.SLOW_BPM, M.SLOW_QRS_MV = (30.0, 39.0), (1.0, 0.3)
        M.NOISES, M.NOISE_QRS_MV, M.NOISE_GAP_SEC, M.NOISE_SEEDS = (TGS.NOISES[0], TGS.NOISES[2]), (1.0, 0.3), \
            (4.5, 8.0), (1,)
        t0 = time.time()
        gsyn = M.gap_synthetic()
        took = time.time() - t0
        jl, jok = M.slow_bar(gsyn)
        kl, kok = M.noise_bar(gsyn)
        keep_learnt = CF.learnt
        CF.learnt = boom
        try:
            broken, errors = M.streamed_each(M.noise_streams()[:1], False)
        finally:
            CF.learnt = keep_learnt
    finally:
        M.SHAPES, M.SLOW_BPM, M.SLOW_QRS_MV, M.NOISES, M.NOISE_QRS_MV, M.NOISE_GAP_SEC, M.NOISE_SEEDS = keep_lists
    slow = gsyn["slow"]
    normal = [r_ for n, r_ in slow.items() if n.startswith("normal,")]
    check("J, fewer of them (normal and a P wave of 0.6 of the QRS; 30 and 39 bpm; QRS 1.0 and 0.3 mV; the P wave and "
          "none): 16 streams, a template learnt in each; now_p sends a bradycardia alert in every normal one (where "
          "it sends none, as where the detector counts a large P wave, there is nothing to keep); gap_p keeps every "
          "alert, no later: ok",
          len(slow) == 16 and all(r_["template"] for r_ in slow.values()) and len(normal) == 8
          and all(any("bradycardia" in k for _, k in r_["alerts"]["now_p"]) for r_ in normal) and jok
          and jl[0].endswith("ok") and not gsyn["errors"] and unchanged(), f"{took:.0f} s\n" + "\n".join(jl))
    check("K, fewer of them (Gaussian and wander; QRS 1.0 and 0.3 mV; 4.5 and 8 s): 8 streams; now_p alerts in some, "
          "gap_p keeps every alert, no later: ok",
          len(gsyn["noise"]) == 8 and kok and kl[0].endswith("ok")
          and 0 < sum(bool(r_["alerts"]["now_p"]) for r_ in gsyn["noise"].values()) <= 8, "\n".join(kl))
    check("a stream that does not run: named, the others go on (bar A counts it)",
          broken == {} and len(errors) == 1 and errors[0].endswith(": RuntimeError: boom") and unchanged(), f"{errors}")
    first = next(n for n, r_ in slow.items() if r_["alerts"]["now_p"])
    lost = copy.deepcopy(gsyn)
    lost["slow"][first]["alerts"]["gap_p"] = []
    late = copy.deepcopy(gsyn)
    late["slow"][first]["alerts"]["gap_p"] = [[t_ + 2.5, k] for t_, k in late["slow"][first]["alerts"]["gap_p"]]
    k0 = slow[first]["alerts"]["now_p"][0]
    none = copy.deepcopy(gsyn)
    for r_ in none["noise"].values():
        r_["alerts"]["now_p"] = []
    check("gap_p sending nothing in one J stream, or its alerts 2.5 s later: LOST, named with now_p's alert; now_p "
          "alerting in no K stream: FAILED (the streams are not what they should be)",
          not M.slow_bar(lost)[1] and f"LOST: {first}: {k0[1]} at {k0[0]:g} s" in M.slow_bar(lost)[0][0]
          and not M.slow_bar(late)[1] and "LOST: " in M.slow_bar(late)[0][0]
          and not M.noise_bar(none)[1] and M.noise_bar(none)[0][0].endswith("FAILED: now_p alerts in none, so the "
                                                                            "streams are not what they should be"),
          M.slow_bar(lost)[0][0])

    print("\nThe verdict\n")
    with M.versions():
        syn = TG.synthetic(TB.Sees(thr=1e9))
    big = copy.deepcopy(r)
    big["strips"] = []
    big["pauses"] = [gap_row("pause", "pause") for _ in range(110)]
    per = {"icentia_new/a": big, "icentia_new/b": copy.deepcopy(big), "edb/e": copy.deepcopy(big),
           "fantasia/f": copy.deepcopy(big), "cinc/a100l": cinc, "cinc/b187l": copy.deepcopy(cinc)}
    for k in ("icentia_new/a", "icentia_new/b"):
        per[k]["now_p"][CHECK]["false"] = {"brady": 3}
        per[k]["gap_p"][CHECK]["false"] = {}
    lines, passed, chosen = M.verdict(per, syn, gsyn, True)
    check("losing nothing, fewer false alerts on the new patients, every clean pause kept, J and K kept, no error: "
          "PASS, it goes on once agreed; the search's work and the clean pauses reported",
          passed == {"gap_p": True} and chosen == "gap_p"
          and lines[-1] == f"-> gap_p passes: it goes on once agreed ({M.WHAT})"
          and "  A. errors (beat model, records, built pauses' stretches and leftovers, the search, J's and K's "
              "streams): 0" in lines
          and any(ln.startswith("  I. built true pauses, clean") for ln in lines)
          and any(ln.startswith("  J. a true sinus bradycardia") for ln in lines)
          and any(ln.startswith("  K. a true pause") for ln in lines)
          and any(ln.startswith("(reported) the search in gap_p's windows") for ln in lines)
          and any(ln.startswith("(reported) a rate window's analysis") for ln in lines)
          and any(ln.startswith("(reported) built pauses clean") for ln in lines) and unchanged(), "\n".join(lines))
    fails = {}
    bad = copy.deepcopy(per)
    bad["icentia_new/a"]["pauses"][0] = gap_row("pause", None)
    fails["a clean built pause of the new patients missed (bar I)"] = bad
    bad = copy.deepcopy(per)
    for k in ("icentia_new/a", "icentia_new/b"):
        bad[k]["gap_p"][CHECK]["false"] = dict(bad[k]["now_p"][CHECK]["false"])
    fails["no cut on the new patients (bar F)"] = bad
    bad = copy.deepcopy(per)
    bad["edb/e"]["gap_search"] = {"record": te}
    fails["a search that ended in an error (bar A)"] = bad
    for what, p in fails.items():
        lines, passed, chosen = M.verdict(p, syn, gsyn, True)
        check(f"{what}: FAIL, the search stays off", passed == {"gap_p": False} and chosen is None
              and lines[-1] == "-> it does not pass: GAP_SEARCH stays off" and unchanged(), lines[-1])
    for what, g in (("a J stream lost (bar J)", lost), ("now_p alerting in no K stream (bar K)", none),
                    ("a J or K stream that did not run (bar A)", dict(gsyn, errors=errors))):
        check(f"{what}: FAIL", M.verdict(per, syn, g, True)[1] == {"gap_p": False})
    few_per = copy.deepcopy(per)
    for k in ("icentia_new/a", "icentia_new/b"):
        few_per[k]["pauses"] = few_per[k]["pauses"][:99]
    lines, passed, chosen = M.verdict(few_per, syn, gsyn, True)
    check("now_p sending a pause alert on 198 clean ones only: not judged, the search stays off",
          passed == {"gap_p": None} and chosen is None and lines[-1] == "-> not judged: GAP_SEARCH stays off"
          and any("now_p sends a pause alert on fewer than 200 clean built pauses of the new patients" in ln
                  for ln in lines))
    check("a quick look is not judged", M.verdict(per, syn, gsyn, False)[1:] == ({"gap_p": None}, None)
          and unchanged())

    print("\nThe pictures\n")
    st = G.strip(np.sin(np.arange(WIN) / 20.0), 0, [100, 300], (400, 2400),
                 {"judge_local": [500], "now_p": [100, 300], "gap_p": [100, 300, 1200]},
                 "rec at 0 s: built block of 4.5 s (judge_local real); alert now_p pause, gap_p none\nclean: the "
                 "largest leftover 0.07 mV", 0)
    seen = {}

    def spy(strips, out):
        seen.update(marks=[sorted(s["marks"]) for s in strips], MARKS=G.MARKS, VERSIONS=G.VERSIONS)
        return AS_IMPORTED["draw"](strips, out)

    G.draw = spy
    try:
        with tempfile.TemporaryDirectory() as tmp:
            files = M.draw([st, dict(st, rank=3), None], Path(tmp) / "pics")
            size = Path(files[0]).stat().st_size if files else 0
    finally:
        G.draw = AS_IMPORTED["draw"]
    check("drawn by carry_recheck_eval.draw, gap_p's beats in the colour it knows (carry_g's), the legend naming "
          "gap_p; the strips as they were; carry_recheck_eval as it was after",
          len(files) == 1 and size > 10000 and seen["marks"] == [["carry_g", "judge_local", "now_p"]] * 2
          and seen["MARKS"] == ("judge_local", "now_p", "carry_g") and seen["VERSIONS"] == ("now_p", "gap_p")
          and sorted(st["marks"]) == ["gap_p", "judge_local", "now_p"] and unchanged(), f"{seen}")

    print("\nThe script\n")
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        before = {d: TB.snapshot(d) for d in ("checkpoints/gap_search", "checkpoints/carry_final",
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
        TD.write_cinc(cdir, "a100l", "Asystole", True, stop_at=288.0)
        (extra / "icentia11k").mkdir(parents=True)
        for k, name in enumerate(EARLIER):
            (extra / "icentia11k" / name).write_text(json.dumps({"accepted": order[k:k + 1], "skipped": {}}))
        for p in G.SEEN[:1]:
            TM.write(extra / "icentia11k" / Path(BM.rel(p)).parent, f"{p}_s00", x, idx)

        def fetch(p, ex):
            TM.write(Path(ex) / "icentia11k" / Path(BM.rel(p)).parent, f"{p}_s00", x, idx)
            return ""

        keep = (BM.fetch, M.N_ICENTIA, BC.RG.gate_blocks, BC.segmenter, TG.synthetic, M.gap_synthetic,
                M.MIN_PAUSE_ALERTED)
        BM.fetch, M.N_ICENTIA, TG.synthetic, M.gap_synthetic, M.MIN_PAUSE_ALERTED = (fetch, 2, (lambda model: syn),
                                                                                     (lambda: gsyn), 8)
        args = ["--raw", str(raw), "--extra", str(extra), "--cinc", str(cdir), "--gate-ckpt", str(gate),
                "--beat-ckpt", str(beat), "--cache-dir", str(tmp), "--workers", "1", "--out", str(out)]
        t0 = time.time()
        try:
            check("download only: the 2 new patients after the nine runs' fetched, then stops",
                  M.main(args + ["--download-only"]) == 0
                  and json.loads((extra / "icentia11k" / M.SELECTION_FILE).read_text())["accepted"]
                  == [order[9], order[10]])
            check("no quality gate: refused", M.main(args) == 1)
            gate.write_text("{}")
            beat.write_text("{}")
            BC.RG.gate_blocks = lambda ckpt, sig: None
            BC.segmenter = lambda ckpt: TB.Sees(thr=1e9)
            rc = M.main(args)
        finally:
            (BM.fetch, M.N_ICENTIA, BC.RG.gate_blocks, BC.segmenter, TG.synthetic, M.gap_synthetic,
             M.MIN_PAUSE_ALERTED) = keep
        res = json.loads((out / M.OUT_FILE).read_text()) if (out / M.OUT_FILE).exists() else {}
        recs = res.get("records", {})
        ps = [p for r_ in recs.values() for p in r_.get("pauses", []) if p["built"]]
        lines = res.get("lines", [])
        f_line = [ln for ln in lines if "F. false alerts per 24 h" in ln]
        flagged = [ln for ln in lines if any(w in ln for w in FAILING)]
        tallied = [r_["gap_search"] for k, r_ in recs.items() if k.startswith("icentia_new/")]
        check("a judged run on fake data, every record 0.3 mV with a 2 mV artifact: eight pauses built in each, every "
              "one measured; the artifact's only false alert is an asystole, which the search never looks at, so no "
              "cut: FAIL by bar F alone, the search stays off; the tallies and J's and K's streams kept; the one "
              "looked at reported; written only to --out; the rest as it was",
              rc == 0 and len(recs) == 6 and res.get("judged") is True and res.get("passed") == {"gap_p": False}
              and res.get("chosen") is None and lines[-1] == "-> it does not pass: GAP_SEARCH stays off"
              and len(f_line) == 1 and f_line[0].endswith("NOT LOWER") and flagged == f_line
              and res.get("seen") == list(G.SEEN[:1]) and len(ps) == 32
              and all(t_["record"]["windows"]["gap_p"] > 0 and t_["built"]["searched"] > 0 for t_ in tallied)
              and res.get("gap_synthetic", {}).get("slow") and res.get("pictures") == [] and unchanged()
              and all(TB.snapshot(d) == v for d, v in before.items()),
              f"rc {rc}, notes {res.get('notes')}, built {len(ps)}, {time.time() - t0:.0f} s\n" + "\n".join(lines))

    print("\n" + ("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
