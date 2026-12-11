"""The T-wave count (experiments/t_wave_count.py), on built beats, CinC records and patients, a fake PhysioNet and a
stand-in beat model: the T wave's end against the built one, the rules and what they put back, the categories, a CinC
alarm's job, a new patient's job, the report, the pictures and the script.

    python tests/test_t_wave_count.py
"""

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
import gap_search_eval as GSE  # noqa: E402
import t_wave_count as M  # noqa: E402
import template_guard_eval as TG  # noqa: E402
import test_beat_check_eval as TB  # noqa: E402
import test_beat_check_more as TM  # noqa: E402
import test_cinc_asystole_why as TCA  # noqa: E402
import test_gap_search as TGS  # noqa: E402
import test_template_guard_eval as TGT  # noqa: E402

from munji_ai import config as C  # noqa: E402
from munji_ai.rules import gap_search as GS  # noqa: E402
from munji_ai.rules import rate_engine as R  # noqa: E402

FS = C.TARGET_FS
LONG_QT = dict(qt=0.45, t_sd=0.08, t_mv=0.9)                # a T wave past the 0.45 s trim: its end 0.61 s after R
ok = True


def check(name, cond, detail=""):
    global ok
    ok = ok and bool(cond)
    print(f"  {'PASS' if cond else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))


def put_back() -> bool:
    """The engine's gap rule and trim, the app's switches and the selection file as imported."""
    return (R.long_gaps is M._ENGINE_GAPS and R.GAP_TRIM_AFTER_SEC == C.GAP_TRIM_AFTER_SEC == 0.45
            and M._RULE == [M.NOW] and TGT.switches() == TG.DEFAULTS and GS.GAP_SEARCH is False
            and TG.AFTER == CF.AFTER + (CF.SELECTION_FILE,) and TG.SELECTION_FILE == "selection_template_guard.json")


def bump(x, at_sec, mv, sd=0.03):
    """A Gaussian of mv at at_sec added to x (a wave inside a gap that is no T wave)."""
    k = np.arange(len(x))
    return x + mv * np.exp(-0.5 * ((k - at_sec * FS) / (sd * FS)) ** 2)


def a_gap(x, beats) -> tuple:
    """(a, b, beat after) of the one gap over 3 s that is not quiet now and has a beat before it."""
    got = [(a, b, aft) for a, b, q, bef, aft in M._ENGINE_GAPS(x, TGS.at(beats), FS) if bef and not q]
    return got[0] if len(got) == 1 else (None, None, None)


def built_record(sec=450.0, seed=5) -> tuple:
    """(x, labelled beats): 40 bpm with LONG_QT's T wave; from 199 to 208 s a true pause, no beat and no label; from
    400 to 409 s five beats labelled and not on the trace (beats nobody could see)."""
    t = np.arange(1.0, sec - 1.0, 1.5)
    true_pause, unseen = (t > 200) & (t < 208), (t > 400) & (t < 408)
    x = TGS.ecg(sec, t[~(true_pause | unseen)], 1.0, seed=seed, **LONG_QT)
    return x, TGS.at(t[~true_pause])


def cinc_records(folder: Path) -> None:
    """a300l: true, LONG_QT's beats to 288 s, then nothing: unreadable now (the T wave past 0.45 s); a301s: false,
    the same with a slow 0.8 mV wave in the gap; a302s: true, a normal T wave; a303s: a sample missing in the 50 s;
    b100s: a bradycardia alarm."""
    t = np.arange(1.0, 288.0, 1.5)
    long_qt = TGS.ecg(300.0, t, 1.0, seed=2, **LONG_QT)
    loud = long_qt.copy()
    k = np.arange(int(291.0 * FS), int(300.0 * FS))
    loud[k] += 0.4 * np.sin(2 * np.pi * k / FS)
    normal = TGS.ecg(300.0, t, 1.0, seed=2)
    holed = long_qt.copy()
    holed[int(270 * FS):int(272 * FS)] = np.nan
    TCA.write(folder, "a300l", long_qt)
    TCA.write(folder, "a301s", loud, true=False)
    TCA.write(folder, "a302s", normal)
    TCA.write(folder, "a303s", holed)
    TCA.write(folder, "b100s", long_qt, alarm="Bradycardia")


def main() -> int:
    print("What it reads, and with what\n")
    check("three rules, now first; the floor today's trim (0.45 s), the cap 0.9 s (mean + 2 SD of the torsades groups: "
          "Kurita 0.753 + 2 x 0.058, Cho 0.716 + 2 x 0.099), the margin the CSE tolerance (30.6 ms); the paper's "
          "spans; "
          "four categories; 100 new patients after the ten earlier runs (gap_search_eval.py's selection last), its own "
          "selection file; the rest as imported",
          M.RULES == ("now", "t_end", "cap") and M.FLOOR_SEC == 0.45 and M.CAP_SEC == 0.9
          and abs(0.753 + 2 * 0.0575 - M.CAP_SEC) < 0.04 and abs(0.7164 + 2 * 0.0989 - M.CAP_SEC) < 0.02
          and M.MARGIN_SEC == 0.0306 and (M.T_PEAK_RR, M.T_SLOPE_RR, M.MIN_T_MV) == (0.7, 0.3, 0.05)
          and M.SMOOTH == 13 and len(M.CATEGORIES) == 4 and M.N_ICENTIA == 100
          and M.AFTER == GSE.AFTER + (GSE.SELECTION_FILE,) and len(set(M.AFTER)) == 10
          and M.AFTER[-1] == "selection_gap_search.json" and M.SELECTION_FILE not in M.AFTER and put_back())

    print("\nThe T wave's end, against the built one (a Gaussian's tangent meets its baseline two SDs past its peak)\n")
    got = []
    shapes = ((0.28, 0.06, 0.25, 70), (0.50, 0.07, 0.35, 40), (0.40, 0.08, 1.0, 35), (0.55, 0.09, 0.8, 30),
              (0.30, 0.05, -0.3, 70))
    for qt, sd, mv, bpm in shapes:
        t = np.arange(1.0, 39.0, 60.0 / bpm)
        x = TGS.ecg(40.0, t, 1.0, qt=qt, t_sd=sd, t_mv=mv, seed=3)
        m = M.t_end(x, int(TGS.at(t)[5]), TGS.at(t))
        got.append((qt + 2 * sd, m["end_sec"], qt, m["peak_sec"], mv, m["amp_mv"], m["rr_sec"], 60.0 / bpm))
    check("five shapes, normal to a long QT at 30 bpm, one T wave turned down: the end within 20 ms of the built one, "
          "the peak within 15 ms, the size within 15% and its sign kept, the RR the interval before the beat",
          all(e is not None and abs(e - want) <= 0.02 and abs(p - q) <= 0.015 and abs(a - mv) <= 0.15 * abs(mv)
              and abs(rr - rr_want) < 0.01 for want, e, q, p, mv, a, rr, rr_want in got),
          "; ".join(f"end {e:.3f} for {w:.3f}, peak {p:.3f} for {q:.2f}, {a:+.2f} mV for {mv:+.2f}"
                    for w, e, q, p, mv, a, *_ in got))
    t = np.arange(1.0, 39.0, 60.0 / 70.0)
    x = TGS.ecg(40.0, t, 1.0, t_mv=0.02, seed=3)
    small = M.t_end(x, int(TGS.at(t)[5]), TGS.at(t))
    edge = M.t_end(x, int(0.05 * FS), TGS.at(t))
    alone = M.t_end(x, int(TGS.at(t)[0]), TGS.at(t)[:1])
    median = M.t_end(x, int(TGS.at(t)[0]), TGS.at(t))
    check("a T wave under 50 uV: not measured, its size kept; a beat 50 ms into the window: no PQ segment; the first "
          "beat: the window's median RR, alone in it 1 s",
          small["end_sec"] is None and small["why"] == "a T wave under 50 uV" and abs(small["amp_mv"]) < 0.05
          and edge["end_sec"] is None and edge["why"] == "no PQ segment in the window"
          and alone["rr_sec"] == 1.0 and abs(median["rr_sec"] - 60.0 / 70.0) < 0.01,
          f"{small['why']}; {edge['why']}; {alone['rr_sec']}, {median['rr_sec']:.3f}")
    t = np.arange(1.0, 39.0, 2.0)
    x = TGS.ecg(40.0, t, 1.0, qt=1.1, t_sd=0.05, t_mv=0.6, seed=3)
    late = M.t_end(x, int(TGS.at(t)[5]), TGS.at(t))
    check("a wave peaking 1.1 s after R, at 30 bpm: no T peak sought past the cap",
          late["peak_sec"] is not None and late["peak_sec"] <= M.CAP_SEC + 1e-9, f"peak {late['peak_sec']}")
    check("t_end's trim: the end plus the margin, from 0.45 to 0.9 s; the cap when there is no end",
          M.trim_for({"end_sec": 0.30}) == 0.45 and abs(M.trim_for({"end_sec": 0.61}) - 0.6406) < 1e-9
          and M.trim_for({"end_sec": 1.2}) == 0.9 and M.trim_for({"end_sec": None}) == 0.9)

    print("\nThe rules\n")
    t = np.arange(1.0, 39.0, 1.5)
    t = t[(t < 15) | (t > 22.5)]                              # 9 s from the beat at 14.5 s to the one at 23.5 s
    x1 = TGS.ecg(40.0, t, 1.0, seed=3, **LONG_QT)
    a, b, aft = a_gap(x1, t)
    reps = {}
    for r_ in M.RULES:
        with M.rule(r_):
            inside = R.long_gaps is (M._ENGINE_GAPS if r_ == M.NOW else M.gaps_by_rule)
            reps[r_] = (TGS.run(x1, None, None, detector=TGS.given(TGS.at(t)), on=False), inside)
    check("a long QT before a 9 s pause: now, no asystole (the gap unreadable); t_end and the cap, an asystole; "
          "rate_engine.long_gaps the rule's while inside, the engine's after",
          a is not None and all(v[1] for v in reps.values()) and "asystole" not in reps["now"][0].kinds()
          and reps["now"][0].unreadable_gap_sec > 8.5 and "asystole" in reps["t_end"][0].kinds()
          and "asystole" in reps["cap"][0].kinds() and put_back(),
          str({k: sorted(v[0].kinds()) for k, v in reps.items()}))
    pk = TGS.at(t)
    row1 = M.gap_row(x1, a, b, aft, pk)
    t2 = np.arange(1.0, 39.0, 1.5)
    t2 = t2[(t2 < 15) | (t2 > 22.5)]
    x2 = bump(TGS.ecg(40.0, t2, 1.0, qt=0.25, t_sd=0.05, t_mv=1.0, seed=3), 14.5 + 0.7, 0.6)
    t3 = np.r_[0.12, np.arange(9.12, 39.0, 1.5)]                # the gap's beat 0.12 s into the window: no PQ segment
    x3 = TGS.ecg(40.0, t3, 1.0, seed=3, **LONG_QT)
    x4 = TGS.ecg(40.0, t2, 1.0, seed=3)
    k = np.arange(int(17.0 * FS), int(21.0 * FS))
    x4[k] += 0.4 * np.sin(2 * np.pi * k / FS)
    rows = [row1] + [M.gap_row(x_, *a_gap(x_, tt), TGS.at(tt)) for x_, tt in ((x2, t2), (x3, t3), (x4, t2))]
    check("the categories, the first that holds: the long QT, the T wave; a 0.6 mV wave 0.7 s after a beat whose tall "
          "T wave ends by 0.4 s, past the T wave's end; the long QT's beat too near the window's start to measure, T "
          "end not measured; a slow wave in the gap's middle, more than the T wave",
          [r_["category"] for r_ in rows] == list(M.CATEGORIES),
          f"{[r_['category'] for r_ in rows]}; ends {[r_['end_sec'] for r_ in rows]}")
    check("the long QT's row: its end 0.59 to 0.63 s, t_end's trim the end plus 30.6 ms, under 0.5 mV left with it, "
          "0.5 mV or more left now; the loudest of it near 0.45 s; the picture from 0.3 s before the beat",
          0.59 <= row1["end_sec"] <= 0.63 and abs(row1["trim_sec"] - row1["end_sec"] - 0.0306) < 1e-9
          and row1["left_mv"]["now"] >= 0.5 > row1["left_mv"]["t_end"] and 0.44 <= row1["loudest_at_sec"] <= 0.6
          and row1["picture"]["from_sec"] == -0.3 and len(row1["picture"]["x"]) == int(2.8 * FS),
          f"end {row1['end_sec']:.3f}, left {row1['left_mv']}, loudest {row1['loudest_at_sec']:.2f}")
    same = []
    for x_, tt in ((x1, t), (x2, t2), (x3, t3), (x4, t2), (TGS.ecg(40.0, t2, 1.0, seed=4), t2)):
        for a_, b_, q, bef, aft_ in M._ENGINE_GAPS(x_, TGS.at(tt), FS):
            if bef:
                same.append(M.quiet_with(x_, a_, b_, aft_, M.FLOOR_SEC) == q)
    check("read alone with today's trim, every gap reads as the engine reads it in its window",
          len(same) >= 5 and all(same), f"{len(same)} gaps")
    try:
        with M.rule("t_end"):
            raise RuntimeError("boom")
    except RuntimeError:
        pass
    try:
        with M.rule("longer"):
            refused = False
    except ValueError:
        refused = True
    check("an error inside a rule: put back; a rule that is not one: refused", put_back() and refused)

    print("\nA CinC alarm's job\n")
    keep = BC.RG.gate_blocks, BC.segmenter
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        cinc_records(tmp)
        BC.RG.gate_blocks = lambda ckpt, sig: None
        BC.segmenter = lambda ckpt: TB.Sees(thr=1e9)
        try:
            jobs = {n: M.cinc_job((str(tmp / f"{n}.hea"), None, "x.pt")) for n in
                    ("a300l", "a301s", "a302s", "a303s", "b100s")}
        finally:
            BC.RG.gate_blocks, BC.segmenter = keep
    res = {n: j[2] for n, j in jobs.items()}
    a300, a301, a302 = res["a300l"], res["a301s"], res["a302s"]
    check("ran: the true and the false one; the one missing a sample left out and the bradycardia not run, each named",
          a300 is not None and a301 is not None and a302 is not None and res["a303s"] is None and res["b100s"] is None
          and jobs["a303s"][3] == "no signal in the 50 s before the alarm"
          and jobs["b100s"][3] == "not an asystole alarm" and put_back(),
          str({n: j[3] for n, j in jobs.items()}))
    if a300 is None or a301 is None or a302 is None:
        print("\nSOME CHECKS FAILED")
        return 1
    three = (("a300l", a300), ("a301s", a301), ("a302s", a302))
    rr = {n: tuple(r_["rules"][v]["raised"] for v in M.RULES) for n, r_ in three}
    check("the long QT, true: not raised now (a gap over 3 s, not quiet), raised by t_end and the cap, its gap the T "
          "wave; the slow wave, false: raised by none, more than the T wave; a normal T wave: raised by all, no gap "
          "read again",
          rr == {"a300l": (False, True, True), "a301s": (False, False, False), "a302s": (True, True, True)}
          and a300["rules"]["now"]["reason"] == "a gap over 3 s, not quiet" and a300["true"] and not a301["true"]
          and [g["category"] for g in a300["gaps"]] == [M.CATEGORIES[0]]
          and {g["category"] for g in a301["gaps"]} == {M.CATEGORIES[3]} and a302["gaps"] == []
          and a300["lead"] == "V", f"{rr}; {[g['category'] for g in a301['gaps']]}")
    g = a300["gaps"][0]
    check("its gap once, as the last window shows it: the beat before it at 287.5 s, 12.5 s to the window's end, the "
          "T end measured 0.59 to 0.63 s, RR 1.5 s", len(a300["gaps"]) == 1 and abs(g["at_sec"] - 287.5) < 0.02
          and abs(g["gap_sec"] - 12.5) < 0.02 and not g["beat_after"] and 0.59 <= g["end_sec"] <= 0.63
          and abs(g["rr_sec"] - 1.5) < 0.01, f"{M.gap_text(g)}")

    print("\nA new patient's job\n")
    keep = BC.RG.gate_blocks, BC.segmenter
    pid = BM.candidates()[20]
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        x, lab = built_record()
        TM.write(tmp / "extra" / "icentia11k" / Path(BM.rel(pid)).parent, f"{pid}_s00", x, lab)
        BC.RG.gate_blocks = lambda ckpt, sig: None
        BC.segmenter = lambda ckpt: TB.Sees(thr=1e9)
        t0 = time.time()
        try:
            tag, name, r, note = M.record_job(("icentia_new", "icentia11k", f"{pid}_s00", tmp / "extra", None, "x.pt"))
        finally:
            BC.RG.gate_blocks, BC.segmenter = keep
    check("ran", r is not None, f"{note}; {time.time() - t0:.0f} s")
    if r is None:
        print("\nSOME CHECKS FAILED")
        return 1
    the_t = [gg for gg in r["gaps"] if gg["category"] == M.CATEGORIES[0] and gg["beat_after"]]
    inside = sorted(gg["labelled_inside"] for gg in the_t)
    add = {r_: sorted((a_["kind"], a_["labelled_inside"]) for a_ in r["added"][r_]) for r_ in ("t_end", "cap")}
    check("both 9 s gaps read again, the T wave, once each: the true pause with no labelled beat inside, the beats "
          "nobody could see with five; t_end and the cap add an asystole on each, set against the labels (one true, "
          "one false); every window with labels read (no gate); all put back",
          len(the_t) == 2 and inside == [0, 5] and add["t_end"] == add["cap"] == [("asystole", 0), ("asystole", 5)]
          and all(abs(gg["gap_sec"] - 9.0) < 0.02 for gg in the_t) and r["hours_read"] == r["hours"] > 0.08
          and put_back(), f"{inside}; {add}; {r['hours']:.3f} h")

    print("\nThe script\n")
    order = CF.pool()
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        before = {d: TB.snapshot(d) for d in ("checkpoints/t_wave_count", "data/beat_check_extra")}
        raw, extra, out, cdir = tmp / "raw", tmp / "extra", tmp / "out", tmp / "cinc"
        gate, beat = tmp / "gate.pt", tmp / "beat.pt"
        cdir.mkdir()
        cinc_records(cdir)
        (extra / "icentia11k").mkdir(parents=True)
        x, lab = built_record()
        fetched = []

        def fetch(p, ex):
            fetched.append(p)
            TM.write(Path(ex) / "icentia11k" / Path(BM.rel(p)).parent, f"{p}_s00", x, lab)
            return ""

        keep = (BM.fetch, BC.RG.gate_blocks, BC.segmenter)
        BM.fetch = fetch
        args = ["--raw", str(raw), "--extra", str(extra), "--cinc", str(cdir), "--gate-ckpt", str(gate),
                "--beat-ckpt", str(beat), "--cache-dir", str(tmp), "--workers", "1", "--icentia", "2",
                "--out", str(out)]
        try:
            for k, name in enumerate(M.AFTER[:-1]):
                (extra / "icentia11k" / name).write_text(json.dumps({"accepted": order[k:k + 1], "skipped": {}}))
            check("without gap_search_eval.py's selection: refused (no knowing which patients are new)",
                  M.main(args + ["--download-only"]) == 1 and not fetched and put_back())
            (extra / "icentia11k" / M.AFTER[-1]).write_text(json.dumps({"accepted": order[9:10], "skipped": {}}))
            check("download only: the 2 new patients after the ten runs' fetched (in one batch), kept in its own file, "
                  "then stops",
                  M.main(args + ["--download-only"]) == 0 and set(order[10:12]) <= set(fetched)
                  and not set(order[:10]) & set(fetched)
                  and json.loads((extra / "icentia11k" / M.SELECTION_FILE).read_text())["accepted"] == order[10:12]
                  and put_back(), f"fetched {len(fetched)}")
            check("no quality gate: refused", M.main(args) == 1)
            gate.write_text("{}")
            beat.write_text("{}")
            BC.RG.gate_blocks = lambda ckpt, sig: None
            BC.segmenter = lambda ckpt: TB.Sees(thr=1e9)
            t0 = time.time()
            rc = M.main(args)
        finally:
            BM.fetch, BC.RG.gate_blocks, BC.segmenter = keep
        res = json.loads((out / M.OUT_FILE).read_text()) if (out / M.OUT_FILE).exists() else {}
        lines = res.get("lines", [])
        want = ["CinC 2015 asystole alarms run on: 2 true, 1 false; left out, as the evaluations leave them out: 1 "
                "(cinc/a303s: no signal in the 50 s before the alarm)",
                "  raised: now 1 true, 0 false; t_end 2 true, 0 false; cap 2 true, 0 false"]
        changed = [ln for ln in lines if ln.startswith("  t_end, raised where now_p is not")]
        icl = [ln for ln in lines if ln.startswith("Icentia11k, new patients run on: 2")]
        added = [ln for ln in lines if ln.startswith("  t_end adds an absence finding on 4 gaps (pause 0, asystole 4)")]
        check("run: CinC's two true and one false, the one missing a sample named; t_end raises a300l; the two new "
              "patients, each a true pause and a false one (the labels say), all four read again as the T wave; "
              "written only to --out, the pictures drawn; all put back",
              rc == 0 and lines[:2] == want and changed == ["  t_end, raised where now_p is not: a300l (true)"]
              and len(icl) == 1 and len(added) == 1 and "2 with labelled beats inside (false), 2 without (true)"
              in added[0] and sorted(res.get("cinc", {})) == ["a300l", "a301s", "a302s"]
              and all("picture" not in gg for rr_ in res["cinc"].values() for gg in rr_["gaps"])
              and len(res.get("pictures", [])) == 1 and Path(res["pictures"][0]).stat().st_size > 10000
              and all(TB.snapshot(d) == v for d, v in before.items()) and put_back(),
              f"rc {rc}, {time.time() - t0:.0f} s\n" + "\n".join(lines))
        print("\n" + "\n".join(lines))

    print("\n" + ("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
