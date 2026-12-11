"""Why the tachycardia alerts on the new patients are false (experiments/tachy_false_why.py), on built windows and
records, a stand-in beat model and fake results of tachy_rules_eval.py: the alerts it looks at, the sorting, a record
run again, the report, the pictures and the script.

    python tests/test_tachy_false_why.py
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
import tachy_false_why as WHY  # noqa: E402
import tachy_rules_eval as TR  # noqa: E402
import test_beat_check_eval as TB  # noqa: E402
import test_beat_check_more as TM  # noqa: E402
import test_rate_alert_why as T  # noqa: E402
import test_rate_vote_eval as TV  # noqa: E402
import test_tachy_rules_eval as TT  # noqa: E402

from munji_ai import config as C  # noqa: E402

FS = C.TARGET_FS
CHECK, OURS = BC.CHECK, BC.OURS
ok = True


def check(name, cond, detail=""):
    global ok
    ok = ok and bool(cond)
    print(f"  {'PASS' if cond else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))


def template():
    """The QRS template the app learns at patch-on from a clean minute at 70 bpm."""
    from munji_ai.data import template_pairs as TP

    x, _ = T.ecg(60.0, [1.0], bpm=70.0, seed=11)
    return CF.learnt(x, TP.TEMPLATE_SEARCH_SEC)[0]


def rec(record="p00001_s00", cause="T waves", t=100.0, size=1.0, gate=0.9, extra=4, template=True) -> dict:
    """A sorted false alert as why_job gives it."""
    return {"record": record, "t": t, "cause": cause, "gate_p": gate, "template": template, "labelled": 40,
            "counted": 40 + extra, "extra": extra, "extra_t": extra if cause == "T waves" else 0,
            "extra_like": extra if cause == "beats" else 0, "extra_judged": extra, "lab_bpm": 95.0, "app_bpm": 185.0,
            "size_mv": size}


def write_icentia(extra: Path, pid: str, x, beats):
    """A new patient's segment s00 where tachy_rules_eval.py fetches it."""
    TM.write(extra / DS_DIR / Path(BM.rel(pid)).parent, f"{pid}_s00", x, beats)


DS_DIR = "icentia11k"


def main() -> int:
    print("What it runs\n")
    check("bar F's records (the new Icentia11k patients) from tachy_rules_eval.py's results; the causes in order; "
          "small QRS under 0.5 mV; written beside those results",
          WHY.TAG == "icentia_new" and WHY.DS == "icentia11k" and WHY.RESULTS == TR.OUT / TR.OUT_FILE
          and WHY.CAUSES == ("labels fast", "beats", "T waves", "noise", "other") and WHY.SMALL_MV == 0.5
          and WHY.OUT == TR.OUT / "why" and TV.unchanged())
    res = {"records": {"icentia_new/p2_s00": {"false": {CHECK: [300.0, 120.0], OURS: [120.0]}, "hours": 1.0},
                       "icentia_new/p1_s00": {"false": {CHECK: [], OURS: [50.0]}, "hours": 1.0},
                       "ltafdb/00": {"false": {CHECK: [10.0], OURS: [10.0]}, "hours": 24.0}}}
    check("the new patients' records with false alerts of the app with the beat model check, their times in order; "
          "LTAFDB's and those without left out",
          WHY.false_by_record(res) == {"icentia_new/p2_s00": [120.0, 300.0]}, f"{WHY.false_by_record(res)}")

    print("\nThe sorting\n")
    tpl = template()
    win = int(C.RULES_WINDOW_SEC * FS)
    fast, fb = T.ecg(40.0, [1.0], bpm=190.0, seed=1)
    slow, sb = T.ecg(40.0, [1.0], bpm=95.0, seed=2)
    t_at = sb + int(0.28 * FS)                                       # where T.ecg puts each T wave
    t_at = t_at[t_at < win]
    calm, cb = T.ecg(40.0, [1.0], bpm=60.0, seed=3)
    gap = cb + int(0.65 * FS)                                        # the baseline, far from any beat or T wave
    gap = gap[gap < win]
    cases = {
        "labels fast": WHY.window(fast, fb, fb, tpl, 1.0),
        "beats": WHY.window(fast, fb[::2], fb, tpl, 1.0),
        "T waves": WHY.window(slow, sb, np.sort(np.r_[sb, t_at]), tpl, 1.0),
        "noise": WHY.window(calm, cb, np.sort(np.r_[cb, gap]), tpl, 1.0),
        "other": WHY.window(slow, sb, sb, tpl, 1.0),
    }
    got = {k: WHY.sort_false(dict(d)) for k, d in cases.items()}
    check("each built window to its cause: the labels at 190 bpm too; every other beat at 190 unlabelled (QRS-shaped, "
          "where a T wave would be: shape first); a T wave counted after each beat at 95; the baseline counted; "
          "nothing extra", got == {k: k for k in cases},
          f"{got}; beats {cases['beats']['extra_like']} of {cases['beats']['extra_judged']} QRS-shaped, T waves "
          f"{cases['T waves']['extra_like']} of {cases['T waves']['extra_judged']}")
    d = cases["T waves"]
    check("the rates held 30 s and the counts: the labels at 95, the app's beats near 190; every T wave extra, "
          "150 to 450 ms after its beat", 90 < d["lab_bpm"] < 100 and d["app_bpm"] >= 180
          and d["extra"] == len(t_at) and d["extra_t"] == len(t_at) and d["counted"] == len(sb) + len(t_at),
          f"{d['lab_bpm']:.0f} {d['app_bpm']:.0f} {d['extra']} {d['extra_t']}")
    no_tpl = WHY.window(fast, fb[::2], fb, None, 1.0)
    check("no template: the shape not judged, so beats where a T wave would be go to T waves",
          no_tpl["extra_like"] is None and no_tpl["extra_judged"] is None and WHY.sort_false(dict(no_tpl)) == "T waves")
    blk = C.window_samples("quality")
    p5 = np.r_[np.full(win // blk, 0.65), np.zeros(3)]
    check("the gate's mean P over the window's blocks, not those after it; none without a gate",
          abs(WHY.gate_mean(p5, 0, win) - 0.65) < 1e-12 and np.isnan(WHY.gate_mean(None, 0, win)))

    print("\nA record run again\n")
    keep_seg = BC.segmenter
    BC.segmenter = lambda ckpt: TB.Sees(thr=1e9)
    t0 = time.time()
    try:
        with tempfile.TemporaryDirectory() as tmp:
            extra = Path(tmp)
            xs, bs = TT.tachy_record(spikes=True)
            write_icentia(extra, "p00001", xs, bs)
            first = TR.record_job(("icentia_new", "icentia11k", "p00001_s00", extra, None, "x.pt", "val"))[2]
            times = first["false"][CHECK]
            key, r, pics, note = WHY.why_job(("icentia_new/p00001_s00", extra, None, "x.pt", times + [100.0]))
            keep_learnt = CF.learnt
            CF.learnt = TV.boom
            try:
                broken = WHY.why_job(("icentia_new/p00001_s00", extra, None, "x.pt", times))
            finally:
                CF.learnt = keep_learnt
    finally:
        BC.segmenter = keep_seg
    rows = r["rows"] if r else []
    check("run again: the same false alert as tachy_rules_eval.record_job's; spikes at 190 bpm nobody labelled over "
          "sinus rhythm sorted as beats the labels lack; a time the re-run did not give not sorted; its picture kept; "
          "the switches put back",
          note == "" and len(times) == 1 and r["again"] == times and len(rows) == 2 and rows[1] is None
          and rows[0]["cause"] == "beats" and rows[0]["t"] == times[0] and rows[0]["template"]
          and rows[0]["app_bpm"] >= 180 and rows[0]["lab_bpm"] < 100 and len(pics) == 1 and TV.unchanged(),
          f"{note} {rows}; {time.time() - t0:.0f} s")
    check("a record that does not run: named, the switches put back",
          broken[1] is None and broken[3] == "RuntimeError: boom" and TV.unchanged(), broken[3])

    print("\nThe report\n")
    todo = {"icentia_new/p1_s00": [10.0, 20.0, 30.0], "icentia_new/p2_s00": [40.0], "icentia_new/p3_s00": [50.0]}
    done = {"icentia_new/p1_s00": {"again": [10.0, 20.0, 30.0], "errors": [],
                                   "rows": [rec("p1_s00", "T waves", 10.0, size=0.3), rec("p1_s00", "T waves", 20.0),
                                            rec("p1_s00", "noise", 30.0, template=False)]},
            "icentia_new/p2_s00": {"again": [40.0], "errors": [], "rows": [rec("p2_s00", "beats", 40.0)]},
            "icentia_new/p3_s00": {"again": [50.0], "errors": [], "rows": [rec("p3_s00", "T waves", 50.0)]}}
    lines, rows = WHY.report(todo, done, [], 120.0)
    check("A ok when the re-run gives the earlier false alerts; each cause with its share, per 24 h of the new "
          "patients' hours, patients and small QRS; the leading cause",
          lines[0].endswith("ok") and len(rows) == 5
          and lines[1].startswith("the false alerts sorted: 5 in 120 h of the new patients (1.00 per 24 h), from 3")
          and any(ln.startswith("  T waves: 3 (60%, 0.60 per 24 h) from 2 patients; small QRS (under 0.5 mV) 1")
                  for ln in lines)
          and any(ln.startswith("  beats: 1 (20%") for ln in lines)
          and any(ln == "  no template learnt (beats not judged): 1" for ln in lines)
          and lines[-1].startswith("-> the leading cause: T waves, 3 of 5"), "\n".join(lines))
    differ = dict(done, **{"icentia_new/p3_s00": {"again": [50.0, 60.0], "errors": [], "rows": [rec("p3_s00")]}})
    a1 = WHY.report(todo, differ, [], 120.0)[0][0]
    a2 = WHY.report(todo, done, ["icentia_new/p9_s00: RuntimeError: boom"], 120.0)[0][0]
    check("a re-run that gives other false alerts, or a record that did not run: DIFFERENT, named",
          "records that differ 1 (icentia_new/p3_s00)" in a1 and a1.endswith("DIFFERENT")
          and a2.endswith("DIFFERENT (icentia_new/p9_s00: RuntimeError: boom)"), f"{a1}\n{a2}")

    print("\nThe pictures\n")
    with tempfile.TemporaryDirectory() as tmp:
        base = {"x": slow, "ann": sb, "app": np.sort(np.r_[sb, t_at]), "extra": t_at, "start": 1000.0}
        pics = [dict(base, row=rec("p1_s00", c, 1000.0 + 40 * k)) for k, c in enumerate(("noise", "T waves", "beats"))]
        files = WHY.draw(pics, Path(tmp))
        drawn = all(Path(f).exists() and Path(f).stat().st_size > 10000 for f in files)
    check("drawn to a file, by cause", len(files) == 1 and drawn and WHY.draw([], Path("unused")) == [], f"{files}")

    print("\nThe script\n")
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        before = {d: TB.snapshot(d) for d in ("checkpoints/tachy_rules", "data/beat_check_extra")}
        extra, out, results = tmp / "extra", tmp / "out", tmp / "tachy_rules_eval.json"
        gate, beat = tmp / "gate.pt", tmp / "beat.pt"
        xs, bs = TT.tachy_record(spikes=True)
        write_icentia(extra, "p00001", xs, bs)
        xn, bn = TT.tachy_record()
        write_icentia(extra, "p00002", xn, bn)
        keep = BC.RG.gate_blocks, BC.segmenter
        BC.RG.gate_blocks = lambda ckpt, sig: None
        BC.segmenter = lambda ckpt: TB.Sees(thr=1e9)
        args = ["--results", str(results), "--extra", str(extra), "--gate-ckpt", str(gate), "--beat-ckpt", str(beat),
                "--workers", "1", "--out", str(out)]
        t0 = time.time()
        try:
            rc0 = WHY.main(args)
            first = TR.record_job(("icentia_new", "icentia11k", "p00001_s00", extra, None, "x.pt", "val"))[2]
            results.write_text(json.dumps({"records": {
                "icentia_new/p00001_s00": first,
                "icentia_new/p00002_s00": {"false": {CHECK: [], OURS: []}, "hours": 0.13},
                "ltafdb/00": {"false": {CHECK: [5.0], OURS: [5.0]}, "hours": 24.0}}}, default=float))
            rc1 = WHY.main(args)
            gate.write_text("{}")
            beat.write_text("{}")
            rc2 = WHY.main(args)
        finally:
            BC.RG.gate_blocks, BC.segmenter = keep
        res = json.loads((out / WHY.OUT_FILE).read_text()) if (out / WHY.OUT_FILE).exists() else {}
        lines = res.get("lines", [])
    check("no results of tachy_rules_eval.py: refused; no quality gate: refused",
          rc0 == 1 and rc1 == 1)
    check("a run on fake results: only the new patient with a false alert run again, the same alert, sorted as beats, "
          "its picture drawn; LTAFDB's left out; written only to --out; the rest as it was",
          rc2 == 0 and lines[0].endswith("ok") and [r["cause"] for r in res.get("rows", [])] == ["beats"]
          and list(res.get("records", {})) == ["icentia_new/p00001_s00"] and len(res.get("pictures", [])) == 1
          and lines[-1].startswith("-> the leading cause: beats, 1 of 1") and TV.unchanged()
          and all(TB.snapshot(d) == v for d, v in before.items()),
          f"rc {rc0} {rc1} {rc2}, notes {res.get('notes')}, {time.time() - t0:.0f} s\n" + "\n".join(lines))

    print("\n" + ("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
