"""The tachycardia check as the app runs it (experiments/tachy_check_app.py), on built records, stand-in beat models
and fake results of tachy_check_eval.py, tachy_rules_eval.py and shdb_tachy_eval.py: one signal's paths, each kind of
unit, bars A to D, and the script.

    python tests/test_tachy_check_app.py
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

import beat_check_app as BA  # noqa: E402
import beat_check_eval as BC  # noqa: E402
import beat_check_more as BM  # noqa: E402
import carry_fix_eval as CF  # noqa: E402
import shdb_tachy_eval as SD  # noqa: E402
import tachy_check_app as A  # noqa: E402
import tachy_check_eval as TC  # noqa: E402
import tachy_rules_eval as TR  # noqa: E402
import test_beat_check_eval as TB  # noqa: E402
import test_beat_check_more as TM  # noqa: E402
import test_rate_vote_eval as TV  # noqa: E402
import test_shdb_tachy_eval as TS  # noqa: E402
import test_tachy_rules_eval as TT  # noqa: E402

from munji_ai import config as C  # noqa: E402
from munji_ai.data import splits as S  # noqa: E402
from munji_ai.decision import decision_layer as DL  # noqa: E402

FS = C.TARGET_FS
CHECK, OURS = BC.CHECK, BC.OURS
NOW, WITH, APP = A.NOW, A.WITH, A.APP
BLEN, BSTRIDE = C.window_samples("beat"), C.stride_samples("beat")
REPORTS, WINDOW_CENTRES, CHECK_FINDINGS = CF.reports, BA.window_centres, DL.check_findings
ok = True


def check(name, cond, detail=""):
    global ok
    ok = ok and bool(cond)
    print(f"  {'PASS' if cond else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))


def unchanged() -> bool:
    """What a run changes, put back: the switches, the check, the reports, tachy_check_eval's app_run."""
    return (TV.unchanged() and BC.checked is TC._CHECKED and CF.reports is REPORTS and TC.app_run is A._APP_RUN
            and BA.window_centres is WINDOW_CENTRES)


def given(beats, cover=True):
    """A stand-in for beat_check_app.window_centres: every beat window on the 10 s grid, these beats in it, each
    analysed (or none)."""
    b = np.sort(np.asarray(beats, np.int64))

    def run(x, p5=None, valid=None, model=None):
        return [(s, bool(cover), b[(b >= s) & (b < s + BLEN)]) for s in range(0, len(x) - BLEN + 1, BSTRIDE)], []
    return run


def tall(x, p5=None, valid=None, model=None):
    """A stand-in beat model, window by window: every peak of 0.5 mV or more, 200 ms apart at least."""
    from scipy.signal import find_peaks

    out = []
    for s in range(0, len(x) - BLEN + 1, BSTRIDE):
        p, _ = find_peaks(np.asarray(x[s:s + BLEN], float), height=0.5, distance=int(0.2 * FS))
        out.append((s, True, (p + s).astype(np.int64)))
    return out, []


def whole(windows):
    """beat_check_eval.beat_model_beats' stand-in made from a window stand-in, as beat_check_app.rule_beats makes
    the beats and cover: what tachy_check_eval.py measures with when the app reads these windows."""
    def run(sig, p5=None, valid=None, model=None):
        w, errors = windows(sig)
        bm, covered = BA.rule_beats(sig, w)
        return bm, covered, errors
    return run


def with_model(windows, f):
    """Run f with the beat model (both readings) as these windows, its loading and the gate stubbed out."""
    keep = BA.window_centres, BC.beat_model_beats, BC.segmenter, BC.RG.gate_blocks
    BA.window_centres, BC.beat_model_beats = windows, whole(windows)
    BC.segmenter, BC.RG.gate_blocks = (lambda ckpt: None), (lambda ckpt, sig: None)
    try:
        return f()
    finally:
        BA.window_centres, BC.beat_model_beats, BC.segmenter, BC.RG.gate_blocks = keep


def replay(x, b):
    return lambda: A.replay_run(x, b, np.zeros(len(x), bool), np.ones(len(x), bool), None, "x.pt")


def blind_tachy(findings, bm_rep, tachy=False, pause=True):
    """A decision layer gone wrong: the beat check without its tachycardia part."""
    return CHECK_FINDINGS(findings, bm_rep, pause=pause)


def paths(now=(), with_=(), app=(), lab=(), compare=None) -> dict:
    """A signal's replay_run result: false alerts today, with the rule and in the app; labelled alerts (time, REAL,
    matched today, by the rule, by the app); beat_check_app.compare's result (the same alerts by default)."""
    def one(v, false):
        k = {NOW: 2, WITH: 3, APP: 4}[v]
        return {"labelled": [{"t": x[0], "real": x[1], "why": "labelled", OURS: x[2], CHECK: x[k]} for x in lab],
                "false": {OURS: list(now), CHECK: list(false)}}
    same = {"rule": 3, "app": 3, "same": 3, "pause_before_asystole": [], "asystole_twice": [], "only_rule": [],
            "only_app": [], "asystole_late": [], "longest_wait": 15.0,
            "waited": {"sustained_tachycardia": [12.5, 15.0], "pause": [10.0]}}
    return {"alerts": {NOW: one(NOW, now), WITH: one(WITH, with_), APP: one(APP, app)},
            "compare": dict(same, **(compare or {})), "rule_as_run": True, "hours": 10.0, "size_mv": 1.0,
            "errors": []}


def measured_of(done: dict) -> dict:
    """tachy_check_eval.py's units as it would have written them for these runs: today and with the check."""
    def strip(p):
        return {k: v for k, v in dict(p, alerts={v: p["alerts"][v] for v in (NOW, WITH)}).items()
                if k not in ("compare", "rule_as_run")}
    return {k: ({"stretches": [strip(p) for p in r["stretches"]]} if k.startswith("ltafdb/") else strip(r))
            for k, r in done.items()}


def main() -> int:
    print("What it runs\n")
    check("tachy_check_eval.py's units, its results as the measurement; the app's path from beat_check_app; the "
          "sustained tachycardia alert; written next to tachy_check_eval.py's results",
          (NOW, WITH, APP) == ("now", "tachy_check", "app") and A.KIND == "sustained_tachycardia"
          and A.MEASURED == TC.OUT / TC.OUT_FILE and A.OUT_FILE == "tachy_check_app.json" and unchanged())

    print("\nOne signal: today, the rule and the app\n")
    t0 = time.time()
    xs, bs = TT.tachy_record(spikes=True)
    xf, bf = TT.tachy_record()
    spikes = with_model(given(bs), replay(xs, bs))
    blind = with_model(given(bs, cover=False), replay(xs, bs))
    true_ = with_model(given(bf), replay(xf, bf))
    DL.check_findings = blind_tachy
    try:
        wrong = with_model(given(bs), replay(xs, bs))
    finally:
        DL.check_findings = CHECK_FINDINGS

    def false(r, v):
        return r["alerts"][v]["false"][CHECK]

    c = spikes["compare"]
    check("spikes at 190 bpm nobody labelled, a beat model that sees only the labelled beats: today's false alert, "
          "held by the rule and by the app; every alert of the two the same; the rule's alerts its version run's",
          len(false(spikes, NOW)) == 1 and false(spikes, WITH) == false(spikes, APP) == []
          and not c["only_rule"] and not c["only_app"] and spikes["rule_as_run"] and unchanged(),
          f"{false(spikes, NOW)} {false(spikes, WITH)} {false(spikes, APP)}; {c['rule']} / {c['app']}")
    w = blind["compare"]["waited"].get("sustained_tachycardia", [])
    check("the beat model analysed none of it: unsure, the alert sent by the rule and the app alike, the app's once "
          "the beats were final (10 to 17.5 s)",
          len(false(blind, NOW)) == 1 and false(blind, WITH) == false(blind, APP) == false(blind, NOW)
          and not blind["compare"]["only_rule"] and not blind["compare"]["only_app"] and len(w) == 1
          and 10.0 <= w[0] <= 17.5, f"{false(blind, APP)} waited {w}")
    lab = {v: true_["alerts"][v]["labelled"] for v in (NOW, WITH, APP)}
    w = true_["compare"]["waited"].get("sustained_tachycardia", [])
    check("a true run at 190 bpm the beat model sees: its labelled alert matched today, by the rule and by the app; "
          "the app's alert at the rule's window time, 10 to 17.5 s later",
          all(len(lab[v]) == 1 and lab[v][0][CHECK] for v in lab) and not true_["compare"]["only_rule"]
          and not true_["compare"]["only_app"] and w and all(10.0 <= d <= 17.5 for d in w) and unchanged(),
          f"{[(v, lab[v]) for v in lab]} waited {w}")
    c = wrong["compare"]
    check("a decision layer that does not check the tachycardia finding: the app sends the false alert the rule "
          "held, named as the app's only (bar B would fail)",
          false(wrong, WITH) == [] and len(false(wrong, APP)) == 1
          and [k for *_, k in c["only_app"]] == ["sustained_tachycardia"] and unchanged(),
          f"{c['only_app']}; {time.time() - t0:.0f} s")

    print("\nThe units, read as tachy_check_eval.py reads them\n")
    t0 = time.time()
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        extra, raw = tmp / "extra", tmp / "raw"
        TM.write(extra / "icentia11k" / Path(BM.rel("p00001")).parent, "p00001_s00", xs, bs)
        val = [n for n in [f"{k:02d}" for k in range(0, 120)] if S.assign(f"ltafdb:{n}") == "val"][0]
        TM.write(raw / "ltafdb", val, *TT.tachy_record(fast_sec=60.0))
        folder = extra / SD.DATASET
        x2, b2, rh = TS.fast_recording()
        TS.write_shdb(folder, "001", x2, b2, rh)
        cnt = SD.count_job(("001", folder, {"subject": "1", "split": "val", "paced": False}))[1]
        (s0, s1), = SD.stretches(cnt)
        SD.READER = TS.local_reader(folder, [])
        try:
            SD.fetch_stretch("001", s0, s1, cnt["lead"], folder)
        finally:
            SD.READER = None
        ic = with_model(given(bs), lambda: A.unit_job(("icentia", "p00001_s00", extra, None, "x.pt")))
        lt = with_model(tall, lambda: A.unit_job(("ltafdb", val, raw, None, "x.pt", [325.0])))
        sh = with_model(tall, lambda: A.unit_job(("shdbaf", "001", s0, s1, folder, None, "x.pt", cnt["sig_len"])))
        broken = with_model(TV.boom, lambda: A.unit_job(("icentia", "p00001_s00", extra, None, "x.pt")))
    r = ic[1] or {}
    check("a new patient's record, whole: today's false alert, held by the rule and the app",
          ic[2] == "" and ic[0] == "icentia/p00001_s00" and len(r["alerts"][NOW]["false"][CHECK]) == 1
          and r["alerts"][WITH]["false"][CHECK] == r["alerts"][APP]["false"][CHECK] == [] and unchanged(), ic[2])
    st = lt[1]["stretches"] if lt[1] else []
    check("an LTAFDB val record cut to one stretch around its alert: its REAL alert matched by all three",
          lt[2] == "" and len(st) == 1 and all(st[0]["alerts"][v]["labelled"][0][CHECK] for v in (NOW, WITH, APP))
          and not st[0]["compare"]["only_rule"] and not st[0]["compare"]["only_app"], lt[2])
    fl = sh[1]["fast"] if sh[1] else {}
    check("an SHDB-AF stretch: its alert FAST, matched by all three",
          sh[2] == "" and sh[0] == f"shdbaf/001/{s0}" and list(fl.values()) == [True]
          and all(sh[1]["alerts"][v]["labelled"][0][CHECK] for v in (NOW, WITH, APP)) and unchanged(),
          f"{sh[2]} {fl}")
    check("a unit that does not run: named, everything put back",
          broken[1] is None and broken[2].startswith("RuntimeError: boom") and unchanged(),
          f"{broken[2]}; {time.time() - t0:.0f} s")

    print("\nBars A to D\n")
    done = {"icentia/p1": paths(now=[100.0, 200.0], with_=[200.0], app=[200.0]),
            "icentia/p2": paths(now=[50.0]),
            "shdbaf/001/0": dict(paths(lab=[(100.0, True, True, True, True), (200.0, True, True, True, True),
                                            (300.0, False, True, True, True), (400.0, True, True, True, True)]),
                                 start_s=1000.0, end_s=1425.0,
                                 fast={"100.0": True, "200.0": False, "300.0": True, "400.0": True}),
            "ltafdb/10": {"stretches": [dict(paths(lab=[(320.0, True, True, True, True)]), start_s=0.0,
                                             end_s=440.0)]}}
    measured = measured_of(done)
    lines, passed = A.verdict(done, measured, 96.0, True, [])
    get = {ln.split(".")[0]: ln for ln in lines if ln[:2] in ("A.", "B.", "C.", "D.")}
    check("runs as measured, the same alerts, the app's false alerts and true matches the rule's, no asystole late: "
          "PASS; the waits of the tachycardia alerts reported",
          passed is True and all(get[k].endswith("ok") for k in "ABCD") and lines[-1].startswith("-> PASS")
          and "today 3 (0.75 per 24 h), the rule 1 (0.25), the app 1 (0.25)" in get["C"]
          and "REAL alerts the rule matches 2 of 2, the app 2" in get["C"]
          and any("n=8, 12.5 to 15.0 s, median 13.8" in ln for ln in lines), "\n".join(lines))
    m2 = dict(measured, **{"icentia/p1": dict(measured["icentia/p1"], alerts=dict(
        measured["icentia/p1"]["alerts"], **{WITH: paths(now=[100.0, 200.0], with_=[])["alerts"][WITH]}))})
    lines, passed = A.verdict(done, m2, 96.0, True, [])
    check("a run here not as tachy_check_eval.py measured it, a unit it ran not run here, or a unit not run: A "
          "fails, FAIL", passed is False and lines[0].startswith("A.") and "icentia/p1 tachy_check" in lines[0]
          and A.verdict(done, dict(measured, **{"icentia/p9": measured["icentia/p2"]}), 96.0, True, [])[1] is False
          and A.verdict(done, measured, 96.0, True, ["icentia/p3: RuntimeError"])[1] is False, lines[0])
    only = dict(done, **{"icentia/p2": paths(now=[50.0], compare={"only_app": [(52.5, "sustained_tachycardia")],
                                                                  "app": 4})})
    lines, passed = A.verdict(only, measured, 96.0, True, [])
    check("an alert the app sends and the rule does not: B fails, named by unit; FAIL",
          passed is False and any(ln.startswith("B.") and "DIFFERENT" in ln and "icentia/p2" in ln for ln in lines),
          "\n".join(lines))
    worse = dict(done, **{"icentia/p2": paths(now=[50.0], app=[50.0])})
    lost = dict(done, **{"ltafdb/10": {"stretches": [dict(paths(lab=[(320.0, True, True, True, False)]),
                                                          start_s=0.0, end_s=440.0)]}})
    late = dict(done, **{"icentia/p2": paths(now=[50.0], compare={"asystole_late": [(60.0, "asystole")]})})
    long_ = dict(done, **{"icentia/p2": paths(now=[50.0], compare={"longest_wait": 21.0})})
    check("the app with a false alert more, or a true one the rule matches lost: C fails (the lost one listed); an "
          "asystole late or a wait over 20 s: D fails",
          A.verdict(worse, measured, 96.0, True, [])[1] is False
          and A.verdict(lost, measured, 96.0, True, [])[1] is False
          and any(ln.startswith("   LOST ltafdb 10 at 00:05:20") for ln in A.verdict(lost, measured, 96.0, True, [])[0])
          and A.verdict(late, measured, 96.0, True, [])[1] is False
          and A.verdict(long_, measured, 96.0, True, [])[1] is False)
    lines, passed = A.verdict({"icentia/p1": done["icentia/p1"]}, measured, 96.0, False, [])
    check("a quick look: not judged, the units that ran still compared with the measurement",
          passed is None and lines[-1].startswith("-> not judged") and lines[0].endswith("ok"), lines[0])

    print("\nThe script\n")
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        before = {d: TB.snapshot(d) for d in ("checkpoints/tachy_check", "checkpoints/tachy_rules",
                                              "checkpoints/shdb_tachy", "data/beat_check_extra")}
        extra, raw, out = tmp / "extra", tmp / "raw", tmp / "out"
        tachy, count = tmp / "tachy_rules_eval.json", tmp / "shdb_tachy_count.json"
        gate, beat = tmp / "gate.pt", tmp / "beat.pt"
        TM.write(extra / "icentia11k" / Path(BM.rel("p00001")).parent, "p00001_s00", xs, bs)
        names = [f"{k:02d}" for k in range(0, 120)]
        val = [n for n in names if S.assign(f"ltafdb:{n}") == "val"][0]
        TM.write(raw / "ltafdb", val, xf, bf)
        folder = extra / SD.DATASET
        TS.write_shdb(folder, "001", x2, b2, rh)
        cnt = SD.count_job(("001", folder, {"subject": "1", "split": "val", "paced": False}))[1]
        SD.READER = TS.local_reader(folder, [])
        try:
            for s, e in SD.stretches(cnt):
                SD.fetch_stretch("001", s, e, cnt["lead"], folder)
        finally:
            SD.READER = None
        recs = with_model(tall, lambda: {
            "icentia_new/p00001_s00": TR.record_job(("icentia_new", "icentia11k", "p00001_s00", extra, None, "x.pt",
                                                     "val"))[2],
            "icentia_new/p00002_s00": {"split": "val", "hours": 0.13, "labelled": [],
                                       "false": {OURS: [], CHECK: []}},
            f"ltafdb/{val}": TR.record_job(("ltafdb", "ltafdb", val, raw, None, "x.pt", "val"))[2]})
        tachy.write_text(json.dumps({"records": recs}, default=float))
        count.write_text(json.dumps({"records": {"001": cnt}}, default=float))
        gate.write_text("{}")
        beat.write_text("{}")
        common = ["--tachy", str(tachy), "--shdb-count", str(count), "--raw", str(raw), "--extra", str(extra),
                  "--gate-ckpt", str(gate), "--beat-ckpt", str(beat), "--workers", "1", "--out", str(out)]
        measured = out / TC.OUT_FILE
        t0 = time.time()
        rc0 = A.main(["--measured", str(measured)] + common)
        rc_quick = with_model(tall, lambda: TC.main(common + ["--records", "1"]))
        rc1 = A.main(["--measured", str(measured)] + common)
        rc_eval = with_model(tall, lambda: TC.main(common))
        rc2 = with_model(tall, lambda: A.main(["--measured", str(measured)] + common))
        res = json.loads((out / A.OUT_FILE).read_text()) if (out / A.OUT_FILE).exists() else {}
        lines = res.get("lines", [])
    check("no results of tachy_check_eval.py: refused; its results a quick look: refused",
          rc0 == 1 and rc_quick == 0 and rc1 == 1)
    check("a judged run on fake results, the units tachy_check_eval.py ran (the new patient with an alert, LTAFDB's "
          "val record, SHDB-AF's stretch), the same beat model: the runs as measured, the app the rule: PASS; written "
          "only to --out; the rest as it was",
          rc_eval == 0 and rc2 == 0 and res.get("judged") is True and res.get("passed") is True
          and sorted(res.get("units", {})) == sorted(["icentia/p00001_s00", f"ltafdb/{val}",
                                                      f"shdbaf/001/{SD.stretches(cnt)[0][0]}"])
          and lines[-1].startswith("-> PASS") and unchanged()
          and all(TB.snapshot(d) == v for d, v in before.items()),
          f"rc {rc0} {rc_quick} {rc1} {rc_eval} {rc2}, notes {res.get('notes')}, {time.time() - t0:.0f} s\n"
          + "\n".join(lines))

    print("\n" + ("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
