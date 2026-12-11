"""The beat model before the tachycardia alert (experiments/tachy_check_eval.py), on built records, stand-in beat
models and fake results of tachy_rules_eval.py and shdb_tachy_eval.py: the check, the two versions on one signal,
each kind of unit, bars A, K and D, and the script.

    python tests/test_tachy_check_eval.py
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
import shdb_tachy_eval as SD  # noqa: E402
import tachy_check_eval as TC  # noqa: E402
import tachy_rules_eval as TR  # noqa: E402
import test_beat_check_eval as TB  # noqa: E402
import test_beat_check_more as TM  # noqa: E402
import test_rate_vote_eval as TV  # noqa: E402
import test_shdb_tachy_eval as TS  # noqa: E402
import test_tachy_rules_eval as TT  # noqa: E402

from munji_ai import config as C  # noqa: E402
from munji_ai.data import splits as S  # noqa: E402

FS = C.TARGET_FS
CHECK, OURS = BC.CHECK, BC.OURS
NOW, WITH = TC.NOW, TC.WITH
ok = True


def check(name, cond, detail=""):
    global ok
    ok = ok and bool(cond)
    print(f"  {'PASS' if cond else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))


def unchanged() -> bool:
    return TV.unchanged() and BC.checked is TC._CHECKED


def given(beats, cover=True):
    """A stand-in for beat_check_eval.beat_model_beats: these beats, the whole signal covered (or none of it)."""
    def run(sig, p5=None, valid=None, model=None):
        return np.asarray(beats, np.int64), np.full(len(sig), bool(cover)), []
    return run


def tall(sig, p5=None, valid=None, model=None):
    """A stand-in beat model that marks every peak of 0.5 mV or more, 200 ms apart at least."""
    from scipy.signal import find_peaks

    p, _ = find_peaks(np.asarray(sig, float), height=0.5, distance=int(0.2 * FS))
    return p.astype(np.int64), np.ones(len(sig), bool), []


def stub(f):
    """Run f with the beat model's loading and the gate stubbed out."""
    keep = BC.segmenter, BC.RG.gate_blocks
    BC.segmenter, BC.RG.gate_blocks = (lambda ckpt: None), (lambda ckpt, sig: None)
    try:
        return f()
    finally:
        BC.segmenter, BC.RG.gate_blocks = keep


def with_model(model, f):
    keep = BC.beat_model_beats
    BC.beat_model_beats = model
    try:
        return stub(f)
    finally:
        BC.beat_model_beats = keep


def alerts(now=(), with_=(), lab=(), hours=10.0) -> dict:
    """A unit's app_run result: false alerts at these times today and with the check; labelled alerts (time, REAL,
    matched today, matched with the check, the beat model's rate)."""
    def one(v):
        return {"labelled": [{"t": t, "real": real, "why": "labelled", OURS: m, CHECK: m if v == NOW else w}
                             for t, real, m, w, _ in lab],
                "false": {OURS: list(now if v == NOW else with_), CHECK: list(now if v == NOW else with_)}}
    bm = {str(round(t, 3)): {"whole": True, "bm_bpm": b, "bm_tachy": b > 100} for t, _, _, _, b in lab}
    bm.update({str(round(t, 3)): {"whole": False, "bm_bpm": float("nan"), "bm_tachy": False} for t in with_})
    return {"alerts": {NOW: one(NOW), WITH: one(WITH)}, "hours": hours, "size_mv": 1.0, "errors": [], "bm": bm}


def main() -> int:
    from munji_ai.rules import rate_engine as R

    print("What it runs\n")
    check("the app today (now_p) and with the check, on the tachycardia alert; bar D half of today's false alerts; "
          "the results of tachy_rules_eval.py and shdb_tachy_eval.py read",
          TC.BASE == "now_p" and TC.FAMILY == "tachy" and (NOW, WITH) == ("now", "tachy_check")
          and TC.MAX_SHARE == 0.5 and TC.TACHY_RESULTS == TR.OUT / TR.OUT_FILE
          and TC.SHDB_COUNT == SD.OUT / SD.COUNT_FILE and TC.OUT == Path("checkpoints/tachy_check") and unchanged())

    print("\nThe check\n")
    sus, info = R.Finding("sustained_tachycardia", "critical", 190.0), R.Finding("tachycardia", "info", 105.0)
    brady, pause = R.Finding("bradycardia", "warning", 45.0), R.Finding("pause", "warning", 3.5)
    rep = R.RateReport(findings=[sus, brady, pause])
    none_ = TC.tachy_checked(rep, R.RateReport(findings=[brady]), False).findings
    some = TC.tachy_checked(rep, R.RateReport(findings=[info, brady]), False).findings
    check("a tachycardia finding the beat model's beats do not give dropped, kept when they give any (over 100 bpm "
          "held over 17 beats is enough); brady and pause as beat_check_eval.checked has them",
          none_ == [sus, brady][1:] and some == [sus, brady]
          and TC.tachy_checked(rep, R.RateReport(findings=[]), False).findings == []
          and TC.tachy_checked(rep, R.RateReport(findings=[info]), False).findings == [sus] and unchanged(),
          f"{[f.kind for f in none_]} {[f.kind for f in some]}")

    print("\nThe two versions on one signal\n")
    t0 = time.time()
    xs, bs = TT.tachy_record(spikes=True)
    xf, bf = TT.tachy_record()

    def both(x, b):
        return lambda: TC.app_run(x, b, np.zeros(len(x), bool), np.ones(len(x), bool), None, "x.pt")

    spikes = with_model(given(bs), both(xs, bs))
    blind = with_model(given(bs, cover=False), both(xs, bs))
    true_ = with_model(given(bf), both(xf, bf))
    fast = bf[(bf >= 300 * FS) & (bf < 360 * FS)]
    half = np.setdiff1d(bf, fast[1::2])
    lost = with_model(given(half), both(xf, bf))
    f_now, f_with = spikes["alerts"][NOW]["false"][CHECK], spikes["alerts"][WITH]["false"][CHECK]
    b_at = spikes["bm"].get(str(round(f_now[0], 3)), {}) if f_now else {}
    check("spikes at 190 bpm nobody labelled, a beat model that sees only the labelled beats: today's false alert "
          "held by the check; at its window the beat model covered it whole and held about 70 bpm, no tachycardia",
          len(f_now) == 1 and f_with == [] and b_at.get("whole") and 60 < b_at.get("bm_bpm", 0) < 80
          and b_at.get("bm_tachy") is False and unchanged(), f"{f_now} {f_with} {b_at}")
    check("the same with the beat model covering nothing: unsure, the alert sent",
          blind["alerts"][WITH]["false"][CHECK] == blind["alerts"][NOW]["false"][CHECK] == f_now)
    lab_now, lab_with = true_["alerts"][NOW]["labelled"], true_["alerts"][WITH]["labelled"]
    t_lab = lab_now[0]["t"] if lab_now else None
    check("a true run at 190 bpm, a beat model that sees its beats: matched today and with the check, the beat "
          "model's rate about 190 there",
          len(lab_now) == 1 and lab_now[0][CHECK] and lab_with[0][CHECK]
          and 180 < true_["bm"][str(round(t_lab, 3))]["bm_bpm"] < 200 and unchanged(), f"{lab_now} {lab_with}")
    check("a beat model that sees every other beat of the fast run (about 95 bpm): the true alert lost, as bar K "
          "would catch", lost["alerts"][NOW]["labelled"][0][CHECK] and not lost["alerts"][WITH]["labelled"][0][CHECK],
          f"{lost['alerts'][WITH]['labelled']}; {time.time() - t0:.0f} s")

    print("\nThe units\n")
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
        c = SD.count_job(("001", folder, {"subject": "1", "split": "val", "paced": False}))[1]
        (s0, s1), = SD.stretches(c)
        SD.READER = TS.local_reader(folder, [])
        try:
            SD.fetch_stretch("001", s0, s1, c["lead"], folder)
        finally:
            SD.READER = None
        ic = with_model(given(bs), lambda: TC.unit_job(("icentia", "p00001_s00", extra, None, "x.pt")))
        lt = with_model(tall, lambda: TC.unit_job(("ltafdb", val, raw, None, "x.pt", [325.0])))
        sh = with_model(tall, lambda: TC.unit_job(("shdbaf", "001", s0, s1, folder, None, "x.pt", c["sig_len"])))
        broken = with_model(TV.boom, lambda: TC.unit_job(("icentia", "p00001_s00", extra, None, "x.pt")))
    check("a new patient's record, whole: today's false alert, held by the check",
          ic[2] == "" and ic[0] == "icentia/p00001_s00" and len(ic[1]["alerts"][NOW]["false"][CHECK]) == 1
          and ic[1]["alerts"][WITH]["false"][CHECK] == [] and unchanged(), ic[2])
    st = lt[1]["stretches"] if lt[1] else []
    check("an LTAFDB val record cut to one stretch around its alert (600 s before, 120 s after): its REAL alert "
          "matched in both versions", lt[2] == "" and len(st) == 1 and st[0]["start_s"] == 0.0
          and abs(st[0]["end_s"] - 445.0) < 0.01 and st[0]["alerts"][NOW]["labelled"][0][CHECK]
          and st[0]["alerts"][WITH]["labelled"][0][CHECK], f"{lt[2]} {[(s['start_s'], s['end_s']) for s in st]}")
    fl = sh[1]["fast"] if sh[1] else {}
    check("an SHDB-AF stretch, read as shdb_tachy_eval.py reads it: its alert FAST in AFIB, matched in both versions",
          sh[2] == "" and sh[0] == f"shdbaf/001/{s0}" and list(fl.values()) == [True]
          and sh[1]["alerts"][NOW]["labelled"][0][CHECK] and sh[1]["alerts"][WITH]["labelled"][0][CHECK]
          and unchanged(), f"{sh[2]} {fl}")
    check("a unit that does not run: named, the check and the switches put back",
          broken[1] is None and broken[2].startswith("RuntimeError: boom") and unchanged(),
          f"{broken[2]}; {time.time() - t0:.0f} s")

    print("\nBars A, K and D\n")
    done = {"icentia/p1": alerts(now=[100.0, 200.0, 300.0], with_=[300.0], hours=40.0),
            "icentia/p2": alerts(now=[50.0], with_=[], hours=40.0),
            "shdbaf/001/0": dict(alerts(lab=[(100.0, True, True, True, 190.0), (200.0, True, True, True, 185.0),
                                             (300.0, False, True, True, 150.0), (400.0, True, True, True, 192.0)]),
                                 start_s=1000.0, end_s=1425.0,
                                 fast={"100.0": True, "200.0": False, "300.0": True, "400.0": True}),
            "ltafdb/10": {"stretches": [dict(alerts(lab=[(320.0, True, True, True, 188.0)]), start_s=0.0,
                                             end_s=440.0)]}}
    earlier = {"p1": [100.0, 200.0, 300.0], "p2": [50.0]}
    lines, passed = TC.verdict(done, earlier, 96.0, True, [])
    get = {ln.split(".")[0]: ln for ln in lines if ln[:2] in ("A.", "K.", "D.")}
    check("4 false alerts in 96 h (1.00 per 24 h) to 1 (0.25), at most 0.50: D ok; the true ones REAL, FAST and not "
          "within 30 s of the end (SHDB-AF's at 400 s is), each kept: K ok; PASS; bar F with the check reported",
          passed == {"K": True, "D": True} and get["A"].endswith("ok")
          and get["K"].startswith("K. REAL alerts the app matches today that the check loses: 0 of 2") and
          get["K"].endswith("ok") and "1.00 -> 0.25; at most 0.50 (half)   ok" in get["D"]
          and any("would pass" in ln for ln in lines) and lines[-1].startswith("-> PASS")
          and any(ln.startswith("  SHDB-AF, FAST and REAL: matched 1 -> 1 of 1") for ln in lines)
          and any(ln.startswith("  LTAFDB val, REAL: matched 1 -> 1 of 1") for ln in lines)
          and any("did not cover their window 1" in ln for ln in lines), "\n".join(lines))
    bad = dict(done, **{"ltafdb/10": {"stretches": [dict(alerts(lab=[(320.0, True, True, False, 95.0)]),
                                                         start_s=0.0, end_s=440.0)]}})
    lines, passed = TC.verdict(bad, earlier, 96.0, True, [])
    check("a true alert lost: K fails, listed with the beat model's rate; FAIL",
          passed["K"] is False and lines[-1].startswith("-> FAIL")
          and any(ln.startswith("  LOST ltafdb 10 at 00:05:20") and "95 bpm" in ln for ln in lines), "\n".join(lines))
    more = dict(done, **{"icentia/p1": alerts(now=[100.0, 200.0, 300.0], with_=[100.0, 300.0], hours=40.0)})
    check("2 of 4 left (0.50 per 24 h, half): D ok; 3 of 4: HIGHER",
          TC.verdict(more, earlier, 96.0, True, [])[1]["D"] is True
          and TC.verdict(dict(done, **{"icentia/p1": alerts(now=[100.0, 200.0, 300.0], with_=[100.0, 200.0, 300.0])}),
                         earlier, 96.0, True, [])[1]["D"] is False)
    lines, passed = TC.verdict(done, {"p1": [100.0, 200.0], "p2": [50.0]}, 96.0, True, [])
    check("today's false alerts not those tachy_rules_eval.py found, or a unit that did not run: A fails, nothing "
          "judged; a quick look not judged", passed == {"K": None, "D": None}
          and any(ln.startswith("A. ") and "FAILED" in ln for ln in lines)
          and TC.verdict(done, earlier, 96.0, True, ["shdbaf/1/0: RuntimeError"])[1] == {"K": None, "D": None}
          and TC.verdict(done, earlier, 96.0, False, [])[1] == {"K": None, "D": None})

    print("\nThe script\n")
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        before = {d: TB.snapshot(d) for d in ("checkpoints/tachy_check", "checkpoints/tachy_rules",
                                              "checkpoints/shdb_tachy", "data/beat_check_extra")}
        extra, raw, out = tmp / "extra", tmp / "raw", tmp / "out"
        tachy, count = tmp / "tachy_rules_eval.json", tmp / "shdb_tachy_count.json"
        gate, beat = tmp / "gate.pt", tmp / "beat.pt"
        TM.write(extra / "icentia11k" / Path(BM.rel("p00001")).parent, "p00001_s00", xs, bs)
        TM.write(extra / "icentia11k" / Path(BM.rel("p00002")).parent, "p00002_s00", xf, bf)
        names = [f"{k:02d}" for k in range(0, 120)]
        val = [n for n in names if S.assign(f"ltafdb:{n}") == "val"][0]
        train = [n for n in names if S.assign(f"ltafdb:{n}") == "train"][0]
        for n in (val, train):
            TM.write(raw / "ltafdb", n, xf, bf)
        folder = extra / SD.DATASET
        TS.write_shdb(folder, "001", x2, b2, rh)
        c = SD.count_job(("001", folder, {"subject": "1", "split": "val", "paced": False}))[1]
        SD.READER = TS.local_reader(folder, [])
        try:
            for s, e in SD.stretches(c):
                SD.fetch_stretch("001", s, e, c["lead"], folder)
        finally:
            SD.READER = None
        recs = with_model(tall, lambda: {
            "icentia_new/p00001_s00": TR.record_job(("icentia_new", "icentia11k", "p00001_s00", extra, None, "x.pt",
                                                     "val"))[2],
            "icentia_new/p00002_s00": {"split": "val", "hours": 0.13, "labelled": [],
                                       "false": {OURS: [], CHECK: []}},
            f"ltafdb/{val}": TR.record_job(("ltafdb", "ltafdb", val, raw, None, "x.pt", "val"))[2],
            f"ltafdb/{train}": TR.record_job(("ltafdb", "ltafdb", train, raw, None, "x.pt", "train"))[2]})
        args = ["--tachy", str(tachy), "--shdb-count", str(count), "--raw", str(raw), "--extra", str(extra),
                "--gate-ckpt", str(gate), "--beat-ckpt", str(beat), "--workers", "1", "--out", str(out)]
        t0 = time.time()
        rc0 = TC.main(args)
        tachy.write_text(json.dumps({"records": recs}, default=float))
        count.write_text(json.dumps({"records": {"001": c}}, default=float))
        rc1 = TC.main(args)
        gate.write_text("{}")
        beat.write_text("{}")
        keep = BC.beat_model_beats
        BC.beat_model_beats = tall
        try:
            rc2 = stub(lambda: TC.main(args))
        finally:
            BC.beat_model_beats = keep
        res = json.loads((out / TC.OUT_FILE).read_text()) if (out / TC.OUT_FILE).exists() else {}
        lines = res.get("lines", [])
    check("no results of the earlier runs: refused; no quality gate: refused", rc0 == 1 and rc1 == 1)
    check("a judged run on fake results: the new patient with an alert (not the one without), LTAFDB's val record "
          "(not its train one) and SHDB-AF's stretch; a beat model that sees the spikes too keeps the false alert: "
          "D fails, FAIL; the true alerts kept; written only to --out; the rest as it was",
          rc2 == 0 and res.get("judged") is True and sorted(res.get("units", {})) == sorted(
              ["icentia/p00001_s00", f"ltafdb/{val}", f"shdbaf/001/{SD.stretches(c)[0][0]}"])
          and res.get("passed") == {"K": True, "D": False} and lines[-1].startswith("-> FAIL")
          and len(res.get("true", [])) == 2 and all(a["with"] for a in res["true"]) and unchanged()
          and all(TB.snapshot(d) == v for d, v in before.items()),
          f"rc {rc0} {rc1} {rc2}, notes {res.get('notes')}, {time.time() - t0:.0f} s\n" + "\n".join(lines))

    print("\n" + ("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
