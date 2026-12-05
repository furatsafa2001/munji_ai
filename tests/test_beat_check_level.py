"""The beat model check at the alert's level (experiments/beat_check_level.py), on beat lists, fake records and a
stand-in beat model.

    python tests/test_beat_check_level.py
"""

import json
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import beat_check_level as L  # noqa: E402  (sets beat_check_eval's candidates)
import beat_check_eval as BC  # noqa: E402
import beat_check_more as BM  # noqa: E402
import detector_compare as D  # noqa: E402
import test_beat_check_eval as TB  # noqa: E402
import test_beat_check_more as TM  # noqa: E402
import test_detector_compare as TD  # noqa: E402
import test_rate_alert_why as T  # noqa: E402

from munji_ai import config as C  # noqa: E402
from munji_ai.eval.eval_rules_holter import reference_report  # noqa: E402

FS = C.TARGET_FS
WIN = int(C.RULES_WINDOW_SEC * FS)
ok = True


def check(name, cond, detail=""):
    global ok
    ok = ok and bool(cond)
    print(f"  {'PASS' if cond else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))


def rep(bpm=None, gap=None):
    """The rules on a 40 s beat list: steady at bpm, or 70 bpm with one gap (s) in the middle."""
    if gap is None:
        pos = np.arange(int(0.5 * FS), WIN, int(round(60.0 / bpm * FS)))
    else:
        step = int(round(60.0 / 70 * FS))
        a, b = int(15 * FS), int((15 + gap) * FS)
        pos = np.r_[np.arange(int(0.5 * FS), a + 1, step), np.arange(b, WIN, step)]
    return reference_report(np.asarray(pos, np.int64), 0, WIN)


def kinds(r):
    return sorted(f.kind for f in r.findings)


def rec(hours=1.0, ours=None, chk=None, lvl=None, caught=None, caught_lvl=None, errors=0):
    ours = ours or {}
    chk = chk if chk is not None else ours
    lvl = lvl if lvl is not None else chk
    caught = caught if caught is not None else {"brady": 1, "absence": 1}
    caught_lvl = caught_lvl if caught_lvl is not None else caught
    cand = {L.OURS: {"false": ours, "caught": caught, "eng": 5}, L.CHECK: {"false": chk, "caught": caught, "eng": 5},
            L.LEVEL: {"false": lvl, "caught": caught_lvl, "eng": 5}}
    return {"hours": hours, "windows": int(hours * 1440), "whole": int(hours * 1400), "errors": ["x"] * errors,
            "held": {L.CHECK: 3, L.LEVEL: 4}, "labelled": {"brady": 1, "absence": 1}, "cand": cand}


def fake_per(icentia=None, edb=None, fantasia=None, cinc_lose=None):
    per = {}
    for kind in D.CINC_KINDS:
        for k in range(2):
            name = f"{kind[0]}{k:03d}s"
            r = TB.cinc_rec(kind, True, True, True)
            r["raised"] = {L.OURS: True, L.CHECK: True, L.LEVEL: name != cinc_lose}
            per[f"cinc/{name}"] = r
        r = TB.cinc_rec(kind, False, True, False)
        r["raised"] = {L.OURS: True, L.CHECK: False, L.LEVEL: False}
        per[f"cinc/{kind[0]}900s"] = r
    icentia = icentia if icentia is not None else [rec(ours={"brady": 3}, chk={"brady": 2}, lvl={"brady": 1})
                                                   for _ in range(40)]
    edb = edb if edb is not None else [rec(hours=2.0, ours={"absence": 1}) for _ in range(5)]
    fantasia = fantasia if fantasia is not None else [rec(hours=2.0) for _ in range(5)]
    for tag, recs in (("icentia_new", icentia), ("edb", edb), ("fantasia", fantasia)):
        for i, r in enumerate(recs):
            per[f"{tag}/r{i:03d}"] = r
    return per


SYN = {"x": {L.OURS: ["sustained_bradycardia"], L.CHECK: ["sustained_bradycardia"],
             L.LEVEL: ["sustained_bradycardia"], "errors": []}}


def main() -> int:
    print("\nThe rule, on beat lists\n")
    slow, mild, profound, normal = rep(35), rep(52), rep(26), rep(75)
    check("the lists read as meant", "sustained_bradycardia" in kinds(slow)
          and "profound_bradycardia" in kinds(profound)
          and not any(f.notify for f in mild.findings) and any(f.family == "brady" for f in mild.findings)
          and not any(f.family == "brady" for f in normal.findings),
          f"{kinds(slow)} | {kinds(mild)} | {kinds(profound)} | {kinds(normal)}")
    lv = L.checked_level(slow, mild)
    check("ours slow, the beat model only mildly slow: beat_check sends it, the level check holds the alert "
          "(the report's slow run stays)",
          "sustained_bradycardia" in kinds(BC.checked(slow, mild, False))
          and not any(f.family == "brady" and f.notify for f in lv.findings)
          and "extreme_bradycardia" in kinds(lv), str(kinds(lv)))
    check("ours slow, the beat model slow too: sent", "sustained_bradycardia" in kinds(L.checked_level(slow, slow)))
    check("ours 30 or less, the beat model under 40: sent as ours's",
          "profound_bradycardia" in kinds(L.checked_level(profound, slow)))
    check("ours slow, the beat model normal: held by both",
          not any(f.family == "brady" for f in L.checked_level(slow, normal).findings)
          and not any(f.family == "brady" for f in BC.checked(slow, normal, False).findings))
    report_only = [f for f in mild.findings if f.family == "brady"]
    check("a slow rate for the report: as beat_check (kept when the beat model is slow at all)",
          [f.kind for f in L.checked_level(mild, mild).findings if f.family == "brady"] == [f.kind for f in report_only]
          and not any(f.family == "brady" for f in L.checked_level(mild, normal).findings))
    pause, asys = rep(gap=4.5), rep(gap=8.0)
    check("a pause: held when the beat model has no gap, sent when it has one, as beat_check",
          "pause" not in kinds(L.checked_level(pause, normal)) and "pause" in kinds(L.checked_level(pause, pause)))
    check("asystole is never held", "asystole" in kinds(L.checked_level(asys, normal)))
    rs = L.reports(np.zeros(WIN), [], False)
    check("a window the beat model did not cover whole: every candidate as ours", set(rs) == set(L.CANDS)
          and all(rs[c] is rs[L.OURS] for c in L.CANDS))
    check("beat_check_eval runs with these candidates", BC.CANDS == L.CANDS and BC.reports is L.reports)

    print("\nThe verdict\n")
    lines, passed = L.verdict(fake_per(), SYN, True)
    check("fewer false alerts than beat_check on many patients, nothing lost: PASS", passed is True, lines[-1])
    cases = {
        "a true alert lost in EDB": fake_per(edb=[rec(hours=2.0, caught_lvl={"brady": 0, "absence": 1})]
                                         + [rec(hours=2.0)] * 4),
        "not lower than beat_check": fake_per(icentia=[rec(ours={"brady": 3}, chk={"brady": 2})] * 40),
        "the cut is one patient's": fake_per(icentia=[rec(ours={"brady": 2}, chk={"brady": 1})] * 299
                                             + [rec(ours={"brady": 9}, chk={"brady": 9}, lvl={})]),
        "Fantasia higher than beat_check": fake_per(fantasia=[rec(hours=2.0, ours={}, chk={}, lvl={"brady": 1})] * 5),
        "a true CinC alarm lost": fake_per(cinc_lose="a000s"),
        "a beat model error": fake_per(edb=[rec(hours=2.0, errors=1)] * 5),
    }
    for what, per in cases.items():
        lines, passed = L.verdict(per, SYN, True)
        check(f"{what}: FAIL", passed is False, lines[-1])
    lost = {"x": {L.OURS: ["sustained_bradycardia"], L.CHECK: ["sustained_bradycardia"], L.LEVEL: [], "errors": []}}
    check("a synthetic right answer lost: FAIL", L.verdict(fake_per(), lost, True)[1] is False)
    check("a quick look is not judged", L.verdict(fake_per(), SYN, False)[1] is None)

    print("\nOne record, end to end: beats that alternate big and small, the beat model sees them all\n")
    keep = BC.segmenter, BC.beat_model_beats
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        x, idx = T.ecg(300.0, [1.2, 0.3], bpm=52.0, seed=7)
        pid = BM.candidates()[0]
        TM.write(tmp / "extra" / "icentia11k" / Path(BM.rel(pid)).parent, f"{pid}_s00", x, idx)
        BC.segmenter = lambda ckpt: None
        BC.beat_model_beats = lambda sig, p5, valid, model: (D.place_and_floor(sig, idx), np.ones(len(sig), bool), [])
        try:
            tag, name, r, note = L.holter_job(("icentia_new", "icentia11k", f"{pid}_s00", tmp / "extra", None, "x.pt"))
        finally:
            BC.segmenter, BC.beat_model_beats = keep
        f = {c: (r or {"cand": {c: {"false": {}}}})["cand"][c]["false"].get("brady", 0) for c in L.CANDS}
        check("ours reads the small beats as missing: false slow-rate alerts", f[L.OURS] > 0, note or str(f))
        check("beat_check sends them (the beat model gives a slow rate for the report), the level check does not",
              f[L.CHECK] > 0 and f[L.LEVEL] == 0, str(f))

    print("\nThe script\n")
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        before = TB.snapshot("checkpoints/beat_check")
        raw, extra, out, cdir = tmp / "raw", tmp / "extra", tmp / "out", tmp / "cinc"
        gate, beat = tmp / "gate.pt", tmp / "beat.pt"
        cdir.mkdir()
        x, idx = T.ecg(300.0, [1.2], seed=41)
        pid = BM.candidates()[0]
        TM.write(extra / "icentia11k" / Path(BM.rel(pid)).parent, f"{pid}_s00", x, idx)
        args = ["--raw", str(raw), "--extra", str(extra), "--cinc", str(cdir), "--gate-ckpt", str(gate),
                "--beat-ckpt", str(beat), "--workers", "1", "--out", str(out)]
        keep_n = BM.N_ICENTIA
        BM.N_ICENTIA = 1
        try:
            check("no selection of new patients: refused, with the command", L.main(args) == 1)
            (extra / "icentia11k" / BM.SELECTION_FILE).write_text(json.dumps({"accepted": [pid], "skipped": {}}))
            check("no quality gate: refused", L.main(args) == 1)
            gate.write_text("{}")
            beat.write_text("{}")
            check("no EDB: refused, with the download", L.main(args) == 1)
            for nme in TM.names_not_test("edb", [f"e0{k:03d}" for k in range(103, 200)], 1):
                TM.write(raw / "edb", nme, x, idx, sig_name=("V5",))
            for nme in TM.names_not_test("fantasia", [f"f1o{k:02d}" for k in range(1, 11)], 1):
                TM.write(raw / "fantasia", nme, x, idx, sig_name=("RESP", "ECG"), ann="ecg", other=np.zeros(len(x)))
            TD.write_cinc(cdir, "a100l", "Asystole", True, stop_at=288.0)
            keep = BC.RG.gate_blocks, BC.segmenter
            BC.RG.gate_blocks = lambda ckpt, sig: None
            BC.segmenter = lambda ckpt: TB.Sees()
            try:
                rc = L.main(args)
            finally:
                BC.RG.gate_blocks, BC.segmenter = keep
        finally:
            BM.N_ICENTIA = keep_n
        res = json.loads((out / L.OUT_FILE).read_text()) if (out / L.OUT_FILE).exists() else {}
        recs = set(res.get("records", {}))
        check("a judged run on fake data: every record, three candidates, written only to --out",
              rc == 0 and f"icentia_new/{pid}_s00" in recs and "cinc/a100l" in recs and len(recs) == 4
              and all(set(r["cand"]) == set(L.CANDS) for k, r in res["records"].items() if "cand" in r)
              and set(res["records"]["cinc/a100l"]["raised"]) == set(L.CANDS)
              and res.get("judged") is True and res.get("passed") is False
              and TB.snapshot("checkpoints/beat_check") == before,
              f"rc {rc}, {sorted(recs)}, notes {res.get('notes')}")

    print("\n" + ("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
