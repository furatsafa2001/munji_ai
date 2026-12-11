"""The verdict run of the P-wave check, alone and with the memory that goes on (experiments/p_wave_eval.py), on fake
records, a fake PhysioNet and a stand-in beat model.

    python tests/test_p_wave_eval.py
"""

import copy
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
import memory_carry_eval as E  # noqa: E402
import memory_trust_eval as MT  # noqa: E402
import p_wave_eval as PE  # noqa: E402
import test_beat_check_eval as TB  # noqa: E402
import test_beat_check_more as TM  # noqa: E402
import test_detector_compare as TD  # noqa: E402
import test_memory_trust_eval as TT  # noqa: E402

from munji_ai import config as C  # noqa: E402
from munji_ai.rules import p_wave as PW  # noqa: E402
from munji_ai.rules import qrs_detect as Q  # noqa: E402

FS = C.TARGET_FS
CHECK = BC.CHECK
ok = True


def check(name, cond, detail=""):
    global ok
    ok = ok and bool(cond)
    print(f"  {'PASS' if cond else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))


def block_record() -> tuple:
    """300 s: 60 s of sinus rhythm, then a complete heart block (QRS of 1.0 mV at 30 bpm, P waves of 0.6 mV at 75 bpm),
    every QRS labelled; not on the model path (a record to write)."""
    x, t = PE.heart_block(0.6, sec=300.0, path=False)
    return x, np.sort(np.round(t * FS).astype(np.int64))


def main() -> int:
    print("One version on one record\n")
    x, idx = block_record()
    xm = PE.on_path(x)
    skip = np.zeros(len(xm), bool)
    bm, covered, errors = BC.beat_model_beats(xm, None, None, TB.Sees(thr=1e9))
    pw = PW.from_signal(xm, FS)
    runs = {}
    for v in PE.VERSIONS:
        PE.set_version(v)
        runs[v] = PE.version_run(xm, idx, skip, None, bm, covered, pw)
    PE.restore()
    brady = [z for z in runs["now"]["ref"] if z[1] == "brady"]
    check("a heart block after sinus rhythm, P waves of 0.6 mV: a P wave learnt; labelled bradycardia alerts, the same "
          "in every version; the switches put back as the app has them", pw is not None and brady
          and all(runs[v]["ref"] == runs["now"]["ref"] for v in PE.VERSIONS)
          and (Q.P_WAVE_CHECK, Q.MEMORY_CARRY) == PE.DEFAULTS == (True, False), f"{len(brady)} labelled")
    when = {v: [t for t, f, _ in runs[v]["eng"][BC.OURS] if f == "brady"] for v in PE.VERSIONS}
    check("... the engine (no beat model check) sends one at each labelled one's moment with now_p and carry_p; now "
          "later, counting the P waves in some windows", when["now_p"] == when["carry_p"] == [z[0] for z in brady]
          and (not when["now"] or when["now"][0] > brady[0][0]), f"{when}, labelled at {[z[0] for z in brady]}")
    check("... and the rate within EC13 in more windows with the check", runs["now_p"]["hr_ok"] > runs["now"]["hr_ok"],
          f"{runs['now']['hr_ok']} -> {runs['now_p']['hr_ok']} of {runs['now']['hr_n']}")
    PE.set_version("now_p")
    none = PE.version_run(xm, idx, skip, None, bm, covered, None)
    PE.restore()
    check("now_p with no P wave learnt: the same alerts as now", none["eng"] == runs["now"]["eng"]
          and none["ref"] == runs["now"]["ref"])

    print("\nMatching\n")
    lab = [{"t": 100.0, "family": "absence", "gap": [1000, 3000], "real_new": True, "real_old": True},
           {"t": 200.0, "family": "absence", "gap": [5000, 7000], "real_new": False, "real_old": True},
           {"t": 300.0, "family": "brady", "gap": [0, 10], "real_new": True, "real_old": True}]
    eng = [(101.0, "absence", (2980, 4000)), (205.0, "absence", (5500, 6000)), (310.0, "brady", None),
           (400.0, "brady", None)]
    ref = [(100.0, "absence", None), (200.0, "absence", None), (300.0, "brady", None)]
    m = PE.matches(lab, eng, ref)
    check("gaps sharing 20 samples (under 150 ms): not the same gap for bar D, the same for the loose count and by "
          "time", m["caught_real"] == {"brady": 1} and m["caught_real_loose"] == {"absence": 1, "brady": 1}
          and m["caught_real_time"] == {"absence": 1, "brady": 1}, f"{m}")
    check("real as size05 alone counts the absence real_check took away; an engine alert with no labelled one near: "
          "false", m["caught_real_size05"] == {"absence": 1, "brady": 1} and m["caught"] == {"absence": 1, "brady": 1}
          and m["false"] == {"brady": 1})

    print("\nThe new patients\n")
    cands = BM.candidates()
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        extra, raw = tmp / "extra", tmp / "raw"
        fetched = []

        def stub(p, ex):
            fetched.append(p)
            return "PhysioNet has no .atr" if p == cands[9] else ""

        (extra / "icentia11k").mkdir(parents=True)
        (extra / "icentia11k" / BM.SELECTION_FILE).write_text(json.dumps(
            {"accepted": cands[:3], "skipped": {cands[3]: "PhysioNet has no .atr"}}))
        (extra / "icentia11k" / MT.SELECTION_FILE).write_text(json.dumps(
            {"accepted": cands[4:6], "skipped": {cands[6]: "in a beat cache"}}))
        try:
            PE.select_new(extra, 2, raw, set(), log=lambda m: None, fetcher=stub)
            refused = False
        except FileNotFoundError:
            refused = True
        check("without memory_carry_eval.py's selection: refused (no knowing which patients are new)",
              refused and not fetched)
        (extra / "icentia11k" / E.SELECTION_FILE).write_text(json.dumps({"accepted": cands[7:8], "skipped": {}}))
        (raw / "icentia11k" / Path(BM.rel(cands[8])).parent).mkdir(parents=True)
        sel = PE.select_new(extra, 2, raw, set(), log=lambda m: None, fetcher=stub)
        check("the next in beat_check_more.py's order after all three took or skipped, skipped as they skip",
              sel["accepted"] == [cands[10], cands[11]] and sel["left_out"] == 8
              and sel["skipped"].get(cands[8]) == "already under data/raw"
              and sel["skipped"].get(cands[9]) == "PhysioNet has no .atr", f"{sel}")
        n = len(fetched)
        again = PE.select_new(extra, 2, raw, set(), log=lambda m: None, fetcher=stub)
        check("kept in its own file: a second run takes the same ones and fetches nothing",
              again["accepted"] == sel["accepted"] and len(fetched) == n
              and (extra / "icentia11k" / PE.SELECTION_FILE).exists())

    print("\nA record, CinC 2015 and the synthetic cases, every version\n")
    keep_seg = BC.segmenter
    BC.segmenter = lambda ckpt: TB.Sees(thr=1e9)
    try:
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            for p, rec in ((cands[11], block_record()), (cands[12], TT.record())):
                TM.write(tmp / "extra" / "icentia11k" / Path(BM.rel(p)).parent, f"{p}_s00", *rec)
            tag, name, h, note = PE.record_job(("icentia_new", "icentia11k", f"{cands[11]}_s00", tmp / "extra", None,
                                                "x.pt"))
            brady = [a for a in h["labelled"] if a["family"] == "brady"] if h else []
            got = {v: (h[v][BC.OURS]["caught"].get("brady", 0), h[v]["hr_ok"]) for v in PE.VERSIONS} if h else {}
            check("the heart block record: a P wave learnt, the same labelled alerts in every version, each labelled "
                  "bradycardia caught by the engine with now_p and carry_p, the rate within EC13 in every window with "
                  "them, in fewer than half with now", h is not None and h["p_wave"]["found"] and h["same_ref"]
                  and brady and got["now_p"] == got["carry_p"] == (len(brady), h["now_p"]["hr_n"])
                  and 2 * got["now"][1] < h["now"]["hr_n"], note or f"{got} of {len(brady)}")
            check("... size05_real_eval calls them not real: it takes P waves of 0.6 mV for beats left unlabelled (so "
                  "bar D cannot see such a block; E, H and every labelled alert can)",
                  brady and all(not a["real_new"] and a["why"] == "unlabelled" for a in brady))
            tag, name, r, note = PE.record_job(("icentia_new", "icentia11k", f"{cands[12]}_s00", tmp / "extra", None,
                                                "x.pt"))
            check("a record with no P wave (0.3 mV beats, an artifact, a real pause): now_p as now; the pause real by "
                  "real_check and caught on its gap by all; fewer false alerts with carry_p", r is not None
                  and not r["p_wave"]["found"] and r["now_p"] == r["now"]
                  and any(a["family"] == "absence" and a["real_new"] for a in r["labelled"])
                  and all(r[v][CHECK]["caught_real"].get("absence", 0) >= 1 for v in PE.VERSIONS)
                  and sum(r["carry_p"][CHECK]["false"].values()) < sum(r["now_p"][CHECK]["false"].values()),
                  note or json.dumps({v: r[v][CHECK] for v in PE.VERSIONS}))
            cdir = tmp / "cinc"
            cdir.mkdir()
            TD.write_cinc(cdir, "a100l", "Asystole", True, stop_at=288.0)
            tag, name, c, note = PE.cinc_job((str(cdir / "a100l.hea"), None, "x.pt"))
            check("CinC 2015: a true asystole raised by every version, judged on the same windows", c is not None
                  and "p_wave" in c and all(c[v]["raised"][CHECK] for v in PE.VERSIONS)
                  and c["now"]["windows"] == c["now_p"]["windows"] == c["carry_p"]["windows"] > 0, note or str(c))
        syn = PE.synthetic(TB.Sees(thr=1e9))
        limit = PE.known_limit(syn)
        check("synthetic: every right answer kept, every heart block read at the ventricles' rate with a bradycardia "
              "alert, in both steps; one known limit apart", not PE.lost_synthetic(syn, "now", "now_p")
              and not PE.lost_synthetic(syn, "now_p", "carry_p") and not PE.h_lines(syn, "now", "now_p")[1]
              and not PE.h_lines(syn, "now_p", "carry_p")[1] and len(limit) == 1 and "0.4 mV" in limit[0]
              and len(syn["event"]) == 17 + len(PE.p_streams()),
              "; ".join(PE.lost_synthetic(syn, "now", "now_p") + PE.h_lines(syn, "now", "now_p")[1]))
        lost = copy.deepcopy(syn)
        n0 = next(n for n, b in syn["block"].items() if b["judged"])
        lost["streams"]["now_p"][n0]["alerts"] = []
        lost["streams"]["now_p"][n0]["block_brady"] = []
        check("... a heart block's alerts lost: named by C and by H", PE.lost_synthetic(lost, "now", "now_p")
              and PE.h_lines(lost, "now", "now_p")[1] == [n0])
        check("the switches put back after every job: the P-wave check on, the memory off",
              (Q.P_WAVE_CHECK, Q.MEMORY_CARRY) == (True, False))
    finally:
        BC.segmenter = keep_seg

    print("\nThe verdict\n")
    per = {"icentia_new/a": r, "icentia_new/b": copy.deepcopy(r), "edb/e": copy.deepcopy(r), "edb/h": h,
           "fantasia/f": copy.deepcopy(r), "cinc/a100l": c, "cinc/b187l": copy.deepcopy(c)}
    lines, passed = PE.verdict(per, syn, True)
    check("loses nothing, reads the heart block, and the memory then cuts false alerts: both steps PASS; P waves and "
          "b187l reported", passed == {"p_wave": True, "carry": True} and any("b187l" in ln for ln in lines)
          and any("learnt at patch-on" in ln for ln in lines), "\n" + "\n".join(lines))
    bad = copy.deepcopy(per)
    bad["edb/e"]["now_p"][CHECK]["caught_real"]["absence"] = 0
    lines, passed = PE.verdict(bad, syn, True)
    check("a real alert lost by the check in one record: step 1 FAIL, named with its QRS size; step 2 not judged",
          passed == {"p_wave": False, "carry": None} and any("REAL ALERTS LOST: e (absence, QRS" in ln for ln in lines)
          and any("step 1 did not pass" in ln for ln in lines))
    bad = copy.deepcopy(per)
    for k in ("icentia_new/a", "icentia_new/b"):
        bad[k]["carry_p"][CHECK]["false"] = dict(bad[k]["now_p"][CHECK]["false"])
    check("no cut on the new patients with the memory: step 1 PASS, step 2 FAIL",
          PE.verdict(bad, syn, True)[1] == {"p_wave": True, "carry": False})
    bad = copy.deepcopy(per)
    bad["fantasia/f"]["now_p"]["hr_ok"] = int(0.9 * bad["fantasia/f"]["now"]["hr_ok"])
    check("the rate within EC13 lower by more than 0.5 points: step 1 FAIL", PE.verdict(bad, syn, True)[1]["p_wave"]
          is False)
    bad = copy.deepcopy(per)
    bad["cinc/a100l"]["now_p"]["raised"][CHECK] = False
    check("a CinC true alarm lost: step 1 FAIL", PE.verdict(bad, syn, True)[1]["p_wave"] is False)
    check("a heart block's alerts lost in the synthetic streams: step 1 FAIL", PE.verdict(per, lost, True)[1]["p_wave"]
          is False)
    check("a quick look is not judged", PE.verdict(per, syn, False)[1] == {"p_wave": None, "carry": None})
    check("no Fantasia: not judged", PE.verdict({k: v for k, v in per.items() if not k.startswith("fantasia")},
                                                syn, True)[1] == {"p_wave": None, "carry": None})

    print("\nThe script\n")
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        before = {d: TB.snapshot(d) for d in ("checkpoints/p_wave", "data/beat_check_extra")}
        raw, extra, out, cdir = tmp / "raw", tmp / "extra", tmp / "out", tmp / "cinc"
        gate, beat = tmp / "gate.pt", tmp / "beat.pt"
        cdir.mkdir()
        x, idx = TT.record(seed=3)
        for nme in TM.names_not_test("edb", [f"e0{k:03d}" for k in range(103, 200)], 1):
            TM.write(raw / "edb", nme, x, idx, sig_name=("V5",))
        for nme in TM.names_not_test("fantasia", [f"f{g}{a}{k:02d}" for g in (1, 2) for a in "oy"
                                                  for k in range(1, 11)], 1):
            TM.write(raw / "fantasia", nme, x, idx, sig_name=("RESP", "ECG"), ann="ecg", other=np.zeros(len(x)))
        TD.write_cinc(cdir, "a100l", "Asystole", True, stop_at=288.0)
        (extra / "icentia11k").mkdir(parents=True)
        (extra / "icentia11k" / BM.SELECTION_FILE).write_text(json.dumps({"accepted": cands[:2], "skipped": {}}))
        (extra / "icentia11k" / MT.SELECTION_FILE).write_text(json.dumps({"accepted": cands[2:3], "skipped": {}}))
        (extra / "icentia11k" / E.SELECTION_FILE).write_text(json.dumps({"accepted": cands[3:4], "skipped": {}}))

        def stub(p, ex):
            TM.write(Path(ex) / "icentia11k" / Path(BM.rel(p)).parent, f"{p}_s00", x, idx)
            return ""

        keep = BM.fetch, PE.N_ICENTIA, BC.RG.gate_blocks, BC.segmenter, PE.synthetic
        BM.fetch, PE.N_ICENTIA, PE.synthetic = stub, 2, (lambda model: syn)
        args = ["--raw", str(raw), "--extra", str(extra), "--cinc", str(cdir), "--gate-ckpt", str(gate),
                "--beat-ckpt", str(beat), "--cache-dir", str(tmp), "--workers", "1", "--out", str(out)]
        try:
            check("download only: the 2 new patients fetched, then stops", PE.main(args + ["--download-only"]) == 0
                  and json.loads((extra / "icentia11k" / PE.SELECTION_FILE).read_text())["accepted"]
                  == [cands[4], cands[5]])
            check("no quality gate: refused", PE.main(args) == 1)
            gate.write_text("{}")
            beat.write_text("{}")
            BC.RG.gate_blocks = lambda ckpt, sig: None
            BC.segmenter = lambda ckpt: TB.Sees(thr=1e9)
            rc = PE.main(args)
        finally:
            BM.fetch, PE.N_ICENTIA, BC.RG.gate_blocks, BC.segmenter, PE.synthetic = keep
        res = json.loads((out / PE.OUT_FILE).read_text()) if (out / PE.OUT_FILE).exists() else {}
        check("a judged run on fake data: every record, both steps PASS where the changes help and lose nothing, "
              "written only to --out", rc == 0 and len(res.get("records", {})) == 5 and res.get("judged") is True
              and res.get("passed") == {"p_wave": True, "carry": True}
              and all(TB.snapshot(d) == v for d, v in before.items()),
              f"rc {rc}, notes {res.get('notes')}\n" + "\n".join(res.get("lines", [])))

    print("\n" + ("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
