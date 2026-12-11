"""The verdict run of the size memory that goes on from window to window (experiments/memory_carry_eval.py), on fake
records, a fake PhysioNet and a stand-in beat model.

    python tests/test_memory_carry_eval.py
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
import test_beat_check_eval as TB  # noqa: E402
import test_beat_check_more as TM  # noqa: E402
import test_detector_compare as TD  # noqa: E402
import test_memory_trust_eval as TT  # noqa: E402

from munji_ai import config as C  # noqa: E402
from munji_ai.rules import qrs_detect as Q  # noqa: E402

FS = C.TARGET_FS
ok = True


def check(name, cond, detail=""):
    global ok
    ok = ok and bool(cond)
    print(f"  {'PASS' if cond else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))


def main() -> int:
    print("One version on one record\n")
    x, idx = TT.record()                 # 0.3 mV beats; a 2 mV artifact at 100 s, first in a window; a real 8 s pause
    skip = np.zeros(len(x), bool)
    bm, covered, errors = BC.beat_model_beats(x, None, None, TB.Sees(thr=1e9))
    E.set_version("now")
    a = BC.alert_run(x, idx, skip, None, bm, covered)
    b = E.version_run(x, idx, skip, None, bm, covered)
    check("now: the same labelled and engine alerts as beat_check_eval.alert_run, each with its gap",
          a["ref"] == [z[:2] for z in b["ref"]] and all(a["eng"][c] == [z[:2] for z in b["eng"][c]]
                                                        for c in (BC.OURS, BC.CHECK)) and a["used"] == b["used"],
          f"{b['eng'][BC.CHECK]}")
    E.set_version("carry")
    t = E.version_run(x, idx, skip, None, bm, covered)
    E.set_version("now")
    fa = [z for z in b["eng"][BC.CHECK] if z[1] == "absence" and not BC.W.matched(z[0], z[1], b["ref"])]
    fb = [z for z in t["eng"][BC.CHECK] if z[1] == "absence" and not BC.W.matched(z[0], z[1], t["ref"])]
    check("the artifact first in a window: a false absence alert now, none with carry", fa and not fb,
          f"now {fa}, carry {fb}")
    pause = [z for z in b["ref"] if z[1] == "absence"]
    check("... the real pause caught by both on its own gap, and the switch put back",
          pause and all(E.caught(z[0], z[1], z[2], v["eng"][BC.CHECK]) for v in (b, t) for z in pause)
          and Q.MEMORY_CARRY is False, f"{pause}")
    skip2 = skip.copy()
    skip2[int(150 * FS):int(152 * FS)] = True
    E.set_version("carry")
    s2 = E.version_run(x, idx, skip2, None, bm, covered)
    E.set_version("now")
    check("a stretch of missing samples: its windows not analysed, the memory handed across them",
          s2["used"] == t["used"] - 16 and [z for z in s2["eng"][BC.CHECK] if z[1] == "absence"
                                            and not BC.W.matched(z[0], z[1], s2["ref"])] == [],
          f"{t['used']} -> {s2['used']} windows")

    print("\nMatching on the same gap\n")
    beats = np.array([0, 250, 500, 3000, 3250], np.int64)
    check("the labelled gap: the longest between labelled beats, the window's edges included",
          E.labelled_gap(beats, 0, 10000) == (3250, 9999) and E.labelled_gap(beats, 0, 3200) == (500, 3000))
    eng = [(40.0, "absence", (3300, 9000)), (45.0, "brady", None)]
    check("an absence alert caught only by one whose gap overlaps; brady by time alone",
          E.caught(42.0, "absence", (3250, 9999), eng) and not E.caught(42.0, "absence", (100, 3000), eng)
          and E.caught(30.0, "brady", None, eng) and not E.caught(90.0, "absence", (3250, 9999), eng))

    print("\nThe new patients\n")
    cands = BM.candidates()
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        extra, raw = tmp / "extra", tmp / "raw"
        fetched = []

        def stub(p, ex):
            fetched.append(p)
            return "PhysioNet has no .atr" if p == cands[8] else ""

        (extra / "icentia11k").mkdir(parents=True)
        (extra / "icentia11k" / BM.SELECTION_FILE).write_text(json.dumps(
            {"accepted": cands[:3], "skipped": {cands[3]: "PhysioNet has no .atr"}}))
        try:
            E.select_new(extra, 2, raw, set(), log=lambda m: None, fetcher=stub)
            refused = False
        except FileNotFoundError:
            refused = True
        check("without memory_trust_eval.py's selection: refused (no knowing which patients are new)",
              refused and not fetched)
        (extra / "icentia11k" / MT.SELECTION_FILE).write_text(json.dumps(
            {"accepted": cands[4:6], "skipped": {cands[6]: "in a beat cache"}}))
        (raw / "icentia11k" / Path(BM.rel(cands[7])).parent).mkdir(parents=True)
        sel = E.select_new(extra, 2, raw, set(), log=lambda m: None, fetcher=stub)
        check("the next in beat_check_more.py's order after all both took or skipped, skipped as they skip",
              sel["accepted"] == [cands[9], cands[10]] and sel["left_out"] == 7
              and sel["skipped"].get(cands[7]) == "already under data/raw"
              and sel["skipped"].get(cands[8]) == "PhysioNet has no .atr", f"{sel}")
        n = len(fetched)
        again = E.select_new(extra, 2, raw, set(), log=lambda m: None, fetcher=stub)
        check("kept in its own file: a second run takes the same ones and fetches nothing",
              again["accepted"] == sel["accepted"] and len(fetched) == n
              and (extra / "icentia11k" / E.SELECTION_FILE).exists())

    print("\nA record, CinC 2015 and the synthetic cases, both versions\n")
    keep_seg = BC.segmenter
    BC.segmenter = lambda ckpt: TB.Sees(thr=1e9)
    try:
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            new = cands[10]
            TM.write(tmp / "extra" / "icentia11k" / Path(BM.rel(new)).parent, f"{new}_s00", *TT.record())
            tag, name, r, note = E.record_job(("icentia_new", "icentia11k", f"{new}_s00", tmp / "extra", None, "x.pt"))
            check("a record: both versions, the same labelled alerts, the pause real and caught by both on its gap, "
                  "fewer false alerts with carry", r is not None and r["same_ref"]
                  and any(z["family"] == "absence" and z["real"] for z in r["labelled"])
                  and r["now"][BC.CHECK]["caught_real"].get("absence", 0)
                  == r["carry"][BC.CHECK]["caught_real"].get("absence", 0) >= 1
                  and sum(r["carry"][BC.CHECK]["false"].values()) < sum(r["now"][BC.CHECK]["false"].values()),
                  note or json.dumps({v: r[v][BC.CHECK] for v in E.VERSIONS}))
            cdir = tmp / "cinc"
            cdir.mkdir()
            TD.write_cinc(cdir, "a100l", "Asystole", True, stop_at=288.0)
            tag, name, c, note = E.cinc_job((str(cdir / "a100l.hea"), None, "x.pt"))
            check("CinC 2015: a true asystole raised by both versions, judged on the same windows", c is not None
                  and all(c[v]["raised"][BC.CHECK] for v in E.VERSIONS)
                  and c["now"]["windows"] == c["carry"]["windows"] > 0, note or str(c))
        syn = E.synthetic(TB.Sees(thr=1e9))
        check("synthetic: every right answer kept, every stream with an event alerting as now, none without one "
              "alerting more", not E.lost_synthetic(syn) and len(syn["event"]) == 17
              and all(syn["streams"]["now"][n]["alerts"] for n, e in syn["event"].items() if e),
              "; ".join(E.lost_synthetic(syn)))
        lost = copy.deepcopy(syn)
        n0 = "standstill, P waves 0.25 mV"
        lost["streams"]["carry"][n0]["alerts"] = [z for z in lost["streams"]["carry"][n0]["alerts"]
                                                  if z[1] != "asystole"]
        n1 = "an artifact first, then 0.35 mV beats"
        lost["streams"]["carry"][n1]["alerts"] = lost["streams"]["now"][n1]["alerts"] + [[100.0, "pause"]]
        named = E.lost_synthetic(lost)
        check("... a standstill alert lost and an extra alert are named",
              len(named) == 2 and named[0].startswith(n0 + ": asystole") and named[1].startswith(n1), f"{named}")
        check("the switch is off after every job", Q.MEMORY_CARRY is False)
    finally:
        BC.segmenter = keep_seg

    print("\nThe verdict\n")
    per = {"icentia_new/a": r, "icentia_new/b": copy.deepcopy(r), "edb/e": copy.deepcopy(r),
           "fantasia/f": copy.deepcopy(r), "cinc/a100l": c, "cinc/b187l": copy.deepcopy(c)}
    lines, passed = E.verdict(per, syn, True)
    check("helps, loses nothing: PASS; b187l reported", passed is True and any("b187l" in ln for ln in lines),
          "\n" + "\n".join(lines))
    bad = copy.deepcopy(per)
    bad["edb/e"]["carry"][BC.CHECK]["caught_real"]["absence"] = 0
    lines, passed = E.verdict(bad, syn, True)
    check("a real alert lost in one record: FAIL, named with its QRS size", passed is False
          and any("REAL ALERTS LOST: e (absence, QRS" in ln for ln in lines))
    bad = copy.deepcopy(per)
    for k in ("icentia_new/a", "icentia_new/b"):
        bad[k]["carry"][BC.CHECK]["false"] = dict(bad[k]["now"][BC.CHECK]["false"])
    check("no cut on the new patients: FAIL", E.verdict(bad, syn, True)[1] is False)
    bad = copy.deepcopy(per)
    bad["fantasia/f"]["carry"]["hr_ok"] = int(0.9 * bad["fantasia/f"]["now"]["hr_ok"])
    check("the rate within EC13 lower by more than 0.5 points: FAIL", E.verdict(bad, syn, True)[1] is False)
    bad = copy.deepcopy(per)
    bad["cinc/a100l"]["carry"]["raised"][BC.CHECK] = False
    check("a CinC true alarm lost: FAIL", E.verdict(bad, syn, True)[1] is False)
    check("a synthetic alert lost: FAIL", E.verdict(per, lost, True)[1] is False)
    check("a quick look is not judged", E.verdict(per, syn, False)[1] is None)
    check("no Fantasia: not judged", E.verdict({k: v for k, v in per.items() if not k.startswith("fantasia")},
                                               syn, True)[1] is None)

    print("\nThe script\n")
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        before = {d: TB.snapshot(d) for d in ("checkpoints/memory_carry", "data/beat_check_extra")}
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

        def stub(p, ex):
            TM.write(Path(ex) / "icentia11k" / Path(BM.rel(p)).parent, f"{p}_s00", x, idx)
            return ""

        keep = BM.fetch, E.N_ICENTIA, BC.RG.gate_blocks, BC.segmenter, E.synthetic
        BM.fetch, E.N_ICENTIA, E.synthetic = stub, 2, (lambda model: syn)
        args = ["--raw", str(raw), "--extra", str(extra), "--cinc", str(cdir), "--gate-ckpt", str(gate),
                "--beat-ckpt", str(beat), "--cache-dir", str(tmp), "--workers", "1", "--out", str(out)]
        try:
            check("download only: the 2 new patients fetched, then stops", E.main(args + ["--download-only"]) == 0
                  and json.loads((extra / "icentia11k" / E.SELECTION_FILE).read_text())["accepted"]
                  == [cands[3], cands[4]])
            check("no quality gate: refused", E.main(args) == 1)
            gate.write_text("{}")
            beat.write_text("{}")
            BC.RG.gate_blocks = lambda ckpt, sig: None
            BC.segmenter = lambda ckpt: TB.Sees(thr=1e9)
            rc = E.main(args)
        finally:
            BM.fetch, E.N_ICENTIA, BC.RG.gate_blocks, BC.segmenter, E.synthetic = keep
        res = json.loads((out / E.OUT_FILE).read_text()) if (out / E.OUT_FILE).exists() else {}
        check("a judged run on fake data: every record, PASS where the change helps and loses nothing, written only "
              "to --out", rc == 0 and len(res.get("records", {})) == 5 and res.get("judged") is True
              and res.get("passed") is True and all(TB.snapshot(d) == v for d, v in before.items()),
              f"rc {rc}, notes {res.get('notes')}\n" + "\n".join(res.get("lines", [])))

    print("\n" + ("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
