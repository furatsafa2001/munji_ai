"""The verdict run of the size memory that must earn its say (experiments/memory_trust_eval.py), on fake records, a
fake PhysioNet and a stand-in beat model.

    python tests/test_memory_trust_eval.py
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
import memory_trust_eval as E  # noqa: E402
import test_beat_check_eval as TB  # noqa: E402
import test_beat_check_more as TM  # noqa: E402
import test_detector_compare as TD  # noqa: E402
import test_rate_alert_why as T  # noqa: E402

from munji_ai import config as C  # noqa: E402
from munji_ai.rules import qrs_detect as Q  # noqa: E402

FS = C.TARGET_FS
ok = True


def check(name, cond, detail=""):
    global ok
    ok = ok and bool(cond)
    print(f"  {'PASS' if cond else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))


def record(seed=0):
    """300 s of 0.3 mV beats, labelled; a 2 mV artifact at 100 s, not labelled (first in some windows: the memory
    locks on it); a real 8 s pause at 200 s, labelled by its missing beats."""
    x, idx = T.ecg(300.0, [0.3], seed=seed)
    a0 = int(100.0 * FS)
    x[a0:a0 + int(0.6 * FS)] += 2.0 * np.sin(2 * np.pi * 3 * np.arange(int(0.6 * FS)) / FS)
    k0, k1 = int(200 * FS), int(208 * FS)
    x[k0:k1] = np.random.default_rng(4).normal(0, 0.01, k1 - k0)
    return x, idx[(idx < k0) | (idx >= k1)]


def main() -> int:
    print("One version on one record: beat_check_eval.alert_run, with the EC13 count\n")
    x, idx = record()
    skip = np.zeros(len(x), bool)
    model = TB.Sees(thr=1e9)                          # a beat model that sees nothing: the check keeps every finding
    bm, covered, errors = BC.beat_model_beats(x, None, None, model)
    E.set_version("now")
    a = BC.alert_run(x, idx, skip, None, bm, covered)
    b = E.version_run(x, idx, skip, None, bm, covered)
    check("now: the same labelled and engine alerts as beat_check_eval.alert_run",
          a["ref"] == b["ref"] and a["eng"] == b["eng"] and a["used"] == b["used"], f"{b['eng'][BC.CHECK]}")
    check("... and the rate within EC13 counted on the same windows", 0 < b["hr_ok"] <= b["hr_n"] <= b["used"],
          f"{b['hr_ok']} of {b['hr_n']}")
    E.set_version("trust")
    t = E.version_run(x, idx, skip, None, bm, covered)
    E.set_version("now")
    fa = [z for z in b["eng"][BC.CHECK] if z[1] == "absence" and not BC.W.matched(*z, b["ref"])]
    fb = [z for z in t["eng"][BC.CHECK] if z[1] == "absence" and not BC.W.matched(*z, t["ref"])]
    check("the artifact first in a window: a false absence alert now, none with trust", fa and not fb,
          f"now {fa}, trust {fb}")
    check("... the real pause matched by both, and the switch put back",
          all(any(BC.W.matched(tt, f, v["eng"][BC.CHECK]) for v in (b, t)) for tt, f in b["ref"] if f == "absence")
          and Q.MEMORY_TRUST is False)

    print("\nThe new patients\n")
    cands = BM.candidates()
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        extra, raw = tmp / "extra", tmp / "raw"
        fetched = []

        def stub(p, ex):
            fetched.append(p)
            return "PhysioNet has no .atr" if p == cands[6] else ""

        try:
            E.select_new(extra, 2, raw, set(), log=lambda m: None, fetcher=stub)
            refused = False
        except FileNotFoundError:
            refused = True
        check("without beat_check_more.py's selection: refused (no knowing which patients are new)",
              refused and not fetched)
        (extra / "icentia11k").mkdir(parents=True)
        (extra / "icentia11k" / BM.SELECTION_FILE).write_text(json.dumps(
            {"accepted": cands[:3], "skipped": {cands[3]: "PhysioNet has no .atr"}}))
        (raw / "icentia11k" / Path(BM.rel(cands[4])).parent).mkdir(parents=True)
        sel = E.select_new(extra, 2, raw, {f"icentia11k:{cands[5]}"}, log=lambda m: None, fetcher=stub)
        check("the next in beat_check_more.py's order after all it took or skipped, skipped as it skips",
              sel["accepted"] == [cands[7], cands[8]] and sel["left_out"] == 4
              and sel["skipped"].get(cands[4]) == "already under data/raw"
              and sel["skipped"].get(cands[5]) == "in a beat cache"
              and sel["skipped"].get(cands[6]) == "PhysioNet has no .atr", f"{sel}")
        n = len(fetched)
        again = E.select_new(extra, 2, raw, set(), log=lambda m: None, fetcher=stub)
        check("kept in its own file: a second run takes the same ones and fetches nothing",
              again["accepted"] == sel["accepted"] and len(fetched) == n
              and (extra / "icentia11k" / E.SELECTION_FILE).exists()
              and json.loads((extra / "icentia11k" / BM.SELECTION_FILE).read_text())["accepted"] == cands[:3])

    print("\nA record, CinC 2015 and the synthetic cases, both versions\n")
    keep_seg = BC.segmenter
    BC.segmenter = lambda ckpt: TB.Sees(thr=1e9)
    try:
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            new = cands[10]
            TM.write(tmp / "extra" / "icentia11k" / Path(BM.rel(new)).parent, f"{new}_s00", *record())
            tag, name, r, note = E.record_job(("icentia_new", "icentia11k", f"{new}_s00", tmp / "extra", None, "x.pt"))
            check("a record: both versions, the same labelled alerts, the pause real and matched by both, fewer false "
                  "alerts with trust", r is not None and r["same_ref"]
                  and any(z["family"] == "absence" and z["real"] for z in r["labelled"])
                  and r["now"][BC.CHECK]["caught_real"].get("absence", 0)
                  == r["trust"][BC.CHECK]["caught_real"].get("absence", 0) >= 1
                  and sum(r["trust"][BC.CHECK]["false"].values()) < sum(r["now"][BC.CHECK]["false"].values()),
                  note or json.dumps({v: r[v][BC.CHECK] for v in E.VERSIONS}))
            cdir = tmp / "cinc"
            cdir.mkdir()
            TD.write_cinc(cdir, "a100l", "Asystole", True, stop_at=288.0)
            tag, name, c, note = E.cinc_job((str(cdir / "a100l.hea"), None, "x.pt"))
            check("CinC 2015: a true asystole raised by both versions", c is not None
                  and all(c[v]["raised"][BC.CHECK] for v in E.VERSIONS), note or str(c))
        syn = E.synthetic(TB.Sees(thr=1e9))
        sa, sb = syn["standstill"]["now"], syn["standstill"]["trust"]
        check("synthetic: every right answer kept; the streamed standstill alerts at the same moment",
              not E.lost_synthetic(syn) and all(sa[p]["first_alert"] is not None for p in sa), f"{sa} -> {sb}")
        lost = copy.deepcopy(syn)
        lost["standstill"]["trust"]["0.25"]["first_alert"] = None
        check("... a standstill alert lost is named", E.lost_synthetic(lost) == ["standstill P waves 0.25 mV"])
        check("the switch is off after every job", Q.MEMORY_TRUST is False)
    finally:
        BC.segmenter = keep_seg

    print("\nThe verdict\n")
    per = {"icentia_new/a": r, "icentia_new/b": copy.deepcopy(r), "edb/e": copy.deepcopy(r),
           "fantasia/f": copy.deepcopy(r), "cinc/a100l": c}
    lines, passed = E.verdict(per, syn, True)
    check("helps, loses nothing: PASS", passed is True, "\n" + "\n".join(lines))
    bad = copy.deepcopy(per)
    bad["edb/e"]["trust"][BC.CHECK]["caught_real"]["absence"] = 0
    lines, passed = E.verdict(bad, syn, True)
    check("a real alert lost in one record: FAIL, named", passed is False
          and any("REAL ALERTS LOST: e (absence)" in ln for ln in lines))
    bad = copy.deepcopy(per)
    for k in ("icentia_new/a", "icentia_new/b"):
        bad[k]["trust"][BC.CHECK]["false"] = dict(bad[k]["now"][BC.CHECK]["false"])
    check("no cut on the new patients: FAIL", E.verdict(bad, syn, True)[1] is False)
    bad = copy.deepcopy(per)
    bad["fantasia/f"]["trust"]["hr_ok"] = int(0.9 * bad["fantasia/f"]["now"]["hr_ok"])
    check("the rate within EC13 lower by more than 0.5 points: FAIL", E.verdict(bad, syn, True)[1] is False)
    bad = copy.deepcopy(per)
    bad["cinc/a100l"]["trust"]["raised"][BC.CHECK] = False
    check("a CinC true alarm lost: FAIL", E.verdict(bad, syn, True)[1] is False)
    check("a quick look is not judged", E.verdict(per, syn, False)[1] is None)
    check("no Fantasia: not judged", E.verdict({k: v for k, v in per.items() if not k.startswith("fantasia")},
                                               syn, True)[1] is None)

    print("\nThe script\n")
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        before = {d: TB.snapshot(d) for d in ("checkpoints/memory_trust", "data/beat_check_extra")}
        raw, extra, out, cdir = tmp / "raw", tmp / "extra", tmp / "out", tmp / "cinc"
        gate, beat = tmp / "gate.pt", tmp / "beat.pt"
        cdir.mkdir()
        x, idx = record(seed=3)
        for nme in TM.names_not_test("edb", [f"e0{k:03d}" for k in range(103, 200)], 1):
            TM.write(raw / "edb", nme, x, idx, sig_name=("V5",))
        for nme in TM.names_not_test("fantasia", [f"f{g}{a}{k:02d}" for g in (1, 2) for a in "oy"
                                                  for k in range(1, 11)], 1):
            TM.write(raw / "fantasia", nme, x, idx, sig_name=("RESP", "ECG"), ann="ecg", other=np.zeros(len(x)))
        TD.write_cinc(cdir, "a100l", "Asystole", True, stop_at=288.0)
        (extra / "icentia11k").mkdir(parents=True)
        (extra / "icentia11k" / BM.SELECTION_FILE).write_text(json.dumps({"accepted": cands[:2], "skipped": {}}))

        def stub(p, ex):
            TM.write(Path(ex) / "icentia11k" / Path(BM.rel(p)).parent, f"{p}_s00", x, idx)
            return ""

        keep = BM.fetch, E.N_ICENTIA, BC.RG.gate_blocks, BC.segmenter
        BM.fetch, E.N_ICENTIA = stub, 2
        args = ["--raw", str(raw), "--extra", str(extra), "--cinc", str(cdir), "--gate-ckpt", str(gate),
                "--beat-ckpt", str(beat), "--cache-dir", str(tmp), "--workers", "1", "--out", str(out)]
        try:
            check("download only: the 2 new patients fetched, then stops", E.main(args + ["--download-only"]) == 0
                  and json.loads((extra / "icentia11k" / E.SELECTION_FILE).read_text())["accepted"]
                  == [cands[2], cands[3]])
            check("no quality gate: refused", E.main(args) == 1)
            gate.write_text("{}")
            beat.write_text("{}")
            BC.RG.gate_blocks = lambda ckpt, sig: None
            BC.segmenter = lambda ckpt: TB.Sees(thr=1e9)
            rc = E.main(args)
        finally:
            BM.fetch, E.N_ICENTIA, BC.RG.gate_blocks, BC.segmenter = keep
        res = json.loads((out / E.OUT_FILE).read_text()) if (out / E.OUT_FILE).exists() else {}
        check("a judged run on fake data: every record, PASS where the change helps and loses nothing, written only "
              "to --out", rc == 0 and len(res.get("records", {})) == 5 and res.get("judged") is True
              and res.get("passed") is True and all(TB.snapshot(d) == v for d, v in before.items()),
              f"rc {rc}, notes {res.get('notes')}\n" + "\n".join(res.get("lines", [])))

    print("\n" + ("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
