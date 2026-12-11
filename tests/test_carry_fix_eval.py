"""The run of the two fixes for the memory that goes on (experiments/carry_fix_eval.py), on fake records, a fake
PhysioNet and a stand-in beat model.

    python tests/test_carry_fix_eval.py
"""

import copy
import hashlib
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
import carry_fix_eval as F  # noqa: E402
import memory_carry_eval as E  # noqa: E402
import memory_trust_eval as MT  # noqa: E402
import p_wave_eval as PE  # noqa: E402
import test_beat_check_eval as TB  # noqa: E402
import test_beat_check_more as TM  # noqa: E402
import test_detector_compare as TD  # noqa: E402
import test_memory_trust_eval as TT  # noqa: E402

from munji_ai import config as C  # noqa: E402
from munji_ai.rules import qrs_detect as Q  # noqa: E402

FS = C.TARGET_FS
CHECK = BC.CHECK
CANDIDATES = [v for v, _, _ in F.STEPS]
ok = True


def check(name, cond, detail=""):
    global ok
    ok = ok and bool(cond)
    print(f"  {'PASS' if cond else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))


def runs_of(x, idx) -> dict:
    """Every version on one record, on the model path, with a stand-in beat model that sees no beat."""
    xm = PE.on_path(x)
    skip = np.zeros(len(xm), bool)
    bm, covered, _ = BC.beat_model_beats(xm, None, None, TB.Sees(thr=1e9))
    tpl, _, pw = F.learnt(xm)
    out = {}
    for v in F.VERSIONS:
        F.set_version(v)
        out[v] = F.version_run(xm, idx, skip, None, bm, covered, pw, tpl)
    F.restore()
    return out


def main() -> int:
    print("Every version on one record\n")
    check("the versions: the app today, the QRS shape alone, with the memory, and both fixes with it; the switches "
          "as the app has them", F.VERSIONS == ("now_p", "now_a", "carry_a", "carry_ab") and F.FLAGS["now_p"]
          == (False, False, False) and F.DEFAULTS == (True, False, False, False)
          and (Q.P_WAVE_CHECK, Q.MEMORY_CARRY, Q.SHAPE_CHECK, Q.GAP_ANCHOR) == F.DEFAULTS)
    x, idx = TT.record()
    runs = runs_of(x, idx)
    eng = {v: [(round(t), f) for t, f, _ in runs[v]["eng"][BC.OURS]] for v in F.VERSIONS}
    ref = [(round(t), f) for t, f, _ in runs["now_p"]["ref"]]
    same = all(runs[v]["ref"] == runs["now_p"]["ref"] for v in F.VERSIONS)
    check("0.3 mV beats, a 2 mV artifact at 100 s, a real 8 s pause at 200 s: the same labelled alerts in every "
          "version, and every version catches the pause", same and ref
          and all(set(ref) <= set(eng[v]) for v in F.VERSIONS), f"labelled {ref}")
    check("... the artifact first in a window locks the app's memory today (a false absence); the QRS shape keeps it "
          "out, with the memory handed on or not", len(eng["now_p"]) > len(ref)
          and all(eng[v] == ref for v in CANDIDATES), f"{eng}")
    check("... and the switches put back after", (Q.P_WAVE_CHECK, Q.MEMORY_CARRY, Q.SHAPE_CHECK, Q.GAP_ANCHOR)
          == F.DEFAULTS)
    xb, tb = PE.heart_block(0.6, sec=300.0, path=False)
    runs = runs_of(xb, np.sort(np.round(tb * FS).astype(np.int64)))
    brady = [t for t, f, _ in runs["now_p"]["ref"] if f == "brady"]
    when = {v: [t for t, f, _ in runs[v]["eng"][BC.OURS] if f == "brady"] for v in F.VERSIONS}
    check("a heart block after sinus rhythm, P waves of 0.6 mV: every version sends the bradycardia at the labelled "
          "moments", brady and all(when[v] == brady for v in F.VERSIONS), f"{when}")

    print("\nThe new patients\n")
    cands = BM.candidates()
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        extra, raw = tmp / "extra", tmp / "raw"
        fetched = []

        def stub(p, ex):
            fetched.append(p)
            return "PhysioNet has no .atr" if p == cands[10] else ""

        (extra / "icentia11k").mkdir(parents=True)
        for name, take in ((BM.SELECTION_FILE, (0, 2)), (MT.SELECTION_FILE, (2, 4)), (E.SELECTION_FILE, (4, 6))):
            (extra / "icentia11k" / name).write_text(json.dumps({"accepted": cands[take[0]:take[1]], "skipped": {}}))
        try:
            F.select_new(extra, 2, raw, set(), log=lambda m: None, fetcher=stub)
            refused = False
        except FileNotFoundError:
            refused = True
        check("without p_wave_eval.py's selection: refused (no knowing which patients are new)",
              refused and not fetched)
        (extra / "icentia11k" / PE.SELECTION_FILE).write_text(json.dumps({"accepted": cands[6:9], "skipped": {
            cands[9]: "in a beat cache"}}))
        sel = F.select_new(extra, 2, raw, set(), log=lambda m: None, fetcher=stub)
        check("the next in beat_check_more.py's order after all four took or skipped, skipped as they skip",
              sel["accepted"] == [cands[11], cands[12]] and sel["left_out"] == 10
              and sel["skipped"].get(cands[10]) == "PhysioNet has no .atr", f"{sel}")
        n = len(fetched)
        again = F.select_new(extra, 2, raw, set(), log=lambda m: None, fetcher=stub)
        check("kept in its own file: a second run takes the same ones and fetches nothing",
              again["accepted"] == sel["accepted"] and len(fetched) == n
              and (extra / "icentia11k" / F.SELECTION_FILE).exists())

    order = F.pool()
    n_val = len(cands)
    train = order[n_val:]
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        extra, raw = tmp / "extra", tmp / "raw"
        (extra / "icentia11k").mkdir(parents=True)
        for name, take in ((BM.SELECTION_FILE, (0, 300)), (MT.SELECTION_FILE, (300, 600)),
                           (E.SELECTION_FILE, (600, 900)), (PE.SELECTION_FILE, (900, n_val - 1))):
            (extra / "icentia11k" / name).write_text(json.dumps({"accepted": cands[take[0]:take[1]], "skipped": {}}))
        sel = F.select_new(extra, 3, raw, set(), log=lambda m: None, fetcher=lambda p, ex: "")
        saved = json.loads((extra / "icentia11k" / F.SELECTION_FILE).read_text())
        keys = [hashlib.sha256(f"{BM.ORDER_SEED}:{p}".encode()).hexdigest() for p in train]
        check("the val patients run out (amended 6 Dec): the last val one, then the train-split patients numbered "
              "p02000 and up, in the same hash order; never a test-split one; each patient's split saved",
              order[:n_val] == cands and train and keys == sorted(keys)
              and {F.split_of(p) for p in train} == {"train"}
              and all(F.split_of(p) != "test" and int(p[1:]) >= BM.FIRST_NEW for p in order)
              and sel["accepted"] == [cands[-1], train[0], train[1]] and sel["split"] == {"val": 1, "train": 2}
              and saved["split"] == {p: F.split_of(p) for p in sel["accepted"]},
              f"{sel['accepted']} {sel['split']}")

    print("\nA record, CinC 2015 and the synthetic cases, every version\n")
    keep_seg = BC.segmenter
    BC.segmenter = lambda ckpt: TB.Sees(thr=1e9)
    try:
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            TM.write(tmp / "extra" / "icentia11k" / Path(BM.rel(cands[11])).parent, f"{cands[11]}_s00", *TT.record())
            tag, name, r, note = F.record_job(("icentia_new", "icentia11k", f"{cands[11]}_s00", tmp / "extra", None,
                                               "x.pt"))
            check("the record: a template learnt, no P wave; the pause real by real_check and caught on its gap by "
                  "every version; fewer false alerts with each fix than today", r is not None and r["template"]
                  and not r["p_wave"]["found"] and r["same_ref"]
                  and any(a["family"] == "absence" and a["real_new"] for a in r["labelled"])
                  and all(r[v][CHECK]["caught_real"].get("absence", 0) >= 1 for v in F.VERSIONS)
                  and all(sum(r[v][CHECK]["false"].values()) < sum(r["now_p"][CHECK]["false"].values())
                          for v in CANDIDATES), note or json.dumps({v: r[v][CHECK]["false"] for v in F.VERSIONS}))
            cdir = tmp / "cinc"
            cdir.mkdir()
            TD.write_cinc(cdir, "a100l", "Asystole", True, stop_at=288.0)
            tag, name, c, note = F.cinc_job((str(cdir / "a100l.hea"), None, "x.pt"))
            check("CinC 2015: a true asystole raised by every version, judged on the same windows", c is not None
                  and "template" in c and all(c[v]["raised"][CHECK] for v in F.VERSIONS)
                  and len({c[v]["windows"] for v in F.VERSIONS}) == 1 and c["now_p"]["windows"] > 0, note or str(c))
        syn = F.synthetic(TB.Sees(thr=1e9))
        check("synthetic: every right answer kept, every heart block read at the ventricles' rate with a bradycardia "
              "alert, by every candidate; one known limit apart; a template for most streams",
              all(not PE.lost_synthetic(syn, "now_p", v) and not PE.h_lines(syn, "now_p", v)[1] for v in CANDIDATES)
              and len(PE.known_limit(syn)) == 1 and sum(syn["template"].values()) > len(syn["template"]) // 2,
              "; ".join(x for v in CANDIDATES for x in PE.lost_synthetic(syn, "now_p", v) + PE.h_lines(
                  syn, "now_p", v)[1]))
        lost = copy.deepcopy(syn)
        n0 = next(n for n, b in syn["block"].items() if b["judged"])
        lost["streams"]["carry_ab"][n0]["alerts"] = []
        lost["streams"]["carry_ab"][n0]["block_brady"] = []
        check("... a heart block's alerts lost by one: named by C and by H",
              PE.lost_synthetic(lost, "now_p", "carry_ab") and PE.h_lines(lost, "now_p", "carry_ab")[1] == [n0])
        check("the switches put back after every job", (Q.P_WAVE_CHECK, Q.MEMORY_CARRY, Q.SHAPE_CHECK, Q.GAP_ANCHOR)
              == F.DEFAULTS)
    finally:
        BC.segmenter = keep_seg

    print("\nThe verdict\n")
    seen = copy.deepcopy(r)
    per = {"icentia_new/a": r, "icentia_new/b": copy.deepcopy(r), "edb/e": copy.deepcopy(r),
           "fantasia/f": copy.deepcopy(r), "cinc/a100l": c, "cinc/b187l": copy.deepcopy(c), "icentia_seen/p02161": seen}
    lines, passed, chosen = F.verdict(per, syn, True)
    check("every fix loses nothing and cuts false alerts: all three PASS; a tie goes to the first (now_a, the fewest "
          "changes); b187l, the record looked at and the templates reported", passed == dict.fromkeys(CANDIDATES, True)
          and chosen == "now_a" and any("b187l" in ln and "carry_ab" in ln for ln in lines)
          and any("looked at already" in ln for ln in lines) and any("QRS template" in ln for ln in lines),
          "\n" + "\n".join(lines))
    fewer = copy.deepcopy(per)
    fewer["icentia_new/a"]["now_a"][CHECK]["false"] = {"brady": 1}
    check("the fewest false alerts on the new patients goes on", F.verdict(fewer, syn, True)[2] == "carry_a")
    bad = copy.deepcopy(per)
    bad["edb/e"]["carry_ab"][CHECK]["caught_real"]["absence"] = 0
    lines, passed, chosen = F.verdict(bad, syn, True)
    check("a real alert lost by one: it FAILS, named with its QRS size; the others still pass", passed["carry_ab"]
          is False and passed["now_a"] and passed["carry_a"] and chosen == "now_a"
          and any("REAL ALERTS LOST: e (absence, QRS" in ln for ln in lines))
    bad = copy.deepcopy(per)
    bad["cinc/b187l"]["carry_a"]["raised"][CHECK] = False
    check("b187l's true alarm lost by one: it FAILS (bar B)", F.verdict(bad, syn, True)[1]["carry_a"] is False)
    bad = copy.deepcopy(per)
    for k in ("icentia_new/a", "icentia_new/b"):
        for v in CANDIDATES:
            bad[k][v][CHECK]["false"] = dict(bad[k]["now_p"][CHECK]["false"])
    lines, passed, chosen = F.verdict(bad, syn, True)
    check("no cut on the new patients: all FAIL, nothing goes on", passed == dict.fromkeys(CANDIDATES, False)
          and chosen is None and lines[-1] == "-> none passes: everything stays as it is")
    bad = copy.deepcopy(per)
    bad["fantasia/f"]["now_a"]["hr_ok"] = int(0.9 * bad["fantasia/f"]["now_p"]["hr_ok"])
    check("the rate within EC13 lower by more than 0.5 points: that one FAILS", F.verdict(bad, syn, True)[1]["now_a"]
          is False)
    check("a heart block's alerts lost in the synthetic streams: that one FAILS", F.verdict(per, lost, True)[1]
          == {"now_a": True, "carry_a": True, "carry_ab": False})
    check("a quick look is not judged", F.verdict(per, syn, False)[1:] == (dict.fromkeys(CANDIDATES), None))
    check("no Fantasia: not judged", F.verdict({k: v for k, v in per.items() if not k.startswith("fantasia")},
                                               syn, True)[1:] == (dict.fromkeys(CANDIDATES), None))

    print("\nThe script\n")
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        before = {d: TB.snapshot(d) for d in ("checkpoints/carry_fix", "data/beat_check_extra")}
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
        for name, take in ((BM.SELECTION_FILE, (0, 2)), (MT.SELECTION_FILE, (2, 3)), (E.SELECTION_FILE, (3, 4)),
                           (PE.SELECTION_FILE, (4, 5))):
            (extra / "icentia11k" / name).write_text(json.dumps({"accepted": cands[take[0]:take[1]], "skipped": {}}))
        TM.write(extra / "icentia11k" / Path(BM.rel("p02161")).parent, "p02161_s00", x, idx)

        def stub(p, ex):
            TM.write(Path(ex) / "icentia11k" / Path(BM.rel(p)).parent, f"{p}_s00", x, idx)
            return ""

        keep = BM.fetch, F.N_ICENTIA, BC.RG.gate_blocks, BC.segmenter, F.synthetic
        BM.fetch, F.N_ICENTIA, F.synthetic = stub, 2, (lambda model: syn)
        args = ["--raw", str(raw), "--extra", str(extra), "--cinc", str(cdir), "--gate-ckpt", str(gate),
                "--beat-ckpt", str(beat), "--cache-dir", str(tmp), "--workers", "1", "--out", str(out)]
        try:
            check("download only: the 2 new patients fetched, then stops", F.main(args + ["--download-only"]) == 0
                  and json.loads((extra / "icentia11k" / F.SELECTION_FILE).read_text())["accepted"]
                  == [cands[5], cands[6]])
            check("no quality gate: refused", F.main(args) == 1)
            gate.write_text("{}")
            beat.write_text("{}")
            BC.RG.gate_blocks = lambda ckpt, sig: None
            BC.segmenter = lambda ckpt: TB.Sees(thr=1e9)
            rc = F.main(args)
        finally:
            BM.fetch, F.N_ICENTIA, BC.RG.gate_blocks, BC.segmenter, F.synthetic = keep
        res = json.loads((out / F.OUT_FILE).read_text()) if (out / F.OUT_FILE).exists() else {}
        check("a judged run on fake data: every record and the one looked at, every fix PASSES where it helps and "
              "loses nothing, one goes on, written only to --out", rc == 0 and len(res.get("records", {})) == 6
              and res.get("judged") is True and res.get("passed") == dict.fromkeys(CANDIDATES, True)
              and res.get("chosen") == "now_a" and res.get("seen") == ["p02161"]
              and all(TB.snapshot(d) == v for d, v in before.items()),
              f"rc {rc}, notes {res.get('notes')}\n" + "\n".join(res.get("lines", [])))

    print("\n" + ("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
