"""The last evaluation of the memory that goes on (experiments/carry_final_eval.py), on built records, a fake PhysioNet
and a stand-in beat model: the patients already used, a built pause measured clean or not and its picture, a record's
job with six pauses, bar I on the new patients' clean built pauses, the verdict, the pictures and the script.

    python tests/test_carry_final_eval.py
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
import carry_final_eval as M  # noqa: E402
import carry_fix_eval as CF  # noqa: E402
import carry_recheck_eval as G  # noqa: E402
import pause_leftovers as PL  # noqa: E402
import template_guard_eval as TG  # noqa: E402
import test_beat_check_eval as TB  # noqa: E402
import test_beat_check_more as TM  # noqa: E402
import test_carry_recheck_eval as TC  # noqa: E402
import test_detector_compare as TD  # noqa: E402
import test_pause_miss_why as TW  # noqa: E402
import test_real_check_eval as TR  # noqa: E402
import test_template_guard_eval as TGT  # noqa: E402

from munji_ai import config as C  # noqa: E402
from munji_ai.data import template_pairs as TPS  # noqa: E402
from munji_ai.rules import qrs_detect as Q  # noqa: E402

FS = C.TARGET_FS
WIN = int(C.RULES_WINDOW_SEC * FS)
CHECK = BC.CHECK
CANDIDATES = [v for v, _, _ in G.STEPS]
EARLIER = TC.EARLIER + (G.SELECTION_FILE,)                 # the eight earlier runs' selection files
ADDED = ("clean", "left_max_mv", "left_max_share", "n_taken", "noise_mv")
ok = True


def check(name, cond, detail=""):
    global ok
    ok = ok and bool(cond)
    print(f"  {'PASS' if cond else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))


def unchanged() -> bool:
    """carry_recheck_eval and template_guard_eval as imported."""
    return (G.PAUSES_PER_RECORD == 4 and G.pause_case is M.KEEP_CASE and TG.SELECTION_FILE == "selection_template_guard"
            ".json" and TG.AFTER == CF.AFTER + (CF.SELECTION_FILE,) and TGT.switches() == TG.DEFAULTS)


def clean_row(kind_now, kind_a, kind_g, clean=True, t=100.0) -> dict:
    """A built pause's row as pause_case gives it (test_carry_recheck_eval.pause_row), clean or not."""
    return dict(TC.pause_row(kind_now, kind_a, kind_g, t=t), clean=clean, left_max_mv=0.05 if clean else 0.4,
                left_max_share=0.05 if clean else 0.4, n_taken=8, noise_mv=0.03)


def rec(rows: list, group="under") -> dict:
    return {"group": group, "pauses": rows}


def made_case(strip=None):
    """A stand-in for carry_recheck_eval.pause_case: a built row (now_p asystole, carry_g none) and the picture."""
    def case(name, *a):
        st = None if strip is None else G.strip(np.zeros(WIN), 0, [], (100, 2100), {}, "rec at 0 s: built", 0)
        return clean_row("asystole", "asystole", None), st
    return case


def main() -> int:
    print("The patients already used, and what is changed\n")
    check("after the eight earlier runs (carry_recheck_eval.py's seven and itself), its own selection file; six "
          "pauses a record; clean under the EC13 floor, 0.15 mV; bar I judged from 100 clean ones now_p alerts on; "
          "carry_recheck_eval as it was",
          M.AFTER == G.AFTER + (G.SELECTION_FILE,) and M.AFTER == EARLIER and len(set(M.AFTER)) == 8
          and M.SELECTION_FILE not in M.AFTER and M.PAUSES_PER_RECORD == 6 and M.CLEAN_MV == C.QRS_MIN_AMP_MV == 0.15
          and M.MIN_ALERTED == 100 and M.JUDGED_TAG == "icentia_new" and unchanged())

    print("\nThe new patients\n")
    order = CF.pool()
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        extra, raw = tmp / "extra", tmp / "raw"
        (extra / "icentia11k").mkdir(parents=True)
        for k, name in enumerate(EARLIER[:7]):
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
        check("without carry_recheck_eval.py's selection: refused (no knowing which patients are new)",
              refused and not fetched and unchanged())
        mine = {"accepted": order[7:8], "skipped": {order[8]: "PhysioNet has no .atr"}}
        (extra / "icentia11k" / G.SELECTION_FILE).write_text(json.dumps(mine))
        sel = M.select_new(extra, 2, raw, set(), log=lambda m: None, fetcher=stub)
        saved = json.loads((extra / "icentia11k" / M.SELECTION_FILE).read_text())
        check("the next in carry_fix_eval.pool()'s order after all eight took or skipped, kept in its own file; the "
              "earlier selection files as they were",
              sel["accepted"] == order[9:11] and sel["left_out"] == 9 and saved["accepted"] == order[9:11]
              and saved["after"] == list(M.AFTER)
              and json.loads((extra / "icentia11k" / G.SELECTION_FILE).read_text()) == mine and unchanged(),
              f"{sel}")

    print("\nA built pause, measured\n")
    sig, beats, _ = TR.record(minutes=12, qrs=1.0, p_mv=0.15, rr=0.85)
    skip = np.zeros(len(sig), bool)
    valid = np.ones(len(sig), bool)
    tpl, wide, pw = CF.learnt(sig)
    size = TPS.patient_qrs_mv(wide, FS)
    model = TB.Sees(thr=1e9)
    c0 = G.pause_windows(beats, skip, len(sig))[1][0]
    case = ("rec", sig, beats, skip, valid, c0, "asystole", 8.0, size, pw, tpl, None, model)
    keep_run = G.version_run

    def drops_guarded(*a, **k):
        r = keep_run(*a, **k)
        if Q.TEMPLATE_GUARD:
            r["eng"][CHECK] = [e for e in r["eng"][CHECK] if e[1] != "absence"]
        return r

    G.version_run = drops_guarded
    try:
        row, st = M.pause_case(*case)
        row0, st0 = G.pause_case(*case)
    finally:
        G.version_run = keep_run
    gone = beats[(beats > row["gap"][0]) & (beats < row["gap"][1])]
    check("1 mV beats alike, an 8 s asystole built: clean, the largest leftover under 0.15 mV, every beat taken out "
          "measured; the rest of the row as carry_recheck_eval.pause_case gives it",
          row["built"] and row["clean"] is True and row["left_max_mv"] < M.CLEAN_MV and row["n_taken"] == len(gone) >= 8
          and 0 <= row["left_max_share"] < 0.15 and row["noise_mv"] is not None
          and {k: v for k, v in row.items() if k not in ADDED} == row0,
          f"largest leftover {row['left_max_mv']:.3f} mV ({100 * row['left_max_share']:.0f}% of its beat), "
          f"{row['n_taken']} taken out")
    check("carry_g sending nothing on it: its picture first in order, the title saying clean with the largest leftover",
          row["versions"]["carry_g"]["kind"] is None and row["versions"]["now_p"]["kind"] == "asystole"
          and st is not None and st["rank"] == 0 and st0 is not None
          and st["title"] == st0["title"] + f"\nclean: the largest leftover {row['left_max_mv']:.2f} mV",
          st["title"] if st else "no picture")

    def taller(y, gap):
        for b in beats[(beats > gap[0]) & (beats < gap[1])]:
            y = TW.spike(y, int(b), mv=0.5)
        return y

    G.build_pause = TW.with_added(taller)
    try:
        dirty, _ = M.pause_case(*case)
    finally:
        G.build_pause = TW.KEEP_BUILD
    check("the build leaving a 0.5 mV wave at each R taken out: not clean, the largest leftover about 0.5 mV",
          dirty["built"] and dirty["clean"] is False and 0.4 < dirty["left_max_mv"] < 0.6,
          f"{dirty['left_max_mv']:.3f} mV")

    keep_case, keep_left = M.KEEP_CASE, PL.pause_left
    M.KEEP_CASE = made_case(strip=True)
    try:
        PL.pause_left = lambda key, p, s, b: {"built_again": True, "clean": False, "left_max_mv": 0.31,
                                              "left_max_share": 0.3, "n_taken": 6, "noise_mv": 0.04}
        r2, st2 = M.pause_case(*case)
        PL.pause_left = lambda key, p, s, b: {"built_again": False, "why": "built differently"}
        try:
            M.pause_case(*case)
            raised = ""
        except RuntimeError as err:
            raised = str(err)
        M.KEEP_CASE = lambda *a: ({"centre": 1, "kind": "asystole", "gap_sec": 8.0, "built": False,
                                   "why_not": "no median beat"}, None)
        r3, st3 = M.pause_case(*case)
    finally:
        M.KEEP_CASE, PL.pause_left = keep_case, keep_left
    check("a picture of a pause not clean: last in order (after REAL and UNSURE lost), the title saying NOT CLEAN",
          st2["rank"] == M.NOT_CLEAN_RANK == 3 and st2["title"].endswith("\nNOT CLEAN: the largest leftover 0.31 mV")
          and r2["clean"] is False, st2["title"])
    check("built otherwise when measured: raises, said why (a record's job counts it under bar A); not built: left as "
          "it is", raised == "leftovers not measured: built differently"
          and r3 == {"centre": 1, "kind": "asystole", "gap_sec": 8.0, "built": False, "why_not": "no median beat"}
          and st3 is None, raised)

    print("\nA record's job\n")
    keep_seg = BC.segmenter
    BC.segmenter = lambda ckpt: TB.Sees(thr=1e9)
    calls = []

    def last_fails(key, p, s, b):
        calls.append(p["centre"])
        out = keep_left(key, p, s, b)
        return out if len(calls) < 6 else {"built_again": False, "why": "built differently"}

    PL.pause_left = last_fails
    try:
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            pid = BM.candidates()[20]
            xr, ir = TC.long_record()
            TM.write(tmp / "extra" / "icentia11k" / Path(BM.rel(pid)).parent, f"{pid}_s00", xr, ir)
            job = ("icentia_new", "icentia11k", f"{pid}_s00", tmp / "extra", None, "x.pt", 0, True)
            tag, name, r, note = M.record_job(job)
    finally:
        BC.segmenter, PL.pause_left = keep_seg, keep_left
    check("run", r is not None, note)
    ps = r["pauses"]
    built = [p for p in ps if p["built"]]
    check("a 12 min record: six pauses, CASES in turn; each built one measured (clean, 0.3 mV beats alike); the "
          "measure that did not run an error row, counted by bar A; carry_recheck_eval as it was after",
          len(ps) == 6 and [(p["kind"], p["gap_sec"]) for p in ps] == [G.CASES[k % 4] for k in range(6)]
          and len(built) == 5 and all(p["clean"] and p["left_max_mv"] < M.CLEAN_MV for p in built)
          and ps[5]["why_not"] == "error: RuntimeError: leftovers not measured: built differently"
          and sum(p.get("why_not", "").startswith("error") for p in ps) == 1 and unchanged(),
          "; ".join(f"{p['kind']} {p['gap_sec']}: "
                    + (f"clean {p['clean']}, {p['left_max_mv']:.3f} mV" if p["built"] else p["why_not"]) for p in ps))

    print("\nBar I, on the new patients' clean built pauses\n")
    per = {"icentia_new/a": rec([clean_row("asystole", "asystole", "asystole") for _ in range(60)]),
           "icentia_new/b": rec([clean_row("pause", "pause", "pause") for _ in range(60)], group="over"),
           "edb/e": rec([clean_row("asystole", "asystole", "asystole") for _ in range(30)]),
           "fantasia/f": rec([clean_row("pause", "pause", "pause", clean=False) for _ in range(30)])}
    lines, passed, judged = M.pause_bar(per, "carry_g")
    check("120 clean ones of the new patients now_p alerts on, carry_g on every one as strong: ok, judged",
          passed and judged and lines[0].startswith("I. built true pauses, clean (every leftover under 0.15 mV), of "
                                                    "the new patients: 120 of the 120 built in 2 records; now_p alerts "
                                                    "on 120 (60 as asystole)") and lines[0].endswith("ok"), lines[0])
    bad = copy.deepcopy(per)
    bad["icentia_new/a"]["pauses"][3] = clean_row("asystole", "asystole", "pause")
    lines, passed, judged = M.pause_bar(bad, "carry_g")
    check("a pause where now_p sends an asystole, on a clean one of the new patients: FAIL, named",
          not passed and judged and "MISSED OR WEAKER (1): a at 0 s (asystole 8.0 s: asystole -> pause)" in lines[0]
          and M.pause_bar(bad, "carry_a")[1], lines[0])
    bad = copy.deepcopy(per)
    bad["icentia_new/a"]["pauses"] += [clean_row("asystole", "asystole", None, clean=False)]
    bad["edb/e"]["pauses"][0] = clean_row("asystole", "asystole", "pause")
    bad["fantasia/f"]["pauses"][0] = clean_row("pause", "pause", None, clean=False)
    lines, passed, judged = M.pause_bar(bad, "carry_g")
    check("the same on a pause not clean, or on a clean one of EDB: reported, not judged",
          passed and judged and lines[0].startswith("I. built true pauses, clean (every leftover under 0.15 mV), of "
                                                    "the new patients: 120 of the 121 built")
          and "carry_g misses or sends less than now_p on 2 of the 31 pauses not clean now_p alerts on, and on 1 of "
              "the 30 clean ones of EDB and Fantasia" in lines[1], lines[1])
    bad = copy.deepcopy(per)
    bad["icentia_new/b"]["pauses"] = [clean_row(None, "pause", None) for _ in range(60)]
    lines, passed, judged = M.pause_bar(bad, "carry_a")
    check("now_p alerting on 60 clean ones only: not judged (fewer than 100), so not passed; carry_a's alerts on the "
          "clean ones now_p sends none on reported", not passed and not judged
          and "not judged (now_p alerts on fewer than 100)" in lines[0]
          and "it alerts on 60 clean pauses of the new patients now_p does not" in lines[1], lines[1])
    t = M.clean_tally(bad)
    check("the tally: clean and not by source, now_p's alerts on each; by patch-on group; the largest leftover's "
          "median",
          t["icentia_new"] == {"clean": {"built": 120, "alerted": 60}, "not clean": {"built": 0, "alerted": 0}}
          and t["fantasia"]["not clean"] == {"built": 30, "alerted": 30}
          and t["by_group"] == {"under": {"clean": 90, "not clean": 30}, "over": {"clean": 60, "not clean": 0},
                                "none": {"clean": 0, "not clean": 0}} and t["left_max_median_mv"] == 0.05, f"{t}")

    print("\nThe verdict\n")
    syn = TG.synthetic(TB.Sees(thr=1e9))
    big = copy.deepcopy(r)
    big["strips"] = []
    big["pauses"] = [clean_row("asystole", "asystole", "asystole") for _ in range(60)]
    with tempfile.TemporaryDirectory() as tmp:
        cdir = Path(tmp)
        TD.write_cinc(cdir, "a100l", "Asystole", True, stop_at=288.0)
        BC.segmenter = lambda ckpt: TB.Sees(thr=1e9)
        try:
            cinc = G.cinc_job((str(cdir / "a100l.hea"), None, "x.pt"))[2]
        finally:
            BC.segmenter = keep_seg
    per = {"icentia_new/a": big, "icentia_new/b": copy.deepcopy(big), "edb/e": copy.deepcopy(big),
           "fantasia/f": copy.deepcopy(big), "cinc/a100l": cinc, "cinc/b187l": copy.deepcopy(cinc)}
    lines, passed, chosen = M.verdict(per, syn, True)
    check("both lose nothing, cut false alerts and alert on every clean pause now_p alerts on: both PASS; the tie goes "
          "to carry_a; the clean pauses reported",
          passed == dict.fromkeys(CANDIDATES, True) and chosen == "carry_a"
          and any(ln.startswith("  I. built true pauses, clean") for ln in lines)
          and any(ln.startswith("(reported) built pauses clean") for ln in lines)
          and "  Icentia11k, new patients: clean 120 (now_p alerts on 120), not clean 0 (on 0)" in lines
          and lines[-1].startswith("-> carry_a goes on once agreed"), "\n".join(lines))
    bad = copy.deepcopy(per)
    for k in ("icentia_new/a", "icentia_new/b"):
        bad[k]["now_p"][CHECK]["false"] = {"absence": 3}
        bad[k]["carry_a"][CHECK]["false"] = {"absence": 1}
        bad[k]["carry_g"][CHECK]["false"] = {}
    lines, passed, chosen = M.verdict(bad, syn, True)
    check("both pass, carry_g with fewer false alerts on the new patients: carry_g goes on",
          passed == dict.fromkeys(CANDIDATES, True) and chosen == "carry_g"
          and lines[-1].startswith("-> carry_g goes on once agreed"), lines[-1])
    bad = copy.deepcopy(per)
    bad["icentia_new/a"]["pauses"][0] = clean_row("asystole", None, "asystole")
    bad["edb/e"]["pauses"][0] = clean_row("asystole", "asystole", None)
    bad["fantasia/f"]["pauses"][0] = clean_row("pause", "pause", None, clean=False)
    lines, passed, chosen = M.verdict(bad, syn, True)
    check("carry_a missing a clean pause of the new patients: it FAILS (bar I); carry_g missing one of EDB and one not "
          "clean: it passes and goes on", passed == {"carry_a": False, "carry_g": True} and chosen == "carry_g")
    bad = copy.deepcopy(per)
    for k in ("icentia_new/a", "icentia_new/b"):
        for v in CANDIDATES:
            bad[k][v][CHECK]["false"] = dict(bad[k]["now_p"][CHECK]["false"])
    lines, passed, chosen = M.verdict(bad, syn, True)
    check("no cut on the new patients: both FAIL, nothing goes on, recorded as tried and not taken",
          passed == dict.fromkeys(CANDIDATES, False) and chosen is None
          and lines[-1] == "-> none passes: everything stays as it is; the memory that goes on is recorded as tried "
                           "and not taken")
    bad = copy.deepcopy(per)
    bad["icentia_new/a"]["pauses"][0] = {"centre": 1, "kind": "asystole", "gap_sec": 8.0, "built": False,
                                         "why_not": "error: RuntimeError: leftovers not measured: built differently"}
    check("a built pause whose leftovers were not measured: bar A fails, both FAIL",
          M.verdict(bad, syn, True)[1] == dict.fromkeys(CANDIDATES, False))
    bad = copy.deepcopy(per)
    for k in ("icentia_new/a", "icentia_new/b"):
        for p in bad[k]["pauses"]:
            p["clean"] = False
    lines, passed, chosen = M.verdict(bad, syn, True)
    check("no clean pause on the new patients: not judged", passed == dict.fromkeys(CANDIDATES) and chosen is None
          and any("now_p alerts on fewer than 100 clean built pauses of the new patients" in ln for ln in lines))
    check("a quick look is not judged", M.verdict(per, syn, False)[1:] == (dict.fromkeys(CANDIDATES), None))

    print("\nThe pictures\n")
    st_clean = G.strip(np.sin(np.arange(WIN) / 20.0), 0, [100, 300], (400, 2400), {}, "rec at 0 s: built asystole "
                       "of 8.0 s (judge_local real); alert now_p asystole, carry_a asystole, carry_g none\nclean: the "
                       "largest leftover 0.07 mV", 0)
    mixed = {"a": {"strips": [dict(rank=3), dict(rank=1)]}, "b": {"strips": [dict(rank=0), dict(rank=2)]}}
    order_ = [s["rank"] for s in G.ordered_strips(mixed)]
    with tempfile.TemporaryDirectory() as tmp:
        files = G.draw([st_clean, dict(st_clean, rank=3)], Path(tmp) / "pics")
        check("drawn, the two-line titles too", len(files) == 1 and Path(files[0]).stat().st_size > 10000)
    check("in order: clean pauses missed, REAL lost, UNSURE lost, pauses not clean missed", order_ == [0, 1, 2, 3])

    print("\nThe script\n")
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        before = {d: TB.snapshot(d) for d in ("checkpoints/carry_final", "checkpoints/carry_recheck",
                                              "data/beat_check_extra")}
        raw, extra, out, cdir = tmp / "raw", tmp / "extra", tmp / "out", tmp / "cinc"
        gate, beat = tmp / "gate.pt", tmp / "beat.pt"
        cdir.mkdir()
        x, idx = TC.long_record(seed=3)
        for nme in TM.names_not_test("edb", [f"e0{k:03d}" for k in range(103, 200)], 1):
            TM.write(raw / "edb", nme, x, idx, sig_name=("V5",))
        for nme in TM.names_not_test("fantasia", [f"f{g}{a}{k:02d}" for g in (1, 2) for a in "oy"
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

        keep = BM.fetch, M.N_ICENTIA, BC.RG.gate_blocks, BC.segmenter, TG.synthetic, M.MIN_ALERTED
        BM.fetch, M.N_ICENTIA, TG.synthetic, M.MIN_ALERTED = fetch, 2, (lambda model: syn), 8
        args = ["--raw", str(raw), "--extra", str(extra), "--cinc", str(cdir), "--gate-ckpt", str(gate),
                "--beat-ckpt", str(beat), "--cache-dir", str(tmp), "--workers", "1", "--out", str(out)]
        try:
            check("download only: the 2 new patients after the eight runs' fetched, then stops",
                  M.main(args + ["--download-only"]) == 0
                  and json.loads((extra / "icentia11k" / M.SELECTION_FILE).read_text())["accepted"]
                  == [order[8], order[9]])
            check("no quality gate: refused", M.main(args) == 1)
            gate.write_text("{}")
            beat.write_text("{}")
            BC.RG.gate_blocks = lambda ckpt, sig: None
            BC.segmenter = lambda ckpt: TB.Sees(thr=1e9)
            rc = M.main(args)
        finally:
            BM.fetch, M.N_ICENTIA, BC.RG.gate_blocks, BC.segmenter, TG.synthetic, M.MIN_ALERTED = keep
        res = json.loads((out / M.OUT_FILE).read_text()) if (out / M.OUT_FILE).exists() else {}
        ps = [p for r_ in res.get("records", {}).values() for p in r_.get("pauses", []) if p["built"]]
        cl = res.get("clean", {}).get("icentia_new", {}).get("clean", {})
        check("a judged run on fake data, every record 0.3 mV with an artifact: six pauses built in each, every one "
              "measured; both PASS, carry_a goes on (the tie); the one looked at reported; written only to --out; "
              "carry_recheck_eval as it was",
              rc == 0 and len(res.get("records", {})) == 6 and res.get("judged") is True
              and res.get("passed") == dict.fromkeys(CANDIDATES, True) and res.get("chosen") == "carry_a"
              and res.get("seen") == list(G.SEEN[:1]) and len(ps) == 24 and all(set(ADDED) <= set(p) for p in ps)
              and cl.get("built", 0) >= 8 and res["pauses"]["records"] == 4 and res.get("pictures") == []
              and unchanged() and all(TB.snapshot(d) == v for d, v in before.items()),
              f"rc {rc}, notes {res.get('notes')}, built {len(ps)}, clean {cl}\n" + "\n".join(res.get("lines", [])))

    print("\n" + ("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
