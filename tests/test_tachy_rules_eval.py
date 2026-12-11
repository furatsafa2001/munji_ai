"""The tachycardia alert's evaluation (experiments/tachy_rules_eval.py), on built records, a fake PhysioNet and a
stand-in beat model: the patients already used, the records and their split, a record's job (a true fast run, and
unlabelled spikes the engine reads as one), the Wilson bound, bars T and F, and the script.

    python tests/test_tachy_rules_eval.py
"""

import copy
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
import rate_vote_eval as V  # noqa: E402
import tachy_rules_eval as TR  # noqa: E402
import template_guard_eval as TG  # noqa: E402
import test_beat_check_eval as TB  # noqa: E402
import test_beat_check_more as TM  # noqa: E402
import test_carry_recheck_eval as TC  # noqa: E402
import test_rate_alert_why as T  # noqa: E402
import test_rate_vote_eval as TV  # noqa: E402

from munji_ai import config as C  # noqa: E402

FS = C.TARGET_FS
CHECK, OURS = BC.CHECK, BC.OURS
EARLIER = TV.EARLIER + (V.SELECTION_FILE,)                  # the eleven earlier runs' selection files
ok = True


def check(name, cond, detail=""):
    global ok
    ok = ok and bool(cond)
    print(f"  {'PASS' if cond else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))


def unchanged() -> bool:
    """rate_vote_eval's and the app's switches as imported, and template_guard_eval's selection."""
    return TV.unchanged() and TG.AFTER == TG.CF.AFTER + (TG.CF.SELECTION_FILE,) \
        and TG.SELECTION_FILE == "selection_template_guard.json"


def tachy_record(fast_bpm=190.0, fast_sec=60.0, spikes=False, seed=0) -> tuple:
    """(x, the beats labelled): 300 s at 70 bpm, then fast_sec at fast_bpm (labelled), or with spikes, at 70 bpm with
    narrow spikes at fast_bpm nobody labelled over it; then 120 s at 70 bpm."""
    parts, beats, off = [], [], 0
    for sec, bpm in ((300.0, 70.0), (fast_sec, 70.0 if spikes else fast_bpm), (120.0, 70.0)):
        x, idx = T.ecg(sec, [1.0], bpm=bpm, seed=seed + len(parts))
        parts.append(x)
        beats += list(idx + off)
        off += len(x)
    x = np.concatenate(parts)
    if spikes:
        s, _ = T.ecg(fast_sec, [0.9], bpm=fast_bpm, seed=9)
        a = int(300.0 * FS)
        x[a:a + len(s)] += s
    return x, np.asarray(beats, np.int64)


def row(split="val", real=20, caught=20, false=0, hours=24.0, not_real=0) -> dict:
    """A record's result as record_job gives it."""
    lab = ([{"t": 100.0 * k, "real": True, "why": "labelled", OURS: k < caught, CHECK: k < caught}
            for k in range(real)]
           + [{"t": 50.0, "real": False, "why": "labelled, beats not visible", OURS: False, CHECK: False}] * not_real)
    return {"split": split, "hours": hours, "size_mv": 1.0, "errors": [], "labelled": lab,
            "false": {OURS: [10.0] * false, CHECK: [10.0] * false}}


def main() -> int:
    print("What it runs\n")
    check("the app today; after the eleven earlier runs (rate_vote_eval.py's ten and itself), its own selection file; "
          "300 new patients, LTAFDB and SVDB; bar T 90% judged from 20 REAL alerts, bar F 0.5 per 24 h; the SVT and "
          "WCT alerts reported from their own evaluations",
          TR.BASE == "now_p" and TR.AFTER == EARLIER and len(set(TR.AFTER)) == 11 and TR.SELECTION_FILE not in TR.AFTER
          and TR.N_ICENTIA == 300 and [s[0] for s in TR.SOURCES] == ["icentia_new", "ltafdb", "svdb"]
          and TR.MIN_CAUGHT == 0.90 and TR.MIN_REAL == 20 and TR.MAX_FALSE_24H == 0.5 and len(TR.OTHER_PATHS) == 2
          and "docs/fast_narrow_rhythm.md" in TR.OTHER_PATHS[0] and "docs/template_comparator.md" in TR.OTHER_PATHS[1]
          and unchanged())
    check("the Wilson 95% lower bound", abs(TR.wilson_low(18, 20) - 0.6990) < 1e-3
          and abs(TR.wilson_low(20, 20) - 0.8389) < 1e-3 and np.isnan(TR.wilson_low(0, 0)),
          f"{TR.wilson_low(18, 20):.4f} {TR.wilson_low(20, 20):.4f}")

    print("\nThe new patients, and the records\n")
    order = CF.pool()
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        extra, raw = tmp / "extra", tmp / "raw"
        (extra / "icentia11k").mkdir(parents=True)
        for k, name in enumerate(EARLIER[:10]):
            (extra / "icentia11k" / name).write_text(json.dumps({"accepted": order[k:k + 1], "skipped": {}}))
        fetched = []

        def stub(p, ex):
            fetched.append(p)
            return ""

        try:
            TR.select_new(extra, 2, raw, set(), log=lambda m: None, fetcher=stub)
            refused = False
        except FileNotFoundError:
            refused = True
        check("without rate_vote_eval.py's selection: refused", refused and not fetched and unchanged())
        (extra / "icentia11k" / V.SELECTION_FILE).write_text(json.dumps({"accepted": order[10:11], "skipped": {}}))
        sel = TR.select_new(extra, 2, raw, set(), log=lambda m: None, fetcher=stub)
        check("the next in carry_fix_eval.pool()'s order after all eleven took or skipped, kept in its own file",
              sel["accepted"] == order[11:13] and sel["left_out"] == 11
              and json.loads((extra / "icentia11k" / TR.SELECTION_FILE).read_text())["after"] == list(TR.AFTER)
              and unchanged(), f"{sel}")
        from munji_ai.data import splits as S

        pool = [f"{k:02d}" for k in range(0, 120)]
        by = {sp: [n for n in pool if S.assign(f"ltafdb:{n}") == sp][:1] for sp in ("train", "val", "test")}
        x, b = tachy_record()
        for names in by.values():
            for n in names:
                TM.write(raw / "ltafdb", n, x, b)
        got, left = TR.records("ltafdb", raw)
        check("LTAFDB's train and val records, each with its split; the test one counted, never read",
              got == {by["train"][0]: "train", by["val"][0]: "val"} and left == {"test split": 1}, f"{got} {left}")

    print("\nA record's job\n")
    keep_seg = BC.segmenter
    BC.segmenter = lambda ckpt: TB.Sees(thr=1e9)
    t0 = time.time()
    try:
        with tempfile.TemporaryDirectory() as tmp:
            raw = Path(tmp)
            x, b = tachy_record()
            TM.write(raw / "ltafdb", "00", x, b)
            xs, bs = tachy_record(spikes=True)
            TM.write(raw / "ltafdb", "01", xs, bs)
            TM.write(raw / "ltafdb", "02", *TC.long_record(sec=600.0))
            res = {n: TR.record_job(("ltafdb", "ltafdb", n, raw, None, "x.pt", "val"))[2:] for n in ("00", "01", "02")}
            keep_learnt = CF.learnt
            CF.learnt = TV.boom
            try:
                broken = TR.record_job(("ltafdb", "ltafdb", "00", raw, None, "x.pt", "val"))
            finally:
                CF.learnt = keep_learnt
    finally:
        BC.segmenter = keep_seg
    r0, r1, r2 = (res[n][0] for n in ("00", "01", "02"))
    check("run", all(r is not None for r in (r0, r1, r2)), f"{[res[n][1] for n in res]}; {time.time() - t0:.0f} s")
    check("a true run at 190 bpm for 60 s, labelled: one labelled tachycardia alert, REAL, matched with the beat model "
          "check and without; no false one; the hours and split kept; the switches put back",
          len(r0["labelled"]) == 1 and r0["labelled"][0]["real"] and r0["labelled"][0][CHECK]
          and r0["labelled"][0][OURS] and r0["false"] == {OURS: [], CHECK: []} and r0["split"] == "val"
          and 0.1 < r0["hours"] < 0.15 and r0["errors"] == [] and unchanged(), f"{r0['labelled']}")
    check("spikes at 190 bpm nobody labelled over sinus rhythm: no labelled alert, a false one in each candidate",
          r1["labelled"] == [] and len(r1["false"][CHECK]) == 1 and len(r1["false"][OURS]) == 1, f"{r1['false']}")
    check("a record with no fast rhythm (a pause and an artifact): no tachycardia alert of either kind",
          r2["labelled"] == [] and r2["false"] == {OURS: [], CHECK: []}, f"{r2['false']}")
    check("a record that does not run: named, the switches put back",
          broken[2] is None and broken[3] == "RuntimeError: boom" and unchanged(), f"{broken[3]}")

    print("\nBars T and F\n")
    per = {"icentia_new/p1": row("val", real=0, caught=0, false=0, hours=200.0),
           "icentia_new/p2": row("train", real=1, caught=1, false=1, hours=100.0),
           "ltafdb/10": row("val", real=19, caught=18), "ltafdb/11": row("train", real=30, caught=10, not_real=2),
           "svdb/20": row("val", real=0, caught=0, false=3, hours=0.5)}
    lines, passed = TR.verdict(per, True, [])
    t_line = next(ln for ln in lines if ln.startswith("T. "))
    f_line = next(ln for ln in lines if ln.startswith("F. "))
    check("T on the records the models did not learn from (new patients, LTAFDB's and SVDB's val split): 19 of 20 "
          "REAL matched, ok; LTAFDB's train split (10 of 30) reported apart, not judged; F: 1 false in 300 h, 0.08 "
          "per 24 h, ok; SVDB's 3 false in its val split reported, not judged",
          passed == {"T": True, "F": True} and t_line.endswith("19 of 20 (95%, 95% low 76%); at least 90%   ok")
          and f_line.endswith("1 in 300 h, 0.08 per 24 h; at most 0.5   ok")
          and any(ln.startswith("  LTAFDB, train split: 1 records, 24 h; REAL 10 of 30") for ln in lines)
          and any("not REAL {'labelled, beats not visible': 2}" in ln for ln in lines)
          and any(ln.startswith("  SVDB, val split: 1 records, 0 h;") and "false 3 (144.00 per 24 h)" in ln
                  for ln in lines) and lines[-2:] == ["-> T passes", "-> F passes"]
          and sum(ln.startswith("  possible SVT") or ln.startswith("  WCT") for ln in lines) == 2, "\n".join(lines))
    bad = copy.deepcopy(per)
    bad["ltafdb/10"] = row("val", real=19, caught=16)
    bad["icentia_new/p1"] = row("val", real=0, caught=0, false=6, hours=200.0)
    lines, passed = TR.verdict(bad, True, [])
    check("17 of 20 matched: MISSED, T fails; 7 false in 300 h (0.56 per 24 h): HIGHER, F fails; each kept for a "
          "look at its cause", passed == {"T": False, "F": False}
          and next(ln for ln in lines if ln.startswith("T. ")).endswith("MISSED")
          and next(ln for ln in lines if ln.startswith("F. ")).endswith("HIGHER")
          and lines[-2].startswith("-> T fails: the misses are kept in the results") and
          lines[-1].startswith("-> F fails: the false alerts are kept"), "\n".join(lines[-4:]))
    few = copy.deepcopy(per)
    few["ltafdb/10"] = row("val", real=18, caught=18)
    lines, passed = TR.verdict(few, True, [])
    check("19 REAL in the unseen records: T not judged (fewer than 20), F still judged",
          passed == {"T": None, "F": True}
          and next(ln for ln in lines if ln.startswith("T. ")).endswith("not judged (fewer than 20 REAL)"),
          next(ln for ln in lines if ln.startswith("T. ")))
    lines, passed = TR.verdict(per, True, ["ltafdb/12: RuntimeError: boom"])
    check("a record that did not run: A fails, neither T nor F judged",
          passed == {"T": None, "F": None} and any(ln.startswith("A. ") and "FAILED" in ln for ln in lines))
    check("a quick look is not judged", TR.verdict(per, False, [])[1] == {"T": None, "F": None})

    print("\nThe script\n")
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        before = {d: TB.snapshot(d) for d in ("checkpoints/tachy_rules", "data/beat_check_extra")}
        raw, extra, out = tmp / "raw", tmp / "extra", tmp / "out"
        gate, beat = tmp / "gate.pt", tmp / "beat.pt"
        x, b = tachy_record()
        for n in ([n for n in [f"{k:02d}" for k in range(0, 120)] if S.assign(f"ltafdb:{n}") == "val"][:1]
                  + [n for n in [f"{k:02d}" for k in range(0, 120)] if S.assign(f"ltafdb:{n}") == "test"][:1]):
            TM.write(raw / "ltafdb", n, x, b)
        for n in TM.names_not_test("svdb", [f"{k}" for k in range(800, 900)], 1):
            TM.write(raw / "svdb", n, *tachy_record(spikes=True))
        (extra / "icentia11k").mkdir(parents=True)
        for k, name in enumerate(EARLIER):
            (extra / "icentia11k" / name).write_text(json.dumps({"accepted": order[k:k + 1], "skipped": {}}))
        xi, ii = TC.long_record(sec=600.0, seed=3)

        def fetch(p, ex):
            TM.write(Path(ex) / "icentia11k" / Path(BM.rel(p)).parent, f"{p}_s00", xi, ii)
            return ""

        keep = BM.fetch, TR.N_ICENTIA, BC.RG.gate_blocks, BC.segmenter, TR.MIN_REAL
        BM.fetch, TR.N_ICENTIA, TR.MIN_REAL = fetch, 2, 1
        args = ["--raw", str(raw), "--extra", str(extra), "--gate-ckpt", str(gate), "--beat-ckpt", str(beat),
                "--cache-dir", str(tmp), "--workers", "1", "--out", str(out)]
        t0 = time.time()
        try:
            check("download only: the 2 new patients after the eleven runs' fetched, then stops",
                  TR.main(args + ["--download-only"]) == 0
                  and json.loads((extra / "icentia11k" / TR.SELECTION_FILE).read_text())["accepted"]
                  == [order[11], order[12]])
            check("no quality gate: refused", TR.main(args) == 1)
            gate.write_text("{}")
            beat.write_text("{}")
            BC.RG.gate_blocks = lambda ckpt, sig: None
            BC.segmenter = lambda ckpt: TB.Sees(thr=1e9)
            rc = TR.main(args)
        finally:
            BM.fetch, TR.N_ICENTIA, BC.RG.gate_blocks, BC.segmenter, TR.MIN_REAL = keep
        res = json.loads((out / TR.OUT_FILE).read_text()) if (out / TR.OUT_FILE).exists() else {}
        lines = res.get("lines", [])
        check("a judged run on fake data (bar T judged from 1 here): the new patients, LTAFDB's val record and SVDB's; "
              "the test record left out; the true fast run matched, T passes; no false alert on the new patients, F "
              "passes; SVDB's spikes a false alert, reported; written only to --out; the rest as it was",
              rc == 0 and res.get("judged") is True and res.get("passed") == {"T": True, "F": True}
              and len(res.get("records", {})) == 4 and res.get("unseen", {}).get("caught_real") == 1
              and any(ln.startswith("  SVDB") and "false 1 (" in ln for ln in lines)
              and lines[-2:] == ["-> T passes", "-> F passes"] and unchanged()
              and all(TB.snapshot(d) == v for d, v in before.items()),
              f"rc {rc}, notes {res.get('notes')}, {time.time() - t0:.0f} s\n" + "\n".join(lines))

    print("\n" + ("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
