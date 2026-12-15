"""The beat model check as the app runs it (experiments/beat_check_app.py), on fake records and a stand-in beat
model.

    python tests/test_beat_check_app.py
"""

import json
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import beat_check_app as A  # noqa: E402
import beat_check_eval as BC  # noqa: E402
import beat_check_more as BM  # noqa: E402
import test_beat_check_eval as TB  # noqa: E402
import test_beat_check_more as TM  # noqa: E402
import test_detector_compare as TD  # noqa: E402
import test_rate_alert_why as T  # noqa: E402

from munji_ai import config as C  # noqa: E402
from munji_ai.decision.decision_layer import DecisionConfig  # noqa: E402
from munji_ai.eval.eval_rules_holter import FAMILY_OF  # noqa: E402

FS = C.TARGET_FS
ok = True


def check(name, cond, detail=""):
    global ok
    ok = ok and bool(cond)
    print(f"  {'PASS' if cond else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))


def record(seed=31, sec=300.0):
    """A fake ECG with an 8 s gap at 150 s and a 4.5 s one at 220 s, and its labels."""
    x, idx = T.ecg(sec, [1.2], seed=seed)
    for a, b in ((150.0, 158.0), (220.0, 224.5)):
        k0, k1 = int(a * FS), int(b * FS)
        x[k0:k1] = np.random.default_rng(seed + 1).normal(0, 0.01, k1 - k0)
        idx = idx[(idx < k0) | (idx >= k1)]
    return x, idx


def comp(only_rule=(), only_app=(), pause=(), twice=(), late=(), wait=15.0):
    return {"rule": 5, "app": 5, "same": 5, "pause_before_asystole": list(pause), "asystole_twice": list(twice),
            "only_rule": list(only_rule), "only_app": list(only_app), "asystole_late": list(late),
            "longest_wait": wait, "waited": {"pause": [12.5], "asystole": [0.0]}}


def holter(rule_false=None, app_false=None, rule_caught=None, app_caught=None, errors=0, **kw):
    caught = {"brady": 2, "absence": 3}
    return {"hours": 2.0, "errors": ["x"] * errors, "compare": comp(**kw), "labelled": caught,
            "false": {"rule": rule_false or {"brady": 1}, "app": app_false or {"brady": 1}},
            "caught": {"rule": rule_caught or caught, "app": app_caught or caught}}


def fake_per(**over):
    per = {"cinc/a100l": {"kind": "asystole", "true": True, "errors": [], "compare": comp()}}
    for tag, _ in A.SOURCES:
        for i in range(3):
            per[f"{tag}/r{i}"] = holter()
    per.update(over)
    return per


def main() -> int:
    print("The beat model's output, read once, as the evaluation reads it\n")
    x, idx = record()
    blk = C.window_samples("quality")
    p5 = np.ones(len(x) // blk)
    p5[20:26] = 0.0                                                  # 100 to 130 s: the gate fails
    valid = np.ones(len(x), bool)
    valid[int(60 * FS):int(61 * FS)] = False                         # no signal for a second
    model = TB.Sees()
    windows, errors = A.window_centres(x, p5, valid, model)
    bm, covered = A.rule_beats(x, windows)
    bm0, cov0, err0 = BC.beat_model_beats(x, p5, valid, model)
    check("beats and cover: beat_check_eval.beat_model_beats's, exactly", np.array_equal(bm, bm0)
          and np.array_equal(covered, cov0) and errors == err0 == [], f"{len(bm)} beats")
    starts = [s for s, _, _ in windows]
    check("every window on the 10 s grid, analysed or not", starts == list(range(0, len(x) - 5000 + 1, 2500))
          and sum(an for _, an, _ in windows) == len(BC.beat_windows(len(x), p5, valid)))
    w2, e2 = A.window_centres(x, None, None, TB.Sees(fail=True))
    check("a model that fails: reported, no window analysed", e2 and not any(an for _, an, _ in w2))

    print("\nThe rule, as beat_check_eval.alert_run gives it\n")
    skip = np.zeros(len(x), bool)
    skip[int(250 * FS):int(252 * FS)] = True
    reps = A.rate_reports(x, skip)
    run = BC.alert_run(x, idx, skip, p5, bm0, cov0)
    rule = A.rule_alerts(len(x), p5, bm, covered, reps)
    check("its alerts: alert_run's beat_check candidate, kind by kind", [(t, FAMILY_OF[k]) for t, k in rule]
          == run["eng"][BC.CHECK], f"{rule}")
    check("the labelled alerts: alert_run's", A.labelled(idx, len(x), skip) == run["ref"], f"{run['ref']}")
    app = A.app_alerts(x, p5, windows, reps, DecisionConfig(beat_check_pause=True))   # pauses checked, as measured
    cmp = A.compare(rule, app)
    check("the app's path on this record (the pause check on, as measured): the rule's alerts, the asystole at once",
          not cmp["only_rule"] and not cmp["only_app"] and not cmp["asystole_late"]
          and cmp["longest_wait"] <= C.BEAT_CHECK_MAX_WAIT_SEC, f"{app}")

    print("\nThe comparison\n")
    r = [(100.0, "pause"), (102.5, "asystole"), (300.0, "sustained_bradycardia")]
    a = [(102.5, "asystole", 0.0), (300.0, "sustained_bradycardia", 12.5)]
    c = A.compare(r, a)
    check("a pause just before an asystole already sent: the documented difference, not a failure",
          c["pause_before_asystole"] == [(100.0, "pause")] and not c["only_rule"] and c["same"] == 2)
    c = A.compare([(100.0, "pause")], [(130.0, "asystole", 0.0)])
    check("... but not when the asystole is more than BEAT_CHECK_MAX_WAIT_SEC later",
          c["only_rule"] == [(100.0, "pause")])
    c = A.compare([(102.5, "asystole")], [(102.5, "asystole", 0.0), (120.0, "asystole", 0.0)])
    check("an asystole told twice: counted as the documented worst case", c["asystole_twice"] == [(120.0, "asystole")]
          and not c["only_app"])
    c = A.compare([], [(200.0, "pause", 15.0)])
    check("any other alert of the app only: a difference", c["only_app"] == [(200.0, "pause")])
    c = A.compare([(102.5, "asystole")], [(102.5, "asystole", 2.5)])
    check("an asystole that waited: flagged", c["asystole_late"] == [(102.5, "asystole")])

    print("\nThe verdict\n")
    lines, passed = A.verdict(fake_per(), [], True)
    check("everything the same, no error: PASS", passed is True, lines[-1])
    cases = {"an alert of the rule's missing": {"edb/r0": holter(only_rule=[(5.0, "sustained_bradycardia")])},
             "an extra alert of the app": {"cinc/a100l": {"kind": "asystole", "true": True, "errors": [],
                                                          "compare": comp(only_app=[(5.0, "pause")])}},
             "an asystole sent late": {"fantasia/r1": holter(late=[(9.0, "asystole")])},
             "a wait over the limit": {"edb/r2": holter(wait=25.0)},
             "more false alerts": {"icentia_new/r0": holter(app_false={"brady": 9})},
             "a labelled alert matched no more": {"edb/r1": holter(app_caught={"brady": 1, "absence": 3})},
             "a beat model error": {"fantasia/r0": holter(errors=1)}}
    for what, over in cases.items():
        lines, passed = A.verdict(fake_per(**over), [], True)
        check(f"{what}: FAIL", passed is False, lines[-1])
    check("a quick look is not judged", A.verdict(fake_per(), [], False)[1] is None)

    print("\nOne record of each kind, end to end (a stand-in beat model, no gate)\n")
    keep_seg = BC.segmenter
    BC.segmenter = lambda ckpt: TB.Sees()
    try:
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            edb = TM.names_not_test("edb", [f"e0{k:03d}" for k in range(103, 200)], 1)[0]
            TM.write(tmp / "raw" / "edb", edb, x, idx, sig_name=("V5",))
            t, n, res, note = A.holter_job(("edb", "edb", edb, tmp / "raw", None, "x.pt"))
            good = (res is not None and not res["compare"]["only_rule"] and not res["compare"]["only_app"]
                    and res["labelled"].get("absence", 0) >= 1
                    and res["caught"]["app"].get("absence", 0) == res["caught"]["rule"].get("absence", 0) >= 1)
            check("a long recording: both paths, the same alerts, the real gaps matched", good,
                  note or str(res and res["compare"]))
            TD.write_cinc(tmp, "a100l", "Asystole", True, stop_at=288.0)
            t, n, res, note = A.cinc_job((str(tmp / "a100l.hea"), None, "x.pt"))
            asy = res and [d for d in res["compare"]["waited"].get("asystole", [])]
            check("a CinC 2015 asystole: the same alerts, the asystole sent at once", res is not None
                  and not res["compare"]["only_rule"] and not res["compare"]["only_app"] and asy and set(asy) == {0.0},
                  note or str(res and res["compare"]))
    finally:
        BC.segmenter = keep_seg

    print("\nThe script\n")
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        before = {d: TB.snapshot(d) for d in ("checkpoints/beat_check", "data/beat_check_extra")}
        raw, extra, out, cdir = tmp / "raw", tmp / "extra", tmp / "out", tmp / "cinc"
        gate, beat = tmp / "gate.pt", tmp / "beat.pt"
        cdir.mkdir()
        gate.write_text("{}")
        beat.write_text("{}")
        args = ["--raw", str(raw), "--extra", str(extra), "--cinc-dir", str(cdir), "--gate-ckpt", str(gate),
                "--beat-ckpt", str(beat), "--cache-dir", str(tmp), "--workers", "1", "--out", str(out)]
        check("no selection of new patients: refused", A.main(args) == 1)

        def stub(p, ex):                                             # a fake PhysioNet: the record, written
            TM.write(Path(ex) / "icentia11k" / Path(BM.rel(p)).parent, f"{p}_s00", x, idx)
            return ""

        sel = BM.select_icentia(extra, 2, raw, set(), log=lambda m: None, fetcher=stub)   # its own file, its place
        check("the new patients are read from where beat_check_more.py keeps them",
              len(sel["accepted"]) == 2 and (extra / "icentia11k" / BM.SELECTION_FILE).exists()
              and not (extra / BM.SELECTION_FILE).exists())
        for nme in TM.names_not_test("edb", [f"e0{k:03d}" for k in range(103, 200)], 2):
            TM.write(raw / "edb", nme, x, idx, sig_name=("V5",))
        for nme in TM.names_not_test("fantasia", [f"f{g}{a}{k:02d}" for g in (1, 2) for a in "oy"
                                                   for k in range(1, 11)], 2):
            TM.write(raw / "fantasia", nme, x, idx, sig_name=("RESP", "ECG"), ann="ecg", other=np.zeros(len(x)))
        TD.write_cinc(cdir, "a100l", "Asystole", True, stop_at=288.0)
        keep = A.N_ICENTIA, A.N_EDB, A.N_FANTASIA, BC.RG.gate_blocks, BC.segmenter
        A.N_ICENTIA, A.N_EDB, A.N_FANTASIA = 2, 2, 2
        BC.RG.gate_blocks = lambda ckpt, sig: None
        BC.segmenter = lambda ckpt: TB.Sees()
        try:
            rc = A.main(args)
        finally:
            A.N_ICENTIA, A.N_EDB, A.N_FANTASIA, BC.RG.gate_blocks, BC.segmenter = keep
        res = json.loads((out / A.OUT_FILE).read_text()) if (out / A.OUT_FILE).exists() else {}
        recs = set(res.get("records", {}))
        check("a judged run on fake data: every record, PASS, written only to --out",
              rc == 0 and len(recs) == 7 and res.get("judged") is True and res.get("passed") is True
              and all(TB.snapshot(d) == v for d, v in before.items()),
              f"rc {rc}, {sorted(recs)}, notes {res.get('notes')}, {res.get('lines', [])[-1:]}")

    print("\n" + ("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
