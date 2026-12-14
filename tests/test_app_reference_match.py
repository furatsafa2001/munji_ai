"""experiments/app_reference_match.py's decision check (R2), on synthetic signals, without checkpoints; and the
checkpoint check (app_reference.checkpoint_check, load_models), on made-up files.

    python tests/test_app_reference_match.py

R2 runs beat_check_app.app_alerts, the replay's app path, on the reference's own gate scores, beat windows and the
rate engine's reports, and compares its rate alerts with the reference's. Here the models are
tests/test_app_reference.py's stand-ins (answers from the signal's own labels), so this runs anywhere.

Expected (written 14 December 2026, before the first run)
    brady, profound, asystole, svt_jitter, pvc, noise, clean   R2 holds: the same alerts, times and delays, none held
    tachy      sustained tachycardia at 190 bpm (narrow beats): R2 holds, the alert waits for the beat check in both
    vt190      ventricular beats at 190 bpm: the reference opens a WCT from the beat model (on_beats) and holds the
               sustained tachycardia warning (urgent, so held while a WCT is open: the decision layer's priority); the
               replay gives the beats to the beat check only, never to on_beats, so it opens no WCT and sends the
               warning; R2 holds with that alert listed as held
    stretches  stretches([...]) finds the runs with no sample to skip, of the asked length or longer
    checkpoints (written 14 December 2026, after part 0's first run on the Mac, before this group ran): with export
               records made up for six files, checkpoint_check says True for a SHA-256 that matches (gate, wide),
               False for one that does not (beat), True for RhythmNet's epoch alone (its checkpoint keeps no
               threshold), False for a ShockableNet of epoch 8 and threshold 0.5 against 14 and 0.56, True once it is
               14 and 0.56, None with no record (comparator); load_models refuses the set, naming beat and
               shockable and no other; the app's ShockableNet is read from shockable_final_aha
"""

import hashlib
import importlib.util
import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(ROOT / "tests"))


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


S = _load("ars", ROOT / "experiments" / "app_reference_synthetic.py")
AM = _load("app_reference_match", ROOT / "experiments" / "app_reference_match.py")
T = _load("test_app_reference", ROOT / "tests" / "test_app_reference.py")

ok = True


def check(name, cond, detail=""):
    global ok
    ok = ok and bool(cond)
    print(f"  {'PASS' if cond else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))


def checkpoints_group() -> None:
    from munji_ai.inference import app_reference as A

    print("checkpoints")
    check("the app's ShockableNet is read from shockable_final_aha",
          A.CHECKPOINTS["shockable"] == "shockable_final_aha/shockable_net.pt", A.CHECKPOINTS["shockable"])
    tmp = Path(tempfile.mkdtemp())
    try:
        ck, ex = tmp / "checkpoints", tmp / "exports"
        for k, rel in A.CHECKPOINTS.items():
            (ck / rel).parent.mkdir(parents=True, exist_ok=True)
        ex.mkdir()
        shutil.copy(ROOT / "exports" / "vfvt_namer.json", ex / "vfvt_namer.json")
        for k in ("gate", "beat", "comparator", "wide"):
            (ck / A.CHECKPOINTS[k]).write_bytes(f"made-up {k}".encode())
        torch.save({"epoch": 24}, ck / A.CHECKPOINTS["rhythm"])
        torch.save({"epoch": 8, "threshold": 0.5}, ck / A.CHECKPOINTS["shockable"])

        def sha(k):
            return hashlib.sha256((ck / A.CHECKPOINTS[k]).read_bytes()).hexdigest()

        records = {"gate": {"checkpoint": {"sha256": sha("gate")}}, "beat": {"checkpoint": {"sha256": "0" * 64}},
                   "rhythm": {"training": {"epoch": 24}, "decision": {"threshold": 0.5}},
                   "shockable": {"training": {"epoch": 14}, "decision": {"threshold": 0.56}},
                   "comparator": {}, "wide": {"checkpoint": {"sha256": sha("wide")}}}
        for k, rec in records.items():
            (ex / f"{A.EXPORT_NAMES[k]}.json").write_text(json.dumps(rec))
        got = {k: A.checkpoint_check(k, ck, ex) for k in A.CHECKPOINTS}
        want = {"gate": True, "beat": False, "rhythm": True, "shockable": False, "comparator": None, "wide": True}
        check("each answer as written", {k: v[0] for k, v in got.items()} == want,
              str({k: v for k, v in got.items()}))
        check("the ShockableNet answer names its epoch and threshold",
              "epoch 8" in got["shockable"][1] and "threshold 0.5" in got["shockable"][1], got["shockable"][1])
        try:
            A.load_models("torch", ck, ex)
            refused = "not refused"
        except ValueError as e:
            refused = str(e)
        named = [k for k in A.CHECKPOINTS if f"{k} (" in refused]
        check("load_models refuses, naming beat and shockable only", named == ["beat", "shockable"], refused)
        torch.save({"epoch": 14, "threshold": 0.56}, ck / A.CHECKPOINTS["shockable"])
        check("ShockableNet of epoch 14 and threshold 0.56 passes", A.checkpoint_check("shockable", ck, ex)[0] is True,
              A.checkpoint_check("shockable", ck, ex)[1])
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main() -> int:
    checkpoints_group()
    print("stretches")
    skip = np.zeros(100, bool)
    skip[10:12] = True
    skip[70] = True
    check("runs of 20 or more with nothing to skip", AM.stretches(skip, 20) == [(12, 70), (71, 100)],
          str(AM.stretches(skip, 20)))
    check("none when all are skipped", AM.stretches(np.ones(50, bool), 1) == [])

    cases = {name: S.make_case(name) for name in ("clean", "brady", "profound", "asystole", "svt_jitter", "pvc",
                                                  "noise")}
    cases["tachy"] = S.make_case("tachy", segments=[("nsr", 0.0, 120.0, 70.0), ("svt", 120.0, 200.0, 190.0),
                                                    ("nsr", 200.0, 260.0, 70.0)])
    cases["vt190"] = S.make_case("vt190", segments=[("nsr", 0.0, 120.0, 70.0), ("vt", 120.0, 180.0, 190.0),
                                                    ("nsr", 180.0, 240.0, 70.0)])
    for name, case in cases.items():
        print(name)
        ref = AM.reference_run(case.raw, T.oracle(case))
        r = AM.decisions(ref)
        if name == "vt190":
            check("R2 holds", r["R2"], str(r))
            check("the sustained tachycardia warning held by the WCT the reference opened",
                  [k for _, k, _ in r["held"]] == ["sustained_tachycardia"]
                  and any(a.kind == "WCT" for a in ref.alerts), str(r["held"]))
            continue
        check("R2 holds, none held", r["R2"] and not r["held"], str(r))
        if name == "tachy":
            mine = [a for a in ref.alerts if a.kind == "sustained_tachycardia"]
            check("the sustained tachycardia alert, after the beat check", len(mine) == 1
                  and mine[0].evidence.get("delay_s") is not None and r["same"] >= 1,
                  str([(a.t, a.kind, a.evidence.get("delay_s")) for a in ref.alerts]))
    print("\nall passed" if ok else "\nSOME FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
