"""Checks experiments/filter_path_eval.py on a small fake world, no real data.

Fake vfdb (an annotated VF stretch), nsrdb (healthy) and ltafdb (an annotated
AF stretch) recordings, matching shockable and rhythm caches and out-of-fold
files, untrained fold models, all in a temporary folder. Nothing in the repo is
read or written but the code and the two exports.

    python tests/test_filter_path_eval.py
"""

import contextlib
import io
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

import filter_path_eval as R  # noqa: E402
from munji_ai import config as C  # noqa: E402
from munji_ai.data import loader  # noqa: E402
from munji_ai.data import preprocess as pp  # noqa: E402
from munji_ai.eval import af_alarm_rate as af  # noqa: E402
from munji_ai.eval import false_alarm_rate as far  # noqa: E402
from munji_ai.eval import shockable_report as sr  # noqa: E402
from munji_ai.inference.pipeline import causal_model_path  # noqa: E402

ok = True


def check(name, cond, detail=""):
    global ok
    ok = ok and bool(cond)
    print(f"  {'PASS' if cond else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))


def ecg(seconds, fs, seed=0):
    rng = np.random.default_rng(seed)
    n = int(seconds * fs)
    x = np.zeros(n)
    t = 0.4
    while t < seconds - 0.5:
        c = int(t * fs)
        w = max(int(0.01 * fs), 1)
        lo, hi = max(c - 4 * w, 0), min(c + 4 * w, n)
        x[lo:hi] += np.exp(-0.5 * ((np.arange(lo, hi) - c) / w) ** 2)
        t += 0.85
    return x + rng.normal(0, 0.03, n) + 0.4          # an offset, as raw recordings have


def fake_world(tmp: Path) -> dict:
    import wfdb
    from munji_ai.data.windows import config_hash

    raw, cache = tmp / "raw", tmp / "cache"
    sm, rm = tmp / "shock_models", tmp / "rhythm_models"
    for d in (raw / "vfdb", raw / "nsrdb", raw / "ltafdb", cache, sm, rm):
        d.mkdir(parents=True)
    rng = np.random.default_rng(0)

    fs = 250
    # record names from the train split: the test split stays closed (munji_ai/data/test_guard.py)
    for k, name in enumerate(("420", "419")):
        x = ecg(240, fs, seed=k)
        vf = slice(80 * fs, 160 * fs)                         # 80 s of "VF"
        x[vf] = np.sin(2 * np.pi * 5 * np.arange(vf.stop - vf.start) / fs)
        wfdb.wrsamp(name, fs=fs, units=["mV"], sig_name=["ECG"], p_signal=x[:, None],
                    fmt=["16"], write_dir=str(raw / "vfdb"))
        wfdb.wrann(name, "atr", np.array([10, 80 * fs, 160 * fs]), symbol=["+", "+", "+"],
                   aux_note=["(N", "(VF", "(N"], write_dir=str(raw / "vfdb"))
    for k, (name, sec) in enumerate((("16265", 1200), ("16272", 600))):
        x = ecg(sec, 128, seed=10 + k)
        wfdb.wrsamp(name, fs=128, units=["mV", "mV"], sig_name=["ECG1", "ECG2"],
                    p_signal=np.stack([x, x], 1), fmt=["16", "16"], write_dir=str(raw / "nsrdb"))
    x = ecg(1800, 128, seed=2)
    wfdb.wrsamp("00", fs=128, units=["mV", "mV"], sig_name=["ECG1", "ECG2"],
                p_signal=np.stack([x, x], 1), fmt=["16", "16"], write_dir=str(raw / "ltafdb"))
    wfdb.wrann("00", "atr", np.array([10, 300 * 128, 1200 * 128]), symbol=["+", "+", "+"],
               aux_note=["(N", "(AFIB", "(N"], write_dir=str(raw / "ltafdb"))

    # shockable cache and out-of-fold file (as tests/test_shockable_report.py)
    rec = np.array(["420"] * 8 + ["16265"] * 8 + ["419"] * 8 + ["16272"] * 8)
    dset = np.array(["vfdb"] * 8 + ["nsrdb"] * 8 + ["vfdb"] * 8 + ["nsrdb"] * 8)
    y = np.array((["shockable"] * 4 + ["not_shockable"] * 4 + ["not_shockable"] * 8) * 2)
    off = np.tile(np.arange(8) * 625 * 4, 4)
    X = rng.standard_normal((32, 1250)).astype(np.float16)
    for split, sl in (("train", slice(0, 16)), ("val", slice(16, 32))):
        np.savez(cache / f"shockable_{split}.npz", X=X[sl], y=y[sl], dataset=dset[sl],
                 patient=np.char.add(dset[sl], ":" + rec[sl]), record=rec[sl], offset=off[sl],
                 cfg_hash=config_hash())
    np.savez(sm / "shockable_oof.npz", y=y, pred=y, score=rng.random(32), patient=rec, record=rec,
             offset=off, fold=np.array([0] * 16 + [1] * 16))

    # rhythm cache and out-of-fold file (as tests/test_af_alarm_rate.py)
    rec = np.array(["16265"] * 6 + ["00"] * 6)
    dset = np.array(["nsrdb"] * 6 + ["ltafdb"] * 6)
    y = np.array(["NSR"] * 6 + ["AF"] * 3 + ["NSR"] * 3)
    for split, sl in (("train", slice(0, 6)), ("val", slice(6, 12))):
        np.savez(cache / f"rhythm_{split}.npz", X=rng.standard_normal((6, 7500)).astype(np.float16),
                 y=y[sl], dataset=dset[sl], patient=np.char.add(dset[sl], ":" + rec[sl]), record=rec[sl],
                 offset=np.arange(6) * 3750, cfg_hash=config_hash())
    np.savez(rm / "rhythm_oof.npz", y=y, pred=y, score=rng.random(12), record=rec,
             offset=np.tile(np.arange(6) * 3750, 2), patient=rec, fold=np.array([0] * 6 + [1] * 6))

    from munji_ai.models.rhythm_net import build as build_rhythm
    from munji_ai.models.shockable_net import build as build_shock
    torch.manual_seed(0)
    for k in (0, 1):
        torch.save(build_shock().state_dict(), sm / f"shockable_fold{k}.pt")
        torch.save(build_rhythm().state_dict(), rm / f"rhythm_fold{k}.pt")
    return {"raw": raw, "cache": cache, "sm": sm, "rm": rm}


def quiet(fn, *a, **k):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        out = fn(*a, **k)
    return out, buf.getvalue()


def main() -> int:
    from munji_ai.decision.decision_layer import DecisionConfig

    print("Settings\n")
    check("ShockableNet: the export's threshold and N of M are config's",
          R.decision("shockable") == (C.SHOCKABLE_THRESHOLD, tuple(C.CONFIRMATION["vf"])),
          str(R.decision("shockable")))
    check("RhythmNet: the export's threshold and N of M are the decision layer's",
          R.decision("rhythm") == (DecisionConfig().af_threshold, tuple(C.CONFIRMATION["af"])),
          str(R.decision("rhythm")))
    check("the databases are the tools' own defaults",
          R.SHOCK_DAYS == far.DEFAULT_DATASETS and R.AF_NO_AF + R.AF_EPISODES == af.DEFAULT_DATASETS)
    check("the fold models default to the app's folds",
          R.MODELS["shockable"].name == "shock_cv_aha" and R.MODELS["rhythm"].name == "rhythm_cv")
    check("every file the signature reads is there", all((ROOT / p).exists() for p in R.CODE))

    print("\nAlarms as the counting classes them\n")
    rng = np.random.default_rng(1)
    same_s = same_a = True
    for _ in range(300):
        n = int(rng.integers(5, 80))
        pred, truth, inter = rng.random(n) < 0.5, rng.random(n) < 0.2, rng.random(n) < 0.2
        rule = (int(rng.integers(1, 4)), 0)
        rule = (rule[0], rule[0] + int(rng.integers(0, 4)))
        kinds = [k for _, k in R.alarm_starts(pred, truth, rule, inter)]
        c = far.count_alarms(pred, truth, rule, excluded=inter)
        same_s &= (kinds.count("true"), kinds.count("false"), kinds.count("intermediate")) == (
            c["true"], c["false"], c["intermediate"])
        kinds = [k for _, k in R.alarm_starts(pred, truth, rule)]
        c = af.count(pred, truth, rule)
        same_a &= (kinds.count("true"), kinds.count("false")) == (c["true"], c["false"])
    check("ShockableNet: true, false and intermediate as count_alarms, 300 random cases", same_s)
    check("RhythmNet: true and false as af_alarm_rate.count, 300 random cases", same_a)
    p = np.array([0, 0, 1, 1, 1, 0, 0, 0, 1, 1], bool)
    check("an alarm starts at its first confirming window", R.alarm_starts(p, np.zeros(10, bool), (2, 3))
          == [(1, "false"), (7, "false")], str(R.alarm_starts(p, np.zeros(10, bool), (2, 3))))

    print("\nThe verdict\n")
    good_s = {"arrest_train": {"sus_caught": 83, "sus_episodes": 83},
              "arrest_app": {"sus_caught": 83, "sus_episodes": 83},
              "days_train": {"false": 14, "hours": 2400.0}, "days_app": {"false": 20, "hours": 2400.0}}
    good_a = {"noaf_train": {"false": 2, "hours": 436.4}, "noaf_app": {"false": 2, "hours": 436.4},
              "ep_train": {"long_caught": 69, "long_episodes": 76},
              "ep_app": {"long_caught": 69, "long_episodes": 76}}

    def with_(d, key, **kv):
        return {**d, key: {**d[key], **kv}}

    check("chosen numbers back, every bar met: PASS", R.judge(good_s, good_a)[1] == "PASS")
    check("one sustained episode lost: FAIL S1",
          R.judge(with_(good_s, "arrest_app", sus_caught=82), good_a)[1] == "FAIL: S1")
    check("0.30 false alarms per patient-day: FAIL S2",
          R.judge(with_(good_s, "days_app", false=30), good_a)[1] == "FAIL: S2")
    check("one AF episode of 6 min or more lost: FAIL R1",
          R.judge(good_s, with_(good_a, "ep_app", long_caught=68))[1] == "FAIL: R1")
    check("one more false AF alert on nsrdb: FAIL R2",
          R.judge(good_s, with_(good_a, "noaf_app", false=3))[1] == "FAIL: R2")
    check("the app's filter doing better: PASS",
          R.judge(with_(good_s, "days_app", false=5),
                  with_(with_(good_a, "noaf_app", false=0), "ep_app", long_caught=71))[1] == "PASS")
    check("training filter not giving back 83 of 83: UNSURE",
          R.judge(with_(good_s, "arrest_train", sus_caught=82), good_a)[1].startswith("UNSURE"))
    check("training filter not giving back 0.11 a day: UNSURE",
          R.judge(good_s, with_(good_a, "noaf_train", false=3))[1].startswith("UNSURE"))
    check("a bar with nothing to judge: UNSURE",
          R.judge(with_(good_s, "arrest_app", sus_episodes=0, sus_caught=0), good_a)[1].startswith("UNSURE"))
    check("a quick try is not judged", R.judge(good_s, good_a, trial=True)[1].startswith("TRIAL"))
    rows, verdict = R.judge(good_s, None)
    check("one model only: its own checks and bars", verdict == "PASS" and len(rows) == 4)

    print("\nOn a fake world\n")
    device = torch.device("cpu")
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        tmp = Path(tmp)
        w = fake_world(tmp)
        raw = w["raw"]

        keep_model_path = pp.model_path
        rec, app = R.both_signals("nsrdb", "16265", raw)
        check("the record is load_record's own (training filter)",
              np.array_equal(rec.signal, loader.load_record("nsrdb", "16265", raw).signal))
        pp.model_path = lambda x, fs_in, apply_notch=True: causal_model_path(x, fs_in)
        try:
            ref = loader.load_record("nsrdb", "16265", raw).signal
        finally:
            pp.model_path = keep_model_path
        check("the app signal is causal_model_path on the same raw samples", np.array_equal(app, ref))
        check("the two filters give different signals", not np.allclose(app, rec.signal),
              f"largest difference {np.max(np.abs(app - rec.signal)):.3f} mV")
        check("model_path is put back", pp.model_path is keep_model_path)
        real_load = loader.load_record
        loader.load_record = lambda *a, **k: (_ for _ in ()).throw(FileNotFoundError("gone"))
        try:
            R.both_signals("nsrdb", "16265", raw)
            raised = False
        except FileNotFoundError:
            raised = True
        finally:
            loader.load_record = real_load
        check("model_path is put back when reading fails too", raised and pp.model_path is keep_model_path)

        keep = tmp / "keep"
        (per_s, thr_s, rule_s), _ = quiet(R.run_model, "shockable", w["sm"], w["cache"], raw, device,
                                          folder=keep)
        (per_a, thr_a, rule_a), _ = quiet(R.run_model, "rhythm", w["rm"], w["cache"], raw, device, folder=keep)
        check("every recording of the out-of-fold files scored",
              sorted(per_s) == [("nsrdb", "16265"), ("nsrdb", "16272"), ("vfdb", "419"), ("vfdb", "420")]
              and sorted(per_a) == [("ltafdb", "00"), ("nsrdb", "16265")], f"{sorted(per_s)} {sorted(per_a)}")

        nets = far.load_fold_models(w["sm"], device)
        fmap = far.fold_of_records(w["sm"] / "shockable_oof.npz", w["cache"])
        (acc, _), _ = quiet(sr.continuous_section, nets, fmap, ["vfdb", "nsrdb"], [thr_s], rule_s, raw, device)
        same = all(int(acc[thr_s][ds][k]) == sum(r["train"][k] for (d, _), r in per_s.items() if d == ds)
                   for ds in ("vfdb", "nsrdb") for k in R.SHOCK_KEYS)
        check("ShockableNet, training side: exactly shockable_report.continuous_section's counts", same,
              f"vfdb sustained {int(acc[thr_s]['vfdb']['sus_episodes'])}")
        check("both annotated VF stretches are sustained episodes",
              sum(r["train"]["sus_episodes"] for r in per_s.values()) == 2)
        hours = sum(acc[thr_s][ds]["hours"] for ds in ("vfdb", "nsrdb"))
        check("hours as the report counts them", abs(hours - sum(r["hours"] for r in per_s.values())) < 1e-9)

        nets = af.load_fold_models(w["rm"], device)
        fmap = af.fold_of_records(w["rm"] / "rhythm_oof.npz", w["cache"])
        same = True
        for (ds, name), f in fmap.items():
            r = loader.load_record(ds, name, raw)
            s = af.window_scores(nets[f], r.signal, device)
            c = af.count(s >= thr_a, af.truth_flags(r, len(s)), rule_a)
            same &= all(c[k] == per_a[(ds, name)]["train"][k] for k in R.AF_KEYS)
        check("RhythmNet, training side: exactly af_alarm_rate's counts", same)
        check("the 15-minute AF stretch is one episode of 6 min or more",
              per_a[("ltafdb", "00")]["train"]["long_episodes"] == 1)

        real_causal = R.causal_model_path
        R.causal_model_path = lambda x, fs_in: keep_model_path(x, fs_in)
        try:
            (same_s, _, _), _ = quiet(R.run_model, "shockable", w["sm"], w["cache"], raw, device,
                                      folder=tmp / "same")
            (same_a, _, _), _ = quiet(R.run_model, "rhythm", w["rm"], w["cache"], raw, device, folder=tmp / "same")
        finally:
            R.causal_model_path = real_causal
        alike = all(r["train"] == r["app"] and r["flipped"] == 0 and r["abs_dp_sum"] == 0
                    for r in list(same_s.values()) + list(same_a.values()))
        check("with the training filter on both sides, nothing changes: only the filter is compared", alike)

        print("\nGoing on after a stop\n")
        files = sorted((keep / "shockable").glob("*.json"))
        check("one kept result per recording", len(files) == 4 and len(list((keep / "rhythm").glob("*.json"))) == 2)
        calls = []
        real_both = R.both_signals

        def counting(*a, **k):
            calls.append(a[:2])
            return real_both(*a, **k)

        R.both_signals = counting
        try:
            (again, _, _), text = quiet(R.run_model, "shockable", w["sm"], w["cache"], raw, device, folder=keep)
            check("started again: nothing read again, the same results",
                  not calls and again == per_s and "(kept)" in text, f"{len(calls)} read")
            (keep / "shockable" / "vfdb__420.json").unlink()
            (keep / "shockable" / "nsrdb__16272.json").write_text("{", encoding="utf-8")
            (keep / "shockable" / "nsrdb__16265.part").write_text("half", encoding="utf-8")
            calls.clear()
            (again, _, _), _ = quiet(R.run_model, "shockable", w["sm"], w["cache"], raw, device, folder=keep)
            check("a missing and a broken result are made again, nothing else",
                  sorted(calls) == [("nsrdb", "16272"), ("vfdb", "420")] and again == per_s, str(sorted(calls)))
            real_decision = R.decision
            R.decision = lambda m: (real_decision(m)[0] + 0.01, real_decision(m)[1])
            calls.clear()
            try:
                quiet(R.run_model, "shockable", w["sm"], w["cache"], raw, device, folder=keep)
            finally:
                R.decision = real_decision
            check("another threshold: another signature, everything made again", len(calls) == 4)
            calls.clear()
            quiet(R.run_model, "shockable", w["sm"], w["cache"], raw, device, folder=keep)
            check("back to the app's threshold: made again once more (its results were replaced)", len(calls) == 4)
            calls.clear()
            quiet(R.run_model, "shockable", w["sm"], w["cache"], raw, device, fresh=True, folder=keep)
            check("--fresh: everything made again", len(calls) == 4)
            sig_before = R.signature("shockable", w["sm"], thr_s, rule_s)
            torch.manual_seed(5)
            from munji_ai.models.shockable_net import build as build_shock
            torch.save(build_shock().state_dict(), w["sm"] / "shockable_fold1.pt")
            check("other fold models: another signature",
                  R.signature("shockable", w["sm"], thr_s, rule_s) != sig_before)
        finally:
            R.both_signals = real_both

        print("\nThe whole run\n")
        out = tmp / "out.json"
        rc, text = quiet(R.main, ["--raw", str(raw), "--cache", str(w["cache"]), "--shock-models", str(w["sm"]),
                                  "--rhythm-models", str(w["rm"]), "--keep", str(tmp / "keep2"),
                                  "--out", str(out)])
        res = json.loads(out.read_text())
        check("runs end to end and writes its json", rc == 0 and "VERDICT:" in text and "verdict" in res)
        check("a fake world does not give back the chosen numbers: UNSURE, not judged",
              res["verdict"].startswith("UNSURE"), res["verdict"])
        check("both models reported, side by side",
              "ShockableNet" in text and "RhythmNet" in text and "training" in text and "app" in text)
        rc, text = quiet(R.main, ["--raw", str(raw), "--cache", str(w["cache"]), "--shock-models", str(w["sm"]),
                                  "--rhythm-models", str(w["rm"]), "--keep", str(tmp / "keep3"),
                                  "--out", str(out), "--max-records", "1", "--only", "rhythm"])
        res = json.loads(out.read_text())
        check("--max-records 1 --only rhythm: one recording per database, not judged",
              rc == 0 and res["verdict"].startswith("TRIAL") and "rhythm" in res and "shockable" not in res
              and len(list((tmp / "keep3" / "rhythm").glob("*.json"))) == 2, res["verdict"])

    print("\n" + ("ALL CHECKS PASSED" if ok else "FAILURES ABOVE"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
