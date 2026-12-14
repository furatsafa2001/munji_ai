"""Checks experiments/filter_window_eval.py on the small fake world of tests/test_filter_path_eval.py.

Fake vfdb, nsrdb and ltafdb recordings, matching caches and out-of-fold files, untrained fold models, all in a
temporary folder. Nothing in the repo is read or written but the code and the two exports.

    python tests/test_filter_window_eval.py
"""

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from scipy import signal as sig

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "experiments", ROOT / "tests"):
    sys.path.insert(0, str(p))

import filter_path_eval as R  # noqa: E402
import filter_window_eval as W  # noqa: E402
import test_filter_path_eval as T  # noqa: E402
from munji_ai import config as C  # noqa: E402
from munji_ai.data import loader  # noqa: E402
from munji_ai.data import preprocess as pp  # noqa: E402

ok = True


def check(name, cond, detail=""):
    global ok
    ok = ok and bool(cond)
    print(f"  {'PASS' if cond else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))


def gain(x_in, x_out, fs, skip_s):
    k = int(skip_s * fs)
    return float(np.sqrt(np.mean(x_out[k:] ** 2) / np.mean(x_in[k:] ** 2)))


def main() -> int:
    print("Settings\n")
    check("look-aheads tried: 2 and 4 s", W.LOOKS == (2.0, 4.0))
    check("the chip column's high-pass is 1 / (2 pi 450 kOhm 1 uF)",
          abs(W.CHIP_HZ - 1 / (2 * np.pi * 450e3 * 1e-6)) < 0.005, f"{1 / (2 * np.pi * 450e3 * 1e-6):.3f} Hz")
    check("the reference is yesterday's training column",
          W.REFERENCE == {"sustained": (83, 83), "shock_per_day": 0.14, "af_long": (180, 187),
                          "af_nsrdb_per_day": 0.11})
    check("every file the signature reads is there", all((ROOT / p).exists() for p in W.CODE))
    check("the counting and the recordings are filter_path_eval's own",
          W.R is R and W.R.DATASETS == {"shockable": R.SHOCK_ARREST + R.SHOCK_DAYS,
                                        "rhythm": R.AF_NO_AF + R.AF_EPISODES})

    print("\nThe chip's front end\n")
    fs = C.TARGET_FS
    t = np.arange(120 * fs) / fs
    level = W.chip_front(np.full(500, 0.7), W.CHIP_HZ)
    check("a steady level gives zero from the start (steady state)", np.max(np.abs(level)) < 1e-12)
    g5 = gain(np.sin(2 * np.pi * 5 * t), W.chip_front(np.sin(2 * np.pi * 5 * t), W.CHIP_HZ), fs, 20)
    g005 = gain(np.sin(2 * np.pi * 0.05 * t), W.chip_front(np.sin(2 * np.pi * 0.05 * t), W.CHIP_HZ), fs, 60)
    check("5 Hz passes (gain over 0.99), 0.05 Hz is cut (under 0.2)", g5 > 0.99 and g005 < 0.2,
          f"{g5:.3f}, {g005:.3f}")
    s05 = np.sin(2 * np.pi * 0.5 * t)
    g1, g2 = gain(s05, W.chip_front(s05, W.CHIP_HZ), fs, 20), gain(s05, W.chip_front(s05, W.CHIP_HZ, dhpf=True), fs, 20)
    check("with the digital high-pass on, 0.5 Hz is cut more", g2 < g1, f"{g1:.3f} -> {g2:.3f}")

    print("\nThe verdict\n")
    side_s = {"arrest": {"sus_caught": 83, "sus_episodes": 83}, "days": {"false": 14, "hours": 2400.0}}
    side_a = {"noaf": {"false": 2, "hours": 436.4}, "ep": {"long_caught": 180, "long_episodes": 187}}
    good_s = {k: json.loads(json.dumps(side_s)) for k in ("train", "w2", "w4", "chip")}
    good_a = {k: json.loads(json.dumps(side_a)) for k in ("train", "w2", "w4", "chip")}

    def edit(d, key, part, **kv):
        out = json.loads(json.dumps(d))
        out[key][part].update(kv)
        return out

    check("everything as yesterday's training column: PASS at the shorter look-ahead",
          W.judge(good_s, good_a)[1] == "PASS: look-ahead 2 s", W.judge(good_s, good_a)[1])
    v = W.judge(edit(good_s, "w2", "days", false=30), good_a)[1]
    check("2 s over 0.29 a patient-day, 4 s within: PASS at 4 s", v == "PASS: look-ahead 4 s", v)
    v = W.judge(edit(edit(good_s, "w2", "days", false=30), "w4", "arrest", sus_caught=82),
                edit(good_a, "w4", "noaf", false=3))[1]
    check("neither meets every bar: FAIL, with each look-ahead's failing bars",
          v == "FAIL: 2 s S2; 4 s S1, R2", v)
    v = W.judge(edit(edit(good_s, "chip", "days", false=99), "chip", "arrest", sus_caught=1), good_a)[1]
    check("the chip column is reported, never judged", v == "PASS: look-ahead 2 s", v)
    v = W.judge(good_s, edit(good_a, "train", "ep", long_caught=69, long_episodes=76))[1]
    check("the training filter not giving back 180 of 187: UNSURE", v.startswith("UNSURE"), v)
    v = W.judge(edit(good_s, "train", "days", false=30), good_a)[1]
    check("the training filter not giving back 0.14 a patient-day: UNSURE", v.startswith("UNSURE"), v)
    v = W.judge(edit(edit(good_s, "w2", "arrest", sus_episodes=0, sus_caught=0), "w4", "arrest", sus_episodes=0,
                     sus_caught=0), good_a)[1]
    check("a bar with nothing to judge at every look-ahead: UNSURE", v.startswith("UNSURE"), v)
    check("a quick try is not judged", W.judge(good_s, good_a, trial=True)[1].startswith("TRIAL"))
    rows, v = W.judge(good_s, None)
    check("one model only: its own checks and bars", v == "PASS: look-ahead 2 s"
          and sum(r[0] == "check" for r in rows) == 2 and sum(r[0] == "bar" for r in rows) == 4, v)
    rows, v = W.judge({k: good_s[k] for k in ("train", "w2", "w4")}, {k: good_a[k] for k in ("train", "w2", "w4")})
    check("no chip column: no chip rows", v.startswith("PASS") and not any(r[0] == "chip" for r in rows))

    print("\nOn a fake world\n")
    device = torch.device("cpu")
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        tmp = Path(tmp)
        w = T.fake_world(tmp)
        raw = w["raw"]

        keep_mp = pp.model_path
        rec, x, fs_in = W.read("nsrdb", "16265", raw)
        check("the record is load_record's own (training filter)",
              np.array_equal(rec.signal, loader.load_record("nsrdb", "16265", raw).signal))
        check("the raw samples are what load_record filtered", fs_in == 128
              and np.array_equal(pp.model_path(x, fs_in), rec.signal))
        check("model_path is put back", pp.model_path is keep_mp)

        keep = tmp / "keep"
        (per_s, thr_s, rule_s), _ = T.quiet(W.run_model, "shockable", w["sm"], w["cache"], raw, device, folder=keep)
        (per_a, thr_a, rule_a), _ = T.quiet(W.run_model, "rhythm", w["rm"], w["cache"], raw, device, folder=keep)
        check("every recording of the out-of-fold files scored",
              sorted(per_s) == [("nsrdb", "16265"), ("nsrdb", "16272"), ("vfdb", "418"), ("vfdb", "419")]
              and sorted(per_a) == [("ltafdb", "00"), ("nsrdb", "16265")])
        check("each recording: the two look-aheads and the chip column",
              all(list(r["variants"]) == ["w2", "w4", "chip"] for r in list(per_s.values()) + list(per_a.values())))

        (old_s, _, _), _ = T.quiet(R.run_model, "shockable", w["sm"], w["cache"], raw, device, folder=tmp / "old")
        (old_a, _, _), _ = T.quiet(R.run_model, "rhythm", w["rm"], w["cache"], raw, device, folder=tmp / "old")
        check("the training side is filter_path_eval's, recording by recording",
              all(per_s[k]["train"] == old_s[k]["train"] for k in per_s)
              and all(per_a[k]["train"] == old_a[k]["train"] for k in per_a))

        check("the windowed signals are near the whole-recording cascade, the 4 s one nearer",
              all(r2["variants"]["w4"]["rms_uv"] <= r2["variants"]["w2"]["rms_uv"]
                  for r2 in list(per_s.values()) + list(per_a.values())),
              ", ".join(f"{k[1]} {v['variants']['w2']['rms_uv']:.2f}/{v['variants']['w4']['rms_uv']:.2f} uV"
                        for k, v in per_a.items()))

        (inf_a, _, _), _ = T.quiet(W.run_model, "rhythm", w["rm"], w["cache"], raw, device, looks=(1e6,),
                                   chip_hz=0.0, folder=tmp / "inf")
        check("with the whole recording ahead: no distance at all from the cascade",
              all(v["variants"]["w1e+06"]["rms_uv"] == 0.0 and v["variants"]["w1e+06"]["max_uv"] == 0.0
                  for v in inf_a.values()))

        real_w, real_chip = W.windowed_model_path, W.chip_front
        W.windowed_model_path = lambda xx, f, look, **k: pp.model_path(xx, f)
        W.chip_front = lambda xx, hz, dhpf=False: xx
        try:
            (same_s, _, _), _ = T.quiet(W.run_model, "shockable", w["sm"], w["cache"], raw, device,
                                        folder=tmp / "same")
            (same_a, _, _), _ = T.quiet(W.run_model, "rhythm", w["rm"], w["cache"], raw, device, folder=tmp / "same")
        finally:
            W.windowed_model_path, W.chip_front = real_w, real_chip
        alike = all({m: v for m, v in r2["variants"][k].items() if m not in W.STATS} == r2["train"]
                    and r2["variants"][k]["flipped"] == 0 and r2["variants"][k]["abs_dp_sum"] == 0
                    for r2 in list(same_s.values()) + list(same_a.values()) for k in r2["variants"])
        check("with the training filter in every column, nothing changes: only the filter is compared", alike)

        t_s, t_a = W.totals_shock(per_s), W.totals_af(per_a)
        check("totals for the training side and each column",
              set(t_s) == {"train", "w2", "w4", "chip"} and set(t_a) == {"train", "w2", "w4", "chip"})
        check("totals hold counts only (no signal distances added up)",
              "rms_uv" not in t_s["w2"]["days"] and "flipped" not in t_a["w4"]["noaf"])

        print("\nGoing on after a stop\n")
        calls = []
        real_read = W.read

        def counting(*a, **k):
            calls.append(a[:2])
            return real_read(*a, **k)

        W.read = counting
        try:
            (again, _, _), text = T.quiet(W.run_model, "shockable", w["sm"], w["cache"], raw, device, folder=keep)
            check("started again: nothing read again, the same results",
                  not calls and again == per_s and "(kept)" in text, f"{len(calls)} read")
            (keep / "shockable" / "vfdb__418.json").unlink()
            calls.clear()
            (again, _, _), _ = T.quiet(W.run_model, "shockable", w["sm"], w["cache"], raw, device, folder=keep)
            check("a missing result is made again, nothing else", calls == [("vfdb", "418")] and again == per_s,
                  str(calls))
            calls.clear()
            T.quiet(W.run_model, "shockable", w["sm"], w["cache"], raw, device, looks=(2.0, 3.0), folder=keep)
            check("other look-aheads: another signature, everything made again", len(calls) == 4)
            calls.clear()
            T.quiet(W.run_model, "shockable", w["sm"], w["cache"], raw, device, chip_hz=0.5, folder=keep)
            check("another chip high-pass: another signature", len(calls) == 4)
            calls.clear()
            T.quiet(W.run_model, "shockable", w["sm"], w["cache"], raw, device, dhpf=True, folder=keep)
            check("the digital high-pass on: another signature", len(calls) == 4)
            calls.clear()
            T.quiet(W.run_model, "shockable", w["sm"], w["cache"], raw, device, fresh=True, folder=keep)
            check("--fresh: everything made again", len(calls) == 4)
        finally:
            W.read = real_read

        print("\nThe whole run\n")
        out = tmp / "out.json"
        rc, text = T.quiet(W.main, ["--raw", str(raw), "--cache", str(w["cache"]), "--shock-models", str(w["sm"]),
                                    "--rhythm-models", str(w["rm"]), "--keep", str(tmp / "keep2"), "--out", str(out)])
        res = json.loads(out.read_text())
        check("runs end to end and writes its json", rc == 0 and "VERDICT:" in text and "verdict" in res
              and res["looks"] == [2.0, 4.0])
        check("a fake world does not give back yesterday's numbers: UNSURE, not judged",
              res["verdict"].startswith("UNSURE"), res["verdict"])
        check("both models reported, with each column", "ShockableNet" in text and "RhythmNet" in text
              and "training" in text and "2 s" in text and "4 s" in text and "chip" in text)
        check("the delay of each look-ahead is printed", "final 2 to 2.5 s after it arrives" in text
              and "final 4 to 4.5 s after it arrives" in text)
        rc, text = T.quiet(W.main, ["--raw", str(raw), "--cache", str(w["cache"]), "--shock-models", str(w["sm"]),
                                    "--rhythm-models", str(w["rm"]), "--keep", str(tmp / "keep3"), "--out", str(out),
                                    "--max-records", "1", "--only", "rhythm", "--chip-hz", "0"])
        res = json.loads(out.read_text())
        check("--max-records 1 --only rhythm --chip-hz 0: one recording per database, no chip column, not judged",
              rc == 0 and res["verdict"].startswith("TRIAL") and "rhythm" in res and "shockable" not in res
              and "chip" not in res["rhythm"]["totals"]
              and len(list((tmp / "keep3" / "rhythm").glob("*.json"))) == 2, res["verdict"])

        x = np.random.default_rng(0).normal(0, 1, 30 * 250)
        check("the full cascade the distances use is the filter with the whole recording ahead",
              np.array_equal(sig.sosfiltfilt(W.app_sos(), x, padlen=0), W.windowed_model_path(x, 250, 31.0)))

    print("\n" + ("ALL CHECKS PASSED" if ok else "FAILURES ABOVE"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
