"""The rate-failure sorting (experiments/pacemaker_why.py), on fake records.

    python tests/test_pacemaker_why.py
"""

import json
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import pacemaker_why as W  # noqa: E402
import test_notch_sign as TN  # noqa: E402

ok = True
FS = 250


def check(name, cond, detail=""):
    global ok
    ok = ok and bool(cond)
    print(f"  {'PASS' if cond else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))


def beats_at(times, sec):
    """Narrow beats at the given times (s), with P and T waves."""
    n = int(sec * FS)
    tt = np.arange(n) / FS
    x = np.zeros(n)
    for t in times:
        x += (TN.g(tt, t - 0.16, 0.025, 0.12) + TN.g(tt, t - 0.025, 0.008, -0.15) + TN.g(tt, t, 0.010, 1.0)
              + TN.g(tt, t + 0.025, 0.010, -0.25) + TN.g(tt, t + 0.28, 0.06, 0.3))
    return x + np.random.default_rng(0).normal(0, 0.01, n)


def main() -> int:
    print("Sorting\n")
    nan = float("nan")
    check("no rate", W.classify(nan, nan, 70, 0, 12) == "no rate")
    check("extra beats: 2 over the reference count", W.classify(140, 140, 70, 24, 12) == "extra beats")
    check("missed beats: 2 under", W.classify(35, 35, 70, 6, 12) == "missed beats")
    check("averaging: count right, mean RR right", W.classify(100, 78, 78, 12, 12) == "averaging")
    check("other: count right, even the mean wrong", W.classify(100, 100, 78, 12, 12) == "other")
    check("one beat off is still a right count", W.classify(100, 78, 78, 13, 12) == "averaging")
    check("no count: by the mean rate", W.classify(100, 78, 78, 12, nan) == "averaging"
          and W.classify(140, 140, 70, 24, nan) == "extra beats" and W.classify(35, 35, 70, 6, nan) == "missed beats")
    check("references unsure only past EC13", W.unsure(70, 100) and not W.unsure(70, 73) and not W.unsure(nan, 70))

    with tempfile.TemporaryDirectory() as td:
        import wfdb

        raw = Path(td)
        p = raw / "ptbxl"
        (p / "records500").mkdir(parents=True)
        (raw / "ptbxl_plus" / "features").mkdir(parents=True)
        uneven = []
        t = 0.5
        for k in range(12):
            uneven.append(t)
            t += (0.6, 0.6, 1.2)[k % 3]
        cases = {                                      # ecg_id: (beats, paced, codes, 12SL rate, count, Uni-G rate)
            1: (None, True, "PACE", 70.0, 12, 70.0),
            2: (None, True, "PACE", 140.0, 23, 140.0),     # we see half: missed
            3: (None, True, "PACE", 35.0, 6, 35.0),        # we see double: extra
            4: (None, True, "PACE", 100.0, None, 70.0),    # no count; Uni-G disagrees with 12SL
            5: (uneven, True, "PACE", 60 / np.mean(np.diff(uneven)), 12, 79.0),   # median not mean
            6: (None, False, "NORM", 70.0, 12, 70.0),
            7: (None, False, "AFIB", 70.0, 12, 70.0),
        }
        rows = ["ecg_id,patient_id,strat_fold,scp_codes,pacemaker,filename_hr"]
        f12, fug = ["ecg_id,RR_Mean_Global,HR_Ventr_Global,QRS_Count_Global"], ["ecg_id,HR_Ventr_Global"]
        res = {"paced": [], "unpaced": []}
        for i, (bt, paced, code, rate, cnt, ug) in cases.items():
            y = beats_at(bt, 10) if bt is not None else TN.sinus(10, bpm=70, seed=i)[0]
            wfdb.wrsamp(f"r{i}", fs=500, units=["mV"], sig_name=["V5"], p_signal=np.repeat(y, 2)[:, None],
                        fmt=["16"], adc_gain=[1000.0], baseline=[0], write_dir=str(p / "records500"))
            rows.append(f"{i},{i},1,\"{{'{code}': 100.0}}\",{'ja' if paced else ''},records500/r{i}")
            f12.append(f"{i},{60000 / rate:.3f},{rate:.1f},{'' if cnt is None else cnt}")
            fug.append(f"{i},{ug:.1f}")
            m = W.measure(str(p / "records500" / f"r{i}"))
            res["paced" if paced else "unpaced"].append({"ecg_id": i, "fold": 1, "ref_bpm": rate, "eng_bpm": m["med"],
                                                         "ok": W.PT.ec13_ok(m["med"], rate)})
        (p / "ptbxl_database.csv").write_text("\n".join(rows) + "\n")
        (raw / "ptbxl_plus" / "features" / "12sl_features.csv").write_text("\n".join(f12) + "\n")
        (raw / "ptbxl_plus" / "features" / "unig_features.csv").write_text("\n".join(fug) + "\n")
        test = {"parts": [{"part": "ptbxl", "rows": res}]}

        print("\nPTB-XL, fake records\n")
        lines, out, looks = W.ptbxl(raw, test, 8)
        why = {r["ecg_id"]: r["why"] for r in out["paced"]}
        check("record 1 right", why[1] == "", str(why))
        check("record 2: missed beats", why[2] == "missed beats", str(why))
        check("record 3: extra beats", why[3] == "extra beats", str(why))
        check("record 4: no count, the mean rate below 12SL's: missed; and the references differ",
              why[4] == "missed beats" and next(r for r in out["paced"] if r["ecg_id"] == 4)["unsure"], str(why))
        check("record 5: uneven rhythm, the median off, the mean right: averaging", why[5] == "averaging",
              str(next(r for r in out["paced"] if r["ecg_id"] == 5)))
        check("measured the same as the test", all(r["same_as_test"] for g in out for r in out[g]))
        check("AF read from the statements", [r["af"] for r in out["unpaced"]] == [False, True])
        check("the 4 wrong paced records kept for the picture", len(looks) == 4, str(len(looks)))
        print("\n".join("    " + ln for ln in lines))
        check("picture written", W.plot_ptbxl(looks, raw / "why.png") and (raw / "why.png").exists())

        print("\nSDDB 32, a fake tape: 6 min unpaced, the arrest, 6 min paced\n")
        import test_pacemaker_test as TP

        x1, t1 = TN.sinus(360, bpm=72, seed=3)
        x2, t2 = TP.paced_ecg(360, bpm=70)
        d = raw / "sddb"
        d.mkdir()
        wfdb.wrsamp("32", fs=FS, units=["mV"], sig_name=["ECG"], p_signal=np.r_[x1, x2][:, None], fmt=["16"],
                    adc_gain=[1000.0], baseline=[0], write_dir=str(d))
        wfdb.wrann("32", "atr", (np.r_[t1, t2 + 360] * FS).astype(np.int64), ["N"] * len(t1) + ["/"] * len(t2),
                   write_dir=str(d))
        lines, strips = W.sddb32(raw, onset=360.0)
        print("\n".join("    " + ln for ln in lines))
        check("paced minutes: none before, 6 after", "0 before the arrest, 6 after" in lines[1], lines[1])
        check("three strips from the paced stretch (no hour before on a 12 min tape)",
              [s["label"] for s in strips] == ["first paced minute after", "middle", "last"])
        check("the engine's rate on them about 70", all(abs(s["engine_bpm"] - 70) < 7 for s in strips),
              str([round(s["engine_bpm"]) for s in strips]))
        check("strips pictured", W.plot_strips(strips, raw / "s.png"))
        json.dumps([{k: v for k, v in s.items() if k not in ("y", "beats")} for s in strips], default=float)

    print("\n" + ("ALL CHECKS PASSED" if ok else "FAILURES ABOVE"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
