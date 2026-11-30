"""The four-version comparison (experiments/patient_size_eval.py), on fake data.

    python tests/test_patient_size_eval.py
"""

import json
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import patient_size_eval as E  # noqa: E402
import test_notch_sign as TN  # noqa: E402

from munji_ai import config as C  # noqa: E402

ok = True


def check(name, cond, detail=""):
    global ok
    ok = ok and bool(cond)
    print(f"  {'PASS' if cond else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))


def beats(sec, fs, bpm=70.0, amp=1.0, seed=0, stop=None):
    """Narrow beats at fs (mV), and their sample indices; none after stop (s)."""
    n = int(sec * fs)
    tt = np.arange(n) / fs
    x = np.random.default_rng(seed).normal(0, 0.01, n)
    t, out = 0.6, []
    while t < sec - 0.6 and (stop is None or t < stop):
        out.append(int(t * fs))
        x += amp * (TN.g(tt, t, 0.012, 1.0) + TN.g(tt, t + 0.03, 0.012, -0.25) + TN.g(tt, t + 0.28, 0.06, 0.25))
        t += 60.0 / bpm
    return x, np.array(out)


def main() -> int:
    from munji_ai.rules import qrs_detect as Q

    print("Versions and pulses\n")
    check("four versions: now, T, size, T+size", list(E.VERSIONS) == ["now", "T", "size", "T+size"]
          and E.VERSIONS["now"] == (False, False))
    before = Q.T_WAVE_CHECK
    with E.t_wave(not before):
        check("the T-wave switch sets the detector's flag", Q.T_WAVE_CHECK is (not before))
    check("... and puts it back", Q.T_WAVE_CHECK is before)
    y = E.pulse_window(20, 1.0)
    check("a pulse window: 40 s at 250 Hz", len(y) == int(C.RULES_WINDOW_SEC * 250))
    pu = E.part_pulses()
    adds = [p for pm in E.PATIENT_MV for p in pu["pulses"][f"size|{pm}"] if p not in pu["pulses"][f"now|{pm}"]]
    check("the patient's size never makes a pulse count that 'now' does not", not adds, str(adds))
    check("standstill: P waves counted by 'now', not by 'size' (patient 1 mV)",
          pu["standstill"]["now|1.0"] == list(E.P_WAVE_MV) and pu["standstill"]["size|1.0"] == [])

    with tempfile.TemporaryDirectory() as td:
        import wfdb

        raw = Path(td)
        print("\nPTB-XL, fake records\n")
        p = raw / "ptbxl"
        (p / "records500").mkdir(parents=True)
        (raw / "ptbxl_plus" / "features").mkdir(parents=True)
        rows, feats = ["ecg_id,patient_id,strat_fold,scp_codes,pacemaker,filename_hr"], ["ecg_id,RR_Mean_Global"]
        for i in range(1, 7):
            x, _ = TN.sinus(10, bpm=70, seed=i)
            wfdb.wrsamp(f"r{i}", fs=500, units=["mV"], sig_name=["V5"], p_signal=np.repeat(x, 2)[:, None],
                        fmt=["16"], adc_gain=[1000.0], baseline=[0], write_dir=str(p / "records500"))
            code, pm = ("{'PACE': 100.0}", "ja") if i <= 3 else ("{'NORM': 100.0}", "")
            rows.append(f"{i},{i},{1 if i % 2 else 9},\"{code}\",{pm},records500/r{i}")
            feats.append(f"{i},{60000 / 70:.1f}")
        (p / "ptbxl_database.csv").write_text("\n".join(rows) + "\n")
        (raw / "ptbxl_plus" / "features" / "12sl_features.csv").write_text("\n".join(feats) + "\n")
        pr = E.part_ptbxl(raw)
        ps = E.ptbxl_summary(pr)
        check("3 paced, 3 unpaced, no errors", ps["errors"] == {"paced": 0, "unpaced": 0}
              and ps["now"]["n_paced"] == 3 and ps["now"]["n_unpaced"] == 3, str(ps["errors"]))
        check("every version right on these clean records", all(ps[v]["paced_right"] == 3
                                                                and ps[v]["unpaced_right"] == 3 for v in E.VERSIONS))
        check("a size was read for the paced records", ps["paced_with_size"] == 3, str(ps["paced_with_size"]))

        print("\nHolter, a fake NSRDB record (128 Hz, 30 min)\n")
        d = raw / "nsrdb"
        d.mkdir()
        x, smp = beats(1800, 128, bpm=72, seed=3)
        wfdb.wrsamp("16000", fs=128, units=["mV"], sig_name=["ECG1"], p_signal=x[:, None], fmt=["16"],
                    adc_gain=[1000.0], baseline=[0], write_dir=str(d))
        wfdb.wrann("16000", "atr", smp, ["N"] * len(smp), write_dir=str(d))
        man = {"nsrdb/16000": {"dataset": "nsrdb", "record": "16000", "patient": "16000", "split": "train"}}
        (raw / "splits.json").write_text(json.dumps(man))
        jobs = E.holter_records(raw, -1, 20, 0, raw / "splits.json")
        check("records from the splits file, train and val only", jobs == [("nsrdb", "16000", raw)], str(jobs))
        h = E.part_holter(jobs, workers=1, log=lambda s: None)
        s = h["datasets"]["nsrdb"]
        check("all four versions run, heart rate right on a clean record",
              all(s[v]["hr"] > 0.99 for v in E.VERSIONS) and not h["notes"],
              str({v: round(s[v]["hr"], 4) for v in E.VERSIONS}) + str(h["notes"]))
        check("a patient size was read on the first 30 min",
              abs((h["records"]["nsrdb/16000"]["size_mv"] or 0) - 1.2) < 0.4, str(h["records"]["nsrdb/16000"]["size_mv"]))
        check("no false alerts on a clean 72 bpm record", all(s[v]["false"] == 0 for v in E.VERSIONS))

        print("\nCinC 2015, two fake alarms\n")
        cd = raw / "challenge"
        cd.mkdir()
        x, _ = beats(300, 250, bpm=75, seed=4, stop=290)                # true asystole: beats stop 10 s before
        y, _ = beats(300, 250, bpm=75, seed=5)                          # false bradycardia: a normal rhythm
        wfdb.wrsamp("a100s", fs=250, units=["mV", "mV"], sig_name=["II", "V"], p_signal=np.c_[x, x], fmt=["16", "16"],
                    adc_gain=[1000.0, 1000.0], baseline=[0, 0], write_dir=str(cd), comments=["Asystole", "True alarm"])
        wfdb.wrsamp("b200s", fs=250, units=["mV", "mV"], sig_name=["II", "V"], p_signal=np.c_[y, y], fmt=["16", "16"],
                    adc_gain=[1000.0, 1000.0], baseline=[0, 0], write_dir=str(cd),
                    comments=["Bradycardia", "False alarm"])
        ch = E.part_challenge(cd)
        check("the true asystole raised in every version", all(ch[v]["asystole"]["raised_on_true"] == 1
                                                               for v in E.VERSIONS), str(ch["now"]["asystole"]))
        check("the false bradycardia raised in none", all(ch[v]["bradycardia"]["raised_on_false"] == 0
                                                          for v in E.VERSIONS), str(ch["now"]["bradycardia"]))

        print("\nThe bars\n")
        res = {"pulses": pu, "ptbxl_summary": ps, "holter": h, "challenge": ch}
        lines, dec = E.judge(res)
        print("\n".join("    " + ln for ln in lines))
        check("nothing worse anywhere: the T-wave check stays on, the size is adopted, 'T+size' kept",
              dec == {"t_wave_check": True, "patient_size": True, "version": "T+size", "p1": True}, str(dec))
        bad = json.loads(json.dumps(res, default=float))
        bad["holter"]["datasets"]["nsrdb"]["T"]["caught"] -= 1
        bad["challenge"]["T"]["asystole"]["raised_on_true"] -= 1
        lines, dec = E.judge(bad)
        check("a lost alert under 'T' fails bar T: the check goes back off, and the size is judged against 'now'",
              dec["t_wave_check"] is False and dec["version"] == "size", str(dec))
        bad = json.loads(json.dumps(res, default=float))
        bad["holter"]["datasets"]["nsrdb"]["T+size"]["false_24h"] += 0.2
        lines, dec = E.judge(bad)
        check("0.2 more false alerts per 24 h under 'T+size' fails bar S", dec["patient_size"] is False
              and dec["version"] == "T", str(dec))

    print("\n" + ("ALL CHECKS PASSED" if ok else "FAILURES ABOVE"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
