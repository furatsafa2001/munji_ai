"""The rate alerts behind the gate and the size from 0.5 mV (experiments/rate_gate_eval.py), on fake data.

    python tests/test_rate_gate_eval.py
"""

import json
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))

import patient_size_eval as PS  # noqa: E402
import rate_gate_eval as E  # noqa: E402

from munji_ai import config as C  # noqa: E402

ok = True


def check(name, cond, detail=""):
    global ok
    ok = ok and bool(cond)
    print(f"  {'PASS' if cond else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))


def ecg(sec, fs, bpm=70.0, amp=1.0, seed=0):
    """Narrow beats (mV) and their sample indices."""
    n = int(sec * fs)
    tt = np.arange(n) / fs
    x = np.random.default_rng(seed).normal(0, 0.01, n)
    t, idx = 0.6, []
    while t < sec - 0.6:
        idx.append(int(round(t * fs)))
        x += amp * (np.exp(-0.5 * ((tt - t) / 0.012) ** 2) - 0.25 * np.exp(-0.5 * ((tt - t - 0.03) / 0.012) ** 2)
                    + 0.25 * np.exp(-0.5 * ((tt - t - 0.28) / 0.06) ** 2))
        t += 60.0 / bpm
    return x, np.array(idx)


def write_nsrdb(raw: Path, name: str, amp: float, sec: float = 300.0, fs: int = 250):
    import wfdb

    x, idx = ecg(sec, fs, amp=amp, seed=len(name))
    d = raw / "nsrdb"
    d.mkdir(parents=True, exist_ok=True)
    wfdb.wrsamp(name, fs=fs, units=["mV", "mV"], sig_name=["ECG1", "ECG2"], p_signal=np.stack([x, x], axis=1),
                fmt=["16", "16"], write_dir=str(d))
    wfdb.wrann(name, "atr", sample=idx, symbol=["N"] * len(idx), write_dir=str(d))


def summary(hr=0.99, caught=10, ref=12, false_24h=2.0, hours=100.0):
    return {"hours": hours, "hr": hr, "caught": caught, "ref": ref, "false": int(false_24h * hours / 24),
            "false_24h": false_24h, "gate_rejected": 0.05, "by_family": {}}


def fake_res(over=None):
    base = {"now": summary(), "size": summary(), "size05": summary(false_24h=1.0)}
    ds = {}
    for name in ("nsrdb", "icentia11k"):
        ds[name] = {f"{v}|{g}": dict(base[v]) for v in E.VERSIONS for g in E.GATES}
    for (name, key), changes in (over or {}).items():
        ds[name][key].update(changes)
    syn = {"pulses": {f"{v}|{pm}": [] for v in ("now", "size05") for pm in PS.PATIENT_MV},
           "standstill": {f"{v}|{pm}": [] for v in ("now", "size05") for pm in PS.PATIENT_MV}}
    return {"holter": {"datasets": ds, "records": {}}, "synthetic": syn}


def main() -> int:
    print("Which size each version passes\n")
    check("now never passes a size", E.ref_of("now", 1.2) is None)
    check("size passes it always", E.ref_of("size", 0.3) == 0.3 and E.ref_of("size", 1.2) == 1.2)
    check("size05 from 0.5 mV only (EC13's must-count line)",
          E.ref_of("size05", 0.49) is None and E.ref_of("size05", 0.5) == 0.5 and E.SIZE_FROM_MV == C.QRS_MUST_COUNT_MV)
    check("no template: no size in any version", all(E.ref_of(v, None) is None and E.ref_of(v, float("nan")) is None
                                                     for v in E.VERSIONS))
    try:
        E.ref_of("T", 1.0)
        check("an unknown version is refused", False)
    except ValueError:
        check("an unknown version is refused", True)

    print("\nFresh patients\n")
    first = [f"p{i:05d}_s00" for i in range(200)]
    old = E.run1_draw(first)
    pick = np.random.default_rng(0).choice(200, size=20, replace=False)
    check("run 1's draw is patient_size_eval's (seed 0, 20 patients)", old == {first[i] for i in pick})
    fresh = E.fresh_names(first, old, 60, 1)
    check("60 fresh patients, none of run 1's", len(fresh) == 60 and not (set(fresh) & old))
    check("in sorted order and the same every time", fresh == sorted(fresh) and fresh == E.fresh_names(first, old, 60, 1))
    check("no more than there are", len(E.fresh_names(first[:30], old, 60, 1)) == len(set(first[:30]) - old))
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "run1.json"
        p.write_text(json.dumps({"holter": {"records": {"icentia11k/p00007_s00": {}, "nsrdb/16265": {}}}}))
        check("run 1's records read from its results", E.run1_from_json(p) == {"p00007_s00"})
        check("no results file: nothing read", E.run1_from_json(Path(tmp) / "none.json") == set())

    print("\nSynthetic: pulses and standstill\n")
    syn = E.part_synthetic()
    check("standstill, patient 1.0 mV: asystole with size05 (as 'size' in run 1)",
          syn["standstill"]["size05|1.0"] == [], str(syn["standstill"]["size05|1.0"]))
    check("standstill, patient 1.0 mV: P waves counted by 'now'", syn["standstill"]["now|1.0"] == list(PS.P_WAVE_MV))
    check("patient 0.4 mV: size05 is 'now' exactly",
          syn["pulses"]["size05|0.4"] == syn["pulses"]["now|0.4"]
          and syn["standstill"]["size05|0.4"] == syn["standstill"]["now|0.4"])
    added = [p for pm in PS.PATIENT_MV for p in syn["pulses"][f"size05|{pm}"] if p not in syn["pulses"][f"now|{pm}"]]
    check("size05 never makes a pulse count that 'now' does not", not added, str(added))

    print("\nOne record, end to end\n")
    with tempfile.TemporaryDirectory() as tmp:
        raw = Path(tmp)
        write_nsrdb(raw, "90001", amp=1.0)
        write_nsrdb(raw, "90002", amp=0.3)
        ds, name, res, note = E.record_job(("nsrdb", "90001", raw, None))
        check("a record runs", res is not None, note)
        if res is not None:
            check("every version without the gate, none behind it",
                  set(res["acc"]) == {f"{v}|off" for v in E.VERSIONS})
            check("a patch-on size near the beats' size", res["size_mv"] is not None and 1.0 < res["size_mv"] < 1.5,
                  str(res["size_mv"]))
            check("1 mV: size05 runs as size", res["acc"]["size05|off"] == res["acc"]["size|off"])
            s = E.summarise(res["acc"]["now|off"])
            check("regular 70 bpm: rate within EC13 and no false alert", s["hr"] > 0.99 and s["false"] == 0,
                  f"hr {s['hr']:.3f}, false {s['false']}")
        ds, name, res, note = E.record_job(("nsrdb", "90002", raw, None))
        check("a small record runs", res is not None, note)
        if res is not None:
            check("under 0.5 mV: size05 runs as now", res["size_mv"] is not None and res["size_mv"] < 0.5
                  and res["acc"]["size05|off"] == res["acc"]["now|off"], str(res["size_mv"]))
        ds, name, res, note = E.record_job(("nsrdb", "99999", raw, None))
        check("a missing record is reported, not raised", res is None and note, note)
        jobs = [("nsrdb", n, raw, None) for n in ("90001", "90002", "99999")]
        one, two = E.run_jobs(jobs, 1, log=lambda s: None), E.run_jobs(jobs, 2, log=lambda s: None)
        check("2 workers give what 1 gives", one["datasets"] == two["datasets"] and len(two["notes"]) == 1,
              str(two["notes"]))
        try:
            import torch
        except ImportError:
            torch = None
            print("  SKIP  behind a gate (no torch)")
        if torch is not None:
            from munji_ai.models.quality_gate import build

            ck = raw / "gate.pt"
            torch.save({"state_dict": build().state_dict()}, ck)      # untrained: only the path is checked
            ds, name, res, note = E.record_job(("nsrdb", "90001", raw, ck))
            check("behind a gate: every version both ways", res is not None
                  and set(res["acc"]) == {f"{v}|{g}" for v in E.VERSIONS for g in E.GATES}, note)
            if res is not None:
                s_on = E.summarise(res["acc"]["now|on"])
                check("the gate's share of held windows is reported", 0.0 <= s_on["gate_rejected"] <= 1.0,
                      f"{s_on['gate_rejected']:.2f}")
                check("the same windows are scored with and without the gate (the gate only holds alerts)",
                      res["acc"]["now|on"]["hr_n"] == res["acc"]["now|off"]["hr_n"])
        per = {f"icentia11k/{k}": {"size_mv": s, "now|off": summary(hours=1.0, false_24h=24.0 * f),
                                   "now|on": summary(hours=1.0, false_24h=24.0 * f / 2)}
               for k, s, f in (("a", 0.3, 10), ("b", 0.7, 2), ("c", 1.4, 1), ("d", None, 0))}
        rows = E.by_size(per)
        check("false alerts per hour by size group, with and without the gate",
              [r["patients"] for r in rows] == [1, 1, 1, 1] and rows[0]["off"]["per_hour"] == 10
              and rows[0]["on"]["per_hour"] == 5, str([(r["group"], r["off"]["per_hour"]) for r in rows]))

    print("\nBar S5\n")
    lines, d = E.judge(fake_res(), full=True)
    check("no harm everywhere, fewer false alerts behind the gate: PASS", d["size05"] is True, lines[-1])
    lines, d = E.judge(fake_res(), full=False)
    check("a quick look is not judged", d["size05"] is None and "not judged" in lines[-1])
    lines, d = E.judge(fake_res({("icentia11k", "size05|on"): {"caught": 9}}), full=True)
    check("one alert lost behind the gate: FAIL", d["size05"] is False)
    lines, d = E.judge(fake_res({("nsrdb", "size05|off"): {"hr": 0.98}}), full=True)
    check("rate within EC13 down 1 point: FAIL", d["size05"] is False)
    lines, d = E.judge(fake_res({("nsrdb", "size05|on"): {"false_24h": 2.2}}), full=True)
    check("0.2 more false alerts per 24 h: FAIL", d["size05"] is False)
    lines, d = E.judge(fake_res({("icentia11k", "size05|on"): {"false_24h": 2.0}}), full=True)
    check("no fewer false alerts behind the gate: FAIL (nothing to gain)", d["size05"] is False)
    r = fake_res()
    r["synthetic"]["standstill"]["size05|1.0"] = [0.3]
    lines, d = E.judge(r, full=True)
    check("standstill read as a rate: FAIL", d["size05"] is False)
    r = fake_res()
    for name in ("nsrdb", "icentia11k"):
        for v in E.VERSIONS:
            del r["holter"]["datasets"][name][f"{v}|on"]
    lines, d = E.judge(r, full=True)
    check("no gate run: not judged", d["size05"] is None and "missing" in lines[-1])

    print("\n" + ("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
