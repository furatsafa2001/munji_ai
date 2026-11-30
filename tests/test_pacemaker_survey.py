"""The pacemaker survey (experiments/pacemaker_survey.py) on small fake WFDB files.

    python tests/test_pacemaker_survey.py
"""

import json
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))

import pacemaker_survey as P  # noqa: E402
import sddb_slow_vt_survey as SD  # noqa: E402

ok = True
FS = 250


def check(name, cond, detail=""):
    global ok
    ok = ok and bool(cond)
    print(f"  {'PASS' if cond else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))


def fake(dirpath: Path, name: str, minutes_: int, symbols, ext="atr", aux=None, rhythm_only=False):
    """A one-channel record with beats every 0.8 s carrying the given symbols
    (a function of the beat time), or rhythm marks only."""
    import wfdb

    dirpath.mkdir(parents=True, exist_ok=True)
    n = minutes_ * 60 * FS
    sig = 0.5 * np.sin(2 * np.pi * 1.25 * np.arange(n) / FS)[:, None]   # not constant: older wfdb cannot
    wfdb.wrsamp(name, fs=FS, units=["mV"], sig_name=["ECG"], p_signal=sig,   # size a flat signal
                fmt=["16"], adc_gain=[1000.0], baseline=[0], write_dir=str(dirpath))
    if rhythm_only:
        smp = np.array([a[0] for a in aux], dtype=np.int64)
        wfdb.wrann(name, ext, smp, ["+"] * len(smp), aux_note=[a[1] for a in aux], write_dir=str(dirpath))
        return
    t = np.arange(0.4, minutes_ * 60 - 0.5, 0.8)
    sym = [symbols(x) for x in t]
    wfdb.wrann(name, ext, (t * FS).astype(np.int64), sym, write_dir=str(dirpath))


def main() -> int:
    print("Minutes\n")
    t = np.arange(0.4, 300, 0.8)
    sym = np.array(["/" if x < 120 else ("N" if x >= 180 else ("/" if int(x / 0.8) % 2 else "N")) for x in t])
    m = P.minutes(t, sym)
    check("2 minutes all paced, 1 half paced (mixed), 2 normal", m == {"paced": 2, "mixed": 1}, str(m))
    m = P.minutes(t, sym, skip=(60.0, 120.0))
    check("a minute inside a skipped stretch is counted apart", m == {"paced": 1, "paced_excerpt": 1, "mixed": 1},
          str(m))

    with tempfile.TemporaryDirectory() as td:
        raw = Path(td)
        print("\nBeat-annotated sets\n")
        fake(raw / "svdb", "800", 5, lambda x: "/" if x < 180 else "N")
        fake(raw / "svdb", "801", 5, lambda x: "N")
        from munji_ai.data import splits as S
        keep_sets, keep_assign = P.BEAT_SETS, S.assign
        P.BEAT_SETS = ("svdb",)
        S.assign = lambda pid, fractions=None: "train"
        try:
            rows = P.survey_beat_sets(raw)
        finally:
            P.BEAT_SETS, S.assign = keep_sets, keep_assign
        check("a record with paced beats is listed, one without is not", [r["record"] for r in rows] == ["800"], str(rows))
        check("... 3 paced minutes", rows and rows[0].get("paced") == 3 and rows[0]["paced_beats"] > 200, str(rows))

        print("\nSDDB, only the safe tapes\n")
        fake(raw / "sddb", "40", 10, lambda x: "/" if x < 300 else "N", ext="ari")
        fake(raw / "sddb", "42", 10, lambda x: "/")
        mp = {"sddb": {"40": {"vfdb": ["418"]}, "42": {"vfdb": []}},
              "vfdb": {"418": {"start": 60.0}}}
        mf = raw / "map.json"
        mf.write_text(json.dumps(mp))
        rows, note = P.survey_sddb(raw, mf)
        check("only the tape matched to a VFDB training record is read", [r["record"] for r in rows] == ["40"]
              and "1 of 2" in note, note)
        r = rows[0] if rows else {}
        check("... paced minutes outside the VFDB excerpt counted apart from those inside",
              r.get("paced", 0) + r.get("paced_excerpt", 0) == 5 and r.get("paced_excerpt", 0) == 4, str(r))
        rows, note = P.survey_sddb(raw, raw / "none.json")
        check("no map: nothing read, and told why", rows == [] and "run python" in note, note)

        print("\nVFDB (PM stretches\n")
        fake(raw / "vfdb", "418", 10, None, aux=[(0, "(N"), (120 * FS, "(PM"), (300 * FS, "(VT"), (330 * FS, "(N")],
             rhythm_only=True)
        keep = SD.vfdb_split
        SD.vfdb_split = lambda name: "train"
        try:
            rows = P.survey_vfdb_pm(raw)
        finally:
            SD.vfdb_split = keep
        check("(PM from 2 to 5 min: 3 minutes", len(rows) == 1 and abs(rows[0]["pm_min"] - 3.0) < 1e-6, str(rows))
        SD.vfdb_split = lambda name: "test"
        try:
            rows = P.survey_vfdb_pm(raw)
        finally:
            SD.vfdb_split = keep
        check("a test-split VFDB record is not opened", rows == [])

        print("\nPTB-XL\n")
        (raw / "ptbxl").mkdir()
        (raw / "ptbxl" / "ptbxl_database.csv").write_text(
            "ecg_id,patient_id,strat_fold,scp_codes,pacemaker,filename_hr\n"
            "1,1,3,\"{'PACE': 100.0}\",,a\n2,2,9,\"{'NORM': 100.0}\",ja,b\n"
            "3,3,10,\"{'PACE': 100.0}\",ja,c\n4,4,5,\"{'NORM': 100.0}\",,d\n")
        px = P.survey_ptbxl(raw)
        check("paced by statement or metadata, fold 10 left out", px.get("records") == 2 and px.get("fold 9") == 1
              and px.get("folds 1-8") == 1, str(px))

    print("\n" + ("ALL CHECKS PASSED" if ok else "FAILURES ABOVE"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
