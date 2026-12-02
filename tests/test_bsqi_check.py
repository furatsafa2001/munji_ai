"""The bSQI check (experiments/bsqi_check.py), on fake records.

    python tests/test_bsqi_check.py
"""

import json
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import bsqi_check as B  # noqa: E402
import detector_compare as D  # noqa: E402
import size05_real_eval as S5  # noqa: E402
import test_detector_compare as TD  # noqa: E402
import test_rate_alert_why as T  # noqa: E402

from munji_ai import config as C  # noqa: E402

FS = C.TARGET_FS
ok = True


def check(name, cond, detail=""):
    global ok
    ok = ok and bool(cond)
    print(f"  {'PASS' if cond else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))


def snapshot(folder) -> dict:
    """What a real output folder holds: each file and when it last changed (empty when there is none).
    A run of the script in a test must leave it as it was, whatever real runs left there."""
    p = Path(folder)
    return {str(f): f.stat().st_mtime_ns for f in p.rglob("*")} if p.exists() else {}


def every(start, stop, step):
    return (np.arange(start, stop, step) * FS).round().astype(np.int64)


def half_missed(sec=600.0, lo=200.0, hi=300.0, seed=11):
    """70 bpm with every second beat 0.1 mV between lo and hi s (ours sees half the rate there)."""
    times = 0.6 + np.arange(int((sec - 1.2) * 70 / 60) + 1) * 60 / 70
    amps = [0.1 if (lo <= t < hi and k % 2) else 1.2 for k, t in enumerate(times)]
    return T.ecg(sec, amps, seed=seed)


# ------------------------------------------------------------------ fake pooled results
def holter_rec(ours_false, bsqi_false, errors=0, hours=24.0):
    return {"hours": hours, "windows": int(hours * 1440), "unreadable": 100, "dropped": 50, "labelled": 5,
            "errors": ["x"] * errors,
            "cand": {B.OURS: {"false": {"brady": ours_false} if ours_false else {}, "eng": 9, "caught": 5},
                     B.BSQI: {"false": {"brady": bsqi_false} if bsqi_false else {}, "eng": 9, "caught": 5}}}


def cinc_rec(kind, true, ours, bsqi):
    return {"kind": kind, "true": true, "lead": "V", "raised": {B.OURS: ours, B.BSQI: bsqi}, "windows": 5,
            "unreadable": 0, "errors": []}


def fake_per(sel=(10, 4), conf=(10, 4), nsrdb=(1, 1), lose=None, errors=0, cinc=True):
    per = {}
    if cinc:
        for kind in D.CINC_KINDS:
            for k in range(2):
                name = f"{kind[0]}{k:03d}s"
                per[f"cinc/{name}"] = cinc_rec(kind, True, True, name != lose)
            per[f"cinc/{kind[0]}900s"] = cinc_rec(kind, False, True, False)
    for i in range(3):
        if sel:
            per[f"sel/p{i:05d}_s00"] = holter_rec(*sel, errors=errors if i == 0 else 0)
        if conf:
            per[f"conf/p{i + 10:05d}_s00"] = holter_rec(*conf)
        if nsrdb:
            per[f"nsrdb/1626{i}"] = holter_rec(*nsrdb)
    return per


def main() -> int:
    print("\nbSQI, as run_sqi computes it\n")
    ref = every(0.5, 10.0, 1.0)
    check("the same beats: 1", B.sqi_f1(ref, ref) == 1.0)
    check("beats in the first and last 2 s are not compared",
          B.sqi_f1(np.r_[int(1.9 * FS), ref], ref) == 1.0 and B.sqi_f1(ref, np.r_[ref, int(8.1 * FS)]) == 1.0
          and B.sqi_f1(np.r_[ref, int(2.1 * FS)], ref) < 1.0)
    check("ours has no beat to compare: no value", np.isnan(B.sqi_f1(every(0.5, 1.9, 0.5), ref)))
    check("the second detector has none: 0", B.sqi_f1(ref, every(0.5, 1.9, 0.5)) == 0.0)
    check("nothing matches: 0", B.sqi_f1(ref, ref + int(0.5 * FS)) == 0.0)
    r6, t5 = every(2.4, 8.0, 1.0), every(2.4, 7.0, 1.0)
    check("one of 6 missed: F1 = 10/11", abs(B.sqi_f1(r6, t5) - 10 / 11) < 1e-12, f"{B.sqi_f1(r6, t5):.4f}")
    check("a match is under 0.1 s: 96 ms matches, 100 ms does not",
          B.sqi_f1(r6, r6 + 24) == 1.0 and B.sqi_f1(r6, r6 + 25) == 0.0)
    one = np.array([int(5 * FS)])
    check("two detections near one beat: 1 TP and 1 FP", abs(B.sqi_f1(one, one + np.array([-5, 5])) - 2 / 3) < 1e-12)
    n = int(C.RULES_WINDOW_SEC * FS)
    b = every(0.6, 39.5, 60 / 70)
    v = B.sqi_values(b, b, n)
    check("a 40 s window holds 31 values, each 10 s inside it", v.size == 31 and np.all(v == 1.0), f"{v.size}")
    low = lambda k, nan=0: np.r_[np.full(k, 0.5), np.full(nan, np.nan), np.ones(31 - k - nan)]   # noqa: E731
    check("unreadable from 20% low: 6 of 31 no, 7 of 31 yes",
          not B.unreadable(low(6)) and B.unreadable(low(7)))
    check("a missing value counts in the total only", not B.unreadable(low(6, nan=20))
          and not B.unreadable(np.full(31, np.nan)) and not B.unreadable([]))

    print("\nWhat is dropped\n")
    from munji_ai.rules import rate_engine as R

    rep = R.RateReport(findings=[R.Finding("extreme_bradycardia", "critical", 30.0), R.Finding("pause", "warning", 4.0),
                                 R.Finding("extreme_tachycardia", "critical", 190.0),
                                 R.Finding("fast_narrow", "warning", 180.0)])
    out = B.without_slow(rep)
    check("brady and absence dropped, tachycardia and fast-narrow kept, the report itself unchanged",
          out.kinds() == {"extreme_tachycardia", "fast_narrow"} and len(rep.findings) == 4)
    orig = R.detect_beats
    x, idx = half_missed()
    s = int(220 * FS)
    w = x[s:s + n]
    truth = idx[(idx >= s) & (idx < s + n)] - s
    r1, r2, lo1 = B.analyse_pair(w, truth)
    check("ours sees half the beats: a brady finding; the second detector has them all: unreadable, dropped",
          lo1 and any(f.family == "brady" for f in r1.findings) and not any(f.family == "brady" for f in r2.findings),
          f"{sorted(r1.kinds())} -> {sorted(r2.kinds())}")
    r1, r2, lo2 = B.analyse_pair(w, B.gqrs_piece(w))
    print(f"  (gqrs on that window: unreadable {lo2}, {sorted(r1.kinds())} -> {sorted(r2.kinds())}; gqrs misses the "
          f"small beats next to big ones too, so nothing is held back)")
    flat = np.zeros(n)
    r1, r2, lo3 = B.analyse_pair(flat, np.zeros(0, np.int64))
    check("a flat trace: asystole, no values, kept", "asystole" in r2.kinds() and not lo3)
    keep = R.analyse

    def boom(*a, **k):
        raise RuntimeError("x")

    R.analyse = boom
    try:
        B.analyse_pair(w, truth)
    except RuntimeError:
        pass
    finally:
        R.analyse = keep
    check("detect_beats is put back, after an error too", R.detect_beats is orig)

    print("\nSynthetic\n")
    syn = B.synthetic()
    want = {"clean ECG, 30 bpm": "extreme_bradycardia", "clean ECG, 35 bpm": "extreme_bradycardia",
            "clean ECG, a 4 s pause": "pause", "clean ECG, an 8 s gap": "asystole", "sensor noise only": "asystole"}
    check("the clean cases give their right answer", all(want[k] in syn[k]["ours"] for k in want),
          str({k: syn[k]["ours"] for k in want}))
    check("nothing ours gets right is lost", not B.lost_synthetic(syn), str(B.lost_synthetic(syn)))
    fake = {"a": {"ours": ["pause"], "bsqi": []}, "b": {"ours": [], "bsqi": []}}
    check("a dropped right answer is caught", B.lost_synthetic(fake) == ["a"])

    print("\nOne Holter record, end to end\n")
    with tempfile.TemporaryDirectory() as tmp:
        raw = Path(tmp)
        x, idx = half_missed()
        q0, q1 = int(400 * FS), int(408 * FS)
        x[q0:q1] = np.random.default_rng(12).normal(0, 0.01, q1 - q0)          # a real 8 s asystole
        lab = idx[~((idx >= q0) & (idx < q1))]
        T.write_icentia(raw, "p00001_s00", x, lab)
        tag, name, r, note = B.holter_job(("sel", "icentia11k", "p00001_s00", raw, None))
        check("a record runs, gqrs without an error", r is not None and not r["errors"], note)
        if r is not None:
            check("the real asystole is caught, ours alone and with bSQI",
                  r["labelled"] >= 1 and r["cand"][B.OURS]["caught"] == r["cand"][B.BSQI]["caught"] == r["labelled"],
                  f"{r['cand']}")
            print(f"  (gqrs: {r['cand'][B.OURS]['false']} -> {r['cand'][B.BSQI]['false']}, "
                  f"unreadable {r['unreadable']} of {r['windows']} windows)")
        keep = B.second_beats
        B.second_beats = lambda sig, valid=None: (np.asarray(lab, np.int64), [])     # a second detector that is right
        try:
            tag, name, r, note = B.holter_job(("sel", "icentia11k", "p00001_s00", raw, None))
        finally:
            B.second_beats = keep
        if r is not None:
            a, b = r["cand"][B.OURS], r["cand"][B.BSQI]
            check("with a second detector that has every beat: the false brady goes, the asystole stays",
                  sum(a["false"].values()) > 0 and sum(b["false"].values()) < sum(a["false"].values())
                  and b["caught"] == a["caught"] == r["labelled"] and r["dropped"] > 0,
                  f"false {a['false']} -> {b['false']}, caught {a['caught']} -> {b['caught']}")

    print("\nCinC 2015 alarms\n")
    with tempfile.TemporaryDirectory() as tmp:
        cdir = Path(tmp)
        TD.write_cinc(cdir, "a100l", "Asystole", True, stop_at=288.0)
        TD.write_cinc(cdir, "b200s", "Bradycardia", False)
        TD.write_cinc(cdir, "v300s", "Ventricular_Tachycardia", True)
        got = {}
        for path in D.cinc_records(cdir):
            tag, name, r, note = B.cinc_job(str(path))
            check(f"{name} runs", r is not None and not r["errors"], note)
            got[name] = r
        if all(got.values()) and set(got) == {"a100l", "b200s"}:
            check("the true asystole: raised alone and with bSQI", all(got["a100l"]["raised"].values()))
            check("the false bradycardia on a normal rhythm: raised by neither",
                  not any(got["b200s"]["raised"].values()))

    print("\nThe verdict\n")
    lines, passed = B.verdict(fake_per(), {"x": {"ours": ["pause"], "bsqi": ["pause"]}}, True)
    check("fewer false alerts, no true alarm lost: PASS", passed is True, lines[-1])
    syn_ok = {"x": {"ours": ["pause"], "bsqi": ["pause"]}}
    cases = {"a true alarm lost": fake_per(lose="a000s"),
             "run 2's patients not lower": fake_per(sel=(10, 10)),
             "run 3's patients not lower": fake_per(conf=(10, 11)),
             "NSRDB higher by more than 0.1": fake_per(nsrdb=(1, 2)),
             "a gqrs error": fake_per(errors=1)}
    for what, per in cases.items():
        check(f"{what}: FAIL", B.verdict(per, syn_ok, True)[1] is False)
    check("a synthetic right answer lost: FAIL",
          B.verdict(fake_per(), {"x": {"ours": ["pause"], "bsqi": []}}, True)[1] is False)
    lines, passed = B.verdict(fake_per(), syn_ok, True)
    nsr = [ln for ln in lines if ln.startswith("NSRDB")]
    check("NSRDB the same: ok", passed is True and nsr)
    check("a quick look is not judged", B.verdict(fake_per(), syn_ok, False)[1] is None)
    check("no NSRDB: not judged", B.verdict(fake_per(nsrdb=None), syn_ok, True)[1] is None)
    check("no CinC 2015: not judged", B.verdict(fake_per(cinc=False), syn_ok, True)[1] is None)

    print("\nThe script\n")
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        out = tmp / "out"
        before = snapshot("checkpoints/bsqi_check")
        check("no quality gate: refused", B.main(["--gate-ckpt", str(tmp / "none.pt"), "--out", str(out)]) == 1)
        gate, r2, r3 = tmp / "gate.pt", tmp / "r2.json", tmp / "r3.json"
        gate.write_text("{}")
        names = ["p00001_s00", "p00002_s00"]
        man = {f"icentia11k/{n}": {"dataset": "icentia11k", "record": n, "patient": n[:6], "split": "train"}
               for n in names}
        (tmp / "splits.json").write_text(json.dumps(man))
        r2.write_text(json.dumps({"fresh": names[:1]}))
        r3.write_text(json.dumps({"new": names[1:]}))
        raw, cdir = tmp / "raw", tmp / "cinc"
        cdir.mkdir()
        for k, nme in enumerate(names):
            x, idx = T.ecg(300.0, [1.2], seed=20 + k)
            T.write_icentia(raw, nme, x, idx)
        TD.write_cinc(cdir, "a100l", "Asystole", True, stop_at=288.0)
        keep = S5.RUN2_JSON, D.RUN3_JSON, D.SEL_FROM, D.CONF_FROM, B.RG.gate_blocks
        S5.RUN2_JSON, D.RUN3_JSON = r2, r3
        try:
            rc = B.main(["--gate-ckpt", str(gate), "--cinc", str(tmp / "nocinc"), "--out", str(out)])
            check("no CinC 2015 data: refused, with the download", rc == 1)
            D.SEL_FROM, D.CONF_FROM = (r2, "fresh", 60), (r3, "new", 60)
            B.RG.gate_blocks = lambda ckpt, sig: None
            rc = B.main(["--gate-ckpt", str(gate), "--cinc", str(cdir), "--splits-file", str(tmp / "splits.json"),
                         "--raw", str(raw), "--workers", "1", "--out", str(out)])
        finally:
            S5.RUN2_JSON, D.RUN3_JSON, D.SEL_FROM, D.CONF_FROM, B.RG.gate_blocks = keep
        res = json.loads((out / B.OUT_FILE).read_text()) if (out / B.OUT_FILE).exists() else {}
        check("a small run: every record, not judged (not 60 + 60 patients), written only to --out",
              rc == 0 and set(res.get("records", {})) == {"cinc/a100l", "sel/p00001_s00", "conf/p00002_s00"}
              and res.get("passed") is None and res.get("full") is False
              and snapshot("checkpoints/bsqi_check") == before,
              f"rc {rc}, {sorted(res.get('records', {}))}, notes {res.get('notes')}")

    print("\n" + ("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
