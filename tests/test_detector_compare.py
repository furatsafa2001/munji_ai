"""The QRS detector comparison (experiments/detector_compare.py), on fake records.

    python tests/test_detector_compare.py

The scoring, the one-pass stitching, the choice and the confirmation run without NeuroKit2; the published
detectors themselves are checked only when it is installed (pip install neurokit2==0.3.0 ts2vg==1.2.5).
"""

import importlib.util
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import detector_compare as D  # noqa: E402
import size05_real_eval as S5  # noqa: E402
import test_rate_alert_why as T  # noqa: E402

from munji_ai import config as C  # noqa: E402

FS = C.TARGET_FS
HAVE_NK = importlib.util.find_spec("neurokit2") is not None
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


def write_gudb(root: Path, subject: int, task: str, x_mv, labels):
    d = root / f"subject_{subject:02d}" / task
    d.mkdir(parents=True, exist_ok=True)
    cols = np.zeros((len(x_mv), 6))
    cols[:, 0] = np.asarray(x_mv) / 1000.0                                   # GUDB stores volts
    np.savetxt(d / "ECG.tsv", cols, delimiter="\t")
    np.savetxt(d / "annotation_cs.tsv", np.asarray(labels, int), fmt="%d")


def write_cinc(folder: Path, name: str, alarm: str, true: bool, stop_at=None, sec=300.0):
    """A CinC 2015 record: leads II and V (the same ECG), the alarm and its label in the header."""
    import wfdb

    x, idx = T.ecg(sec, [1.2], seed=len(name) + int(true))
    if stop_at is not None:
        k = int(stop_at * FS)
        x[k:] = np.random.default_rng(3).normal(0, 0.01, len(x) - k)
    wfdb.wrsamp(name, fs=FS, units=["mV", "mV"], sig_name=["II", "V"], p_signal=np.c_[x, x], fmt=["16", "16"],
                comments=[alarm, "True alarm" if true else "False alarm"], write_dir=str(folder))


# ------------------------------------------------------------------ fake pooled results
def cand_res(false=10, real=5, hr=0.95, errors=0, fam="brady"):
    return {"tp": 990, "fn": 10, "fp": 10, "hr_ok": int(round(hr * 1000)), "hr_n": 1000,
            "false": {fam: false} if false else {}, "caught": real + 5, "caught_real": real, "eng": 30,
            "errors": ["x"] * errors}


def cinc_rec(kind, true, raised: dict):
    return {"kind": kind, "true": true, "lead": "V", "raised": {c: raised.get(c, raised.get("*", False))
                                                                for c in D.CANDIDATES},
            "errors": {c: [] for c in D.CANDIDATES}}


def fake_per(sel: dict, gudb_f1_ok=True, conf=None, nsrdb=None, cinc=True) -> dict:
    """GUDB sitting records (a published detector over 99% F1 or not), Icentia11k selection records, and
    CinC 2015 alarms: per type, two true ones every candidate raises and one false one none raises."""
    per = {}
    if cinc:
        for kind in D.CINC_KINDS:
            for k in range(2):
                per[f"cinc/{kind[0]}{k:03d}s"] = cinc_rec(kind, True, {"*": True})
            per[f"cinc/{kind[0]}{9:03d}s"] = cinc_rec(kind, False, {})
    good = {"tp": 1000, "fn": 0, "fp": 0, "errors": []}
    poor = {"tp": 950, "fn": 50, "fp": 50, "errors": []}
    for k in range(2):
        per[f"gudb/s{k:02d}_sitting"] = {"task": "sitting", "cand": {c: (good if gudb_f1_ok else poor)
                                                                     for c in D.CANDIDATES}}
    for tag, by in (("sel", sel), ("conf", conf), ("nsrdb", nsrdb)):
        if by is None:
            continue
        for k in range(3):
            lab = [{"t": 10.0, "family": "absence", "real": True, "why": "quiet"}]
            per[f"{tag}/p{k:05d}_s00"] = {"size_mv": 1.0, "hours": 24.0, "labelled": lab,
                                          "cand": {c: by.get(c, cand_res()) for c in D.CANDIDATES}}
    return per


def no_syn(extra_pulse=None, extra_wave=None):
    s = {"pulses": {c: [] for c in D.CANDIDATES}, "standstill": {c: [0.2, 0.25, 0.3] for c in D.CANDIDATES}}
    if extra_pulse:
        s["pulses"][extra_pulse] = [[700, 2.0]]
    if extra_wave:
        s["standstill"][extra_wave] = [0.2, 0.25, 0.3, 0.35]
    return s


def main() -> int:
    print("EC57 scoring\n")
    check("matches within 150 ms, one missed, one extra", D.ec57([100, 200, 300], [105, 230, 400]) == (2, 1, 1))
    check("one detection matches one labelled beat only", D.ec57([100, 110], [105]) == (1, 1, 0))
    check("the nearest detection is the match", D.ec57([100], [70, 98]) == (1, 0, 1))
    check("nothing labelled, nothing found", D.ec57([], []) == (0, 0, 0))
    r = D.rates(98, 2, 1)
    check("Se, +P, F1", abs(r["se"] - 0.98) < 1e-9 and abs(r["pp"] - 98 / 99) < 1e-9 and abs(r["f1"] - 196 / 199) < 1e-9)

    print("\nOne pass over a record, in pieces\n")
    check("stretches of valid signal", D.runs_of([1, 1, 0, 1, 1, 1, 0, 1], 2) == [(0, 2), (3, 6)])
    x, idx = T.ecg(600.0, [1.2], seed=3)
    keep_chunk, keep_pad = D.CHUNK_SEC, D.PAD_SEC
    D.CHUNK_SEC, D.PAD_SEC = 60.0, 5.0                                      # ten pieces, not one
    try:
        b, err = D.beats_of(D.ONEPASS, x)
        check("ours in 60 s pieces finds every beat once, none lost or doubled at the seams",
              D.ec57(idx, b) == (len(idx), 0, 0) and not err, f"{D.ec57(idx, b)}")
        calls = []

        def flaky(seg):
            calls.append(len(calls))
            if len(calls) == 3:
                raise ValueError("boom")
            return D._ours_piece(seg)

        b2, err2 = D.one_pass(x, flaky)
        tp, fn, fp = D.ec57(idx, b2)
        check("an error in one piece is reported, the other pieces still give their beats",
              len(err2) == 1 and "ValueError" in err2[0] and fp == 0 and len(idx) - 80 <= tp <= len(idx) - 60,
              f"{err2}, {tp} of {len(idx)}")
        valid = np.ones(len(x), bool)
        valid[int(200 * FS):int(260 * FS)] = False
        b3, _ = D.beats_of(D.ONEPASS, x, valid)
        check("no beats where the device had no signal", not np.any((b3 >= 200 * FS) & (b3 < 260 * FS))
              and D.ec57(idx[(idx < 200 * FS) | (idx >= 260 * FS)], b3)[1] == 0)
    finally:
        D.CHUNK_SEC, D.PAD_SEC = keep_chunk, keep_pad

    print("\nPlaced and floored as ours\n")
    from munji_ai.rules import rate_engine as R

    x, idx = T.ecg(40.0, [1.0, 1.0, 0.05], seed=4)                         # every third beat 0.05 mV
    own = R.detect_beats(x, FS)[0]                                          # where ours puts them
    late = np.asarray(idx) + int(0.040 * FS)                                # 40 ms after the R
    p = D.place_and_floor(x, np.r_[late, late[:5] + 2])                     # and 5 doubles
    check("each beat where ours places it, the doubles merged", len(own) == len(idx[0::3]) + len(idx[1::3])
          and D.ec57(own, p, tol=0) == (len(own), 0, 0), f"{D.ec57(own, p, tol=0)}, ours {len(own)}")
    check("the 0.05 mV beats are not counted (EC13 floor)", D.ec57(idx[2::3], p)[0] == 0)

    print("\nThe rate engine with a candidate's beats\n")
    orig = R.detect_beats
    x, idx = T.ecg(80.0, [1.2], seed=5)
    own = R.analyse(x[2000:12000], FS)
    b = np.r_[idx[idx < 2000], R.detect_beats(x[2000:12000], FS)[0] + 2000, idx[idx >= 12000]]
    given = D.analyse_with(D.ONEPASS, x[2000:12000], b, 2000)
    check("given the same beats, the engine reports the same", given.n_beats == own.n_beats
          and abs(given.bpm - own.bpm) < 1e-6, f"{given.n_beats} vs {own.n_beats}")
    check("the engine's own detector is back afterwards", R.detect_beats is orig)
    syn = D.synthetic((D.OURS, D.ONEPASS))
    check("synthetic: ours in one pass counts the same pulses and P waves as ours",
          syn["pulses"][D.ONEPASS] == syn["pulses"][D.OURS]
          and syn["standstill"][D.ONEPASS] == syn["standstill"][D.OURS],
          f"pulses {len(syn['pulses'][D.OURS])}, P waves {syn['standstill'][D.OURS]}")

    print("\nOne Holter record, end to end\n")
    cands = (D.OURS, D.ONEPASS) + (("kalidas2017",) if HAVE_NK else ())
    with tempfile.TemporaryDirectory() as tmp:
        raw = Path(tmp)
        x, idx = T.ecg(600.0, [1.2], seed=11)
        q0, q1 = int(400 * FS), int(408 * FS)
        x[q0:q1] = np.random.default_rng(12).normal(0, 0.01, q1 - q0)       # a real 8 s asystole
        lab = idx[~((idx >= q0) & (idx < q1))]
        lab = lab[~((lab > 500 * FS) & (lab < 506 * FS))]                    # 6 s of beats nobody labelled
        T.write_icentia(raw, "p00001_s00", x, lab)
        tag, name, r, note = D.holter_job(("sel", "icentia11k", "p00001_s00", raw, None, cands))
        check("a record runs", r is not None, note)
        if r is not None:
            reals = [a for a in r["labelled"] if a["real"]]
            check("the asystole is real, the unlabelled stretch is not",
                  reals and all(390 < a["t"] < 450 for a in reals)
                  and any(not a["real"] and a["why"] == "unlabelled" for a in r["labelled"]),
                  str([(round(a["t"]), a["family"], a["why"]) for a in r["labelled"]]))
            for c in cands:
                h = r["cand"][c]
                scored = int(np.sum(lab >= D.EC57_START_SEC * FS))
                check(f"{c}: catches the real asystole, no false alert on clean beats, beats scored from 5 min",
                      h["caught_real"] == len(reals) and not h["false"] and h["fn"] <= 1
                      and abs(h["tp"] + h["fn"] - scored) <= 1,
                      f"caught {h['caught_real']}, false {h['false']}, tp {h['tp']} fn {h['fn']} fp {h['fp']}, "
                      f"{scored} labelled from 5 min")

    print("\nCinC 2015 alarms\n")
    with tempfile.TemporaryDirectory() as tmp:
        cdir = Path(tmp)
        write_cinc(cdir, "a100l", "Asystole", True, stop_at=288.0)              # beats stop 12 s before the alarm
        write_cinc(cdir, "b200s", "Bradycardia", False)                         # a normal rhythm
        write_cinc(cdir, "v300s", "Ventricular_Tachycardia", True)
        recs = D.cinc_records(cdir)
        check("only the alarms the rate engine covers (a, b, t)", [p.stem for p in recs] == ["a100l", "b200s"])
        got = {}
        for path in recs:
            tag, name, r, note = D.cinc_job((str(path), cands))
            check(f"{name} runs", r is not None, note)
            got[name] = r
        if all(got.values()):
            check("the true asystole is raised by every candidate",
                  got["a100l"]["kind"] == "asystole" and got["a100l"]["true"] and all(got["a100l"]["raised"].values()),
                  str(got["a100l"]["raised"]))
            check("nothing raised on the false bradycardia alarm",
                  got["b200s"]["kind"] == "bradycardia" and not got["b200s"]["true"]
                  and not any(got["b200s"]["raised"].values()), str(got["b200s"]["raised"]))
            pc = D.pooled_cinc({f"cinc/{k}": v for k, v in got.items()})
            check("counted by type, true and false apart",
                  pc["asystole"]["true"] == 1 and pc["asystole"][D.OURS]["on_true"] == 1
                  and pc["bradycardia"]["false"] == 1 and pc["bradycardia"][D.OURS]["on_false"] == 0)

    print("\nGUDB\n")
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        x, idx = T.ecg(120.0, [1.2], seed=13)
        write_gudb(root, 0, "sitting", x, idx)
        write_gudb(root, 1, "jogging", x, idx)
        (root / "subject_02" / "walking").mkdir(parents=True)
        (root / "subject_02" / "walking" / "ECG.tsv").write_text("0 0 0 0 0 0\n")   # no labels: left out
        recs = D.gudb_records(root)
        check("only recordings with R-peak labels", [p.parent.parent.name for p in recs] == ["subject_00", "subject_01"])
        tag, name, r, note = D.gudb_job((str(recs[0]), (D.OURS, D.ONEPASS)))
        n = len(idx) - D.GUDB_FIRST - (-D.GUDB_LAST - 1)
        check("the first 10 and last 4 labelled beats are left out, as Porr and Macfarlane",
              r is not None and r["cand"][D.OURS]["tp"] + r["cand"][D.OURS]["fn"] == n, note or f"{n}")
        check("ours finds them all, nothing extra", r is not None and r["cand"][D.OURS]["fn"] == 0
              and r["cand"][D.OURS]["fp"] == 0, str(r and r["cand"][D.OURS]))
        got = []

        def fake_get(url, dest):
            got.append(url)
            return "kept" if dest.exists() else ("missing" if "annotation" in url and "subject_03" in url else "fetched")

        n_dl = D.download_gudb(root, get=fake_get)
        files = 2 * D.GUDB_SUBJECTS * len(D.GUDB_TASKS)
        check("download: every subject and task, the mirror only when the first fails",
              sum(n_dl.values()) == files and n_dl.get("annotation_cs.tsv missing") == len(D.GUDB_TASKS)
              and len(got) == files + len(D.GUDB_TASKS), f"{n_dl}, {len(got)} requests")

    print("\nWhich patients\n")
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        first = [f"p{i:05d}_s00" for i in range(200)]
        man = {f"icentia11k/{n}": {"dataset": "icentia11k", "record": n, "patient": n[:6],
                                   "split": "test" if n == "p00199_s00" else "train"} for n in first}
        man.update({f"nsrdb/{n}": {"dataset": "nsrdb", "record": n, "patient": n, "split": "val"} for n in ("16265", "16272")})
        (tmp / "splits.json").write_text(json.dumps(man))
        (tmp / "run2.json").write_text(json.dumps({"fresh": first[:60]}))
        (tmp / "run3.json").write_text(json.dumps({"new": first[59:118] + ["p00199_s00"]}))
        keep = D.SEL_FROM, D.CONF_FROM
        D.SEL_FROM, D.CONF_FROM = (tmp / "run2.json", "fresh", 60), (tmp / "run3.json", "new", 60)
        try:
            nsrdb, sel, conf, out = D.holter_records(tmp / "splits.json")
        finally:
            D.SEL_FROM, D.CONF_FROM = keep
        check("selection is run 2's patients, confirmation run 3's", sel == first[:59] and conf == first[60:118],
              f"{len(sel)}, {len(conf)}")
        check("a patient both list, or one in the test split, is left out and named",
              out == ["p00059_s00", "p00199_s00"] and nsrdb == ["16265", "16272"], str(out))

    print("\nThe choice\n")
    ours = cand_res(false=10, real=5, hr=0.95)
    sel = {D.OURS: ours, "kalidas2017": cand_res(false=6), "hamilton2002": cand_res(false=4),
           "elgendi2010": cand_res(false=5, hr=0.94)}
    per = fake_per(sel)
    per["cinc/a000s"]["raised"]["hamilton2002"] = False                      # misses a true asystole
    pick, det = D.choose(per, no_syn())
    check("fewest false alerts among those that qualify", pick == "kalidas2017", f"{pick}, {det['note']}")
    check("a true CinC alarm missed that ours raises does not qualify",
          "CinC true asystole missed" in det["why"]["hamilton2002"])
    per = fake_per(sel)
    per["cinc/a000s"]["raised"][D.OURS] = False                              # ours misses it, a rival too
    per["cinc/a000s"]["raised"]["hamilton2002"] = False
    pick, det = D.choose(per, no_syn())
    check("missing what ours misses too is not held against it", pick == "hamilton2002", f"{pick}")
    per = fake_per(sel)
    per["cinc/t009s"]["raised"]["hamilton2002"] = True                       # raises on a false alarm
    pick, _ = D.choose(per, no_syn())
    check("a false CinC alarm raised is reported, not a condition", pick == "hamilton2002")
    pick, det = D.choose(fake_per(sel, cinc=False), no_syn())
    check("no CinC 2015 data: nothing chosen", pick is None and "CinC" in det["note"])
    check("EC13 rate down 1 point does not qualify", "EC13 rate lower" in det["why"]["elgendi2010"])
    pick, det = D.choose(fake_per({**sel, "kalidas2017": cand_res(false=6, errors=1)}), no_syn())
    check("an error does not qualify", pick != "kalidas2017" and any("errors" in w for w in det["why"]["kalidas2017"]))
    per = fake_per(sel)
    for k in ("gudb/s00_sitting", "gudb/s01_sitting"):
        per[k]["cand"]["kalidas2017"] = {"tp": 1000, "fn": 0, "fp": 20, "errors": []}       # +P 98.0%
    pick, det = D.choose(per, no_syn())
    check("GUDB +P down 2 points does not qualify", pick != "kalidas2017" and "GUDB +P lower" in det["why"]["kalidas2017"])
    per["gudb/s00_sitting"]["cand"]["kalidas2017"] = {"tp": 1000, "fn": 0, "fp": 0, "errors": ["IndexError"]}
    per["gudb/s01_sitting"]["cand"]["kalidas2017"] = {"tp": 1000, "fn": 0, "fp": 0, "errors": []}
    pick, det = D.choose(per, no_syn())
    check("an error on GUDB does not qualify", pick != "kalidas2017" and "1 errors" in det["why"]["kalidas2017"])
    pick, _ = D.choose(fake_per(sel), no_syn(extra_pulse="kalidas2017"))
    check("a pacing pulse ours rejects does not qualify", pick != "kalidas2017")
    pick, _ = D.choose(fake_per(sel), no_syn(extra_wave="kalidas2017"))
    check("a standstill P wave ours rejects does not qualify", pick != "kalidas2017")
    pick, det = D.choose(fake_per({D.OURS: ours, "kalidas2017": cand_res(false=10)}), no_syn())
    check("none with fewer false alerts than ours: ours stays", pick is None and "fewer" in det["note"])
    pick, det = D.choose(fake_per(sel, gudb_f1_ok=False), no_syn())
    check("no published detector at 99% on GUDB sitting: nothing chosen", pick is None and not det["sane"])
    nan_hr = cand_res(false=1)
    nan_hr["hr_n"] = 0
    pick, det = D.choose(fake_per({D.OURS: ours, "kalidas2017": nan_hr}), no_syn())
    check("no rate at all does not qualify", pick is None and "EC13 rate lower" in det["why"]["kalidas2017"])

    print("\nBar D1\n")
    k = "kalidas2017"
    good = {D.OURS: ours, k: cand_res(false=6)}
    nsr = {D.OURS: cand_res(false=1, real=0), k: cand_res(false=1, real=0)}
    lines, passed = D.confirm(fake_per(sel, conf=good, nsrdb=nsr), k, True)
    check("better on fresh data, no harm: PASS", passed is True, lines[-1])
    lines, passed = D.confirm(fake_per(sel, conf={**good, k: cand_res(false=10)}, nsrdb=nsr), k, True)
    check("no fewer false alerts: FAIL", passed is False)
    lines, passed = D.confirm(fake_per(sel, conf=good, nsrdb={**nsr, k: cand_res(false=2, real=0)}), k, True)
    check("NSRDB 1 more false alert per 24 h: FAIL", passed is False)
    lines, passed = D.confirm(fake_per(sel, conf={**good, k: cand_res(false=6, hr=0.94)}, nsrdb=nsr), k, True)
    check("rate within EC13 down 1 point: FAIL", passed is False)
    lines, passed = D.confirm(fake_per(sel, conf={**good, k: cand_res(false=6, errors=2)}, nsrdb=nsr), k, True)
    check("errors: FAIL", passed is False)
    lines, passed = D.confirm(fake_per(sel, conf=good), k, True)
    check("no NSRDB: not judged", passed is None and "missing" in lines[-1])
    lines, passed = D.confirm(fake_per(sel, conf=good, nsrdb=nsr), k, False)
    check("a quick look is not judged", passed is None and "a quick look" in lines[-1])

    print("\nThe script\n")
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "out"
        if HAVE_NK and not D.preflight():
            root = Path(tmp) / "gudb"
            x, idx = T.ecg(120.0, [1.2], seed=14)
            write_gudb(root, 0, "sitting", x, idx)
            before = snapshot("checkpoints/detector_compare")
            rc = D.main(["--gudb-only", "--no-download", "--gudb", str(root), "--workers", "1", "--out", str(out)])
            res = json.loads((out / D.OUT_FILE_4).read_text()) if (out / D.OUT_FILE_4).exists() else {}
            check("a quick look on GUDB runs every candidate and writes only to --out",
                  rc == 0 and set(res.get("records", {}).get("gudb/s00_sitting", {}).get("cand", {})) == set(D.CANDIDATES)
                  and res.get("full") is False and snapshot("checkpoints/detector_compare") == before)
            check("no quality gate: refused", D.main(["--gate-ckpt", str(Path(tmp) / "none.pt"), "--out", str(out)]) == 1)
            gate, r2, r3 = Path(tmp) / "gate.pt", Path(tmp) / "r2.json", Path(tmp) / "r3.json"
            for f in (gate, r2, r3):
                f.write_text("{}")
            keep = S5.RUN2_JSON, D.RUN3_JSON
            S5.RUN2_JSON, D.RUN3_JSON = r2, r3
            try:
                rc = D.main(["--gate-ckpt", str(gate), "--cinc", str(Path(tmp) / "nocinc"), "--out", str(out)])
            finally:
                S5.RUN2_JSON, D.RUN3_JSON = keep
            check("no CinC 2015 data: refused, with the download", rc == 1)
        elif HAVE_NK:
            print("  SKIP  the published detectors: " + "; ".join(D.preflight()) + " (pip install ts2vg==1.2.5)")
        else:
            print("  SKIP  the published detectors (NeuroKit2 is not installed: pip install neurokit2==0.3.0 ts2vg==1.2.5)")
            check("without NeuroKit2 the script says what to install", D.main(["--out", str(out)]) == 1)

    print("\n" + ("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
