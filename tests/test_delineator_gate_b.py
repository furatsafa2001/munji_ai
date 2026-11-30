"""Gate B on synthetic WFDB records, without PhysioNet.

INCART-like records (257 Hz, leads ii and v5, beat labels in .atr, the
patient number in the header): a resting stretch for the baseline, a VT run,
sinus tachycardia, and a patient with bundle branch block. A stand-in
delineator returns the true QRS spans, so the checks are about plumbing:
runs, matching a beat to its QRS, the baseline, the pooled shares and their
intervals, AUC, the verdict, reading only SVDB's train and validation
patients, and the script end to end. They say nothing about how well the
delineator works on real ECG.

    python tests/test_delineator_gate_b.py
"""

import contextlib
import importlib.util
import io
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

spec = importlib.util.spec_from_file_location("delineator_gate_b", ROOT / "experiments" / "delineator_gate_b.py")
G = importlib.util.module_from_spec(spec)
spec.loader.exec_module(G)

FS_IN = 257
ok = True


def check(name, cond, detail=""):
    global ok
    ok = ok and bool(cond)
    print(f"  {'PASS' if cond else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))


def rhythm(parts):
    """[(symbol, bpm, beats, qrs ms)] -> beat times (s), symbols, QRS widths (ms)."""
    t, out_t, out_s, out_w = 1.0, [], [], []
    for sym, bpm, n, w in parts:
        for _ in range(n):
            out_t.append(t)
            out_s.append(sym)
            out_w.append(w)
            t += 60.0 / bpm
    return np.array(out_t), np.array(out_s), np.array(out_w, float), t + 1.0


def write_record(root: Path, name: str, parts, comments):
    """A two-lead record whose QRS widths are known; returns the QRS spans in s."""
    import wfdb
    times, syms, widths, sec = rhythm(parts)
    tt = np.arange(int(sec * FS_IN)) / FS_IN
    y = np.zeros_like(tt)
    for c, w in zip(times, widths):
        y += np.exp(-0.5 * ((tt - c) / (w / 1000.0 / 5.0)) ** 2)
    sig = np.stack([0.5 * y, y], axis=1) + np.random.default_rng(len(name)).normal(0, 0.005, (tt.size, 2))
    wfdb.wrsamp(name, fs=FS_IN, units=["mV", "mV"], sig_name=["II", "V5"], p_signal=sig,
                fmt=["16", "16"], write_dir=str(root), comments=comments)
    wfdb.wrann(name, "atr", np.round(times * FS_IN).astype(int), list(syms), write_dir=str(root))
    return [(c - w / 2000.0, c + w / 2000.0) for c, w in zip(times, widths)]


def truth(spans_by_len: dict, scale: float = 1.0):
    """A stand-in delineator: the true QRS spans (widths times scale) as a mask."""
    def predict(y):
        m = np.zeros(len(y), np.int8)
        for a, e in spans_by_len[len(y)]:
            c, h = (a + e) / 2.0, (e - a) / 2.0 * scale
            m[int(round((c - h) * G.FS)):int(round((c + h) * G.FS)) + 1] = 2   # 2 = QRS
        return m
    return predict


REST = ("N", 75, 40, 88)
VT_RECORD = [REST, ("V", 150, 8, 160), ("N", 75, 10, 88), ("N", 120, 12, 88), ("N", 75, 10, 88)]
BBB_RECORD = [("R", 70, 40, 140), ("R", 125, 10, 140), ("R", 70, 10, 140)]


def main() -> int:
    print("pieces")
    t = np.array([0.0, 1.0, 2.0, 2.4, 2.8, 3.2, 4.2, 5.2])
    s = np.array(list("NNVVVVNN"))
    r = G.runs(s, t, G.VENTRICULAR)
    check("one VT run of the 4 V beats at 150 bpm", len(r) == 1 and list(r[0]) == [2, 3, 4, 5], str(r))
    t2 = t.copy()
    t2[3:6] = [2.7, 3.4, 4.1]
    check("V beats at under 100 bpm are not a VT run", G.runs(s, t2, G.VENTRICULAR) == [])
    check("two V beats are not a run", G.runs(np.array(list("NVVN")), np.array([0, 1, 1.4, 1.8]), G.VENTRICULAR) == [])

    on, end = np.array([100, 300]), np.array([125, 330])
    w = G.widths_at(np.array([110, 85, 280, 500]), on, end)
    check("a beat takes the QRS that holds it, or the nearest within 100 ms",
          w[0] == 100.0 and w[1] == 100.0 and w[2] == 120.0 and np.isnan(w[3]), str(w))

    n = 50
    tb = np.arange(n) * 0.8
    wb = np.full(n, 90.0)
    wb[:5] = 200.0                                   # the first 5 beats are PVCs ...
    sb = np.array(["V"] * 5 + ["N"] * (n - 5))       # ... and are not the usual beat
    base, when, used = G.baseline(sb, tb, wb, np.ones(n, bool))
    check("baseline: median of the first 30 resting usual beats", base == 90.0 and used == 30, f"{base}, {used}")
    base, _, used = G.baseline(sb[:12], tb[:12], wb[:12], np.ones(12, bool))
    check("no baseline from fewer than 10 resting beats", np.isnan(base) and used == 6, str(used))

    check("AUC 1 when every positive is higher, 0.5 for ties", G.auc([2, 3], [0, 1]) == 1.0 and G.auc([1], [1]) == 0.5)
    cut, bal = G.best_cut([130, 140, 150], [80, 90, 100])
    check("best cut separates and scores 1", 100 < cut <= 130 and bal == 1.0, f"{cut}, {bal}")
    rng = np.random.default_rng(0)
    sh, lo, hi = G.share_ci(np.array([1, 1, 0, 1, 0, 0], bool), np.array([0, 0, 1, 1, 2, 2]), rng, 200)
    check("record-resampled interval holds the share", lo <= sh <= hi and abs(sh - 0.5) < 1e-9, f"{lo}, {hi}")
    check("no interval from one record", np.isnan(G.share_ci(np.array([True]), np.array([0]), rng, 10)[1]))

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        inc = root / "incart"
        inc.mkdir()
        spans = {"I01": write_record(inc, "I01", VT_RECORD, ["<age>: 61 <sex>: M", "patient 7"]),
                 "I02": write_record(inc, "I02", BBB_RECORD, ["patient 9", "Right bundle branch block"])}
        lens = {}
        for name in spans:
            y = G.read_record(inc / f"{name}.hea", G.PATCH_LEAD)["y"]
            lens[len(y)] = spans[name]
        check("records have different lengths (the stand-in keys on it)", len(lens) == 2)
        predict = truth(lens)

        print("one record")
        a = G.measure_record(inc / "I01.hea", "incart", predict, G.PATCH_LEAD)
        check("lead v5, patient from the header", a["lead"] == "v5" and a["patient"] == "7", f"{a['lead']}, {a['patient']}")
        check("baseline is the resting width", abs(a["baseline"] - 88) <= 8, str(a["baseline"]))
        vt = np.concatenate(a["runs"]["vt"])
        ab = np.concatenate(a["runs"]["above"])
        # 12 beats at 120 bpm, and the beat 0.5 s after the last of them closes the run
        check("one VT run of 8 beats, one from-above run of 13", len(a["runs"]["vt"]) == 1 and vt.size == 8
              and len(a["runs"]["above"]) == 1 and ab.size == 13, f"{vt.size}, {ab.size}")
        check("VT beats read about 160 ms, change about +72", abs(np.median(a["width"][vt]) - 160) <= 8
              and abs(np.median(a["width"][vt]) - a["baseline"] - 72) <= 12, str(np.median(a["width"][vt])))
        check("fast sinus beats read narrow", np.all(a["width"][ab] < 120), str(a["width"][ab]))
        check("the first beat (within 0.5 s of the start) is not scored", np.isnan(a["width"][0]) or
              G.read_record(inc / "I01.hea", G.PATCH_LEAD)["samples"][0] >= G.EDGE_SEC * G.FS)
        b = G.measure_record(inc / "I02.hea", "incart", predict, G.PATCH_LEAD)
        bb = np.concatenate(b["runs"]["bbb"])
        check("BBB: fast beats read wide, change near 0", np.all(b["width"][bb] >= 120)
              and np.all(np.abs(b["width"][bb] - b["baseline"]) <= 8), f"base {b['baseline']}")

        print("report and verdict")
        with contextlib.redirect_stdout(io.StringIO()) as out:
            st = G.report([a, b], "INCART V5 (PRIMARY)")
            code, lines = G.verdict(st)
        text = out.getvalue()
        check("PASS when VT reads wide and fast sinus narrow", code == 0, "\n".join(lines))
        check("the report has the comparison and the VT table", "AUC width" in text and "VT runs by record" in text
              and "I01" in text, text[-300:])
        check("BBB is reported apart", "BBB fast beats" in text)
        narrow = truth(lens, scale=0.6)                  # every QRS read 40% narrower: VT at 96 ms
        a2 = G.measure_record(inc / "I01.hea", "incart", narrow, G.PATCH_LEAD)
        with contextlib.redirect_stdout(io.StringIO()):
            code2, _ = G.verdict(G.report([a2], "x"))
        check("FAIL when VT beats read narrow", code2 == 2)
        with contextlib.redirect_stdout(io.StringIO()):
            code3, _ = G.verdict(G.report([b], "x"))
        check("not run without VT or from-above beats", code3 == 1)

        print("download")
        import wfdb
        calls = []

        def flaky(db, dl_dir, records=None, **kw):
            name = records[0]
            calls.append(name)
            if name == "I05" or (name == "I03" and calls.count("I03") < 3):
                raise RuntimeError("502 Error: Bad Gateway")
        real_dl = wfdb.dl_database
        wfdb.dl_database = flaky
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                failed = G.download_incart(root / "dl", tries=3, wait=0)
        finally:
            wfdb.dl_database = real_dl
        check("download: one record at a time, a 502 retried, the rest carry on",
              failed == ["I05"] and calls.count("I03") == 3 and calls.count("I05") == 3
              and len(set(calls)) == 75, f"failed {failed}")

        print("SVDB split")
        from munji_ai.data.loader import _patient_id
        from munji_ai.data.registry import get
        from munji_ai.data.splits import assign
        sv = root / "svdb"
        sv.mkdir()
        names = [str(k) for k in range(800, 830)]
        for k in names:
            (sv / f"{k}.hea").write_text("")
        want = {k for k in names if assign(_patient_id(get("svdb"), k)) != "test"}
        got = {p.stem for p in G.svdb_records(sv)}
        check("SVDB: train and validation patients only", got == want and len(want) < len(names),
              f"{len(got)} of {len(names)}")

        print("end to end")
        import torch
        from munji_ai.models import delineator as Dm
        ck = root / "delineator.pt"
        torch.save({"state_dict": Dm.build().state_dict(), "epoch": 0, "trained_on": "nothing"}, ck)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = G.main(["--checkpoint", str(ck), "--incart", str(inc), "--sets", "incart"])
        check("runs with an untrained model and gives a verdict", rc in (0, 1, 2) and "GATE B" in out.getvalue(),
              f"rc {rc}")
        real = Dm.predict_long
        Dm.predict_long = lambda model, y, **kw: predict(y)
        try:
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                rc = G.main(["--checkpoint", str(ck), "--incart", str(inc), "--sets", "incart", "svdb",
                             "--svdb", str(root / "nowhere")])
        finally:
            Dm.predict_long = real
        text = out.getvalue()
        check("with the true spans: PASS through main", rc == 0 and "PRIMARY  ->  PASS" in text, f"rc {rc}")
        check("a missing SVDB is reported, not fatal", "svdb: no records" in text)
    print("\nALL CHECKS PASSED" if ok else "\nSOME CHECKS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
