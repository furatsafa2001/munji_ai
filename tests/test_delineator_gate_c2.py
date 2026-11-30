"""Gate C2 on synthetic records, without PhysioNet.

Gaussian beats the rate engine's detector finds, narrow at rest and wide in a
VT stretch, and a stand-in delineator (a threshold) for the width. The checks
are about plumbing: the width table and rule, one record through the template
rule and the width rule on the same beats, scoring, sinus tachycardia staying
quiet, and the script end to end. They say nothing about how well the
delineator works on real ECG.

    python tests/test_delineator_gate_c2.py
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

spec = importlib.util.spec_from_file_location("delineator_gate_c2", ROOT / "experiments" / "delineator_gate_c2.py")
G = importlib.util.module_from_spec(spec)
spec.loader.exec_module(G)

FS = 250
ok = True


def check(name, cond, detail=""):
    global ok
    ok = ok and bool(cond)
    print(f"  {'PASS' if cond else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))


def ecg(parts, seed=0):
    """[(bpm, seconds, sigma ms)] -> signal with Gaussian QRS, and the end time."""
    t, beats = 1.0, []
    for bpm, sec, sd in parts:
        end = t + sec
        while t < end:
            beats.append((t, sd))
            t += 60.0 / bpm
    n = int((t + 1.0) * FS)
    tt = np.arange(n) / FS
    x = np.zeros(n)
    for c, sd in beats:
        lo, hi = int((c - 0.3) * FS), int((c + 0.3) * FS)
        x[lo:hi] += np.exp(-0.5 * ((tt[lo:hi] - c) / (sd / 1000.0)) ** 2)
    return x + np.random.default_rng(seed).normal(0, 0.01, n), t + 1.0


def threshold(y):
    y = np.asarray(y)
    return np.where(y > 0.25 * max(float(y.max()), 1e-9), 2, 0).astype(np.int8)


def record(x, starts, labels, name="cu99", ds="cudb"):
    from munji_ai.data.loader import Record
    return Record(dataset=ds, name=name, patient=f"{ds}:{name}", signal=x, fs=FS,
                  beat_samples=np.array([0, x.size - 1]), beat_symbols=np.array(["N", "N"]),
                  rhythm_starts=np.array(starts), rhythm_labels=np.array(labels, dtype=object))


VT = [(75, 150, 12), (150, 60, 35), (75, 90, 12)]


def main() -> int:
    print("pieces")
    ends = np.array([40 * FS, 45 * FS])
    b = np.arange(0, 45 * FS, int(0.4 * FS))             # 150 bpm
    wbeats = [b[b < e] for e in ends]
    pos = b
    wpos = np.full(b.size, 150.0)
    wt = G.width_table(ends, wbeats, pos, wpos, 90.0, FS)
    check("width table: 150 bpm, +60 ms over 30 s of beats", wt["ok"].all() and np.allclose(wt["bpm"], 150, atol=1)
          and np.allclose(wt["change"], 60), f"{wt['bpm']}, {wt['change']}")
    check("width rule fires over 120 and 100 bpm", G.width_cond(wt, 120).all() and G.width_cond(wt, 100).all())
    wpos2 = wpos.copy()
    wpos2[::5] = np.nan                                    # a fifth unmeasured: still judged
    wpos3 = np.full(b.size, np.nan)
    wpos3[::3] = 150.0                                     # a third measured: not judged
    check("needs at least half the beats measured", np.isfinite(G.width_table(ends, wbeats, pos, wpos2, 90.0, FS)["change"]).all()
          and np.isnan(G.width_table(ends, wbeats, pos, wpos3, 90.0, FS)["change"]).all())

    print("one record")
    x, dur = ecg(VT)
    rec = record(x, [0, int(151 * FS), int(211 * FS)], ["(N", "(VT", "(N"])
    r = G.process(rec, threshold, negative=False, step=G.T.POS_STEP)
    ep = r["episodes"][0] if r["episodes"] else {}
    check("the template stretch gives a baseline", np.isfinite(r["baseline"]) and 25 <= r["baseline"] <= 50,
          str(r["baseline"]))
    check("VT beats measured and wider than the baseline", ep and ep["found"] > 0.9 and ep["change"] > 50,
          str({k: ep.get(k) for k in ("found", "width", "change", "rate_det")}))
    sc = G.T.score([r], G.PRIMARY)
    check("the width rule catches the VT, no false alert", sc["long"] == [1, 1] and not sc["false"],
          f"{sc['long']}, {dict(sc['false'])}")
    names = list(r["alerts"])
    check("template configurations and their unions are scored on the same beats",
          sum(n.startswith("template: ") and not n.endswith("OR width") for n in names) == len(G.TEMPLATE_CONFIGS)
          and sum(n.endswith("OR width") for n in names) == len(G.TEMPLATE_CONFIGS))
    xs, _ = ecg([(75, 150, 12), (140, 90, 12), (75, 60, 12)], seed=1)
    rs = G.process(record(xs, [0], ["(N"], name="cu98"), threshold, negative=False, step=G.T.POS_STEP)
    check("sinus tachycardia at 140, same width: no width alert", rs["alerts"][G.PRIMARY].size == 0,
          str(rs["alerts"][G.PRIMARY]))

    print("end to end")
    import torch
    import wfdb
    from munji_ai.data.loader import _patient_id
    from munji_ai.data.registry import get
    from munji_ai.data.splits import assign

    def free(ds, names):
        return next(n for n in names if assign(_patient_id(get(ds), n)) != "test")
    with tempfile.TemporaryDirectory() as td:
        raw = Path(td)
        cu = free("cudb", [f"cu{k:02d}" for k in range(50, 99)])
        ns = free("nsrdb", [str(k) for k in range(90000, 90100)])
        (raw / "cudb").mkdir()
        (raw / "nsrdb").mkdir()
        wfdb.wrsamp(cu, fs=250, units=["mV"], sig_name=["ECG"], p_signal=x[:, None], fmt=["16"],
                    write_dir=str(raw / "cudb"))
        wfdb.wrann(cu, "atr", np.array([0, int(151 * 250), int(211 * 250)]), ["+", "+", "+"],
                   aux_note=["(N", "(VT", "(N"], write_dir=str(raw / "cudb"))
        y, dn = ecg([(70, 300, 12), (115, 120, 12), (70, 120, 12)], seed=2)
        n128 = int(dn * 128)
        y128 = np.interp(np.arange(n128) / 128.0, np.arange(y.size) / 250.0, y)
        wfdb.wrsamp(ns, fs=128, units=["mV"], sig_name=["ECG1"], p_signal=y128[:, None], fmt=["16"],
                    write_dir=str(raw / "nsrdb"))
        bt = np.arange(1.0, dn - 1.0, 60.0 / 70)
        wfdb.wrann(ns, "atr", np.round(bt * 128).astype(int), ["N"] * bt.size, write_dir=str(raw / "nsrdb"))
        from munji_ai.models import delineator as Dm
        ck = raw / "delineator.pt"
        torch.save({"state_dict": Dm.build().state_dict(), "epoch": 0, "trained_on": "nothing"}, ck)
        args = ["--checkpoint", str(ck), "--raw", str(raw), "--positives", "cudb", "--negatives", "nsrdb"]
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = G.main(args)
        check("runs with an untrained model and gives a verdict", rc in (0, 1, 2) and "GATE C2" in out.getvalue(),
              f"rc {rc}")
        real = Dm.predict_long
        Dm.predict_long = lambda model, y, **kw: threshold(y)
        try:
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                rc = G.main(args)
        finally:
            Dm.predict_long = real
        text = out.getvalue()
        line = next((ln for ln in text.splitlines() if ln.startswith(G.PRIMARY)), "")
        check("the stand-in catches the VT through main, no false alert on NSRDB", "1/1" in line
              and line.rstrip().endswith("0.00"), line)
        check("verdict against the template rule measured in the same run", "GATE C2" in text
              and "best template rule here" in text and rc in (0, 2), f"rc {rc}")
    print("\nALL CHECKS PASSED" if ok else "\nSOME CHECKS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
