"""The delineator on synthetic WFDB records, without PhysioNet.

LUDB-like records (500 Hz, leads i and v5, one annotation file per lead,
'(' wave ')' marks for P, QRS and T), some with narrow and some with wide QRS.
The checks are about plumbing: reading the marks into masks, the IGNORE
stretch, the split, reading boundaries back off a mask, the scores, the
model's shapes, the loss leaving IGNORE out, a short training run that saves
a checkpoint, and the gate running end to end on the harness. They say
nothing about how well the delineator works on real ECG.

    python tests/test_delineation.py
"""

import contextlib
import io
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from munji_ai.data import delineation as D  # noqa: E402

ok = True


def check(name, cond, detail=""):
    global ok
    ok = ok and bool(cond)
    print(f"  {'PASS' if cond else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))


def g(u, s):
    return np.exp(-0.5 * (u / s) ** 2)


# wave extents in seconds from the R peak: (onset, end)
WAVES = {"narrow": {"P": (-0.22, -0.13), "QRS": (-0.045, 0.045), "T": (0.20, 0.42)},
         "wide": {"P": (-0.26, -0.17), "QRS": (-0.080, 0.095), "T": (0.22, 0.46)}}


def ecg(kind, fs, sec, bpm, seed):
    """Signal (mV) and the expert's spans [(class, onset, end)] in samples."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(sec * fs)) / fs
    y = np.zeros_like(t)
    spans = []
    for b in np.arange(0.6, sec - 0.6, 60.0 / bpm):
        w = WAVES[kind]
        for cls, (a, e) in w.items():
            c, half = b + (a + e) / 2, (e - a) / 2
            amp = {"P": 0.15, "QRS": 1.0, "T": 0.3}[cls]
            y += amp * g(t - c, half / 2.5)
            spans.append((cls, int(round((b + a) * fs)), int(round((b + e) * fs))))
    return y + rng.normal(0, 0.01, t.size), spans


def write_ludb(root: Path, n: int, fs: int = 500, sec: float = 10.0) -> list:
    import wfdb
    root.mkdir(parents=True, exist_ok=True)
    names = []
    for k in range(1, n + 1):
        kind = "wide" if k % 3 == 0 else "narrow"
        sig = []
        spans_all = []
        for ld, sgn in (("i", 1.0), ("v5", -1.0 if k % 4 == 0 else 1.0)):
            y, spans = ecg(kind, fs, sec, 60 + 3 * (k % 6), seed=k * 7 + len(ld))
            sig.append(sgn * y)
            spans_all.append((ld, spans))
        name = str(k)
        wfdb.wrsamp(name, fs=fs, units=["mV", "mV"], sig_name=["i", "v5"],
                    p_signal=np.stack(sig, axis=1), fmt=["16", "16"], write_dir=str(root))
        for ld, spans in spans_all:
            smp, sym = [], []
            for cls, a, e in sorted(spans, key=lambda s: s[1]):
                mid = (a + e) // 2
                smp += [a, mid, e]
                sym += ["(", {"P": "p", "QRS": "N", "T": "t"}[cls], ")"]
            # wfdb writes letter-only extensions: write under one, rename to the lead's
            wfdb.wrann(name, "tmpann", np.array(smp), sym, write_dir=str(root))
            (root / f"{name}.tmpann").rename(root / f"{name}.{ld}")
        names.append(name)
    return names


def main() -> int:
    import torch

    print("marks and masks")
    sym = ["(", "p", ")", "+", "(", "N", ")", "~", "(", "t", ")", "(", "V", ")"]
    smp = [10, 20, 30, 31, 50, 60, 70, 71, 100, 120, 140, 160, 170, 185]
    sp = D.wave_spans(sym, smp)
    check("wave_spans reads P, QRS, T and a V beat as QRS, skips rhythm and noise marks",
          sp == [("P", 10, 30), ("QRS", 50, 70), ("T", 100, 140), ("QRS", 160, 185)], str(sp))
    m = D.to_mask(sp, 400, 500, 250)
    check("to_mask halves 500 Hz to 250 Hz", m.size == 200)
    check("IGNORE before the first onset and after the last end",
          (m[:5] == D.IGNORE).all() and (m[93:] == D.IGNORE).all(), f"{m[:6]} {m[92:95]}")
    check("classes inside, background between", m[10] == 1 and m[30] == 2 and m[60] == 3 and m[20] == 0)
    mk = np.zeros(250, np.int8)
    mk[10:13] = 2                                   # 12 ms: under MIN_WAVE_MS for QRS
    mk[50:75] = 2                                   # 100 ms
    mk[100:120] = 1
    w = D.mask_to_waves(mk)
    check("mask_to_waves drops a 12 ms QRS and keeps the rest", w == [("QRS", 50, 74), ("P", 100, 119)], str(w))
    on, end = D.qrs_bounds(mk)
    check("qrs_bounds", list(on) == [50] and list(end) == [74])

    print("scores")
    true = np.full(300, D.IGNORE, np.int8)
    true[20:280] = 0
    true[50:75] = 2
    true[150:175] = 2
    true[200:230] = 3
    s = D.wave_scores([true], [true.clip(0)])
    q = s["QRS"]
    check("a perfect mask: QRS F1 1, duration error 0", q["f1"] == 1.0 and q["duration"] == (0.0, 0.0), str(q))
    pred = true.clip(0).copy()
    pred[148:150] = 2                               # QRS starts 2 samples (8 ms) early
    pred[0:20] = 2                                  # a "QRS" over IGNORE: must not count
    s = D.wave_scores([true], [pred])
    check("a QRS 8 ms longer reads +4 ms mean duration error over two beats",
          abs(s["QRS"]["duration"][0] - 4.0) < 1e-9, str(s["QRS"]["duration"]))
    check("predictions over IGNORE are not scored", s["QRS"]["ppv"] == 1.0, str(s["QRS"]["ppv"]))

    print("split")
    names = [str(k) for k in range(1, 201)]
    sp = {n: D.ludb_split(n) for n in names}
    check("every LUDB record has one split, the same every time", sp == {n: D.ludb_split(n) for n in names})
    cnt = {k: sum(v == k for v in sp.values()) for k in ("train", "val", "test")}
    check("train, val and test all present over 200 records", all(cnt.values()), str(cnt))

    print("model")
    from munji_ai.models.delineator import build, predict_long
    from munji_ai.train.train_delineator import loss_fn
    model = build()
    for L in (2000, 2500, 3751):
        check(f"forward on {L} samples", tuple(model(torch.randn(2, L)).shape) == (2, 4, L))
    check("predict_long on 37 s", predict_long(model, np.random.randn(9250)).shape == (9250,))
    check("predict_long on 3 s (shorter than a window)", predict_long(model, np.random.randn(750)).shape == (750,))
    logits = torch.randn(2, 4, 400)
    tgt = torch.full((2, 400), D.IGNORE)
    tgt[:, 100:300] = torch.randint(0, 4, (2, 200))
    w = torch.ones(4)
    a = float(loss_fn(logits, tgt, w))
    tgt3 = tgt.clone()
    lg = logits.clone()
    lg[:, :, :100] = torch.randn(2, 4, 100) * 10    # different logits over IGNORE only
    b = float(loss_fn(lg, tgt3, w))
    check("the loss ignores IGNORE samples", abs(a - b) < 1e-5, f"{a:.6f} vs {b:.6f}")

    print("end to end on synthetic LUDB")
    from munji_ai.train.train_delineator import train
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "ludb"
        write_ludb(root, 60)
        tr, va = D.build_ludb(root, "train"), D.build_ludb(root, "val")
        check("build_ludb reads both leads of each record", len(tr["X"]) == 2 * len(set(tr["record"])),
              f"{len(tr['X'])} rows, {len(set(tr['record']))} records")
        check("masks carry P, QRS and T", all((tr["Y"] == i).any() for i in (1, 2, 3)))
        check("train and val records are disjoint", not set(tr["record"]) & set(va["record"]))
        ck = Path(tmp) / "delineator.pt"
        import munji_ai.train.train_delineator as T
        T.MIN_QRS_F1 = 0.0                          # a 3-epoch synthetic run only has to save something
        with contextlib.redirect_stdout(io.StringIO()):
            best = train(tr, va, ck, epochs=3, batch=16, device="cpu")
        check("training saves a checkpoint", ck.exists() and best["epoch"] is not None, str(best.get("epoch")))
        out = io.StringIO()
        import importlib.util
        spec = importlib.util.spec_from_file_location("delineator_gate", ROOT / "experiments" / "delineator_gate.py")
        gate = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(gate)
        with contextlib.redirect_stdout(out):
            rc = gate.main(["--checkpoint", str(ck), "--ludb", str(root), "--sets", "ludb"])
        text = out.getvalue()
        check("the gate runs on the LUDB test split and gives a verdict", rc in (0, 2) and "GATE A" in text
              and "PRIMARY  LUDB V5 test" in text, f"rc {rc}")
        qd = gate.harness()
        model, _ = gate.load_model(ck)
        rec = next(p for p in sorted(root.glob("*.hea")) if D.ludb_split(p.stem) == "test")

        def failing(*_a, **_k):
            raise RuntimeError("baseline failed")
        qd.delineate = failing                       # a baseline that fails must not touch the delineator's bounds
        rows, _ = gate.rows_for(qd, "ludb", rec, model, ("dwt", "cwt"), "cpu")
        check("baselines never overwrite the delineator's bounds",
              rows and all(np.isfinite(r[gate.UNET][0]).any() for r in rows)
              and all(np.isnan(r["dwt"][0]).all() for r in rows))
        n_test = sum(D.ludb_split(str(k)) == "test" for k in range(1, 61))
        check("the gate reads only the test-split records", f"from {n_test} records" in text, f"{n_test} test records")
    print("\nALL CHECKS PASSED" if ok else "\nSOME CHECKS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
