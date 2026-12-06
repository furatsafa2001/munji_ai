"""hard_patients: timing and shape on a synthetic ECG with known PACs and PVCs.

    python tests/test_hard_patients.py
"""

import io
import sys
import tempfile
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from munji_ai import config as C
from munji_ai.data.windows import config_hash, paint_mask
from munji_ai.eval import hard_patients as HP

FS = C.TARGET_FS
L = C.window_samples("beat")
STRIDE = L // 2
WAVES = {   # (amplitude, offset s, width s) for P, QRS, S, T
    "N": ((0.12, -0.18, 0.022), (1.0, 0.0, 0.008), (-0.18, 0.028, 0.010), (0.28, 0.22, 0.045)),
    "PAC": ((0.08, -0.12, 0.018), (1.0, 0.0, 0.008), (-0.18, 0.028, 0.010), (0.28, 0.22, 0.045)),
    "PVC": ((1.3, 0.0, 0.030), (-0.45, 0.30, 0.060)),
}


def synth(seconds=60.0, rr=0.8, seed=0):
    """Normal beats every rr s; every 6th beat a PAC or a PVC (alternating),
    coupled at 0.6 rr, a PVC followed by a full compensatory pause."""
    rng = np.random.default_rng(seed)
    n = int(seconds * FS)
    x = rng.normal(0, 0.01, n)
    t, k, peaks, kinds = 0.5, 0, [], []
    while t < seconds - 0.6:
        kind = "N"
        if k % 6 == 5:
            kind = "PAC" if (k // 6) % 2 == 0 else "PVC"
        c = int(t * FS)
        for amp, o, w in WAVES[kind]:
            m, s = c + int(o * FS), max(int(w * FS), 1)
            lo, hi = max(m - 4 * s, 0), min(m + 4 * s, n)
            if hi > lo:
                x[lo:hi] += amp * np.exp(-0.5 * ((np.arange(lo, hi) - m) / s) ** 2)
        peaks.append(c)
        kinds.append(kind)
        nxt = 0.6 * rr if (k + 1) % 6 == 5 else rr
        if kind == "PVC":
            nxt = 1.4 * rr
        t += nxt
        k += 1
    return x, np.array(peaks), np.array(kinds, dtype="<U3")


def windows(x, peaks, kinds):
    X, Y, offs = [], [], []
    for o in range(0, len(x) - L + 1, STRIDE):
        sel = (peaks >= o) & (peaks < o + L)
        X.append(x[o:o + L])
        Y.append(paint_mask(L, peaks[sel] - o, kinds[sel]))
        offs.append(o)
    return np.asarray(X), np.asarray(Y, np.uint8), np.asarray(offs, np.int64)


def main():
    ok = True

    def check(name, cond, detail=""):
        nonlocal ok
        ok &= bool(cond)
        print(f"  {'PASS' if cond else 'FAIL'}  {name}  {detail}")

    x, peaks, kinds = synth()
    X, Y, offs = windows(x, peaks, kinds)
    xl, pl, kl = synth(seconds=300.0, seed=2)        # long enough for 20+ of each ectopic class
    XL, YL, ol = windows(xl, pl, kl)

    print("1. timing and shape in one window")
    rows = HP.window_beats(X[0], Y[0])
    by = {c: [r for r in rows if r["cls"] == C.BEAT_CLASS_ID[c]] for c in ("N", "PAC", "PVC")}
    pre = {c: HP._med(by[c], "pre") for c in by}
    qc = {c: HP._med(by[c], "qrs_corr") for c in by}
    check("normal beats are on time", abs(pre["N"] - 1.0) < 0.05, f"{pre['N']:.2f}")
    check("PACs and PVCs read early", 0.55 < pre["PAC"] < 0.65 and 0.55 < pre["PVC"] < 0.65,
          f"PAC {pre['PAC']:.2f}, PVC {pre['PVC']:.2f}")
    check("a PVC is followed by a long pause", HP._med(by["PVC"], "post") > 1.3,
          f"{HP._med(by['PVC'], 'post'):.2f}")
    check("a PAC's QRS looks normal, a PVC's does not", qc["PAC"] > 0.95 and qc["PVC"] < 0.8,
          f"PAC {qc['PAC']:.2f}, PVC {qc['PVC']:.2f}")
    check("edge beats are left out", all(r["s"] > 0 and r["e"] < L for r in rows))

    print("\n2. each beat once across overlapping windows")
    n = len(X)
    got = HP.collect(X, Y, Y.copy(), np.array(["ds"] * n), np.array(["p1"] * n),
                     np.array(["r"] * n), offs)["p1"]
    inside = ((peaks > 20) & (peaks < offs[-1] + L - 20)).sum()
    check("beats counted once", abs(len(got) - inside) <= 2, f"{len(got)} rows, {inside} beats")
    check("a perfect model catches every ectopic beat",
          all(r["pred"] == r["cls"] for r in got if r["cls"] != C.BEAT_CLASS_ID["N"]))

    print("\n3. rhythm lookup")
    rh = HP.Rhythm(Path("nowhere"))
    rh.cache[("ds", "r")] = [(0, 5000, "NSR"), (5000, 20000, "AF")]
    check("the label covering a sample", rh.at("ds", "r", 100) == "NSR" and rh.at("ds", "r", 6000) == "AF")
    check("an unreadable record is unknown", rh.at("ds", "missing", 10) == "unknown")
    check("not read when switched off", HP.Rhythm(None).at("ds", "r", 10) == "not read")

    print("\n4. end to end, random-weight model")
    import torch
    from munji_ai.models.beat_segmenter import build
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        torch.manual_seed(0)
        torch.save({"state_dict": build().state_dict(), "epoch": 1}, d / "m.pt")
        x2, p2, k2 = synth(seed=1)
        X2, Y2, o2 = windows(x2, p2, k2)
        XX, YY = np.concatenate([XL, X2]), np.concatenate([YL, Y2])
        pats = np.array(["ltafdb:47"] * len(XL) + ["icentia11k:p1"] * len(X2))
        np.savez(d / "beat_val.npz", X=XX.astype(C.CACHE_DTYPE), y=YY,
                 dataset=np.array([p.split(":")[0] for p in pats]), patient=pats,
                 record=np.array(["r1"] * len(XL) + ["r2"] * len(X2)),
                 offset=np.concatenate([ol, o2]), cfg_hash=np.asarray(config_hash("beat")),
                 stage=np.asarray("beat"))
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = HP.main(["--ckpt", str(d / "m.pt"), "--cache", str(d), "--no-rhythm",
                          "--patient", "ltafdb:47", "--patient", "nobody:1", "--out", str(d / "pics")])
        out = buf.getvalue()
        check("runs through", rc == 0 and "SUMMARY" in out and "reference" in out)
        check("a patient not in val is skipped", "nobody:1: not a validation patient" in out)
        pics = sorted(p.name for p in (d / "pics").glob("*.png"))
        check("pictures written", "ltafdb_47_shapes.png" in pics and any("window" in p for p in pics), str(pics))
        if not ok:
            print(out)

    print("\n" + ("ALL CHECKS PASSED" if ok else "FAILURES ABOVE"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
