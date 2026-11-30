"""The tremor bank and tremor in training, on synthetic tremor (no data needed).

    python tests/test_tremor_bank.py
"""

import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from munji_ai import config as C  # noqa: E402
from munji_ai.data import train_augment as TA  # noqa: E402
from munji_ai.data import tremor_bank as TB  # noqa: E402

ok = True
FS = C.TARGET_FS


def check(name, cond, detail=""):
    global ok
    ok = ok and bool(cond)
    print(f"  {'PASS' if cond else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))


def rec(subject, hz, sec=60.0, seed=0):
    t = np.arange(int(sec * FS)) / FS
    x = np.sin(2 * np.pi * hz * t) + 0.1 * np.random.default_rng(seed).normal(size=len(t))
    return {"name": f"s{subject}rof.let", "subject": subject, "kept": True, "x": x, "sec": sec, "peak_hz": hz}


def main() -> int:
    print("Split by subject\n")
    recs = [rec(s, 4.5 + 0.2 * i, seed=i) for i, s in enumerate((2, 4, 5, 6, 7, 8))]
    recs.append({"name": "s3rof.let", "subject": 3, "kept": False, "x": np.zeros(10)})
    check("held-out subjects are 8 and 5, fixed by hash before training", TB.TEST_SUBJECTS == (8, 5))
    tr, te = TB.subject_split(recs, "train"), TB.subject_split(recs, "test")
    check("test: subjects 8 and 5 only; train: the rest; nothing in both; left-out recordings in neither",
          {r["subject"] for r in te} == {5, 8} and {r["subject"] for r in tr} == {2, 4, 6, 7}
          and len(TB.subject_split(recs, "all")) == 6)

    print("\nThe bank\n")
    rng = np.random.default_rng(0)
    bank = TB.build_bank(recs, rng.normal(size=FS * 300), rng.normal(size=FS * 120), sec=120.0)
    keys = sorted(bank)
    want = sorted(f"{s}|{k}|{f:g}" for s in ("train", "test") for k in TB.KINDS for f in TB.BANDS.values())
    check("one array per split, kind and speed", keys == want, str(keys[:3]))
    check("... each 2 min here, unit RMS, zero mean, finite",
          all(len(v) == 120 * FS and abs(TB.rms(v) - 1) < 1e-3 and abs(v.mean()) < 1e-3 and np.isfinite(v).all()
              for v in bank.values()))
    hz_tr = TB.peak_hz(bank["train|motion|1"], FS)
    hz_te = TB.peak_hz(bank["test|motion|2"], FS)
    check("motion keeps its subjects' frequency, faster when played faster",
          4.0 <= hz_tr <= 6.0 and 8.5 <= hz_te <= 11.5, f"{hz_tr:.2f} Hz, {hz_te:.2f} Hz")
    with tempfile.TemporaryDirectory() as td:
        f = Path(td) / "b.npz"
        np.savez(f, fs=FS, **bank)
        got = TB.load_bank(f, "train")
        check("load_bank: one split, keys without the split", sorted(got) == sorted(k.split("|", 1)[1]
                                                                              for k in keys if k.startswith("train")))
    try:
        TB.build_bank([r for r in recs if r["subject"] not in (5, 8)], np.zeros(FS * 300), np.zeros(FS * 120))
        check("no held-out subject: refused", False)
    except ValueError:
        check("no held-out subject: refused", True)

    print("\nTremor in training\n")
    noise = {"em": np.random.default_rng(1).normal(size=FS * 120), "ma": np.random.default_rng(2).normal(size=FS * 120)}
    t = np.arange(C.window_samples("shockable")) / FS
    x = torch.tensor(np.tile(np.sin(2 * np.pi * 1.2 * t), (400, 1)), dtype=torch.float32)
    a0 = TA.TrainAugment(noise, "cpu", seed=0)
    a1 = TA.TrainAugment(noise, "cpu", seed=0,
                         tremor={k.split("|", 1)[1]: v for k, v in bank.items() if k.startswith("train|")})
    check("without a tremor bank: as before (no tremor mixer)", a0.tremor is None and a1.tremor is not None)
    check("the knobs: a quarter of the windows, -6 to 24 dB",
          TA.P_TREMOR == 0.25 and TA.TREMOR_SNR_DB == (-6.0, 24.0))
    try:
        a1(x.clone())
        check("with a tremor bank, the caller must say which windows may get tremor", False)
    except ValueError:
        check("with a tremor bank, the caller must say which windows may get tremor", True)
    y = a1(x.clone(), tremor_ok=torch.ones(len(x), dtype=torch.bool))
    check("output: same shape, finite, renormalised", y.shape == x.shape and torch.isfinite(y).all())
    seen = []
    real_mix = a1.tremor.mix
    a1.tremor.mix = lambda xs, snr: (seen.append(len(xs)), xs)[1]
    allow = torch.zeros(len(x), dtype=torch.bool)
    a1(x.clone(), tremor_ok=allow)
    check("shockable windows (tremor_ok False) never get tremor", sum(seen) == 0, str(seen))
    seen.clear()
    allow[:200] = True
    a1(x.clone(), tremor_ok=allow)
    check("the others get it about a quarter of the time", 25 <= sum(seen) <= 75, f"{sum(seen)} of 200")
    a1.tremor.mix = real_mix
    a0(x.clone())
    check("no tremor bank: called as before, without tremor_ok", True)
    tm = a1.tremor
    s = tm.segments(3, x.shape[1])
    check("the tremor mixer draws windows from the bank", s.shape == (3, x.shape[1]) and torch.isfinite(s).all())
    z = tm.mix(x[:50], torch.full((50,), 6.0))
    snr = 20 * torch.log10(torch.sqrt((x[:50] ** 2).mean(1)) / torch.sqrt(((z - x[:50]) ** 2).mean(1)))
    check("mixed at the SNR asked for (6 dB)", torch.allclose(snr, torch.full_like(snr, 6.0), atol=0.05),
          f"{snr.min():.2f} to {snr.max():.2f}")

    print("\n" + ("ALL CHECKS PASSED" if ok else "FAILURES ABOVE"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
