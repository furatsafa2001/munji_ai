"""Checks munji_ai.inference.pipeline.windowed_model_path, the app's filter on trial. No data.

The filter runs the training band-pass with the device's notch forward over the samples as they come, then back
to front over each block once `lookahead` seconds more have arrived. With the whole recording ahead it must be
scipy's sosfiltfilt with no padding, and with the training notch the training filter; cut short, its distance
from that must fall as the look-ahead grows, and no output may use a sample past its block's end plus the
look-ahead. The numbers measured here are the ones filter_window_eval.py's docstring gives.

    python tests/test_windowed_path.py
"""

import sys
from pathlib import Path

import numpy as np
from scipy import signal as sig

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from munji_ai import config as C  # noqa: E402
from munji_ai.data import preprocess as pp  # noqa: E402
from munji_ai.inference import pipeline as P  # noqa: E402

ok = True


def check(name, cond, detail=""):
    global ok
    ok = ok and bool(cond)
    print(f"  {'PASS' if cond else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))


def ecg(seconds, fs, seed=0):
    """Beats with P and T waves, baseline wander (0.3 mV at 0.25 Hz, 0.1 mV at 0.07 Hz), 60 Hz hum, noise."""
    rng = np.random.default_rng(seed)
    n = int(seconds * fs)
    t = np.arange(n) / fs
    x = np.zeros(n)
    beat = 0.4
    while beat < seconds - 0.5:
        for off, amp, wid in ((0.0, 1.0, 0.01), (-0.16, 0.12, 0.025), (0.28, 0.3, 0.06)):
            c, w = int((beat + off) * fs), max(int(wid * fs), 1)
            lo, hi = max(c - 4 * w, 0), min(c + 4 * w, n)
            x[lo:hi] += amp * np.exp(-0.5 * ((np.arange(lo, hi) - c) / w) ** 2)
        beat += 0.85 + 0.05 * rng.standard_normal()
    wander = 0.3 * np.sin(2 * np.pi * 0.25 * t) + 0.1 * np.sin(2 * np.pi * 0.07 * t)
    return x + wander + rng.normal(0, 0.02, n) + 0.05 * np.sin(2 * np.pi * 60 * t) + 0.4


def dist_uv(a, b, fs, skip_s=30.0):
    d = np.abs(np.asarray(a) - np.asarray(b))[int(skip_s * fs):] * 1000.0
    return float(d.max()), float(np.sqrt(np.mean(d * d)))


def main() -> int:
    fs = C.TARGET_FS
    x = ecg(600, fs)
    n = len(x)
    full = sig.sosfiltfilt(P.app_sos(), x, padlen=0)

    print("The cascade\n")
    sos = P.app_sos()
    check("the training band-pass's sections, then one notch section",
          sos.shape == (5, 6) and np.array_equal(sos[:4], pp._sos_bandpass(*C.MODEL_BAND, fs)), str(sos.shape))
    w_, h = sig.sosfreqz(sos, worN=[C.DEVICE_MAINS_HZ, 10.0], fs=fs)
    check("the notch sits on the device's mains, 60 Hz (over 40 dB down there, under 0.1 dB at 10 Hz)",
          20 * np.log10(abs(h[0])) < -40 and abs(20 * np.log10(abs(h[1]))) < 0.1,
          f"{20 * np.log10(abs(h[0])):.1f} dB, {20 * np.log10(abs(h[1])):.3f} dB")

    check("the app's filter is this one at 4 s of look-ahead, in 0.5 s blocks",
          C.APP_FILTER_LOOKAHEAD_SEC == 4.0 and C.APP_FILTER_BLOCK_SEC == 0.5 and P.APP_BLOCK_SEC == 0.5
          and np.array_equal(P.app_model_path(x, fs), P.windowed_model_path(x, fs, 4.0, 0.5)))

    print("\nWith the whole recording ahead\n")
    check("exactly sosfiltfilt(app_sos(), x, padlen=0)", np.array_equal(P.windowed_model_path(x, fs, n / fs + 1), full))
    w50 = P.windowed_model_path(x, fs, n / fs + 1, notch_hz=50.0)
    tr = pp.model_path(x, fs)
    inner = slice(15 * fs, n - 15 * fs)
    d = float(np.max(np.abs(w50[inner] - tr[inner])))
    check("with the training notch (50 Hz): the training filter, away from the recording's first and last 15 s",
          d < 1e-6, f"largest difference {d:.1e} mV")

    print("\nCut short: the look-ahead\n")
    errs = {}
    for look in (1, 2, 3, 4, 6):
        errs[look] = dist_uv(P.windowed_model_path(x, fs, look), full, fs)
        print(f"     {look} s: largest {errs[look][0]:8.3f} uV, RMS {errs[look][1]:7.3f} uV")
    causal = dist_uv(P.causal_model_path(x, fs), full, fs)
    print(f"     forward only (causal_model_path): largest {causal[0]:8.3f} uV, RMS {causal[1]:7.3f} uV")
    looks = sorted(errs)
    check("the distance from the whole-recording cascade falls as the look-ahead grows",
          all(errs[a][0] > errs[b][0] and errs[a][1] > errs[b][1] for a, b in zip(looks, looks[1:])))
    check("4 s: within 10 uV of it everywhere after the first 30 s", errs[4][0] < 10, f"{errs[4][0]:.2f} uV")
    check("4 s: over 100 times nearer to it than the forward-only filter (RMS)", errs[4][1] * 100 < causal[1],
          f"{errs[4][1]:.3f} against {causal[1]:.1f} uV")

    print("\nOn a stream\n")
    look = 4.0
    b = int(round(P.APP_BLOCK_SEC * fs))
    span = b + int(round(look * fs))
    s0 = 30001 - 30001 % b
    y = x.copy()
    y[s0 + span:] += np.random.default_rng(3).normal(0, 1, n - (s0 + span))
    w1, w2 = P.windowed_model_path(x, fs, look), P.windowed_model_path(y, fs, look)
    check("no output uses a sample past its block's end plus the look-ahead",
          np.array_equal(w1[:s0 + b], w2[:s0 + b]))
    check("the next block does use it", not np.array_equal(w1[s0 + b:s0 + 2 * b], w2[s0 + b:s0 + 2 * b]))
    check("the same output whatever the chunk", np.array_equal(P.windowed_model_path(x, fs, look, chunk=7), w1))
    check("0 s of look-ahead: still finite, and still each block both ways",
          np.all(np.isfinite(P.windowed_model_path(x, fs, 0.0))))

    print("\nEdges\n")
    good = True
    for m in (1, 50, b, b + 1, span - 1, span, span + 1, 3 * b + 7):
        z = P.windowed_model_path(x[:m], fs, look)
        good &= len(z) == m and bool(np.all(np.isfinite(z)))
        if m <= span:
            good &= bool(np.array_equal(z, sig.sosfiltfilt(P.app_sos(), x[:m], padlen=0)))
    check("short and uneven lengths: same length, finite, and filtfilt's own output when shorter than a block's span",
          good)
    check("an empty signal gives an empty one", len(P.windowed_model_path(np.zeros(0), fs, look)) == 0)
    x128 = ecg(60, 128, seed=4)
    check("128 Hz in: resampled to 250 Hz as the training path is",
          len(P.windowed_model_path(x128, 128, look)) == len(pp.model_path(x128, 128)))

    print("\nMains\n")
    t = np.arange(20 * fs) / fs
    for hz, notch in ((60.0, None), (50.0, 50.0)):
        out = P.windowed_model_path(np.sin(2 * np.pi * hz * t), fs, look, notch_hz=notch)[5 * fs:-5 * fs]
        rms = float(np.sqrt(np.mean(out ** 2)))
        check(f"a {hz:.0f} Hz tone is removed with the notch at {hz:.0f} Hz", rms < 0.01, f"RMS left {rms:.4f}")

    print("\n" + ("ALL CHECKS PASSED" if ok else "FAILURES ABOVE"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
