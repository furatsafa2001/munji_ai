"""The device's 60 Hz notch against the 50 Hz notch the training data went through.

    python tests/test_device_notch.py

config.MAINS_HZ stays 50 (it is in every cache's fingerprint); the app's
filter (pipeline.app_model_path, since 14 Dec 2026) and the first device path
(pipeline.causal_model_path, kept to compare) notch at config.DEVICE_MAINS_HZ,
the Saudi grid's 60 Hz. This checks the claim in config: inside the model band
the two differ by a negligible amount, so the models see the same signal.
"""

import sys
from pathlib import Path

import numpy as np
from scipy import signal as sig

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from munji_ai import config as C
from munji_ai.data import windows as W
from munji_ai.inference import pipeline as P

FAILED = []


def check(what, ok):
    print(("ok    " if ok else "FAIL  ") + what)
    if not ok:
        FAILED.append(what)


def gain_db(freq_hz, f):
    b, a = sig.iirnotch(freq_hz, C.NOTCH_Q, C.TARGET_FS)
    _, h = sig.freqz(b, a, worN=f, fs=C.TARGET_FS)
    return 20 * np.log10(np.abs(h))


f = np.linspace(C.MODEL_BAND[0], C.MODEL_BAND[1], 4000)
train = 2 * gain_db(C.MAINS_HZ, f)          # filtfilt: the gain counts twice
device = gain_db(C.DEVICE_MAINS_HZ, f)      # causal, once
diff = float(np.max(np.abs(train - device)))
print(f"largest gain difference over {C.MODEL_BAND[0]}-{C.MODEL_BAND[1]} Hz: {diff:.4f} dB")
check("training notch and device notch differ by under 0.06 dB in the model band", diff < 0.06)
check("each notch alone takes under 0.06 dB anywhere in the model band",
      float(np.max(np.abs(train))) < 0.06 and float(np.max(np.abs(device))) < 0.06)
app = 2 * gain_db(C.DEVICE_MAINS_HZ, f)     # the app's filter runs forward and back: twice too
diff_app = float(np.max(np.abs(train - app)))
print(f"the app's filter (forward and back): largest gain difference {diff_app:.4f} dB")
check("training notch and the app's notch, both forward and back, differ by under 0.06 dB in the model band",
      diff_app < 0.06 and float(np.max(np.abs(app))) < 0.06)
check("the device notch sits on the Saudi grid, 60 Hz", C.DEVICE_MAINS_HZ == 60.0)
check("the training notch is unchanged, so no cache is rebuilt", C.MAINS_HZ == 50.0)
stages = ("quality", "beat", "rhythm", "shockable")
before = {s: W.config_hash(s) for s in stages} | {"all": W.config_hash()}
saved, C.DEVICE_MAINS_HZ = C.DEVICE_MAINS_HZ, 50.0
after = {s: W.config_hash(s) for s in stages} | {"all": W.config_hash()}
C.DEVICE_MAINS_HZ = saved
check("DEVICE_MAINS_HZ is in no cache's fingerprint", before == after)

# The causal notch also delays the signal a little. Its group delay in the
# QRS band (5 to 30 Hz) against the 50 Hz one the drift was measured with.
w = np.linspace(5.0, 30.0, 500)
def delay_ms(freq_hz):
    b, a = sig.iirnotch(freq_hz, C.NOTCH_Q, C.TARGET_FS)
    _, gd = sig.group_delay((b, a), w=w, fs=C.TARGET_FS)
    return gd * 1000.0 / C.TARGET_FS
d50, d60 = delay_ms(C.MAINS_HZ), delay_ms(C.DEVICE_MAINS_HZ)
print(f"notch group delay 5-30 Hz: 50 Hz up to {d50.max():.3f} ms, 60 Hz up to {d60.max():.3f} ms")
check("the 60 Hz notch's delay in the QRS band differs from the 50 Hz one by under 1 ms",
      float(np.max(np.abs(d60 - d50))) < 1.0)

# The device-side filters in the pipeline use the device notch: a 60 Hz tone is
# removed, a 50 Hz one is not touched by the notch (only by the band-pass).
t = np.arange(20 * C.TARGET_FS) / C.TARGET_FS
for name in ("app_model_path", "causal_model_path"):
    y = getattr(P, name)(np.sin(2 * np.pi * 60.0 * t), C.TARGET_FS)[C.TARGET_FS * 5:]
    rms = float(np.sqrt(np.mean(y ** 2)))
    check(f"pipeline.{name} removes a 60 Hz tone (rms left {rms:.4f})", rms < 0.01)

if FAILED:
    print(f"\n{len(FAILED)} check(s) failed")
    sys.exit(1)
print("\nall checks passed")
