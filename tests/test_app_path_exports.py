"""The app's filter where the app and its port read it: config, the beat pipeline, the four model exports and
the raw-signal golden file. No data or checkpoints.

    python tests/test_app_path_exports.py

The golden file is made from data on the machine that holds Icentia11k (python -m munji_ai.export.raw_golden
--tflite); until it is made again with the app's filter, its check here fails and says so.
"""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from munji_ai import config as C  # noqa: E402
from munji_ai.export import raw_golden as G  # noqa: E402
from munji_ai.export.export_tflite import preprocessing_section  # noqa: E402
from munji_ai.inference import pipeline as P  # noqa: E402

ok = True
EXPORTS = ("quality_gate", "beat_segmenter", "rhythm_net", "shockable_net")


def check(name, cond, detail=""):
    global ok
    ok = ok and bool(cond)
    print(f"  {'PASS' if cond else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))


def main() -> int:
    print("Settings and the beat pipeline\n")
    check("the app waits 4 s and steps 0.5 s", C.APP_FILTER_LOOKAHEAD_SEC == 4.0 and C.APP_FILTER_BLOCK_SEC == 0.5)
    x = np.random.default_rng(0).normal(0, 0.1, 30 * C.TARGET_FS) + 0.3
    bp = P.BeatPipeline.__new__(P.BeatPipeline)
    seen = {}
    for app, causal, ref in ((True, False, P.app_model_path), (False, True, P.causal_model_path),
                             (False, False, P.pp.model_path)):
        bp.app, bp.causal = app, causal
        seen[(app, causal)] = np.array_equal(bp._prepare(x, C.TARGET_FS), ref(x, C.TARGET_FS))
    check("BeatPipeline(app=True) filters as the app; causal=True the first device path; neither, as training",
          all(seen.values()), str(seen))
    try:
        P.BeatPipeline(Path("none.pt"), Path("none.pt"), causal=True, app=True)
        both = False
    except ValueError:
        both = True
    check("asking for both device paths is refused", both)

    print("\nThe four model exports\n")
    want = preprocessing_section()
    for name in EXPORTS:
        meta = json.loads((ROOT / "exports" / f"{name}.json").read_text())
        pre = meta.get("preprocessing", {})
        check(f"{name}.json: the app's filter (zero-phase on the stream, 4 s, 0.5 s, notch 60 Hz)",
              pre == want and pre["app_lookahead_s"] == 4.0 and pre["device_notch_hz"] == 60.0
              and "app_model_path" in pre["note"])
    old = [p.name for p in (ROOT / "exports").glob("*.json") if p.name != "beat_path_raw_golden.json"
           and ("causal_model_path" in p.read_text() or "filters forward only" in p.read_text())]
    check("no export still describes the forward-only path", not old, ", ".join(old))

    print("\nThe raw-signal golden file\n")
    path = ROOT / "exports" / "beat_path_raw_golden.json"
    gold = json.loads(path.read_text()) if path.exists() else {}
    f, gf = G.filter_coefficients(), gold.get("filters", {})
    made_now = "zi" in gf
    check("made with the app's filter (else: python -m munji_ai.export.raw_golden --tflite)", made_now,
          "made with the forward-only path" if gf and not made_now else "")
    if made_now:
        check("its coefficients, steady state, block and look-ahead are the app's",
              np.allclose(gf["sos"], f["sos"], atol=1e-15) and np.allclose(gf["zi"], f["zi"], atol=1e-15)
              and gf["block_samples"] == f["block_samples"] and gf["lookahead_samples"] == f["lookahead_samples"])
        worst = max(float(np.max(np.abs(G.model_path(np.asarray(c["raw_mv"])) - np.asarray(c["model_path_mv"]))))
                    for c in gold["cases"])
        check("every case's filtered signal is what the app's filter gives (within 1e-6 mV)", worst < 1e-6,
              f"largest difference {worst:.1e} mV")

    print("\n" + ("ALL CHECKS PASSED" if ok else "FAILURES ABOVE"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
