"""export_tflite: the beat model's post-processing, the golden picks, and a full
export of the gate and the beat model on a tiny made-up cache.

    python tests/test_export_tflite.py

The full export runs only where the converter installs (Linux, macOS, Colab:
litert-torch); elsewhere that part is skipped and said so. The checks before it
need torch alone.
"""

import importlib.util
import io
import json
import sys
import tempfile
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from munji_ai import config as C
from munji_ai.data.windows import config_hash
from munji_ai.export import export_tflite as E

FAILED = []


def check(what, ok):
    print(("ok    " if ok else "FAIL  ") + what)
    if not ok:
        FAILED.append(what)


# ---------------------------------------------------------------- post-processing
check("60 ms at 250 Hz is 15 samples",
      int(round(C.BEAT_MIN_REGION_MS * C.TARGET_FS / 1000.0)) == 15)
got = [c["expected_beats"] for c in E.postprocess_cases()]
check("14-sample PVC dropped, 15-sample N kept at its centre (84 to 98 -> 91)", got[0] == [[91, "N"]])
check("touching runs judged one by one: N 20..39 -> 30, PVC of 10 dropped", got[1] == [[30, "N"]])
check("a one-sample gap splits a class into two runs, both too short", got[2] == [])
check("runs at both edges are beats: N 0..15 -> 8, PVC 66..85 -> 76, PAC 136..152 -> 144",
      got[3] == [[8, "N"], [76, "PVC"], [144, "PAC"]])
check("even-length run 100..119 -> 110", got[4] == [[110, "N"]])
check("background only gives no beats", got[5] == [])
for c in E.postprocess_cases():
    m = np.concatenate([np.full(n, k) for k, n in c["runs"]])
    check(f"case length matches its runs ({c['length']})", m.size == c["length"])
check("the cases are JSON-ready", json.loads(json.dumps(E.postprocess_cases())) == E.postprocess_cases())

# ---------------------------------------------------------------- golden picks
L = 60
Y = np.zeros((9, L), np.uint8)
ids = {k: C.BEAT_CLASSES.index(k) for k in ("N", "PAC", "PVC")}
Y[0, 5:20] = ids["N"]                                    # normal only
Y[1, 5:20] = ids["N"]
Y[2, 5:20] = ids["PAC"]                                  # PAC, no PVC
Y[3, 5:20], Y[3, 30:45] = ids["PAC"], ids["PVC"]          # both: counts as PVC
Y[4, 30:45] = ids["PVC"]
Y[5, 5:20] = C.BEAT_IGNORE_ID                             # ignore only: no group
pick = E.pick_beat_golden(Y, 1, seed=0)
check("one window from each group, sorted", len(pick) == 3 and list(pick) == sorted(pick))
check("the PVC pick holds a PVC", any((Y[i] == ids["PVC"]).any() for i in pick))
check("the PAC pick has no PVC", any((Y[i] == ids["PAC"]).any() and not (Y[i] == ids["PVC"]).any()
                                     for i in pick))
check("an ignore-only or empty window is never picked", not set(pick) & {5, 6, 7, 8})
check("more than there are: all of each group", len(E.pick_beat_golden(Y, 5)) == 5)

# ---------------------------------------------------------------- a full export
have_conv = importlib.util.find_spec("litert_torch") is not None
have_interp = (importlib.util.find_spec("ai_edge_litert") is not None
               or importlib.util.find_spec("tensorflow") is not None)


def fake_ecg(n, rng):
    t = np.arange(n) / C.TARGET_FS
    x = rng.normal(0, 0.05, n)
    for b in np.arange(rng.uniform(0.1, 0.8), t[-1], rng.uniform(0.6, 1.1)):
        x += np.exp(-((t - b) / 0.012) ** 2) + 0.3 * np.exp(-((t - b - 0.3) / 0.06) ** 2)
    return ((x - np.median(x)) / ((np.percentile(x, 75) - np.percentile(x, 25)) / 1.349 + 1e-8))


def write_cache(d, stage, X, y):
    np.savez(Path(d) / f"{stage}_val.npz", X=np.asarray(X, C.CACHE_DTYPE), y=y,
             dataset=np.array(["fake"] * len(X)), patient=np.array(["p"] * len(X)),
             record=np.array(["r"] * len(X)), offset=np.zeros(len(X), np.int64),
             cfg_hash=np.asarray(config_hash(stage)), stage=np.asarray(stage))


if not (have_conv and have_interp):
    print("partly skipped: the full export needs litert-torch (Linux, macOS, Colab) and a TFLite "
          "interpreter; the checks above ran")
else:
    from munji_ai.models.beat_segmenter import build as build_beat
    from munji_ai.models.quality_gate import build as build_gate

    rng = np.random.default_rng(0)
    torch.manual_seed(0)
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        nq, nb = C.window_samples("quality"), C.window_samples("beat")
        write_cache(d, "quality", [fake_ecg(nq, rng) for _ in range(12)],
                    np.array(["usable", "unusable"] * 6, dtype="<U13"))
        Yb = np.zeros((6, nb), np.uint8)
        Yb[:2, 100:125], Yb[2:4, 300:330], Yb[4:, 500:525] = ids["N"], ids["PVC"], ids["PAC"]
        write_cache(d, "beat", [fake_ecg(nb, rng) for _ in range(6)], Yb)
        for kind, build in (("gate", build_gate), ("beat", build_beat)):
            ckpt = d / f"{kind}.pt"
            torch.save({"state_dict": build().state_dict(), "epoch": 0}, ckpt)
            out1, out2 = d / f"out_{kind}", d / f"out_{kind}_again"
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = E.main(["--model", kind, "--checkpoint", str(ckpt), "--cache", str(d),
                             "--out", str(out1), "--golden", "2"])
            name = E.SPECS[kind]["name"]
            meta = json.loads((out1 / f"{name}.json").read_text())
            gold = json.loads((out1 / f"{name}_golden.json").read_text())
            check(f"{kind}: converted and passed ({meta['verification']})", rc == 0 and
                  meta["verification"]["passed"] and meta["conversion"]["converted_here"])
            check(f"{kind}: json names the checkpoint and the file's SHA-256",
                  meta["checkpoint"]["file"] == ckpt.name and
                  meta["sha256"] == E.sha256(out1 / f"{name}.tflite"))
            if kind == "beat":
                check("beat: output [5000, 4], post-processing written down",
                      meta["output"]["shape"] == [nb, 4] and meta["postprocessing"]["min_region_samples"] == 15)
                check("beat: golden cases agree with their own masks",
                      all(c["expected_beats"] == E.beats_of(np.array(c["expected_mask"])) for c in gold["cases"]))
                check("beat: golden holds the post-processing cases", len(gold["postprocess_cases"]) == 6)
                check("beat: no window's beats differ", meta["verification"]["windows_beats_differ"] == 0)
            else:
                check("gate: both lines checked, no flips",
                      set(meta["verification"]["line_flips"]) == set(C.GATE_MIN_P)
                      and not any(meta["verification"]["line_flips"].values()))
                check("gate: golden outputs are probabilities",
                      all(0.0 <= c["expected"][0] <= 1.0 for c in gold["cases"]))
            with redirect_stdout(io.StringIO()):
                rc2 = E.main(["--model", kind, "--checkpoint", str(ckpt), "--cache", str(d),
                              "--out", str(out2), "--tflite", str(out1 / f"{name}.tflite"),
                              "--converted-with", "test"])
            meta2 = json.loads((out2 / f"{name}.json").read_text())
            check(f"{kind}: --tflite verifies a file made elsewhere, the same file",
                  rc2 == 0 and not meta2["conversion"]["converted_here"]
                  and meta2["sha256"] == meta["sha256"])
            with redirect_stdout(io.StringIO()):
                rc3 = E.main(["--model", kind, "--checkpoint", str(ckpt), "--cache", str(d),
                              "--out", str(out2), "--tflite", str(out2 / f"{name}.tflite"),
                              "--max-windows", "3"])
            meta3 = json.loads((out2 / f"{name}.json").read_text())
            check(f"{kind}: --max-windows is a trial, never marked passed",
                  rc3 == 0 and meta3["verification"].get("trial_only") and not meta3["verification"]["passed"])

if FAILED:
    print(f"\n{len(FAILED)} check(s) failed")
    sys.exit(1)
print("\nall checks passed")
