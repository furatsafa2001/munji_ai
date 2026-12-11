"""gate_beat_windows: missed-beat matching, where misses sit, the stretch
picker, the gate scored per 5 s piece, and a full run on a made-up cache with
untrained models.

    python tests/test_gate_beat_windows.py
"""

import io
import sys
import tempfile
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from munji_ai import config as C
from munji_ai.data.preprocess import normalize
from munji_ai.data.windows import config_hash
from munji_ai.eval import gate_beat_windows as G
from munji_ai.eval.gated_beat import gate_scores, normalize_rows
from munji_ai.train.train_beat import beat_scores

FAILED = []


def check(what, ok, detail=""):
    print(("ok    " if ok else "FAIL  ") + what + (f"   ({detail})" if detail else ""))
    if not ok:
        FAILED.append(what)


N, PAC, PVC = (C.BEAT_CLASS_ID[k] for k in ("N", "PAC", "PVC"))
IGN = C.BEAT_IGNORE_ID
L = C.window_samples("beat")


def paint(*beats):
    """beats: (centre sample, class id); 20-sample regions."""
    m = np.zeros(L, np.uint8)
    for c, k in beats:
        m[c - 10:c + 10] = k
    return m


# --------------------------------------------------------------- matching
y = paint((500, N), (1000, PVC), (1500, N), (2000, N))
p = paint((505, N), (1010, N), (2030, N))                  # 1500 not found; 1000 found, wrong class
check("a beat found with the wrong class is not missed; a beat with nothing near is",
      G.window_misses(y, p) == (4, 1))
p_far = paint((500 + 40, N))                               # 40 samples = 160 ms: too far
check("150 ms is the limit", G.window_misses(paint((500, N)), p_far) == (1, 1)
      and G.window_misses(paint((500, N)), paint((537, N))) == (1, 0))
p_two = paint((495, N), (505 + 20, N))
check("one model beat cannot match two expert beats",
      G.window_misses(paint((500, N), (530, N)), paint((515, N))) == (2, 1)
      and G.window_misses(paint((500, N), (530, N)), p_two)[1] == 0)
y_ign = paint((500, N))
y_ign[1200:1220] = IGN
check("a model beat on an ignore-marked complex is dropped, and the ignored beat is not counted",
      G.window_misses(y_ign, paint((1210, N))) == (1, 1))
Y = np.stack([y, paint((800, PVC)), paint()])
P = np.stack([p, paint((900, PVC)), paint((100, N))])
nb, nm = G.misses_all(Y, P)
qrs = beat_scores(Y, P)["per_class"]["QRS (any beat)"]
check("agrees with beat_scores' QRS sensitivity",
      abs((1 - nm.sum() / nb.sum()) - qrs["sensitivity"]) < 1e-9, f"{nb.sum()} beats, {nm.sum()} missed")

# ---------------------------------------------------------- concentration
keep = np.array([True, True, False, False])
beats = np.array([10, 10, 10, 10])
missed = np.array([0, 1, 4, 3])
c = G.concentration(keep, beats, missed)
check("beats and misses in refused windows",
      (c["windows_refused"], c["beats_in_refused"], round(c["missed_in_refused"], 3)) == (0.5, 0.5, 0.875))
check("windows with 3+ missed beats and how many the gate refuses", (c["heavy"], c["heavy_refused"]) == (2, 2))
check("sensitivity passed and refused",
      (round(c["sens_passed"], 3), round(c["sens_refused"], 3)) == (0.95, 0.65))
c0 = G.concentration(np.ones(3, bool), np.zeros(3, int), np.zeros(3, int))
check("no beats at all: no division by zero", c0["beats_in_refused"] == 0.0 == c0["missed_in_refused"])
c1 = G.concentration(np.zeros(2, bool), np.array([5, 5]), np.array([1, 0]))
check("no passed window: its sensitivity is unknown, not 1", np.isnan(c1["sens_passed"])
      and abs(c1["sens_refused"] - 0.9) < 1e-12)

# ---------------------------------------------------------------- stretch
rec = np.array(["56", "56", "56", "57", "56"])
off = np.array([40880, 40850, 41000, 40880, 40870]) * C.TARGET_FS
idx = G.in_stretch(rec, off, "56", 40860, 40940, 20.0)
check("stretch: overlapping windows of that record, in time order", idx.tolist() == [1, 4, 0])

# ------------------------------------------------ the gate, per 5 s piece
rng = np.random.default_rng(1)
x = rng.normal(0, 1, L) * np.repeat([1, 1, 6, 1], L // 4) + 0.3     # one loud piece
w = normalize(x)
pieces = w.reshape(4, -1)
check("renormalising pieces of a normalised window = normalising the raw pieces",
      np.abs(normalize_rows(pieces) - normalize_rows(x.reshape(4, -1))).max() < 1e-6)
check("normalize_rows equals preprocess.normalize row by row",
      np.abs(normalize_rows(pieces) - np.stack([normalize(r) for r in pieces])).max() < 1e-12)

from munji_ai.models.beat_segmenter import build as build_beat
from munji_ai.models.quality_gate import build as build_gate

torch.manual_seed(0)
with tempfile.TemporaryDirectory() as d:
    d = Path(d)
    gck, bck = d / "gate.pt", d / "beat.pt"
    torch.save({"state_dict": build_gate().state_dict(), "epoch": 0}, gck)
    torch.save({"state_dict": build_beat().state_dict(), "epoch": 0, "val_beat_f1": 0.5}, bck)
    X = np.stack([w, normalize(rng.normal(0, 1, L))]).astype(np.float32)
    old = gate_scores(X, gck)
    new = gate_scores(X, gck, renormalize=True)
    ref = gate_scores(normalize_rows(X.reshape(-1, L // 4)).reshape(2, L).astype(np.float32), gck)
    check("default unchanged: pieces at the 20 s scale", old.shape == (2, 4))
    check("renormalize=True scores each piece normalised by itself", np.abs(new - ref).max() < 1e-6)
    check("and differs from the default where a piece's scale differs", np.abs(new[0] - old[0]).max() > 0)

    # A full run. No test split in the folder.
    n = 6
    Yc = np.stack([paint((500, N), (1500, PVC), (2500, N))] * n)
    np.savez(d / "beat_val.npz", X=np.stack([normalize(rng.normal(0, 1, L)) for _ in range(n)]).astype(C.CACHE_DTYPE),
             y=Yc, dataset=np.array(["ltafdb"] * 3 + ["svdb"] * 3),
             patient=np.array(["ltafdb:56"] * 3 + ["svdb:800"] * 3),
             record=np.array(["56"] * 3 + ["800"] * 3),
             offset=np.array([40870, 40880, 50000, 0, 10, 20]) * C.TARGET_FS,
             cfg_hash=np.asarray(config_hash("beat")), stage=np.asarray("beat"))
    buf = io.StringIO()
    with redirect_stdout(buf):
        rc = G.main(["--cache", str(d), "--beat-ckpt", str(bck), "--gate-ckpt", str(gck)])
    out = buf.getvalue()
check("full run on the validation cache only", rc == 0 and "The test split was not opened." in out,
      out[-300:] if rc else "")
check("all three sections printed", all(s in out for s in ("1. THE GATE", "2. MISSED BEATS", "3. ltafdb:56")))
stretch = out.split("3. ltafdb:56")[1]
check("the stretch lists the two windows in it, not the one at 50,000 s",
      "40,870" in stretch and "40,880" in stretch and "50,000" not in stretch.split("all 3 cached")[0])

if FAILED:
    print(f"\n{len(FAILED)} check(s) failed")
    sys.exit(1)
print("\nall checks passed")
