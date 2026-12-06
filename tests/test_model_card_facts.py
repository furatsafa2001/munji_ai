"""model_card_facts: run lengths, rates, per-patient rows, and a full run on
made-up caches that never include a test split.

    python tests/test_model_card_facts.py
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
from munji_ai.data.windows import config_hash
from munji_ai.eval import model_card_facts as F
from munji_ai.train.train_beat import mask_to_events

FAILED = []


def check(what, ok):
    print(("ok    " if ok else "FAIL  ") + what)
    if not ok:
        FAILED.append(what)


N, PAC, PVC, IGN = tuple(C.BEAT_CLASS_ID[k] for k in ("N", "PAC", "PVC")) + (C.BEAT_IGNORE_ID,)


def mask(*beats, gap=10, width=20):
    out = [np.zeros(gap, np.uint8)]
    for b in beats:
        out += [np.full(width, b, np.uint8), np.zeros(gap, np.uint8)]
    return np.concatenate(out)


check("three PVCs in a row", F.longest_run(mask(N, PVC, PVC, PVC, N), PVC) == 3)
check("a PAC breaks the run", F.longest_run(mask(PVC, PVC, PAC, PVC), PVC) == 2)
check("an ignore-marked beat does not break it", F.longest_run(mask(PVC, IGN, PVC, PVC), PVC) == 3)
check("an N touching two PVCs splits them: runs of 1", F.longest_run(mask(PVC, N, PVC, gap=0), PVC) == 1)
check("two touching PVC regions are one region, so one beat, as mask_to_events reads it",
      F.longest_run(mask(PVC, PVC, gap=0), PVC) == 1 == len(mask_to_events(mask(PVC, PVC, gap=0))))
check("no PVC gives 0", F.longest_run(mask(N, N, PAC), PVC) == 0)
check("empty mask gives 0", F.longest_run(np.zeros(100, np.uint8), PVC) == 0)
m = mask(N, PVC, PVC, PAC, PVC, PVC, PVC, PVC, N)
seq, best, cur = [c for _, c in mask_to_events(m)], 0, 0
for c in seq:
    cur = cur + 1 if c == "PVC" else 0
    best = max(best, cur)
check("agrees with mask_to_events read beat by beat", F.longest_run(m, PVC) == best == 4)

usable = np.array([True] * 6 + [False] * 4)
p = np.array([0.95, 0.95, 0.95, 0.7, 0.7, 0.3, 0.95, 0.5, 0.2, 0.1])
kept, refused, nu, nb = F.rates(usable, p, 0.90)
check("at 0.90: 3 of 6 usable kept, 3 of 4 unusable refused",
      (round(kept, 3), round(refused, 3), nu, nb) == (0.5, 0.75, 6, 4))
kept, refused, *_ = F.rates(usable, p, 0.60)
check("at 0.60: 5 of 6 kept, 3 of 4 refused", (round(kept, 3), round(refused, 3)) == (0.833, 0.75))
pat = np.array(["a"] * 5 + ["b"] * 5)
pp = F.per_patient(usable, p, pat, 0.90, "kept", min_n=2)
check("per patient: a keeps 3 of 5, b (one usable window) left out", pp == [("a", 0.6, 5)])

rows = F.composition(np.array(["x", "x", "y"]), np.array(["1", "2", "3"]),
                     {"PVC": np.array([True, False, True])})
check("composition rows per source and a total",
      rows == [("x", 2, 2, {"PVC": 1}), ("y", 1, 1, {"PVC": 1}), ("all", 3, 3, {"PVC": 2})])

# A full run on made-up caches. No test split exists in the folder: the tool
# must not need one.
from munji_ai.models.quality_gate import build

rng = np.random.default_rng(0)
torch.manual_seed(0)
with tempfile.TemporaryDirectory() as d:
    d = Path(d)
    nq, nb_ = C.window_samples("quality"), C.window_samples("beat")
    for split in ("train", "val"):
        n = 12
        np.savez(d / f"quality_{split}.npz", X=rng.normal(0, 1, (n, nq)).astype(C.CACHE_DTYPE),
                 y=np.array(["usable", "unusable"] * (n // 2), dtype="<U13"),
                 dataset=np.array(["nsrdb", "ltafdb", "cudb"] * (n // 3)),
                 patient=np.array([f"p{i % 4}" for i in range(n)]), record=np.array(["r"] * n),
                 offset=np.zeros(n, np.int64), cfg_hash=np.asarray(config_hash("quality")),
                 stage=np.asarray("quality"))
        Y = np.zeros((4, nb_), np.uint8)
        Y[0, 100:120], Y[0, 300:320], Y[0, 500:520] = PVC, PVC, PVC
        Y[1, 100:120] = PAC
        np.savez(d / f"beat_{split}.npz", X=np.zeros((4, nb_), C.CACHE_DTYPE), y=Y,
                 dataset=np.array(["icentia11k", "icentia11k", "svdb", "svdb"]),
                 patient=np.array(["a", "a", "b", "c"]), record=np.array(["r"] * 4),
                 offset=np.zeros(4, np.int64), cfg_hash=np.asarray(config_hash("beat")),
                 stage=np.asarray("beat"))
    ck = d / "gate.pt"
    torch.save({"state_dict": build().state_dict(), "epoch": 0, "val_macro_f1": 0.5}, ck)
    buf = io.StringIO()
    with redirect_stdout(buf):
        rc = F.main(["--cache", str(d), "--gate-ckpt", str(ck)])
    out = buf.getvalue()
check("full run on train and val only", rc == 0 and "The test split was not opened." in out)
check("all three lines reported", all(f"line {x:.2f}" in out for x in F.LINES))
check("beat: the run of three counted once, in icentia11k",
      any(line.split()[:1] == ["icentia11k"] and line.split()[-1] == "1" for line in out.splitlines()))

if FAILED:
    print(f"\n{len(FAILED)} check(s) failed")
    sys.exit(1)
print("\nall checks passed")
