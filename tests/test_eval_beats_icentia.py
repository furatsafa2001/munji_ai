"""eval_beats_model --part icentia: record choice, the findings log, matching,
burden tiers, and a full run on a made-up record with expert labels on both
sides, then with a "model" that misses one couplet and adds another.

    python tests/test_eval_beats_icentia.py
"""

import hashlib
import io
import sys
from contextlib import redirect_stdout
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from munji_ai import config as C
from munji_ai.data import registry
from munji_ai.data.loader import Record, _patient_id
from munji_ai.data.splits import assign
from munji_ai.eval import eval_beats_model as E

FAILED = []


def check(what, ok, detail=""):
    print(("ok    " if ok else "FAIL  ") + what + (f"   ({detail})" if detail else ""))
    if not ok:
        FAILED.append(what)


# ------------------------------------------------------------------ matching
m = [(100.0, "couplet"), (300.0, "couplet"), (500.0, "NSVT")]
r = [(120.0, "couplet"), (500.0, "bigeminy"), (505.0, "NSVT")]
mm = E.match_events(m, r)
check("same kind within 30 s matches; a different kind never does",
      mm["couplet"] == (1, 1, 0) and mm["NSVT"] == (1, 0, 0) and mm["bigeminy"] == (0, 0, 1))
check("31 s apart is two findings, 30 s is one",
      E.match_events([(0.0, "WCT")], [(31.0, "WCT")])["WCT"] == (0, 1, 1)
      and E.match_events([(0.0, "WCT")], [(30.0, "WCT")])["WCT"] == (1, 0, 0))
check("one to one: two model findings cannot share one expert finding",
      E.match_events([(10.0, "triplet"), (12.0, "triplet")], [(11.0, "triplet")])["triplet"] == (1, 1, 0))
check("burden tiers as the decision layer's report",
      [E.burden_tier(b) for b in (0.0, 0.049, 0.05, 0.12, 0.15, 0.4)]
      == ["", "", "info", "warning", "critical", "critical"])

# ------------------------------------------------------------ record choice
ds = registry.get("icentia11k")
val_p, train_p = None, None
for k in range(400):
    p = f"p{k:05d}"
    s = assign(_patient_id(ds, f"{p}_s00"))
    if s == "val" and val_p is None:
        val_p = p
    if s == "train" and train_p is None:
        train_p = p
names = [f"{val_p}_s{j:02d}" for j in range(14)] + [f"{train_p}_s{j:02d}" for j in range(5)]
plan = E.icentia_records(names, per_patient=3, skip=10)
order = sorted(names[:14], key=lambda n: hashlib.sha256(f"{C.SPLIT_SEED}:{n}".encode()).hexdigest())
check("validation patients only, the cache's order, after the records it read",
      [n for _, n in plan] == order[10:13] and all(p == f"icentia11k:{val_p}" for p, _ in plan))
check("fewer records than asked: what there is", len(E.icentia_records(names, 9, 10)) == 4)
check("max patients", E.icentia_records(names, 3, 0, max_patients=1) == E.icentia_records(names, 3, 0))

# ----------------------------------------------------- a made-up record
FS = C.TARGET_FS
rng = np.random.default_rng(0)
t, syms = [], []
x = 2.0
while x < 1190.0:
    t.append(x)
    syms.append("N")
    x += 0.8


def put(at: float, seq: str, rr: float = 0.8):
    """Overwrite the beats from time `at` with the symbols in seq."""
    i = int(np.searchsorted(t, at))
    for k, c in enumerate(seq):
        syms[i + k] = c
    if rr != 0.8:                                   # a faster run: move its beats closer
        for k in range(1, len(seq)):
            t[i + k] = t[i] + k * rr


put(200.0, "VV")                                    # a couplet
put(400.0, "NVNVNVNV")                              # bigeminy, 4 cycles
put(600.0, "VVVV", rr=0.5)                          # NSVT: 4 PVCs at 120 bpm
t = np.array(t)
rec = Record(dataset="icentia11k", name=f"{val_p}_s99", patient=f"icentia11k:{val_p}",
             signal=rng.normal(0, 0.05, int(1200 * FS)), fs=FS,
             beat_samples=np.round(t * FS).astype(np.int64), beat_symbols=np.array(syms),
             rhythm_starts=np.zeros(0, np.int64), rhythm_labels=np.zeros(0, object))
expert = E.Labeller(None, None, gate=False, quiet=True)
lo, hi = int(rec.beat_samples.min()), int(rec.beat_samples.max()) + 1
dl, alerts, _ = E.through_layer(rec, expert, lo, hi)
ev = E.findings(dl, alerts, E.through_layer.last_events)
kinds = [k for _, k in ev]
check("the log has the couplet, the bigeminy and the NSVT, once each",
      kinds.count("couplet") == 1 and kinds.count("bigeminy") == 1 and kinds.count("NSVT") == 1, str(ev))
tc = [tt for tt, k in ev if k == "couplet"][0]
check("a counted finding is timed by the window that counted it (within one window)",
      200.0 <= tc <= 200.0 + 2 * C.WINDOW_SEC["beat"], f"{tc:.1f} s")
check("the log matches the layer's own counts",
      kinds.count("couplet") == dl.runs["couplets"] and kinds.count("bigeminy") == dl.patterns["bigeminy"])


class Edited(E.Labeller):
    """The expert labels with one couplet removed and one added: a stand-in model."""

    def run(self, rec_, starts):
        s = rec_.beat_symbols.copy()
        i = int(np.searchsorted(rec_.beat_samples, 200.0 * FS))
        s[i:i + 2] = "N"                              # the couplet at 200 s is missed
        j = int(np.searchsorted(rec_.beat_samples, 900.0 * FS))
        s[j:j + 2] = "V"                              # a couplet at 900 s is invented
        return super().run(replace(rec_, beat_symbols=s), starts)


def run_part(lab):
    E.list_records = lambda key, raw: [rec.name]
    E.load_record = lambda key, name, raw: rec
    buf = io.StringIO()
    with redirect_stdout(buf):
        E.part_icentia(lab, Path("."), per_patient=1, skip=0, max_patients=0)
    return buf.getvalue()


def row(out, kind):
    for line in out.splitlines():
        if line.startswith(kind + " ") and len(line.split()) >= 9:
            return line.split()
    return None


out = run_part(E.Labeller(None, None, gate=False, quiet=True))
r = row(out, "couplet")
check("expert against expert: nothing false, nothing missed",
      r is not None and r[1:6] == ["1", "1", "1", "0", "0"] and row(out, "NSVT")[1:6] == ["1", "1", "1", "0", "0"],
      str(r))
check("burden grid printed", "PVC burden per record" in out)

out = run_part(Edited(None, None, gate=False, quiet=True))
r = row(out, "couplet")
check("the edited model: one couplet false, one missed, none matched",
      r is not None and r[1:6] == ["1", "1", "0", "1", "1"], str(r))
check("the other findings still match", row(out, "bigeminy")[1:6] == ["1", "1", "1", "0", "0"])
check("false findings listed by patient", f"icentia11k:{val_p}" in out.split("false findings by patient")[-1])

def run_missing():
    E.list_records = lambda key, raw: [rec.name, f"{val_p}_s98"]

    def load(key, name, raw):
        if name.endswith("s98"):
            raise FileNotFoundError(name)
        return rec
    E.load_record = load
    buf = io.StringIO()
    with redirect_stdout(buf):
        E.part_icentia(E.Labeller(None, None, gate=False, quiet=True), Path("."), per_patient=2, skip=0,
                       max_patients=0)
    return buf.getvalue()


out = run_missing()
check("a record that cannot be read is said out loud, with a warning at the end",
      "NOT READ" in out and "WARNING: 1 of 2 records not read" in out)

if FAILED:
    print(f"\n{len(FAILED)} check(s) failed")
    sys.exit(1)
print("\nall checks passed")
