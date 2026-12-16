"""experiments/cinc_alarm_definition.py on made-up beats and a made-up golden file.

    python tests/test_cinc_alarm_definition.py

Expected (written 16 December 2026, before the first run): a run of 6 PVCs 0.5 s apart is 6 beats at 120 bpm and
the Challenge's VTA; 4 PVCs are not; 18 beats 0.38 s apart fit in 6.85 s (more than 17: ETC); 30 s of beats 0.5 s
apart hold 120 bpm; a made-up file with a 6-PVC run and 4 of 6 ShockableNet windows at 0.9 reads both, and main
exits 0; no file: main exits 1.
"""

import importlib.util
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
spec = importlib.util.spec_from_file_location("cad", ROOT / "experiments" / "cinc_alarm_definition.py")
X = importlib.util.module_from_spec(spec)
spec.loader.exec_module(X)
FS = X.FS
ok = True


def check(name, cond, detail=""):
    global ok
    ok = ok and bool(cond)
    print(f"  {'PASS' if cond else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))


def main() -> int:
    beats = [(1.0, "N"), (2.0, "N")] + [(2.5 + 0.5 * k, "PVC") for k in range(6)] + [(6.0, "N")]
    run = X.longest_run(beats, lambda b: b[1] == "PVC")
    check("6 PVCs 0.5 s apart: 6 beats, 120 bpm, VTA", run["beats"] == 6 and abs(run["bpm"] - 120) < 1e-9
          and X.vta(run), str(run))
    run4 = X.longest_run([(0.5 * k, "PVC") for k in range(4)], lambda b: b[1] == "PVC")
    check("4 PVCs: not VTA", not X.vta(run4))
    check("18 beats 0.38 s apart in 6.85 s", X.most_in([0.38 * k for k in range(18)], X.ETC_SPAN_S) == 18)
    held = X.held_30s([0.5 * k for k in range(61)])
    check("30 s of beats 0.5 s apart: 120 bpm held", held is not None and abs(held - 120) < 1e-6, str(held))
    shock = [{"t": 285.0 + 2.5 * k, "p": 0.9 if k < 4 else 0.1} for k in range(7)]       # inside the last 16 s
    run6 = [(286.0, "N")] + [(287.0 + 0.5 * k, "PVC") for k in range(6)]
    exp = {"beat": [{"t": 300.0, "usable": True, "beats": [[int(t * FS), c] for t, c in run6]}],
           "comparator": [], "shockable": shock, "rate": [], "alerts": [],
           "report": {"nsvt_runs": [[287.0, 289.5, 6, 120.0]]}}
    v = X.v131l(exp, 300.0)
    check("a made-up case: the VTA and 4 of 6 read", v["beat_model_vta"] and v["shockable"]["most_in_6"] == 4,
          str(v["shockable"]))
    tmp = Path(tempfile.mkdtemp())
    doc = {"cases": [{"name": "cinc/v131l", "seconds": 300.0, "expected": exp},
                     {"name": "cinc/t106s", "seconds": 300.0, "expected": exp}]}
    (tmp / "g.json").write_text(json.dumps(doc))
    import contextlib
    import io
    with contextlib.redirect_stdout(io.StringIO()):
        c1 = X.main(["--golden", str(tmp / "g.json")])
        c2 = X.main(["--golden", str(tmp / "none.json")])
    check("main: 0 on a file, 1 with none", (c1, c2) == (0, 1), f"{c1}, {c2}")
    print("ALL PASS" if ok else "SOME FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
