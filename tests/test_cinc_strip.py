"""experiments/cinc_strip.py on a made-up CinC record and golden file.

    python tests/test_cinc_strip.py

Expected (written 16 December 2026, before the first run): a made-up 330 s record (II, V, ABP) and a golden case
with two beats in 280 to 310 s: main exits 0, writes the picture, says it read V (eval_rules_challenge2015's
pick) and prints both beats; a record that is not there: main exits 1.
Added 16 December 2026, evening (expected before the run): a window before the alarm (55 to 75 s) is drawn from 55 to
75 s, not stretched to the alarm at 300 s.
"""

import contextlib
import importlib.util
import io
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
spec = importlib.util.spec_from_file_location("cinc_strip", ROOT / "experiments" / "cinc_strip.py")
X = importlib.util.module_from_spec(spec)
spec.loader.exec_module(X)
FS = X.FS
ok = True


def check(name, cond, detail=""):
    global ok
    ok = ok and bool(cond)
    print(f"  {'PASS' if cond else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))


def main() -> int:
    import wfdb

    tmp = Path(tempfile.mkdtemp())
    t = np.arange(330 * FS) / FS
    ecg = 0.5 * np.sin(2 * np.pi * 1.2 * t)
    sig = np.stack([ecg, 0.8 * ecg, 80 + 20 * np.sin(2 * np.pi * 1.2 * t)], axis=1)
    wfdb.wrsamp("v999l", fs=FS, units=["mV", "mV", "mmHg"], sig_name=["II", "V", "ABP"], p_signal=sig,
                fmt=["16", "16", "16"], comments=["Ventricular_Tachycardia", "True alarm"], write_dir=str(tmp))
    exp = {"beat": [{"t": 300.0, "usable": True, "beats": [[int(290.0 * FS), "N"], [int(291.0 * FS), "PVC"]]}],
           "comparator": [{"t": 300.0, "beats": [[int(290.0 * FS), 0.1, False, True]]}]}
    golden = tmp / "g.json"
    golden.write_text(json.dumps({"cases": [{"name": "cinc/v999l", "expected": exp}]}))
    out = tmp / "strip.png"
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        code = X.main(["--record", "v999l", "--cinc-dir", str(tmp), "--golden", str(golden), "--out", str(out)])
    said = buf.getvalue()
    check("main exits 0 and writes the picture", code == 0 and out.exists() and out.stat().st_size > 10000,
          f"exit {code}")
    check("it read V", "the lead we read: V;" in said, said.splitlines()[0] if said else "")
    check("both beats printed", "(290.0, 'N')" in said and "(291.0, 'PVC')" in said)
    check("drawn over 280 to 310 s", "drawn 280 to 310 s" in said, said.splitlines()[0] if said else "")
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        code = X.main(["--record", "v999l", "--cinc-dir", str(tmp), "--golden", str(golden), "--out", str(out),
                       "--start", "55", "--end", "75"])
    said = buf.getvalue()
    check("a window before the alarm: drawn 55 to 75 s, not stretched to 300 s",
          code == 0 and "drawn 55 to 75 s" in said, said.splitlines()[0] if said else "")
    with contextlib.redirect_stdout(io.StringIO()):
        code = X.main(["--record", "nope", "--cinc-dir", str(tmp), "--golden", str(golden)])
    check("a record not there: 1", code == 1)
    print("ALL PASS" if ok else "SOME FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
