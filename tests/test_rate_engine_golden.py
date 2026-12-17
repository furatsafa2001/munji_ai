"""exports/rate_engine_golden.json (munji_ai/export/rate_engine_golden.py) read back: its filter is scipy's, the rate
engine gives its stored answers on its stored signal, and its P waves load. No model is needed.

    python -B tests/test_rate_engine_golden.py

Expected (written 17 December 2026, before the first run; ours)
  F. filter    the file's sos and zi are scipy.signal.butter(2, [5/125, 18/125], 'band', output='sos') and its
               sosfilt_zi, every value equal
     windows   20 windows drawn at random (numpy default_rng(20261217)) from every window of every case:
               rate_engine.analyse on the case's signal[end - 10000:end], given the case's P wave where the window
               says p_wave (PWave.from_dict), returns the stored report, every field equal
     P waves   PWave.from_dict reads every case's stored P wave without an error (14 of them)
     paths     no absolute path in the script
  and no other test changes: no file that was there before is changed.

Changed 17 December 2026, after a run on Linux (the same scipy, 1.16.1): sos differed from the file by 4.4e-16 and
zi by 2.4e-15, and every one of the 1,783 windows gave the stored report. The filter check is now within 1e-12
(np.allclose, rtol=0, atol=1e-12), not every value equal. The stored values were made on the Mac; their last digit
can differ between systems. A port copies the stored values as they are and does not compute them.

Result (17 December 2026, the Mac): ALL PASS. sos and zi equal to scipy's; the 14 P waves read; the 20 windows
(from 13 cases, 14 of them with a P wave) give the stored report; no absolute path. No file that was there before
changed (git status: the three new files only).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy import signal as sig

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from munji_ai import config as C  # noqa: E402
from munji_ai.export import rate_engine_golden as G  # noqa: E402
from munji_ai.rules import p_wave as PW  # noqa: E402
from munji_ai.rules import rate_engine as R  # noqa: E402

FS = C.TARGET_FS
FILE = ROOT / "exports" / "rate_engine_golden.json"
DRAWN = 20
SEED = 20261217
ok = True


def check(name, cond, detail=""):
    global ok
    ok = ok and bool(cond)
    print(f"  {'PASS' if cond else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))


def main() -> int:
    if not FILE.exists():
        check("the file is there", False, str(FILE.relative_to(ROOT)))
        return 1
    doc = json.loads(FILE.read_text())

    sos = sig.butter(2, [5 / 125, 18 / 125], "band", output="sos")
    zi = sig.sosfilt_zi(sos)
    check("sos is scipy's, within 1e-12", np.allclose(np.asarray(doc["filter"]["sos"], np.float64), sos, rtol=0,
                                                      atol=1e-12))
    check("zi is scipy's, within 1e-12", np.allclose(np.asarray(doc["filter"]["zi"], np.float64), zi, rtol=0,
                                                    atol=1e-12))

    loaded, failed = {}, []
    for case in doc["cases"]:
        if case["p_wave"] is None:
            continue
        try:
            loaded[case["name"]] = PW.PWave.from_dict(case["p_wave"])
        except Exception as e:                                  # noqa: BLE001 - any refusal is the failure
            failed.append(f"{case['name']}: {e}")
    check("PWave.from_dict reads every stored P wave", not failed and len(loaded) == 14,
          f"{len(loaded)} read" + (f"; {failed[0]}" if failed else ""))

    every = [(i, j) for i, case in enumerate(doc["cases"]) for j in range(len(case["windows"]))]
    rng = np.random.default_rng(SEED)
    picked = sorted(rng.choice(len(every), size=DRAWN, replace=False).tolist())
    signals, bad = {}, []
    for k in picked:
        i, j = every[k]
        case, row = doc["cases"][i], doc["cases"][i]["windows"][j]
        if i not in signals:
            signals[i] = G.signal_of(case["signal_b64"])
        end = row["end"]
        pw = loaded.get(case["name"]) if row["p_wave"] else None
        if row["p_wave"] and pw is None:
            bad.append(f"{case['name']} end {end}: p_wave true and no P wave")
            continue
        got = G.report_row(R.analyse(signals[i][end - G.WINDOW:end], FS, p_wave=pw))
        stored = {f: row[f] for f in G.FIELDS}
        if got != stored:
            bad.append(f"{case['name']} end {end}: " + ", ".join(f for f in G.FIELDS if got[f] != stored[f]))
    named = {doc["cases"][every[k][0]]["name"] for k in picked}
    with_p = sum(doc["cases"][i]["windows"][j]["p_wave"] for i, j in (every[k] for k in picked))
    check(f"analyse gives the stored report on {DRAWN} random windows", not bad,
          "; ".join(bad[:3]) if bad else f"from {len(named)} cases, {with_p} with a P wave")

    text = (ROOT / "munji_ai" / "export" / "rate_engine_golden.py").read_text()
    check("no absolute path in the script", not any(s in text for s in ("/Users/", "/home/", "/tmp/", "/mnt/", "C:\\")))

    print("ALL PASS" if ok else "SOME FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
