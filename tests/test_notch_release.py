"""Bar S2's pieces (experiments/notch_release.py), no data needed.

    python tests/test_notch_release.py
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))

import notch_release as R  # noqa: E402

ok = True


def check(name, cond, detail=""):
    global ok
    ok = ok and bool(cond)
    print(f"  {'PASS' if cond else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))


def main() -> int:
    print("Joining and the tremor's start\n")
    a, b = np.ones(1000), np.zeros(1000)
    j = R.join(a, b, 50)
    check("joined: one length less the cross-fade, a then b", len(j) == 1950 and j[0] == 1 and j[-1] == 0
          and np.all(np.diff(j[940:1010]) <= 1e-12), str(len(j)))
    r = R.ramp(R.FS * 30, 20.0, 0.25)
    check("tremor off before 20 s, fully on 0.25 s later", r[int(19.9 * R.FS)] == 0 and r[int(20.3 * R.FS)] == 1.0)

    print("\nDelays from the onset\n")
    ends = np.arange(5.0, 150.0, 2.5)
    on = ends >= 95.0
    check("first open window after the onset", R.delay_after(on, ends, 90.0, 150.0) == 5.0)
    check("an alert open since before the onset: the first window after it", R.delay_after(ends >= 50, ends, 90.0, 150.0)
          == 2.5)
    check("nothing open after the onset: None", R.delay_after(ends < 80, ends, 90.0, 150.0) is None)

    print("\nThe bar\n")
    row = {"record": "x", "start_s": 0.0, "patient": "p", "band": "4-6 Hz", "snr": 0.0}
    good = [dict(row, held_at_onset=True, d_off=2.5, d_on=7.5), dict(row, held_at_onset=False, d_off=2.5, d_on=2.5)]
    _, passed = R.judge(good)
    check("held, 5 s later than without the check: PASS", passed)
    _, passed = R.judge(good + [dict(row, held_at_onset=True, d_off=2.5, d_on=10.5)])
    check("one 8 s later: FAIL", not passed)
    _, passed = R.judge(good + [dict(row, held_at_onset=True, d_off=2.5, d_on=None)])
    check("one lost: FAIL", not passed)
    _, passed = R.judge([dict(row, held_at_onset=False, d_off=2.5, d_on=2.5)])
    check("nothing held at the onset: not judged, so not passed", not passed)

    print("\n" + ("ALL CHECKS PASSED" if ok else "FAILURES ABOVE"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
