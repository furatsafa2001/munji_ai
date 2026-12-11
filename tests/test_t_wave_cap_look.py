"""The look at the gaps the cap adds a finding on with no labelled beat inside (experiments/t_wave_cap_look.py), on a
built patient written as Icentia11k lays it out and a results file as t_wave_count.py writes it: the gaps it takes,
the labels it reads, what it says of each gap, the pictures and the script.

    python tests/test_t_wave_cap_look.py
"""

import contextlib
import io
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import beat_check_more as BM  # noqa: E402
import t_wave_cap_look as L  # noqa: E402
import t_wave_count as M  # noqa: E402
import test_beat_check_eval as TB  # noqa: E402
import test_beat_check_more as TM  # noqa: E402
import test_gap_search as TGS  # noqa: E402

from munji_ai import config as C  # noqa: E402
from munji_ai.eval import eval_rules_holter as H  # noqa: E402

FS = C.TARGET_FS
PAUSE_A, PAUSE_C, UNSEEN_B = (100.0, 109.0), (160.0, 169.0), (220.0, 229.0)
ok = True


def check(name, cond, detail=""):
    global ok
    ok = ok and bool(cond)
    print(f"  {'PASS' if cond else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))


def inside(t, span) -> np.ndarray:
    return (t > span[0]) & (t < span[1])


def built() -> tuple:
    """(x, labelled beats, their symbols): 40 bpm for 300 s; two true pauses of 9 s, no beat and no label inside (A
    from 100 s, C from 160 s); from 220 to 229 s five beats labelled and not on the trace (B); the label at 94 s Q,
    at 97 s V, the rest N."""
    t = np.arange(1.0, 299.0, 1.5)
    gone = inside(t, PAUSE_A) | inside(t, PAUSE_C)
    x = TGS.ecg(300.0, t[~(gone | inside(t, UNSEEN_B))], 1.0, seed=3)
    lab = t[~gone]
    sym = ["Q" if abs(s - 94.0) < 1e-6 else "V" if abs(s - 97.0) < 1e-6 else "N" for s in lab]
    return x, TGS.at(lab), sym


def results(name: str) -> dict:
    """As t_wave_count.py keeps them: A's row 4 ms off its finding (another window's view); C with no row; B with
    labelled beats inside; a patient not on disk whose finding has none; one with t_end findings only."""
    a, c, b = PAUSE_A[0], PAUSE_C[0], UNSEEN_B[0]
    return {"icentia": {
        name: {"gaps": [{"at_sec": a + 0.004, "gap_sec": 9.0, "beat_after": True, "category": M.CATEGORIES[1],
                         "left_mv": {M.NOW: 0.61, M.T_END: 0.58, M.CAP: 0.31}, "labelled_inside": 0},
                        {"at_sec": b, "gap_sec": 9.0, "beat_after": True, "category": M.CATEGORIES[0],
                         "left_mv": {M.NOW: 0.55, M.T_END: 0.45, M.CAP: 0.45}, "labelled_inside": 5}],
               "added": {M.T_END: [{"kind": "asystole", "at_sec": a, "gap_sec": 9.0, "labelled_inside": 0}],
                         M.CAP: [{"kind": "asystole", "at_sec": b, "gap_sec": 9.0, "labelled_inside": 5},
                                 {"kind": "pause", "at_sec": c, "gap_sec": 9.0, "labelled_inside": 0},
                                 {"kind": "asystole", "at_sec": a, "gap_sec": 9.0, "labelled_inside": 0}]}},
        "p99998_s00": {"gaps": [], "added": {
            M.T_END: [{"kind": "pause", "at_sec": 30.0, "gap_sec": 4.0, "labelled_inside": 0}], M.CAP: []}},
        "p99999_s00": {"gaps": [], "added": {
            M.T_END: [{"kind": "pause", "at_sec": 50.0, "gap_sec": 4.0, "labelled_inside": 0}],
            M.CAP: [{"kind": "pause", "at_sec": 50.0, "gap_sec": 4.0, "labelled_inside": 0}]}}}}


def main() -> int:
    pid = BM.candidates()[20]
    name = f"{pid}_s00"
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        extra = tmp / "extra"
        x, lab, sym = built()
        TM.write(extra / "icentia11k" / Path(BM.rel(pid)).parent, name, x, lab, symbols=sym)
        res = results(name)

        print("\nThe gaps it takes\n")
        got = L.cases(res)
        check("the cap's findings with no labelled beat inside, by record and time (A, C, the patient not on disk); "
              "B (labelled beats inside) and the t_end-only patient left out; t_end flagged where it adds one on the "
              "same gap; A's row found 4 ms off, C none",
              [(g["record"], g["at_sec"], g["kind"], g["t_end"], g["row"] is not None) for g in got]
              == [(name, 100.0, "asystole", True, True), (name, 160.0, "pause", False, False),
                  ("p99999_s00", 50.0, "pause", True, False)] and got[0]["row"]["left_mv"][M.CAP] == 0.31,
              f"{[(g['record'], g['at_sec']) for g in got]}")

        print("\nThe labels it reads\n")
        sig, pos, sy = L.labelled(name, extra)
        same = H.annotated_beats(L.DS, name, extra, len(sig))
        check("every labelled beat the count read (eval_rules_holter.annotated_beats), Q and V where written, N else",
              np.array_equal(pos, np.sort(same)) and sy[np.flatnonzero(pos == TGS.at([94.0])[0])[0]] == "Q"
              and sy[np.flatnonzero(pos == TGS.at([97.0])[0])[0]] == "V" and int((sy == "N").sum()) == len(sy) - 2,
              f"{len(pos)} labels")

        print("\nWhat it says of each gap\n")
        da, dc = L.facts(got[0], sig, pos, sy), L.facts(got[1], sig, pos, sy)
        g0, g1 = dc["g0"], dc["g1"]
        hi = g1 - int(C.GAP_TRIM_BEFORE_SEC * FS)
        want = {M.NOW: float(np.ptp(sig[g0 + int(0.45 * FS):hi])), M.CAP: float(np.ptp(sig[g0 + int(0.9 * FS):hi]))}
        check("A: no label inside, the last at the beat before (N, 0.00 s), the next at its end (+9.00 s), the "
              "labelled RR before 1.5 s (over the Q and the V), what is left the row's",
              da["labels_inside"] == 0 and da["last_label"] == ["N", 0.0] and da["next_label"] == ["N", 9.0]
              and abs(da["rr_before_sec"] - 1.5) < 1e-9 and da["left_mv"] == {M.NOW: 0.61, M.CAP: 0.31}
              and da["row"] and da["beat_after"] and (da["g0"], da["g1"]) == (25000, 27250), f"{da}")
        check("C, no row: what is left measured here as the count measures it (0.45 s and the cap after the beat "
              "before, 0.25 s before the beat after), less past the cap",
              not dc["row"] and dc["left_mv"] == want and want[M.CAP] <= want[M.NOW], f"{dc['left_mv']}")

        print("\nThe script\n")
        before = TB.snapshot("checkpoints/t_wave_cap_look")
        f = tmp / "t_wave_count.json"
        f.write_text(json.dumps(res))
        out = tmp / "out"
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = L.main(["--results", str(f), "--extra", str(extra), "--out", str(out)])
        text = buf.getvalue()
        kept = json.loads((out / L.OUT_FILE).read_text())
        pics = kept["pictures"]
        check("runs: the count (3: asystole 1, pause 2; t_end 2), a line for A and for C, the patient not on disk "
              "reported and passed by; 2 gaps kept, 1 page drawn; the real output folder untouched",
              rc == 0 and "INSIDE: 3 (asystole 1, pause 2); t_end adds 2 of them" in text
              and f"{name} at 100.0 s: the cap adds asystole (t_end too); gap 9.0 s, 0 labelled beats inside; left "
                  "0.61 / 0.31 mV (0.45 s / the cap); labels: last N at +0.00 s, next N at +9.00 s; labelled RR "
                  "before 1.50 s" in text
              and f"{name} at 160.0 s: the cap adds pause; gap 9.0 s" in text and "measured here (no row)" in text
              and "p99999_s00 at 50.0 s: not read (FileNotFoundError" in text
              and [c["at_sec"] for c in kept["cases"]] == [100.0, 160.0] and len(pics) == 1
              and Path(pics[0]).stat().st_size > 10000 and TB.snapshot("checkpoints/t_wave_cap_look") == before,
              f"rc {rc}; {pics}")
        items = []
        for g in got[:2]:
            d = L.facts(g, sig, pos, sy)
            lo = d["g0"] - int(L.LOOK_BEFORE_SEC * FS)
            items.append((g, d, sig[lo:d["g1"] + int(L.LOOK_AFTER_SEC * FS)], lo, pos, sy))
        check("PER_PAGE gaps a page", len(L.draw(items * 3, tmp / "pages")) == 2)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = L.main(["--results", str(tmp / "none.json"), "--out", str(out)])
        check("no results: says to run the count first", rc == 1 and "run experiments/t_wave_count.py first"
              in buf.getvalue())

    print("\nALL CHECKS PASSED" if ok else "\nSOME CHECKS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
