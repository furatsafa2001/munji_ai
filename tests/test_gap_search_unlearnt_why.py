"""Why the second search learnt no beat (experiments/gap_search_unlearnt_why.py), on a built patient written as
Icentia11k lays it out, a stand-in beat model and no quality gate: the three causes, why a beat is not alike, a
patient's job, the tally set against gap_search_eval.py's, the report, the pictures and the script.

    python tests/test_gap_search_unlearnt_why.py
"""

import contextlib
import io
import json
import sys
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import beat_check_eval as BC  # noqa: E402
import beat_check_more as BM  # noqa: E402
import carry_fix_eval as CF  # noqa: E402
import gap_search_eval as GSE  # noqa: E402
import gap_search_unlearnt_why as W  # noqa: E402
import template_guard_eval as TG  # noqa: E402
import test_beat_check_eval as TB  # noqa: E402
import test_beat_check_more as TM  # noqa: E402
import test_gap_search as TGS  # noqa: E402
import test_template_guard_eval as TGT  # noqa: E402

from munji_ai.rules import gap_search as GS  # noqa: E402

PATCH_ON, SPARSE, SLOW = (1.0, 120.0), (122.0, 240.0), (242.0, 398.0)
ok = True


def check(name, cond, detail=""):
    global ok
    ok = ok and bool(cond)
    print(f"  {'PASS' if cond else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))


def put_back() -> bool:
    """The app's switches, the evaluations' reports and the search's tally place as imported."""
    return (GS.GAP_SEARCH is False and TGT.switches() == TG.DEFAULTS and CF.reports is GSE._CF_REPORTS
            and GSE._WHERE == ["record"])


def built() -> tuple:
    """(x, labelled beats): 70 bpm to 120 s (patch-on); a beat every 5.5 s to 240 s, the patient's own (A: too few
    near each interval); then 28 bpm of beats upside down (B: near it, none alike the patch-on beat); every beat
    labelled."""
    a = np.arange(*PATCH_ON, 60.0 / 70.0)
    sparse = np.arange(*SPARSE, 5.5)
    slow = np.arange(*SLOW, 60.0 / 28.0)
    x = TGS.ecg(400.0, np.r_[a, sparse], 1.0, seed=4) + TGS.ecg(400.0, slow, -1.0, seed=5, noise=0.0)
    return x, TGS.at(np.r_[a, sparse, slow])


def job(name: str, extra: Path) -> tuple:
    keep = BC.RG.gate_blocks, BC.segmenter
    BC.RG.gate_blocks = lambda ckpt, sig: None
    BC.segmenter = lambda ckpt: TB.Sees(thr=1e9)
    try:
        return W.record_job((W.TAG, W.DS, name, extra, None, "x.pt"))
    finally:
        BC.RG.gate_blocks, BC.segmenter = keep


def run_main(args: list) -> tuple:
    keep = BC.RG.gate_blocks, BC.segmenter
    BC.RG.gate_blocks = lambda ckpt, sig: None
    BC.segmenter = lambda ckpt: TB.Sees(thr=1e9)
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            rc = W.main(args)
    finally:
        BC.RG.gate_blocks, BC.segmenter = keep
    return rc, buf.getvalue()


def main() -> int:
    print("\nThe causes and why a beat is not alike\n")
    six, five = np.arange(6), np.arange(5)
    check("beats enough on a side as local_templates counts them: both sides together when each has beats, else one "
          "side, 6 or more",
          W.enough(five, five[:1]) and W.enough(six, five[:0]) and W.enough(five[:0], six)
          and not W.enough(five, five[:0]) and not W.enough(five[:0], five) and W.enough(five[:2], five[:4])
          and not W.enough(five[:2], five[:3]))
    check("A with too few beats near it, B with enough near and too few alike, C with alike enough",
          W.cause_of((five, five[:0]), (five, five[:0])) == W.TOO_FEW
          and W.cause_of((six, five[:0]), (five, five[:0])) == W.NOT_ALIKE
          and W.cause_of((six, five[:0]), (six, five[:0])) == W.NOT_LEARNT)
    why = W.why_unlike([0.5, 0.95, 0.95, 0.95, 0.89, np.nan], [1.0, 0.4, 2.5, 1.0, 3.0, 1.0])
    check("not alike by shape (under 0.90, whatever the size), else under half the size, else over twice; alike: none",
          list(why) == [W.SHAPE, W.SMALL, W.BIG, "", W.SHAPE, W.SHAPE], f"{list(why)}")

    pid = BM.candidates()[20]
    name = f"{pid}_s00"
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        extra = tmp / "extra"
        x, lab = built()
        TM.write(extra / "icentia11k" / Path(BM.rel(pid)).parent, name, x, lab)

        print("\nA patient's job\n")
        tag, n, r, note = job(name, extra)
        check("ran, all put back", r is not None and put_back(), note)
        if r is None:
            print("\nSOME CHECKS FAILED")
            return 1
        rows = r["rows"]
        a = [q for q in rows if q["cause"] == W.TOO_FEW]
        b = [q for q in rows if q["cause"] == W.NOT_ALIKE]
        u = Counter()
        for q in b:
            u.update(q["unlike"])
        check("A where the patient's beats come every 5.5 s (never more than 5 near an interval), B where the beats "
              "upside down are near it, never C; B's beats not alike by their shape only; every interval NO_LOCAL "
              "as the search tallied it",
              a and b and all(SPARSE[0] - 3 <= q["at_sec"] <= SPARSE[1] + 9 for q in a)
              and all(q["at_sec"] >= SPARSE[1] - 9 for q in b) and len(a) + len(b) == len(rows)
              and all(max(q["near"]) <= 5 for q in a) and u[W.SHAPE] > 0 and u[W.SMALL] == u[W.BIG] == 0
              and r["tally"]["unsure"] == {GS.NO_LOCAL: len(rows)},
              f"A {len(a)}, B {len(b)}; {dict(u)}")
        fin = Counter((f["kind"], tuple(f["causes"])) for f in r["findings"])
        check("each finding kept not judged has the causes of its own intervals: the pauses A, the profound "
              "bradycardias B where the beats are upside down; as many as the tally's not judged",
              fin[("pause", (W.TOO_FEW,))] > 0 and fin[("profound_bradycardia", (W.NOT_ALIKE,))] > 0
              and sum(fin.values()) == sum(v for k, v in r["tally"]["outcome"].items() if k.endswith(GS.NOT_JUDGED)),
              f"{dict(fin)}")
        check("A: the labels as sparse as the detector's beats there (no beats missed)",
              not any(q["labelled_enough"] for q in a) and all(q["gate"] for q in rows))
        check("one window kept to draw for each cause met", sorted(r["strips"]) == [W.TOO_FEW, W.NOT_ALIKE])

        print("\nThe script\n")
        gate, beat = tmp / "gate.pt", tmp / "beat.pt"
        gate.write_bytes(b"x")
        beat.write_bytes(b"x")
        kept = dict(r["tally"], windows={GSE.BASE: 7, GSE.GAP: r["tally"]["windows"][GSE.GAP]}, seconds={})
        res = {"icentia_new": [pid, "p99999"], "records": {f"{W.TAG}/{name}": {"gap_search": {"record": kept}}}}
        f = tmp / "gap_search_eval.json"
        f.write_text(json.dumps(res))
        out = tmp / "out"
        before = TB.snapshot("checkpoints/gap_search_unlearnt_why")
        rc, text = run_main(["--results", str(f), "--extra", str(extra), "--gate-ckpt", str(gate), "--beat-ckpt",
                             str(beat), "--workers", "1", "--out", str(out)])
        got = json.loads((out / W.OUT_FILE).read_text())
        check("runs: its tally as gap_search_eval.py kept it (the time and now_p's windows aside); the patient not "
              "on disk reported; the intervals by cause, kind and patient; A's labels, B's beats; the findings; one "
              "page of 4 windows; no window kept in the results; the real output folder untouched",
              rc == 0 and "reproduced: 1 of 1 records" in text and "NOT REPRODUCED" not in text
              and "not run: icentia_new/p99999_s00" in text
              and f"intervals with no beat learnt (a window each 2.5 s, an interval counted in each window it is "
                  f"in): {len(rows)}" in text and "by kind:" in text and "by patient:" in text
              and "A: the labels have beats enough near it" in text and "B: the detector's beats near it" in text
              and "profound_bradycardia:" in text and len(got["pictures"]) == 1
              and "strips" not in got["records"][name] and TB.snapshot("checkpoints/gap_search_unlearnt_why") == before,
              f"rc {rc}")
        res["records"][f"{W.TAG}/{name}"]["gap_search"]["record"] = dict(kept, searched=kept["searched"] + 1)
        f.write_text(json.dumps(res))
        rc, text = run_main(["--results", str(f), "--extra", str(extra), "--gate-ckpt", str(gate), "--beat-ckpt",
                             str(beat), "--workers", "1", "--limit", "1", "--out", str(tmp / "out2")])
        check("a tally unlike the one kept: said, with what differs; --limit runs the first patients only",
              rc == 0 and "reproduced: 0 of 1 records" in text and f"NOT REPRODUCED, this answer does not stand for: "
              f"{name} (searched)" in text and "p99999" not in text, f"rc {rc}")
        rc1, t1 = run_main(["--results", str(tmp / "none.json"), "--out", str(out)])
        rc2, t2 = run_main(["--results", str(f), "--gate-ckpt", str(tmp / "no.pt"), "--out", str(out)])
        check("no results, or no model: says so", rc1 == rc2 == 1 and "run experiments/gap_search_eval.py first" in t1
              and "no quality gate at" in t2)
        check("all put back", put_back())

    print("\nALL CHECKS PASSED" if ok else "\nSOME CHECKS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
