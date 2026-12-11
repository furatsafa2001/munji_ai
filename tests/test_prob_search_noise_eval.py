"""Part C's added safety case (experiments/prob_search_noise_eval.py): the streams, the bar, the final choice and the
script, with a stand-in beat model and a fake NSTDB.

    python tests/test_prob_search_noise_eval.py
"""

import json
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import beat_check_eval as BC  # noqa: E402
import carry_fix_eval as CF  # noqa: E402
import gap_search_eval as GSE  # noqa: E402
import prob_search_eval as M  # noqa: E402
import prob_search_noise_eval as N  # noqa: E402
import test_beat_check_more as TM  # noqa: E402
import test_prob_search_eval as TP  # noqa: E402

from munji_ai import config as C  # noqa: E402
from munji_ai.rules import gap_search as GS  # noqa: E402

FS = C.TARGET_FS
ok = True


def check(name, cond, detail=""):
    global ok
    ok = ok and bool(cond)
    print(f"  {'ok  ' if cond else 'FAIL'}  {name}" + (f"  ({detail})" if detail and not cond else ""))


def row(now, cand, c="strict_05"):
    """A stream's row: now_p's alerts and one candidate's; every other version as now_p."""
    alerts = {v: [list(a) for a in now] for v in M.RUN}
    alerts[c] = [list(a) for a in cand]
    return {"p_wave": True, "template": True, "alerts": alerts}


def main() -> int:
    print("The streams\n")
    around = N.around_streams()
    names = [n for n, *_ in around]
    check("K's noises, sizes, pauses and seeds, read at 0.49 mV inside; the noise from 20 s before the pause to 20 s "
          "after it, past the search's 10 s: 96 streams, each named once",
          N.AROUND_SEC > GS.LOCAL_SEC and len(around) == 96 == len(set(names)) and GSE.NOISE_PTP_MV == 0.49
          and {k for _, k, *_ in around} == set(GSE.NOISES))

    x, a, b, n0, n1 = N.pause_stream(0.3, 4.5, 1)
    z = GSE.noise_of("motion (1-8 Hz)", n1 - n0, 1)
    y = N.noisy(x, z, a, b, n0, n1)
    d = y - x
    s = d[n0:n1] / np.where(np.abs(z) > 1e-9, z, np.nan)
    near_before, near_after = d[a - int(5 * FS):a], d[b:b + int(5 * FS)]
    check("the same noise at one scale over the beats before the pause, inside it and over the beats after it; "
          "nothing before or after that; the pause still reads under the quiet line; patch-on's stretch clean",
          np.allclose(d[:n0], 0) and np.allclose(d[n1:], 0) and np.nanstd(s) < 1e-9
          and np.ptp(near_before) > 0.05 and np.ptp(near_after) > 0.05 and np.ptp(y[a:b]) < C.ABSENCE_MAX_PTP_MV
          and n0 / FS > 30.0 and CF.learnt(y)[0] is not None, f"{np.nanstd(s)} {np.ptp(y[a:b])} {n0 / FS}")

    em = np.random.default_rng(0).normal(0, 0.3, int(1800 * FS))
    ems = N.em_streams(em)
    try:
        N.em_streams(em[:int(30 * FS)])
        short = False
    except ValueError:
        short = True
    offs = sorted({n.split(" ")[2] for n, *_ in ems})
    check("em: six stretches spread over the record, each size and pause: 48 streams; a record too short refused",
          len(ems) == 48 == len({n for n, *_ in ems}) and len(offs) == 6 and short
          and all(k == "em" for _, k, *_ in ems))

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        none_ = N.load_em(tmp)
        TM.write(tmp / "nstdb", "em", np.random.default_rng(1).normal(0, 0.2, int(200 * FS)), [100, 200])
        got = N.load_em(tmp)
    check("NSTDB's em read and put on the model path; None when it is not on the disk",
          none_ is None and got is not None and len(got) == int(200 * FS) and abs(float(np.mean(got))) < 0.05)

    print("\nRunning, and the bar\n")
    cases = [c for c in around if ", QRS 1.0 mV," in c[0] and "seed 1" in c[0]][:2]
    rows, errors, tally = N.run(cases, TP.Sure(thr=4.0))
    lines, passed = N.bar(rows, errors, tally, "around", "test")
    check("each stream in all six versions with the probabilities found; now_p alerts; the search ran in every version "
          "that searches, no error; a verdict for each candidate; all put back",
          len(rows) == 2 and all(set(r["alerts"]) == set(M.RUN) for r in rows.values()) and errors == []
          and all(r["alerts"]["now_p"] for r in rows.values())
          and all(tally[v]["searched"] > 0 and tally[v]["errors"] == 0 for v in M.CANDS)
          and set(passed) == set(M.CANDS) and TP.unchanged(), f"{errors} {tally} {passed}")

    pause, late = [[70.0, "pause"]], [[72.5, "pause"]]
    fake = {"s1": row(pause, pause), "s2": row(pause, [])}
    _, p1 = N.bar(fake, [], {}, "around", "test")
    _, p2 = N.bar({"s1": row(pause, late)}, [], {}, "around", "test")
    _, p3 = N.bar({"s1": row(pause, pause)}, ["s9: boom"], {}, "around", "test")
    _, p4 = N.bar({"s1": row(pause, pause)}, [], {"plain_03": {"errors": 1}}, "around", "test")
    _, p5 = N.bar({"s1": row([], [])}, [], {}, "around", "test")
    check("a candidate that drops or delays an alert now_p sends fails, the others pass; a stream that did not run "
          "fails every candidate; a search error fails its own version; now_p alerting nowhere fails all",
          p1["strict_05"] is False and all(p1[v] for v in M.CANDS if v != "strict_05") and p2["strict_05"] is False
          and not any(p3.values()) and p4["plain_03"] is False and all(p4[v] for v in M.CANDS if v != "plain_03")
          and not any(p5.values()), f"{p1} {p2} {p3} {p4} {p5}")

    print("\nThe final choice\n")
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        path = tmp / "part_c.json"
        missing = N.final(path, {v: True for v in M.CANDS})
        recs = {f"icentia_new/p{i}": {"hours": 24.0, "strict_05": {BC.CHECK: {"false": {"brady": 10}}},
                                      "strict_03": {BC.CHECK: {"false": {"brady": 6}}}} for i in range(30)}
        res = {"judged": True, "chosen": "strict_03", "records": recs,
               "passed": {"gap_p": True, "strict_05": True, "strict_03": True, "plain_05": True, "plain_03": False}}
        path.write_text(json.dumps(res))
        both = N.final(path, {v: True for v in M.CANDS})
        no3 = N.final(path, {**{v: True for v in M.CANDS}, "strict_03": False})
        none_here = N.final(path, {**{v: True for v in M.CANDS}, "strict_03": False, "strict_05": False})
        path.write_text(json.dumps({**res, "judged": False, "passed": {v: None for v in M.CANDS}}))
        unjudged = N.final(path, {v: True for v in M.CANDS})
    check("without Part C's result: waits; Part C not judged: nothing; both strict pass both: Part C's choice; the one "
          "Part C chose fails here: the other strict one if it passed both; neither: nothing, whatever plain does",
          missing[0] is None and "waits" in missing[1] and both[0] == "strict_03" and no3[0] == "strict_05"
          and none_here[0] is None and unjudged[0] is None and "Part C alone chose strict_03" in no3[1],
          f"{missing} {both} {no3} {none_here} {unjudged}")

    print("\nThe script\n")
    keep = BC.segmenter
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        beat = tmp / "beat.pt"
        beat.write_text("{}")
        out1, out2 = tmp / "o1", tmp / "o2"
        try:
            BC.segmenter = lambda ckpt: TP.Sure(thr=4.0)
            rc1 = N.main(["--raw", str(tmp), "--beat-ckpt", str(beat), "--limit", "1", "--out", str(out1)])
            TM.write(tmp / "nstdb", "em", np.random.default_rng(2).normal(0, 0.2, int(400 * FS)), [100, 200])
            rc2 = N.main(["--raw", str(tmp), "--beat-ckpt", str(beat), "--limit", "1", "--out", str(out2),
                          "--part-c", str(tmp / "nothing.json")])
        finally:
            BC.segmenter = keep
        r1 = json.loads((out1 / N.OUT_FILE).read_text())
        r2 = json.loads((out2 / N.OUT_FILE).read_text())
    check("a quick look with no NSTDB: around run, em said not run, not judged, nothing chosen; with NSTDB both sets "
          "run; written only to --out; all put back",
          rc1 == 0 and rc2 == 0 and set(r1["sets"]) == {"around"} and r1["em_run"] is False
          and any("not run, not part of the bar" in ln for ln in r1["lines"]) and r1["judged"] is False
          and r1["chosen"] is None and set(r2["sets"]) == {"around", "em"} and r2["em_run"] is True
          and TP.unchanged(), f"{r1.get('lines')} {r2.get('lines')}")

    print("\nALL CHECKS PASSED" if ok else "\nFAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
