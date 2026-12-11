"""Why the second search still sends (experiments/gap_search_kept_why.py), on a built patient written as Icentia11k
lays it out, a stand-in beat model and no quality gate: the labels and their symbols, a gap real or false, the four
B kinds, why each labelled beat inside a judged gap was not taken, a patient's job, the tally set against
gap_search_eval.py's, the report, the pictures and the script.

    python tests/test_gap_search_kept_why.py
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
import gap_search_kept_why as K  # noqa: E402
import gap_search_unlearnt_why as UW  # noqa: E402
import template_guard_eval as TG  # noqa: E402
import test_beat_check_eval as TB  # noqa: E402
import test_beat_check_more as TM  # noqa: E402
import test_gap_search as TGS  # noqa: E402
import test_template_guard_eval as TGT  # noqa: E402

from munji_ai import config as C  # noqa: E402
from munji_ai.rules import gap_search as GS  # noqa: E402

FS = C.TARGET_FS
RR = 60.0 / 70.0
SEC = 710.0
PATCH_ON, SMALLS, SPARSE, SLOW, HALF, SPIKES, MIXED = ((1.0, 120.0), (122.0, 240.0), (242.0, 300.0), (302.0, 400.0),
                                                       (402.0, 500.0), (502.0, 600.0), (602.0, 700.0))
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
    """(x, labelled beats, their symbols), each stretch one case:
      PATCH_ON  70 bpm, the patient's own beat (the patch-on template);
      SMALLS    the same, with runs of 3 beats of a fifth the size after one of 0.6 (the detector misses the small
                ones: a pause the search judges and keeps, its labelled beats inside under half the beat it learnt);
      SPARSE    a beat every 5.5 s (A: too few beats near);
      SLOW      28 bpm, upside down (B, real gap);
      HALF      70 bpm upside down, every other beat 0.15 of the size (missed), the big ones labelled Q (B, false gap,
                the patient's beats near it, one shape: learnt);
      SPIKES    beats of 0.12 at 70 bpm, labelled, and unlabelled spikes upside down midway every other interval (B,
                false gap, the beats near it not at a label);
      MIXED     as HALF, the big beats three shapes in turn, labelled N (B, false gap, the patient's, no main shape)."""
    a = np.arange(*PATCH_ON, RR)
    sm = np.arange(*SMALLS, RR)
    tiny, mid = np.zeros(sm.size, bool), np.zeros(sm.size, bool)
    for k in range(8, sm.size - 8, 16):
        tiny[k:k + 5] = True
        mid[k + 1] = True
    tiny &= ~mid
    sparse = np.arange(*SPARSE, 5.5)
    slow = np.arange(*SLOW, 60.0 / 28.0)
    hb = np.arange(*HALF, RR)
    big, small = hb[::2], hb[1::2]
    tb = np.arange(*SPIKES, RR)
    spikes = np.arange(SPIKES[0] + 0.43, SPIKES[1], 2 * RR)
    mx = np.arange(*MIXED, RR)
    mbig, msmall = mx[::2], mx[1::2]
    x = (TGS.ecg(SEC, np.r_[a, sm[~tiny & ~mid], sparse], 1.0, seed=4)
         + TGS.ecg(SEC, sm[tiny], 0.2, seed=6, noise=0.0) + TGS.ecg(SEC, sm[mid], 0.6, seed=11, noise=0.0)
         + TGS.ecg(SEC, slow, -1.0, seed=5, noise=0.0)
         + TGS.ecg(SEC, big, -1.0, seed=7, noise=0.0) + TGS.ecg(SEC, small, -0.15, seed=8, noise=0.0)
         + TGS.ecg(SEC, tb, 0.12, seed=9, noise=0.0)
         + TGS.ecg(SEC, spikes, -1.5, p_mv=0.0, t_mv=0.0, seed=10, noise=0.0)
         + TGS.ecg(SEC, mbig[0::3], -1.0, seed=12, noise=0.0)
         + TGS.ecg(SEC, mbig[1::3], -1.0, r_sd=0.035, seed=13, noise=0.0)
         + TGS.ecg(SEC, mbig[2::3] - 0.02, 0.8, p_mv=0.0, t_mv=0.0, seed=16, noise=0.0)
         + TGS.ecg(SEC, mbig[2::3] + 0.02, -1.0, seed=17, noise=0.0)
         + TGS.ecg(SEC, msmall, -0.15, seed=14, noise=0.0))
    times = np.r_[a, sm, sparse, slow, big, small, tb, mx]
    syms = (["N"] * (a.size + sm.size + sparse.size + slow.size) + ["Q"] * big.size
            + ["N"] * (small.size + tb.size + mx.size))
    o = np.argsort(times, kind="stable")
    return x, TGS.at(times[o]), [syms[i] for i in o]


def stubbed(fn, *args):
    keep = BC.RG.gate_blocks, BC.segmenter
    BC.RG.gate_blocks = lambda ckpt, sig: None
    BC.segmenter = lambda ckpt: TB.Sees(thr=1e9)
    try:
        return fn(*args)
    finally:
        BC.RG.gate_blocks, BC.segmenter = keep


def run_main(args: list) -> tuple:
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = stubbed(K.main, args)
    return rc, buf.getvalue()


def in_(row: dict, span: tuple, margin: float = 12.0) -> bool:
    """The interval starts well inside a stretch (the windows before it reach into the stretch before)."""
    return span[0] + margin <= row["at_sec"] <= span[1] - 2.0


def reasons_case() -> tuple:
    """A 40 s window of the patient's beats with a gap from 20 to 27 s holding one labelled beat for each reason,
    the interval as the search fills it (one beat taken, one turned down at the EC13 floor), the beat learnt next
    to it, and what reason_of should say of each."""
    out = [t for t in np.arange(0.5, 40.0, RR) if not 19.5 < t < 27.5] + [20.0, 27.0]
    x = TGS.ecg(40.0, out, 1.0, seed=21)
    cases = [(20.3, 1.0, {}, K.TRIMMED), (21.0, 0.2, {}, K.UNLIKE[UW.SMALL]), (21.8, -1.0, {}, K.UNLIKE[UW.SHAPE]),
             (22.6, 3.0, {}, K.UNLIKE[UW.BIG]), (23.4, 1.0, {}, K.TAKEN),
             (24.2, 1.0, {}, K.DOWN[GS.UNDER_FLOOR]), (25.0, 1.0, {"qt": 0.22, "t_mv": -1.5, "t_sd": 0.03}, K.WIDE),
             (25.8, 1.0, {}, K.BETTER)]
    for t, q, kw, _ in cases:
        x = x + TGS.ecg(40.0, [t], q, seed=22, noise=0.0, **kw)
    g0, g1 = TGS.at([20.0, 27.0])
    iv = GS.Interval(int(g0), int(g1), True, True, pause=True)
    iv.lo, iv.hi = iv.start + GS.AFTER, iv.end - GS.BEFORE
    iv.found = [{"at": int(TGS.at([23.4])[0]), "kept": True, "why": ""},
                {"at": int(TGS.at([24.2])[0]), "kept": False, "why": GS.UNDER_FLOOR}]
    loc = GS.local_templates(x, TGS.at(out), iv.start, iv.end, True, True)
    return x, iv, loc, cases


def main() -> int:
    print("\nThe labels, a gap real or false, the B kinds\n")
    lab = np.array([100, 200, 300, 400], np.int64)
    check("a point is at the nearest label within 0.15 s, else at none",
          list(K.nearest(lab, [105, 165, 262, 437, 900, 138, 139])) == [0, 1, 2, 3, -1, 0, -1] and K.TOL == 38
          and list(K.nearest(lab[:0], [5])) == [-1])
    iv = GS.Interval(100, 400, True, True)
    edge = GS.Interval(0, 400, False, True)
    check("the labels inside an interval: 0.15 s clear of an end that is a beat, up to an end that is the window's",
          list(K.inside(np.array([100, 120, 140, 300, 361, 380, 400]), iv)) == [2, 3, 4]
          and list(K.inside(np.array([0, 50, 362, 400]), edge)) == [0, 1])
    check("the B kinds: no label inside, a real gap; else half or more of the near beats at a label, the patient's "
          "(learnt or not); else mostly not at a label",
          K.b_kind(K.REAL, 10, 0, True) == K.B_REAL and K.b_kind(K.FALSE, 10, 5, True) == K.B_LEARNT
          and K.b_kind(K.FALSE, 10, 5, False) == K.B_UNLEARNT and K.b_kind(K.FALSE, 10, 4, True) == K.B_NOISE)
    empty = GSE.plain(GSE.new_tally())
    some = dict(empty, windows={GSE.GAP: 3}, searched=1)
    check("a record with no window read in either run is the same; one read here and not kept is not",
          K.differences(empty, None) == [] and K.differences(some, None) == ["not kept"]
          and K.differences(some, dict(some, searched=2)) == ["searched"])

    print("\nWhy a labelled beat inside a judged gap was not taken\n")
    x, iv, loc, cases = reasons_case()
    got = [K.reason_of(x, int(TGS.at([t])[0]), iv, loc)[0] for t, _, _, _ in cases]
    check("the beat learnt next to the gap", loc is not None and loc["side"] == "both")
    check("in the search's order: taken, turned down by its guard, the trimmed ends, not alike (shape; under half; "
          "over twice), alike but the wide span, alike with a better one near",
          got == [c[3] for c in cases], f"{got}")
    r, sz, amp = K.reason_of(x, int(TGS.at([21.0])[0]), iv, loc)
    check("with the beat's size against the beat learnt and its EC13 amplitude", 0.1 < sz < 0.35 and 0.15 < amp < 0.4,
          f"size {sz:.2f}, {amp:.2f} mV")
    end = GS.Interval(len(x) - 400, len(x) - 1, True, False)
    end.lo, end.hi = end.start + GS.AFTER, end.end
    check("a labelled beat too close to the window's end to compare", K.reason_of(x, len(x) - 5, end, loc)[0] == K.EDGE)

    pid = BM.candidates()[20]
    name = f"{pid}_s00"
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        extra = tmp / "extra"
        x, lab, sym = built()
        TM.write(extra / "icentia11k" / Path(BM.rel(pid)).parent, name, x, lab, symbols=sym)
        from munji_ai.eval import eval_rules_holter as H
        pos, got = K.label_symbols(K.DS, name, extra, int(SEC * FS))
        check("the labels as eval_rules_holter reads them, each with its symbol",
              np.array_equal(pos, np.sort(H.annotated_beats(K.DS, name, extra, int(SEC * FS))))
              and Counter(got.tolist()) == Counter(sym))

        print("\nA patient's job\n")
        tag, n, r, note = stubbed(K.record_job, (K.TAG, K.DS, name, extra, None, "x.pt"))
        check("ran, all put back; the labels read with their symbols", r is not None and put_back()
              and r["symbols_read"] and r["labels_by_symbol"] == dict(Counter(sym)), note)
        if r is None:
            print("\nSOME CHECKS FAILED")
            return 1
        none, kept_rows = r["none_rows"], r["kept_rows"]

        def kinds(span):
            return Counter(q.get("kind", q["cause"]) for q in none if in_(q, span))

        slow, half, spikes, mixed = kinds(SLOW), kinds(HALF), kinds(SPIKES), kinds(MIXED)
        check("each B kind where it was built: a real gap at 28 bpm; the patient's beats near a false gap, learnt; "
              "spikes not at a label; three shapes, nothing learnt",
              slow.most_common(1)[0][0] == K.B_REAL and half.most_common(1)[0][0] == K.B_LEARNT
              and spikes.most_common(1)[0][0] == K.B_NOISE and mixed.most_common(1)[0][0] == K.B_UNLEARNT,
              f"{dict(slow)} | {dict(half)} | {dict(spikes)} | {dict(mixed)}")
        hq = [q for q in none if in_(q, HALF) and q.get("kind") == K.B_LEARNT]
        check("the near beats' labels by symbol: Q where the big beats are labelled Q",
              hq and all(set(q["at_symbols"]) == {"Q"} for q in hq)
              and all(q["inside_symbols"] == {"N": 1} for q in hq))
        check("every NO_LOCAL interval a row, as the search tallied them",
              r["tally"]["unsure"] == {GS.NO_LOCAL: len(none)})
        sm = [q for q in kept_rows if in_(q, SMALLS)]
        check("the pauses at the small beats judged and kept: false gaps, each labelled beat inside under half the "
              "beat learnt, none taken",
              sm and all(q["gap"] == K.FALSE and q["kinds"] == ["pause"] and q["learnt_again"]
                         and set(q["reasons"]) == {K.UNLIKE[UW.SMALL]} for q in sm)
              and all(e[1] < 0.5 for q in sm for e in q["not_taken"]), f"{len(sm)} rows")
        fins = Counter(f["kind"] for f in r["findings"])
        check("one finding row for each finding kept after judging, as many as the tally's",
              sum(fins.values()) == sum(v for k, v in r["tally"]["outcome"].items() if k.endswith(": " + GS.KEPT)))
        check("one window kept to draw for each kind met", sorted(r["strips"]) == sorted(K.DRAWN),
              f"{sorted(r['strips'])}")

        print("\nThe script\n")
        gate, beat = tmp / "gate.pt", tmp / "beat.pt"
        gate.write_bytes(b"x")
        beat.write_bytes(b"x")
        kept = dict(r["tally"], windows={GSE.BASE: 7, GSE.GAP: r["tally"]["windows"][GSE.GAP]}, seconds={})
        res = {"icentia_new": [pid, "p99999"], "records": {f"{K.TAG}/{name}": {"gap_search": {"record": kept}}}}
        f = tmp / "gap_search_eval.json"
        f.write_text(json.dumps(res))
        out = tmp / "out"
        before = TB.snapshot("checkpoints/gap_search_kept_why")
        rc, text = run_main(["--results", str(f), "--extra", str(extra), "--gate-ckpt", str(gate), "--beat-ckpt",
                             str(beat), "--workers", "1", "--out", str(out)])
        got = json.loads((out / K.OUT_FILE).read_text())
        check("runs: its tally as gap_search_eval.py kept it; the patient not on disk reported; the labels; the false "
              "gaps by cause; B by kind; the judged gaps kept and why their labelled beats were not taken; the "
              "findings; "
              "one page of 6 windows; no window kept in the results; the real output folder untouched",
              rc == 0 and "reproduced: 1 of 1 records" in text and "NOT REPRODUCED" not in text
              and "not run: icentia_new/p99999_s00" in text and "labels read: " in text
              and f"intervals with no beat learnt (a window each 2.5 s, an interval counted in each window it is in): "
                  f"{len(none)}" in text and f"{K.B_LEARNT}: " in text and "% of the false gaps" in text
              and "judged intervals of the findings kept after judging: " in text
              and f"    {K.UNLIKE[UW.SMALL]}: " in text and "not taken, under the EC13 floor too" in text
              and "  pause: " in text and len(got["pictures"]) == 1
              and "strips" not in got["records"][name] and TB.snapshot("checkpoints/gap_search_kept_why") == before,
              f"rc {rc}")
        res["records"][f"{K.TAG}/{name}"]["gap_search"]["record"] = dict(kept, searched=kept["searched"] + 1)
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
