"""Why the size memory that goes on from window to window lost real alerts (experiments/carry_lost_why.py), on
built windows: a memory handed on small lets P waves into a real pause that the window's own memory keeps empty.

    python tests/test_carry_lost_why.py
"""

import json
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import carry_lost_why as L  # noqa: E402
import memory_carry_eval as E  # noqa: E402

from munji_ai import config as C  # noqa: E402
from munji_ai.data.preprocess import bandpass  # noqa: E402
from munji_ai.rules import qrs_detect as Q  # noqa: E402

FS = C.TARGET_FS
WIN = C.RULES_WINDOW_SEC
CHECK = L.CHECK
ABSENCE = {"pause", "asystole"}
ok = True


def check(name, cond, detail=""):
    global ok
    ok = ok and bool(cond)
    print(f"  {'PASS' if cond else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))


def pause_with_p_waves(seconds: float = WIN) -> tuple:
    """0.6 mV beats at 75 bpm with a real 6 s pause (15 to 21 s) holding 0.2 mV P waves; (signal, beat samples)."""
    t = np.r_[np.arange(0.4, 15.0, 0.8), np.arange(21.0, seconds - 0.4, 0.8)]
    x = E.ecg_at(seconds, t, np.full(len(t), 0.6), seed=1) + E.p_at(seconds, np.arange(15.8, 20.9, 0.8), 0.2)
    return bandpass(x, C.MODEL_BAND), np.round(t * FS).astype(np.int64)


def main() -> int:
    print("Which alerts were lost\n")
    v = {"records": {
        "icentia_new/p1": {"now": {CHECK: {"caught_real": {"absence": 2, "brady": 1}}},
                           "carry": {CHECK: {"caught_real": {"absence": 1, "brady": 1}}}},
        "edb/e1": {"now": {CHECK: {"caught_real": {"brady": 1}}}, "carry": {CHECK: {"caught_real": {"brady": 1}}}},
        "cinc/b1": {"now": {"true": True, "raised": {CHECK: True}}, "carry": {"true": True, "raised": {CHECK: False}}},
        "cinc/b2": {"now": {"true": False, "raised": {CHECK: True}},
                    "carry": {"true": False, "raised": {CHECK: False}}}}}
    check("from the verdict: the records carry matched fewer real alerts in, and the true CinC alarms it lost",
          L.lost_from_verdict(v) == ([("icentia_new/p1", ["absence"])], ["b1"]))
    lab = [{"t": 100.0, "family": "absence", "real": True, "why": "", "gap": [20000, 21500]},
           {"t": 300.0, "family": "absence", "real": False, "why": "", "gap": [70000, 71500]},
           {"t": 500.0, "family": "brady", "real": True, "why": "", "gap": [0, 1]}]
    now = [(102.5, "absence", (20010, 21490)), (302.5, "absence", (70000, 71500)), (505.0, "brady", None)]
    carry = [(100.0, "absence", (5000, 6000)), (505.0, "brady", None)]
    got = L.lost_alerts(lab, now, carry)
    check("a lost alert: real, matched by now on its gap, by carry only on another gap; t_now is now's alert",
          len(got) == 1 and got[0]["t"] == 100.0 and got[0]["t_now"] == 102.5, f"{got}")

    print("\nOne window: a memory handed on small, a real pause with P waves in it\n")
    x, beats = pause_with_p_waves()
    small = [(int(-(10 - k) * FS), 0.18) for k in range(8)]
    d = L.explain(x, "absence", small, beats, ["N"] * len(beats), 0.7, beats, ["N"] * len(beats))
    in_gap = d["gap"] and abs(d["gap"][0] - 14.8 * FS) < 3 and abs(d["gap"][1] - 21.0 * FS) < 3
    check("now keeps the 6.2 s pause quiet (its own memory: the 0.6 mV beats); carry counts the P waves in it",
          in_gap and len(d["extra"]) >= 4 and ABSENCE & set(d["now"]["kinds"])
          and not ABSENCE & set(d["carry"]["kinds"]),
          f"gap {d['gap']}, {len(d['extra'])} extra, now {d['now']['kinds']}, carry {d['carry']['kinds']}")
    e = d["extra"][0] if d["extra"] else {}
    check("... the first taken by a recovery while carry's memory was under now's, and turned down by now's size "
          "rule: the expected cause; the rest the normal way once the levels had come down (knock-on)",
          d["cause"] == L.EXPECTED and set(d["causes"]) <= {L.EXPECTED, "knock-on"}
          and e.get("memory_carry_mv", 1) < 0.3 < e.get("memory_now_mv", 0), f"{d['causes']}; {e}")
    check("... unlabelled, each half a second or more from the nearest label, small in the sharp band against the "
          "beats' (a P wave), and the handed memory read: 8 beats, none labelled, about a quarter of the window's "
          "beats", all(b["label"] == "not labelled" and b["to_label_ms"] >= 500 for b in d["extra"])
          and e.get("sharp_of_beats", 1) < 0.35 and d["handed"]["n"] == 8 and d["handed"]["labelled"] == 0
          and d["handed"]["of_beats"] < 0.35 and d["handed"]["to_label_ms"] > 1000,
          f"sharp {e.get('sharp_of_beats')}, from labels {[b['to_label_ms'] for b in d['extra']]} ms, "
          f"handed {d['handed']}")
    big = [(int(-(10 - k) * FS), 0.7) for k in range(8)]
    d2 = L.explain(x, "absence", big, beats, ["N"] * len(beats), 0.7)
    check("handed the patient's own size instead: the pause kept, nothing extra",
          not d2["extra"] and ABSENCE & set(d2["carry"]["kinds"]) and d2["cause"] == "no extra beat",
          f"{d2['carry']['kinds']}, {len(d2['extra'])} extra")

    print("\nOne record, given\n")
    gap = [int(14.4 * FS), int(21.0 * FS)]
    rec = {"sig": x, "beats": beats, "sym": np.asarray(["N"] * len(beats), dtype=object), "size": 0.7,
           "runs": {"now": {"eng": {CHECK: [(WIN, "absence", (gap[0], gap[1]))]}}, "carry": {"eng": {CHECK: []}}},
           "labelled": [{"t": WIN, "family": "absence", "real": True, "why": "given", "gap": gap}],
           "starts": {0: small}}
    out, strips = L.explain_record("icentia_new/p9", rec, {"labelled": rec["labelled"]})
    check("the lost alert found and explained on now's window, with the handed memory's drift",
          len(out) == 1 and out[0]["start"] == 0 and out[0]["detail"]["cause"] == L.EXPECTED
          and out[0]["same_as_verdict"] and out[0]["detail"]["drift"] == [(0.0, out[0]["detail"]["handed"]["of_beats"])]
          and len(strips) == 1, f"{out[0]['detail']['drift'] if out else out}")
    lines = L.summary(out)
    check("the summary names the cause, the handed memory and counts the expected answer",
          any("first decided:" in s for s in lines) and any("handed at the window's start" in s for s in lines)
          and lines[-1].startswith("The expected answer") and "1 of 1" in lines[-1], lines[-1])

    print("\nA whole record, both versions run (memory_carry_eval.version_run)\n")
    t = np.r_[np.arange(0.4, 150.0, 0.8), np.arange(156.2, 199.6, 0.8)]
    xr = bandpass(E.ecg_at(200.0, t, np.full(len(t), 0.6), seed=3) + E.p_at(200.0, np.arange(150.8, 156.1, 0.8), 0.2),
                  C.MODEL_BAND)
    br = np.round(t * FS).astype(np.int64)
    rr = L.assemble(xr, br, np.zeros(len(xr), bool), None, br, np.ones(len(xr), bool), 0.7, real=lambda f, s, a: True)
    late = rr["starts"][max(rr["starts"])]
    out2, strips2 = L.explain_record("icentia_new/p8", rr)
    check("a clean record: the pause labelled and real, both versions catch it, nothing lost; the memory carried "
          "into a late window holds the patient's own beats",
          any(a["family"] == "absence" for a in rr["labelled"]) and out2 == [] and strips2 == []
          and len(rr["starts"]) == int((200.0 - WIN) / C.RULES_STRIDE_SEC) + 1 and len(late) == 8
          and 0.5 < np.median([v for _, v in late]) < 0.8,
          f"{[(a['t'], a['family']) for a in rr['labelled']]}, {len(rr['starts'])} windows, "
          f"late memory {np.round([v for _, v in late], 2)}")

    print("\nA CinC 2015 record (the 300 s before the alarm)\n")
    q = np.arange(0.6, 299.4, 60.0 / 35.0)
    xc = bandpass(E.ecg_at(300.0, q, np.full(len(q), 1.0), seed=2) + E.p_at(300.0, np.arange(0.5, 299.6, 0.8), 0.25),
                  C.MODEL_BAND)
    kinds = {"sustained_bradycardia", "extreme_bradycardia"}
    r, strip = L.cinc_explained("hb", xc, np.ones(len(xc), bool), np.round(q * FS).astype(np.int64),
                                np.ones(len(xc), bool), "bradycardia", int(250 * FS), kinds)
    check("a heart block both versions raise: every window judged, none where now has it and carry not, said so",
          r["windows"] == 5 and r["now_windows"] == r["carry_windows"] == 5 and r["start"] is None
          and strip is None and "no window where now raised it" in L.headline(r) and Q.MEMORY_CARRY is False,
          f"{r['now_windows']} and {r['carry_windows']} of {r['windows']}")
    w = int(250 * FS)
    qb = np.round(q[(q >= 250) & (q < 250 + WIN)] * FS).astype(np.int64) - w
    d3 = L.explain(xc[w:w + int(WIN * FS)], "brady", small, qb, ["N"] * len(qb), 1.0)
    lo, hi = L.close_span(d3, int(WIN * FS))
    held = "sustained_bradycardia"
    check("one of its windows handed the small memory instead: carry counts P waves between the slow beats, by the "
          "expected cause first, the rate goes up and the held bradycardia goes (a short slow run is left: the "
          "extreme one stays); no gap shaded, the close-up on the first extra beat",
          held in d3["now"]["kinds"] and held not in d3["carry"]["kinds"] and d3["cause"] == L.EXPECTED
          and d3["carry"]["bpm"] > d3["now"]["bpm"] + 10 and len(d3["extra"]) >= 3 and d3["gap"] is None
          and lo <= d3["extra"][0]["at"] < hi <= lo + int(2 * L.BRADY_CLOSE_SEC * FS),
          f"now {d3['now']['kinds']} {d3['now']['bpm']:.0f} bpm, carry {d3['carry']['kinds']} "
          f"{d3['carry']['bpm']:.0f} bpm, {len(d3['extra'])} extra, causes {d3['causes']}")

    print("\nThe pictures and the run\n")
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        files = L.pictures(strips + [None], tmp / "pics")
        check("one page: the window and the close-up", len(files) == 1 and Path(files[0]).stat().st_size > 10_000,
              f"{files}")
        (tmp / "verdict.json").write_text(json.dumps({"records": {
            "icentia_new/p9": {"now": {CHECK: {"caught_real": {"absence": 1}}},
                               "carry": {CHECK: {"caught_real": {"absence": 0}}}, "labelled": rec["labelled"]},
            "cinc/c9": {"now": {"true": True, "raised": {CHECK: True}},
                        "carry": {"true": True, "raised": {CHECK: False}}}}}))
        for f in ("gate.pt", "beat.pt"):
            (tmp / f).write_text("stub")
        keep = L.rerun, L.cinc_lost, L.D.cinc_records
        try:
            L.rerun = lambda ds, name, raw, gate, beat: rec
            L.cinc_lost = lambda path, gate, beat: (r, strip)
            L.D.cinc_records = lambda folder: [Path(folder) / "c9.hea"]
            code = L.main(["--verdict", str(tmp / "verdict.json"), "--gate-ckpt", str(tmp / "gate.pt"),
                           "--beat-ckpt", str(tmp / "beat.pt"), "--cinc", str(tmp), "--out", str(tmp / "out")])
        finally:
            L.rerun, L.cinc_lost, L.D.cinc_records = keep
        res = json.loads((tmp / "out" / L.OUT_FILE).read_text())
        check("it explains every lost alert and writes the results and a page of pictures", code == 0
              and [x["key"] for x in res["results"]] == ["icentia_new/p9", "cinc/hb"] and len(res["pictures"]) == 1
              and not res["notes"], f"{[x['key'] for x in res['results']]}, notes {res['notes']}")

    print("\n" + ("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
