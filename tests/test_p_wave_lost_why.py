"""Why the memory that goes on lost real alerts with the P-wave check on (experiments/p_wave_lost_why.py), on built
signals: where the patient's P wave was learnt, the check keeps the P waves out of a real pause that a small memory
would let in; where none was, they get in as before; and the P wave learnt step by step says where it stopped.

    python tests/test_p_wave_lost_why.py
"""

import json
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import carry_lost_why as CW  # noqa: E402
import memory_carry_eval as E  # noqa: E402
import p_wave_eval as PE  # noqa: E402
import p_wave_lost_why as L  # noqa: E402

from munji_ai import config as C  # noqa: E402
from munji_ai.data.preprocess import bandpass  # noqa: E402
from munji_ai.rules import beat_match as BMT  # noqa: E402
from munji_ai.rules import p_wave as PW  # noqa: E402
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


def pause_record(sec: float = 100.0) -> tuple:
    """0.6 mV beats at 75 bpm, each with a P wave of 0.2 mV 160 ms before it; a real pause from 54.8 to 61.2 s in
    which the P waves go on alone (a heart block's pause); (signal on the model path, beat samples)."""
    t = np.r_[np.arange(0.4, 55.0, 0.8), np.arange(61.2, sec - 0.4, 0.8)]
    x = E.ecg_at(sec, t, np.full(len(t), 0.6), seed=1) + E.p_at(sec, np.arange(0.4, sec - 0.4, 0.8), 0.2)
    return bandpass(x, C.MODEL_BAND), np.round(t * FS).astype(np.int64)


def main() -> int:
    print("Which alerts were lost\n")
    v = {"records": {
        "icentia_new/p1": {L.NOW: {CHECK: {"caught_real": {"absence": 2, "brady": 1}}},
                           L.CARRY: {CHECK: {"caught_real": {"absence": 1, "brady": 1}}}},
        "edb/e1": {L.NOW: {CHECK: {"caught_real": {"brady": 1}}}, L.CARRY: {CHECK: {"caught_real": {"brady": 1}}}},
        "cinc/b1": {L.NOW: {"true": True, "raised": {CHECK: True}}, L.CARRY: {"true": True, "raised": {CHECK: False}}},
        "cinc/b2": {L.NOW: {"true": False, "raised": {CHECK: True}},
                    L.CARRY: {"true": False, "raised": {CHECK: False}}}}}
    check("from p_wave_eval's verdict: the records carry_p matched fewer real alerts in, and the true CinC alarms it "
          "lost", L.lost_from_verdict(v) == ([("icentia_new/p1", ["absence"])], ["b1"]))
    lab = [{"t": 100.0, "family": "absence", "real_new": True, "why": "", "gap": [20000, 21500]},
           {"t": 300.0, "family": "absence", "real_new": False, "why": "", "gap": [70000, 71500]},
           {"t": 500.0, "family": "brady", "real_new": True, "why": "", "gap": [0, 1]}]
    now = [(102.5, "absence", (20010, 21490)), (302.5, "absence", (70000, 71500)), (505.0, "brady", None)]
    carry = [(101.0, "absence", (21480, 23000)), (505.0, "brady", None)]
    got = L.lost_alerts(lab, now, carry)
    check("a lost alert: real by real_check, matched by now_p on its gap; carry_p's gap shares only 20 samples (under "
          "150 ms), so not the same gap; t_now is now_p's alert", len(got) == 1 and got[0]["t"] == 100.0
          and got[0]["t_now"] == 102.5, f"{got}")

    print("\nThe P wave, step by step\n")
    cases = {"sinus rhythm, P waves 0.15 mV": PE.sinus(0.15, sec=60.0)}
    q = np.arange(0.6, 299.4, 60.0 / 35.0)
    hb = bandpass(E.ecg_at(300.0, q, np.full(len(q), 1.0), seed=2) + E.p_at(300.0, np.arange(0.5, 299.6, 0.8), 0.25),
                  C.MODEL_BAND)
    cases["complete heart block from the start, QRS at 35 bpm"] = hb
    cases["irregular beats, no P waves"] = PE.irregular(sec=60.0)
    t = np.arange(0.5, 59.5, 60.0 / 70.0)
    cases["P waves of 0.02 mV beside a QRS of 1 mV"] = bandpass(
        E.ecg_at(60.0, t, np.ones(len(t)), seed=2, noise=0.001) + E.p_at(60.0, t, 0.02), C.MODEL_BAND)
    cases["4 s"] = PE.sinus(0.15, sec=4.0)
    steps = {n: L.learning(x, FS) for n, x in cases.items()}
    stops = {n: g["stopped"] for n, g in steps.items()}
    check("each stops where it should: found; no patch-on stretch; no steady wave before the beats; under 1/32 of the "
          "QRS; too few beats", list(stops.values()) == [None, L.STOPS[1], L.STOPS[3], L.STOPS[4], L.STOPS[0]],
          f"{stops}")
    check("found exactly where p_wave.from_signal finds one",
          all(steps[n]["found"] == (PW.from_signal(x, FS) is not None) for n, x in cases.items()))
    g, h = steps["sinus rhythm, P waves 0.15 mV"], steps["complete heart block from the start, QRS at 35 bpm"]
    check("its readings: steady and big enough where found; in the heart block, no 10 s stretch at 40 to 100 bpm",
          g["steady"] >= 0.8 and g["share"] >= 1 / 32 and abs(g["before_r_ms"] - 160) <= 12
          and h["stretches"]["rate"] == 0 and h["stretches"]["stretches"] >= 29, f"{g}; {h}")

    print("\nOne window: a small memory handed on, a real pause with the P waves going on in it\n")
    xr, br = pause_record()
    pw = PW.from_signal(xr, FS)
    s = int(30 * FS)
    xw, ann = xr[s:s + int(WIN * FS)], br[(br >= s) & (br < s + int(WIN * FS))] - s
    small = [(int(-(10 - k) * FS), 0.18) for k in range(8)]
    sym = ["N"] * len(ann)
    d0 = CW.explain(xw, "absence", small, ann, sym, 0.7)
    d1 = CW.explain(xw, "absence", small, ann, sym, 0.7, p_wave=pw)
    check("with no P wave: carry counts the P waves in the pause, now keeps it (carry_lost_why's expected cause)",
          len(d0["extra"]) >= 4 and d0["cause"] == CW.EXPECTED and ABSENCE & set(d0["now"]["kinds"])
          and not ABSENCE & set(d0["carry"]["kinds"]), f"{len(d0['extra'])} extra, {d0['causes']}")
    check("with the P wave learnt at patch-on: the check keeps them out, carry keeps the pause too",
          pw is not None and not d1["extra"] and ABSENCE & set(d1["carry"]["kinds"]) and d1["cause"] == "no extra beat",
          f"{len(d1['extra'])} extra, carry {d1['carry']['kinds']}")
    L.p_marks(xw, d0, pw)
    check("... and the beats carry counted without it are each the patient's P wave by the check",
          d0["extra"] and all(e["p_wave"] and e["not_p"] is None and e["p_corr"] >= 0.9 > e["qrs_corr"]
                              for e in d0["extra"]), f"{[(e['p_corr'], e['qrs_corr']) for e in d0['extra']]}")
    L.p_marks(xw, d1, None)
    why = [L.not_p(np.nan, np.nan, 0.5), L.not_p(0.8, 1.0, 0.5), L.not_p(0.95, 2.5, 0.5), L.not_p(0.95, 1.0, 0.97),
           L.not_p(0.95, 0.4, 0.5), L.not_p(0.95, 1.0, 0.5)]
    check("why not a P wave, in is_p's order: does not fit; unlike; wrong size; more like the QRS; else it is one",
          why == [L.NOT_P[0], L.NOT_P[1], L.NOT_P[2], L.NOT_P[3], L.NOT_P[2], None], f"{why}")
    xs, (pre_q, _, lag) = np.asarray(xw, float), BMT.sizes(FS)
    at = np.r_[ann, ann - int(0.16 * FS), ann + int(0.24 * FS), [d0["gap"][0] + int(1.2 * FS)] if d0["gap"] else []]
    said = [(L.not_p(*PW.fit(xs, int(r), pw.p, (pw.p.size - 1) // 2, lag), PW.fit(xs, int(r), pw.qrs, pre_q, lag)[0])
             is None, PW.is_p(xs, int(r), pw, FS)) for r in at]
    check("... and it says no exactly where p_wave.is_p does, on beats, P waves, T waves and inside the pause",
          all(a == b for a, b in said) and 0 < sum(b for _, b in said) < len(said),
          f"{sum(b for _, b in said)} P waves of {len(said)}")

    print("\nOne record, given\n")
    gap = [int(54.6 * FS) - s, int(61.2 * FS) - s]
    rec = {"sig": xw, "beats": ann, "sym": np.asarray(sym, dtype=object), "size": 0.7, "pw": None,
           "runs": {L.NOW: {"eng": {CHECK: [(WIN, "absence", (gap[0], gap[1]))]}}, L.CARRY: {"eng": {CHECK: []}}},
           "labelled": [{"t": WIN, "family": "absence", "real": True, "why": "given", "real_new": True,
                         "why_new": "given", "gap": gap}],
           "starts": {0: small}, "learning": L.learning(xr, FS)}
    out, strips = L.explain_record("icentia_new/p9", rec, {"labelled": rec["labelled"]})
    lines = CW.summary(out) + L.p_lines(out)
    learnt = any(ln.startswith("  icentia_new/p9: learnt") for ln in lines)
    check("the lost alert found and explained on now_p's window; the lines give the cause and the P wave's steps",
          len(out) == 1 and out[0]["detail"]["cause"] == CW.EXPECTED and out[0]["same_as_verdict"] and len(strips) == 1
          and any("first decided:" in ln for ln in lines) and learnt, "\n".join(lines))

    print("\nA whole record, both versions run (p_wave_eval.version_run)\n")
    rr = L.assemble(xr, br, np.zeros(len(xr), bool), None, br, np.ones(len(xr), bool), 0.7, pw,
                    real=lambda f, x, a: True)
    out2, _ = L.explain_record("icentia_new/p8", rr)
    check("the pause labelled and real, caught by both with the P wave, nothing lost; the switches put back",
          any(a["family"] == "absence" and a["real_new"] for a in rr["labelled"]) and out2 == []
          and len(rr["starts"]) == int((100.0 - WIN) / C.RULES_STRIDE_SEC) + 1
          and (Q.P_WAVE_CHECK, Q.MEMORY_CARRY) == (True, False), f"{[(a['t'], a['family']) for a in rr['labelled']]}")

    print("\nA CinC 2015 record (the 300 s before the alarm)\n")
    kinds = {"sustained_bradycardia", "extreme_bradycardia"}
    r, strip = L.cinc_with("hb", hb, np.ones(len(hb), bool), np.round(q * FS).astype(np.int64),
                           np.ones(len(hb), bool), "bradycardia", int(250 * FS), kinds, "II", PW.from_signal(hb, FS))
    check("a heart block from its start: no P wave, both versions raise it in every window, said so",
          r["windows"] == 5 and r["now_windows"] == r["carry_windows"] == 5 and strip is None
          and r["learning"]["stopped"] == L.STOPS[1], f"{r['now_windows']}, {r['carry_windows']}, {r['learning']}")

    print("\nThe run\n")
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        (tmp / "verdict.json").write_text(json.dumps({"records": {
            "icentia_new/p9": {L.NOW: {CHECK: {"caught_real": {"absence": 1}}},
                               L.CARRY: {CHECK: {"caught_real": {"absence": 0}}}, "labelled": rec["labelled"]},
            "cinc/c9": {L.NOW: {"true": True, "raised": {CHECK: True}},
                        L.CARRY: {"true": True, "raised": {CHECK: False}}}}}))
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
        check("it explains every lost alert, writes the results and a page of pictures, and gives the P wave's steps",
              code == 0 and [x["key"] for x in res["results"]] == ["icentia_new/p9", "cinc/hb"]
              and len(res["pictures"]) == 1 and not res["notes"]
              and any("The expected answer for the P wave" in ln for ln in res["lines"]),
              f"{[x['key'] for x in res['results']]}, notes {res['notes']}")

    print("\n" + ("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
