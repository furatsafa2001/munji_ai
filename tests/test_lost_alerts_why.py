"""experiments/lost_alerts_why.py: which real alerts the size memory that must earn its say lost, and what the
detector did differently in their windows, on built signals (no data, no gate, no beat model).

    python tests/test_lost_alerts_why.py
"""

import json
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import lost_alerts_why as L  # noqa: E402
import missed_beats_why as M  # noqa: E402
import test_memory_trust as TM  # noqa: E402
import test_qrs_trace as TQ  # noqa: E402
import test_rules as TR  # noqa: E402

from munji_ai import config as C  # noqa: E402
from munji_ai.rules import qrs_detect as Q  # noqa: E402

FS = C.TARGET_FS
WIN = C.RULES_WINDOW_SEC
CHECK = L.CHECK
ok = True


def check(name, cond, detail=""):
    global ok
    ok = ok and bool(cond)
    print(f"  {'PASS' if cond else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))


def alternating_standstill(onset: float, seconds: float, p_mv: float = 0.25) -> tuple:
    """Beats alternating 1.0 and 0.4 mV at 75 bpm, then from onset only P waves of p_mv (ventricular standstill);
    and the beats' samples, as labels. The size memory starts again at every beat."""
    times = TR.regular(0.4, 0.8, onset)
    amps = np.where(np.arange(len(times)) % 2 == 0, 1.0, 0.4)
    x = np.zeros(int(seconds * FS))
    for i, (t, a) in enumerate(zip(times, amps)):
        x += TR.ecg(times=[t], r_mv=a, t_mv=0.2 * a, seconds=seconds, noise_mv=0.0, seed=i)
    p = TR.ecg(times=TR.regular(onset + 0.4, 0.8, seconds - 0.4), seconds=seconds, r_mv=0.0, t_mv=0.0, p_mv=p_mv,
               seed=5)
    x[int((onset + 0.3) * FS):] = p[int((onset + 0.3) * FS):]
    return x, np.round(np.asarray(times) * FS).astype(np.int64)


def verdict_record(now: dict, trust: dict) -> dict:
    return {"now": {CHECK: {"caught_real": now}}, "trust": {CHECK: {"caught_real": trust}}}


def main() -> int:
    print("Which alerts were lost\n")
    js = {"records": {
        "icentia_new/p1": verdict_record({"absence": 2, "brady": 1}, {"absence": 1, "brady": 1}),
        "icentia_new/p2": verdict_record({"absence": 1}, {"absence": 1}),
        "edb/e1": verdict_record({"brady": 1}, {"brady": 2}),
        "cinc/a1": {"now": {"true": True, "raised": {CHECK: True}}, "trust": {"true": True, "raised": {CHECK: False}}},
        "cinc/a2": {"now": {"true": False, "raised": {CHECK: True}},
                    "trust": {"true": False, "raised": {CHECK: False}}},
        "cinc/a3": {"now": {"true": True, "raised": {CHECK: True}}, "trust": {"true": True, "raised": {CHECK: True}}}}}
    recs, cinc = L.lost_from_verdict(js)
    check("from the verdict: the records where trust matched fewer real alerts, by family, and the true CinC alarms "
          "now raised and trust did not", recs == [("icentia_new/p1", ["absence"])] and cinc == ["a1"],
          f"{recs} {cinc}")
    labelled = [{"t": 100.0, "family": "absence", "real": True, "why": "quiet"},
                {"t": 200.0, "family": "absence", "real": True, "why": "quiet"},
                {"t": 300.0, "family": "absence", "real": False, "why": "noise"},
                {"t": 400.0, "family": "brady", "real": True, "why": "labelled"}]
    lost = L.lost_alerts(labelled, [(110.0, "absence"), (95.0, "absence"), (205.0, "absence"), (300.0, "absence"),
                                    (402.5, "brady")], [(215.0, "absence"), (402.5, "brady")])
    check("a lost alert: real, matched by now within 30 s and by nothing of trust; with now's nearest alert",
          [(a["t"], a["t_now"]) for a in lost] == [(100.0, 95.0)], f"{lost}")

    print("\nThe gap and the memory, read as the detector reads them\n")
    for name, x in (("standstill after 8 s", TM.standstill(0.25, 8.0, WIN)),
                    ("a 4.5 s pause", TR.ecg(times=np.r_[TR.regular(0.5, 0.8, 15.0),
                                                         TR.regular(19.6, 0.8, WIN - 0.4)])),
                    ("72 bpm", TR.ecg(bpm=72))):
        d = L.traced(x, False)
        gap = L.quiet_gap(x, d["peaks"])
        has = bool(d["rep"].kinds() & {"pause", "asystole"})
        same = gap is None if not has else abs((gap[1] - gap[0]) / FS - d["rep"].longest_gap_sec) < 1e-9
        check(f"the quiet gap is the one the rate engine reads ({name})", same and has == (gap is not None),
              f"{sorted(d['rep'].kinds())}, gap {gap}")
    rng = np.random.default_rng(7)
    events = turned = small = bad = replay = 0
    for trust in (False, True):
        for _ in range(120):
            bpm = rng.uniform(30, 160)
            t = np.arange(rng.uniform(0.1, 1.0), WIN, 60 / bpm)
            amps = rng.choice([1.0, 0.5, 0.3]) * rng.uniform(0.4, 1.6, len(t)) ** rng.choice([0, 1, 2])
            x = TQ.ecg(WIN, t, amps, rng, rng.choice([0.005, 0.02, 0.06]))
            if rng.random() < 0.6:
                a0 = int(rng.uniform(0, 5) * FS)
                x[a0:a0 + int(0.6 * FS)] += rng.uniform(1, 6) * np.sin(2 * np.pi * 3 * np.arange(int(0.6 * FS)) / FS)
            d = L.traced(x, trust)
            states = L.memory_states(d["trace"], trust)
            for e, (held, say) in zip(d["trace"], states):
                events += 1
                med = float(np.median([s for _, s in held])) if held else None
                replay += (med is None) == (e[4] is None) and (med is None or abs(med - e[4]) <= 1e-9)
                if e[2] in M.SIZE:
                    turned += 1
                    bad += not say
                elif e[2] in L.RECOVERED and held and e[3] < Q.AMP_RECOVER_FRACTION * med:
                    small += 1
                    bad += say
    check("the memory replayed from the trace holds the detector's median at every event, either version",
          replay == events, f"{replay} of {events}")
    check("its say, replayed: every size-rule turn-down had it, and every recovered beat under half the memory's "
          "median had not", bad == 0 and turned > 0 and small > 0,
          f"{turned} turn-downs, {small} small recovered beats, {bad} against")

    print("\nOne window: the beats only trust counted, and why\n")
    x, beats = alternating_standstill(20.0, WIN)
    d = L.explain(x, "absence", beats, ["N"] * len(beats), size_mv=1.0)
    check("beats alternating 1.0 and 0.4 mV, then 0.25 mV P waves only: now reads asystole, trust does not",
          "asystole" in d["now"]["kinds"] and "asystole" not in d["trust"]["kinds"] and d["now"]["same"]
          and d["trust"]["same"], f"now {d['now']['kinds']}, trust {d['trust']['kinds']}")
    e = d["extra"][0] if d["extra"] else {}
    check("trust counted P waves in now's gap; the first it decided on was taken by a recovery while its memory had "
          "no say, and now's size rule turned it down", d["gap"] is not None and len(d["extra"]) > 0
          and d["cause"] == "no say, size rule" and e.get("how") in L.RECOVERED and e.get("say") is False
          and e.get("now") == "size rule" and e.get("label") == "not labelled" and e.get("of_patient", 1) < 0.5,
          f"{len(d['extra'])} extra; first {e}")
    check("the memory restarted in the window, under trust", len(d["restarts"]) > 0, f"{len(d['restarts'])}")
    d = L.explain(TR.ecg(bpm=72), "brady")
    check("an ordinary strip: nothing only one version counted", not d["extra"] and not d["gone"]
          and d["cause"] == "no extra beat")

    print("\nA record, both versions, as memory_trust_eval.py runs it (no gate, the labels as the beat model)\n")
    x, beats = alternating_standstill(60.0, 120.0)
    n = len(x)
    rec = L.assemble(x, beats, np.zeros(n, bool), None, beats, np.ones(n, bool), 1.0,
                     sym=np.asarray(["N"] * len(beats), dtype=object), real=lambda fam, xs, ann: True)
    out, strips = L.explain_record("synthetic/alternating", rec)
    got = [(o["t"], o["family"]) for o in out]
    check("the standstill's pause, then its asystole (the escalation), are lost alerts: matched now, not with trust",
          got == [(65.0, "absence"), (67.5, "absence")] and all(o["same_as_verdict"] for o in out), f"{got}")
    check("the detector lost them: trust read them in none of the windows within 30 s, now in some",
          out and all(o["where"] == "detector" and o["trust_windows"] == 0 and o["now_windows"] > 0 for o in out),
          f"{[(o['now_windows'], o['trust_windows'], o['windows']) for o in out]}")
    check("... each with the expected cause, and a strip each", out and len(strips) == len(out)
          and all(o["detail"]["cause"] == "no say, size rule" for o in out), f"{[o['detail']['causes'] for o in out]}")
    lines = L.summary(out)
    check("the summary names the cause and counts the expected answer", any("first decided:" in s for s in lines)
          and any(s.startswith("The expected answer") and f"{len(out)} of {len(out)}" in s for s in lines), lines[-1])

    print("\nA CinC 2015 record (the 300 s before the alarm)\n")
    x, beats = alternating_standstill(270.0, 300.0)
    r, strip = L.cinc_explained("synthetic", x, beats, np.ones(len(x), bool), "asystole", int(250 * FS),
                                {"asystole"})
    check("an asystole alarm now raises in the last 50 s and trust does not; the first such window, explained",
          r["where"] == "detector" and r["now_windows"] > 0 and r["trust_windows"] == 0 and r["start"] is not None
          and r["detail"]["cause"] == "no say, size rule" and strip is not None,
          f"{r['now_windows']} and {r['trust_windows']} of {r['windows']}; {r['detail'] and r['detail']['causes']}")
    check("its headline says the alarm", "alarm at 300 s" in L.headline(r), L.headline(r))

    print("\nThe pictures\n")
    with tempfile.TemporaryDirectory() as tmp:
        files = L.pictures(strips + [strip, None], Path(tmp))
        check("one page for the strips, written",
              len(files) == 1 and all(Path(f).stat().st_size > 10_000 for f in files), f"{files}")

    print("\nThe run, from the verdict's file (the records and the CinC alarm given, not read)\n")
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        rec_v = verdict_record({"absence": 2}, {"absence": 0})
        rec_v["labelled"] = rec["labelled"]
        (tmp / "verdict.json").write_text(json.dumps({"records": {
            "icentia_new/p9": rec_v,
            "cinc/c9": {"now": {"true": True, "raised": {CHECK: True}},
                        "trust": {"true": True, "raised": {CHECK: False}}},
        }}))
        for f in ("gate.pt", "beat.pt"):
            (tmp / f).write_text("stub")
        keep = L.rerun, L.cinc_lost, L.D.cinc_records
        try:
            L.rerun = lambda ds, name, raw, gate, beat: rec
            L.cinc_lost = lambda path, gate, beat: L.cinc_explained(
                path.stem, x, beats, np.ones(len(x), bool), "asystole", int(250 * FS), {"asystole"})
            L.D.cinc_records = lambda folder: [Path(folder) / "c9.hea"]
            code = L.main(["--verdict", str(tmp / "verdict.json"), "--gate-ckpt", str(tmp / "gate.pt"),
                           "--beat-ckpt", str(tmp / "beat.pt"), "--cinc", str(tmp), "--out", str(tmp / "out")])
        finally:
            L.rerun, L.cinc_lost, L.D.cinc_records = keep
        res = json.loads((tmp / "out" / L.OUT_FILE).read_text())
        check("it explains every lost alert and writes the results and a page of pictures", code == 0
              and [r["key"] for r in res["results"]] == ["icentia_new/p9", "icentia_new/p9", "cinc/c9"]
              and all(r.get("same_as_verdict", True) for r in res["results"]) and len(res["pictures"]) == 1
              and not res["notes"], f"{[r['key'] for r in res['results']]}, notes {res['notes']}")

    print("\nThe zoom: beats the labels left out, or P waves?\n")
    check("the labelled gap: the longest, or the longest that overlaps a given span",
          L.labelled_gap(np.array([100, 200, 900, 1000]), 2000) == (1000, 1999)
          and L.labelled_gap(np.array([100, 200, 900, 1000]), 2000, (300, 500)) == (200, 900))
    times = TR.regular(0.4, 0.8, WIN - 0.4)
    beats = np.round(np.asarray(times) * FS).astype(np.int64)
    lab = beats[(beats < 15 * FS) | (beats > 28 * FS)]
    zb = L.zoom_detail(TR.ecg(times=times, seconds=WIN, r_mv=0.3, t_mv=0.08, p_mv=0.06), lab, ["Q"] * len(lab),
                       "absence", 0.3)
    x, b = alternating_standstill(20.0, WIN)
    zp = L.zoom_detail(x, b, ["N"] * len(b), "absence", 1.0)
    check("0.3 mV beats nobody labelled for 13.6 s: the gap reads quiet (under 0.5 mV), yet their sharp size is the "
          "labelled beats' and well above the random points'", zb["gap_ptp_mv"] < 0.5 and len(zb["trust_in"]) >= 15
          and 0.8 <= zb["sharp_ratio_median"] <= 1.25 and zb["sharp_ratio_median"] > 3 * zb["sharp_ratio_random_median"]
          and abs(zb["trust_rr_s"] - 0.8) < 0.05, f"{zb['gap_ptp_mv']} mV; {zb['sharp_ratio_median']} against "
          f"{zb['sharp_ratio_random_median']}")
    check("0.25 mV P waves after a standstill: the whole beat looks alike, the sharp size is near the random points'",
          zp["corr_median"] > 0.8 and zp["sharp_ratio_median"] < 0.25
          and zp["sharp_ratio_median"] < 2 * zp["sharp_ratio_random_median"],
          f"correlation {zp['corr_median']}; sharp {zp['sharp_ratio_median']} against "
          f"{zp['sharp_ratio_random_median']}")
    lines = L.zoom_lines(zp, "synthetic/standstill", 0.0)
    check("its lines give the gap, the beats before it, what each version counted, and both comparisons",
          len(lines) == 6 and "labelled gap" in lines[0] and "sharp size" in lines[5], lines[5])
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        f = L.draw_zoom(zp, x, 0.0, b, ["N"] * len(b), "close up", tmp / "zoom.png")
        check("its picture is written", Path(f).stat().st_size > 10_000, f)
        out = tmp / "out"
        out.mkdir()
        (out / L.OUT_FILE).write_text(json.dumps({"results": [
            {"key": "icentia_new/pZ", "t": 40.0, "start": 0, "family": "absence", "size_mv": 1.0}]}))
        keep = L.BC.W.load, L.MW.labels_with_symbols
        try:
            L.BC.W.load = lambda name, raw, ds: (x, b, np.zeros(len(x), bool))
            L.MW.labels_with_symbols = lambda ds, name, raw, n: (b, np.asarray(["N"] * len(b), dtype=object))
            code = L.main(["--zoom", "icentia_new/pZ", "--out", str(out)])
        finally:
            L.BC.W.load, L.MW.labels_with_symbols = keep
        res = json.loads((out / L.ZOOM_FILE).read_text())
        check("--zoom reads the lost alert from the results, the record (given here) and writes the numbers and the "
              "picture", code == 0 and res["key"] == "icentia_new/pZ" and Path(res["picture"]).exists()
              and res["zoom"]["sharp_ratio_median"] == zp["sharp_ratio_median"], res["picture"])

    print("\n" + ("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
