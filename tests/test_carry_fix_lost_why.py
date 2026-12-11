"""Why the QRS shape check lost real alerts in patients with a small QRS (experiments/carry_fix_lost_why.py), on built
signals: where the patient's beats do not look like the patch-on template, the shape check keeps them out of the size
memory, the memory stays empty, and the P waves of a real pause come in by search-back with no size rule to stop them;
where they do look like it, the pause is kept. The lines and the parts of the expected answer say which.

    python tests/test_carry_fix_lost_why.py
"""

import json
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import carry_fix_eval as CF  # noqa: E402
import carry_fix_lost_why as L  # noqa: E402
import carry_lost_why as CW  # noqa: E402
import memory_carry_eval as E  # noqa: E402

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


RR = 0.625                                       # 96 bpm: at 0.3 s past the app's 2.5 s grid, no beat near an edge
GAP = (54.675, 62.175)                           # the real pause: the last beat before it, the first after


def pause_record(sec: float = 100.0) -> tuple:
    """0.6 mV beats at 96 bpm, each with a P wave of 0.2 mV 160 ms before it; a real pause from 54.675 to 62.175 s in
    which the P waves go on alone (a heart block's pause); (signal on the model path, beat samples, P-wave samples).
    No beat is within 140 ms of a window's edge on the app's grid, where the template would not fit and the shape
    check would pass it (qrs_detect.qrs_like)."""
    grid = np.arange(0.3, sec - 0.4, RR)
    t = grid[(grid <= GAP[0] + 1e-6) | (grid >= GAP[1] - 1e-6)]
    x = E.ecg_at(sec, t, np.full(len(t), 0.6), seed=1) + E.p_at(sec, grid, 0.2)
    return (bandpass(x, C.MODEL_BAND), np.round(t * FS).astype(np.int64),
            np.round((grid - 0.16) * FS).astype(np.int64))


def median_shape(x: np.ndarray, at: np.ndarray) -> np.ndarray:
    """The median of the beat windows (beat_match.sizes) at the given samples: a template of what is there."""
    pre, n, _ = BMT.sizes(FS)
    at = at[(at - pre >= 0) & (at - pre + n <= len(x))]
    return np.median(x[(at - pre)[:, None] + np.arange(n)[None, :]], axis=0)


def main() -> int:
    xr, br, p_all = pause_record()
    p_at = p_all[p_all < int(50 * FS)]
    tpl_p = median_shape(xr, p_at)                  # a template learnt on the wrong wave: the beats do not fit it
    tpl_q = median_shape(xr, br[br < int(50 * FS)])  # the beats' own shape: they fit it

    print("Which alerts were lost\n")
    v = {"records": {
        "icentia_new/p1": {L.NOW: {CHECK: {"caught_real": {"absence": 2, "brady": 1}}},
                           L.CARRY: {CHECK: {"caught_real": {"absence": 1, "brady": 1}}}},
        "icentia_seen/p2": {L.NOW: {CHECK: {"caught_real": {"absence": 2}}}, L.CARRY: {CHECK: {"caught_real": {}}}},
        "edb/e1": {L.NOW: {CHECK: {"caught_real": {"brady": 1}}}, L.CARRY: {CHECK: {"caught_real": {"brady": 1}}}},
        "cinc/b1": {L.NOW: {"true": True, "raised": {CHECK: True}}, L.CARRY: {"true": True, "raised": {CHECK: False}}},
        "cinc/b2": {L.NOW: {"true": False, "raised": {CHECK: True}},
                    L.CARRY: {"true": False, "raised": {CHECK: False}}}}}
    check("from carry_fix_eval's verdict: the records carry_a matched fewer real alerts in (the patient looked at "
          "already too), and the true CinC alarms it lost",
          L.lost_from_verdict(v) == ([("icentia_new/p1", ["absence"]), ("icentia_seen/p2", ["absence"])], ["b1"]))
    check("the patient looked at already is read where the new ones are", L.DS_OF["icentia_seen"] == "icentia11k")

    print("\nThe template against the beats\n")
    pre, _, lag = BMT.sizes(FS)
    at = np.r_[br[:20], p_at[:20], [3, len(xr) - 3]]
    got = L.fits(xr, at, tpl_p)
    want = np.array([PW.fit(xr, int(r), tpl_p, pre, lag)[0] for r in at])
    check("each correlation exactly as the shape check reads it (p_wave.fit), nan where the template does not fit",
          np.allclose(got[:-2], want[:-2]) and np.isnan(got[-2:]).all() and np.isnan(want[-2:]).all(),
          f"{np.round(got[:3], 3)}")
    fq, fp = L.fit_summary(L.fits(xr, br, tpl_p)), L.fit_summary(L.fits(xr, p_at, tpl_p))
    check("the built case: the beats under 0.90 with the P-wave-shaped template, the P waves over it",
          fq["median"] < BMT.ALIKE_C <= fp["median"] and fq["share"] == 0.0 and fp["share"] == 1.0,
          f"beats {fq['median']:.3f}, P waves {fp['median']:.3f}")
    fs = L.fit_summary([np.nan, 0.95, 0.8, 0.92])
    check("fit_summary: those that fit, their median, the share at 0.90 or more; none for none",
          fs == {"n": 3, "median": 0.92, "share": 2 / 3}
          and L.fit_summary([]) == {"n": 0, "median": None, "share": None},
          f"{fs}")
    check("normal beats: the N labels; every label with no symbols",
          L.normal_beats([1, 2, 3], ["N", "V", "N"]).tolist() == [1, 3]
          and L.normal_beats([1, 2], None).tolist() == [1, 2])

    print("\nCauses, the trace and the parts of the expected answer\n")

    def e(how, mc, mn, now):
        return {"how": how, "memory_carry_mv": mc, "memory_now_mv": mn, "now": now}

    causes = [L.cause_of(e("accepted: search-back", None, 0.6, "size rule")),
              L.cause_of(e("accepted: relearn", 0.2, 0.6, "size rule")),
              L.cause_of(e("accepted: search-back", None, 0.6, "threshold")),
              L.cause_of(e("accepted: normal", None, 0.6, "threshold")),
              L.cause_of(e("accepted: search-back", 0.8, 0.6, "size rule")),
              L.cause_of(e("accepted: search-back", None, None, "threshold"))]
    check("causes in order: empty memory and the size rule; smaller memory; another line; the normal way; a larger "
          "memory; both memories empty",
          causes == [L.CAUSES[0], L.CAUSES[0], L.CAUSES[1], L.CAUSES[2], L.CAUSES[3], L.CAUSES[3]], f"{causes}")
    trace = [(0, 0, "memory: carried", 0.5, None), (5, 5, "accepted: normal", 0.6, 0.5),
             (5, 5, "memory: not added, shape", 0.6, 0.5), (9, 9, "accepted: normal", 0.6, 0.5),
             (9, 9, "memory: added", 0.6, 0.5), (12, 12, "search-back: shape", 0.3, 0.55),
             (15, 15, "accepted: normal", 0.6, 0.55), (15, 15, "memory: not added, shape", 0.6, 0.55)]
    check("the trace before a point: normal-way beats, those kept out by shape, recoveries turned down by shape, the "
          "memory's beats", L.before(trace, 6) == {"normal": 2, "kept_out_shape": 1, "recovery_shape": 1,
                                                   "carried": 1, "added": 1, "aged_out": 0}, f"{L.before(trace, 6)}")
    d = {"extra": [e("accepted: search-back", None, 0.6, "size rule")]}
    p1 = L.parts_of(d, {"normal": 4, "kept_out_shape": 2}, {"median": 0.7})
    p2 = L.parts_of(d, {"normal": 4, "kept_out_shape": 1}, {"median": 0.95})
    p3 = L.parts_of({"extra": []}, {"normal": 0, "kept_out_shape": 0}, {"median": None})
    check("the parts: all four; the shape kept out under half and the beats fit (c and d no); no wave at all (none)",
          p1 == dict.fromkeys("abcd", True) and p2 == {"a": True, "b": True, "c": False, "d": False}
          and p3 == dict.fromkeys("abcd", False), f"{p1}; {p2}; {p3}")

    print("\nOne window: the real pause, carry_a's memory handed on empty\n")
    s = int(30 * FS)
    xw, ann = xr[s:s + int(WIN * FS)], br[(br >= s) & (br < s + int(WIN * FS))] - s
    sym = np.asarray(["N"] * len(ann), dtype=object)
    try:
        CF.set_version(L.CARRY)
        dp = CW.explain(xw, "absence", [], ann, sym, 0.7, carry_template=tpl_p)
        dq = CW.explain(xw, "absence", [], ann, sym, 0.7, carry_template=tpl_q)
        trace_p = CW.traced(xw, [], template=tpl_p)["trace"]
    finally:
        CF.restore()
    first = dp["extra"][0] if dp["extra"] else {}
    check("with the beats unlike the template: carry_a counts the P waves in the pause by search-back, its memory "
          "empty, where now_p's size rule turns them down and keeps the pause",
          len(dp["extra"]) >= 4 and ABSENCE & set(dp["now"]["kinds"]) and not ABSENCE & set(dp["carry"]["kinds"])
          and first.get("how") == "accepted: search-back" and first.get("memory_carry_mv") is None
          and (first.get("memory_now_mv") or 0) >= 2 * first.get("size_mv", 1) and first.get("now") == "size rule",
          f"{len(dp['extra'])} extra, first {first.get('how')}, memories {first.get('memory_carry_mv')} and "
          f"{first.get('memory_now_mv')}, now: {first.get('now')}")
    cnt = L.before(trace_p, first.get("decided", len(trace_p)))
    check("... because the shape check kept every beat accepted the normal way out of the memory",
          cnt["normal"] >= 20 and cnt["kept_out_shape"] == cnt["normal"] and cnt["added"] == 0, f"{cnt}")
    check("with the beats like the template: they enter the memory, and carry_a keeps the pause too",
          not dq["extra"] and ABSENCE & set(dq["carry"]["kinds"]), f"{len(dq['extra'])} extra, {dq['carry']['kinds']}")

    print("\nOne record, given\n")
    gap = [int(round(GAP[0] * FS)) - s, int(round(GAP[1] * FS)) - s]
    rec = {"sig": xw, "beats": ann, "sym": sym, "size": 0.7, "pw": None, "tpl": tpl_p,
           "runs": {L.NOW: {"eng": {CHECK: [(WIN, "absence", (gap[0], gap[1]))]}}, L.CARRY: {"eng": {CHECK: []}}},
           "labelled": [{"t": WIN, "family": "absence", "real": True, "why": "given", "real_new": True,
                         "why_new": "given", "gap": gap}],
           "starts": {0: []}, "template_at": [0.0, 10.0], "record_fit": fq,
           "learning": {"found": False, "stopped": "no patch-on stretch"}}
    out, strips = L.explain_record("icentia_new/p9", rec, {"labelled": rec["labelled"]})
    lines = L.why_lines(out)
    r = out[0] if out else {}
    check("the lost alert found and explained on now_p's window: the expected cause, every part of the expected "
          "answer, the waves fitting the template",
          len(out) == 1 and r["detail"]["cause"] == L.EXPECTED and all(r["parts"].values()) and len(strips) == 1
          and r["same_as_verdict"] and all(x["template_fits"] and x["template_corr"] >= BMT.ALIKE_C
                                           for x in r["detail"]["extra"]), f"{r.get('parts')}")
    check("the lines: carry_lost_why's, then the shape check's, then the expected answer counted",
          any(ln.startswith("  first decided:") for ln in lines)
          and any(ln.startswith("  carry_a before the first wave:") for ln in lines)
          and "  the expected answer: a yes, b yes, c yes, d yes" in lines and "  all four: 1" in lines
          and not any("smaller memory, size rule, set before looking" in ln for ln in lines), "\n".join(lines))
    r2 = {**rec, "tpl": None}
    out2, _ = L.explain_record("icentia_new/p9", r2)
    check("with no template: said, and the parts cannot hold",
          out2 and L.shape_lines(out2[0]) == ["  no QRS template learnt: the shape check did nothing here"]
          and not out2[0]["parts"]["d"])

    print("\nA whole record, both versions run (carry_fix_eval.version_run)\n")
    rr = L.assemble(xr, br, np.zeros(len(xr), bool), None, br, np.ones(len(xr), bool), 0.7, None, tpl_p,
                    sym=np.asarray(["N"] * len(br), dtype=object), real=lambda f, x, a: True)
    out3, _ = L.explain_record("icentia_new/p8", rr)
    rq = L.assemble(xr, br, np.zeros(len(xr), bool), None, br, np.ones(len(xr), bool), 0.7, None, tpl_q,
                    real=lambda f, x, a: True)
    out4, _ = L.explain_record("icentia_new/p8", rq)
    gaps = [tuple(round(v / FS, 2) for v in r["gap_labelled"]) for r in out3]
    check("with the beats unlike the template: the pause, labelled and real (its pause and its asystole alert, each "
          "on the gap from the pause's start), is lost by carry_a, each for the expected reason; with them like it, "
          "nothing is lost; the switches put back",
          len(out3) == 2 and all(abs(g[0] - GAP[0]) < 0.05 for g in gaps)
          and all(r["detail"]["cause"] == L.EXPECTED and all(r["parts"].values()) for r in out3)
          and out4 == [] and len(rr["starts"]) == int((100.0 - WIN) / C.RULES_STRIDE_SEC) + 1
          and (Q.P_WAVE_CHECK, Q.MEMORY_CARRY, Q.SHAPE_CHECK, Q.GAP_ANCHOR) == CF.DEFAULTS,
          f"{[(a['t'], a['family']) for a in rr['labelled']]}; lost {[(r['t'], r['family']) for r in out3]} and "
          f"{len(out4)}; gaps {gaps}")

    print("\nEvery new patient's fit (reported)\n")
    rows = {"a": {"size_mv": 0.3, "template": True, "n": 900, "median": 0.85, "share": 0.4},
            "b": {"size_mv": 0.2, "template": True, "n": 800, "median": 0.95, "share": 0.8},
            "c": {"size_mv": 1.2, "template": True, "n": 700, "median": 0.97, "share": 0.9},
            "d": {"size_mv": None, "template": False},
            "e": {"size_mv": 0.9, "template": True, "n": 0, "median": None, "share": None}}
    fl = L.fit_lines(rows)
    check("by patch-on QRS: under 0.5 mV, 2 records, one under half fitting; over, 1; 2 without a template, beats "
          "or size",
          fl[1].startswith("  under 0.5 mV: 2 records; share of beats fitting, median 0.60")
          and fl[1].endswith("under half fitting in 1 of them") and fl[2].startswith("  0.5 mV or more: 1 records")
          and fl[3].endswith(": 2"), "\n".join(fl))

    print("\nThe run\n")
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        (tmp / "verdict.json").write_text(json.dumps({"icentia_new": ["p9", "p5"], "records": {
            "icentia_new/p9_s00": {L.NOW: {CHECK: {"caught_real": {"absence": 1}}},
                               L.CARRY: {CHECK: {"caught_real": {"absence": 0}}}, "labelled": rec["labelled"],
                               "size_mv": 0.3},
            "icentia_new/p5_s00": {L.NOW: {CHECK: {"caught_real": {}}}, L.CARRY: {CHECK: {"caught_real": {}}},
                               "size_mv": 1.1},
            "cinc/c9": {L.NOW: {"true": True, "raised": {CHECK: True}},
                        L.CARRY: {"true": True, "raised": {CHECK: False}}}}}))
        for f in ("gate.pt", "beat.pt"):
            (tmp / f).write_text("stub")
        keep = L.rerun, L.fit_job
        seen = []
        try:
            L.rerun = lambda ds, name, raw, gate, beat: rec
            L.fit_job = lambda job: (seen.append(job) or job[0], {"size_mv": job[3], "template": True, "n": 10,
                                                                   "median": 0.95, "share": 0.9}, "")
            args = ["--verdict", str(tmp / "verdict.json"), "--gate-ckpt", str(tmp / "gate.pt"), "--beat-ckpt",
                    str(tmp / "beat.pt"), "--extra", str(tmp), "--workers", "1"]
            code = L.main(args + ["--out", str(tmp / "out")])
            code2 = L.main(args + ["--out", str(tmp / "out2"), "--no-fit"])
        finally:
            L.rerun, L.fit_job = keep
        res = json.loads((tmp / "out" / L.OUT_FILE).read_text())
        res2 = json.loads((tmp / "out2" / L.OUT_FILE).read_text())
        check("it explains every lost alert, names the CinC alarm it does not explain, writes the results and a page "
              "of pictures; then every new patient's fit, with its size from the verdict (not with --no-fit)",
              code == code2 == 0 and [x["key"] for x in res["results"]] == ["icentia_new/p9_s00"]
              and res["notes"] == ["cinc/c9: a true alarm lost, not explained here"] and len(res["pictures"]) == 1
              and sorted(res["fit"]) == ["icentia_new/p5_s00", "icentia_new/p9_s00"]
              and sorted((j[1], j[3]) for j in seen) == [("p5_s00", 1.1), ("p9_s00", 0.3)]
              and res["fit_lines"][1].startswith("  under 0.5 mV: 1 records") and "fit" not in res2,
              f"{[x['key'] for x in res['results']]}, notes {res['notes']}, fit {sorted(res.get('fit', {}))}")

    print("\nPASS" if ok else "\nFAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
