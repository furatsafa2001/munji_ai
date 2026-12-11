"""experiments/real_check_eval.py's pieces on a built record: the windows and gaps, the beats taken out (average
beat subtraction), the cases judged, the labelled pauses found, a patient's job, the CinC window, the new patients'
selection, the counting and the verdict's bars, and the pictures.

    python tests/test_real_check_eval.py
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

import memory_carry_eval as E  # noqa: E402
import real_check as RC  # noqa: E402
import real_check_eval as RCE  # noqa: E402
import template_guard_eval as TG  # noqa: E402

from munji_ai import config as C  # noqa: E402
from munji_ai.data.preprocess import bandpass  # noqa: E402
from munji_ai.rules import beat_match as BMT  # noqa: E402

FS = C.TARGET_FS
WIN = int(C.RULES_WINDOW_SEC * FS)
ok = True


def check(name, cond, detail=""):
    global ok
    ok = ok and bool(cond)
    print(f"  {'PASS' if cond else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))


def record(minutes=12.0, qrs=0.3, p_mv=0.08, noise=0.02, seed=0, rr=0.85) -> tuple:
    """A built record: beats every rr s (2% jitter), QRS of qrs mV (3% beat to beat), P waves of p_mv, noise: (signal
    on the model path, the beats' samples, their times)."""
    sec = minutes * 60
    rng = np.random.default_rng(seed)
    t = np.cumsum(rr + rng.normal(0, 0.02, int(sec / rr) + 5))
    t = t[(t > 0.5) & (t < sec - 1.0)]
    x = E.ecg_at(sec, t, qrs * (1 + rng.normal(0, 0.03, len(t))), seed=seed, noise=noise) + E.p_at(sec, t, p_mv)
    return bandpass(x, C.MODEL_BAND), np.round(t * FS).astype(np.int64), t


def per_of(rows: dict, cinc=(), errors=0) -> dict:
    """A fabricated run: rows {patient: (group, [(kind, judge's verdict, judge_local's verdict, why, quiet)])}."""
    per = {}
    for pid, (g, cases) in rows.items():
        per[f"icentia_new/{pid}"] = {"group": g, "labelled": [], "cases": [
            {"kind": k, "gap_sec": 4.5, "built": True, "why_not": "", "quiet": q,
             "old": {"verdict": o, "why": ""}, "new": {"verdict": n, "why": w}} for k, o, n, w, q in cases]}
    for i, (true, n, w) in enumerate(cinc):
        per[f"cinc/a{i}"] = {"true": true, "judged": True, "old": {"verdict": RC.REAL, "why": ""},
                             "new": {"verdict": n, "why": w}}
    return per


def main() -> int:
    sig, beats, t = record()
    n = len(sig)
    skip = np.zeros(n, bool)

    print("The windows and the gaps\n")
    w = RCE.windows_of(beats, skip, n)
    cs = [c for c, _ in w]
    check(f"{RCE.WINDOWS_PER_PATIENT} windows, spread (each the nearest to its point), {RCE.SPACING_SEC:.0f} s apart",
          len(w) == RCE.WINDOWS_PER_PATIENT and np.all(np.diff(cs) >= RCE.SPACING_SEC * FS)
          and all(abs(c - (k + 0.5) * n / RCE.WINDOWS_PER_PATIENT) <= RCE.SCAN_SEC * FS for k, c in enumerate(cs)),
          f"{[round(c / FS) for c in cs]} s")
    sk = skip.copy()
    sk[cs[0] - 100:cs[0] + 100] = True
    holes = np.ones(len(beats), bool)
    holes[(beats > cs[1] - 3 * FS) & (beats < cs[1])] = False
    w2 = RCE.windows_of(beats[holes], sk, n)
    half = WIN // 2

    def longest(c):
        bw = beats[holes][(beats[holes] >= c - half) & (beats[holes] < c + half)]
        return np.max(np.diff(np.r_[c - half, bw, c + half - 1])) / FS

    check("a left-out sample, or a labelled gap over 2 s, and no window holding it is taken; the next nearest instead",
          len(w2) == RCE.WINDOWS_PER_PATIENT and not any(sk[c - half:c + half].any() for c, _ in w2)
          and all(longest(c) <= RCE.MAX_LABEL_GAP_SEC for c, _ in w2) and cs[0] not in [c for c, _ in w2]
          and cs[1] not in [c for c, _ in w2], f"{[round(c / FS) for c, _ in w2]} s")
    fast = RCE.windows_of(np.arange(FS, n - FS, int(0.5 * FS)), skip, n)
    check("a median interval outside 0.6 to 1.5 s: no window", fast == [], f"{fast}")
    c = cs[0]
    for gap_sec in RCE.GAPS_SEC:
        i, j = RCE.gap_of(beats, c, gap_sec)
        start = c - int(round(gap_sec * FS / 2))
        check(f"gap_of {gap_sec} s: the last beat at or before its start, the first {gap_sec} s after it or more",
              beats[i] <= start < beats[i + 1] and beats[j] - beats[i] >= gap_sec * FS
              and beats[j - 1] - beats[i] < gap_sec * FS, f"{(beats[j] - beats[i]) / FS:.2f} s")
    check("gap_of: None past the record's beats", RCE.gap_of(beats, int(beats[-1]) + FS, 4.5) is None)

    print("\nThe beats taken out (average beat subtraction)\n")
    i, j = RCE.gap_of(beats, c, 8.0)
    gone = beats[i + 1:j]
    nb, na = RC.local_beats(beats, int(beats[i]), int(beats[j]), True, True)
    near = np.r_[nb, na]
    asys = RCE.take_out(sig, gone, near, RCE.PRE_ASYS)
    block = RCE.take_out(sig, gone, near, RCE.PRE_BLOCK)
    pre, L, _ = BMT.sizes(FS)
    pw = int(0.04 * FS)                                    # the P wave, 160 ms before R, 2 sd either side

    def left(y, at, a, b):
        """What is left of a wave: the peak to peak of y averaged over the beats (the noise averaged down), over
        the signal's own."""
        k = np.arange(a, b)
        return np.ptp(np.mean([y[g + k] for g in at], axis=0)) / np.ptp(np.mean([sig[g + k] for g in at], axis=0))

    p_at = [int(g - round(0.16 * FS)) for g in gone]
    q_a, q_b = left(asys, gone, -pre, L - pre), left(block, gone, -pre, L - pre)
    p_a, p_b = left(asys, p_at, -pw, pw + 1), left(block, p_at, -pw, pw + 1)
    e0, e1 = int(beats[i]) + int(0.45 * FS), int(beats[j]) - int(0.30 * FS)
    same = all(np.array_equal(y[:e0], sig[:e0]) and np.array_equal(y[e1:], sig[e1:]) for y in (asys, block))
    check("asystole: under a quarter of the QRS left, and of the P wave; nothing outside the beats taken out changed",
          q_a < 0.25 and p_a < 0.25 and same, f"QRS {q_a:.2f}, P {p_a:.2f}")
    check("block: under a quarter of the QRS left, the P waves kept", q_b < 0.25 and p_b > 0.9,
          f"QRS {q_b:.2f}, P {p_b:.2f}")
    check("no median beat from too few beats: None", RCE.take_out(sig, gone, near[:2], RCE.PRE_ASYS) is None)

    print("\nThe cases, judged by both\n")
    rec = RC.record_of(sig, beats, 0)
    size = RCE.patch_on_size(sig)
    cases = RCE.cases_of(sig, beats, c, 0.85)
    got = {}
    for kind, gap_sec, s, x, ann, why in cases:
        old, new = RCE.both(x, ann, size, rec, s)
        got[(kind, gap_sec)] = (old["verdict"], new["verdict"])
    want = {"hole": (RC.NOT, RC.NOT), "asystole": (RC.REAL, RC.REAL), "block": (RC.REAL, RC.REAL)}
    check("each kind and length built; holes NOT, asystoles and blocks REAL, by both",
          len(cases) == 6 and all(got[(k, g)] == want[k] for k in RCE.KINDS for g in RCE.GAPS_SEC), f"{got}")
    slow = RCE.cases_of(sig, beats, c, 0.7)
    check(f"a median interval under {RCE.RR_BUILD_MIN} s: the holes built, no asystole nor block, the reason given",
          [k for k, _, _, x, _, _ in slow if x is not None] == ["hole", "hole"]
          and all(why.startswith("median interval") for k, _, _, x, _, why in slow if x is None))
    _, gl0, s0, x0, ann0, _ = cases[0]
    i0, j0 = RCE.gap_of(beats, c, gl0)
    check("the built gap is the window's longest labelled gap, its edges the beats that bound it",
          RC.labelled_gap(len(x0), ann0)[0] == (int(beats[i0] - s0), int(beats[j0] - s0)))

    print("\nThe labelled pauses, as the evaluations find them\n")
    keep = ~((beats > 300 * FS) & (beats < 307 * FS))
    found_t = RCE.labelled_absences(sig, beats[keep], skip)
    last = t[keep][t[keep] <= 300][-1]
    check("a 7 s hole in the labels at 300 s: absence alerts, the first from a window that ends over 3 s into it (the "
          "gap reaching the window's end counts, as in the evaluations) and holds it; none with every label",
          len(found_t) >= 1 and last + 3 < found_t[0] <= last + C.RULES_WINDOW_SEC
          and RCE.labelled_absences(sig, beats, skip) == [], f"{found_t}, the last label before it at {last:.2f} s")
    sk = skip.copy()
    sk[int(296 * FS):int(310 * FS)] = True
    check("... the hole's samples left out of the evaluations: no alert", RCE.labelled_absences(sig, beats[keep], sk)
          == [])

    print("\nA patient's job (the record given in place of a file)\n")
    load = RCE.W.load
    try:
        RCE.W.load = lambda name, raw, ds: (sig, beats[keep], skip)
        tag, name, out, note = RCE.record_job(("icentia_new", "p00000_s00", Path(".")))
    finally:
        RCE.W.load = load
    built = [r for r in out["cases"] if r["built"]]
    check("windows chosen, every case built and judged by both; the hole in the labels judged, no pause by both "
          "(the beats go on in it)", note == "" and len(out["windows"]) == RCE.WINDOWS_PER_PATIENT
          and len(built) == len(out["cases"]) == 24
          and all(r["old"]["verdict"] in (RC.REAL, RC.NOT) and r["new"]["verdict"] in (RC.REAL, RC.NOT, RC.UNSURE)
                  for r in built) and len(out["labelled"]) >= 1
          and all(r["old"]["verdict"] == r["new"]["verdict"] == RC.NOT for r in out["labelled"])
          and out["group"] == RCE.group_of(out["size_mv"]),
          f"{len(out['windows'])} windows, {len(built)} cases, {len(out['labelled'])} labelled")
    try:
        RCE.W.load = lambda name, raw, ds: (_ for _ in ()).throw(OSError("no file"))
        r = RCE.record_job(("icentia_new", "p00001_s00", Path(".")))
    finally:
        RCE.W.load = load
    check("a record that cannot be read: left out, named", r[2] is None and r[3].startswith("unreadable"), r[3])

    print("\nThe CinC window\n")
    tt = np.arange(0.6, 288.0, 0.9)
    xc = bandpass(E.ecg_at(300.0, tt, np.full(len(tt), 0.8), seed=3, noise=0.02), C.MODEL_BAND)
    step = int(C.RULES_STRIDE_SEC * FS)
    s, ann = RCE.cinc_window(xc, WIN, step, int(300 * FS))
    (a, b), _, after = RC.labelled_gap(WIN, ann)
    check("an asystole from 288 s: the window ending at the alarm, its gap from the last beat to the end",
          s == int(260 * FS) and abs((s + a) / FS - tt[-1]) < 0.05 and not after, f"{s / FS} s, gap from "
                                                                                    f"{(s + a) / FS:.2f} s")
    tt2 = np.arange(0.6, 300.0, 0.9)
    xd = bandpass(E.ecg_at(300.0, tt2, np.full(len(tt2), 0.8), seed=4, noise=0.02), C.MODEL_BAND)
    got2 = RCE.cinc_window(xd, WIN, step, int(300 * FS))
    g2 = None if got2 is None else np.diff(RC.labelled_gap(WIN, got2[1])[0])[0] / FS
    check("beats to the end: no window, or one whose longest gap is one interval (not judged either way)",
          got2 is None or g2 < 1.5, f"{got2 and got2[0] / FS} s, longest gap {g2}")
    tt3 = tt2[(tt2 < 257.0) | (tt2 > 262.0)]
    xe = bandpass(E.ecg_at(300.0, tt3, np.full(len(tt3), 0.8), seed=5, noise=0.02), C.MODEL_BAND)
    check("a 5 s gap ending before the alarm's last 10 s, beats after it: no window (not the alarm's gap)",
          RCE.cinc_window(xe, WIN, step, int(300 * FS)) is None)

    print("\nThe new patients\n")
    with tempfile.TemporaryDirectory() as tmp:
        extra, raw = Path(tmp) / "extra", Path(tmp) / "raw"
        (extra / "icentia11k").mkdir(parents=True)
        pool = TG.CF.pool()
        taken = pool[:3]
        for name in RCE.AFTER:
            (extra / "icentia11k" / name).write_text(json.dumps({"accepted": taken, "skipped": {}}))
        keep_after = TG.AFTER, TG.SELECTION_FILE
        sel = RCE.select_new(extra, 4, raw, set(), log=lambda *_: None, fetcher=lambda p, e: "")
        mine = json.loads((extra / "icentia11k" / RCE.SELECTION_FILE).read_text())
        check("the next patients in carry_fix_eval.pool()'s order after the six earlier runs', in this run's own file; "
              "template_guard_eval left as it was", sel["accepted"] == pool[3:7] and mine["accepted"] == pool[3:7]
              and tuple(mine["after"]) == RCE.AFTER and (TG.AFTER, TG.SELECTION_FILE) == keep_after
              and len(RCE.AFTER) == 6)

    print("\nCounting and the bars\n")
    R, N, U = RC.REAL, RC.NOT, RC.UNSURE
    good = {f"p{k}": ("under", [("hole", R, N, RC.NOT_REAL, True), ("hole", R, U, RC.HIDDEN, True),
                                ("hole", N, N, RC.NOT_REAL, True), ("asystole", R, R, "quiet", True),
                                ("block", R, R, "quiet", True), ("asystole", R, U, RC.HIDDEN, True)])
            for k in range(8)}
    good["q"] = ("over", [("hole", N, N, "unlabelled", False), ("asystole", R, R, "quiet", True)])
    lines, passed = RCE.verdict(per_of(good, cinc=[(True, R, "quiet"), (False, R, "quiet")]), [], True)
    check("every bar holds: PASS", passed and lines[-1].startswith("-> PASS"), "; ".join(lines))
    iv = RCE.tally(per_of(good))["holes"]["under"]["interval"]
    check("the drop per hole: (16 - 0) / 24, its interval at it (every patient alike)",
          abs(iv["drop"] - 16 / 24) < 1e-9 and abs(iv["low"] - iv["drop"]) < 1e-9 and iv["patients"] == 8, f"{iv}")
    bad_b = dict(good, x=("under", [("block", R, N, RC.NOT_REAL, True)]))
    bad_b2 = per_of(good, cinc=[(True, R, RC.NOT_REAL)])
    bad_b2["cinc/a0"]["new"]["verdict"] = N
    bad_c = {k: (g, [(kk, o, (R if kk == "hole" else nn), w, q) for kk, o, nn, w, q in cs])
             for k, (g, cs) in good.items()}
    bad_c2 = dict(good, z=("over", [("hole", N, R, "quiet", True)]))
    bad_d = {k: (g, [(kk, o, (U if kk in RCE.TRUE_KINDS else nn), w, q) for kk, o, nn, w, q in cs])
             for k, (g, cs) in good.items()}
    for what, per, errs, bar in (("a true pause called NOT", per_of(bad_b), [], "B"), ("a CinC true alarm called NOT",
                                                                                        bad_b2, [], "B"),
                                 ("holes no fewer real under 0.5 mV", per_of(bad_c), [], "C"),
                                 ("a hole more real at 0.5 mV or more", per_of(bad_c2), [], "C"),
                                 ("most true pauses UNSURE", per_of(bad_d), [], "D"),
                                 ("an error", per_of(good), ["icentia_new/p1: error: x"], "A")):
        lines, passed = RCE.verdict(per, errs, True)
        failed = [ln.split(".")[0].strip() for ln in lines if "FAIL" in ln and not ln.startswith("->")]
        check(f"{what}: FAIL on {bar} alone", not passed and failed == [bar], f"{failed}")
    lines, passed = RCE.verdict(per_of(good), [], False)
    check("a quick look: not judged", lines[-1] == "-> not judged")
    rep = RCE.report(per_of(good, cinc=[(True, R, "quiet")]), ["icentia_new/p9: unreadable: x"])
    check("the report: built cases by kind and length, holes by group, CinC, left out",
          any(r.startswith("  hole 4.5") for r in rep) and any(r.startswith("  under") for r in rep)
          and any(r.startswith("CinC true") for r in rep) and rep[-1].startswith("Left out"))

    print("\nThe whole run on built records, nothing fetched (a quick look)\n")
    import wfdb

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        cinc, extra, raw, outd = tmp / "cinc", tmp / "extra", tmp / "raw", tmp / "out"
        cinc.mkdir()
        for name, end, label in (("a001l", 288.0, "True alarm"), ("a002s", 300.0, "False alarm")):
            tb = np.arange(0.6, end, 0.9)
            xc = E.ecg_at(310.0, tb, np.full(len(tb), 0.8), seed=7, noise=0.02)
            wfdb.wrsamp(name, fs=FS, units=["mV"], sig_name=["II"], p_signal=xc[:, None], fmt=["16"],
                        comments=["Asystole", label], write_dir=str(cinc))
        (extra / "icentia11k" / RCE.BM.rel("p02756")).parent.mkdir(parents=True)
        kept_fns = RCE.select_new, RCE.BM.cached_patients, RCE.W.load
        buf = io.StringIO()
        try:
            RCE.select_new = lambda extra, n, raw, seen, log=print, fetcher=None: {
                "accepted": [f"p9000{k}" for k in range(n)], "split": {"val": n}, "left_out": 7, "skipped": {}}
            RCE.BM.cached_patients = lambda cache_dir=None: (set(), [])
            RCE.W.load = lambda name, raw, ds: (sig, beats[keep], skip)
            with contextlib.redirect_stdout(buf):
                code = RCE.main(["--icentia", "2", "--workers", "1", "--extra", str(extra), "--raw", str(raw),
                                 "--cinc", str(cinc), "--out", str(outd)])
        finally:
            RCE.select_new, RCE.BM.cached_patients, RCE.W.load = kept_fns
        res = json.loads((outd / RCE.OUT_FILE).read_text())
        recs = res["records"]
        check("it runs to the end: the bars' lines, the report, not judged (2 patients); every record kept",
              code == 0 and "THE LOCAL CHECK AGAINST THE ONE IN USE (judge -> judge_local)" in buf.getvalue()
              and res["lines"][-1] == "-> not judged" and not res["judged"] and set(recs) == {
                  "icentia_new/p90000_s00", "icentia_new/p90001_s00", "cinc/a001l", "cinc/a002s", "seen/p02756_s00"}
              and not res["notes"], f"exit {code}; {sorted(recs)}; {res['notes']}")
        a1, a2 = recs["cinc/a001l"], recs["cinc/a002s"]
        check("CinC: the true asystole judged, real by both; the false alarm with beats to the end not judged",
              a1["judged"] and a1["old"]["verdict"] == a1["new"]["verdict"] == RC.REAL and not a2["judged"],
              f"{a1.get('old')}, {a1.get('new', {}).get('verdict')}; {a2.get('why_not')}")
        check("the pause looked at already judged and reported; the pictures drawn (the CinC true alarm, the looked "
              "at pause)", any(r.startswith("Looked at already, p02756_s00 at 690 s") for r in res["report"])
              and len(res["pictures"]) == 1 and all(Path(f).exists() for f in res["pictures"]), f"{res['pictures']}")

    print("\nThe pictures\n")
    x = sig[:WIN]
    st = RCE.strip(x, 0, beats[beats < WIN], {"found": [100], "verdict": R}, {"found": [], "verdict": U, "gap":
                                                                                [200, 2000]}, "built")
    strips = [dict(st, title=f"t{k}") for k in range(9)] + [dict(st, unsafe=True, title="unsafe")]
    with tempfile.TemporaryDirectory() as tmp:
        files = RCE.draw(strips, Path(tmp))
        check(f"{len(strips)} strips: {RCE.PER_PAGE} to a page, every page written",
              len(files) == 3 and all(Path(f).exists() for f in files), f"{files}")
    order = RCE.ordered_strips({"a": {"strips": strips[:2]}, "b": {"strips": [strips[-1]]}})
    check("a true pause called no pause first", order[0]["title"] == "unsafe")

    print("\n" + ("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
