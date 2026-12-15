"""experiments/beat_check_alike_eval.py: the guard on built windows, the clean measure on built signals, its copy of
version_run against carry_recheck_eval's, and its bars on made-up results (no data, no models).

    python tests/test_beat_check_alike_eval.py

Expected (written 15 December 2026, before the first run)
    left_as_check     a spike of 0.2 mV 70 ms after a beat taken out: caught (0.15 mV or more), where the old measure
                      at R misses it; a leftover of 0.2 mV at R: caught both ways; a P wave of 0.25 mV 160 ms before
                      R in a block: not read (under 0.15 mV); at the record's edge: no error
    unalike_dropped   inside a quiet gap, a beat model beat away from every beat the search kept is taken away, one
                      within LOCATE_MS of a kept one stays, one near a beat it turned down goes; the gap's ends stay
    the guard         a 4.8 s pause the detector sees: real beats it missed inside, which the beat model counts, keep
                      it held as the check holds it; P waves the beat model counts inside, or spikes of noise: the
                      check holds it, the guard sends it; no template: the guard sends it; a bradycardia the check
                      holds, the guard holds too; a window not covered whole: the guard is the report as it came
    alike_on          the guard is a candidate inside it (beat_check_eval.CANDS, reports), and everything is put back
    version_run       on a made-up record with a pause, the same alerts without and with the check as
                      carry_recheck_eval.version_run, the same labelled alerts, windows and heart rate
    judge             every source, CinC true alarms, 200 clean pauses with a pause alert each way: PASS; then, each
                      alone, a REAL absence lost with the guard fails D (a bradycardia lost does not), a CinC true alarm
                      lost with it fails B, a synthetic answer lost with it fails C, a clean pause weaker with it fails
                      I (weaker with the check alone, or clean by the old measure alone, does not); 199 pause alerts:
                      not judged
    same_as_v3        records whose no-check and check results match the earlier run's, and those that differ
"""

import copy
import importlib.util
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

spec = importlib.util.spec_from_file_location("beat_check_alike_eval",
                                              ROOT / "experiments" / "beat_check_alike_eval.py")
A = importlib.util.module_from_spec(spec)
sys.modules["beat_check_alike_eval"] = A
spec.loader.exec_module(A)

import memory_carry_eval as E  # noqa: E402

from munji_ai import config as C  # noqa: E402
from munji_ai.data.preprocess import bandpass  # noqa: E402
from munji_ai.eval.eval_rules_holter import reference_report  # noqa: E402
from munji_ai.rules import beat_match as BMT  # noqa: E402
from munji_ai.rules import gap_search as GS  # noqa: E402
from munji_ai.rules import p_wave as PW  # noqa: E402
from munji_ai.rules import rate_engine as R  # noqa: E402

FS = C.TARGET_FS
WIN = C.RULES_WINDOW_SEC
OURS, CHECK, ALIKE = A.OURS, A.CHECK, A.ALIKE
DETECT = R.detect_beats
ok = True


def check(name, cond, detail=""):
    global ok
    ok = ok and bool(cond)
    print(f"  {'PASS' if cond else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))


# ------------------------------------------------------------------ built signals (as tests/test_gap_search.py)
def ecg(sec, r_times, qrs=1.0, p_mv=0.15, pr=0.16, p_sd=0.02, t_mv=0.25, qt=0.28, t_sd=0.06, p_times=None, seed=0,
        noise=0.01, r_sd=0.012) -> np.ndarray:
    """sec seconds on the model path, in mV: a narrow QRS at each R time with its T wave and P wave (or the P waves
    at p_times instead: a heart block), over Gaussian noise (tests/test_gap_search.ecg)."""
    n = int(round(sec * FS))
    k = np.arange(n)
    x = np.random.default_rng(seed).normal(0, noise, n)

    def g(c, sd, a):
        return a * np.exp(-0.5 * ((k - c * FS) / (sd * FS)) ** 2)

    for t in r_times:
        x += g(t, r_sd, qrs) - g(t + 0.03, r_sd, 0.25 * qrs) + g(t + qt, t_sd, t_mv * qrs)
        if p_mv and p_times is None:
            x += g(t - pr, p_sd, p_mv)
    for t in (() if p_times is None else p_times):
        x += g(t, p_sd, p_mv)
    return bandpass(x, C.MODEL_BAND)


def at(times) -> np.ndarray:
    return np.round(np.asarray(times, float) * FS).astype(np.int64)


def patch_on(qrs, **morph) -> tuple:
    """(QRS template, P wave) learnt from 60 s of sinus rhythm at 70 bpm (tests/test_gap_search.patch_on)."""
    t = np.arange(0.5, 59.5, 60.0 / 70.0)
    x = ecg(60.0, t, qrs, seed=11, **morph)
    p, ext = BMT.beat_windows(x, at(t), FS)
    tpl = BMT.first_template(p / FS, ext, FS)
    return tpl, PW.learn(x, FS, p, tpl)


def given(beats):
    """A stand-in detector that gives exactly these beats."""
    def det(x, fs, ref_amp_mv=None, **kw):
        return np.asarray(beats, np.int64), 0
    return det


def analysed(x, tpl, pw, beats):
    """rate_engine.analyse on x with the detector giving these beats, the gap search off; both put back."""
    keep = GS.GAP_SEARCH
    try:
        GS.GAP_SEARCH = False
        R.detect_beats = given(beats)
        return R.analyse(x, FS, template=tpl, p_wave=pw)
    finally:
        GS.GAP_SEARCH, R.detect_beats = keep, DETECT


def kinds(rep) -> list:
    return sorted(f.kind for f in rep.findings)


def both_ways(x, rep, bm, pw, tpl) -> tuple:
    """(the check's findings, the guard's); bm sorted, as the evaluation hands them in."""
    bm = np.sort(np.asarray(bm, np.int64))
    chk = A.BC.checked(rep, reference_report(bm, 0, len(x)), False)
    return kinds(chk), kinds(A.alike_checked(x, rep, bm, pw, tpl))


# ------------------------------------------------------------------ made-up results (as test_beat_check_v3_eval)
def record(hits, labelled, false=None, hours=12.0, pauses=()):
    """hits and false: {candidate: ...}, each candidate the same when one is given for OURS only."""
    false = false or {}
    return {"hours": hours, "size_mv": 1.0, "template": True, "errors": [], "labelled": labelled, "hr_ok": 9,
            "hr_n": 10, "pauses": list(pauses),
            **{c: {"false": dict(false.get(c, false.get(OURS, {}))), "hits": list(hits.get(c, hits[OURS]))}
               for c in A.ENGINES}}


def alert(t, family="absence", real=True, unsure=False):
    return {"t": t, "family": family, "real_new": real, "unsure": unsure}


def built(o, c, g, clean=True, clean_old=True, centre=250 * 400):
    return {"built": True, "clean": clean, "clean_old": clean_old, "centre": centre,
            "engines": {OURS: {"kind": o}, CHECK: {"kind": c}, ALIKE: {"kind": g}}}


def cinc(kind="asystole", true=True, o=True, c=True, g=True):
    return {"kind": kind, "true": true, "raised": {OURS: o, CHECK: c, "beat_check_asys": c, ALIKE: g}, "errors": [],
            "size_mv": 1.0, "template": True}


def full():
    """A run that passes: every source, CinC true alarms, 200 clean built pauses with a pause alert each way."""
    per = {"cinc/a1": cinc(), "cinc/b2": cinc("bradycardia", True),
           "cinc/t3": cinc("tachycardia", False, o=False, c=False, g=False)}
    pauses = [built("pause", "pause", "pause", centre=250 * (400 + k)) for k in range(200)]
    labelled = [alert(10.0), alert(20.0, real=False), alert(30.0, "brady")]
    false = {OURS: {"absence": 4}, CHECK: {"absence": 2}, ALIKE: {"absence": 3}}
    per["icentia_new/p1_s00"] = record({OURS: [True, False, True]}, labelled, false, pauses=pauses)
    for key in ("edb/e1", "fantasia/f1", "ltstdb/s1"):
        per[key] = record({OURS: [True]}, [alert(30.0, "brady")])
    syn = {"case1": {"right": "brady", OURS: ["sustained_bradycardia"], CHECK: ["sustained_bradycardia"],
                     ALIKE: ["sustained_bradycardia"], "errors": []}}
    return per, syn


def main() -> int:
    print("left_as_check")
    n = 10 * FS
    r0 = 5 * FS
    k = np.arange(n)
    spike = 0.2 * np.exp(-0.5 * ((k - (r0 + int(0.070 * FS))) / (0.008 * FS)) ** 2)
    old = float(R.qrs_amplitudes_mv(spike, np.array([r0]), FS)[0])
    new = A.left_as_check(spike, r0, "block")
    check("a spike of 0.2 mV 70 ms after R: caught now, missed by the old measure at R",
          new >= C.QRS_MIN_AMP_MV > old, f"new {new:.3f}, old {old:.3f} mV")
    at_r = 0.2 * np.exp(-0.5 * ((k - r0) / (0.008 * FS)) ** 2)
    check("a leftover of 0.2 mV at R: caught both ways",
          A.left_as_check(at_r, r0, "asystole") >= C.QRS_MIN_AMP_MV
          and float(R.qrs_amplitudes_mv(at_r, np.array([r0]), FS)[0]) >= C.QRS_MIN_AMP_MV)
    p = 0.25 * np.exp(-0.5 * ((k - (r0 - int(0.160 * FS))) / (0.020 * FS)) ** 2)
    got = A.left_as_check(p, r0, "block")
    check("a P wave of 0.25 mV 160 ms before R in a block: not read as a leftover", got < C.QRS_MIN_AMP_MV,
          f"{got:.3f} mV")
    check("at the record's edges: no error", A.left_as_check(at_r, 3, "asystole") >= 0.0
          and A.left_as_check(at_r, n - 3, "block") >= 0.0)
    check("the spans: LOCATE_MS 75 ms is 18 samples, QRS_AMP_HALF_MS 60 ms is 15", (A.LOC, A.HALF) == (18, 15))

    print("unalike_dropped")
    iv = GS.Interval(1000, 2250, True, True, pause=True)
    iv.found = [{"at": 1500, "kept": True}, {"at": 1800, "kept": False}]
    kept = A.unalike_dropped(np.array([1000, 1300, 1505, 1800, 2250]), [iv])
    check("away from a kept beat: taken away; near one: stays; near one turned down: taken away; the ends stay",
          kept.tolist() == [1000, 1505, 2250], str(kept.tolist()))
    check("no gap: nothing taken away", A.unalike_dropped(np.array([5, 9]), []).tolist() == [5, 9])

    print("the guard")
    t = np.arange(0.5, WIN - 0.4, 0.8)
    inside = (t > 20.0) & (t < 24.5)
    for qrs in (0.4, 0.3):                          # beats of 0.5 mV or more leave no quiet gap: no pause to check
        tpl, pw = patch_on(qrs, p_mv=0.05)
        x = ecg(WIN, t, qrs, 0.05, seed=3)
        rep = analysed(x, tpl, pw, at(t[~inside]))
        c, g = both_ways(x, rep, at(t), pw, tpl)
        check(f"QRS {qrs} mV: real beats the detector missed, counted by the beat model: held both ways",
              "pause" in kinds(rep) and "pause" not in c and "pause" not in g, f"{kinds(rep)} {c} {g}")
        c, g = both_ways(x, rep, at(t), pw, None)
        check(f"QRS {qrs} mV: the same with no template: the guard sends it (UNSURE)",
              "pause" not in c and "pause" in g, f"{c} {g}")
    atrial = np.arange(0.34, WIN - 0.4, 0.8)
    p_in = atrial[(atrial > 20.0) & (atrial < 24.5)]
    for qrs, p_mv in ((1.0, 0.2), (0.4, 0.2)):
        tpl, pw = patch_on(qrs, p_mv=p_mv)
        xb = ecg(WIN, t[~inside], qrs, p_mv, p_times=atrial, seed=4)
        rep = analysed(xb, tpl, pw, at(t[~inside]))
        c, g = both_ways(xb, rep, np.r_[at(t[~inside]), at(p_in)], pw, tpl)
        check(f"P waves of {p_mv} mV the beat model counts inside a true pause (a block, QRS {qrs} mV): the check "
              "holds it, the guard sends it",
              "pause" in kinds(rep) and "pause" not in c and "pause" in g, f"{kinds(rep)} {c} {g}")
    xn = ecg(WIN, t[~inside], 1.0, 0.05, seed=5)
    spikes = (21.0, 22.2, 23.4)
    kk = np.arange(len(xn))
    for s in spikes:
        xn = xn + 0.3 * np.exp(-0.5 * ((kk - s * FS) / (0.006 * FS)) ** 2)
    tpl, pw = patch_on(1.0, p_mv=0.05)
    rep = analysed(xn, tpl, pw, at(t[~inside]))
    c, g = both_ways(xn, rep, np.r_[at(t[~inside]), at(spikes)], pw, tpl)
    check("spikes of noise the beat model counts inside a true pause: the check holds it, the guard sends it",
          "pause" in kinds(rep) and "pause" not in c and "pause" in g, f"{kinds(rep)} {c} {g}")
    slow = np.arange(0.5, WIN - 0.4, 1.7)
    xs = ecg(WIN, slow, 1.0, 0.05, seed=6)
    rep = analysed(xs, tpl, pw, at(slow))
    double = np.sort(np.r_[at(slow), at(slow[:-1] + 0.85)])
    c, g = both_ways(xs, rep, double, pw, tpl)
    check("a bradycardia the check holds: the guard holds it too",
          any(f.family == "brady" for f in rep.findings) and not any(k.endswith("bradycardia") for k in c)
          and c == g, f"{kinds(rep)} {c} {g}")
    reps = {OURS: rep, CHECK: "the check's", "beat_check_asys": "x"}
    check("a window not covered whole: the guard is the report as it came",
          A.with_alike(reps, xs, double, False, pw, tpl)[ALIKE] is rep)

    print("alike_on")
    keep = (A.BC.CANDS, A.CF.reports, A.BC.reports)
    with A.alike_on():
        inside_ok = ALIKE in A.BC.CANDS and A.CF.reports is not keep[1] and A.BC.reports is not keep[2]
    check("inside: the guard is a candidate; after: all put back", inside_ok
          and (A.BC.CANDS, A.CF.reports, A.BC.reports) == keep)

    print("version_run")
    sec = 200.0
    beats_t = np.arange(1.0, sec - 1.0, 0.8)
    beats_t = beats_t[(beats_t < 120.0) | (beats_t > 125.0)]
    sig = E.ecg_at(sec, beats_t, np.ones(len(beats_t)), seed=8, noise=0.003)
    beats = at(beats_t)
    skip = np.zeros(len(sig), bool)
    bm = np.sort(np.r_[beats, at([121.0, 122.6])])
    covered = np.ones(len(sig), bool)
    from munji_ai.data import template_pairs as TP

    tpl, wide, pw = A.CF.learnt(sig, TP.TEMPLATE_SEARCH_SEC)
    with A.V.now_p():
        old_run = A.G.version_run(sig, beats, skip, None, bm, covered, pw, tpl)
        new_run = A.version_run(sig, beats, skip, None, bm, covered, pw, tpl)
    check("the same alerts as carry_recheck_eval.version_run, without and with the check",
          all(old_run["eng"][c] == new_run["eng"][c] for c in (OURS, CHECK)),
          f"{[len(old_run['eng'][c]) for c in (OURS, CHECK)]}")
    check("the same labelled alerts, windows and heart rate", old_run["ref"] == new_run["ref"]
          and all(old_run[k] == new_run[k] for k in ("used", "hr_ok", "hr_n")))
    check("and the guard's alerts", ALIKE in new_run["eng"], str(sorted(new_run["eng"])))

    print("judge")
    per, syn = full()
    lines, passed, bars = A.judge(per, syn, [], True)
    check("the passing run passes", passed is True, "; ".join(x for x in lines if "->" in x or "LOST" in x))
    check("it reports what the guard gives back of the check's cut", any("gives back" in x for x in lines))

    p2, s2 = full()
    p2["icentia_new/p1_s00"][ALIKE]["hits"] = [False, False, True]
    check("a REAL absence lost with the guard fails D", A.judge(p2, s2, [], True)[2]["D"] is False)
    p2, s2 = full()
    p2["icentia_new/p1_s00"][ALIKE]["hits"] = [True, False, False]
    p2["icentia_new/p1_s00"][CHECK]["hits"] = [True, False, False]
    got = A.judge(p2, s2, [], True)
    check("a REAL bradycardia lost does not fail D (reported)", got[2]["D"] is True
          and any("lost icentia_new/p1_s00 brady at 30.0 s" in x for x in got[0]))

    p2, s2 = full()
    p2["cinc/a1"] = cinc(g=False)
    check("a CinC true alarm lost with the guard fails B", A.judge(p2, s2, [], True)[2]["B"] is False)

    p2, s2 = full()
    s2["case1"][ALIKE] = []
    check("a synthetic answer lost with the guard fails C", A.judge(p2, s2, [], True)[2]["C"] is False)

    p2, s2 = full()
    p2["icentia_new/p1_s00"]["pauses"][0] = built("pause", None, None)
    check("a clean pause weaker with the guard fails I", A.judge(p2, s2, [], True)[2]["I"] is False)
    p2, s2 = full()
    p2["icentia_new/p1_s00"]["pauses"][0] = built("pause", None, "pause")
    check("weaker with the check alone does not", A.judge(p2, s2, [], True)[2]["I"] is True)
    p2, s2 = full()
    p2["icentia_new/p1_s00"]["pauses"].append(built("pause", None, None, clean=False, clean_old=True,
                                                    centre=250 * 900))
    check("nor one clean by the old measure alone", A.judge(p2, s2, [], True)[2]["I"] is True)

    p2, s2 = full()
    p2["icentia_new/p1_s00"]["pauses"] = p2["icentia_new/p1_s00"]["pauses"][:199]
    check("199 pause alerts: not judged", A.judge(p2, s2, [], True)[1] is None)
    p2, s2 = full()
    del p2["ltstdb/s1"]
    check("a source missing: not judged", A.judge(p2, s2, [], True)[1] is None)

    print("same_as_v3")
    per, _ = full()
    two = {k: {c: r[c] for c in (OURS, CHECK)} for k, r in per.items() if not k.startswith("cinc/")}
    v3 = {"records": copy.deepcopy(two)}
    v3["records"]["edb/e1"][CHECK]["hits"] = [False]
    got = A.same_as_v3(per, v3)
    check("the same on 3 of 4, edb/e1 differs", got == {"both": 4, "same": 3, "differ": ["edb/e1"]}, str(got))

    print("main and the file")
    tmp = Path(tempfile.mkdtemp())
    check("no gate checkpoint: 1", A.main(["--gate-ckpt", str(tmp / "none.pt")]) == 1)
    text = (ROOT / "experiments" / "beat_check_alike_eval.py").read_text()
    check("the file: no absolute path", not any(s in text for s in ("/Users/", "/home/", "/tmp/", "/mnt/", "C:\\")))

    print("ALL PASS" if ok else "SOME FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
