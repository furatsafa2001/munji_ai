"""The app reference (munji_ai/inference/app_reference.py) on synthetic signals, with stand-in models.

    python tests/test_app_reference.py

The stand-ins answer from the signal's own labels (experiments/app_reference_synthetic.make_case), so what each
model "says" is known and every time below is exact: what is tested is the reference's wiring, the filter, the
windows, the gate's lines, the patch-on learning, the rate engine, the beat check, the SVT tracker, the comparator
path and the decision layer, all real; only the networks are stand-ins. The real models on the same signals:
experiments/app_reference_synthetic.py.

The stand-ins (fixed before running)
    gate        P(usable) 0.05 for a 5 s block half or more inside a noise or lead-off span, else 0.95
    ShockableNet 0.95 for a 5 s window half or more inside VF, else 0.02; no namer
    RhythmNet   (0.05, 0.90, 0.05) for a 30 s window half or more inside AF, else (0.90, 0.05, 0.05)
    beat model  the signal's own QRS complexes, each painted 25 samples wide (N or PVC)
    comparator  P(ventricular) 0.99 when the beat's QRS part (100 ms either side of R) correlates under 0.90 with
                the template's, else 0.01; the size check from exports/template_comparator.json
    wide model  0.05 (narrow)

Expected (written 14 December 2026, before the first run; t is the window's time, at when the app could send it)
    clean      no alert; the patch-on templates learnt at the 40 s tick from the stretch 0 to 10 s, the same
               template, wide template and P wave as template_pairs.templates_from_signal and p_wave.from_signal
               give on the whole filtered recording (as every evaluation learnt them)
    vf         VF/VT, critical, t 130.0 (the 4th of the windows ending at 122.5, 125, 127.5, 130), at 134.0, its
               ECG kept; nothing else
    af         AF/AFL, warning, t 180.0 (the 4th AF window: 135, 150, 165, 180), at 184.0; nothing else
    asystole   asystole, critical, delay 0, at the first window more than 6 s after the last beat (within one
               stride), at = t + 4; no pause alert; nothing else
    brady      sustained_bradycardia, warning, t 145 to 165, after the beat check (delay 10 to 17.5 s,
               at = t + delay + 4), caregiver ask_patient_first, symptom question; nothing else
    profound   profound_bradycardia, critical, t 140 to 170, ECG kept; a sustained_bradycardia before it allowed
    svt        fast_narrow, warning, t 160 to 180, at = t + 6.5 (decided one stride later); nothing else
    svt_jitter no alert; the tracker's report entry entered in the doctor's report (report()["fast_narrow"])
    pvc        no alert; bigeminy counted, the PVCs counted (95% of them or more, none invented), example strips
               of an isolated PVC and of bigeminy asked for
    noise      poor_signal, info, t 160.0 (the 9th rejected rate window: those ending 140 to 202.5 have 4 or more
               of their 8 blocks in the noise), at 164.0; nothing else
    lead_off   check_patch, info, t 130.0 (4 of the last 6 ShockableNet windows touch the lead-off span), at
               134.0; nothing else
    wct        WCT, critical, t 145 to 160, ECG kept; nothing else
    small      small_signal, info, t 40.0 (the patch-on tick), at 44.0; nothing else
    late       noise for the first 55 s: poor_signal at 60.0 (the 9th of the rate windows ending 40 to 77.5,
               each with 4 or more noisy blocks), and the templates found later, still the ones the whole-recording
               search finds
    chunks     the svt case pushed 250, 37 and all samples at a time: the same alerts, times, `at` and calls
    order      inside the 60 s tick: on_beats, on_template_beats, on_beat_check, on_shockable, on_rate, on_rhythm
    filter     the reference's filtered signal is pipeline.app_model_path's

Changed after the first run (14 December 2026); the stand-ins and every other expectation untouched:
    brady, profound  the alerts came at 147.5 s, 27.5 s into the slow rhythm, where 150 s or later was written: the
               rate engine's 30 s rate drops the longest and shortest 3/16 of the intervals
               (config.RATE_RUN_TRIM), so the last normal intervals before the slow ones fall out. The offline
               engine on the same signal (rate_engine.sliding_reports on app_model_path's output) gives the same
               first findings: sustained_bradycardia at 147.5 s (38.06 bpm); in profound, sustained at 142.5 s,
               then profound at 147.5 s. Now 145 to 165 s and 140 to 170 s.
    svt        no SVT alert came, only a report entry (177.5 s), on 6 of 6 seeds. Every check of the alert held
               (share 1.00, regular 0 ms, onset drop 0.53, no VT run, not AF) except "slower before": the app's own
               30 s rate at the last decision before the run (150.0 s) was missing, because a decision has a rate
               only when its last 30 s of beats span 29.4 s or more (FastNarrowTracker._decide), which at 75 bpm
               held in 21 of the 44 decisions before; and a missing rate counts as not slower
               (experiments/fast_narrow_template.rate_before, evaluated so). So the reference is right and the
               tracker's alert has this limit. Now svt places its beats so that the decision before the run has its
               rate (regular 75 bpm, first beat at 0.2 s), for the alert's path; svt_jitter (the first signal) is
               checked for its report entry and no alert.
"""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from munji_ai import config as C  # noqa: E402
from munji_ai.data import template_pairs as TP  # noqa: E402
from munji_ai.inference import app_reference as A  # noqa: E402
from munji_ai.inference.pipeline import app_model_path  # noqa: E402
from munji_ai.rules import p_wave as PW  # noqa: E402

spec = importlib.util.spec_from_file_location("ars", ROOT / "experiments" / "app_reference_synthetic.py")
S = importlib.util.module_from_spec(spec)
sys.modules["ars"] = S                   # its dataclasses look their module up by name
spec.loader.exec_module(S)

FS = C.TARGET_FS
ok = True


def check(name, cond, detail=""):
    global ok
    ok = ok and bool(cond)
    print(f"  {'PASS' if cond else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))


# ------------------------------------------------------------------ the stand-ins
def oracle(case) -> A.Models:
    def frac(a: int, length: int, labels) -> float:
        lo, hi = a / FS, (a + length) / FS
        inside = sum(max(0.0, min(hi, e) - max(lo, s)) for lab in labels for s, e in case.spans.get(lab, []))
        return inside / (hi - lo)

    centres = np.array([k for k, _ in case.beats], np.int64)
    ids = np.array([C.BEAT_CLASS_ID[c] for _, c in case.beats], np.int64)

    def gate(X, at):
        return np.array([0.05 if frac(int(a), A.QLEN, ("noise", "lead_off")) >= 0.5 else 0.95 for a in at])

    def shockable(X, at):
        return np.array([0.95 if frac(int(a), A.SHOCK_LEN, ("VF",)) >= 0.5 else 0.02 for a in at])

    def rhythm(X, at):
        return np.array([(0.05, 0.90, 0.05) if frac(int(a), A.RHYTHM_LEN, ("AF",)) >= 0.5 else (0.90, 0.05, 0.05)
                         for a in at])

    def beat(X, at):
        out = np.zeros((len(at), A.BEAT_LEN, 4), np.float32)
        out[..., 0] = 1.0
        for r, a in enumerate(at):
            m = (centres >= a) & (centres < a + A.BEAT_LEN)
            for c, k in zip(centres[m] - a, ids[m]):
                lo, hi = max(0, c - 12), min(A.BEAT_LEN, c + 13)
                out[r, lo:hi, :] = 0.0
                out[r, lo:hi, k] = 1.0
        return out

    def comparator(X, at):
        b, t = X[:, 0, 50:101], X[:, 1, 50:101]
        b = b - b.mean(axis=1, keepdims=True)
        t = t - t.mean(axis=1, keepdims=True)
        r = (b * t).sum(axis=1) / (np.linalg.norm(b, axis=1) * np.linalg.norm(t, axis=1) + 1e-12)
        return np.where(r < 0.90, 0.99, 0.01)

    def wide(X, at=None):
        return np.full(len(X), 0.05)

    limits = json.loads((ROOT / "exports" / "template_comparator.json").read_text())["size_check"]["limits"]
    return A.Models(gate=gate, beat=beat, rhythm=rhythm, shockable=shockable, comparator=comparator, wide=wide,
                    comparator_threshold=0.5, comparator_size_limits=tuple(limits), wide_threshold=0.5,
                    namer=None, backend="oracle")


def ran(case, chunk=FS):
    return A.run(case.raw, oracle(case), case.lead_off, chunk=chunk, trace=True)


def kinds(ref):
    return [(round(a.t, 3), a.kind) for a in ref.alerts]


def only(ref, kind):
    got = [a for a in ref.alerts if a.kind == kind]
    return got, [a for a in ref.alerts if a.kind != kind]


def offline_templates(case):
    x = app_model_path(case.raw, FS)
    tpl, wide = TP.templates_from_signal(x, FS, (), TP.TEMPLATE_SEARCH_SEC)
    return tpl, wide, PW.from_signal(x, FS, (), TP.TEMPLATE_SEARCH_SEC)


def same_templates(ref, case) -> tuple:
    tpl, wide, pw = offline_templates(case)
    stretch = ref.patch_on.get("stretch")
    same = (tpl is not None and stretch == (tpl.start, tpl.end) and np.array_equal(ref.tpl_wide, wide)
            and ((pw is None and ref.p_wave is None)
                 or (pw is not None and ref.p_wave is not None and np.array_equal(pw.p, ref.p_wave.p)
                     and np.array_equal(pw.qrs, ref.p_wave.qrs) and pw.before_r_sec == ref.p_wave.before_r_sec)))
    return same, f"stretch {stretch} vs {None if tpl is None else (tpl.start, tpl.end)}"


# ------------------------------------------------------------------ the cases
def main() -> int:
    print("clean")
    case = S.make_case("clean")
    ref = ran(case)
    check("no alert", not ref.alerts, str(kinds(ref)))
    check("patch-on at the 40 s tick from the stretch 0 to 10 s, the P wave found",
          ref.patch_on.get("t") == 40.0 and ref.patch_on.get("stretch") == (0.0, 10.0) and ref.patch_on["p_wave"],
          str(ref.patch_on))
    same, why = same_templates(ref, case)
    check("the same template, wide template and P wave as the whole-recording search", same, why)
    check("the QRS size of a normal patch-on template, no small-signal notice",
          ref.patch_on["qrs_mv"] >= C.SMALL_QRS_MV, f"{ref.patch_on['qrs_mv']:.2f} mV")
    x = app_model_path(case.raw, FS)
    check("filter: the reference's signal is app_model_path's", np.allclose(ref._x.a[:ref._x.n], x, atol=1e-12)
          and ref._x.n == len(x))
    t60 = [m for t, m in ref.calls if t == 60.0]
    check("order inside a tick", t60 == ["on_beats", "on_template_beats", "on_beat_check", "on_shockable",
                                         "on_rate", "on_rhythm"], str(t60))
    n = case.raw.size
    check("every window counted once", ref.counts["gate"] == n // A.QLEN
          and ref.counts["shockable"] == (n - A.SHOCK_LEN) // A.SHOCK_STRIDE + 1
          and ref.counts["rate"] == (n - A.RATE_LEN) // A.TICK + 1
          and ref.counts["beat"] == (n - A.BEAT_LEN) // A.BEAT_STRIDE + 1
          and ref.counts["rhythm"] == (n - A.RHYTHM_LEN) // A.RHYTHM_STRIDE + 1, str(ref.counts))

    print("vf")
    case = S.make_case("vf")
    ref = ran(case)
    got, rest = only(ref, "VF/VT")
    check("VF/VT at 130.0, at 134.0, critical", len(got) == 1 and got[0].t == 130.0 and got[0].at == 134.0
          and got[0].severity == "critical", str(kinds(ref)))
    check("nothing else", not rest, str(kinds(ref)))
    check("its ECG kept", any(r.reason == "VF/VT" and r.t == 130.0 for _, r in ref.recordings))

    print("af")
    case = S.make_case("af")
    ref = ran(case)
    got, rest = only(ref, "AF/AFL")
    check("AF/AFL at 180.0, at 184.0, warning", len(got) == 1 and got[0].t == 180.0 and got[0].at == 184.0
          and got[0].severity == "warning", str(kinds(ref)))
    check("nothing else", not rest, str(kinds(ref)))

    print("asystole")
    case = S.make_case("asystole")
    ref = ran(case)
    lo = case.notes["last_beat"] + C.ASYSTOLE_CRITICAL_SEC
    got, rest = only(ref, "asystole")
    check("asystole, critical, within one stride of 6 s after the last beat, at = t + 4, decided when its window "
          "came (no delay_s: the pause check is off, config.BEAT_CHECK_PAUSE)",
          len(got) == 1 and lo < got[0].t <= lo + C.RULES_STRIDE_SEC and got[0].evidence.get("delay_s") is None
          and got[0].severity == "critical" and got[0].at == got[0].t + 4.0,
          f"{kinds(ref)}, last beat {case.notes['last_beat']:.3f} s")
    lo_p = case.notes["last_beat"] + C.PAUSE_WARNING_SEC
    check("before it its pause, warning, within one stride of 3 s after the last beat, at = t + 4, no delay_s; "
          "nothing else (with the pause check on, as until 15 Dec 2026, the pause waited and was not sent after "
          "the asystole)",
          len(rest) == 1 and rest[0].kind == "pause" and rest[0].severity == "warning"
          and lo_p < rest[0].t <= lo_p + C.RULES_STRIDE_SEC and rest[0].t < got[0].t
          and rest[0].evidence.get("delay_s") is None and rest[0].at == rest[0].t + 4.0, str(kinds(ref)))

    print("brady")
    case = S.make_case("brady")
    ref = ran(case)
    got, rest = only(ref, "sustained_bradycardia")
    a = got[0] if got else None
    check("sustained_bradycardia, warning, t 145 to 165", len(got) == 1 and 145.0 <= a.t <= 165.0
          and a.severity == "warning", str(kinds(ref)))
    if a is not None:
        d = a.evidence.get("delay_s")
        check("after the beat check: delay 10 to 17.5 s, at = t + delay + 4",
              d is not None and 10.0 <= d <= 17.5 and abs(a.at - (a.t + d + 4.0)) < 1e-6, f"delay {d}, at {a.at}")
        check("the patient asked first, with the symptom question",
              a.evidence.get("caregiver") == "ask_patient_first" and a.evidence.get("advice") == "symptoms",
              str(a.evidence))
    check("nothing else", not rest, str(kinds(ref)))

    print("profound")
    case = S.make_case("profound")
    ref = ran(case)
    got, rest = only(ref, "profound_bradycardia")
    check("profound_bradycardia, critical, t 140 to 170", len(got) == 1 and 140.0 <= got[0].t <= 170.0
          and got[0].severity == "critical", str(kinds(ref)))
    check("nothing else but a sustained_bradycardia before it",
          all(r.kind == "sustained_bradycardia" and (not got or r.t <= got[0].t) for r in rest), str(kinds(ref)))
    check("its ECG kept", any(r.reason == "profound_bradycardia" for _, r in ref.recordings))

    print("svt")
    case = S.make_case("svt")
    ref = ran(case)
    got, rest = only(ref, "fast_narrow")
    check("fast_narrow, warning, t 160 to 180, at = t + 6.5", len(got) == 1 and 160.0 <= got[0].t <= 180.0
          and got[0].severity == "warning" and abs(got[0].at - (got[0].t + 6.5)) < 1e-6, str(kinds(ref)))
    check("nothing else (no sustained_tachycardia at 160, no WCT)", not rest, str(kinds(ref)))
    svt_ref = ref

    print("svt_jitter")
    case = S.make_case("svt_jitter")
    ref = ran(case)
    entries = ref.report()["fast_narrow"]["entries"]
    check("no alert (the tracker's 'slower before' had no 30 s rate: the docstring)", not ref.alerts, str(kinds(ref)))
    check("its report entry entered in the doctor's report, at 165 to 185 s",
          len(entries) >= 1 and all(165.0 <= t <= 185.0 for t, _ in entries), str([t for t, _ in entries]))

    print("pvc")
    case = S.make_case("pvc")
    ref = ran(case)
    rep = ref.report()
    true_pvc = sum(c == "PVC" for _, c in case.beats)
    check("no alert", not ref.alerts, str(kinds(ref)))
    check("PVCs counted: 95% or more, none invented", 0.95 * true_pvc <= rep["beats"]["PVC"] <= true_pvc,
          f"{rep['beats']['PVC']} of {true_pvc}")
    check("bigeminy counted", rep["bigeminy_episodes"] >= 1, str(rep["bigeminy_episodes"]))
    ex = {e["kind"] for e in rep["ectopy_examples"]}
    check("example strips of an isolated PVC and of bigeminy", {"PVC", "bigeminy"} <= ex, str(sorted(ex)))

    print("noise")
    case = S.make_case("noise")
    ref = ran(case)
    got, rest = only(ref, "poor_signal")
    check("poor_signal at 160.0, at 164.0", len(got) == 1 and got[0].t == 160.0 and got[0].at == 164.0,
          str(kinds(ref)))
    check("nothing else", not rest, str(kinds(ref)))

    print("lead_off")
    case = S.make_case("lead_off")
    ref = ran(case)
    got, rest = only(ref, "check_patch")
    check("check_patch at 130.0, at 134.0", len(got) == 1 and got[0].t == 130.0 and got[0].at == 134.0,
          str(kinds(ref)))
    check("nothing else (no asystole while the leads were off)", not rest, str(kinds(ref)))

    print("wct")
    case = S.make_case("wct")
    ref = ran(case)
    got, rest = only(ref, "WCT")
    check("WCT, critical, t 145 to 160", len(got) == 1 and 145.0 <= got[0].t <= 160.0
          and got[0].severity == "critical", str(kinds(ref)))
    check("nothing else", not rest, str(kinds(ref)))
    check("its ECG kept", any(r.reason == "WCT" for _, r in ref.recordings))

    print("small")
    case = S.make_case("small")
    ref = ran(case)
    got, rest = only(ref, "small_signal")
    check("small_signal at the patch-on tick (40.0), at 44.0", len(got) == 1 and got[0].t == 40.0
          and got[0].at == 44.0, str(kinds(ref)))
    check("nothing else", not rest, str(kinds(ref)))

    print("late")
    case = S.make_case("late", segments=[("noise", 0.0, 55.0, 70.0), ("nsr", 55.0, 200.0, 70.0)])
    ref = ran(case)
    got, rest = only(ref, "poor_signal")
    check("poor_signal at 60.0", len(got) == 1 and got[0].t == 60.0, str(kinds(ref)))
    check("nothing else", not rest, str(kinds(ref)))
    same, why = same_templates(ref, case)
    check("the templates found later are the whole-recording search's", same and ref.patch_on.get("t", 0) > 40.0,
          f"{why}, found at {ref.patch_on.get('t')}")

    print("chunks")
    case = S.make_case("svt")
    for size in (37, case.raw.size):
        r2 = ran(case, chunk=size)
        same = ([(a.t, a.kind, a.at, a.evidence.get("delay_s")) for a in r2.alerts]
                == [(a.t, a.kind, a.at, a.evidence.get("delay_s")) for a in svt_ref.alerts]
                and r2.calls == svt_ref.calls)
        check(f"{size} samples at a time: the same alerts, at and calls as 250", same, str(kinds(r2)))

    print("\nall passed" if ok else "\nSOME FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
