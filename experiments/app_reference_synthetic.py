"""The app reference (inference/app_reference.py) on synthetic signals with known answers, with the real models.

    python experiments/app_reference_synthetic.py                    # PyTorch checkpoints (checkpoints/)
    python experiments/app_reference_synthetic.py --models tflite     # the files the app ships (exports/*.tflite)
    python experiments/app_reference_synthetic.py --only vf af       # some cases

Why (14 December 2026)
----------------------
The reference runs the whole app path, raw samples to alerts. tests/test_app_reference.py checks its wiring with
stand-in models whose outputs follow the signal's own labels (oracles), so every time there is exact. This runs
the same signals through the real models: the answer the whole chain should give for each. A synthetic signal is
not a patient, so a case the models answer differently says first that the signal does not look real to them;
the stage that differed is printed (which windows the gate, ShockableNet or RhythmNet called what, which beats the
beat model found), and nothing is tuned from it.

The signals (make_case below; mV at 250 Hz, raw, as the patch sends them)
-------------------------------------------------------------------------
Every one starts with 120 s of normal sinus rhythm at 70 bpm (patch-on) and carries baseline wander (0.3 mV at
0.25 Hz and 0.1 mV at 0.07 Hz), 60 Hz hum (0.05 mV) and sensor noise (0.01 mV), so the filter has its work to
do. Beats are sums of Gaussians (P 0.12 mV, QRS about 1.3 mV peak to valley over about 80 ms, T 0.3 mV); a
ventricular beat has no P wave, a wide QRS (about 200 ms) and an inverted T wave. The leads are on throughout
(lead_off False) except in the lead-off case.

    clean      300 s sinus rhythm
    vf         VF from 120 to 180 s (4.4 to 6 Hz, 1 to 2 mV peak to valley, no QRS), sinus after
    af         AF from 120 to 480 s (no P waves, f waves 0.06 mV at 5 to 7 Hz, intervals 0.40 to 0.95 s at random)
    asystole   no beat from 120 to 130 s
    brady      35 bpm from 120 to 240 s
    profound   25 bpm from 120 to 240 s
    svt        75 bpm with no variation at all (the first beat at 0.2 s), then 160 bpm from 150 to 240 s at
               once (regular, the same beat), then 75 bpm
    svt_jitter the same with the usual small variation of sinus rhythm (1.5%) before and after
    pvc        bigeminy from 120 to 300 s (every second beat ventricular, coupled at 0.6 of the interval, a
               compensatory pause after it)
    noise      motion artifact (1.5 mV, under 3 Hz) and muscle noise (0.4 mV, over 20 Hz) from 120 to 180 s
    lead_off   the leads off from 120 to 150 s (the trace at 3 mV, flagged off by the patch)
    wct        ventricular beats at 130 bpm from 120 to 180 s
    small      the same sinus rhythm at 0.3 of the size (QRS under 0.5 mV)

Expected answers (fixed 14 December 2026, before the first run): the alerts sent, nothing else
-----------------------------------------------------------------------------------------------
(t: the window's time, seconds since patch-on; info notices count as alerts here.)

    clean      none
    vf         VF/VT (critical) at 125 to 145 s
    af         AF/AFL (warning) at 135 to 300 s
    asystole   asystole (critical) when its window comes (delay 0), from 6 s after the last beat before the stop to
               one stride (2.5 s) later; no pause alert
    brady      sustained_bradycardia (warning) at 145 to 170 s; none other
    profound   profound_bradycardia (critical) at 140 to 170 s; a sustained_bradycardia before it in the same
               episode is allowed (an escalation)
    svt        fast_narrow (warning) at 160 to 180 s; no sustained_tachycardia (160 is under 180), no WCT
    svt_jitter none: the SVT tracker sends a report entry, not the alert (below)
    pvc        none (bigeminy is for the doctor's report); reported: PVCs counted, bigeminy episodes
    noise      poor_signal (info) at 135 to 185 s; none other
    lead_off   check_patch (info) at 130 s; none other (no asystole: the leads were off)
    wct        WCT (critical) at 145 to 185 s; none other
    small      small_signal (info) at 40 s, the patch-on tick; none other

Three of these were set from the stand-in test's first run (tests/test_app_reference.py, 14 December 2026),
before this file ran: the bradycardia ranges start at 145 and 140 s, because the rate engine's 30 s rate drops the
longest and shortest 3/16 of the intervals (config.RATE_RUN_TRIM), so it is under 40 by 147.5 s (38.1 bpm; the
offline engine on the same signal gives the same); and two SVT cases. The SVT tracker sends its alert only if the
app's own 30 s rate just before the run was under 150 (FastNarrowTracker._rate_before, as
experiments/fast_narrow_template.py evaluated it). A decision has that rate only when the beats of its last 30 s
span at least 29.4 s (30 s less 60/100 s), and a missing rate counts as not slower. At 75 bpm with sinus
variation the decision just before the run had none (21 of 44 decisions before it had one), so no alert came, only
the report entry, on 6 of 6 seeds. svt places the beats so that decision has its rate, to test the alert's path;
svt_jitter keeps the variation and records the limit.

PASS for a case: every expected alert comes in its time range, and no other alert. The run's verdict lists the
cases that did not pass with the stage that differed. FAIL is not a fault of the reference by itself: the oracle
test (tests/test_app_reference.py) is what judges its wiring; here a FAIL means the chain, models included, did
not give the expected answer on that synthetic signal, and the trace says where.

Result (14 December 2026, the files the app ships: --models tflite): 12 of 13 cases passed
-----------------------------------------------------------------------------------------
    clean, svt_jitter, pvc   no alert
    vf         VF/VT at 132.5 s (ShockableNet; the namer's shadow name VF/VT)
    af         AF/AFL at 180.0 s
    asystole   asystole at 127.5 s (the last beat at 119.8 s), sent at once
    brady      sustained_bradycardia at 147.5 s
    profound   sustained_bradycardia at 142.5 s, then profound_bradycardia at 147.5 s
    svt        fast_narrow at 170.0 s
    lead_off   check_patch at 130.0 s
    wct        WCT at 157.1 s, from the comparator (all beats unlike the template, 130 bpm); the beat model called
               21 of the 129 ventricular beats PVC, as known for sustained VT (docs/template_comparator.md)
    small      small_signal at 40.0 s
    noise      FAIL: VF/VT at 135.0 s, and no poor_signal. The gate kept 11 of the 12 noisy 5 s blocks at the
               rhythm line (P(usable) 0.85 to 0.94; one 0.36) and ShockableNet called 19 of the 25 windows that
               touch it shockable (P up to 0.88). This noise is far stronger than the gate's training: 1.41 mV RMS after
               the filter, against 0.16 mV of sinus rhythm, about -19 dB, where the gate learnt from -6 to 20 dB
               (docs/model1_quality_gate.md). It is in line with the known limits (docs/alerts.md: the gate passes
               some noise; strong tremor raises false VF/VT alerts). The stand-in test passes the same case, so
               the wiring is not the cause.
Reported, not judged: in pvc the beat model counted 94 of the 105 PVCs and 4 bigeminy episodes.
With PyTorch (14 December 2026, Safa's Mac, the exported checkpoints, which load_models now checks): the same 13
answers at the same times, noise again FAIL with VF/VT at 135.0 s. A PyTorch run earlier that day had loaded beat
model v2 and an older ShockableNet (app_reference_match.py, part 0), and is void.

Reads the models only; writes runs/app_reference_synthetic.json (--out). No recording is read.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy import signal as sig

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from munji_ai import config as C  # noqa: E402

FS = C.TARGET_FS
OUT = Path("runs/app_reference_synthetic.json")
REST = ("nsr", 0.0, 120.0, 70.0)


# ------------------------------------------------------------------ the signals
@dataclass
class Case:
    name: str
    raw: np.ndarray                 # mV at 250 Hz
    lead_off: np.ndarray            # bool per sample
    beats: list                     # [(sample, "N" | "PVC")]: the QRS complexes in the signal
    spans: dict                     # "VF", "AF", "noise", "lead_off", "VT", "stop" -> [(start s, end s)]
    expect: list                    # [(kind, t_lo, t_hi)]
    allowed: tuple = ()             # kinds that may come as well
    notes: dict = field(default_factory=dict)


SEGMENTS = {
    "clean": [("nsr", 0.0, 300.0, 70.0)],
    "vf": [REST, ("vf", 120.0, 180.0), ("nsr", 180.0, 300.0, 70.0)],
    "af": [REST, ("af", 120.0, 480.0), ("nsr", 480.0, 560.0, 70.0)],
    "asystole": [REST, ("stop", 120.0, 130.0), ("nsr", 130.0, 200.0, 70.0)],
    "brady": [REST, ("nsr", 120.0, 240.0, 35.0), ("nsr", 240.0, 320.0, 70.0)],
    "profound": [REST, ("nsr", 120.0, 240.0, 25.0), ("nsr", 240.0, 320.0, 70.0)],
    "svt": [("regular", 0.0, 150.0, 75.0), ("svt", 150.0, 240.0, 160.0), ("nsr", 240.0, 330.0, 75.0)],
    "svt_jitter": [("nsr", 0.0, 150.0, 75.0), ("svt", 150.0, 240.0, 160.0), ("nsr", 240.0, 330.0, 75.0)],
    "pvc": [REST, ("bigeminy", 120.0, 300.0, 70.0), ("nsr", 300.0, 360.0, 70.0)],
    "noise": [REST, ("noise", 120.0, 180.0, 70.0), ("nsr", 180.0, 260.0, 70.0)],
    "lead_off": [REST, ("lead_off", 120.0, 150.0, 70.0), ("nsr", 150.0, 240.0, 70.0)],
    "wct": [REST, ("vt", 120.0, 180.0, 130.0), ("nsr", 180.0, 260.0, 70.0)],
    "small": [("nsr", 0.0, 120.0, 70.0)],
}
GAIN = {"small": 0.3}
START = {"svt": 0.2}                # the first beat (s); 0.5 for the others

EXPECT = {
    "clean": [],
    "vf": [("VF/VT", 125.0, 145.0)],
    "af": [("AF/AFL", 135.0, 300.0)],
    "asystole": None,               # from the last beat before the stop (make_case)
    "brady": [("sustained_bradycardia", 145.0, 170.0)],
    "profound": [("profound_bradycardia", 140.0, 170.0)],
    "svt": [("fast_narrow", 160.0, 180.0)],
    "svt_jitter": [],
    "pvc": [],
    "noise": [("poor_signal", 135.0, 185.0)],
    "lead_off": [("check_patch", 130.0, 130.0)],
    "wct": [("WCT", 145.0, 185.0)],
    "small": [("small_signal", 40.0, 40.0)],
}
# Alerts a case may send besides its expected ones. The asystole case: its pause (no beat for over 3 s) before the
# asystole, since the beat check holds no pause (config.BEAT_CHECK_PAUSE off, 15 December 2026): a pause is sent when
# its window comes, and the episode escalates to asystole. Before, the pause waited for the check and was not sent
# after the asystole.
ALLOWED = {"profound": ("sustained_bradycardia",), "asystole": ("pause",)}


def beat_times(segments, seed: int, start: float = 0.5) -> tuple:
    """[(time s, "N" | "PVC")] of the heart's beats, and the spans of each kind of segment. "regular": sinus
    rhythm with no variation at all."""
    rng = np.random.default_rng(seed)
    out, spans = [], {}
    t = start
    for seg in segments:
        kind, a, b = seg[0], seg[1], seg[2]
        label = {"vf": "VF", "af": "AF", "noise": "noise", "lead_off": "lead_off", "vt": "VT", "stop": "stop"}.get(kind)
        if label:
            spans.setdefault(label, []).append((a, b))
        if kind in ("vf", "stop"):
            t = max(t, b + 0.3)
            continue
        if kind == "af":
            while t < b:
                out.append((t, "N"))
                t += float(rng.uniform(0.40, 0.95))
            continue
        rr = 60.0 / seg[3]
        jit = {"svt": 0.003, "vt": 0.005, "regular": 0.0}.get(kind, 0.015)
        if kind == "bigeminy":
            while t < b:
                out.append((t, "N"))
                out.append((t + 0.6 * rr, "PVC"))
                t += 2.0 * rr * (1.0 + float(rng.uniform(-jit, jit)))
            continue
        cls = "PVC" if kind == "vt" else "N"
        while t < b:
            out.append((t, cls))
            t += rr * (1.0 + float(rng.uniform(-jit, jit)))
    return out, spans


def _gauss(x: np.ndarray, tt: np.ndarray, c: float, amp: float, sd: float) -> None:
    lo, hi = np.searchsorted(tt, [c - 5 * sd, c + 5 * sd])
    x[lo:hi] += amp * np.exp(-0.5 * ((tt[lo:hi] - c) / sd) ** 2)


def add_beat(x: np.ndarray, tt: np.ndarray, c: float, cls: str, rr: float, p_wave: bool, gain: float) -> None:
    """One beat at R time c (mV)."""
    q = np.sqrt(np.clip(rr, 0.3, 2.0) / 0.857)
    if cls == "PVC":
        _gauss(x, tt, c + 0.01, 1.3 * gain, 0.028)
        _gauss(x, tt, c + 0.075, -0.45 * gain, 0.030)
        _gauss(x, tt, c + max(0.20, 0.32 * q), -0.35 * gain, 0.060)
        return
    if p_wave:
        _gauss(x, tt, c - 0.16, 0.12 * gain, 0.020)
    _gauss(x, tt, c - 0.028, -0.10 * gain, 0.008)
    _gauss(x, tt, c, 1.0 * gain, 0.010)
    _gauss(x, tt, c + 0.028, -0.25 * gain, 0.009)
    _gauss(x, tt, c + 0.6 * 0.40 * np.sqrt(np.clip(rr, 0.3, 2.0)), 0.30 * gain, float(np.clip(0.045 * q, 0.03, 0.06)))


def _band(rng, n: int, lo: float | None, hi: float | None, sd: float) -> np.ndarray:
    w = rng.standard_normal(n)
    if lo and hi:
        sos = sig.butter(4, [lo, hi], btype="band", fs=FS, output="sos")
    elif hi:
        sos = sig.butter(4, hi, btype="low", fs=FS, output="sos")
    else:
        sos = sig.butter(4, lo, btype="high", fs=FS, output="sos")
    y = sig.sosfiltfilt(sos, w)
    return y / (np.std(y) + 1e-12) * sd


def vf_wave(rng, tt: np.ndarray) -> np.ndarray:
    """Coarse VF: a dominant 4.4 to 6 Hz wave drifting in frequency and size, no QRS."""
    f = 5.2 + 0.6 * np.sin(2 * np.pi * 0.13 * tt + rng.uniform(0, 6.3)) + 0.2 * np.sin(2 * np.pi * 0.41 * tt)
    ph = 2 * np.pi * np.cumsum(f) / FS
    amp = 0.55 + 0.2 * np.sin(2 * np.pi * 0.2 * tt + rng.uniform(0, 6.3))
    return amp * (np.sin(ph) + 0.3 * np.sin(2 * ph + 1.1))


def f_waves(rng, tt: np.ndarray) -> np.ndarray:
    """AF's fibrillatory waves: about 0.06 mV, 5 to 7 Hz."""
    f = 6.0 + 0.8 * np.sin(2 * np.pi * 0.07 * tt + rng.uniform(0, 6.3))
    ph = 2 * np.pi * np.cumsum(f) / FS
    return 0.06 * (1.0 + 0.3 * np.sin(2 * np.pi * 0.3 * tt)) * np.sin(ph)


def make_case(name: str, seed: int = 0, segments=None, expect=None) -> Case:
    """One of SEGMENTS by name, or given segments (with their expected alerts) under that name."""
    segs = SEGMENTS[name] if segments is None else segments
    gain = GAIN.get(name, 1.0)
    rng = np.random.default_rng(seed + 11)
    beats, spans = beat_times(segs, seed, START.get(name, 0.5))
    dur = max(s[2] for s in segs)
    n = int(round(dur * FS))
    tt = np.arange(n) / FS
    x = np.zeros(n)
    off = np.zeros(n, bool)
    for a, b in spans.get("lead_off", []):
        off[int(a * FS):int(b * FS)] = True
    in_af = np.zeros(n, bool)
    for a, b in spans.get("AF", []):
        in_af[int(a * FS):int(b * FS)] = True
    kept = []
    for i, (c, cls) in enumerate(beats):
        k = int(round(c * FS))
        if k >= n or off[min(k, n - 1)]:
            continue
        rr = (beats[i + 1][0] - c) if i + 1 < len(beats) else 60.0 / 70.0
        add_beat(x, tt, c, cls, rr, p_wave=not in_af[k], gain=gain)
        kept.append((k, cls))
    for a, b in spans.get("AF", []):
        i, j = int(a * FS), int(b * FS)
        x[i:j] += f_waves(rng, tt[i:j]) * gain
    for a, b in spans.get("VF", []):
        i, j = int(a * FS), int(b * FS)
        x[i:j] += vf_wave(rng, tt[i:j])
    for a, b in spans.get("noise", []):
        i, j = int(a * FS), int(b * FS)
        x[i:j] += _band(rng, j - i, None, 3.0, 1.5) + _band(rng, j - i, 20.0, 100.0, 0.4)
    for a, b in spans.get("lead_off", []):
        i, j = int(a * FS), int(b * FS)
        x[i:j] = 3.0
    x += 0.3 * np.sin(2 * np.pi * 0.25 * tt) + 0.1 * np.sin(2 * np.pi * 0.07 * tt + 1.0)
    x += 0.05 * np.sin(2 * np.pi * C.DEVICE_MAINS_HZ * tt) + rng.normal(0, 0.01, n)
    expect = EXPECT[name] if segments is None else (expect or [])
    notes = {}
    if expect is None:                                  # asystole: from the last beat before the stop
        a = spans["stop"][0][0]
        last = max(k for k, _ in kept if k / FS < a) / FS
        expect = [("asystole", last + C.ASYSTOLE_CRITICAL_SEC, last + C.ASYSTOLE_CRITICAL_SEC + C.RULES_STRIDE_SEC)]
        notes["last_beat"] = last
    return Case(name, x, off, kept, spans, list(expect), ALLOWED.get(name, ()), notes)


# ------------------------------------------------------------------ judging
def judge(case: Case, alerts) -> dict:
    """PASS when every expected alert comes in its range and nothing else comes (case.allowed aside)."""
    got = [(round(a.t, 3), a.kind, a.severity) for a in alerts]
    missing, used = [], set()
    for kind, lo, hi in case.expect:
        hit = [i for i, a in enumerate(alerts) if a.kind == kind and lo - 1e-6 <= a.t <= hi + 1e-6 and i not in used]
        if hit:
            used.add(hit[0])
        else:
            missing.append([kind, lo, hi])
    extra = [list(got[i]) for i, a in enumerate(alerts) if i not in used and a.kind not in case.allowed]
    return {"pass": not missing and not extra, "missing": missing, "extra": extra, "alerts": [list(g) for g in got]}


def stages(ref, case: Case) -> dict:
    """What each model said inside the case's own spans, from the reference's trace: the stage that differed."""
    tr = ref.trace or []
    out = {}

    def inside(t0, t1, spans):
        return any(a < t1 and t0 < b for a, b in spans)
    for label, spans in case.spans.items():
        sh = [e["p"] for e in tr if e["stage"] == "shockable" and inside(e["t"] - 5.0, e["t"], spans)]
        rh = [e["p"][1] for e in tr if e["stage"] == "rhythm" and inside(e["t"] - 30.0, e["t"], spans)]
        gt = [e["p"] for e in tr if e["stage"] == "gate" and inside(e["start"] / FS, e["start"] / FS + 5.0, spans)]
        out[label] = {"shockable_positive": f"{sum(p >= C.SHOCKABLE_THRESHOLD for p in sh)} of {len(sh)}",
                      "rhythm_af": f"{sum(p >= 0.60 for p in rh)} of {len(rh)}",
                      "gate_usable": f"{sum(p >= C.GATE_MIN_P['rhythm'] for p in gt)} of {len(gt)}"}
    beat = [e for e in tr if e["stage"] == "beat"]
    found = sum(len(e["beats"]) for e in beat if e["usable"])
    pvc = sum(c == "PVC" for e in beat if e["usable"] for _, c in e["beats"])
    out["beat_model"] = {"windows_analysed": f"{sum(e['usable'] for e in beat)} of {len(beat)}",
                         "beats_in_analysed_windows": found, "of_them_pvc": pvc}
    out["patch_on"] = {k: v for k, v in ref.patch_on.items()}
    out["true_beats"] = {"N": sum(c == "N" for _, c in case.beats), "PVC": sum(c == "PVC" for _, c in case.beats)}
    rep = ref.report()
    out["report"] = {k: rep[k] for k in ("beats", "bigeminy_episodes", "couplets", "nsvt", "poor_signal_windows",
                                         "lead_off_windows", "af_windows", "rhythm_windows")}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", choices=("torch", "tflite"), default="torch")
    ap.add_argument("--checkpoints", type=Path, default=Path("checkpoints"))
    ap.add_argument("--exports", type=Path, default=Path("exports"))
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--chunk", type=int, default=FS)
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args(argv)
    from munji_ai.inference.app_reference import load_models, run

    models = load_models(a.models, a.checkpoints, a.exports)
    names = a.only or list(SEGMENTS)
    res, t0 = {}, time.time()
    print(f"models: {a.models}\n")
    for name in names:
        case = make_case(name)
        t1 = time.time()
        ref = run(case.raw, models, case.lead_off, chunk=a.chunk, trace=True)
        j = judge(case, ref.alerts)
        j["stages"] = stages(ref, case)
        j["expect"] = [list(e) for e in case.expect]
        j["seconds"] = round(time.time() - t1, 1)
        res[name] = j
        print(f"{name:<9} {'PASS' if j['pass'] else 'FAIL'}   expected {j['expect'] or 'none'}")
        print(f"          sent     {j['alerts'] or 'none'}")
        if not j["pass"]:
            print(f"          missing  {j['missing']}   extra {j['extra']}")
            for k, v in j["stages"].items():
                print(f"          {k}: {v}")
    passed = [n for n in names if res[n]["pass"]]
    print(f"\n{len(passed)} of {len(names)} cases passed ({time.time() - t0:.0f} s)")
    failed = [n for n in names if not res[n]["pass"]]
    if failed:
        print("did not pass: " + ", ".join(failed) + "  (the stage lines above say which model answered otherwise)")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps({"models": a.models, "cases": res}, indent=1, default=str))
    print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
