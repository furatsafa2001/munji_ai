"""Two true CinC 2015 alarms with no alert of their kind in the golden file (16 December 2026): cinc/v131l (true
ventricular tachycardia: no alert) and cinc/t106s (true extreme tachycardia: AF/AFL only). Missed, or a different
definition? Read from what the reference found there (exports/app_reference_golden_v2.json): no signal is read.

    python experiments/cinc_alarm_definition.py

The definitions
---------------
The Challenge (Clifford GD et al. False alarm reduction in critical care. Physiol Meas 2016;37(8):E5-E23,
doi:10.1088/0967-3334/37/8/E5, read in full):
    VTA     five or more consecutive ventricular beats within 2.4 s (a rate of 100 per minute)
    ETC     heart rate higher than 140; more than 17 beats within 6.85 s
    The alarm is at the end of the 300 s; the Challenge's entries read the 10 to 16 s before it.
MUNJI (config.py, decision/decision_layer.py):
    VF/VT   ShockableNet at or over SHOCKABLE_THRESHOLD (0.56) in 4 of the last 6 windows (5 s every 2.5 s)
    WCT     over the last VT_SUSTAINED_SEC (30 s) of usable beats, at least VT_SUSTAINED_PVC_FRACTION (80%) PVCs,
            the rate above VT_MIN_BPM (100); the comparator's WCT is held the same way
    NSVT    3 or more consecutive PVCs above 100 that end within 30 s: report only (2017 AHA/ACC/HRS)
    tachy   sent at NOTIFY_TACHY_URGENT_BPM (180) or more held NOTIFY_SUSTAIN_SEC (30 s); 100 to 180 report only

What is measured (each from the golden file's expected answers for the case)
    beats   the beat model's beats (usable beat windows only; a beat within BEAT_DEDUP_SEC of the one before is
            the same beat) and the detector's beats the comparator judged (after the patch-on template)
    v131l   in the last 16 s: the longest run of consecutive PVCs (beat model) and of consecutive beats the
            comparator called unlike and plausible, each with its beats and rate; whether it is the Challenge's
            VTA (5 or more within 2.4 s); the beat windows usable there; ShockableNet's windows there (how many
            at or over 0.56 in any 6 in a row, the highest P); the report's NSVT runs
    t106s   in the last 16 s: the most beats in any 6.85 s and the rate they make; whether it is the Challenge's
            ETC (more than 17, over 140); the highest rate held over any 30 s of beats in the record, against 180;
            the rate engine's findings in the windows ending in the last 16 s

Expected (written 16 December 2026, before the first run; ours)
  E1. cinc/v131l: our beats hold the Challenge's VTA in the last 16 s (a run of 5 or more ventricular beats,
      beat model or comparator, at 100 or more), but no rule of ours that alerts: ShockableNet under 4 of 6 at
      0.56, and no 30 s of 80% PVCs; the report counts an NSVT. So: a different definition, by design.
  E2. cinc/t106s: the Challenge's ETC in the last 16 s (more than 17 beats in 6.85 s), and no 30 s held at 180 or
      more. So: a different definition, by design (our 140 to 180 is report only).
How it is read (written before the run): E1 or E2 as expected: by design, and it goes in the limits table. Our
beats hold no such run (or its windows were unusable): our detection did not see it, and the strip has to be
looked at before anything is said. Our beats meet one of our own alert rules and no alert came: a missed alert,
to be found.

Result (16 December 2026, read from exports/app_reference_golden_v2.json at f1bb995):
  E1. NOT as expected. In cinc/v131l's last 16 s our beats hold no ventricular run: the beat model's longest run of
      PVCs is 1 beat (of its 20 beats there; both beat windows usable), the comparator called none of its 15 beats
      there unlike; ShockableNet's 7 windows there all under 0.56 (the highest P 1.4e-8); the report has no NSVT.
      So it is not the definition: our path did not see a ventricular rhythm there. By the reading written before
      the run, nothing more is said until the strip (every ECG lead of the record, the last 20 s, with our beats
      marked) has been looked at.
  E2. As expected. In cinc/t106s's last 16 s: 18 beats within 6.85 s (149 bpm counted over the 6.85 s), the
      Challenge's ETC; the highest rate held over any 30 s of the record's beats 143.9 bpm, under 180; the rate
      engine found extreme_tachycardia there (report only), its windows usable. So it is the definition, by design:
      140 to 180 is report only.
  The strip (experiments/cinc_strip.py, 16 December 2026, read by eye; its docstring has the reading) settles E1:
      a run of fast beats is plain on lead II from about 296 to 299 s, with the arterial pressure falling, and hardly
      seen on V, the lead we read; it ends before 300 s. So v131l is the lead, and the definition too: a run of
      about 3 s that ends by itself is our NSVT, report only. Neither case is a missed alert of ours: t106s by
      design, v131l a run our lead hardly shows and short enough to be report only.
  t106s's AF/AFL alert at 75 s (16 December 2026, evening; read by eye, no doctor). From the golden file: RhythmNet's
      P(AF) 0.95 to 0.99 in every window from 30 to 120 s; the beat model's beats at a mean of 138 to 141 per minute,
      their intervals varying (coefficient of variation 15 to 17%, RMSSD 90 to 100 ms, in each 80 s of the record);
      no patch-on template found in 7 searches. The strip (cinc_strip.py, 55 to 75 s): on lead II, the lead we read,
      narrow beats at irregular intervals and no clear P wave before each; the pleth's pulses vary in height. That
      fits atrial fibrillation with a fast ventricular rate, so the alert is likely right; the Challenge's extreme
      tachycardia (a rate over 140) is true too, and the two do not exclude each other. The client's physician to
      confirm.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from munji_ai import config as C  # noqa: E402

FS = C.TARGET_FS
GOLDEN = Path("exports/app_reference_golden_v2.json")
LAST_S = 16.0                       # the Challenge's entries read 10 to 16 s before the alarm
VTA_BEATS, VTA_SPAN_S = 5, 2.4      # Clifford 2016
ETC_BEATS, ETC_SPAN_S, ETC_BPM = 17, 6.85, 140.0


def beats_of(exp: dict) -> tuple:
    """(beat model beats [(t, class)], detector beats judged by the comparator [(t, unlike and plausible)])."""
    seen, model = -1e9, []
    for row in exp["beat"]:
        if not row.get("usable"):
            continue
        for centre, cls in row["beats"]:
            t = centre / FS
            if t > seen + C.BEAT_DEDUP_SEC:
                model.append((t, cls))
                seen = t
    seen, comp = -1e9, []
    for row in exp["comparator"]:
        for b in row.get("beats", []):
            t = b[0] / FS
            if t > seen + C.BEAT_DEDUP_SEC:
                comp.append((t, bool(b[2]) and bool(b[3])))
                seen = t
    return sorted(model), sorted(comp)


def longest_run(beats: list, flag) -> dict:
    """The longest run of consecutive beats where flag(beat) holds: its beats, start, end and rate."""
    best, cur = [], []
    for b in beats:
        if flag(b):
            cur.append(b[0])
            if len(cur) > len(best):
                best = list(cur)
        else:
            cur = []
    if len(best) < 2:
        return {"beats": len(best), "start": best[0] if best else None, "end": best[-1] if best else None,
                "bpm": None}
    return {"beats": len(best), "start": best[0], "end": best[-1],
            "bpm": 60.0 * (len(best) - 1) / (best[-1] - best[0])}


def vta(run: dict) -> bool:
    """Five or more consecutive ventricular beats within 2.4 s (any five of the run in a row)."""
    return run["beats"] >= VTA_BEATS and run["bpm"] is not None and run["bpm"] >= 100.0


def most_in(times: list, span: float) -> int:
    t = np.asarray(times, float)
    if t.size == 0:
        return 0
    j = np.searchsorted(t, t + span, side="right")
    return int(np.max(j - np.arange(t.size)))


def held_30s(times: list) -> float | None:
    """The highest rate (bpm) held over any 30 s: beats in [t, t + 30) counted from the first, over their span."""
    t = np.asarray(times, float)
    best = None
    for i in range(t.size):
        j = np.searchsorted(t, t[i] + C.NOTIFY_SUSTAIN_SEC, side="left")
        if j - i >= 2 and t[j - 1] - t[i] >= C.NOTIFY_SUSTAIN_SEC - 2.0:
            bpm = 60.0 * (j - 1 - i) / (t[j - 1] - t[i])
            best = bpm if best is None else max(best, bpm)
    return best


def shock_windows(exp: dict, end: float) -> dict:
    rows = [r for r in exp["shockable"] if end - LAST_S < r["t"] <= end]
    pos = [r["p"] is not None and r["p"] >= C.SHOCKABLE_THRESHOLD for r in rows]
    n, m = C.CONFIRMATION["vf"]
    most = max((sum(pos[i:i + m]) for i in range(max(1, len(pos) - m + 1))), default=0)
    return {"windows": len(rows), "at_or_over": int(sum(pos)), "most_in_6": int(most),
            "needed": f"{n} of {m}", "highest_p": max((r["p"] for r in rows if r["p"] is not None), default=None)}


def v131l(exp: dict, end: float) -> dict:
    model, comp = beats_of(exp)
    last_m = [b for b in model if b[0] > end - LAST_S]
    last_c = [b for b in comp if b[0] > end - LAST_S]
    run_m = longest_run(last_m, lambda b: b[1] == "PVC")
    run_c = longest_run(last_c, lambda b: b[1])
    usable = [r["usable"] for r in exp["beat"] if r["t"] > end - LAST_S]
    rep = exp["report"]
    return {"beat_model_run": run_m, "beat_model_vta": vta(run_m), "comparator_run": run_c,
            "comparator_vta": vta(run_c), "beat_windows_usable": usable,
            "beat_model_beats_last_16s": len(last_m), "comparator_beats_last_16s": len(last_c),
            "shockable": shock_windows(exp, end), "nsvt_runs": rep.get("nsvt_runs"),
            "alerts": [a[:2] for a in exp["alerts"]]}


def t106s(exp: dict, end: float) -> dict:
    model, comp = beats_of(exp)
    times = [b[0] for b in comp] or [b[0] for b in model]
    src = "comparator (detector)" if comp else "beat model"
    last = [t for t in times if t > end - LAST_S]
    most = most_in(last, ETC_SPAN_S)
    rate_rows = [r for r in exp["rate"] if end - LAST_S < r["t"] <= end]
    return {"beats_from": src, "beats_last_16s": len(last), "most_in_6.85s": most,
            "their_bpm": 60.0 * (most - 1) / ETC_SPAN_S if most > 1 else None, "etc": most > ETC_BEATS,
            "held_30s_bpm": held_30s(times), "urgent_line": C.NOTIFY_TACHY_URGENT_BPM,
            "rate_findings_last_16s": sorted({f for r in rate_rows for f in r["findings"]}),
            "rate_windows_usable_last_16s": [r["usable"] for r in rate_rows],
            "alerts": [a[:2] for a in exp["alerts"]]}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--golden", type=Path, default=GOLDEN)
    a = ap.parse_args(argv)
    if not a.golden.exists():
        print(f"no {a.golden}")
        return 1
    cases = {c["name"]: c for c in json.loads(a.golden.read_text())["cases"]}
    out = {}
    for name, f in (("cinc/v131l", v131l), ("cinc/t106s", t106s)):
        c = cases.get(name)
        if c is None:
            print(f"{name}: not in the file")
            return 1
        out[name] = f(c["expected"], c["seconds"])
    print(json.dumps(out, indent=1, default=lambda v: round(v, 3) if isinstance(v, float) else str(v)))
    v, t = out["cinc/v131l"], out["cinc/t106s"]
    seen = v["beat_model_vta"] or v["comparator_vta"]
    ours = v["shockable"]["most_in_6"] >= C.CONFIRMATION["vf"][0]
    e1 = seen and not ours and bool(v["nsvt_runs"])
    e2 = t["etc"] and (t["held_30s_bpm"] is None or t["held_30s_bpm"] < C.NOTIFY_TACHY_URGENT_BPM)
    print(f"\nE1. cinc/v131l: the Challenge's VTA in our beats: {'yes' if seen else 'no'}; ShockableNet "
          f"{v['shockable']['most_in_6']} of 6 at 0.56; NSVT runs {len(v['nsvt_runs'] or [])} -> "
          + ("as expected" if e1 else "NOT as expected"))
    print(f"E2. cinc/t106s: the Challenge's ETC ({t['most_in_6.85s']} beats in 6.85 s); held 30 s "
          f"{t['held_30s_bpm']} bpm against 180 -> " + ("as expected" if e2 else "NOT as expected"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
