"""Who is told, the profound bradycardia strip, the ectopy example strips and the analysis time (the client's and the
team's choices, 13 December 2026; who is told: the client's flow, 16 December 2026; munji_ai/decision/decision_layer.py,
docs/alerts.md). The Dart port must match.

Who is told, expected (written 16 December 2026, before the run): every cardiac alert carries advice "symptoms";
pause, sustained bradycardia, sustained tachycardia, AF/AFL and SVT (fast_narrow) carry caregiver
"ask_patient_first"; asystole, profound bradycardia, VF/VT and WCT carry "now"; an escalation within an episode is
"now" the moment it comes; device notices carry neither field.

Who gets check_patch, expected (written 16 December 2026, evening, before the run): its evidence "audience" is
"patient_and_caregiver" for a lead off and for a lost link alike (the team's decision: the same ordinary app
notification to both at once); the other notices keep theirs; no notice gets a caregiver route.

The resend, expected (written 16 December 2026, before the run): when no caregiver answers, the app sends the alert
again every CAREGIVER_RESEND_SEC, 300 s (the team's decision); the decision layer is unchanged by it.

    python tests/test_alert_routing.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from munji_ai import config as C  # noqa: E402
from munji_ai.decision.decision_layer import DecisionLayer  # noqa: E402
from munji_ai.rules.rate_engine import Finding, RateReport  # noqa: E402

FAILS = []


def check(name, cond, detail=""):
    print(("  PASS  " if cond else "  FAIL  ") + name + (f"  ({detail})" if detail and not cond else ""))
    if not cond:
        FAILS.append(name)


def rate(*findings):
    return RateReport(findings=list(findings))


def routes(alerts):
    return [(a.kind, a.severity, a.evidence.get("caregiver"), a.evidence.get("advice")) for a in alerts]


def one(kind, severity, value, t=50.0):
    dl = DecisionLayer()
    return dl, dl.on_rate(t, rate(Finding(kind, severity, value)), lead_off=False)


def stream(pattern, t0):
    """pattern: [(cls, bpm, count)] -> [(t, cls)] in time order."""
    out, t = [], t0
    for cls, bpm, n in pattern:
        for _ in range(n):
            out.append((t, cls))
            t += 60.0 / bpm
    return out


def feed(dl, beats, win=20.0, stride=10.0):
    """Overlapping beat windows, as the app sends them."""
    te, end = beats[0][0] + stride, beats[-1][0] + stride + win
    while te <= end:
        dl.on_beats(te, [(bt, c) for bt, c in beats if te - win < bt <= te])
        te += stride


ECTOPY = [("N", 75, 20), ("PVC", 75, 1), ("N", 75, 10),                 # an isolated PVC
          ("PVC", 75, 2), ("N", 75, 10),                                 # a couplet
          ("PVC", 75, 3), ("N", 75, 10),                                 # a triplet, at 75 bpm: not an NSVT
          ("PVC", 150, 4), ("N", 75, 10),                                # an NSVT: 4 PVCs at 150 bpm
          ("N", 75, 1), ("PVC", 75, 1), ("N", 75, 1), ("PVC", 75, 1), ("N", 75, 1), ("PVC", 75, 1),   # bigeminy
          ("N", 75, 10),
          ("N", 75, 2), ("PVC", 75, 1), ("N", 75, 2), ("PVC", 75, 1), ("N", 75, 2), ("PVC", 75, 1),   # trigeminy
          ("N", 75, 10), ("PAC", 75, 1), ("N", 75, 20)]                  # a PAC


def main() -> int:
    print("\nWho is told\n")
    dl, out = one("pause", "warning", 4.0)
    check("pause: a warning; the patient asked first, with the symptom question; no strip",
          routes(out) == [("pause", "warning", "ask_patient_first", "symptoms")] and dl.take_recording_requests() == [],
          str(routes(out)))
    dl, out = one("sustained_bradycardia", "critical", 38)
    check("sustained bradycardia (below 40 held 30 s): the same",
          routes(out) == [("sustained_bradycardia", "warning", "ask_patient_first", "symptoms")]
          and dl.take_recording_requests() == [], str(routes(out)))
    dl, out = one("profound_bradycardia", "critical", 28)
    req = dl.take_recording_requests()
    check("profound bradycardia (30 or less held 30 s): critical, the caregivers called now, the symptom question too",
          routes(out) == [("profound_bradycardia", "critical", "now", "symptoms")], str(routes(out)))
    check("... and its ECG kept, 30 s before to 30 s after (13 Dec 2026)",
          [(r.reason, r.start, r.end) for r in req] == [("profound_bradycardia", 20.0, 80.0)]
          and out[0].evidence.get("save_ecg") == {"start": 20.0, "end": 80.0}, str(req))
    dl, out = one("asystole", "critical", 7.0)
    check("asystole: critical, the caregivers called now, its ECG kept as before",
          routes(out) == [("asystole", "critical", "now", "symptoms")]
          and [r.reason for r in dl.take_recording_requests()] == ["asystole"], str(routes(out)))
    dl, out = one("sustained_tachycardia", "critical", 185)
    check("sustained tachycardia (180 held 30 s): urgent, the patient asked first (the client's flow)",
          routes(out) == [("sustained_tachycardia", "warning", "ask_patient_first", "symptoms")], str(routes(out)))

    dl = DecisionLayer()
    a1 = dl.on_rate(50.0, rate(Finding("pause", "warning", 4.0)), lead_off=False)
    a2 = dl.on_rate(52.5, rate(Finding("asystole", "critical", 7.0)), lead_off=False)
    check("a pause that becomes an asystole: the patient asked about the pause, the caregivers called the moment the "
          "asystole comes", routes(a1) == [("pause", "warning", "ask_patient_first", "symptoms")]
          and routes(a2) == [("asystole", "critical", "now", "symptoms")], str(routes(a1 + a2)))
    dl = DecisionLayer()
    a1 = dl.on_rate(50.0, rate(Finding("sustained_bradycardia", "critical", 38)))
    a2 = dl.on_rate(52.5, rate(Finding("profound_bradycardia", "critical", 28)))
    check("a slow rate that becomes profound: the patient asked, then the caregivers called, with its ECG",
          routes(a1) == [("sustained_bradycardia", "warning", "ask_patient_first", "symptoms")]
          and routes(a2) == [("profound_bradycardia", "critical", "now", "symptoms")]
          and [r.reason for r in dl.take_recording_requests()] == ["profound_bradycardia"], str(routes(a1 + a2)))

    dl = DecisionLayer()
    out = []
    for i in range(6):
        out += dl.on_shockable(100 + i * 2.5, 0.9, rate())
    check("VF/VT: the caregivers called now", [r[2:] for r in routes(out)] == [("now", "symptoms")], str(routes(out)))
    dl = DecisionLayer()
    out = []
    for i in range(6):
        out += dl.on_rhythm(100 + i * 15.0, (0.1, 0.9, 0.0), usable=True, lead_off=False)
    check("AF/AFL: urgent, the patient asked first (the client's flow)",
          routes(out) == [("AF/AFL", "warning", "ask_patient_first", "symptoms")], str(routes(out)))

    class Ev:                                   # what the SVT tracker sends: kind, t, info
        def __init__(self, kind, t, **info):
            self.kind, self.t, self.info = kind, t, info

    nums = {"bpm": 172.0, "onset_drop": 0.2, "rate_before": 80.0, "regular_ms": 8.0, "lorenz": float("nan"),
            "share": 1.0}
    dl = DecisionLayer()
    out = dl.on_fast_narrow([Ev("template", 10.0), Ev("alert", 167.5, **nums)])
    check("SVT (fast_narrow): urgent, the patient asked first (the team, 16 Dec 2026)",
          routes(out) == [("fast_narrow", "warning", "ask_patient_first", "symptoms")], str(routes(out)))
    dl = DecisionLayer()
    dl.set_baseline(True, 0.9)
    out = dl.on_fast_narrow([Ev("template", 10.0), Ev("alert", 167.5, **nums)])
    check("SVT in a patient whose own beat is wide: sent as WCT, the caregivers called now",
          routes(out) == [("WCT", "critical", "now", "symptoms")], str(routes(out)))

    dl = DecisionLayer()
    out = []
    for i in range(6):
        out += dl.on_shockable(100 + i * 2.5, 0.1, rate(), lead_off=True)
    for i in range(12):
        out += dl.on_rate(200 + i * 2.5, rate(), usable=False, lead_off=False)
    out += dl.on_patch_template(300.0, 0.3) + dl.on_patch_template(400.0, 0.3)
    check("device notices keep their own audience and get no caregiver route",
          [a.kind for a in out] == ["check_patch", "poor_signal", "small_signal", "small_signal_persistent"]
          and all("caregiver" not in a.evidence and "advice" not in a.evidence for a in out),
          str([(a.kind, a.evidence) for a in out]))
    check("who gets each notice: check_patch the patient and the caregiver, poor_signal and small_signal the "
          "patient, small_signal_persistent the caregiver",
          [a.evidence.get("audience") for a in out]
          == ["patient_and_caregiver", "patient", "patient", "caregiver"], str([a.evidence for a in out]))
    dl = DecisionLayer()
    out = []
    for i in range(6):
        out += dl.on_shockable(100 + i * 2.5, float("nan"), rate(), usable=False, no_data="bluetooth")
    check("check_patch for a lost link: the patient and the caregiver, cause bluetooth",
          [(a.kind, a.evidence.get("audience"), a.evidence.get("cause")) for a in out]
          == [("check_patch", "patient_and_caregiver", "bluetooth")], str([(a.kind, a.evidence) for a in out]))

    print("\nExample strips of ectopic beats, one of each kind a day\n")
    dl = DecisionLayer()
    beats = stream(ECTOPY, 1000.0)
    feed(dl, beats)
    r = dl.report()
    ex = r["ectopy_examples"]
    req = dl.take_recording_requests()
    check("one strip of each kind, in the order they came: PVC, couplet, triplet, NSVT, bigeminy, trigeminy, PAC",
          [e["kind"] for e in ex] == ["PVC", "couplet", "triplet", "NSVT", "bigeminy", "trigeminy", "PAC"]
          and [q.reason for q in req] == ["example:" + e["kind"] for e in ex], str([e["kind"] for e in ex]))
    counts = {k: r[k] for k in ("couplets", "triplets", "nsvt", "bigeminy_episodes", "trigeminy_episodes",
                                "pac_count")}
    check("the counts behind them are the report's own", set(counts.values()) == {1}, str(counts))
    check("each strip 10 s, from 2 s before the finding's first beat, asked for at its last beat",
          all(abs(e["end"] - e["start"] - C.EXAMPLE_STRIP_SEC) < 1e-9
              and abs(e["first_beat"] - e["start"] - C.EXAMPLE_STRIP_LEAD_SEC) < 1e-9 for e in ex)
          and all(abs(q.t - e["last_beat"]) < 1e-9 for q, e in zip(req, ex)), str(ex[:2]))
    pvc = [t for t, c in beats if c == "PVC"]
    check("the isolated PVC's strip starts 2 s before it; the NSVT's at its first PVC",
          abs(ex[0]["first_beat"] - pvc[0]) < 0.01 and abs(ex[3]["first_beat"] - pvc[6]) < 0.01,
          f"{ex[0]['first_beat']} {pvc[0]}; {ex[3]['first_beat']} {pvc[6]}")
    check("the bigeminy strip covers its 3 cycles (6 beats), the trigeminy's its 9",
          abs(ex[4]["last_beat"] - ex[4]["first_beat"] - 5 * 0.8) < 0.02
          and abs(ex[5]["last_beat"] - ex[5]["first_beat"] - 8 * 0.8) < 0.02,
          f"{ex[4]['last_beat'] - ex[4]['first_beat']:.2f} {ex[5]['last_beat'] - ex[5]['first_beat']:.2f}")
    feed(dl, stream(ECTOPY, 5000.0))
    check("the same findings again that day: no new strip, the counts go on",
          len(dl.report()["ectopy_examples"]) == 7 and dl.take_recording_requests() == []
          and dl.report()["couplets"] == 2)
    feed(dl, stream(ECTOPY, C.PVC_BURDEN_DAILY_SEC + 1000.0))
    req = dl.take_recording_requests()
    check("the next day: one of each again", len(req) == 7 and len(dl.report()["ectopy_examples"]) == 14, str(len(req)))
    dl = DecisionLayer()
    feed(dl, stream([("N", 75, 20), ("PVC", 150, 100), ("N", 75, 20)], 1000.0))      # 39.6 s of PVCs
    check("a run of 30 s or more is the WCT alert's (its own 60 s strip), not an example",
          [q.reason for q in dl.take_recording_requests()] == ["WCT"], str(dl.report()["ectopy_examples"]))
    wct = [a for a in dl.alerts if a.kind == "WCT"]
    check("... and that WCT alert: the caregivers called now",
          [(a.severity, a.evidence.get("caregiver"), a.evidence.get("advice")) for a in wct]
          == [("critical", "now", "symptoms")], str([a.evidence for a in wct]))

    print("\nTime analysed, for the report\n")
    dl = DecisionLayer()
    for i, (usable, lead, complete) in enumerate([(True, False, True)] * 4 + [(False, False, True)] * 2
                                                 + [(True, True, True)] * 2 + [(True, False, False)]):
        dl.on_rate(100 + i * 2.5, rate(), usable=usable, lead_off=lead, complete=complete)
    for i, usable in enumerate([True, True, True, False]):
        dl.on_beats(200 + i * 10.0, [], usable=usable)
    h = dl.report()["analysis_hours"]
    s = 2.5 / 3600
    check("rate windows: one stride each, analysed 4, poor signal 2, lead-off 2, missing samples 1",
          abs(h["rate"]["monitored"] - 9 * s) < 1e-12 and abs(h["rate"]["analysed"] - 4 * s) < 1e-12
          and abs(h["rate"]["poor_signal"] - 2 * s) < 1e-12 and abs(h["rate"]["lead_off"] - 2 * s) < 1e-12
          and abs(h["rate"]["no_data"] - 1 * s) < 1e-12, str(h))
    check("beat windows: one beat stride (10 s) each, analysed 3, poor signal 1",
          abs(h["beats"]["analysed"] - 30 / 3600) < 1e-12 and abs(h["beats"]["poor_signal"] - 10 / 3600) < 1e-12,
          str(h))

    print("\nThe settings\n")
    check("the buffer the app keeps holds a delayed brady strip (30 s before, decided up to 20 s late) and an "
          "NSVT example (under 30 s, 2 s lead, seen up to a beat window later)",
          C.ECG_KEEP_MIN_SEC >= C.ECG_SAVE_BEFORE_SEC + C.BEAT_CHECK_MAX_WAIT_SEC
          and C.ECG_KEEP_MIN_SEC >= C.VT_SUSTAINED_SEC + C.EXAMPLE_STRIP_LEAD_SEC + C.WINDOW_SEC["beat"])
    check("the urgent tier asked first is the client's flow's four and SVT",
          tuple(C.ASK_PATIENT_FIRST) == ("pause", "sustained_bradycardia", "sustained_tachycardia", "AF/AFL",
                                         "fast_narrow"))
    check("the flow's times: 30 s for the patient's answer, the caregiver asked after 1 min and again after 5 min",
          (C.SYMPTOM_REPLY_WAIT_SEC, C.CAREGIVER_CHECK_AFTER_SEC, C.CAREGIVER_RECHECK_SEC) == (30.0, 60.0, 300.0))
    check("no caregiver answered: the alert sent again every 5 min (the team, 16 December 2026)",
          C.CAREGIVER_RESEND_SEC == 300.0)
    check("the 13 December names are gone (one list, one meaning)",
          not hasattr(C, "CAREGIVER_IN_APP_ONLY") and not hasattr(C, "SYMPTOM_ADVICE_KINDS"))

    print("\nALL CHECKS PASSED" if not FAILS else f"\nSOME CHECKS FAILED: {FAILS}")
    return 0 if not FAILS else 1


if __name__ == "__main__":
    sys.exit(main())
