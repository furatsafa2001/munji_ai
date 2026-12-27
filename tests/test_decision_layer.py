"""The decision layer's behaviour, one rule per check.

These are the cases the Dart port in the app must reproduce exactly.

    python tests/test_decision_layer.py
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from munji_ai import config as C
from munji_ai.decision.decision_layer import DecisionConfig, DecisionLayer, beats_from_mask
from munji_ai.rules.rate_engine import Finding, RateReport

ok = True


def check(name, cond, detail=""):
    global ok
    ok = ok and bool(cond)
    print(f"  {'PASS' if cond else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))


def organised(bpm=180.0):
    rr = np.full(14, 60.0 / bpm)
    return RateReport(bpm=bpm, rr_sec=rr, qrs_ms=150.0, n_beats=15)


def chaotic():
    rr = np.random.default_rng(0).uniform(0.15, 0.6, 12)
    return RateReport(bpm=float(60 / np.median(rr)), rr_sec=rr, qrs_ms=np.nan, n_beats=13)


def kinds(alerts):
    return [a.kind for a in alerts]


def run_shock(dl, ps, rate=None, lead_off=False, t0=0.0):
    out = []
    for i, p in enumerate(ps):
        out += dl.on_shockable(t0 + i * 2.5, p, rate, lead_off=lead_off)
    return out


def main() -> int:
    print("Shockable: confirmation and naming\n")
    dl = DecisionLayer()
    a = run_shock(dl, [0.9, 0.9, 0.9], chaotic())
    check("3 positive windows are not enough", a == [])
    a = run_shock(dl, [0.9], chaotic(), t0=7.5)
    check("the 4th of 6 fires one VF/VT alert", kinds(a) == ["VF/VT"])
    check("it is critical", a and a[0].severity == "critical")
    a = run_shock(dl, [0.9] * 10, chaotic(), t0=10)
    check("no repeat while the episode lasts", a == [])
    a = run_shock(dl, [0.1] * 12 + [0.9] * 4, chaotic(), t0=40)
    check("a new episode after 30 s of quiet fires again", kinds(a) == ["VF/VT"])
    dl = DecisionLayer()
    check("organised fast beats are still VF/VT, never guessed apart",
          kinds(run_shock(dl, [0.9] * 4, organised())) == ["VF/VT"])
    under = round(C.SHOCKABLE_THRESHOLD - 0.01, 2)
    dl = DecisionLayer()
    check(f"{under}, just under the threshold, never fires",
          run_shock(dl, [under] * 20, chaotic()) == [])
    dl = DecisionLayer()
    check(f"{C.SHOCKABLE_THRESHOLD}, the adopted threshold (config), fires",
          kinds(run_shock(dl, [C.SHOCKABLE_THRESHOLD] * 4, chaotic())) == ["VF/VT"])

    print("\nLead-off\n")
    dl = DecisionLayer()
    a = run_shock(dl, [0.9] * 8, chaotic(), lead_off=True)
    check("a detached patch silences VF and asks for the patch once",
          kinds(a) == ["check_patch"])
    dl2 = DecisionLayer()
    out = []
    for i in range(4):
        out += dl2.on_shockable(i * 2.5, 0.9, chaotic(), usable=False)
    check("4 positive windows marked unusable still raise VF/VT", kinds(out) == ["VF/VT"])

    print("\nNo data (16 December 2026; expected written before the first run: missing-sample windows count")
    print("for check_patch as a lead off does, its message by cause; intended counts not; no VF/VT from them)\n")
    for cause, detail in (("bluetooth", "bring the phone closer"), ("patch", "press it back on")):
        dl = DecisionLayer()
        out = []
        for i in range(8):
            out += dl.on_shockable(i * 2.5, 0.9, None, usable=False, lead_off=None, no_data=cause)
        check(f"8 windows with no data ({cause}): one check_patch, cause {cause}, no VF/VT",
              kinds(out) == ["check_patch"] and out[0].evidence.get("cause") == cause and detail in out[0].detail,
              str([(a.kind, a.evidence) for a in out]))
    dl = DecisionLayer()
    out = []
    for i in range(8):
        out += dl.on_shockable(i * 2.5, float("nan"), None, usable=False, lead_off=None, no_data="intended")
    check("8 windows with no data (intended: charging, switched off): nothing", out == [], str(kinds(out)))
    dl = DecisionLayer()
    out = []
    for i in range(3):
        out += dl.on_shockable(i * 2.5, 0.1, chaotic(), lead_off=True)
    out += dl.on_shockable(7.5, float("nan"), None, usable=False, lead_off=None, no_data="bluetooth")
    check("3 windows lead off then 1 with no link: one check_patch (4 of 6), the newest cause",
          kinds(out) == ["check_patch"] and out[0].evidence.get("cause") == "bluetooth", str(kinds(out)))
    dl = DecisionLayer()
    a = run_shock(dl, [0.9] * 8, chaotic(), lead_off=True)
    check("a lead off with data: check_patch, cause patch, to the patient and the caregiver (16 Dec, evening)",
          kinds(a) == ["check_patch"]
          and a[0].evidence == {"cause": "patch", "audience": "patient_and_caregiver"}, str([x.evidence for x in a]))
    try:
        DecisionLayer().on_shockable(0.0, 0.1, None, no_data="wifi")
        check("an unknown cause refused", False)
    except ValueError:
        check("an unknown cause refused", True)

    print("\nAF\n")
    dl = DecisionLayer()
    out = []
    for i in range(10):
        out += dl.on_rhythm(i * 15, (0.1, 0.8, 0.1))
    check("4 AF windows of 6 raise one AF/AFL alert", kinds(out) == ["AF/AFL"])
    out = []
    for i in range(60):
        out += dl.on_rhythm(150 + i * 15, (0.9, 0.05, 0.05))
    for i in range(6):
        out += dl.on_rhythm(1200 + i * 15, (0.1, 0.8, 0.1))
    check("a new AF episode within 24 h is not re-alerted", out == [])
    out = []
    for i in range(60):
        out += dl.on_rhythm(3000 + i * 15, (0.9, 0.05, 0.05))
    for i in range(6):
        out += dl.on_rhythm(90000 + i * 15, (0.1, 0.8, 0.1))
    check("after 24 h it may alert again", kinds(out) == ["AF/AFL"])
    r = dl.report()
    check("every AF window counts in the burden", r["af_windows"] == 22
          and abs(r["af_burden"] - 22 / r["rhythm_windows"]) < 1e-9,
          f"{r['af_windows']} AF of {r['rhythm_windows']}")

    dl = DecisionLayer()
    out = []
    for i in range(10):
        out += dl.on_rhythm(i * 15, (0.1, 0.1, 0.8))
    check("OTHER is never alerted, only counted", out == [] and dl.report()["other_windows"] == 10)
    dl = DecisionLayer()
    out = []
    for i in range(10):
        out += dl.on_rhythm(i * 15, (0.1, 0.8, 0.1), usable=False)
    check("unusable windows neither alert nor count", out == []
          and dl.report()["rhythm_windows"] == 0)

    print("\nPriority\n")
    dl = DecisionLayer()
    run_shock(dl, [0.9] * 4, chaotic())
    out = []
    for i in range(6):
        out += dl.on_rhythm(10 + i * 15, (0.1, 0.8, 0.1))
    check("no AF alert while a VF episode is active", out == [])

    print("\nRate rules: what is sent and what is only reported\n")

    def rate(*findings, bpm=float("nan")):
        return RateReport(bpm=bpm, findings=list(findings))

    def run_rate(dl, reports, t0=0.0, **kw):
        out = []
        for i, r in enumerate(reports):
            out += dl.on_rate(t0 + i * 2.5, r, **kw)
        return out

    def sev(alerts):
        return [(a.kind, a.severity) for a in alerts]

    extreme = rate(Finding("extreme_bradycardia", "critical", 35))
    dl = DecisionLayer()
    out = run_rate(dl, [extreme] * 20)
    check("a graded finding (35 bpm, critical tier) is never sent", out == [])
    check("... it is counted for the report",
          dl.report()["rate_report_windows"].get("brady", {}).get("critical") == 20)
    dl = DecisionLayer()
    out = run_rate(dl, [rate(Finding("tachycardia", "warning", 115))] * 20)
    check("tachycardia above 110 (warning tier) is never sent", out == [])

    s_brady = rate(Finding("extreme_bradycardia", "critical", 35),
                   Finding("sustained_bradycardia", "critical", 35))
    p_brady = rate(Finding("extreme_bradycardia", "critical", 28),
                   Finding("profound_bradycardia", "critical", 28))
    dl = DecisionLayer()
    out = run_rate(dl, [s_brady] * 6)
    check("below 40 held 30 s is sent once, as warning (urgent)",
          sev(out) == [("sustained_bradycardia", "warning")])
    dl = DecisionLayer()
    out = run_rate(dl, [p_brady] * 6)
    check("30 or less held 30 s is sent once, as critical (emergent)",
          sev(out) == [("profound_bradycardia", "critical")])
    dl = DecisionLayer()
    out = run_rate(dl, [s_brady, s_brady, p_brady, p_brady, s_brady])
    check("35 then 28: one episode, urgent then one escalation to emergent",
          sev(out) == [("sustained_bradycardia", "warning"), ("profound_bradycardia", "critical")])
    s_tachy = rate(Finding("sustained_tachycardia", "critical", 190))
    dl = DecisionLayer()
    out = run_rate(dl, [s_tachy] * 6)
    check("sustained tachycardia (180 or more for 30 s) is sent once, as warning (urgent)",
          sev(out) == [("sustained_tachycardia", "warning")])

    pause = rate(Finding("pause", "warning", 4.0))
    asy = rate(Finding("asystole", "critical", 7.0))
    dl = DecisionLayer()
    out = run_rate(dl, [pause, asy, pause], lead_off=False)
    check("pause then asystole is one episode: urgent, then one escalation to emergent",
          sev(out) == [("pause", "warning"), ("asystole", "critical")])
    dl = DecisionLayer()
    out = run_rate(dl, [asy, pause, asy], lead_off=False)
    check("starting emergent, a milder window does not re-alert", sev(out) == [("asystole", "critical")])
    dl = DecisionLayer()
    out = run_rate(dl, [s_brady] * 3 + [rate()] * 6 + [s_brady])
    check("a new episode after 6 quiet windows alerts again",
          kinds(out) == ["sustained_bradycardia", "sustained_bradycardia"])

    print("\nRate rules: who judges a finding\n")
    dl = DecisionLayer()
    out = run_rate(dl, [asy] * 3, usable=False, lead_off=False)
    check("asystole in gate-rejected windows, leads ON: sent (the gate is not the judge)",
          kinds(out) == ["asystole"])
    dl = DecisionLayer()
    out = run_rate(dl, [asy] * 3, usable=False, lead_off=None)
    check("same, lead status unknown: falls back to the gate, not sent", out == [])
    dl = DecisionLayer()
    out = run_rate(dl, [asy] * 3, usable=True, lead_off=None)
    check("lead status unknown, gate accepts: sent", kinds(out) == ["asystole"])
    dl = DecisionLayer()
    out = run_rate(dl, [asy] * 3, usable=True, lead_off=True)
    check("leads OFF: nothing cardiac", out == [])
    check("... counted as lead-off windows", dl.report()["lead_off_windows"] == 3)
    dl = DecisionLayer()
    out = run_rate(dl, [asy] * 3, usable=True, lead_off=False, complete=False)
    check("missing samples: nothing cardiac", out == [])
    check("... counted as no-data windows", dl.report()["no_data_windows"] == 3)
    dl = DecisionLayer()
    out = run_rate(dl, [s_tachy] * 3, usable=False, lead_off=False)
    check("a rate finding in gate-rejected windows is not sent, leads on or not", out == [])

    print("\nPriority over rate findings\n")
    dl = DecisionLayer()
    out = []
    for i in range(8):
        out += dl.on_shockable(i * 2.5, 0.9, organised())
        out += dl.on_rate(i * 2.5, s_tachy if i >= 4 else rate())
    check("an urgent rate alert during an active VF/VT episode is held back",
          kinds(out) == ["VF/VT"])
    dl = DecisionLayer()
    out = []
    for i in range(8):
        out += dl.on_shockable(i * 2.5, 0.9, organised())
        out += dl.on_rate(i * 2.5, asy if i >= 4 else rate(), lead_off=False)
    check("an emergent rate alert during VF/VT still goes out",
          kinds(out) == ["VF/VT", "asystole"])

    print("\nBeats: reading and de-duplication\n")

    def stream(pattern, t0=0.0):
        """pattern: [(cls, bpm, count)] -> [(t, cls)] in time order."""
        out, t = [], t0
        for cls, bpm, n in pattern:
            for _ in range(n):
                out.append((t, cls))
                t += 60.0 / bpm
        return out

    def feed(dl, beats, win=20.0, stride=10.0, usable=lambda te: True, shift=0.004,
             until=None):
        """Overlapping beat windows, the same beat a few ms apart in each.

        until: stop at this time, so later calls (e.g. a shock alert) come in
        time order, as they do in the app.
        """
        alerts, end = [], beats[-1][0] + stride
        te, k = beats[0][0] + stride, 0
        while te <= (end + win if until is None else until):
            inside = [(bt + (shift if k % 2 else 0.0), c) for bt, c in beats if te - win < bt <= te]
            alerts += dl.on_beats(te, inside, usable=usable(te))
            te += stride
            k += 1
        return alerts

    mask = np.zeros(500, int)
    mask[100:120] = C.BEAT_CLASSES.index("N")
    mask[300:330] = C.BEAT_CLASSES.index("PVC")
    got = beats_from_mask(mask, t_start=10.0)
    check("mask -> beats: centre time and class, background skipped",
          got == [(10.0 + 110 / 250, "N"), (10.0 + 315 / 250, "PVC")], str(got))

    b = stream([("N", 75, 100)])
    dl = DecisionLayer()
    feed(dl, b)
    check("overlapping windows: every beat counted once", dl.beat_counts["N"] == 100,
          str(dl.beat_counts))

    print("\nNSVT (report only)\n")
    dl = DecisionLayer()
    out = feed(dl, stream([("N", 75, 30), ("PVC", 150, 4), ("N", 75, 30)]))
    check("4 PVCs at 150 bpm: one NSVT in the report, no alert",
          dl.report()["nsvt"] == 1 and out == [], str(dl.nsvt))
    dl = DecisionLayer()
    feed(dl, stream([("N", 75, 30), ("PVC", 150, 2), ("N", 75, 30)]))
    check("a couplet (2 PVCs) is not NSVT", dl.report()["nsvt"] == 0)
    dl = DecisionLayer()
    feed(dl, stream([("N", 75, 30), ("PVC", 90, 5), ("N", 75, 30)]))
    check("5 PVCs at 90 bpm is not NSVT (rate must be above 100)", dl.report()["nsvt"] == 0)

    print("\nSustained VT -> WCT alert\n")
    dl = DecisionLayer()
    out = feed(dl, stream([("N", 75, 30), ("PVC", 150, 100), ("N", 75, 30)]))
    sev = [(a.kind, a.severity) for a in out]
    check("40 s of PVCs at 150 bpm: one WCT alert, emergent (critical)",
          sev == [("WCT", "critical")], str(sev))
    check("... recorded as a run of 30 s or more, not NSVT",
          len(dl.long_runs) == 1 and dl.report()["nsvt"] == 0)
    run = []
    for i in range(100):
        run.append(("N" if i % 7 == 6 else "PVC", 150, 1))
    dl = DecisionLayer()
    out = feed(dl, stream([("N", 75, 30)] + run + [("N", 75, 30)]))
    check("1 beat in 7 missed by the model (86% PVC): still one WCT alert",
          kinds(out) == ["WCT"], str(kinds(out)))
    check("... while the strict consecutive rule only saw short pieces",
          len(dl.long_runs) == 0 and dl.report()["nsvt"] > 1, f"nsvt {dl.report()['nsvt']}")
    run = [("N" if i % 3 == 2 else "PVC", 150, 1) for i in range(100)]
    dl = DecisionLayer()
    out = feed(dl, stream([("N", 75, 30)] + run + [("N", 75, 30)]))
    check("67% PVC: no WCT alert", "WCT" not in kinds(out))
    dl = DecisionLayer()
    out = feed(dl, stream([("N", 75, 30), ("PVC", 90, 60), ("N", 75, 30)]))
    check("PVCs held 40 s at 90 bpm: no WCT alert (rate must be above 100)", "WCT" not in kinds(out))
    b = stream([("N", 75, 30), ("PVC", 150, 100), ("N", 75, 30)])
    dl = DecisionLayer()
    out = feed(dl, b, usable=lambda te: not (40 <= te <= 50))
    check("a rejected window inside the run: never 30 s of usable beats, no WCT alert",
          "WCT" not in kinds(out), str(kinds(out)))

    dl = DecisionLayer()
    for i in range(6):
        dl.on_shockable(i * 2.5, 0.9, organised())
    out = feed(dl, stream([("PVC", 150, 100)], t0=20.0))
    check("ShockableNet VF/VT episode open: no second (WCT) alert for the same event",
          "WCT" not in kinds(out), str(kinds(out)))

    print("\nPVC burden, PACs, bigeminy, trigeminy (report only)\n")
    pattern = [("PVC" if i % 8 == 7 else "N", 75, 1) for i in range(75 * 70)]
    dl = DecisionLayer()
    out = feed(dl, stream(pattern))
    pk = dl.report()["pvc_burden"]["peak_hour"]
    check("70 min with 1 PVC in 8 (12.5%): peak hourly burden in the warning tier, no alert",
          pk is not None and pk["tier"] == "warning" and out == [], str(pk))
    check("... daily burden reported with its tier",
          list(dl.report()["pvc_burden"]["daily"].values())[0]["tier"] == "warning")
    dl = DecisionLayer()
    feed(dl, stream([("PVC" if i % 8 == 7 else "N", 75, 1) for i in range(75 * 10)]))
    check("10 minutes only: no hourly burden yet", dl.report()["pvc_burden"]["peak_hour"] is None)

    def pat(units, unit):
        return stream([("N", 75, 20)] + [(c, 75, 1) for _ in range(units) for c in unit]
                      + [("N", 75, 20)])
    dl = DecisionLayer()
    feed(dl, pat(3, ["N", "PVC"]))
    check("N PVC x3: one bigeminy episode", dl.report()["bigeminy_episodes"] == 1)
    dl = DecisionLayer()
    feed(dl, pat(2, ["N", "PVC"]))
    check("N PVC x2: not yet bigeminy", dl.report()["bigeminy_episodes"] == 0)
    dl = DecisionLayer()
    feed(dl, pat(3, ["N", "N", "PVC"]))
    check("N N PVC x3: one trigeminy episode, no bigeminy",
          dl.report()["trigeminy_episodes"] == 1 and dl.report()["bigeminy_episodes"] == 0)
    dl = DecisionLayer()
    feed(dl, stream([("N", 75, 20), ("PVC", 75, 1), ("N", 75, 1), ("PVC", 75, 1),
                     ("PAC", 75, 1), ("N", 75, 1), ("PVC", 75, 1), ("N", 75, 20)]))
    check("a PAC breaks the alternation", dl.report()["bigeminy_episodes"] == 0)
    dl = DecisionLayer()
    feed(dl, stream([("N", 75, 20), ("PAC", 75, 3), ("N", 75, 20), ("PAC", 75, 2), ("N", 75, 20)]))
    check("PACs are counted for the report", dl.report()["pac_count"] == 5)

    print("\nECG saving around emergency alerts\n")
    dl = DecisionLayer()
    for i in range(6):
        dl.on_shockable(100 + i * 2.5, 0.9, organised())
    req = dl.take_recording_requests()
    check("VF/VT alert asks for 30 s before to 30 s after",
          len(req) == 1 and req[0].reason == "VF/VT"
          and req[0].start == req[0].t - 30 and req[0].end == req[0].t + 30, str(req))
    check("... handed over once", dl.take_recording_requests() == [])
    dl = DecisionLayer()
    dl.on_rate(50.0, rate(Finding("asystole", "critical", 7.0)), lead_off=False)
    check("asystole alert asks for the ECG", [r.reason for r in dl.take_recording_requests()] == ["asystole"])
    dl = DecisionLayer()
    dl.on_rate(50.0, rate(Finding("pause", "warning", 4.0)), lead_off=False)
    check("a pause (urgent, not emergency) does not", dl.take_recording_requests() == [])
    dl = DecisionLayer()
    feed(dl, stream([("N", 75, 30), ("PVC", 150, 100)]))
    check("WCT alert asks for the ECG", [r.reason for r in dl.take_recording_requests()] == ["WCT"])

    print("\nNaming VF or VT (off by default: shadow mode)\n")
    check("naming is off in config", C.VFVT_NAMING_ENABLED is False)
    check("the zone is the strictest one tested: VF at 0.1 or less, VT at 0.9 or more",
          tuple(C.VFVT_NAME_ZONE) == (0.1, 0.9))

    def shock(dl, t0, p_vt=None, p=None):
        """ShockableNet windows every 2.5 s: as many as p, else as p_vt when it
        is a list (one value per window), else 6. P(shockable) 0.9 unless p."""
        per_window = isinstance(p_vt, (list, tuple))
        out = []
        for i in range(len(p) if p is not None else len(p_vt) if per_window else 6):
            pv = p_vt[i] if per_window else p_vt
            out += dl.on_shockable(t0 + i * 2.5, 0.9 if p is None else p[i], organised(), p_vt=pv)
        return out

    def named(out):
        return [(a.kind, a.evidence.get("shadow_name")) for a in out]

    dl = DecisionLayer()
    out = shock(dl, 0.0, p_vt=0.95)
    check("P(VT) 0.95 in every confirming window: alert still 'VF/VT', name 'VT' kept in shadow",
          named(out) == [("VF/VT", "VT")] and dl.take_recording_requests()[0].shadow_name == "VT",
          str(named(out)))
    check("... with the 4 windows' P(VT) as evidence, read at the alert",
          out and out[0].evidence["p_vt"] == [0.95] * 4, str(out[0].evidence.get("p_vt") if out else None))
    dl = DecisionLayer()
    check("P(VT) 0.05 in every window: 'VF' in shadow",
          named(shock(dl, 0.0, p_vt=0.05)) == [("VF/VT", "VF")])
    dl = DecisionLayer()
    check("exactly 0.9 is named VT and exactly 0.1 VF (the zone's edges belong to the names)",
          named(shock(dl, 0.0, p_vt=0.9)) == [("VF/VT", "VT")]
          and named(shock(DecisionLayer(), 0.0, p_vt=0.1)) == [("VF/VT", "VF")])
    for title, pvt in (("one confirming window inside the zone (0.5)", [0.95, 0.95, 0.95, 0.5]),
                       ("windows that disagree (VT, VT, VF, VT)", [0.95, 0.95, 0.05, 0.95]),
                       ("a confirming window without P(VT) (the namer did not run)",
                        [0.95, 0.95, None, 0.95]),
                       ("a P(VT) that is not a probability (NaN, 1.5)", [0.95, float("nan"), 1.5, 0.95]),
                       ("no P(VT) at all", None)):
        dl = DecisionLayer()
        out = shock(dl, 0.0, p_vt=pvt)
        check(f"{title}: no name, 'VF/VT'", named(out) == [("VF/VT", "VF/VT")], str(named(out)))
    dl = DecisionLayer()
    out = shock(dl, 0.0, p_vt=[0.95, 0.05, 0.95, 0.95, 0.95], p=[0.9, 0.1, 0.9, 0.9, 0.9])
    check("a window under ShockableNet's threshold is not read: its P(VT) 0.05 changes nothing",
          named(out) == [("VF/VT", "VT")] and out[0].evidence["p_vt"] == [0.95] * 4, str(named(out)))
    dl = DecisionLayer()
    first = shock(dl, 0.0, p_vt=0.95)
    second = shock(dl, 15.0, p_vt=0.05, p=[0.1] * 12 + [0.9] * 4)
    check("a new episode is named from its own windows only",
          named(first) == [("VF/VT", "VT")] and named(second) == [("VF/VT", "VF")],
          str(named(first) + named(second)))

    vt = stream([("N", 75, 10), ("PVC", 180, 60)])       # PVCs from 8 s to 27.7 s
    dl = DecisionLayer()
    feed(dl, vt, until=30.0)
    out = shock(dl, 22.5)                                # alert at 30 s
    check("the beat rule rides along as evidence: PVCs in a row -> beats_guess 'VT'",
          out and out[0].evidence["beats_guess"] == "VT", str(out[0].evidence if out else None))
    check("... and never names: without P(VT) the shadow name stays 'VF/VT'",
          named(out) == [("VF/VT", "VF/VT")])
    dl = DecisionLayer()
    for te in (10.0, 20.0, 30.0):
        dl.on_beats(te, [], usable=False)
    out = shock(dl, 17.5)
    check("beat model ran and saw no beats: beats_guess 'VF'",
          out and out[0].evidence["beats_guess"] == "VF", str(out[0].evidence if out else None))
    dl = DecisionLayer()
    out = shock(dl, 100.0)
    check("no beat-model output at all: beats_guess 'VF/VT'",
          out and out[0].evidence["beats_guess"] == "VF/VT")

    dl = DecisionLayer(DecisionConfig(vfvt_naming=True))
    out = shock(dl, 0.0, p_vt=0.95)
    check("with naming on, all confirming windows at 0.95 are alerted as 'VT', with its own detail",
          kinds(out) == ["VT"] and "tachycardia" in out[0].detail
          and dl.take_recording_requests()[0].reason == "VT", str(kinds(out)))
    dl = DecisionLayer(DecisionConfig(vfvt_naming=True))
    check("with naming on, windows at 0.05 are alerted as 'VF'",
          kinds(shock(dl, 0.0, p_vt=0.05)) == ["VF"])
    dl = DecisionLayer(DecisionConfig(vfvt_naming=True))
    feed(dl, vt, until=30.0)
    out = shock(dl, 22.5, p_vt=[0.95, 0.95, 0.5, 0.95, 0.95, 0.95])
    check("with naming on, the beat rule saying VT and one window in the zone: still 'VF/VT'",
          kinds(out) == ["VF/VT"] and out[0].evidence["beats_guess"] == "VT", str(kinds(out)))

    print("\nFast narrow rhythm (FastNarrowTracker events)\n")

    def sevs(alerts):
        return [(a.kind, a.severity) for a in alerts]

    class Ev:                                   # what the tracker sends: kind, t, info
        def __init__(self, kind, t, **info):
            self.kind, self.t, self.info = kind, t, info

    nums = {"bpm": 172.0, "onset_drop": 0.2, "rate_before": 80.0, "regular_ms": 8.0,
            "lorenz": float("nan"), "share": 1.0}
    dl = DecisionLayer()
    out = dl.on_fast_narrow([Ev("template", 10.0), Ev("alert", 167.5, **nums), Ev("report", 167.5, **nums)])
    check("an alert event: one 'fast_narrow' alert, a warning", sevs(out) == [("fast_narrow", "warning")], str(sevs(out)))
    check("... its evidence carries the numbers, NaN as None",
          out and out[0].evidence["bpm"] == 172.0 and out[0].evidence["lorenz"] is None, str(out[0].evidence if out else None))
    r = dl.report()["fast_narrow"]
    check("a report event is an entry, never an alert; a template event is not this layer's",
          len(r["alerts"]) == 1 and [t for t, _ in r["entries"]] == [167.5] and r["held"] == 0, str(r))
    req = dl.take_recording_requests()
    check("the alert asks for its ECG: 30 s before to 30 s after",
          [(r.reason, r.start, r.end) for r in req] == [("fast_narrow", 137.5, 197.5)]
          and out[0].evidence.get("save_ecg") == {"start": 137.5, "end": 197.5}, str(req))
    dl = DecisionLayer()
    out = dl.on_fast_narrow([Ev("report", 300.0, **nums)])
    check("a late report event (the run had to end first) is entered with its own time",
          out == [] and dl.report()["fast_narrow"]["entries"][0][0] == 300.0)
    check("... and asks for no ECG (report only)", dl.take_recording_requests() == [])
    dl = DecisionLayer()
    run_shock(dl, [0.9], chaotic())
    out = dl.on_fast_narrow([Ev("alert", 5.0, **nums), Ev("report", 5.0, **nums)])
    check("ShockableNet saw danger in the last 6 windows: alert and entry held (never SVT for a possible VT)",
          out == [] and dl.report()["fast_narrow"] == {"alerts": [], "wct_wide_baseline": [],
                                                       "entries": [], "held": 2})
    check("... a held alert asks for no fast_narrow ECG",
          all(r.reason != "fast_narrow" for r in dl.take_recording_requests()))
    dl = DecisionLayer()
    out = dl.on_fast_narrow([Ev("alert", 5.0, **nums)], usable=False)
    out += dl.on_fast_narrow([Ev("alert", 50.0, **nums)], lead_off=True)
    check("a window the gate rejects, or leads off: held", out == [] and dl.report()["fast_narrow"]["held"] == 2)
    check("... and asks for no ECG", dl.take_recording_requests() == [])
    out = dl.on_fast_narrow([Ev("alert", 100.0, **nums)], usable=True, lead_off=None)
    check("leads unknown, gate accepts: sent", kinds(out) == ["fast_narrow"])
    dl = DecisionLayer()
    told = run_rate(dl, [s_tachy] * 6)
    out = dl.on_fast_narrow([Ev("alert", 20.0, **nums)])
    r = dl.report()["fast_narrow"]
    check("a sustained-tachycardia notification is open: no second page, the alert goes to the report",
          kinds(told) == ["sustained_tachycardia"] and out == [] and len(r["entries"]) == 1 and not r["alerts"])
    req = dl.take_recording_requests()
    check("... its ECG is still kept (same episode)",
          [(r.reason, r.t, r.start, r.end) for r in req] == [("fast_narrow", 20.0, -10.0, 50.0)], str(req))
    run_rate(dl, [rate()] * 6, t0=20.0)
    out = dl.on_fast_narrow([Ev("alert", 60.0, **nums)])
    check("once that episode is over, the alert is sent again", kinds(out) == ["fast_narrow"])
    dl = DecisionLayer()
    out = []
    for t in (100.0, 400.0, 3600.0, 7200.0, 30000.0):
        out += dl.on_fast_narrow([Ev("alert", t, **nums)])
    req = dl.take_recording_requests()
    check("every episode is alerted, no daily limit, each with its ECG",
          kinds(out) == ["fast_narrow"] * 5 and [r.t for r in req] == [100.0, 400.0, 3600.0, 7200.0, 30000.0])

    print("\nVentricular rhythm by template (comparator) -> WCT alert\n")

    def tstream(pattern, t0=0.0):
        """pattern: [(kind, bpm, count)], kind "alike", "unlike" or "noise"
        (unlike but of impossible size) -> [(t, unlike, plausible)]."""
        out, t = [], t0
        for kind, bpm, n in pattern:
            for _ in range(n):
                out.append((t, kind != "alike", kind != "noise"))
                t += 60.0 / bpm
        return out

    def tfeed(dl, beats, win=20.0, stride=10.0, usable=lambda te: True, shift=0.004,
              t_from=None, until=None):
        """Overlapping comparator windows, as feed() does for the beat model."""
        alerts, end = [], beats[-1][0] + stride
        te = beats[0][0] + stride if t_from is None else t_from
        k = 0
        while te <= (end + win if until is None else until):
            inside = [(bt + (shift if k % 2 else 0.0), u, pl) for bt, u, pl in beats
                      if te - win < bt <= te]
            alerts += dl.on_template_beats(te, inside, usable=usable(te))
            te += stride
            k += 1
        return alerts

    def mixed(k, n, a, b):
        """n beats at 130 bpm: kind b for k beats in every 10, else kind a."""
        return [((b if i % 10 < k else a), 130, 1) for i in range(n)]

    slow_vt = [("alike", 75, 30), ("unlike", 130, 100), ("alike", 75, 30)]
    dl = DecisionLayer()
    out = tfeed(dl, tstream(slow_vt))
    check("slow VT, 46 s of unlike beats at 130 bpm: one WCT alert, critical, from the comparator",
          sevs(out) == [("WCT", "critical")] and out[0].source == "template", str(sevs(out)))
    check("... its evidence: share unlike and rate",
          out and out[0].evidence["unlike_share"] >= 0.8 and out[0].evidence["bpm"] > 100,
          str(out[0].evidence if out else None))
    req = dl.take_recording_requests()
    check("... its ECG is kept", [r.reason for r in req] == ["WCT"], str(req))
    dl = DecisionLayer()
    out = tfeed(dl, tstream([("alike", 75, 30), ("unlike", 200, 150), ("alike", 75, 30)]))
    check("unlike beats at 200 bpm: WCT alert too (over 100, no upper limit)", kinds(out) == ["WCT"])
    dl = DecisionLayer()
    out = tfeed(dl, tstream([("alike", 75, 30), ("unlike", 95, 80), ("alike", 75, 30)]))
    check("unlike beats held 50 s at 95 bpm: no alert (rate must be above 100)", out == [], str(kinds(out)))
    dl = DecisionLayer()
    out = tfeed(dl, tstream([("alike", 75, 30)] + mixed(3, 100, "unlike", "alike") + [("alike", 75, 30)]))
    check("70% unlike: no alert", out == [], str(kinds(out)))
    dl = DecisionLayer()
    out = tfeed(dl, tstream([("alike", 75, 30)] + mixed(1, 100, "unlike", "alike") + [("alike", 75, 30)]))
    check("90% unlike: one WCT alert", kinds(out) == ["WCT"], str(kinds(out)))
    dl = DecisionLayer()
    out = tfeed(dl, tstream([("alike", 75, 30), ("noise", 130, 100), ("alike", 75, 30)]))
    check("unlike 'beats' of impossible size (noise the gate passed): no alert", out == [], str(kinds(out)))
    dl = DecisionLayer()
    out = tfeed(dl, tstream([("alike", 75, 30)] + mixed(3, 100, "unlike", "noise") + [("alike", 75, 30)]))
    check("30% of beats of impossible size: those 30 s are not judged, no alert", out == [], str(kinds(out)))
    dl = DecisionLayer()
    out = tfeed(dl, tstream(slow_vt), usable=lambda te: not (50 <= te <= 60))
    check("rejected windows inside the run: never 30 s of usable beats, no alert", out == [], str(kinds(out)))
    dl = DecisionLayer()
    out = tfeed(dl, tstream([("alike", 75, 30), ("unlike", 130, 400), ("alike", 75, 30)]))
    check("3 minutes of slow VT: still one alert (one per event)", kinds(out) == ["WCT"], str(kinds(out)))
    dl = DecisionLayer()
    out = tfeed(dl, tstream(slow_vt + [("alike", 75, 30)] + slow_vt[1:]))
    check("a second run after more than 30 s without the rule: a second alert",
          kinds(out) == ["WCT", "WCT"], str(kinds(out)))

    dl = DecisionLayer()
    tb = tstream([("alike", 75, 30), ("unlike", 150, 100), ("alike", 75, 30)])
    bb = stream([("N", 75, 30), ("PVC", 150, 100), ("N", 75, 30)])
    out, te = [], 10.0
    while te <= tb[-1][0] + 30:
        out += dl.on_beats(te, [(bt, c) for bt, c in bb if te - 20 < bt <= te])
        out += dl.on_template_beats(te, [b for b in tb if te - 20 < b[0] <= te])
        te += 10.0
    check("beat model and comparator both see the same VT: one WCT alert", kinds(out) == ["WCT"], str(kinds(out)))
    dl = DecisionLayer()
    for i in range(6):
        dl.on_shockable(i * 2.5, 0.9, organised())
    out = tfeed(dl, tstream([("unlike", 150, 100)], t0=20.0))
    check("ShockableNet VF/VT episode open: no WCT alert for the same event", out == [], str(kinds(out)))

    print("\nPriority while a WCT episode is open\n")
    long_vt = tstream([("alike", 75, 30), ("unlike", 130, 150), ("alike", 75, 100)])
    dl = DecisionLayer()
    tfeed(dl, long_vt, until=80.0)
    out = dl.on_fast_narrow([Ev("alert", 80.0, **nums)])
    check("the SVT (fast narrow) alert is held: never SVT for a possible VT",
          out == [] and dl.report()["fast_narrow"]["held"] == 1)
    out = []
    for i in range(6):
        out += dl.on_rhythm(80.0 + i * 2.5, (0.05, 0.9, 0.05))
    check("the AF alert is held (same event)", out == [], str(kinds(out)))
    out = run_rate(dl, [s_tachy] * 6, t0=80.0)
    check("the tachycardia warning is held", out == [], str(kinds(out)))
    out = run_rate(dl, [rate(Finding("asystole", "critical", 7.0))], t0=95.0)
    check("a critical rate alert (asystole) is still sent", sevs(out) == [("asystole", "critical")], str(sevs(out)))
    out = run_shock(dl, [0.9] * 4, chaotic(), t0=97.5)
    check("a VF/VT alert is still sent (VT turning into VF)", kinds(out) == ["VF/VT"], str(kinds(out)))
    dl = DecisionLayer()
    tfeed(dl, long_vt)
    out = dl.on_fast_narrow([Ev("alert", long_vt[-1][0] + 10, **nums)])
    check("once the WCT episode is over, the SVT alert is sent again", kinds(out) == ["fast_narrow"], str(kinds(out)))

    print("\nWide baseline (set once per patch)\n")
    dl = DecisionLayer()
    dl.set_baseline(wide=True, p_wide=0.93)
    out = dl.on_fast_narrow([Ev("alert", 100.0, **nums), Ev("report", 100.0, **nums)])
    check("wide baseline: the fast narrow alert is sent as WCT, critical (possible VT)",
          sevs(out) == [("WCT", "critical")] and out[0].source == "fast_narrow+baseline", str(sevs(out)))
    check("... its evidence says why", out and out[0].evidence["baseline"] == "wide"
          and out[0].evidence["p_wide"] == 0.93 and out[0].evidence["bpm"] == 172.0)
    req = dl.take_recording_requests()
    check("... its ECG is kept, as for any WCT", [r.reason for r in req] == ["WCT"], str(req))
    r = dl.report()
    check("... the report event is still an entry; the doctor's report shows the baseline",
          len(r["fast_narrow"]["entries"]) == 1 and len(r["fast_narrow"]["wct_wide_baseline"]) == 1
          and r["baseline_wide"] is True, str(r["fast_narrow"]))
    out = dl.on_fast_narrow([Ev("alert", 110.0, **nums)])
    check("... a second tracker alert while that WCT is open: entered, no second page", out == [])
    for wide in (False, None):
        dl = DecisionLayer()
        if wide is not None:
            dl.set_baseline(wide=wide, p_wide=0.1)
        out = dl.on_fast_narrow([Ev("alert", 100.0, **nums)])
        check(f"baseline {'narrow' if wide is False else 'not known'}: the usual fast narrow warning",
              sevs(out) == [("fast_narrow", "warning")], str(sevs(out)))
    dl = DecisionLayer()
    dl.set_baseline(wide=True)
    told = run_rate(dl, [s_tachy] * 6)
    out = dl.on_fast_narrow([Ev("alert", 20.0, **nums)])
    check("wide baseline after a tachycardia warning: escalated to WCT, critical",
          kinds(told) == ["sustained_tachycardia"] and sevs(out) == [("WCT", "critical")], str(sevs(out)))
    dl = DecisionLayer()
    dl.set_baseline(wide=True)
    vt = tstream([("alike", 75, 30), ("unlike", 130, 100), ("alike", 75, 30)])
    out = tfeed(dl, vt, until=50.0)
    out += dl.on_fast_narrow([Ev("alert", 50.0, **nums)])
    out += tfeed(dl, vt, t_from=60.0)
    check("wide-baseline WCT, then the comparator rule in the same event: one WCT alert",
          kinds(out) == ["WCT"], str(kinds(out)))

    print("\nSmall signal at patch-on (on_patch_template)\n")
    dl = DecisionLayer()
    a1 = dl.on_patch_template(30.0, 0.3)
    check("a small template (0.3 mV) asks the patient to move the patch",
          kinds(a1) == ["small_signal"] and a1[0].severity == "info"
          and a1[0].evidence["audience"] == "patient" and a1[0].evidence["qrs_mv"] == 0.3)
    a2 = dl.on_patch_template(400.0, 0.35)
    check("still small after the move: the caregiver is told",
          kinds(a2) == ["small_signal_persistent"] and a2[0].evidence["audience"] == "caregiver")
    check("... once", dl.on_patch_template(800.0, 0.32) == [])
    check("the doctor's report holds the size", dl.report()["patch_qrs_mv"] == 0.32
          and dl.report()["small_signal"] is True)
    check("no rate alert is turned off", kinds(dl.on_rate(900.0, rate(Finding("asystole", "critical", 7.0)),
                                                         lead_off=False)) == ["asystole"])
    dl = DecisionLayer()
    check(f"{C.SMALL_QRS_MV} mV or more (Philips; EC13 0.5-5 mV): nothing",
          dl.on_patch_template(30.0, C.SMALL_QRS_MV) == [] and dl.on_patch_template(40.0, 1.2) == []
          and dl.report()["small_signal"] is False)
    check("no template yet (None, NaN): nothing", dl.on_patch_template(10.0, None) == []
          and dl.on_patch_template(20.0, float("nan")) == [] and dl.report()["patch_qrs_mv"] == 1.2)
    dl = DecisionLayer()
    dl.on_patch_template(30.0, 0.3)
    dl.on_patch_template(400.0, 0.9)
    check("moved and now normal: a later small template starts again with the patient",
          kinds(dl.on_patch_template(5000.0, 0.2)) == ["small_signal"])

    print("\nCouplets and triplets (report only)\n")
    for n, bpm, want in ((2, 75, (1, 0, 0)), (3, 75, (0, 1, 0)), (3, 150, (0, 1, 1)), (4, 150, (0, 0, 1))):
        dl = DecisionLayer()
        out = feed(dl, stream([("N", 75, 30), ("PVC", bpm, n), ("N", 75, 30)]))
        r = dl.report()
        got = (r["couplets"], r["triplets"], r["nsvt"])
        check(f"{n} PVCs in a row at {bpm} bpm: couplets, triplets, NSVT = {want}, no alert",
              got == want and out == [], str(got))

    print("\nOwn-beat check before a VF/VT alert (off in the app: bar S failed)\n")
    check("the check is off by default", DecisionLayer().cfg.own_beat_check is False and not C.OWN_BEAT_CHECK)
    ON = DecisionConfig(own_beat_check=True)

    def own_run(dl, until, p_of, beats_of, t0=2.5, step=2.5, win=5.0, **kw):
        """ShockableNet windows every 2.5 s; each carries the beats inside it."""
        out, te = [], t0 + win - 2.5
        while te <= until + 1e-9:
            out += dl.on_shockable(te, p_of(te), chaotic(), lead_off=False,
                                   beats=[b for b in beats_of if te - win < b[0] <= te], **kw)
            te += step
        return out

    def own(bpm, t0, t1, unlike=False, plaus=True):
        n = int((t1 - t0) * bpm / 60.0)
        return [(t0 + i * 60.0 / bpm, unlike, plaus) for i in range(n + 1) if t0 + i * 60.0 / bpm <= t1]

    always = lambda te: 0.9 if te >= 30 else 0.1               # noqa: E731
    dl = DecisionLayer(ON)
    out = own_run(dl, 120.0, always, own(75, 0, 130))
    held = dl.report()["vfvt_held"]
    check("tremor: ShockableNet positive for 90 s, own beats at 75 bpm all the while: no alert",
          kinds(out) == [], str(kinds(out)))
    check("... the episode is held once, with its evidence", len(held) == 1 and held[0][1]["own_beats"] >= 20
          and held[0][1]["own_bpm"] < 150 and held[0][1]["own_max_gap"] <= 3.0, str(held))
    req = dl.take_recording_requests()
    check("... and its ECG is kept for the doctor", [r.reason for r in req] == ["VF/VT held: own beats"], str(req))
    dl = DecisionLayer(ON)
    out = own_run(dl, 60.0, always, own(75, 0, 60, unlike=True))
    check("beats unlike the template (VT): alert as before", kinds(out) == ["VF/VT"])
    dl = DecisionLayer(ON)
    out = own_run(dl, 60.0, always, [])
    check("no beats found (VF): alert as before", kinds(out) == ["VF/VT"])
    dl = DecisionLayer(ON)
    out = []
    for i in range(1, 25):
        out += dl.on_shockable(i * 2.5 + 2.5, 0.9, chaotic(), lead_off=False)
    check("no beats sent (no template): alert as before", kinds(out) == ["VF/VT"])
    dl = DecisionLayer(ON)
    out = own_run(dl, 60.0, lambda te: 0.9, own(75, 0, 60))
    check("positive from the first window, so beats not yet seen over 17.5 s: no hold, alert",
          kinds(out) == ["VF/VT"])
    dl = DecisionLayer(ON)
    beats = own(75, 0, 60)
    out, te = [], 5.0
    while te <= 60:
        b = None if 37 < te < 41 else [x for x in beats if te - 5 < x[0] <= te]
        out += dl.on_shockable(te, always(te), chaotic(), lead_off=False, beats=b)
        te += 2.5
    check("a window sent without beats inside the span: no hold, alert", kinds(out) == ["VF/VT"])
    dl = DecisionLayer(ON)
    out = own_run(dl, 60.0, always, own(160, 0, 60))
    check("own-shape beats at 160 bpm (150 or more: possibly shockable VT): alert", kinds(out) == ["VF/VT"])
    dl = DecisionLayer(ON)
    out = own_run(dl, 60.0, always, own(75, 0, 32) + own(75, 36.5, 60))
    check("a gap of over 3 s in the own beats inside the span: no hold, alert", kinds(out) == ["VF/VT"],
          str(kinds(out)))
    dl = DecisionLayer(ON)
    out = own_run(dl, 60.0, always, own(75, 0, 60, plaus=False))
    check("own-shape beats of impossible size: no hold, alert", kinds(out) == ["VF/VT"])
    dl = DecisionLayer(ON)
    out = own_run(dl, 60.0, always, sorted(own(75, 0, 60) + [(33.1, False, True)]))
    check("to START a hold: one own interval of 0.3 s in the span (200 bpm for one beat), the mean still 80: "
          "no hold, alert", kinds(out) == ["VF/VT"], str(kinds(out)))
    check("the two-stage hold is off by default (bar S2 failed)", not C.OWN_BEAT_KEEP_MEDIAN
          and DecisionLayer().cfg.own_beat_keep_median is False)
    K = DecisionConfig(own_beat_check=True, own_beat_keep_median=True)
    dl = DecisionLayer(K)
    out = own_run(dl, 120.0, always, sorted(own(75, 0, 130) + [(49.9, False, True), (80.3, False, True)]))
    check("to KEEP a hold: a false beat 0.3 s after a real one, twice, the median interval still 0.8 s: "
          "still held, no alert", kinds(out) == [] and len(dl.vfvt_held) == 1, str(kinds(out)))
    dl = DecisionLayer(DecisionConfig(own_beat_check=True, own_beat_keep_median=False))
    out = own_run(dl, 120.0, always, sorted(own(75, 0, 130) + [(49.9, False, True)]))
    check("... with one stage (every interval at every window), that false beat ends the hold: alert",
          kinds(out) == ["VF/VT"], str(kinds(out)))
    dl = DecisionLayer(K)
    out = own_run(dl, 120.0, always, own(75, 0, 60) + own(180, 60.3, 130))
    t_alert = out[0].t if out else None
    check("held, then the own beats turn fast (180 bpm) at 60 s: the hold ends, alert",
          kinds(out) == ["VF/VT"] and t_alert is not None and t_alert <= 72.5, f"alert at {t_alert}")
    mixed = own(75, 0, 60)
    t = 60.0
    while t < 130:                                     # 3 short (0.35 s) for every 2 long (0.8 s) intervals
        for d in (0.35, 0.35, 0.35, 0.8, 0.8):
            t += d
            mixed.append((t, False, True))
    dl = DecisionLayer(K)
    out = own_run(dl, 120.0, always, mixed)
    check("held, then 60% of the own intervals fast: the median is fast, the hold ends, alert",
          kinds(out) == ["VF/VT"], str(kinds(out)))
    dl = DecisionLayer(ON)
    out = own_run(dl, 60.0, always, sorted(own(75, 0, 60) + [(t + 0.4, True, True) for t, _, _ in own(75, 0, 60)]))
    check("as many other sharp peaks as own beats (half, not more): no hold, alert", kinds(out) == ["VF/VT"],
          str(kinds(out)))
    dl = DecisionLayer(ON)
    extra = [(t + 0.4, True, True) for i, (t, _, _) in enumerate(own(75, 0, 60)) if i % 3 == 0]
    out = own_run(dl, 60.0, always, sorted(own(75, 0, 60) + extra))
    held = dl.report()["vfvt_held"]
    check("one other peak for every three own beats (75% own): held, no alert", kinds(out) == [] and len(held) == 1,
          str(kinds(out)))
    check("... its evidence: own beats, all beats, their share and shortest interval",
          held and held[0][1]["all_beats"] > held[0][1]["own_beats"] >= 20 and 0.7 < held[0][1]["own_share"] < 0.8
          and abs(held[0][1]["own_min_rr"] - 0.8) < 1e-6, str(held[0][1] if held else None))
    dl = DecisionLayer(DecisionConfig(own_beat_check=False))
    out = own_run(dl, 60.0, always, own(75, 0, 60))
    check("check switched off: alert as before", kinds(out) == ["VF/VT"])

    dl = DecisionLayer(ON)
    out = own_run(dl, 200.0, always, own(75, 0, 100))
    t_alert = out[0].t if out else None
    check("tremor, then real VF from 100 s (own beats stop): alert once they have been gone over 3 s",
          kinds(out) == ["VF/VT"] and 103.0 < t_alert <= 107.5, f"alert at {t_alert}")
    vf_from = lambda te: 0.9 if te >= 60 else 0.1             # noqa: E731
    dl0, dl1 = DecisionLayer(DecisionConfig(own_beat_check=False)), DecisionLayer(ON)
    a0 = own_run(dl0, 120.0, vf_from, own(75, 0, 57.5))
    a1 = own_run(dl1, 120.0, vf_from, own(75, 0, 57.5))
    check("VF straight out of sinus rhythm: the check adds no delay",
          kinds(a1) == ["VF/VT"] and a0 and a1 and a1[0].t == a0[0].t, f"{a0[0].t if a0 else None} / "
          f"{a1[0].t if a1 else None}")

    dl = DecisionLayer(ON)
    own_run(dl, 60.0, always, own(75, 0, 70))
    out = []
    for i in range(6):
        out += dl.on_rhythm(62.5 + i * 2.5, (0.05, 0.9, 0.05))
    check("a held VF/VT episode does not hold the AF alert", kinds(out) == ["AF/AFL"], str(kinds(out)))
    out = run_rate(dl, [s_tachy] * 6, t0=62.5)
    check("... nor the tachycardia warning", kinds(out) == ["sustained_tachycardia"], str(kinds(out)))
    dl = DecisionLayer(ON)
    own_run(dl, 20.0, always, own(75, 0, 25))
    out = tfeed(dl, tstream([("unlike", 130, 100)], t0=20.0))
    check("... nor a WCT alert from the comparator", kinds(out) == ["WCT"], str(kinds(out)))

    replaces_tests()

    print("\n" + ("ALL CHECKS PASSED" if ok else "FAILURES ABOVE"))
    return 0 if ok else 1


def replaces_tests():
    """One event when an alert escalates (task 9, the team's decision of 26 December 2026; docs/alerts.md).

    When a rate family's open episode escalates and this episode already sent an alert, the new alert's evidence
    carries "replaces": {"t": the earlier alert's t, "kind": its kind}. An alert held back was not sent and is never
    named; a new episode starts with nothing sent. In _asystole_now (the pause check on), only when the absence
    episode is sure to be still open (the waiting pauses counted as no finding, as _asystole_told does).

    Expected, written 26 December 2026 before the first run:
      R1. pause at 120.0, asystole at 122.5, pause at 125.0 (leads on), one absence episode: alerts pause at 120.0
          and asystole at 122.5; the asystole has replaces {t: 120.0, kind: "pause"}; the pause has none.
      R2. sustained, sustained, profound, profound, sustained bradycardia at 0 to 10 s, one brady episode: alerts
          sustained_bradycardia at 0.0 and profound_bradycardia at 5.0, the second with replaces
          {t: 0.0, kind: "sustained_bradycardia"}, the first with none.
      R3. asystole, pause, asystole at 0 to 5 s: one alert, asystole at 0.0, with no replaces.
      R4. pause at 0.0, six windows with no finding (the episode ends), asystole at 17.5: alerts pause at 0.0 and
          asystole at 17.5, neither with replaces.
      R5. VF/VT confirmed at 7.5; a pause at 10.0 held back (VF/VT open), an asystole at 12.5: alerts VF/VT at 7.5
          and asystole at 12.5; the asystole has no replaces.
      R6. the app golden's synthetic/asystole: v2, its decision layer calls (exports/decision_golden_v2.json)
          replayed on a new layer; v1, app_reference.run on its packets' samples with the PyTorch models (as
          export/app_golden.py makes it). Both: a pause at 125.0 with no replaces, then an asystole at 127.5 with
          replaces {t: 125.0, kind: "pause"}.
      R7. the pause check on (beat_check_pause), so the asystole goes out from _asystole_now:
          a. a pause at 100.0 waits, is released uncovered at 101.0 and sent; an asystole at 102.5 is sent at once
             with replaces {t: 100.0, kind: "pause"}.
          b. the same pause sent, then six pause windows (102.5 to 115.0) still waiting, then an asystole at
             117.5: counted as no finding the six would end the episode, so it is not sure to be open: the
             asystole is sent at once with no replaces.
      R8. exports/decision_replaces_golden.json: its calls replayed on a new layer (its config) give back every
          alert of every call, evidence included, exactly.
    R7a and R7b were added to that file, each case with its own config (26 December 2026, after the first run).
    Expected, written before that run: R1 to R7 as above; R8 with 7 cases (R1 to R5, R7a, R7b), every alert back,
    and R7a and R7b with beat_check_pause true in their config.
    R9, added 27 December 2026 (the app's probe P1, decision_replaces_test.dart), not in the golden file, whose
    cases stay R1 to R5, R7a and R7b. A pause at 0.0; six windows with no finding, so the absence episode ends at
    15.0; VF/VT confirmed at 25.0; a pause at 27.5 held back (VF/VT open), which opens a new absence episode and sets
    its level; an asystole at 30.0, an escalation in that new episode. Expected, written before its first run:
    alerts pause at 0.0, VF/VT at 25.0 and asystole at 30.0, none with replaces: the pause at 0.0 belongs to an
    episode that ended, and the pause at 27.5 was not sent. Without the clearing of _rate_sent when an episode ends
    (decision_layer.py, "a new episode starts with nothing sent") the asystole would name the pause at 0.0.
    Result (27 December 2026): as expected, R9 passed. With that clearing turned off in memory (a scratch script; the
    file was not changed), the asystole at 30.0 had replaces {t: 0.0, kind: "pause"} and R9's check failed.
    """
    import json

    from munji_ai.export import decision_replaces_golden as RG

    print("\nOne event when an alert escalates (task 9): replaces\n")

    def rep(a):
        return a.evidence.get("replaces")

    def show(alerts):
        return str([(a.t, a.kind, rep(a)) for a in alerts])

    def run(name, cfg=None):
        dl = DecisionLayer(cfg)
        out = []
        for method, args, kw in RG.cases()[name]["calls"]:
            out += getattr(dl, method)(*args, **kw) or []
        return out

    out = run("R1")
    check("R1. pause then asystole: the asystole replaces the pause; the pause replaces nothing",
          [(a.t, a.kind, rep(a)) for a in out]
          == [(120.0, "pause", None), (122.5, "asystole", {"t": 120.0, "kind": "pause"})], show(out))
    out = run("R2")
    check("R2. sustained then profound bradycardia: the profound replaces the sustained",
          [(a.t, a.kind, rep(a)) for a in out]
          == [(0.0, "sustained_bradycardia", None),
              (5.0, "profound_bradycardia", {"t": 0.0, "kind": "sustained_bradycardia"})], show(out))
    out = run("R3")
    check("R3. an asystole with no earlier alert in its episode: no replaces",
          [(a.t, a.kind, rep(a)) for a in out] == [(0.0, "asystole", None)], show(out))
    out = run("R4")
    check("R4. a pause, the episode ends, then an asystole: no replaces",
          [(a.t, a.kind, rep(a)) for a in out] == [(0.0, "pause", None), (17.5, "asystole", None)], show(out))
    out = run("R5")
    check("R5. a pause held back while VF/VT is open, then an asystole: no replaces",
          [(a.t, a.kind, rep(a)) for a in out] == [(7.5, "VF/VT", None), (12.5, "asystole", None)], show(out))

    from munji_ai.export import app_golden_v2 as V

    dl_v2 = json.loads(Path("exports/decision_golden_v2.json").read_text())
    calls = next(c["calls"] for c in dl_v2["cases"] if c["name"] == "synthetic/asystole")
    dl = DecisionLayer()
    out = []
    for name, args, kw, _ in calls:
        a, k = V._de(name, args, kw)
        out += getattr(dl, name)(*a, **k) or []
    absence = [(a.t, a.kind, rep(a)) for a in out if a.kind in ("pause", "asystole")]
    check("R6 v2. synthetic/asystole's calls replayed: the asystole at 127.5 replaces the pause at 125.0",
          absence == [(125.0, "pause", None), (127.5, "asystole", {"t": 125.0, "kind": "pause"})], str(absence))

    from munji_ai.export import app_golden as G
    from munji_ai.inference import app_reference as AR

    case = next(c for c in G.synthetic_cases() if c["name"] == "synthetic/asystole")
    pk = G.packets(case)
    ref = AR.run(pk["mv"], AR.load_models("torch"), lead_off=pk["lead"], chunk=G.CHUNK)
    absence = [(a.t, a.kind, rep(a)) for a in ref.alerts if a.kind in ("pause", "asystole")]
    v1 = json.loads(Path("exports/app_reference_golden.json").read_text())
    want = [r[:2] for r in next(c for c in v1["cases"] if c["name"] == "synthetic/asystole")["expected"]["alerts"]]
    check("R6 v1. synthetic/asystole through the reference: the asystole at 127.5 replaces the pause at 125.0",
          absence == [(125.0, "pause", None), (127.5, "asystole", {"t": 125.0, "kind": "pause"})], str(absence))
    check("... and its alerts (t, kind) are the v1 file's", [[a.t, a.kind] for a in ref.alerts] == want,
          f"{[[a.t, a.kind] for a in ref.alerts]} / {want}")

    on = DecisionConfig(beat_check_pause=True)
    out = run("R7a", on)
    check("R7a. pause check on: pause sent after its check, then the asystole at once replaces it",
          [(a.t, a.kind, rep(a)) for a in out]
          == [(100.0, "pause", None), (102.5, "asystole", {"t": 100.0, "kind": "pause"})]
          and out[-1].evidence.get("delay_s") == 0.0, show(out))
    out = run("R7b", on)
    check("R7b. pause check on, six pauses still waiting: the episode is not sure to be open, no replaces",
          [(a.t, a.kind, rep(a)) for a in out] == [(100.0, "pause", None), (117.5, "asystole", None)], show(out))

    golden = json.loads(Path(RG.OUT).read_text())
    bad = RG.replay_bad(golden)
    names = [c["name"] for c in golden["cases"]]
    pause_on = {c["name"]: c["config"]["beat_check_pause"] for c in golden["cases"]}
    check("R8. exports/decision_replaces_golden.json replayed: every alert, evidence included, exactly",
          bad == [] and names == ["R1", "R2", "R3", "R4", "R5", "R7a", "R7b"], f"{names}; {bad[:3]}")
    check("... R7a and R7b with the pause check on in their config, R1 to R5 without",
          pause_on == {**{n: False for n in names[:5]}, "R7a": True, "R7b": True}, str(pause_on))

    out = r9_alerts(DecisionLayer())
    check("R9. pause, the episode ends, VF/VT, a pause held back, then an asystole: no replaces",
          [(a.t, a.kind, rep(a)) for a in out]
          == [(0.0, "pause", None), (25.0, "VF/VT", None), (30.0, "asystole", None)], show(out))


def r9_alerts(dl) -> list:
    """R9's calls (replaces_tests) on dl; every alert they give."""
    from munji_ai.rules.rate_engine import Finding, RateReport

    def rate(*findings):
        return RateReport(bpm=float("nan"), findings=list(findings))

    pause = rate(Finding("pause", "warning", 4.0))
    asy = rate(Finding("asystole", "critical", 7.0))
    on = {"lead_off": False}
    out = list(dl.on_rate(0.0, pause, **on) or [])
    for i in range(1, 7):                                      # 2.5 to 15.0: no finding, the episode ends
        out += dl.on_rate(i * 2.5, rate(), **on) or []
    for t, r in ((17.5, rate()), (20.0, rate()), (22.5, rate()), (25.0, rate()), (27.5, pause), (30.0, asy)):
        out += dl.on_shockable(t, 0.9, rate()) or []           # VF/VT confirmed at 25.0, as in R5
        out += dl.on_rate(t, r, **on) or []
    return out


if __name__ == "__main__":
    raise SystemExit(main())
