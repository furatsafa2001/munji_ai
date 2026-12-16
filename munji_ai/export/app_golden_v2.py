"""The app's whole path with the patch's Bluetooth as it really comes, gaps included
(exports/app_reference_golden_v2.json), and the decision layer on its own (exports/decision_golden_v2.json);
16 December 2026.

    python -m munji_ai.export.app_golden_v2 --tflite               # make both files; the TFLite files checked too
    python -m munji_ai.export.app_golden_v2 --check port.json      # a port's answers against the first
    python -m munji_ai.export.app_golden_v2 --check port.json --stages decoded filter
    python -m munji_ai.export.app_golden_v2 --check-decision port_dl.json    # a port's decision layer, on its own
    python -m munji_ai.export.app_golden_v2 --only gap/link_down    # a quick look at one case

Why. Version 1 (export/app_golden.py, exports/app_reference_golden.json) gives the port every packet in order and
the lead status per packet, and the ECG keeps coming while a lead is off. The patch does not do that (its firmware,
2026.12.08): a lead off stops the ECG for over 30 s and the sequence stands still; a lost link loses packets; the
patch reports its state in a status byte every 2 s. Version 2 gives the port the Bluetooth as the app receives it,
on the phone's clock, and the reference reads it by the team's rule (inference/ble_packets.PacketStream, agreed
16 December 2026) through inference/app_reference.PhoneRun. Version 1 stays as it is, so the port's stages checked
against it so far stay checked; version 2 is for what follows, and for the gaps.

The cases (fixed before running), no test split:
    synthetic   the 13 of version 1. Their leads are on, but synthetic/lead_off's span is a lead off as the patch
                does it (below), from its start to its end.
    gap         synthetic/clean (300 s, no alert) with one thing done to its Bluetooth from 100 s:
                packet_lost         one packet never received (in one connection)
                link_down           the link down 100 to 160 s
                lead_off            a lead off at 100 s: the patch confirms it then (the second before marked off),
                                    sends no ECG and says "not streaming" until 135 s, the lead back on at 105 s;
                                    then the sequence goes on from its last number + 1
                lead_off_while_down the link down 100 to 160 s, and inside it a lead off 110 to 140 s that the app
                                    never hears of: the jump disagrees with the clock
                restart             the link down at 100 s, the patch switched on again: settling (no ECG) until
                                    145 s, the sequence from 0
                charging            charging 100 to 160 s: no ECG, the status says charging
    real        version 1's four (cinc true asystole, cinc true bradycardia, cinc false asystole, fantasia), and
                cinc/<first true extreme tachycardia>, cinc/<first true ventricular tachycardia>, cinc/<first true
                ventricular flutter or fibrillation>: the CinC 2015 training records (name order), 300 s before the
                alarm, the lead eval_rules_challenge2015 picks, 250 Hz, no sample missing. VF or VT that the gate
                calls unusable must still alert (the gate never silences ShockableNet); whether the gate does call
                these unusable is read in the file, not assumed.

The input of a case (INPUT_V2): the packets the app received, end to end (packets_b64); when each came
(arrivals: runs [first packet, count, t of the first], one every 32 ms in a run); and the other events, on the same
clock: the status byte, the LEAD byte, connected, disconnected, and the app's timer ("clock", every 0.5 s while no
packet comes). At the same t a packet comes first, then lead, status, disconnected, connected, clock. With no gap,
t is a packet's last sample + 1 over 250 Hz, so the timeline and the clock agree.

What is expected: every stage of version 1, from AppReference fed by PhoneRun, and:
    decoded     the timeline's length, every FILTER_EVERY-th sample (null where missing), its gaps [first, end,
                cause] and each measurement's first sample, and the stream's counts (packets, duplicates, lost)
    filter      the reference's own filtered signal (StreamFilter, restarted after each gap), null where missing
    rows        a window with a sample missing has "no_data" (its cause) and no model output (null)
    patch_on    each measurement's patch-on, in order
    alerts      [t, kind, severity, source, at, caregiver, advice, audience, cause]: the route the app runs
                (decision layer, "Who is told") and a notice's cause
The decision layer's file holds, per case, every call the reference made (its name, its arguments as plain values:
DL_FORMAT) and what came back, so a port of the decision layer can be checked with no model and no signal.

Made again (16 December 2026, evening): check_patch now names its audience, "patient_and_caregiver" (the team's
decision; decision/decision_layer.py, CHECK_PATCH_AUDIENCE). Expected, written before the run: V1 to V7 as below,
and both files the same as at f1bb995 but for the audience of each check_patch alert (null before), in the first
file's alerts and in the decision layer's file's returns: synthetic/lead_off, gap/link_down, gap/lead_off,
gap/lead_off_while_down and gap/restart, one each.
Result (16 December 2026, a Mac, 78 s, 7bca52d): V1 to V7 as expected, every case's alerts as before. Against
73e82fb, field by field: app_reference_golden_v2.json and decision_golden_v2.json each differ in 5 values, the
audience of those 5 check_patch alerts (null -> patient_and_caregiver), and in nothing else. As expected.

How a port is checked: as version 1 (app_golden.compare and its tolerances), with the gaps and measurements
compared exactly and every field of an alert but t and `at` compared exactly.

Expected answer (written 16 December 2026, before any run; ours):
  V1. every case has every stage; the decoded timeline of a case with no gap is as long as its packets' samples;
  V2. the app's TFLite files give every case "same" or "same within the tolerances";
  V3. a case with no gap gives, fed as events, the alerts (t, kind, `at`) and calls of version 1's run on its
      samples (app_reference.run);
  V4. the gap cases: packet_lost no check_patch and one measurement; link_down one check_patch (bluetooth) during
      the gap and one measurement; lead_off one check_patch (patch) and two measurements; lead_off_while_down two
      measurements; restart two measurements; charging no check_patch and two measurements; and no cardiac alert in
      any of them that synthetic/clean without a gap does not send;
  V5. the decision layer's file: replaying each case's calls on a new DecisionLayer gives back every alert;
  V6. each file under 10 MB;
  V7. no sample past the int16 limits.

The files' run (16 December 2026, a Mac, 294 s; tests/run_all.py first: 157 passed, 0 skipped, 0 failed): V1 to V7
as expected. 26 cases, none missing; TFLite 26 of 26 "same"; the 19 cases with no gap, fed as events, gave version
1's run; the gap cases as V4 says (packet_lost and charging no alert; link_down, lead_off_while_down and restart
check_patch at 110.0 s, cause bluetooth; lead_off check_patch at 107.5 s, cause patch); the decision layer's calls
replayed gave every alert back in 26 of 26; app_reference_golden_v2.json 8.9 MB, decision_golden_v2.json 1.7 MB; no
sample past the int16 limits. The new real cases' alerts, as they came (nothing was expected of them, as of version
1's): cinc/t106s (true extreme tachycardia) AF/AFL at 75.0 s; cinc/v131l (true ventricular tachycardia) none in its
300 s; cinc/f450s (true ventricular flutter or fibrillation) small_signal at 40.0 s, pause at 40.0 s, asystole at
47.5 s, profound_bradycardia at 72.5 and 127.5 s, VF/VT at 290.0 s. The file checks the port against the reference,
not these alerts: why the two named alarms got no alert of their kind is a question for the evaluations.
"""

from __future__ import annotations

import argparse
import base64
import json
import time
from pathlib import Path

import numpy as np

from .. import config as C
from ..inference import ble_packets as BLE
from . import app_golden as G

FS = C.TARGET_FS
OUT = Path("exports/app_reference_golden_v2.json")
OUT_DL = Path("exports/decision_golden_v2.json")
FILTER_EVERY = G.FILTER_EVERY
P = BLE.PERIOD_S
STREAMING = 1 << BLE.STATUS_BITS["streaming"]
SETTLING = 1 << BLE.STATUS_BITS["settling"]
CHARGING = 1 << BLE.STATUS_BITS["charging"]
LEAD_OFF = 1 << BLE.LEAD_OFF_BIT
STATUS_EVERY_S = 2.0
CLOCK_EVERY_S = 0.5
EVENT_ORDER = {"packet": 0, "lead": 1, "status": 2, "disconnected": 3, "connected": 4, "clock": 5}
GAP_FROM = 100.0
GAPS = {                                              # synthetic/clean's Bluetooth, from GAP_FROM
    "packet_lost": {"lost_at": [GAP_FROM]},
    "link_down": {"down": [(GAP_FROM, 160.0)]},
    "lead_off": {"pause": [(GAP_FROM, 135.0, "lead")]},
    "lead_off_while_down": {"down": [(GAP_FROM, 160.0)], "pause": [(110.0, 140.0, "lead")]},
    "restart": {"restart": (GAP_FROM, 145.0)},
    "charging": {"pause": [(GAP_FROM, 160.0, "charging")]},
}
EXPECT_GAPS = {                                       # V4: (check_patch causes, measurements)
    "packet_lost": ([], 1), "link_down": (["bluetooth"], 1), "lead_off": (["patch"], 2),
    "lead_off_while_down": (None, 2), "restart": (None, 2), "charging": ([], 2),
}
ALERT_FIELDS = ("t", "kind", "severity", "source", "at", "caregiver", "advice", "audience", "cause")
INPUT_V2 = {
    "what": "the patch's Bluetooth as the app receives it, on the phone's clock (module docstring)",
    "packet": G.INPUT["layout"] + "; 18 bytes", "mv_per_count": BLE.MV_PER_COUNT,
    "packets_b64": "the packets the app received, end to end",
    "arrivals": "[first packet, count, t]: packets first .. first+count-1 came at t, t + 0.032, ...",
    "events": "[t, kind, value]: status (the status byte), lead (the LEAD byte), connected, disconnected (null), "
              "clock (null: the app's timer)",
    "order": "by t; at the same t: packet, lead, status, disconnected, connected, clock",
    "status_bits": BLE.STATUS_BITS, "lead_off_bit": BLE.LEAD_OFF_BIT,
    "rule": "inference/ble_packets.PacketStream and inference/app_reference.PhoneRun (CLOCK_MARGIN_S "
            f"{BLE.CLOCK_MARGIN_S} s, LEAD_CONFIRM_SEC {BLE.LEAD_CONFIRM_SEC} s)"}
PORT_FORMAT_V2 = G.PORT_FORMAT.replace("Give the app's own parser the case's packets in order (18 bytes each, as one "
                                       "Bluetooth notification), give the AI each packet's samples with the lead "
                                       "status of lead_off_packets",
                                       "Give the app the case's events in order (input: packets, status, lead, the "
                                       "link and the timer), as the app reads them")
DL_FORMAT = {
    "calls": "[t, method, args, kwargs, alerts]: the reference's calls in order; alerts as the case's alert rows",
    "rate": "{bpm, findings: [kind, severity, value, detail], withheld: [...]}: what the decision layer reads of a "
            "rate report (null when the window had a sample missing)",
    "beat_check": "{t, beats, spans, final}", "fast_narrow": "[[kind, t, info]]",
    "check": "replay every call on a new decision layer; each call's alerts must come back"}


# ------------------------------------------------------------------ the Bluetooth of a case
def bluetooth(mv, spec: dict | None = None, seq0: int = G.SEQUENCE_START) -> dict:
    """A case's samples (mV, whole packets) as the app receives them (module docstring, GAPS):
    {"packets": bytes, "arrivals": [[first, count, t]], "events": [[t, kind, value]], "clipped", "max_error_mv"}."""
    spec = spec or {}
    counts, clipped = BLE.to_counts(mv)
    n = counts.size // BLE.SAMPLES
    down = list(spec.get("down", []))
    pause = list(spec.get("pause", []))
    restart = spec.get("restart")
    lost = {int(round(a * FS / BLE.SAMPLES)) for a in spec.get("lost_at", [])}

    def inside(t, spans):
        return any(a < t <= b for a, b, *_ in spans)

    def connected(t):
        if inside(t, down):
            return False
        return not (restart and restart[0] < t <= restart[0] + 12.0)

    delivered, arrivals, seq = [], [], seq0
    measuring_until = None
    for j in range(n):
        t = (j + 1) * BLE.SAMPLES / FS
        if restart and restart[0] < t <= restart[1]:
            seq = -1                                   # off, then settling: the sequence starts again at 0
            continue
        if inside(t, pause):                           # no ECG: the sequence stands still
            continue
        seq += 1 if (delivered or seq != seq0 or measuring_until is not None) else 0
        measuring_until = t
        if j in lost or not connected(t):
            continue                                   # counted, not received
        delivered.append(BLE.pack(counts[j * BLE.SAMPLES:(j + 1) * BLE.SAMPLES], seq % BLE.SEQUENCE_MOD))
        if arrivals and arrivals[-1][0] + arrivals[-1][1] == len(delivered) - 1 and \
                abs(arrivals[-1][2] + arrivals[-1][1] * P - t) < 1e-9:
            arrivals[-1][1] += 1
        else:
            arrivals.append([len(delivered) - 1, 1, t])
    end = n * BLE.SAMPLES / FS
    ev = [[0.0, "connected", None], [0.0, "lead", 0], [0.0, "status", STREAMING]]
    for k in range(1, int(end / STATUS_EVERY_S) + 1):
        t = STATUS_EVERY_S * k
        if not connected(t):
            continue
        byte = STREAMING
        for a, b, why in pause:
            if a < t <= b:
                byte = CHARGING if why == "charging" else 0
        if restart and restart[0] < t <= restart[1]:
            byte = SETTLING
        ev.append([t, "status", byte])
    for a, b in down:
        ev += [[a + 0.05, "disconnected", None], [b - 0.01, "connected", None]]
    if restart:
        ev += [[restart[0] + 0.05, "disconnected", None], [restart[0] + 12.0, "connected", None]]
    for a, b, why in pause:
        if why == "lead" and connected(a):
            ev.append([a, "lead", LEAD_OFF])
        if why == "lead" and connected(a + 5.0):
            ev.append([a + 5.0, "lead", 0])
    quiet = [(a, b) for a, b in down] + [(a, b) for a, b, _ in pause]
    if restart:
        quiet.append(restart)
    for j in lost:
        quiet.append((j * BLE.SAMPLES / FS, (j + 2) * BLE.SAMPLES / FS))
    ticks = set()
    for a, b in quiet:
        k = int(np.floor(a / CLOCK_EVERY_S)) + 1
        while k * CLOCK_EVERY_S <= b + CLOCK_EVERY_S:
            ticks.add(round(k * CLOCK_EVERY_S, 6))
            k += 1
    ev += [[t, "clock", None] for t in sorted(ticks)]
    ev.sort(key=lambda e: (e[0], EVENT_ORDER[e[1]]))
    mv_back = BLE.to_mv(counts[:n * BLE.SAMPLES])
    return {"packets": b"".join(delivered), "arrivals": arrivals, "events": ev, "clipped": clipped,
            "max_error_mv": float(np.max(np.abs(np.asarray(mv)[:n * BLE.SAMPLES] - mv_back))) if n else 0.0,
            "samples": n * BLE.SAMPLES}


def event_list(packets: bytes, arrivals: list, events: list) -> list:
    """(t, kind, value) in the order the app takes them (INPUT_V2["order"])."""
    size = BLE.PACKET.itemsize
    out = []
    for first, count, t0 in arrivals:
        for k in range(count):
            i = first + k
            out.append((t0 + k * P, "packet", packets[i * size:(i + 1) * size]))
    out += [(float(t), kind, value) for t, kind, value in events]
    out.sort(key=lambda e: (round(e[0], 9), EVENT_ORDER[e[1]]))
    return out


def spec_of_lead_off(lead) -> dict:
    """synthetic/lead_off's per-sample lead flags as lead offs the patch's way (module docstring)."""
    f = np.asarray(lead, bool)
    runs, i = [], 0
    while i < f.size:
        if f[i]:
            j = i
            while j < f.size and f[j]:
                j += 1
            runs.append((i / FS, j / FS, "lead"))
            i = j
        else:
            i += 1
    return {"pause": runs} if runs else {}


# ------------------------------------------------------------------ the cases
def cinc_ventricular_case(cinc_dir: Path, which: str) -> dict | None:
    """The first CinC 2015 training record (name order) whose alarm is `which` ("tachycardia" for ventricular
    tachycardia, "flutter" for ventricular flutter or fibrillation), labelled true: as G.cinc_case reads it."""
    import wfdb

    from ..eval import eval_rules_challenge2015 as E

    for hea in sorted(Path(cinc_dir).rglob("*.hea")):
        stem = str(hea.with_suffix(""))
        head = wfdb.rdheader(stem)
        text = " ".join(head.comments or []).lower()
        if "ventricular" not in text or which not in text or "true alarm" not in text or int(round(head.fs)) != FS:
            continue
        if which == "tachycardia" and ("flutter" in text or "fib" in text):
            continue
        ch = E._pick_lead(head.sig_name)
        if ch is None:
            continue
        rec = wfdb.rdrecord(stem, sampto=min(int(G.REAL_SEC * FS), int(head.sig_len)))
        raw = np.asarray(rec.p_signal[:, ch], np.float64)
        if raw.size < G.REAL_SEC * FS or np.isnan(raw).any():
            continue
        name = "ventricular tachycardia" if which == "tachycardia" else "ventricular flutter or fibrillation"
        return {"name": f"cinc/{hea.stem}", "source": "cinc", "raw": raw, "spec": {},
                "why": f"true {name} alarm at {G.REAL_SEC} s, lead {head.sig_name[ch]}"}
    return None


def cases_v2(cinc_dir: Path, raw_root: Path, want: set | None = None) -> tuple:
    """([cases], [not found]): synthetic, gap and real (module docstring)."""
    out, missing = [], []
    syn = G.synthetic_cases()
    for c in syn:
        spec = spec_of_lead_off(c["lead_off"]) if c["lead_off"] is not None else {}
        out.append({**c, "spec": spec})
    clean = next(c for c in syn if c["name"] == "synthetic/clean")
    for name, spec in GAPS.items():
        out.append({**clean, "name": f"gap/{name}", "source": "gap", "spec": spec,
                    "why": f"synthetic/clean with its Bluetooth: {name} ({spec})"})
    if want is None or any(not w.startswith(("synthetic", "gap")) for w in want):
        got, missing = G.real_cases(cinc_dir, raw_root)
        out += [{**c, "spec": {}} for c in got]
        for what, make in (("cinc true extreme tachycardia", lambda: G.cinc_case(cinc_dir, "tachycardia", True)),
                           ("cinc true ventricular tachycardia", lambda: cinc_ventricular_case(cinc_dir,
                                                                                               "tachycardia")),
                           ("cinc true ventricular flutter or fibrillation",
                            lambda: cinc_ventricular_case(cinc_dir, "flutter"))):
            try:
                c = make()
            except (FileNotFoundError, StopIteration, OSError) as e:
                c, what = None, f"{what} ({type(e).__name__})"
            if c is None:
                missing.append(what)
            else:
                out.append({**c, "spec": {}})
    if want:
        groups = {w for w in want if "/" not in w}
        out = [c for c in out if c["name"] in want or c["source"] in groups
               or ("real" in groups and c["source"] not in ("synthetic", "gap"))]
    return out, missing


# ------------------------------------------------------------------ the decision layer's calls
def _ser(v):
    """A call's argument as plain values (DL_FORMAT)."""
    from ..rules.beat_check import BeatUpdate
    from ..rules.fast_narrow import Event
    from ..rules.rate_engine import Finding, RateReport

    if isinstance(v, RateReport):
        gs = getattr(v, "gap_search", None)
        return {"bpm": _ser(v.bpm), "findings": [_ser(f) for f in v.findings],
                "withheld": [{"finding": _ser(w.finding), "sent": _ser(w.sent), "rerun": _ser(w.rerun),
                              "beats_sec": _ser(w.beats_sec), "window_sec": _ser(w.window_sec)}
                             for w in (getattr(gs, "withheld", None) or [])]}
    if isinstance(v, Finding):
        return [v.kind, v.severity, _ser(v.value), v.detail]
    if isinstance(v, BeatUpdate):
        return {"t": _ser(v.t), "beats": _ser(v.beats), "spans": _ser(v.spans), "final": int(v.final)}
    if isinstance(v, Event):
        return [v.kind, _ser(v.t), {k: _ser(u) for k, u in (v.info or {}).items() if k not in ("template", "updater")}]
    if isinstance(v, np.ndarray):
        return [_ser(u) for u in v.tolist()]
    if isinstance(v, (list, tuple)):
        return [_ser(u) for u in v]
    if isinstance(v, dict):
        return {str(k): _ser(u) for k, u in v.items()}
    if isinstance(v, (np.floating, float)):
        x = float(v)
        return x if np.isfinite(x) else None
    if isinstance(v, (np.integer, np.bool_)):
        return v.item()
    return v


def _num(v):
    return float("nan") if v is None else float(v)


def _de(name: str, args: list, kw: dict) -> tuple:
    """The call's arguments back as the decision layer takes them."""
    from types import SimpleNamespace

    from ..rules.beat_check import BeatUpdate
    from ..rules.fast_narrow import Event
    from ..rules.rate_engine import Finding, RateReport

    def finding(f):
        return None if f is None else Finding(f[0], f[1], _num(f[2]), f[3])

    def rate(r):
        if r is None:
            return None
        rep = RateReport(bpm=_num(r["bpm"]), findings=[finding(f) for f in r["findings"]])
        if r["withheld"]:
            rep.gap_search = SimpleNamespace(withheld=[SimpleNamespace(
                finding=finding(w["finding"]), sent=finding(w["sent"]), rerun=_num(w["rerun"]),
                beats_sec=tuple(w["beats_sec"]), window_sec=_num(w["window_sec"])) for w in r["withheld"]])
        return rep

    args, kw = list(args), dict(kw)
    if name == "on_shockable":
        args[1] = _num(args[1])
        if len(args) > 2:
            args[2] = rate(args[2])
        if "rate" in kw:
            kw["rate"] = rate(kw["rate"])
    elif name == "on_rate":
        args[1] = rate(args[1])
    elif name == "on_rhythm":
        args[1] = tuple(_num(p) for p in args[1])
    elif name == "on_beat_check":
        u = args[0]
        args[0] = BeatUpdate(u["t"], np.asarray(u["beats"], np.int64), [tuple(s) for s in u["spans"]], u["final"])
    elif name == "on_fast_narrow":
        args[0] = [Event(k, t, {a: (float("nan") if b is None else b) for a, b in info.items()})
                   for k, t, info in args[0]]
    elif name == "on_beats":
        args[1] = [tuple(b) for b in args[1]]
    elif name == "on_template_beats":
        args[1] = [tuple(b) for b in args[1]]
    elif name == "on_patch_template":
        args[1] = None if args[1] is None else float(args[1])
    return args, kw


class Recorder:
    """The decision layer, every call kept (DL_FORMAT): stands in for AppReference.dl."""

    METHODS = {"on_shockable", "on_rate", "on_rhythm", "on_beats", "on_template_beats", "on_beat_check",
               "on_fast_narrow", "on_patch_template", "set_baseline", "flush"}

    def __init__(self, dl):
        self._dl = dl
        self.calls: list = []

    def __getattr__(self, name):
        target = getattr(self._dl, name)
        if name not in self.METHODS:
            return target

        def call(*args, **kw):
            got = target(*args, **kw)
            self.calls.append([name, _ser(list(args)), _ser(kw), alert_rows(got or [])])
            return got
        return call


def alert_rows(alerts) -> list:
    """[t, kind, severity, source, at, caregiver, advice, audience, cause] (at: None for the decision layer's own)."""
    rows = []
    for a in alerts:
        ev = a.evidence or {}
        rows.append([float(a.t), a.kind, a.severity, a.source, _ser(getattr(a, "at", None)), ev.get("caregiver"),
                     ev.get("advice"), ev.get("audience"), ev.get("cause")])
    return rows


def replay(calls: list) -> list:
    """Each call on a new DecisionLayer: [(index, method, expected rows, got rows)] where they differ (V5)."""
    from ..decision.decision_layer import DecisionLayer

    dl = DecisionLayer()
    bad = []
    for i, (name, args, kw, rows) in enumerate(calls):
        a, k = _de(name, args, kw)
        got = alert_rows(getattr(dl, name)(*a, **k) or [])
        if not G._close(_rows_no_at(rows), _rows_no_at(got), G.TOL["time_s"]):
            bad.append((i, name, rows, got))
    return bad


def _rows_no_at(rows):
    return [[r[0]] + r[1:4] + r[5:] for r in rows]


# ------------------------------------------------------------------ the answers
def run_case(c: dict, models, trace: bool = True) -> tuple:
    """(AppReference, PhoneRun, the Recorder, the Bluetooth): a case through PhoneRun."""
    from ..inference import app_reference as AR

    bt = bluetooth(c["raw"], c.get("spec"))
    ref = AR.AppReference(models, None, trace)
    rec = Recorder(ref.dl)
    ref.dl = rec
    app = AR.PhoneRun(ref)
    for t, kind, value in event_list(bt["packets"], bt["arrivals"], bt["events"]):
        app.feed(t, kind, value)
    ref.finish()
    return ref, app, rec, bt


def answers_v2(c: dict, models) -> tuple:
    """(expected, the decision layer's calls, the Bluetooth) of one case (module docstring)."""
    from ..inference import app_reference as AR

    margins = {}
    ref, app, rec, bt = run_case(c, G.margin_keeping(models, margins))
    tr = ref.trace
    n = ref._n_raw
    p5 = [e["p"] for e in tr if e["stage"] == "gate"]
    lens = {"beat": AR.BEAT_LEN, "rate": AR.RATE_LEN, "shockable": AR.SHOCK_LEN, "rhythm": AR.RHYTHM_LEN}
    out = {"decoded": {"samples": int(n), "mv": _ser(ref._raw.a[:n][::FILTER_EVERY]),
                       "gaps": [[int(a), int(b), w] for a, b, w in ref.gaps],
                       "measurements": [int(m) for m in ref.measurements],
                       "stream": dict(app.stream.counts)},
           "filter": _ser(ref._x.a[:ref._x.n][::FILTER_EVERY]),
           "gate": [[e["start"], _ser(e["p"])] for e in tr if e["stage"] == "gate"],
           "patch_on": [G.plain(p) for p in ref.patch_ons + [ref.patch_on]]}
    for stage in ("beat", "comparator", "shockable", "rate", "fast_narrow", "rhythm"):
        rows = []
        for e in tr:
            if e["stage"] != stage:
                continue
            row = {k: _ser(G.plain(v)) for k, v in e.items() if k != "stage"}
            if stage in lens:
                end = int(round(e["t"] * FS))
                with np.errstate(invalid="ignore"):
                    row["mean"] = _ser(G.window_mean(p5, end - lens[stage], end))
            if stage == "beat":
                row["margin"] = margins.get(end - AR.BEAT_LEN)
            rows.append(row)
        out[stage] = rows
    held = {(e["t"], e["name"]): e["held"] for e in tr if e["stage"] == "call"}
    out["calls"] = [[t, name, held.get((t, name))] for t, name in ref.calls]
    out["alerts"] = alert_rows(ref.alerts)
    out["recordings"] = [[at, r.t, r.start, r.end, r.reason, r.shadow_name] for at, r in ref.recordings]
    rep = G.plain(ref.report())
    rep.pop("reference", None)
    out["report"] = _ser(rep)
    return out, rec.calls, bt


def compare_v2(exp: dict, got: dict, stages=G.STAGES) -> dict:
    """G.compare, and the decoded stage's gaps, measurements and stream counts exactly."""
    r = G.compare(exp, got, stages)
    if "decoded" in stages and isinstance(got.get("decoded"), dict):
        for k in ("gaps", "measurements", "stream"):
            if exp["decoded"].get(k) != got["decoded"].get(k):
                r["values"].append(f"decoded: {k} {got['decoded'].get(k)}, expected {exp['decoded'].get(k)}")
        if r["values"]:
            r["verdict"] = "DIFFERS"
    return r


def check_v2(golden: dict, port: dict, stages=None) -> tuple:
    """As G.check, with compare_v2."""
    return G.check(golden, port, stages, cmp=compare_v2)


def check_decision(golden_dl: dict, port: dict) -> tuple:
    """A port's decision layer: {'cases': {name: [alert rows per call, in order]}} against the file's calls."""
    lines, ok = [], True
    cases = port.get("cases", {})
    for case in golden_dl["cases"]:
        got = cases.get(case["name"])
        if got is None:
            lines.append(f"{case['name']}: not in the port's file")
            ok = False
            continue
        want = [c[3] for c in case["calls"]]
        bad = [i for i, (w, g) in enumerate(zip(want, got)) if not G._close(_rows_no_at(w), _rows_no_at(g),
                                                                            G.TOL["time_s"])]
        if len(got) != len(want):
            bad.append(min(len(got), len(want)))
        lines.append(f"{case['name']}: {'same' if not bad else 'DIFFERS'}"
                     + (f" (first at call {bad[0]}: {case['calls'][bad[0]][0] if bad[0] < len(want) else 'count'})"
                        if bad else ""))
        ok = ok and not bad
    return lines, ok


# ------------------------------------------------------------------ the run
def expected_lines(cases: list, body: dict, dl: dict, sizes: dict, no_gap: dict, tflite: dict, replays: dict,
                   clean_kinds: set) -> list:
    """V1 to V7, as written before the run."""
    lines = []
    exp = {x["name"]: x["expected"] for x in body["cases"]}
    whole = all(set(G.STAGES) <= set(e) for e in exp.values())
    lines.append(f"V1. every stage in every case: {'yes' if whole else 'no'} -> "
                 + ("as expected" if whole else "NOT as expected"))
    if tflite:
        good = sum(v in G.VERDICTS[:2] for v in tflite.values())
        lines.append(f"V2. TFLite: {good} of {len(tflite)} cases same or same within the tolerances -> "
                     + ("as expected" if good == len(tflite) else "NOT as expected"))
    else:
        lines.append("V2. TFLite: not run (--tflite)")
    same = sum(no_gap.values())
    lines.append(f"V3. cases with no gap, as events against version 1's run: {same} of {len(no_gap)} the same -> "
                 + ("as expected" if same == len(no_gap) else "NOT as expected"))
    bad = []
    for name, (causes, meas) in EXPECT_GAPS.items():
        e = exp.get(f"gap/{name}")
        if e is None:
            continue
        got_causes = [a[8] for a in e["alerts"] if a[1] == "check_patch"]
        got_meas = len(e["decoded"]["measurements"])
        cardiac = {a[1] for a in e["alerts"] if a[3] != "device"} - clean_kinds
        if (causes is not None and got_causes != causes) or got_meas != meas or cardiac:
            bad.append(f"{name}: check_patch {got_causes}, {got_meas} measurements, new {sorted(cardiac)}")
    lines.append("V4. the gap cases: " + ("as expected" if not bad else "NOT as expected: " + "; ".join(bad)))
    rb = {k: v for k, v in replays.items() if v}
    lines.append(f"V5. the decision layer's calls replayed: {len(replays) - len(rb)} of {len(replays)} cases give "
                 "every alert back -> " + ("as expected" if not rb else f"NOT as expected ({', '.join(rb)})"))
    lines.append("V6. " + ", ".join(f"{k} {v:.1f} MB" for k, v in sizes.items()) + " -> "
                 + ("as expected" if all(v < 10 for v in sizes.values()) else "NOT as expected"))
    q = {x["name"]: x["quantization"]["clipped"] for x in body["cases"]}
    hit = [f"{n} ({v})" for n, v in q.items() if v]
    lines.append(f"V7. samples past the int16 limits: {sum(q.values())}" + (f", in {', '.join(hit)}" if hit else "")
                 + " -> " + ("as expected" if not hit else "NOT as expected"))
    return lines


def make(cases: list, models, tfl=None) -> tuple:
    """(the file's body, the decision layer's body, lines, checks)."""
    from ..inference import app_reference as AR

    out, dl_out, lines = [], [], []
    checks = {"tflite": {}, "no_gap_as_v1": {}, "replay": {}}
    for c in cases:
        t0 = time.time()
        exp, calls, bt = answers_v2(c, models)
        out.append({"name": c["name"], "source": c["source"], "why": c["why"], "seconds": bt["samples"] / FS,
                    "input": {"packets_b64": base64.b64encode(bt["packets"]).decode("ascii"),
                              "arrivals": bt["arrivals"], "events": bt["events"]},
                    "quantization": {"clipped": bt["clipped"], "max_error_mv": bt["max_error_mv"]},
                    "expected": exp})
        dl_out.append({"name": c["name"], "calls": calls, "report": exp["report"]})
        note = []
        bad = replay(calls)
        checks["replay"][c["name"]] = [b[:2] for b in bad[:3]]
        note.append(f"replay: {'same' if not bad else f'{len(bad)} calls differ'}")
        if not c.get("spec"):
            counts, _ = BLE.to_counts(c["raw"])
            n = counts.size // BLE.SAMPLES * BLE.SAMPLES
            r1 = AR.run(BLE.to_mv(counts[:n]), models, lead_off=False, chunk=G.CHUNK)
            a1 = [(round(a.t, 6), a.kind, round(a.at, 6)) for a in r1.alerts]
            a2 = [(round(r[0], 6), r[1], round(r[4], 6)) for r in exp["alerts"]]
            same = a1 == a2 and [list(x) for x in r1.calls] == [x[:2] for x in exp["calls"]]
            checks["no_gap_as_v1"][c["name"]] = same
            note.append(f"as v1: {'same' if same else 'DIFFERS'}")
        if tfl is not None:
            r = compare_v2(exp, answers_v2(c, tfl)[0])
            checks["tflite"][c["name"]] = r["verdict"]
            note.append(f"TFLite: {r['verdict']}")
        alerts = "; ".join(f"{a[1]} at {a[0]:.1f} s" for a in exp["alerts"]) or "no alert"
        lines.append(f"  {c['name']:<28} {bt['samples'] / FS:5.0f} s  {alerts}  [{'; '.join(note)}]  "
                     f"{time.time() - t0:.0f} s")
    return {"cases": out}, {"cases": dl_out}, lines, checks


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", type=Path, help="a port's answers (JSON): compare them with --golden")
    ap.add_argument("--check-decision", type=Path, help="a port's decision layer (JSON): compare with --golden-dl")
    ap.add_argument("--stages", nargs="+", choices=G.STAGES, default=None)
    ap.add_argument("--golden", type=Path, default=OUT)
    ap.add_argument("--golden-dl", type=Path, default=OUT_DL)
    ap.add_argument("--tflite", action="store_true", help="also run the app's TFLite files and compare (V2)")
    ap.add_argument("--only", nargs="*", default=None, help="case names, or synthetic / gap / real")
    ap.add_argument("--checkpoints", type=Path, default=Path("checkpoints"))
    ap.add_argument("--exports", type=Path, default=Path("exports"))
    ap.add_argument("--cinc-dir", type=Path, default=G.CINC_DIR)
    ap.add_argument("--raw", type=Path, default=C.RAW_DIR)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--out-dl", type=Path, default=OUT_DL)
    a = ap.parse_args(argv)

    if a.check is not None or a.check_decision is not None:
        golden, port = (a.golden, a.check) if a.check is not None else (a.golden_dl, a.check_decision)
        if not golden.exists() or not port.exists():
            print(f"no {golden if not golden.exists() else port}")
            return 1
        g, p = json.loads(golden.read_text()), json.loads(port.read_text())
        lines, ok = check_v2(g, p, a.stages) if a.check is not None else check_decision(g, p)
        partial = bool(lines) and lines[0].startswith("PARTIAL")
        said = " on the stages checked only (PARTIAL)" if partial else ""
        end = f"\n-> the port gives the reference's answers{said}" if ok else "\n-> it does not (above)"
        print("\n".join(lines) + end)
        return 0 if ok else 1

    from ..inference.app_reference import load_models

    t0 = time.time()
    try:
        models = load_models("torch", a.checkpoints, a.exports)
    except Exception as e:                                    # refused: not the app's checkpoints, or none
        print(f"PyTorch models: {e}")
        return 1
    tfl = None
    if a.tflite:
        try:
            tfl = load_models("tflite", a.checkpoints, a.exports)
        except Exception as e:
            print(f"TFLite models: {e} (pip install ai-edge-litert==2.3.0)")
            return 1
    cases, missing = cases_v2(a.cinc_dir, a.raw, set(a.only) if a.only else None)
    if not cases:
        print("no case")
        return 1
    print(f"  {len(cases)} cases; not found: {', '.join(missing) or 'none'}", flush=True)
    body, dl_body, lines, checks = make(cases, models, tfl)
    print("\n".join(lines))
    head = {"made": time.strftime("%Y-%m-%d"), "reference": "munji_ai/inference/app_reference.py", "fs": FS,
            "sources": G.SOURCES, "cases_not_found": missing}
    doc = {"format": "MUNJI app reference golden, version 2", "by": "munji_ai/export/app_golden_v2.py", **head,
           "input": INPUT_V2, "filter_every": FILTER_EVERY, "tolerances": G.TOL, "lines": G.LINES,
           "alert_fields": ALERT_FIELDS, "expected_from": "PyTorch, as the other golden files",
           "port_format": PORT_FORMAT_V2, "checks": checks, **body}
    dl_doc = {"format": "MUNJI decision layer golden, version 2", "by": "munji_ai/export/app_golden_v2.py", **head,
              "calls_format": DL_FORMAT, "alert_fields": ALERT_FIELDS,
              "port_format": "{'cases': {name: [the alert rows each call returned, in order]}}", **dl_body}
    doc, dl_doc = G.plain(doc), G.plain(dl_doc)
    sizes = {p.name: len(json.dumps(d, separators=(",", ":"), allow_nan=False).encode()) / 1e6
             for p, d in ((a.out, doc), (a.out_dl, dl_doc))}
    clean = next((x for x in body["cases"] if x["name"] == "synthetic/clean"), None)
    clean_kinds = {r[1] for r in clean["expected"]["alerts"]} if clean else set()
    exp_lines = expected_lines(cases, body, dl_body, sizes, checks["no_gap_as_v1"], checks["tflite"],
                               checks["replay"], clean_kinds)
    doc["expected_answer"] = dl_doc["expected_answer"] = exp_lines
    for p, d in ((a.out, doc), (a.out_dl, dl_doc)):
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(d, separators=(",", ":"), allow_nan=False))
    print("\n" + "\n".join(exp_lines))
    print(f"\n{time.time() - t0:.0f} s; wrote {a.out} and {a.out_dl}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
