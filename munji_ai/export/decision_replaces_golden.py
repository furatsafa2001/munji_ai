"""An alert that escalates names the alert it replaces, for the Dart port: exports/decision_replaces_golden.json.

    python -B -m munji_ai.export.decision_replaces_golden            # make the file
    python -B -m munji_ai.export.decision_replaces_golden --check    # make it again and compare with the file

Why. Task 9 (the team's decision, 26 December 2026; docs/alerts.md, "One event when an alert escalates"): when a
rate family's open episode escalates and this episode already sent an alert, the new alert's evidence carries
"replaces": {"t": the earlier alert's t, "kind": its kind}, so the phone closes the earlier one as escalated. The
app's golden files keep only an alert's row (app_golden_v2.ALERT_FIELDS), not its evidence, so they cannot show
this key. This file holds the decision layer's calls for cases R1 to R5, R7a and R7b of tests/test_decision_layer.py
(replaces_tests) and every alert they give, with its whole evidence, so the port can be checked on it exactly.

Format. Each case: {name, what, config, calls}. config is the whole DecisionConfig the case runs with, as plain
values (lists for tuples). Each call is [method, args, kwargs, alerts]: args and kwargs as decision_golden_v2.json
stores them (app_golden_v2.DL_FORMAT, app_golden_v2._ser), alerts [{t, kind, severity, source, detail, evidence}]
as the call returned them (NaN as null). Replay every call on a new DecisionLayer with the case's config: each
call's alerts must come back, every field and every evidence key the same.

The cases (fixed before the first run; times in seconds, leads on where the absence family is judged):
  R1  pause at 120.0, asystole at 122.5, pause at 125.0
  R2  sustained, sustained, profound, profound, sustained bradycardia at 0.0 to 10.0
  R3  asystole, pause, asystole at 0.0 to 5.0
  R4  pause at 0.0, six windows with no finding (the episode ends), asystole at 17.5
  R5  ShockableNet positive at 0.0 to 12.5 (VF/VT confirmed at 7.5); with each, a rate window: nothing at 0.0 to
      7.5, a pause at 10.0 (held back: VF/VT open), an asystole at 12.5
  R7a the pause check on (DecisionConfig(beat_check_pause=True); off in the app, config.BEAT_CHECK_PAUSE), so
      the asystole goes out from _asystole_now: the check turned on (an empty beat update), a pause at 100.0
      that waits, a beat update at 101.0 final to sample 25000 with no span (the pause released unchecked and
      sent), an asystole at 102.5
  R7b the same up to the pause sent, then six pauses at 102.5 to 115.0 (waiting: not final, under 20 s), then
      an asystole at 117.5
R1 to R5 run with the default DecisionConfig, R7a and R7b with beat_check_pause on; each case's config is in the
file. R7 was added on 26 December 2026, after the first run (below), so the Dart port has a golden for the
_asystole_now path too.

CLAUDE.md rule 8: no model and no signal run here, so --tflite has nothing to run and the script takes no such flag.

Expected (written 26 December 2026, before the first run):
  G1. 5 cases, R1 to R5, whose alerts are those tests/test_decision_layer.py expects (R1 pause at 120.0, asystole
      at 122.5 with replaces {t: 120.0, kind: "pause"}; R2 sustained_bradycardia at 0.0, profound_bradycardia at
      5.0 with replaces {t: 0.0, kind: "sustained_bradycardia"}; R3 asystole at 0.0; R4 pause at 0.0, asystole at
      17.5; R5 VF/VT at 7.5, asystole at 12.5; replaces on those two only).
  G2. replayed from the file on a new layer: every alert of every call back, evidence included, exactly.
  G3. under 50 kB.
  G4. --check: made again, the same as the file.

Result (26 December 2026, a Mac, under 1 s): G1 to G4 as expected. 5 cases (3, 5, 3, 8 and 12 calls); the alerts
and their replaces as G1 says; replayed from the file, every alert back; 12.6 kB; --check the same.

Made again with R7a and R7b and a config per case (expected, written 26 December 2026 before this run):
  G5. 7 cases; R1 to R5 as in the first run (the same calls and alerts), each now with its config, the default
      DecisionConfig.
  G6. R7a: pause at 100.0 with no replaces (delay_s 1.0), then asystole at 102.5 with replaces
      {t: 100.0, kind: "pause"} and delay_s 0.0; R7b: pause at 100.0, then asystole at 117.5 with no replaces;
      both with beat_check_pause true in their config, every other field as the default.
  G2 to G4 as before, G3 under 50 kB with the two cases added.
Result (26 December 2026, a Mac, under 1 s): G2 to G6 as expected. 7 cases; R1 to R5 the same alerts and replaces
as in the first run, their configs the default; R7a pause at 100.0 (delay_s 1.0, no replaces), asystole at 102.5
(delay_s 0.0, replaces {t: 100.0, kind: "pause"}); R7b pause at 100.0, asystole at 117.5 (delay_s 0.0, no
replaces); R7a's and R7b's configs differ from the default in beat_check_pause only. Replayed from the file, every
alert back; 22.3 kB; --check the same.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import time
from pathlib import Path

OUT = Path("exports/decision_replaces_golden.json")
GOLDEN = ("R1", "R2", "R3", "R4", "R5", "R7a", "R7b")
PAUSE_ON = {"beat_check_pause": True}             # R7: the pause check on (off in the app)


def cases() -> dict:
    """name -> {"what", "config": DecisionConfig fields that differ from the default, "calls": [(method, args,
    kwargs)]}: R1 to R5, R7a and R7b (module docstring)."""
    import numpy as np

    from ..rules.beat_check import BeatUpdate
    from ..rules.rate_engine import Finding, RateReport

    def rate(*findings):
        return RateReport(bpm=float("nan"), findings=list(findings))

    pause = rate(Finding("pause", "warning", 4.0))
    asy = rate(Finding("asystole", "critical", 7.0))
    s_brady = rate(Finding("extreme_bradycardia", "critical", 35), Finding("sustained_bradycardia", "critical", 35))
    p_brady = rate(Finding("extreme_bradycardia", "critical", 28), Finding("profound_bradycardia", "critical", 28))
    on = {"lead_off": False}

    def rates(reports, t0=0.0, **kw):
        return [("on_rate", (t0 + i * 2.5, r), dict(kw)) for i, r in enumerate(reports)]

    r5 = []
    for i in range(6):
        t = i * 2.5
        r5.append(("on_shockable", (t, 0.9, rate()), {}))
        r5.append(("on_rate", (t, pause if i == 4 else asy if i == 5 else rate()), dict(on)))

    def check_on(t, final):
        return ("on_beat_check", (BeatUpdate(t, np.array([], np.int64), [], final),), {})

    r7a = [check_on(0.0, -1), ("on_rate", (100.0, pause), dict(on)), check_on(101.0, 100 * 250),
           ("on_rate", (102.5, asy), dict(on))]
    r7b = r7a[:3] + rates([pause] * 6, t0=102.5, **on) + [("on_rate", (117.5, asy), dict(on))]
    return {
        "R1": {"what": "pause, asystole, pause in one absence episode", "config": {},
               "calls": rates([pause, asy, pause], 120.0, **on)},
        "R2": {"what": "sustained then profound bradycardia in one brady episode", "config": {},
               "calls": rates([s_brady, s_brady, p_brady, p_brady, s_brady])},
        "R3": {"what": "an asystole with no earlier alert in its episode", "config": {},
               "calls": rates([asy, pause, asy], **on)},
        "R4": {"what": "a pause, the episode ends, then an asystole", "config": {},
               "calls": rates([pause] + [rate()] * 6 + [asy], **on)},
        "R5": {"what": "a pause held back while a VF/VT alert is open, then an asystole", "config": {},
               "calls": r5},
        "R7a": {"what": "pause check on: a pause sent after its check, then an asystole at once",
                "config": dict(PAUSE_ON), "calls": r7a},
        "R7b": {"what": "pause check on: a pause sent, six pauses waiting, then an asystole at once",
                "config": dict(PAUSE_ON), "calls": r7b},
    }


def alert_dict(a) -> dict:
    """An alert with its whole evidence, as plain values (NaN as null)."""
    from .app_golden_v2 import _ser

    return {"t": _ser(a.t), "kind": a.kind, "severity": a.severity, "source": a.source, "detail": a.detail,
            "evidence": _ser(a.evidence)}


def config_dict(cfg) -> dict:
    """A DecisionConfig, every field, as plain values."""
    from .app_golden_v2 import _ser

    return _ser(dataclasses.asdict(cfg))


def config_of(d: dict):
    from ..decision.decision_layer import DecisionConfig

    return DecisionConfig(**{k: tuple(v) if isinstance(v, list) else v for k, v in d.items()})


def make() -> dict:
    """The file's body (module docstring, Format)."""
    from ..decision.decision_layer import DecisionConfig, DecisionLayer
    from .app_golden_v2 import _ser

    out = []
    every = cases()
    for name in GOLDEN:
        cfg = DecisionConfig(**every[name]["config"])
        dl = DecisionLayer(cfg)
        calls = []
        for method, args, kw in every[name]["calls"]:
            got = getattr(dl, method)(*args, **kw) or []
            calls.append([method, _ser(list(args)), _ser(kw), [alert_dict(a) for a in got]])
        out.append({"name": name, "what": every[name]["what"], "config": config_dict(cfg), "calls": calls})
    return {"format": "MUNJI decision layer golden: replaces (task 9)",
            "by": "munji_ai/export/decision_replaces_golden.py", "made": time.strftime("%Y-%m-%d"),
            "reference": "munji_ai/decision/decision_layer.py",
            "config_format": "each case's config: every DecisionConfig field, as plain values (lists for tuples)",
            "calls_format": "[method, args, kwargs, alerts]: args and kwargs as decision_golden_v2.json "
                            "(app_golden_v2.DL_FORMAT); alerts [{t, kind, severity, source, detail, evidence}]",
            "check": "replay every call on a new DecisionLayer with the case's config; each call's alerts must come "
                     "back, evidence included, exactly",
            "cases": out}


def replay_bad(doc: dict) -> list:
    """[(case, call index, method, expected, got)] where a call's alerts differ, replayed from the file (G2)."""
    from ..decision.decision_layer import DecisionLayer
    from .app_golden_v2 import _de

    bad = []
    for case in doc["cases"]:
        dl = DecisionLayer(config_of(case["config"]))
        for i, (method, args, kw, want) in enumerate(case["calls"]):
            a, k = _de(method, args, kw)
            got = json.loads(json.dumps([alert_dict(x) for x in getattr(dl, method)(*a, **k) or []],
                                        allow_nan=False))
            if got != want:
                bad.append((case["name"], i, method, want, got))
    return bad


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="make everything again and compare with the file")
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args(argv)

    doc = json.loads(json.dumps(make(), allow_nan=False))
    if a.check:
        if not a.out.exists():
            print(f"no {a.out}")
            return 1
        old = json.loads(a.out.read_text())
        same = {k: v for k, v in old.items() if k != "made"} == {k: v for k, v in doc.items() if k != "made"}
        bad = replay_bad(old)
        print(f"{a.out}: {'same' if same else 'DIFFERS'}; replayed: "
              + ("every alert back" if not bad else f"{len(bad)} calls differ, first {bad[0][:3]}"))
        return 0 if same and not bad else 1
    for case in doc["cases"]:
        alerts = [(x["t"], x["kind"], x["evidence"].get("replaces")) for c in case["calls"] for x in c[3]]
        print(f"  {case['name']}  {len(case['calls'])} calls  {alerts}")
    bad = replay_bad(doc)
    text = json.dumps(doc, indent=1, allow_nan=False)
    print(f"G2 replayed: {'every alert back' if not bad else f'{len(bad)} calls differ'}; "
          f"G3 {len(text.encode()) / 1e3:.1f} kB")
    if bad:
        return 1
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(text + "\n")
    print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
