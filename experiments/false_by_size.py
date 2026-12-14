"""How many false rate alerts a day the app sends, by the patient's patch-on QRS size: do patients whose signal is a
normal size get 3 or fewer a day? It reads a finished run's results only: it runs nothing and changes nothing.

    python experiments/false_by_size.py

Why. The aim asked for (11 Dec 2026) is 2 to 3 false alerts a day. On the 300 new Icentia11k patients of
gap_search_eval.py (9 Dec 2026) the app sent 91.7 a day. Earlier runs found most false alerts come from patients
with a small QRS: 538 of now_p's 799 false alerts from the 70 patients under 0.5 mV (carry_final_eval.py), and 5
patients made 27% of the false brady and pause alerts the beat model check leaves (alerts_left.py). If patients with a
normal-size QRS are at the aim already, the biggest lever is the signal itself (a patch-on check of the QRS size that
asks to re-stick the patch), not more rules.

The data. checkpoints/gap_search/gap_search_eval.json, its version now_p with the beat model check: the app on 9 Dec
2026 (the gate as deployed, leads on, the P-wave check), before the tachycardia check of 10 Dec. Every record it ran
from the new Icentia11k patients, EDB and Fantasia (train and val records; no test split); not its "seen" patients,
chosen for being hard, and not CinC 2015, alarms rather than recordings. A false alert is one with no labelled alert
of its family within 30 s (eval_rules_holter.MATCH_SEC), as that run counted it. Each record's group is the one that
run stored from the QRS size it learnt at patch-on (template_pairs.patient_qrs_mv): under 0.5 mV
(config.SMALL_QRS_MV: EC13's heart rate meters count QRS of 0.5 to 5 mV), 0.5 mV or more, or no template learnt.

Measured, per source and per group: records, hours, false alerts a day (all false alerts over all hours, by family),
the records with no false alert, and the share the 5 worst records make; the share of each source's false alerts
from patients under 0.5 mV; and the 10 worst records at 0.5 mV or more. A record is about an hour (Icentia11k), so
one false alert in it reads as about 20 a day: the records with none say more than a per-record rate.

Expected (written before the run):
  - Icentia11k, 0.5 mV or more: 20 to 45 a day (on carry_final_eval.py's patients those at 0.5 mV or more or with
    no template made 261 false alerts, about 25 a day; gap_search_eval.py's patients ran higher overall).
  - EDB: 3 to 5 a day (3.71 with the beat model check in beat_check_level.py, before the P-wave check).
  - Fantasia: under 3 a day.
  So the aim holds on clean recordings but not on Icentia11k patients with a normal-size QRS.

What follows (fixed before running):
  - Icentia11k at 0.5 mV or more at 3 a day or fewer: the signal size is the lever. Next: a patch-on check of the
    QRS size that asks to re-stick the patch.
  - otherwise: the signal size alone will not reach the aim. Next: what makes the false alerts of the patients with a
    normal-size QRS, before choosing a fix.

Writes checkpoints/false_by_size/false_by_size.json.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from munji_ai import config as C  # noqa: E402

RESULTS = Path("checkpoints/gap_search/gap_search_eval.json")
OUT = Path("checkpoints/false_by_size")
OUT_FILE = "false_by_size.json"
VERSION = "now_p"                 # gap_search_eval.BASE: the app on 9 Dec 2026
CHECK = "beat_check"              # beat_check_eval.CHECK: with the beat model check
SMALL = C.SMALL_QRS_MV
SOURCES = (("icentia_new", "Icentia11k, new patients"), ("edb", "EDB"), ("fantasia", "Fantasia"))
GROUPS = (("over", f"QRS {SMALL} mV or more"), ("under", f"QRS under {SMALL} mV"), ("none", "no template"))
FAMILIES = (("absence", "pause"), ("brady", "brady"), ("tachy", "tachy"))
AIM = 3.0                         # false alerts a day: the aim asked for, 2 to 3
WORST = 5
LISTED = 10


def group_of(r: dict) -> str:
    """The group the run stored; from its size when it stored none."""
    g = r.get("group")
    if g in ("over", "under", "none"):
        return g
    s = r.get("size_mv")
    if s is None or not s == s:                                  # None or NaN
        return "none"
    return "under" if s < SMALL else "over"


def false_of(r: dict) -> dict:
    return dict(r[VERSION][CHECK]["false"])


def tally(recs: dict) -> dict:
    """Records, hours, false alerts (a day, by family), the records with none, and the WORST records' share."""
    hours = float(sum(r["hours"] for r in recs.values()))
    fam = Counter()
    for r in recs.values():
        fam.update(false_of(r))
    n = int(sum(fam.values()))
    each = sorted(((sum(false_of(r).values()), k) for k, r in recs.items()), key=lambda p: (-p[0], p[1]))
    day = 24.0 / hours if hours else float("nan")
    return {"records": len(recs), "hours": hours, "false": n, "per_day": n * day,
            "by_family": {f: int(fam.get(f, 0)) for f, _ in FAMILIES},
            "by_family_per_day": {f: fam.get(f, 0) * day for f, _ in FAMILIES},
            "no_false": sum(1 for f, _ in each if f == 0),
            "worst_share": sum(f for f, _ in each[:WORST]) / n if n else float("nan"),
            "worst": [{"record": k, "false": int(f), "hours": float(recs[k]["hours"]),
                       "size_mv": recs[k].get("size_mv")} for f, k in each[:LISTED] if f]}


def measure(records: dict) -> dict:
    """Per source: every record, and each group; and every source's records at 0.5 mV or more together."""
    out = {}
    over_all = {}
    for tag, _ in SOURCES:
        recs = {k: r for k, r in records.items() if k.startswith(tag + "/")}
        if not recs:
            continue
        o = {"all": tally(recs)}
        for g, _ in GROUPS:
            o[g] = tally({k: r for k, r in recs.items() if group_of(r) == g})
        n = o["all"]["false"]
        o["under_share"] = o["under"]["false"] / n if n else float("nan")
        out[tag] = o
        over_all.update({k: r for k, r in recs.items() if group_of(r) == "over"})
    out["over_all"] = tally(over_all)
    return out


def verdict(m: dict) -> str:
    v = m.get("icentia_new", {}).get("over", {}).get("per_day", float("nan"))
    if not v == v:
        return "no Icentia11k record at 0.5 mV or more: nothing to judge"
    if v <= AIM:
        return ("patients with a normal-size QRS are at the aim: the signal size is the lever. Next: a patch-on check "
                "of the QRS size that asks to re-stick the patch")
    return ("patients with a normal-size QRS are above the aim too: the signal size alone will not reach it. Next: "
            "what makes their false alerts, before choosing a fix")


def text(t: dict) -> str:
    if not t["records"]:
        return "no records"
    fams = ", ".join(f"{name} {t['by_family_per_day'][f]:.1f}" for f, name in FAMILIES)
    share = "" if not t["false"] else f"; the worst {WORST} make {100 * t['worst_share']:.0f}%"
    return (f"{t['records']} records, {t['hours']:.0f} h: {t['per_day']:.1f} a day ({fams}); "
            f"{t['no_false']} records with none{share}")


def lines_of(m: dict) -> list:
    lines = []
    for tag, label in SOURCES:
        if tag not in m:
            continue
        o = m[tag]
        lines.append(f"{label}, all: {text(o['all'])}")
        for g, glabel in GROUPS:
            lines.append(f"  {glabel}: {text(o[g])}")
        if o["all"]["false"]:
            lines.append(f"  from patients under {SMALL} mV: {100 * o['under_share']:.0f}% of the false alerts")
    lines.append(f"Every source, QRS {SMALL} mV or more: {text(m['over_all'])}")
    worst = m["over_all"]["worst"]
    if worst:
        lines.append(f"The worst records at {SMALL} mV or more: " + "; ".join(
            f"{w['record']} {w['false']} in {w['hours']:.1f} h (QRS {w['size_mv']:.2f} mV)" for w in worst))
    lines.append("expected (before the run): Icentia11k at 0.5 mV or more 20 to 45 a day; EDB 3 to 5; Fantasia "
                 "under 3")
    lines.append("-> " + verdict(m))
    return lines


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=Path, default=RESULTS, help="gap_search_eval.py's results file")
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args(argv)
    if not a.results.exists():
        print(f"no {a.results}. It comes from:\n  python experiments/gap_search_eval.py")
        return 1
    records = json.loads(a.results.read_text()).get("records", {})
    mine = {k: r for k, r in records.items() if k.split("/", 1)[0] in dict(SOURCES)}
    if not mine:
        print(f"no Icentia11k, EDB or Fantasia record in {a.results}")
        return 1
    if any(VERSION not in r or CHECK not in r[VERSION] for r in mine.values()):
        print(f"{a.results} has no {VERSION} with {CHECK} for every record: not the run this reads")
        return 1
    m = measure(mine)
    lines = lines_of(m)
    print("FALSE RATE ALERTS A DAY BY PATCH-ON QRS SIZE (the app on 9 Dec 2026, with the beat model check)\n"
          + "\n".join(lines))
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / OUT_FILE).write_text(json.dumps({"lines": lines, "verdict": verdict(m), "measured": m,
                                              "results": str(a.results)}, indent=1, default=float))
    print(f"\nresults in {a.out / OUT_FILE}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
