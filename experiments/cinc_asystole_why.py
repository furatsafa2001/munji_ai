"""Why the app today raises only 6 of CinC 2015's 21 true asystole alarms: of the 15 it does not raise, how many are
quiet gaps of 4 to 6 s (the Challenge calls asystole 4 s, the app over 6 s: missed by design) and how many are missed
another way; and on each, whether a pause warning goes out. Each one drawn for a person to look at.

    python experiments/cinc_asystole_why.py

Why. In every detector evaluation since 6 Dec 2026 the app today (now_p) raised 6 of the 21 true asystole alarms of
CinC 2015 they run on (template_guard_eval.cinc_job; raised: a window before the alarm holds an asystole,
eval_rules_challenge2015.ALARMS). The Challenge calls asystole no QRS for 4 s; the app calls it a quiet gap over 6 s
(config.ASYSTOLE_CRITICAL_SEC, 2018 ESC) and sends a pause warning over 3 s (config.PAUSE_WARNING_SEC). True alarms
between the two lines are missed by design (eval_rules_challenge2015's docstring), but how many of the 15 are that
was never counted. Which line the app keeps is for the team and the client to decide; this counts what it changes.

What it runs (the app is not changed): now_p as the evaluations run it on CinC (template_guard_eval.cinc_job): the
record's 300 s up to the alarm on the model path; the P wave, QRS template and size learnt from them; the quality
gate and the beat model on them; the rate engine on the 40 s windows every 2.5 s from 50 s before the alarm
(eval_rules_challenge2015.LOOKBACK_SEC: their ends in the last 10 s, where the Challenge puts the event's onset), on
the lead the evaluations read (eval_rules_challenge2015's lead order, chest leads first), the beat model check after
it. Every true asystole alarm they run on: no sample missing in the 50 s before the alarm. In each window it keeps
what the engine saw: the beats it counted, its longest quiet gap and where, its longest gap that is not quiet (0.5 mV
or more inside it after the trims, rate_engine.long_gaps: unreadable), whether the trace was digitally flat, and its
findings before and after the check. Per alarm:
    raised: a window's report after the check holds an asystole, as the evaluations count it;
    pause sent: one holds a pause (eval_rules_challenge2015.NOTIFIED: what reaches the caregiver for an asystole);
    after the alarm: in the long records (their names end in l), the windows go on to
        eval_rules_challenge2015.AFTER_SEC (30 s) past the alarm, the same P wave and template: when an asystole is
        first found, if it is;
    the other ECG leads: each run the same on its own, its own P wave and template learnt, without the beat model
        check (that runs on the lead read only): the leads with an asystole or a pause.
Its reason, the first of these that holds (fixed before looking), from the windows before the alarm:
    1. "a quiet gap of 4 to 6 s": the longest quiet gap is 4 s or more: under the app's line (an asystole is over
       6 s), at or over the Challenge's, missed by design;
    2. "a quiet gap of 3 to 4 s": a pause, under both lines (the Challenge's event can start in the last seconds, so
       the gap can still be growing at the alarm);
    3. "a gap over 3 s, not quiet": no quiet gap over 3 s, but a gap over 3 s with 0.5 mV or more inside it (a T wave
       past the trim, noise, P waves): unreadable, so no finding;
    4. "beats counted inside": no gap over 3 s: the engine counted waves where the experts saw no QRS.
    (0. "a quiet gap over 6 s, not raised" is a fault of this script: an asystole is raised whenever there is one.)
Expected (written before looking): reason 1 for most of the 15 (8 to 11), a pause sent on each, and most of those in
long records raised within 5 s after the alarm; reason 3 for 1 to 3 (a203l among them: the T wave of its last beat,
about 1.4 mV, reaches past the 0.45 s trim, as real_check found on 7 Dec); reason 4 for 1 to 4; reason 2 for 0 to 2;
an asystole on another lead for 1 to 4.

Reported: per alarm, the lead read, raised, its reason, the longest quiet gap (s, where, whether it is still open at
the window's end), the longest gap not quiet, pause sent, after the alarm, the other leads, template and P wave
learnt; the counts by reason; how many of the 15 a line of 4 s would raise (their longest quiet gap 4 s or more). Not
counted here: what a line of 4 s costs in false alarms. Drawn: every alarm not raised, the last SHOWN_BEFORE_SEC
before it and, in the long records, SHOWN_AFTER_SEC past it on the lead read, the beats now_p counted, its longest
quiet gap shaded, its longest gap not quiet shaded apart, the first other ECG lead under it.

Reads the CinC 2015 training records (--cinc, as detector_compare); writes
checkpoints/cinc_asystole_why/cinc_asystole_why.json and its pictures (--out).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import beat_check_eval as BC  # noqa: E402
import carry_fix_eval as CF  # noqa: E402
import detector_compare as D  # noqa: E402
import template_guard_eval as TG  # noqa: E402

from munji_ai import config as C  # noqa: E402
from munji_ai.eval import eval_rules_challenge2015 as CE  # noqa: E402

FS = C.TARGET_FS
OURS, CHECK = BC.OURS, BC.CHECK
VERSION = TG.BASE                                          # now_p, the app today
EVALUATIONS = (6, 21)                                      # raised of run on, every detector evaluation since 6 Dec
CHALLENGE_SEC = 4.0                                        # the Challenge's asystole (eval_rules_challenge2015)
REASONS = ("a quiet gap over 6 s, not raised", "a quiet gap of 4 to 6 s", "a quiet gap of 3 to 4 s",
           "a gap over 3 s, not quiet", "beats counted inside")
SHOWN_BEFORE_SEC = 20.0                                    # ours: the picture, before the alarm
SHOWN_AFTER_SEC = 10.0                                     # ours: and past it, in the long records
PER_PAGE = 5                                               # ours
OUT = Path("checkpoints/cinc_asystole_why")
OUT_FILE = "cinc_asystole_why.json"
PIC_DIR = "pictures"


# ------------------------------------------------------------------ what the engine saw
def lead_signal(rec, ch: int, upto_sec: float):
    """(the lead on the model path, its valid samples) up to upto_sec into the record, as
    template_guard_eval.cinc_job reads it; None when it is shorter or misses a sample in the 50 s before the alarm
    or after it."""
    from munji_ai.data.preprocess import model_path

    fs = int(round(rec.fs))
    raw = np.asarray(rec.p_signal[:int(upto_sec * fs), ch], float)
    last = raw[int((D.CINC_BEFORE_SEC - CE.LOOKBACK_SEC) * fs):]
    if raw.size < int(upto_sec * fs) or np.isnan(last).any():
        return None
    x = model_path(np.nan_to_num(raw), fs)
    valid = ~np.isnan(raw)
    if len(x) != len(raw):                                   # resampled: the gaps scaled with it
        valid = valid[np.minimum((np.arange(len(x)) * len(raw) // len(x)), len(raw) - 1)]
    return x, valid


def windows(x, bm, covered, pw, tpl, ends_after: float | None = None) -> list:
    """now_p's reports on template_guard_eval.cinc_job's windows (from LOOKBACK_SEC before the alarm, every stride
    while a whole window fits), each as the engine saw it (samples of x); with ends_after, only the windows ending
    after it (s)."""
    from munji_ai.rules import rate_engine as R

    win, step = int(C.RULES_WINDOW_SEC * FS), int(C.RULES_STRIDE_SEC * FS)
    lo = int((D.CINC_BEFORE_SEC - CE.LOOKBACK_SEC) * FS)
    out = []
    for s in range(lo, len(x) - win + 1, step):
        end = (s + win) / FS
        if ends_after is not None and end <= ends_after:
            continue
        whole = bool(covered[s:s + win].all())
        reps, _ = CF.reports(x[s:s + win], bm[(bm >= s) & (bm < s + win)] - s, whole, None, step, pw, tpl)
        o = reps[OURS]
        loud = [(a, b) for a, b, quiet, _, _ in R.long_gaps(x[s:s + win], o.peaks, FS) if not quiet]
        a, b = max(loud, key=lambda g: g[1] - g[0]) if loud else (None, None)
        out.append({"end": end, "kinds": sorted(o.kinds()), "checked": sorted(reps[CHECK].kinds()),
                    "quiet_gap": float(o.longest_gap_sec) if (o.gap_at or o.flat) else 0.0,
                    "quiet_at": [s + int(o.gap_at[0]), s + int(o.gap_at[1])] if o.gap_at else None,
                    "not_quiet": float(o.unreadable_gap_sec),
                    "not_quiet_at": None if a is None else [s + int(a), s + int(b)], "flat": bool(o.flat),
                    "beats": [int(s + p) for p in o.peaks], "open_at_end": bool(o.gap_at)
                    and int(o.gap_at[1]) >= win - 1})
    return out


def reason_of(quiet: float, not_quiet: float) -> str:
    """The first reason that holds (docstring)."""
    if quiet > C.ASYSTOLE_CRITICAL_SEC:
        return REASONS[0]
    if quiet >= CHALLENGE_SEC:
        return REASONS[1]
    if quiet > C.PAUSE_WARNING_SEC:
        return REASONS[2]
    if not_quiet > C.PAUSE_WARNING_SEC:
        return REASONS[3]
    return REASONS[4]


def summary(before: list, after: list | None) -> dict:
    """An alarm's answers from its windows before the alarm (and after it)."""
    q = max(before, key=lambda w: w["quiet_gap"])
    u = max(before, key=lambda w: w["not_quiet"])
    raised = any("asystole" in w["checked"] for w in before)
    return {"raised": raised, "pause_sent": any("pause" in w["checked"] for w in before),
            "reason": None if raised else reason_of(q["quiet_gap"], u["not_quiet"]),
            "quiet_gap": q["quiet_gap"], "quiet_at_sec": None if q["quiet_at"] is None else
            [q["quiet_at"][0] / FS, q["quiet_at"][1] / FS], "quiet_window_end": q["end"],
            "open_at_end": q["open_at_end"], "not_quiet": u["not_quiet"],
            "not_quiet_at_sec": None if u["not_quiet_at"] is None else [u["not_quiet_at"][0] / FS,
                                                                        u["not_quiet_at"][1] / FS],
            "flat": any(w["flat"] for w in before),
            "after_run": after is not None,
            "after": next((w["end"] for w in after or [] if "asystole" in w["checked"]), None),
            "after_pause": next((w["end"] for w in after or [] if "pause" in w["checked"]), None)}


def picture(x, before: list, xa, after: list | None, other) -> dict:
    """What draw needs for one alarm: the lead read from SHOWN_BEFORE_SEC before the alarm (to SHOWN_AFTER_SEC past
    it when it was run on), the beats now_p counted (before the alarm, in its last window; past it, in the window
    ending SHOWN_AFTER_SEC past it or the last one), the gaps of summary, the other lead."""
    t0 = D.CINC_BEFORE_SEC - SHOWN_BEFORE_SEC
    a, b = int(t0 * FS), int(D.CINC_BEFORE_SEC * FS)
    y = list(np.asarray(x[a:b], float))
    beats = [p / FS for p in before[-1]["beats"] if a <= p < b]
    if xa is not None and after:
        c = int((D.CINC_BEFORE_SEC + SHOWN_AFTER_SEC) * FS)
        y += list(np.asarray(xa[b:c], float))
        last = next((w for w in after if w["end"] >= D.CINC_BEFORE_SEC + SHOWN_AFTER_SEC), after[-1])
        beats += [p / FS for p in last["beats"] if b <= p < c]
    s = summary(before, after)
    return {"start_sec": t0, "x": [round(v, 4) for v in y], "beats_sec": beats, "quiet_at": s["quiet_at_sec"],
            "not_quiet_at": s["not_quiet_at_sec"],
            "other": None if other is None else {"lead": other[0], "x": [round(float(v), 4) for v in other[1][a:b]]}}


def alarm_job(path, gate_ckpt, model) -> tuple:
    """(record, its answers or None, why not): one CinC record, now_p as template_guard_eval.cinc_job runs it, its
    windows before the alarm, after it in a long record, and on the other ECG leads (docstring)."""
    import wfdb

    path = Path(path)
    try:
        rec = wfdb.rdrecord(str(path.with_suffix("")))
        kind, label = CE._alarm(rec.comments or [])
        if kind != "asystole" or label is not True:
            return path.stem, None, "not a true asystole alarm"
        ch = CE._pick_lead(rec.sig_name)
        if ch is None:
            return path.stem, None, "no ECG lead"
        got = lead_signal(rec, ch, D.CINC_BEFORE_SEC)
        if got is None:
            return path.stem, None, "no signal in the 50 s before the alarm"
        x, valid = got
        tpl, wide, pw = CF.learnt(x)                         # learnt as cinc_job learns them, the switches as imported
        p5 = BC.RG.gate_blocks(gate_ckpt, x)
        bm, covered, errors = BC.beat_model_beats(x, p5, valid, model)
        errors = list(errors)
        xa, after, ext = None, None, None
        if path.stem.lower().endswith("l"):
            ext = lead_signal(rec, ch, D.CINC_BEFORE_SEC + CE.AFTER_SEC)
            if ext is not None:
                xa, va = ext
                bma, cova, ea = BC.beat_model_beats(xa, BC.RG.gate_blocks(gate_ckpt, xa), va, model)
                errors += list(ea)
        leads = []
        for ch2, nm in enumerate(rec.sig_name):
            g2 = None if ch2 == ch or nm.upper() not in CE.ECG_NAMES else lead_signal(rec, ch2, D.CINC_BEFORE_SEC)
            if g2 is not None:
                t2, _, p2 = CF.learnt(g2[0])
                leads.append((nm, g2[0], t2, p2))
        others = {}
        TG.set_version(VERSION)
        try:
            before = windows(x, bm, covered, pw, tpl)
            if xa is not None:
                after = windows(xa, bma, cova, pw, tpl, ends_after=D.CINC_BEFORE_SEC)
            for nm, x2, t2, p2 in leads:
                w2 = windows(x2, np.zeros(0, np.int64), np.zeros(len(x2), bool), p2, t2)
                others[nm] = {"asystole": any("asystole" in w["kinds"] for w in w2),
                              "pause": any("pause" in w["kinds"] for w in w2),
                              "quiet_gap": max(w["quiet_gap"] for w in w2)}
        finally:
            TG.restore()
        first = (leads[0][0], leads[0][1]) if leads else None
        out = summary(before, after)
        out.update(lead=rec.sig_name[ch], others=others, errors=len(errors), template=tpl is not None,
                   p_wave=pw is not None, windows=[{k: v for k, v in w.items() if k != "beats"} for w in before],
                   picture=picture(x, before, xa, after, first))
        return path.stem, out, ""
    except Exception as e:                                       # named, the others go on
        return path.stem, None, f"{type(e).__name__}: {e}"


# ------------------------------------------------------------------ reported
def gap_text(r: dict) -> str:
    if r["flat"]:
        return "a flat trace"
    if not r["quiet_at_sec"]:
        return "no quiet gap over 3 s"
    a, b = r["quiet_at_sec"]
    return (f"quiet {r['quiet_gap']:.1f} s ({a:.1f} to {b:.1f} s"
            + (", still open at the window's end" if r["open_at_end"] else "") + ")")


def report(per: dict, notes: list) -> list:
    """The lines printed and kept (docstring)."""
    rows = sorted(per.items())
    missed = [(n, r) for n, r in rows if not r["raised"]]
    lines = [f"CinC 2015 true asystole alarms run on: {len(rows)}; now_p raises {len(rows) - len(missed)} (the "
             f"evaluations: {EVALUATIONS[0]} of {EVALUATIONS[1]})"]
    if notes:
        lines.append(f"  left out, as the evaluations leave them out: {len(notes)} ({'; '.join(notes)})")
    lines.append(f"Not raised: {len(missed)}, by reason (the first that holds, fixed before looking):")
    for reason in REASONS:
        got = [n for n, r in missed if r["reason"] == reason]
        lines.append(f"  {reason}: {len(got)}" + (f" ({', '.join(got)})" if got else ""))
    lines.append(f"  a pause sent on {sum(r['pause_sent'] for _, r in missed)} of the {len(missed)}; on "
                 f"{sum(r['pause_sent'] for _, r in missed if r['reason'] == REASONS[1])} of the "
                 f"{sum(r['reason'] == REASONS[1] for _, r in missed)} of reason 1")
    four = [n for n, r in missed if r["quiet_gap"] >= CHALLENGE_SEC]
    lines.append(f"  a line of 4 s would raise {len(four)} of the {len(missed)} (their longest quiet gap 4 s or "
                 "more); what it would cost in false alarms is not counted here")
    run = [(n, r) for n, r in missed if r["after_run"]]
    soon = [r["after"] - D.CINC_BEFORE_SEC for _, r in run if r["after"] is not None]
    lines.append(f"  long records run past the alarm: {len(run)}; an asystole found in {len(soon)}"
                 + (f", {min(soon):.1f} to {max(soon):.1f} s past it" if soon else ""))
    other = [n for n, r in missed if any(v["asystole"] for v in r["others"].values())]
    lines.append(f"  an asystole on another ECG lead: {len(other)}" + (f" ({', '.join(other)})" if other else ""))
    lines.append("Each alarm not raised (lead read: reason; the longest quiet gap; the longest not quiet; pause sent; "
                 "past the alarm; other leads; template and P wave learnt):")
    for n, r in missed:
        past = ("not run (a short record)" if not r["after_run"] else
                f"asystole at {r['after'] - D.CINC_BEFORE_SEC:.1f} s past it" if r["after"] is not None
                else "no asystole in 30 s")
        oth = ", ".join(f"{k} {'asystole' if v['asystole'] else 'pause' if v['pause'] else 'none'} "
                        f"({v['quiet_gap']:.1f} s)" for k, v in r["others"].items()) or "none"
        lines.append(f"  {n} ({r['lead']}): {r['reason']}; {gap_text(r)}; not quiet {r['not_quiet']:.1f} s; pause "
                     f"{'sent' if r['pause_sent'] else 'NOT SENT'}; {past}; other leads {oth}; "
                     f"{'template' if r['template'] else 'no template'}, {'P wave' if r['p_wave'] else 'no P wave'}"
                     + (f"; {r['errors']} beat model errors" if r["errors"] else ""))
    lines.append("Raised: " + "; ".join(f"{n} ({r['lead']}, {gap_text(r)})" for n, r in rows if r["raised"]))
    return lines


def draw(rows: list, out: Path) -> list:
    """PER_PAGE alarms to a file: the lead read, the beats now_p counted above it, its longest quiet gap shaded grey,
    its longest gap not quiet shaded orange, the alarm as a red line, the first other ECG lead under it in grey."""
    if not rows:
        return []
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    colours = {"trace": "#333333", "other": "#999999", "beat": "#E69F00", "quiet": "#DDDDDD", "loud": "#F6D9B3",
               "alarm": "#CC0000"}
    handles = [Line2D([], [], color=colours["trace"], lw=1), Line2D([], [], color=colours["other"], lw=1),
               Line2D([], [], color=colours["beat"], lw=2), Patch(color=colours["quiet"]),
               Patch(color=colours["loud"]), Line2D([], [], color=colours["alarm"], lw=1, ls="--")]
    names = ["the lead read", "another ECG lead", "beats now_p counted", "its longest quiet gap",
             "its longest gap not quiet", "the alarm"]
    out.mkdir(parents=True, exist_ok=True)
    files = []
    for page in range(0, len(rows), PER_PAGE):
        part = rows[page:page + PER_PAGE]
        tall = 2.6 * len(part) + 0.7
        fig, axes = plt.subplots(len(part), 1, figsize=(15, tall), squeeze=False)
        for ax, (name, r) in zip(axes[:, 0], part):
            p = r["picture"]
            x = np.asarray(p["x"], float)
            t = p["start_sec"] + np.arange(len(x)) / FS
            ax.plot(t, x, color=colours["trace"], lw=0.7)
            top, bot = float(np.max(x)), float(np.min(x))
            h = max(top - bot, 1e-6)
            if p["other"]:
                y = np.asarray(p["other"]["x"], float)
                y = y - float(np.max(y)) + bot - 0.1 * h
                ax.plot(t[:len(y)], y, color=colours["other"], lw=0.6)
                ax.text(t[0], float(np.max(y)), f" {p['other']['lead']}", fontsize=7, color=colours["other"],
                        va="bottom")
                bot = float(np.min(y))
            for span, c in ((p["quiet_at"], colours["quiet"]), (p["not_quiet_at"], colours["loud"])):
                if span:
                    ax.axvspan(span[0], span[1], color=c, zorder=0)
            ax.vlines(p["beats_sec"], top + 0.05 * h, top + 0.15 * h, color=colours["beat"], lw=1.4)
            ax.axvline(D.CINC_BEFORE_SEC, color=colours["alarm"], lw=1, ls="--")
            ax.set_xlim(t[0], max(float(t[-1]), D.CINC_BEFORE_SEC) + 0.2)      # the alarm in view
            ax.set_ylim(bot - 0.05 * (top - bot), top + 0.2 * h)
            ax.set_ylabel("mV", fontsize=8)
            ax.tick_params(labelsize=7)
            ax.set_title(f"{name} ({r['lead']}): {r['reason']}; {gap_text(r)}; not quiet {r['not_quiet']:.1f} s; "
                         f"pause {'sent' if r['pause_sent'] else 'NOT SENT'}", fontsize=8, loc="left")
        axes[-1, 0].set_xlabel("s in the record (the alarm at 300 s)", fontsize=8)
        fig.legend(handles, names, loc="upper center", ncol=len(names), frameon=False, fontsize=8)
        fig.tight_layout(rect=(0, 0, 1, 1 - 0.7 / tall))
        f = out / f"page_{page // PER_PAGE + 1}.png"
        fig.savefig(f, dpi=110)
        plt.close(fig)
        files.append(str(f))
    return files


# ------------------------------------------------------------------ running
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cinc", type=Path, default=D.CINC_DIR,
                    help="the folder CinC 2015's training.zip is unpacked in (its .hea files are found inside)")
    ap.add_argument("--gate-ckpt", type=Path, default=Path("checkpoints/quality_gate.pt"))
    ap.add_argument("--beat-ckpt", type=Path, default=BC.BEAT_CKPT)
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args(argv)

    recs = [p for p in D.cinc_records(a.cinc) if p.stem[:1].lower() == "a"]
    if not recs:
        print(f"no CinC 2015 asystole records in {a.cinc}. Once:\n  mkdir -p {a.cinc} && curl -L -o "
              f"{a.cinc / 'training.zip'} {D.CINC_URL}\n  unzip -q {a.cinc / 'training.zip'} -d {a.cinc}")
        return 1
    for p, what in ((a.gate_ckpt, "quality gate"), (a.beat_ckpt, "beat model")):
        if not p.exists():
            print(f"no {what} at {p}")
            return 1
    t0 = time.time()
    model = BC.segmenter(a.beat_ckpt)
    per, notes, kinds = {}, [], Counter()
    for i, p in enumerate(recs):
        name, r, note = alarm_job(p, a.gate_ckpt, model)
        kinds[note or "run"] += 1
        if r is not None:
            per[name] = r
            print(f"  {name}: {'raised' if r['raised'] else r['reason']}  {time.time() - t0:.0f} s", flush=True)
        elif note != "not a true asystole alarm":
            notes.append(f"{name}: {note}")
    lines = report(per, notes)
    print("\nWHY NOW_P RAISES FEW OF CINC 2015'S TRUE ASYSTOLE ALARMS\n" + "\n".join(lines))
    a.out.mkdir(parents=True, exist_ok=True)
    path = a.out / OUT_FILE
    result = {"lines": lines, "records": {n: {k: v for k, v in r.items() if k != "picture"} for n, r in per.items()},
              "notes": notes, "asystole_records": dict(kinds), "pictures": []}
    path.write_text(json.dumps(result, indent=1, default=float))           # kept even if the drawing fails
    result["pictures"] = draw([(n, r) for n, r in sorted(per.items()) if not r["raised"]], a.out / PIC_DIR)
    path.write_text(json.dumps(result, indent=1, default=float))
    print(f"\n{time.time() - t0:.0f} s; results in {path}; pictures: {', '.join(result['pictures']) or 'none'}",
          flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
