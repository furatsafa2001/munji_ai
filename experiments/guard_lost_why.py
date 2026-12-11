"""Why the template guard did not keep the real pauses carry_a lost in two new patients (template_guard_eval.py's
carry_g).

    python experiments/guard_lost_why.py

Why. template_guard_eval.py (7 Dec 2026) failed. On 300 new Icentia11k patients, carry_g (the memory that goes on,
with the QRS shape check, while the patch-on template stands for the patient's beats; qrs_detect.TEMPLATE_GUARD) cut
false alerts per 24 h from 97.40 to 79.85 (95% interval of the cut 11.11 to 24.13) and kept every real alert of the
three patients looked at before, but matched fewer real labelled absences than now_p in p02756_s00 (patch-on QRS
0.18 mV) and p04491_s00 (0.47 mV), the same two carry_a lost. This finds each of those alerts again, says whether the
guard had called the template stale there, and shows what the detector did differently. It changes nothing and
judges nothing: any change it suggests is judged again on patients nobody has looked at.

The expected answer, set before looking, for each lost alert, in the window of now_p's alert: the cause
carry_fix_lost_why.py found on 7 Dec for carry_a, with the template still standing:
  a. the guard had not called the template stale: carry_g ran the window with the template and the memory;
  b. carry_g counted nothing inside now_p's gap;
  c. it missed a beat now_p counted in the window, turned down by the shape check;
  d. it found no pause or asystole in the window.

What it does:
  1. From template_guard_eval.json: the records where carry_g matched fewer real labelled alerts than now_p (bar D);
     and the CinC 2015 records whose true alarm now_p raised with the beat model check and carry_g did not (none in
     the run of 7 Dec: named if any, not explained).
  2. Each record again, now_p and carry_g, as template_guard_eval.py ran them, keeping for each window whether carry_g
     had the template (and the guard's checks then: how many, how many not alike), the memory it started from, and
     what each version found (the findings, the longest quiet gap, the longest unreadable one).
  3. For each lost alert (a real labelled alert, by real_check's verdict, an alert of now_p matched and none of carry_g
     did), in the window of now_p's alert:
       - the guard's verdict, and since when it stood;
       - with the template: carry_lost_why.explain with carry_g's detector and the memory it was handed: the waves
         carry_g counted inside now_p's gap, and the beats now_p counted and carry_g did not, each with the line that
         turned it down in carry_g (shape check, P-wave check, size rule, ...), its correlation with the template and
         its label; those within JUST_BEFORE_SEC of now_p's gap counted apart;
       - without it: the window is now_p's (no memory, no template), so what each window found in the DIFFER_SEC
         before is compared, where the two versions' findings differ;
       - what each version found in the window; the window's and the record's normal labelled beats against the
         template; the parts of the expected answer.
  4. For each record: the share of carry_g's windows run without the template.
  5. A picture of each lost alert's window, as carry_lost_why.py draws them: now is now_p, carry is carry_g (both
     checked).

Reads checkpoints/template_guard/template_guard_eval.json and the same records; writes
checkpoints/template_guard/guard_lost_why.json and checkpoints/template_guard/guard_lost_why/lost_N.png. Runs the gate
and the beat model on the records with a lost alert only.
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
import beat_check_more as BM  # noqa: E402
import carry_fix_eval as CF  # noqa: E402
import carry_fix_lost_why as CFL  # noqa: E402
import carry_lost_why as CW  # noqa: E402
import lost_alerts_why as LW  # noqa: E402
import memory_carry_eval as E  # noqa: E402
import missed_beats_why as MW  # noqa: E402
import p_wave_lost_why as PWL  # noqa: E402
import real_recount as RR  # noqa: E402
import template_guard_eval as G  # noqa: E402

from munji_ai import config as C  # noqa: E402
from munji_ai.rules import beat_match as BMT  # noqa: E402

FS = C.TARGET_FS
WIN, STEP = CW.WIN, CW.STEP
OURS, CHECK = G.OURS, G.CHECK
NOW, GUARDED = G.BASE, "carry_g"
FAMILIES = G.FAMILIES
ALIKE_C = BMT.ALIKE_C
ABSENCE = {"pause", "asystole"}
SHAPE = {"search-back: shape", "relearn: shape"}
PWAVE = {"P wave", "search-back: P wave", "relearn: P wave"}
DS_OF = {**CW.DS_OF, "icentia_seen": "icentia11k"}
DIFFER_SEC = 60.0                       # the windows before a lost alert whose findings are compared
JUST_BEFORE_SEC = 5.0                   # a missed beat this near now_p's gap, before or after it, is counted apart
PARTS = {"a": "the guard had not called the template stale: carry_g ran the window with it and the memory",
         "b": "carry_g counted nothing inside now_p's gap",
         "c": "carry_g missed a beat now_p counted in the window, turned down by the shape check",
         "d": "carry_g found no pause or asystole in the window"}
OUT_FILE = "guard_lost_why.json"
PIC_DIR = "guard_lost_why"
_r, _f = CFL._r, CFL._f


# ------------------------------------------------------------------ which alerts were lost (pure)
def lost_from_verdict(js: dict) -> tuple:
    """([(record key, the families carry_g matched fewer real labelled alerts of)], [CinC record names whose true
    alarm now_p raised with the beat model check and carry_g did not]), from template_guard_eval.json; the patients
    looked at already included."""
    recs, cinc = [], []
    for key, r in sorted(js.get("records", {}).items()):
        if key.startswith("cinc/"):
            a, b = r.get(NOW, {}), r.get(GUARDED, {})
            if a.get("true") and a.get("raised", {}).get(CHECK) and not b.get("raised", {}).get(CHECK):
                cinc.append(key.split("/", 1)[1])
            continue
        fams = [f for f in FAMILIES
                if r[GUARDED][CHECK]["caught_real"].get(f, 0) < r[NOW][CHECK]["caught_real"].get(f, 0)]
        if fams:
            recs.append((key, fams))
    return recs, cinc


def why_not(events) -> str:
    """The line that turned a beat down, from its candidate's trace events: the shape check, the P-wave check, the
    gap anchor, else missed_beats_why.reason_of's (EC13 floor, size rule, took another, other, threshold)."""
    ev = set(events)
    if ev & SHAPE:
        return "shape check"
    if ev & PWAVE:
        return "P-wave check"
    if "search-back: anchor" in ev:
        return "anchor"
    return MW.reason_of(list(ev))


def stood_since(wins: dict, s: int):
    """The end, in s, of the first window of the run of windows up to s that carry_g ran the same way as s (with the
    template, or without), no window skipped between; None without s."""
    if s not in wins:
        return None
    keys = sorted(k for k in wins if k <= s)
    first = s
    for k in reversed(keys[:-1]):
        if wins[k]["on"] != wins[s]["on"] or first - k != STEP:
            break
        first = k
    return (first + WIN) / FS


# ------------------------------------------------------------------ one record, both versions
def found(rep) -> dict:
    """What a window's report found: its findings, its longest quiet gap and its longest unreadable gap, in s."""
    return {"kinds": sorted(rep.kinds()), "quiet": _r(rep.longest_gap_sec), "unreadable": _r(rep.unreadable_gap_sec)}


def guard_run(sig, beats, skip, p5, bm, covered, pw, tpl) -> dict:
    """template_guard_eval.version_run, the switches as the caller set them, keeping each analysed window by its start:
    on (it had the template and the memory), the guard's checks then and how many of them were not alike (None
    without a guard), the memory it was handed (None: none), and what ours and the checked report found."""
    from munji_ai.decision.decision_layer import DecisionLayer
    from munji_ai.eval.eval_rules_holter import FAMILY_OF, reference_report
    from munji_ai.rules import qrs_detect as Q
    from munji_ai.rules import rate_engine as R

    import gate_rule_eval as GR

    glo, ghi = R.guard_span(WIN, STEP, FS)
    cum = np.concatenate([[0], np.cumsum(skip)])
    cov = np.concatenate([[0], np.cumsum(~np.asarray(covered, bool))])
    bm = np.sort(np.asarray(bm, np.int64))
    dl_ref, dls = DecisionLayer(), {c: DecisionLayer() for c in (OURS, CHECK)}
    eng, ref, wins = {c: [] for c in (OURS, CHECK)}, [], {}
    used = hr_ok = hr_n = without = 0
    carry = [] if Q.MEMORY_CARRY else None
    guard = R.template_guard(tpl, FS)
    for s in range(0, len(sig) - WIN + 1, STEP):
        t = (s + WIN) / FS
        if cum[s + WIN] - cum[s]:
            for dl in (dl_ref, *dls.values()):
                dl.on_rate(t, R.RateReport(), usable=True, lead_off=False, complete=False)
            if carry is not None:
                carry = Q.carry_on(carry, STEP, FS)
            if guard is not None:
                guard.new_stream()
            continue
        used += 1
        on = R.template_stands(guard)
        without += not on
        ok = GR.usable(p5, s, WIN)["mean"] if p5 is not None else True
        r = reference_report(beats, s, s + WIN)
        gap = E.labelled_gap(beats, s, s + WIN)
        ref += [(t, FAMILY_OF[a.kind], gap) for a in dl_ref.on_rate(t, r, usable=True, lead_off=False)
                if a.severity != "info"]
        whole = cov[s + WIN] - cov[s] == 0
        inside = bm[np.searchsorted(bm, s):np.searchsorted(bm, s + WIN)] - s
        x = sig[s:s + WIN]
        handed = list(carry) if carry is not None and on else None
        wins[s] = {"on": bool(on), "checks": None if guard is None else len(guard.monitor),
                   "bad": None if guard is None else guard.bad, "handed": handed}
        reps, out = CF.reports(x, inside, whole, handed, STEP, pw, tpl if on else None)
        if carry is not None:
            carry = out if on else []
        if guard is not None:
            guard.feed(x, reps[OURS].peaks, s, glo, ghi)
        wins[s]["ours"], wins[s]["checked"] = found(reps[OURS]), found(reps[CHECK])
        e = reps[OURS]
        if np.isfinite(e.bpm) and np.isfinite(r.bpm):
            hr_n += 1
            hr_ok += int(abs(e.bpm - r.bpm) <= max(0.10 * r.bpm, 5.0))
        for c in (OURS, CHECK):
            g = (s + reps[c].gap_at[0], s + reps[c].gap_at[1]) if reps[c].gap_at else None
            eng[c] += [(t, FAMILY_OF[a.kind], g) for a in dls[c].on_rate(t, reps[c], usable=ok, lead_off=False)
                       if a.severity != "info"]
    return {"ref": ref, "eng": eng, "used": used, "hr_ok": hr_ok, "hr_n": hr_n, "without": without, "windows": wins}


def assemble(sig, beats, skip, p5, bm, covered, size, pw, tpl, sym=None, errors=0, real=None) -> dict:
    """The record under now_p and carry_g (guard_run, with the record's P wave pw and QRS template tpl), and its
    labelled alerts, real or not as template_guard_eval.py judged them (size05_real_eval, then real_check with the
    record; real: a function (family, x, ann) -> bool in their place, for tests)."""
    sig, beats = np.asarray(sig, float), np.sort(np.asarray(beats, np.int64))
    runs = {}
    try:
        for v in (NOW, GUARDED):
            G.set_version(v)
            runs[v] = guard_run(sig, beats, skip, p5, bm, covered, pw, tpl)
    finally:
        G.restore()
    labelled = []
    for t, fam, gap in runs[NOW]["ref"]:
        e = int(round(t * FS))
        s = max(0, e - WIN)
        ann = beats[(beats >= s) & (beats < e)] - s
        ok, why = (real(fam, sig[s:e], ann), "given") if real else CF.S5.is_real(fam, sig[s:e], ann, size)
        labelled.append({"t": float(t), "family": fam, "real": bool(ok), "why": why, "gap": list(gap)})
    if real:
        labelled = [{**a, "real_old": a["real"], "real_new": a["real"], "why_new": "given"} for a in labelled]
    else:
        labelled = RR.judged(sig, beats, labelled, size)
    return {"sig": sig, "beats": beats, "sym": sym, "size": float(size) if size is not None else None, "runs": runs,
            "labelled": labelled, "errors": errors, "pw": pw, "tpl": tpl}


def rerun(ds: str, name: str, raw: Path, gate_ckpt: Path, beat_ckpt: Path) -> dict:
    """One record as template_guard_eval.record_job runs it, now_p and carry_g, keeping what explain_record needs;
    the record's normal labelled beats against its template."""
    from munji_ai.data import template_pairs as TP
    from munji_ai.eval import eval_rules_holter as H

    sig, beats, skip = BC.W.load(name, raw, ds)
    beats = np.sort(np.asarray(beats, np.int64))
    valid = ~H.missing_mask(ds, name, raw, len(sig))
    tpl, wide, pw = CF.learnt(sig, TP.TEMPLATE_SEARCH_SEC)
    size = TP.patient_qrs_mv(wide, FS)
    p5 = BC.RG.gate_blocks(gate_ckpt, sig)
    bm, covered, errors = BC.beat_model_beats(sig, p5, valid, BC.segmenter(beat_ckpt))
    pos, sym = MW.labels_with_symbols(ds, name, raw, len(sig))
    sym = sym if np.array_equal(pos, beats) else None
    rec = assemble(sig, beats, skip, p5, bm, covered, size, pw, tpl, sym, errors)
    rec["template_at"] = None if tpl is None else [_r(tpl.start, 1), _r(tpl.end, 1)]
    rec["record_fit"] = (None if tpl is None
                         else CFL.fit_summary(CFL.fits(sig, CFL.normal_beats(beats, sym), tpl.waveform)))
    return rec


# ------------------------------------------------------------------ one lost alert
def missed_beat(p: int, trace: list, x: np.ndarray, ann, sym, tpl_w) -> dict:
    """A beat now_p counted and carry_g did not: the line that turned it down in carry_g's trace (why_not; "not
    candidate" if none of carry_g's candidates is within 150 ms), its trace events, its correlation with the template
    (None where the template does not fit), and its label."""
    idx = MW.nearest(int(p), MW.candidate_events(trace))
    events = sorted({trace[i][2] for i in idx}) if idx else []
    corr = CFL.fits(x, [int(p)], tpl_w)[0] if tpl_w is not None else np.nan
    return {"at": int(p), "why": why_not(events) if idx else "not candidate", "events": events,
            "template_corr": _r(corr), "label": MW.label_of(int(p), ann, sym) or "not labelled"}


def as_now(x: np.ndarray, family: str, pw) -> dict:
    """A window carry_g ran without the template and the memory, as carry_lost_why.explain leaves a window: both
    sides now_p's detector, nothing counted by one only."""
    try:
        G.set_version(NOW)
        d = CW.traced(np.asarray(x, float), p_wave=pw)
    finally:
        G.restore()
    gap = LW.quiet_gap(np.asarray(x, float), d["peaks"]) if family == "absence" else None
    side = {"beats": [int(p) for p in d["peaks"]], "kinds": sorted(d["rep"].kinds()), "bpm": float(d["rep"].bpm),
            "same": d["same"]}
    return {"now": side, "carry": dict(side), "gap": list(gap) if gap else None, "extra": [], "gone": [],
            "handed": {"n": 0, "median_mv": None, "labelled": None, "to_label_ms": None, "of_beats": None},
            "beats_mv": None, "cause": "no extra beat", "causes": {}}


def differ(rec: dict, s: int) -> list:
    """The windows of the DIFFER_SEC up to s whose checked findings differ between now_p and carry_g: (end in s,
    now_p's, carry_g's, whether carry_g had the template)."""
    a, b = rec["runs"][NOW].get("windows", {}), rec["runs"][GUARDED].get("windows", {})
    out = []
    for k in sorted(k for k in b if s - DIFFER_SEC * FS <= k <= s and k in a):
        if a[k]["checked"]["kinds"] != b[k]["checked"]["kinds"]:
            out.append(((k + WIN) / FS, a[k]["checked"]["kinds"], b[k]["checked"]["kinds"], b[k]["on"]))
    return out


def explain_record(key: str, rec: dict, verdict_rec: dict | None = None) -> tuple:
    """(one result per lost alert, a strip to draw for each) for a record run under both versions (assemble's dict,
    with rerun's extras when there); verdict_rec: the record in template_guard_eval.json, to check its labelled alerts
    are the same."""
    labelled, pw, tpl = rec["labelled"], rec.get("pw"), rec.get("tpl")
    tpl_w = None if tpl is None else np.asarray(getattr(tpl, "waveform", tpl), np.float64)
    runs = rec["runs"]
    lost = PWL.lost_alerts(labelled, runs[NOW]["eng"][CHECK], runs[GUARDED]["eng"][CHECK])
    same = verdict_rec is None or (
        [(round(a["t"], 3), a["family"], bool(a["real_new"])) for a in labelled]
        == [(round(a["t"], 3), a["family"], bool(a["real_new"])) for a in verdict_rec.get("labelled", [])])
    wins = runs[GUARDED].get("windows", {})
    record_without = {"windows": len(wins), "without": sum(not w["on"] for w in wins.values())}
    beats, sym_rec = rec["beats"], rec.get("sym")
    out, strips = [], []
    for a in lost:
        s = int(round(a["t_now"] * FS)) - WIN
        x = np.asarray(rec["sig"][s:s + WIN], float)
        sel = (beats >= s) & (beats < s + WIN)
        ann = beats[sel] - s
        sym = sym_rec[sel] if sym_rec is not None else None
        w = wins.get(s, {"on": True, "checks": None, "bad": None, "handed": []})
        if w["on"]:
            handed = list(w["handed"] or [])
            try:
                G.set_version(GUARDED)
                d = CW.explain(x, a["family"], handed, ann, sym, rec["size"], beats - s, sym_rec, p_wave=pw,
                               carry_template=tpl)
                trace = CW.traced(x, handed, p_wave=pw, template=tpl)["trace"]
            finally:
                G.restore()
            PWL.p_marks(x, d, pw)
            corr = CFL.fits(x, [e["at"] for e in d["extra"]], tpl_w) if tpl_w is not None else [np.nan] * len(
                d["extra"])
            for e, c in zip(d["extra"], corr):
                e["template_corr"] = _r(c)
            missed = [missed_beat(p, trace, x, ann, sym, tpl_w) for p in d["gone"]]
        else:
            d, missed = as_now(x, a["family"], pw), []
        gap, near = d["gap"], int(JUST_BEFORE_SEC * FS)
        lead = [m for m in missed if gap and gap[0] - near <= m["at"] <= gap[0]]
        trail = [m for m in missed if gap and gap[1] <= m["at"] <= gap[1] + near]
        mine = rec["runs"][GUARDED].get("windows", {}).get(s, {})
        theirs = rec["runs"][NOW].get("windows", {}).get(s, {})
        carry_kinds = set((mine.get("ours") or {"kinds": d["carry"]["kinds"]})["kinds"])
        wfit = CFL.fit_summary(CFL.fits(x, CFL.normal_beats(ann, sym), tpl_w) if tpl_w is not None else [])
        alerts = {v: [round(float(t), 1) for t, f, _ in runs[v]["eng"][CHECK]
                      if f == a["family"] and a["t"] - CW.BEFORE_SEC <= t <= a["t"] + CW.BEFORE_SEC / 10]
                  for v in (NOW, GUARDED)}
        parts = {"a": bool(w["on"]), "b": not d["extra"], "c": any(m["why"] == "shape check" for m in missed),
                 "d": not (ABSENCE & carry_kinds)}
        r = {"key": key, "family": a["family"], "t": float(a["t"]), "t_now": a["t_now"],
             "why_real": a.get("why_new", a["why"]), "gap_labelled": a.get("gap"), "start": s,
             "size_mv": rec["size"], "same_as_verdict": bool(same), "template": tpl is not None,
             "template_at": rec.get("template_at"), "record_fit": rec.get("record_fit"), "window_fit": wfit,
             "guard": {"on": bool(w["on"]), "checks": w["checks"], "bad": w["bad"], "since": stood_since(wins, s),
                       **record_without},
             "now_window": theirs.get("checked"), "now_ours": theirs.get("ours"),
             "carry_window": mine.get("checked"), "carry_ours": mine.get("ours"),
             "missed": missed, "missed_lead": lead, "missed_trail": trail, "differ": differ(rec, s),
             "alerts_near": {"now": alerts[NOW], "carry": alerts[GUARDED]}, "parts": parts, "detail": d}
        out.append(r)
        strips.append((x, s / FS, ann, sym, d, headline(r)))
    return out, strips


# ------------------------------------------------------------------ what it found
def guard_text(g: dict) -> str:
    """The guard's verdict on a lost alert's window, in words."""
    if g["checks"] is None:
        return "no guard (no template, or the switch off)"
    word = "the template standing" if g["on"] else "the template stale"
    since = f"; so since {g['since']:.0f} s" if g.get("since") is not None else ""
    share = (f"; carry_g ran {100 * g['without'] / g['windows']:.1f}% of the record's windows without it"
             if g.get("windows") else "")
    return f"{word} ({g['bad']} of the last {g['checks']} checks not alike{since}){share}"


def headline(r: dict) -> str:
    g = r["guard"]
    word = "with the template" if g["on"] else "without the template (stale)"
    d = r["detail"]
    gap = f", now_p's gap {(d['gap'][1] - d['gap'][0]) / FS:.1f} s" if d.get("gap") else ""
    return (f"{r['key']}, {r['family']} at {r['t']:.0f} s{gap}; carry_g {word}; it counted {len(d['extra'])} in the "
            f"gap, missed {len(r['missed'])} of now_p's beats ({len(r['missed_lead'])} just before the gap)")


def window_text(f: dict | None) -> str:
    if not f:
        return "not run"
    return f"{f['kinds'] or 'nothing'}, longest quiet gap {_f(f['quiet'], 1)} s, unreadable {_f(f['unreadable'], 1)} s"


def why_lines(results: list) -> list:
    """Each lost alert, then the totals and the expected answer."""
    lines = []
    for r in results:
        d = r["detail"]
        lines.append(f"{r['key']}, {r['family']} at {r['t']:.0f} s (now_p's alert at {r['t_now']:.0f} s), patch-on "
                     f"QRS {_f(r['size_mv'])} mV, {r['why_real']}")
        lines.append(f"  the guard: {guard_text(r['guard'])}")
        lines.append(f"  in the window, ours / checked: now_p {window_text(r['now_ours'])} / "
                     f"{window_text(r['now_window'])}; carry_g {window_text(r['carry_ours'])} / "
                     f"{window_text(r['carry_window'])}")
        if r["guard"]["on"]:
            why = dict(Counter(m["why"] for m in r["missed"]))
            lines.append(f"  carry_g counted {len(d['extra'])} waves inside now_p's gap; missed {len(r['missed'])} of "
                         f"now_p's beats in the window, turned down by {why or 'nothing'}; within "
                         f"{JUST_BEFORE_SEC:.0f} s before the gap {len(r['missed_lead'])} "
                         f"({dict(Counter(m['why'] for m in r['missed_lead']))}), after it {len(r['missed_trail'])} "
                         f"({dict(Counter(m['why'] for m in r['missed_trail']))})")
            if r["missed"]:
                lines.append("  the missed beats against the template: "
                             f"{['no fit' if m['template_corr'] is None else m['template_corr'] for m in r['missed']]};"
                             f" labels {dict(Counter(m['label'] for m in r['missed']))}")
            if d["extra"]:
                how = dict(Counter(e["how"] for e in d["extra"]))
                lines.append(f"  the waves it counted in the gap, taken by {how}; against the template "
                             f"{[e.get('template_corr') for e in d['extra']]}")
            h = d["handed"]
            lines.append(f"  the memory handed at the window's start: {h['n']} beats, median {h['median_mv']} mV "
                         f"against the window's beats' {d['beats_mv']} mV")
        else:
            lines.append("  the window ran as now_p's (no memory, no template): it found what now_p found")
        dif = r["differ"]
        lines.append(f"  the windows of the {DIFFER_SEC:.0f} s before whose checked findings differ: "
                     + ("none" if not dif else "; ".join(f"{t:.1f} s now_p {a} carry_g {b} "
                                                         f"({'with' if on else 'without'} the template)"
                                                         for t, a, b, on in dif)))
        lines.append(f"  the alerts of the family near it: now_p {r['alerts_near']['now']}, carry_g "
                     f"{r['alerts_near']['carry']}")
        wf, rf = r["window_fit"], r.get("record_fit")
        if r["template"]:
            lines.append(f"  normal labelled beats against the template (learnt at {r.get('template_at')} s): the "
                         f"window's {wf['n']}, median {_f(wf['median'])}, {_f(wf['share'])} at {ALIKE_C} or more"
                         + (f"; the record's {rf['n']}, median {_f(rf['median'])}, {_f(rf['share'])} at {ALIKE_C} "
                            "or more" if rf else ""))
        else:
            lines.append("  no QRS template learnt")
        lines.append("  the expected answer: "
                     + ", ".join(f"{k} {'yes' if v else 'no'}" for k, v in r["parts"].items()))
    lines.append("")
    lines.append(f"Of the {len(results)} lost alerts: carry_g had the template in "
                 f"{sum(r['guard']['on'] for r in results)}, not in {sum(not r['guard']['on'] for r in results)}")
    lines.append("The expected answer (set before looking):")
    for k, what in PARTS.items():
        lines.append(f"  {k}. {what}: {sum(bool(r['parts'][k]) for r in results)}")
    lines.append(f"  all four: {sum(all(r['parts'].values()) for r in results)}")
    return lines


# ------------------------------------------------------------------ running
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--verdict", type=Path, default=G.OUT / G.OUT_FILE, help="template_guard_eval.py's results")
    ap.add_argument("--raw", type=Path, default=C.RAW_DIR)
    ap.add_argument("--extra", type=Path, default=BM.EXTRA, help="where the new Icentia11k patients were fetched")
    ap.add_argument("--gate-ckpt", type=Path, default=Path("checkpoints/quality_gate.pt"))
    ap.add_argument("--beat-ckpt", type=Path, default=BC.BEAT_CKPT)
    ap.add_argument("--out", type=Path, default=G.OUT)
    a = ap.parse_args(argv)
    t0 = time.time()
    if not a.verdict.exists():
        print(f"no {a.verdict}: run experiments/template_guard_eval.py first")
        return 1
    for p, what in ((a.gate_ckpt, "quality gate"), (a.beat_ckpt, "beat model")):
        if not p.exists():
            print(f"no {what} at {p}")
            return 1
    js = json.loads(a.verdict.read_text())
    recs, cinc = lost_from_verdict(js)
    print(f"from {a.verdict}: real alerts {GUARDED} lost in {[k for k, _ in recs] or 'no record'}; CinC true alarms "
          f"lost: {cinc or 'none'}", flush=True)
    results, strips, notes = [], [], []
    for key, fams in recs:
        tag, name = key.split("/", 1)
        try:
            rec = rerun(DS_OF[tag], name, a.extra if tag.startswith("icentia") else a.raw, a.gate_ckpt, a.beat_ckpt)
            r, s = explain_record(key, rec, js["records"].get(key))
            results += r
            strips += s
            print(f"  {key}: {len(r)} lost ({', '.join(fams)})  {time.time() - t0:.0f} s", flush=True)
        except Exception as e:                                   # report, do not stop the run
            notes.append(f"{key}: {type(e).__name__}: {e}")
    notes += [f"cinc/{n}: a true alarm lost, not explained here" for n in cinc]
    lines = why_lines(results)
    print("\nWHY THE TEMPLATE GUARD DID NOT KEEP THEM (now: now_p, carry: carry_g, both checked)\n" + "\n".join(lines))
    if notes:
        print("  not run: " + "; ".join(notes))
    if not all(r.get("same_as_verdict", True) for r in results):
        print("  note: a record's labelled alerts differ from template_guard_eval.json's")
    files = CW.pictures(strips, a.out / PIC_DIR)
    a.out.mkdir(parents=True, exist_ok=True)
    path = a.out / OUT_FILE
    path.write_text(json.dumps({"lines": lines, "results": results, "pictures": files, "notes": notes,
                                "counts": dict(Counter(r["family"] for r in results))}, indent=1, default=float))
    print(f"\n{time.time() - t0:.0f} s; results in {path}; pictures: {', '.join(files) or 'none'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
