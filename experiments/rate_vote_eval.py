"""Window agreement before a pause or bradycardia alert (config.RATE_VOTE; decision_layer.py, "Window agreement")
against the app today (now_p): fewer false alerts with no real alert lost, on patients nobody has looked at.

    caffeinate -i python experiments/rate_vote_eval.py --download-only      # fetch the new patients
    caffeinate -i python experiments/rate_vote_eval.py                      # the run, judged
    python experiments/rate_vote_eval.py --icentia 5 --edb 2 --fantasia 2   # a quick look, not judged

Why. 86% of the false bradycardia and pause alerts come from beats the detector missed (rate_alert_why.py). Five fixes
to the detector failed their bars (MEMORY_TRUST, MEMORY_CARRY, SHAPE_CHECK, GAP_ANCHOR, TEMPLATE_GUARD). The second
search for missed beats passed (gap_search_eval.py, 9 Dec 2026) but cut little: 91.68 to 87.81 false alerts
per 24 h on its 300 new patients, 886 of the 1247 left from the 67 whose QRS at patch-on is under 0.5 mV. The engine
runs its detector afresh on every 40 s window, every 2.5 s (rate_engine.sliding_reports), so a pause or a slow run is
read again in each window that holds it, each time from another start. A real one is in the signal and is read again;
a beat missed in one window may be found in the next. VF and AF alerts wait for N of M windows already
(config.CONFIRMATION); pause and bradycardia go at the first, (1, 1). This is the last technical try on the false
alerts: what is left after it is the client's choice (a daily limit on the alerts that are not emergencies).

The versions, both as gap_search_eval.py's now_p (the gate as deployed, leads on, the beat model check, the P-wave
check, each record's P wave, QRS template and patch-on QRS size learnt once, as at patch-on; the second search off):
    now_p: the app today;
    vote_p: now_p with config.RATE_VOTE on: a pause or bradycardia episode starts once its finding is in
        RATE_VOTE_RULE[0] (3) of the family's last RATE_VOTE_RULE[1] (4) windows; a window that could not judge it
        (samples missing; for a bradycardia, the gate's no) agrees while a finding waits (UNSURE sends); an asystole
        goes at once. Its alert comes SOON_SEC (5 s) after the first window at the earliest, MAX_LATE_SEC (7.5 s)
        with one window of four missed.
    The layer that turns the experts' beats into the labelled alerts never votes (carry_recheck_eval.version_run), so
    the labels are the same in both.

The data (fixed before running), no test split, as gap_search_eval.py: Icentia11k's new patients, EDB's and
Fantasia's train and val records, CinC 2015's training alarms, the synthetic cases and streams, true pauses built
into every record of the first three (PAUSES_PER_RECORD, 8), J's and K's streams. The new patients are the next
N_ICENTIA (300) in carry_fix_eval.pool()'s order after every patient the ten earlier runs took or skipped (AFTER:
gap_search_eval.py's nine and gap_search_eval.py itself), segment s00, kept in SELECTION_FILE. Without the ten
selection files there is no knowing which patients are new: refused.
    CinC 2015's alerts sent (bar L): each version's decision layer made LOOKBACK_SEC (50 s) before the alarm and given
    every rate window from there to the record's end, as carry_recheck_eval.version_run gives them (the gate's verdict,
    leads on; a window with samples missing as not complete). An alarm is alerted when an alert of its family is sent
    (asystole: a pause or an asystole; bradycardia; tachycardia). The long records ("l") go on AFTER_SEC (30 s) past
    the alarm; the short ones end at it.

Pass (fixed before running), vote_p against now_p, with the beat model check:
    A. as gap_search_eval.py, and CinC's alerts sent ran without an error;
    B. to H. as gap_search_eval.py words them (carry_recheck_eval.py's), with one change: in C's synthetic streams with
       an event, vote_p keeps now_p's alert when it sends one of the same family, as strong (urgent, or emergent
       where now_p's is), at most MAX_LATE_SEC after now_p's (kept). B counts the findings raised, which the vote does
       not change; L counts what is sent;
    I. as gap_search_eval.py: on every clean built true pause of the new patients now_p sends an absence alert on,
       vote_p sends one too, as strong; judged from MIN_PAUSE_ALERTED (200) pause alerts of now_p on them;
    J. and K. as gap_search_eval.py, now_p's alerts kept as in C;
    L. CinC 2015, alerts sent, on the long records: for each alarm type, true alarms alerted not fewer and false ones
       not more. A short record ends at the alarm, so an alert the vote sends after it cannot be seen there: reported
       apart, not judged.
    vote_p passes: RATE_VOTE can go on once agreed. It does not: RATE_VOTE stays off, and the technical work on the
    false alerts stops.

Expected, written before the run: vote_p passes, its cut on the new patients 10 to 30% of the false alerts per 24 h.
A QRS too small for the detector, the main cause left (gap_search_kept_why.py), is missed in every window that holds
it, so the vote cannot take those away; what it takes away comes and goes from one window to the next. Its alerts come
5 s after now_p's on most labelled alerts, and never more than 7.5 s later on a built pause or a J or K stream.

Reported, not judged: false alerts by family and by patch-on QRS; how much later vote_p's alert comes than now_p's on
the labelled alerts both match, the built pauses, J's and K's streams and CinC's long true alarms; the short CinC
records; the rest gap_search_eval.py reports but the search's work (off in both).
Drawn, as gap_search_eval.py: every clean built pause vote_p misses or sends a weaker alert on, every REAL labelled
alert lost, the UNSURE ones lost, then the built pauses not clean it misses.

Fetches into data/beat_check_extra (--extra); writes checkpoints/rate_vote/rate_vote_eval.json and the pictures in
checkpoints/rate_vote/pictures (--out).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import beat_check_eval as BC  # noqa: E402
import beat_check_more as BM  # noqa: E402
import carry_final_eval as CFIN  # noqa: E402
import carry_fix_eval as CF  # noqa: E402
import carry_recheck_eval as G  # noqa: E402
import detector_compare as D  # noqa: E402
import gap_search_eval as M  # noqa: E402
import p_wave_eval as PE  # noqa: E402
import real_recount as RR  # noqa: E402
import template_guard_eval as TG  # noqa: E402

from munji_ai import config as C  # noqa: E402
from munji_ai.decision.decision_layer import VOTED_FAMILIES  # noqa: E402
from munji_ai.eval import eval_rules_challenge2015 as CE  # noqa: E402
from munji_ai.eval.eval_rules_holter import FAMILY_OF, MATCH_SEC  # noqa: E402
from munji_ai.rules import gap_search as GS  # noqa: E402
from munji_ai.rules import qrs_detect as Q  # noqa: E402
from munji_ai.rules import rate_engine as R  # noqa: E402

FS = C.TARGET_FS
OURS, CHECK = BC.OURS, BC.CHECK
BASE, VOTE = "now_p", "vote_p"
RUN = (BASE, VOTE)
RULE = tuple(C.RATE_VOTE_RULE)                             # (3, 4), ours (config.py)
WHAT = f"config.RATE_VOTE on: a pause or bradycardia alert once {RULE[0]} of the last {RULE[1]} windows agree"
STEPS = ((VOTE, "window agreement before a pause or bradycardia alert", WHAT),)
SOURCES = M.SOURCES
N_ICENTIA = 300
AFTER = M.AFTER + (M.SELECTION_FILE,)                      # the patients already used: ten runs
SELECTION_FILE = "selection_rate_vote.json"
SOON_SEC = (RULE[0] - 1) * C.RULES_STRIDE_SEC              # 5 s: the vote's alert after RULE[0] windows in a row
MAX_LATE_SEC = (RULE[1] - 1) * C.RULES_STRIDE_SEC          # 7.5 s: one window of RULE[1] missed
STRENGTH = {k: R.NOTIFY_LEVELS.index(n) for k, n in R.NOTIFY.items()}     # urgent 0, emergent 1
ALARM_FAMILY = {"asystole": "absence", "bradycardia": "brady", "tachycardia": "tachy"}   # NOTIFIED's families
VOTE_DEFAULT = C.RATE_VOTE                                 # as imported (off), put back after every job
SEARCH_DEFAULT = GS.GAP_SEARCH                             # as imported (off), put back after every job
OUT = Path("checkpoints/rate_vote")
OUT_FILE = "rate_vote_eval.json"
PIC_DIR = "pictures"

_TG_SET, _TG_RESTORE = TG.set_version, TG.restore          # as imported
_MATCHES_LOCAL, _GROUP_LINES = G.matches_local, M.group_lines
_KEEP: dict = {}                                           # what vote() changes, as it was


# ------------------------------------------------------------------ the two versions
def set_version(v: str) -> None:
    """now_p as gap_search_eval.py's (the P-wave check on, every memory switch off, the second search off); vote_p,
    config.RATE_VOTE on too. A decision layer made after it votes by it (decision_layer._rate_vote_default)."""
    _TG_SET(BASE)
    GS.GAP_SEARCH = False
    C.RATE_VOTE = v == VOTE


def restore() -> None:
    """The app's switches back as they were imported, RATE_VOTE and GAP_SEARCH among them."""
    _TG_RESTORE()
    GS.GAP_SEARCH = SEARCH_DEFAULT
    C.RATE_VOTE = VOTE_DEFAULT


def no_search_lines(per: dict) -> list:
    """gap_search_eval.search_lines, left out: the search is off in both versions."""
    return []


def group_lines(per: dict) -> list:
    """gap_search_eval.group_lines, its heading naming vote_p (it names gap_p)."""
    lines = _GROUP_LINES(per)
    return [lines[0].replace(f"{BASE} -> gap_p", f"{BASE} -> {VOTE}")] + lines[1:]


@contextmanager
def vote():
    """gap_search_eval run as this run: vote_p in gap_p's place (set_version, RUN, STEPS), the new patients after it
    (AFTER, SELECTION_FILE), now_p's alerts kept as kept() keeps them in C, J and K (lost_synthetic, lost_in,
    synthetic_bar), the search's lines left out and the QRS groups' heading naming vote_p, each labelled alert's first
    match timed (matches_timed); all put back after, the switches too."""
    if _KEEP:                                              # already in: one level only
        yield
        return
    new = {M: {"GAP": VOTE, "RUN": RUN, "WHAT": WHAT, "STEPS": STEPS, "set_version": set_version, "restore": restore,
               "AFTER": AFTER, "SELECTION_FILE": SELECTION_FILE, "lost_in": lost_in, "synthetic_bar": synthetic_bar,
               "search_lines": no_search_lines, "group_lines": group_lines},
           G: {"matches_local": matches_timed}, PE: {"lost_synthetic": lost_synthetic}}
    try:
        for mod, names in new.items():
            for k, v in names.items():
                _KEEP[(mod, k)] = getattr(mod, k)
                setattr(mod, k, v)
        yield
    finally:
        restore()
        for (mod, k), v in _KEEP.items():
            setattr(mod, k, v)
        _KEEP.clear()


# ------------------------------------------------------------------ an alert kept, and how much later
def kept(kind: str, t: float, alerts) -> bool:
    """Whether alerts [(t, kind)] keep an alert of this kind sent at t: for a voted family (decision_layer.
    VOTED_FAMILIES), one of the same family, as strong (STRENGTH), by t + MAX_LATE_SEC; for the rest, the same kind
    no later."""
    fam = FAMILY_OF.get(kind)
    if fam in VOTED_FAMILIES:
        return any(FAMILY_OF.get(k) == fam and STRENGTH.get(k, -1) >= STRENGTH.get(kind, 0) and t2 <= t + MAX_LATE_SEC
                   for t2, k in alerts)
    return any(k == kind and t2 <= t for t2, k in alerts)


def firsts(alerts) -> dict:
    """The first time each kind is sent."""
    out = {}
    for t, k in alerts:
        out.setdefault(k, t)
    return out


def lost_from(a, b) -> list:
    """The kinds a sends (first at t) that b does not keep (kept): [(kind, t)]."""
    return [(k, t) for k, t in firsts(a).items() if not kept(k, t, b)]


def later_by(a, b) -> list:
    """For each voted family a alerts on: b's first alert of it less a's, s (none where b has none)."""
    out = []
    for fam in VOTED_FAMILIES:
        ta = [t for t, k in a if FAMILY_OF.get(k) == fam]
        tb = [t for t, k in b if FAMILY_OF.get(k) == fam]
        if ta and tb:
            out.append(round(min(tb) - min(ta), 3))
    return out


def delay_text(ds) -> str:
    """How much later, in a few numbers."""
    ds = [float(d) for d in ds]
    if not ds:
        return "none to compare"
    return (f"{len(ds)}: later by {np.median(ds):.1f} s at the median, {max(ds):.1f} s at most; later by more than "
            f"{MAX_LATE_SEC:g} s in {sum(d > MAX_LATE_SEC for d in ds)}, earlier in {sum(d < 0 for d in ds)}")


def lost_synthetic(syn: dict, a: str, b: str) -> list:
    """p_wave_eval.lost_synthetic with each alert of a stream with an event kept as kept() keeps it: bar C's failures,
    b against a, named (the known limit apart)."""
    ca, cb = syn["cases"][a], syn["cases"][b]
    lost = [n for n, r in ca.items() if not set(r[CHECK]) <= set(cb.get(n, {}).get(CHECK, []))]
    apart = set(PE.known_limit(syn))
    for n, event in syn["event"].items():
        if n in apart:
            continue
        an, bn = syn["streams"][a][n]["alerts"], syn["streams"][b][n]["alerts"]
        if event:
            lost += [f"{n}: {k} at {t} s" for k, t in lost_from(an, bn)]
        elif len(bn) > len(an):
            lost.append(f"{n}: {len(an)} -> {len(bn)} alerts")
    return lost


def lost_in(rows: dict) -> list:
    """J's or K's streams where vote_p does not keep an alert now_p sends (kept): named, with now_p's first one."""
    return [f"{n}: {k} at {t:g} s" for n, r in rows.items() for k, t in lost_from(r["alerts"][BASE], r["alerts"][VOTE])]


def synthetic_bar(rows: dict, letter: str, what: str, parts) -> tuple:
    """gap_search_eval.synthetic_bar with now_p's alerts kept as kept() keeps them, and how much later vote_p's first
    alert comes."""
    lost = lost_in(rows)
    alerting = [n for n, r in rows.items() if r["alerts"][BASE]]
    ok = not lost and bool(alerting)
    if ok:
        word = "ok"
    elif lost:
        word = "LOST: " + "; ".join(lost[:10]) + (f" and {len(lost) - 10} more" if len(lost) > 10 else "")
    else:
        word = "FAILED: now_p alerts in none, so the streams are not what they should be"
    late = [d for r in rows.values() for d in later_by(r["alerts"][BASE], r["alerts"][VOTE])]
    lines = [f"{letter}. {what}: {len(rows)} streams, now_p alerts in {len(alerting)}, a template learnt in "
             f"{sum(r['template'] for r in rows.values())}; every alert now_p sends, vote_p sends too, as strong, at "
             f"most {MAX_LATE_SEC:g} s later   {word}",
             f"     (reported) vote_p's first pause or bradycardia alert, against now_p's: {delay_text(late)}"]
    for label, test in parts:
        sub = {n: r for n, r in rows.items() if test(n)}
        if sub:
            lines.append(f"     (reported) {label}: {len(sub)} streams, now_p alerts in "
                         f"{sum(bool(r['alerts'][BASE]) for r in sub.values())}, vote_p loses in {len(lost_in(sub))}; "
                         f"alerts {M.count_kinds(sub, BASE)} -> {M.count_kinds(sub, VOTE)}")
    return lines, ok


def first_match(a: dict, eng: list):
    """The time of the first alert of eng [(t, family, gap)] that matches the labelled alert a as
    real_recount.caught_strict matches (its family within MATCH_SEC; an absence on gaps overlapping by more than
    real_recount.OVERLAP); None for none."""
    ts = [t for t, f, g in eng if f == a["family"] and abs(a["t"] - t) <= MATCH_SEC
          and (f != "absence" or RR.overlap(a.get("gap"), g) > RR.OVERLAP)]
    return float(min(ts)) if ts else None


def matches_timed(labelled: list, eng: list, ref: list) -> dict:
    """carry_recheck_eval.matches_local, and the time of each labelled alert's first match (first_t, None for none)."""
    m = _MATCHES_LOCAL(labelled, eng, ref)
    m["first_t"] = [first_match(a, eng) for a in labelled]
    return m


def delays_of(out: dict) -> list:
    """For each labelled alert both versions match with the beat model check: [family, vote_p's first match's time
    less now_p's, s]."""
    a, b = out[BASE][CHECK].get("first_t", []), out[VOTE][CHECK].get("first_t", [])
    return [[lab["family"], round(tb - ta, 3)] for lab, ta, tb in zip(out["labelled"], a, b)
            if ta is not None and tb is not None]


# ------------------------------------------------------------------ the new Icentia11k patients
def select_new(extra: Path, n: int, raw: Path, seen: set, log=print, fetcher=None) -> dict:
    """gap_search_eval.select_new after the ten earlier runs, kept in this run's own SELECTION_FILE."""
    with vote():
        return M.select_new(extra, n, raw, seen, log, fetcher)


# ------------------------------------------------------------------ the jobs
def record_job(args: tuple) -> tuple:
    """gap_search_eval.record_job over now_p and vote_p, PAUSES_PER_RECORD built pauses each measured, and how much
    later vote_p's alert on each labelled alert comes (delay)."""
    with vote():
        tag, name, out, note = M.record_job(args)
    if out is not None:
        out["delay"] = delays_of(out)
    return tag, name, out, note


def cinc_job(args: tuple) -> tuple:
    """gap_search_eval.cinc_job over now_p and vote_p (the findings raised, bar B), and each version's first alert of
    the alarm's family sent (sent, bar L; a job that does not run is named there, for bar A)."""
    with vote():
        tag, name, out, note = M.cinc_job(args)
        if out is not None:
            try:
                out["sent"] = sent_job(*args)
            except Exception as e:                           # named, counted by bar A
                out["sent"] = {"error": f"{type(e).__name__}: {e}"}
    return tag, name, out, note


def sent_run(x, valid, p5, bm, covered, pw, tpl, lo: int) -> dict:
    """Each candidate's alerts sent [(t, family)] in the rate windows from sample lo to the end of x, by decision
    layers made at lo, as carry_recheck_eval.version_run gives them the windows: the gate's verdict
    (gate_rule_eval.usable), leads on; a window with samples missing as not complete; the template and the memory as
    the switches say."""
    from munji_ai.decision.decision_layer import DecisionLayer

    import gate_rule_eval as GR

    win, step = int(C.RULES_WINDOW_SEC * FS), int(C.RULES_STRIDE_SEC * FS)
    glo, ghi = R.guard_span(win, step, FS)
    bm = np.sort(np.asarray(bm, np.int64))
    dls = {c: DecisionLayer() for c in BC.CANDS}
    out = {c: [] for c in BC.CANDS}
    carry = [] if Q.MEMORY_CARRY else None
    guard = R.template_guard(tpl, FS)
    for s in range(lo, len(x) - win + 1, step):
        t = (s + win) / FS
        if not np.asarray(valid[s:s + win], bool).all():
            for c in BC.CANDS:
                sent = dls[c].on_rate(t, R.RateReport(), usable=True, lead_off=False, complete=False)
                out[c] += [(t, FAMILY_OF[a.kind]) for a in sent if a.severity != "info"]
            if carry is not None:
                carry = Q.carry_on(carry, step, FS)
            if guard is not None:
                guard.new_stream()
            continue
        on = R.template_stands(guard)
        whole = bool(np.asarray(covered[s:s + win], bool).all())
        reps, handed = CF.reports(x[s:s + win], bm[(bm >= s) & (bm < s + win)] - s, whole, carry if on else None,
                                  step, pw, tpl if on else None)
        if carry is not None:
            carry = handed if on else []
        if guard is not None:
            guard.feed(x[s:s + win], reps[OURS].peaks, s, glo, ghi)
        ok = GR.usable(p5, s, win)["mean"] if p5 is not None else True
        for c in BC.CANDS:
            out[c] += [(t, FAMILY_OF[a.kind]) for a in dls[c].on_rate(t, reps[c], usable=ok, lead_off=False)
                       if a.severity != "info"]
    return out


def sent_job(path, gate_ckpt, beat_ckpt) -> dict:
    """Bar L's data for one CinC 2015 alarm: whether the record goes on AFTER_SEC past the alarm (long, as
    eval_rules_challenge2015.evaluate decides), and for each version and candidate the time of the first alert of the
    alarm's family sent from LOOKBACK_SEC before the alarm to the record's end (None for none; sent_run). The lead,
    the P wave and QRS template (learnt from the seconds before the alarm, as template_guard_eval.cinc_job) and the
    beat model's beats as there; the switches put back after."""
    import wfdb

    from munji_ai.data.preprocess import model_path

    rec = wfdb.rdrecord(str(Path(path).with_suffix("")))
    kind, _ = CE._alarm(rec.comments or [])
    ch = CE._pick_lead(rec.sig_name)
    fs = int(round(rec.fs))
    long_rec = len(rec.p_signal) >= int((CE.ALARM_SEC + CE.AFTER_SEC) * fs) - 1
    raw = np.asarray(rec.p_signal[:int((CE.ALARM_SEC + CE.AFTER_SEC) * fs), ch], float)
    x = model_path(np.nan_to_num(raw), fs)
    valid = ~np.isnan(raw)
    if len(x) != len(raw):                                   # resampled: the gaps scaled with it
        valid = valid[np.minimum((np.arange(len(x)) * len(raw) // len(x)), len(raw) - 1)]
    tpl, _, pw = CF.learnt(x[:int(D.CINC_BEFORE_SEC * FS)])
    p5 = BC.RG.gate_blocks(gate_ckpt, x)
    bm, covered, errors = BC.beat_model_beats(x, p5, valid, BC.segmenter(beat_ckpt))
    lo = int((CE.ALARM_SEC - CE.LOOKBACK_SEC) * FS)
    fam = ALARM_FAMILY[kind]
    out = {"long": bool(long_rec), "family": fam, "end_sec": len(x) / FS, "errors": list(errors)}
    try:
        for v in RUN:
            set_version(v)
            got = sent_run(x, valid, p5, bm, covered, pw, tpl, lo)
            out[v] = {c: min((t for t, f in got[c] if f == fam), default=None) for c in BC.CANDS}
    finally:
        restore()
    return out


def run_jobs(fn_name: str, jobs: list, workers: int, per: dict, notes: list, t0: float) -> None:
    import rate_vote_eval as V                               # by module name, so spawned workers find it

    fn = getattr(V, fn_name)
    if workers <= 1:
        results = map(fn, jobs)
    else:
        import multiprocessing
        from concurrent.futures import ProcessPoolExecutor, as_completed

        ex = ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"))
        results = (f.result() for f in as_completed([ex.submit(fn, j) for j in jobs]))
    for i, (tag, name, r, note) in enumerate(results):
        if r is None:
            notes.append(f"{tag}/{name}: {note}")
        else:
            per[f"{tag}/{name}"] = r
        print(f"  {i + 1}/{len(jobs)}  {tag}/{name}  {time.time() - t0:.0f} s" + (f"  ({note})" if note else ""),
              flush=True)
    if workers > 1:
        ex.shutdown()


def vote_synthetic() -> dict:
    """J's and K's streams, each version (gap_search_eval.gap_synthetic)."""
    with vote():
        return M.gap_synthetic()


# ------------------------------------------------------------------ bar L, CinC's alerts sent
def sent_pooled(per: dict) -> dict:
    """Bar L's counts with the beat model check, the long records and the short apart: {part: {kind: {true, false,
    now_p and vote_p: {on_true, on_false}, lost: the records now_p alerts on and vote_p does not, late: vote_p's first
    alert less now_p's on a true alarm both alert on, s}}}; the jobs that did not run (failed) and the beat model's
    errors (beat_errors)."""
    out = {"long": {}, "short": {}, "failed": [], "beat_errors": 0}
    for key, r in sorted(per.items()):
        s = r.get("sent") if key.startswith("cinc/") else None
        if s is None:
            continue
        if "error" in s:
            out["failed"].append(f"{key.split('/', 1)[1]}: {s['error']}")
            continue
        out["beat_errors"] += len(s.get("errors", []))
        kind, true = r[BASE]["kind"], bool(r[BASE]["true"])
        k = out["long" if s["long"] else "short"].setdefault(
            kind, {"true": 0, "false": 0, "lost": [], "late": [], **{v: {"on_true": 0, "on_false": 0} for v in RUN}})
        k["true" if true else "false"] += 1
        for v in RUN:
            k[v]["on_true" if true else "on_false"] += int(s[v][CHECK] is not None)
        a, b = s[BASE][CHECK], s[VOTE][CHECK]
        if a is not None and b is None:
            k["lost"].append(key.split("/", 1)[1])
        if true and a is not None and b is not None:
            k["late"].append(round(b - a, 3))
    return out


def sent_bar(per: dict) -> tuple:
    """(lines, ok, judged) for bar L, vote_p against now_p, on the long CinC records; judged with a true alarm of a
    voted family (asystole, bradycardia) among them. The short records reported apart."""
    p = sent_pooled(per)
    n_long = sum(k["true"] + k["false"] for k in p["long"].values())
    lines = [f"L. CinC 2015, alerts sent with the beat model check, on the {n_long} records that go on "
             f"{CE.AFTER_SEC:g} s past the alarm (the findings raised, bar B, are the same in both versions)"]
    ok, judged = True, False
    for kind in D.CINC_KINDS:
        k = p["long"].get(kind)
        if not k:
            continue
        a, b = k[BASE], k[VOTE]
        good = b["on_true"] >= a["on_true"] and b["on_false"] <= a["on_false"]
        ok = ok and good
        judged = judged or (k["true"] > 0 and ALARM_FAMILY[kind] in VOTED_FAMILIES)
        lines.append(f"  {kind:<12s} true {a['on_true']} -> {b['on_true']} of {k['true']}   false {a['on_false']} -> "
                     f"{b['on_false']} of {k['false']}   " + ("ok" if good else "WORSE")
                     + (f"   (now_p alerts, vote_p does not: {', '.join(k['lost'])})" if k["lost"] else ""))
    if not judged:
        lines.append("  no long record with a true asystole or bradycardia alarm: not judged")
    lines.append("  (reported) the short records end at the alarm, so an alert the vote sends after it cannot be seen: "
                 + ("; ".join(f"{kind} true {k[BASE]['on_true']} -> {k[VOTE]['on_true']} of {k['true']}, false "
                              f"{k[BASE]['on_false']} -> {k[VOTE]['on_false']} of {k['false']}"
                              + (f" (now_p alerts, vote_p does not: {', '.join(k['lost'])})" if k["lost"] else "")
                              for kind, k in p["short"].items()) or "none"))
    late = [d for k in p["long"].values() for d in k["late"]]
    lines.append(f"  (reported) vote_p's first alert on a long record's true alarm, against now_p's: "
                 f"{delay_text(late)}")
    return lines, ok, judged


def sent_errors(per: dict) -> tuple:
    """Bar A's part from bar L's jobs: (how many, the first named)."""
    p = sent_pooled(per)
    return len(p["failed"]) + p["beat_errors"], p["failed"][:3]


# ------------------------------------------------------------------ reported
def delay_lines(per: dict) -> list:
    """(reported) how much later vote_p's alert comes than now_p's on the labelled alerts both match, by source and
    family."""
    lines = ["(reported) vote_p's alert against now_p's, on the labelled alerts both match with the beat model check"]
    for tag, label in SOURCES:
        recs = PE.records_of(per, tag)
        if not recs:
            continue
        got = [d for r in recs.values() for d in r.get("delay", [])]
        by_family = [f"{fam} {delay_text([d for f, d in got if f == fam])}" for fam in VOTED_FAMILIES]
        lines.append(f"  {label}: " + "; ".join(by_family))
    return lines


# ------------------------------------------------------------------ the verdict
def verdict(per: dict, syn: dict, gsyn: dict, judged: bool) -> tuple:
    """(lines, passed, chosen): bars A to L, vote_p against now_p; passed {vote_p: True, False, or None when not
    judged}; chosen vote_p when it passes, else None."""
    with vote(), M.versions():                               # carry_recheck_eval.step over vote_p
        return _verdict(per, syn, gsyn, judged)


def _verdict(per: dict, syn: dict, gsyn: dict, judged: bool) -> tuple:
    lines = M._reported(per, syn) + delay_lines(per)
    n_sent, first_sent = sent_errors(per)
    errors = G.errors_of(per, syn) + len(gsyn["errors"]) + n_sent
    sl, checks, missing, have_cinc = G.step(per, syn, VOTE)
    at = next((i for i, ln in enumerate(sl) if ln.startswith("C. synthetic")), None)
    if at is not None:
        sl.insert(at + 1, f"   (C: an alert of vote_p's keeps now_p's when it is of the same family, as strong, at "
                          f"most {MAX_LATE_SEC:g} s later)")
    il, iok, ijudged = M._pause_bar(per)
    jl, jok = M.slow_bar(gsyn)
    kl, kok = M.noise_bar(gsyn)
    ll, lok, ljudged = sent_bar(per)
    checks += [iok, jok, kok, lok, errors == 0]
    lines.append(f"{STEPS[0][1]}: {BASE} -> {VOTE}")
    lines += ["  " + ln for ln in sl + il + jl + kl + ll]
    named = list(gsyn["errors"][:3]) + first_sent
    lines.append(f"  A. errors (beat model, records, built pauses' stretches and leftovers, J's and K's streams, "
                 f"CinC's alerts sent): {errors}" + (f" ({'; '.join(named)})" if named else ""))
    if not judged or missing or not have_cinc or not ijudged or not ljudged:
        why = ("a quick look" if not judged else "missing: " + ", ".join(missing) if missing
               else "no CinC true alarms" if not have_cinc
               else f"now_p sends a pause alert on fewer than {M.MIN_PAUSE_ALERTED} clean built pauses of the new "
                    "patients" if not ijudged
               else "no long CinC record with a true asystole or bradycardia alarm")
        lines.append(f"  -> not judged ({why})")
        lines.append("-> not judged: RATE_VOTE stays off")
        return lines, {VOTE: None}, None
    passed = bool(all(checks))
    lines.append("  -> " + ("PASS" if passed else "FAIL"))
    if passed:
        lines.append(f"-> {VOTE} passes: it goes on once agreed ({WHAT})")
        return lines, {VOTE: True}, VOTE
    lines.append("-> it does not pass: RATE_VOTE stays off, and the technical work on the false alerts stops")
    return lines, {VOTE: False}, None


def draw(strips: list, out: Path) -> list:
    """gap_search_eval.draw with vote_p in gap_p's place."""
    with vote():
        return M.draw(strips, out)


# ------------------------------------------------------------------ running
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", type=Path, default=C.RAW_DIR)
    ap.add_argument("--extra", type=Path, default=BM.EXTRA, help="where the new Icentia11k patients are fetched")
    ap.add_argument("--cache-dir", type=Path, default=None, help="where the beat caches are (default: config)")
    ap.add_argument("--gate-ckpt", type=Path, default=Path("checkpoints/quality_gate.pt"))
    ap.add_argument("--beat-ckpt", type=Path, default=BC.BEAT_CKPT)
    ap.add_argument("--cinc", type=Path, default=D.CINC_DIR,
                    help="the folder CinC 2015's training.zip is unpacked in (its .hea files are found inside)")
    ap.add_argument("--icentia", type=int, default=None,
                    help=f"new Icentia11k patients (default {N_ICENTIA}; fewer is a quick look)")
    ap.add_argument("--edb", type=int, default=-1, help="EDB records (-1: every train and val one)")
    ap.add_argument("--fantasia", type=int, default=-1, help="Fantasia records (-1: every train and val one)")
    ap.add_argument("--download-only", action="store_true", help="fetch the new Icentia11k patients and stop")
    ap.add_argument("--workers", type=int, default=max(1, min(4, (os.cpu_count() or 2) - 1)))
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args(argv)

    n_ic = N_ICENTIA if a.icentia is None else a.icentia
    seen, cache_files = BM.cached_patients(a.cache_dir)
    t0 = time.time()
    try:
        sel = select_new(a.extra, n_ic, a.raw, seen)
    except FileNotFoundError as e:
        print(f"no {e}: the selections of the ten earlier runs say which patients are not new. Run their "
              "--download-only first (beat_check_more, memory_trust_eval, memory_carry_eval, p_wave_eval, "
              "carry_fix_eval, template_guard_eval, real_check_eval, carry_recheck_eval, carry_final_eval, "
              "gap_search_eval).")
        return 1
    except BM.Transient as e:
        print(f"PhysioNet could not be reached ({e}). What was fetched is kept; run the same command again.")
        return 1
    size = sum(f.stat().st_size for p in sel["accepted"]
               for f in (a.extra / "icentia11k" / BM.rel(p)).parent.glob(f"{p}_s00.*"))
    print(f"  new Icentia11k patients: {len(sel['accepted'])} of {n_ic} ({size / 1e6:.0f} MB in {a.extra}), after "
          f"the {sel['left_out']} the ten earlier runs took or skipped; by split {sel['split']}; skipped "
          f"{dict(Counter(sel['skipped'].values()))}", flush=True)
    if len(sel["accepted"]) < n_ic:
        print("not enough new patients")
        return 1
    if a.download_only:
        return 0
    for p, what in ((a.gate_ckpt, "quality gate"), (a.beat_ckpt, "beat model")):
        if not p.exists():
            print(f"no {what} at {p}")
            return 1
    src = {}
    for ds, lim in (("edb", a.edb), ("fantasia", a.fantasia)):
        try:
            names, left = BM.records(ds, a.raw, seen)
        except FileNotFoundError:
            print(f"no {ds} under {a.raw}. Once:\n  python -m munji_ai.data.download {ds}")
            return 1
        src[ds] = names[:lim] if lim >= 0 else names
        print(f"  {ds}: {len(src[ds])} records (left out: {left or 'none'})", flush=True)
    cinc = D.cinc_records(a.cinc)
    if not cinc:
        print(f"no CinC 2015 records in {a.cinc}. Once:\n  mkdir -p {a.cinc} && curl -L -o "
              f"{a.cinc / 'training.zip'} {D.CINC_URL}\n  unzip -q {a.cinc / 'training.zip'} -d {a.cinc}")
        return 1
    seen_recs = [p for p in G.SEEN if (a.extra / "icentia11k" / BM.rel(p)).parent.exists()]
    if a.workers > 1:
        os.environ.setdefault("OMP_NUM_THREADS", "1")
    judged = a.icentia is None and a.edb == -1 and a.fantasia == -1
    print(f"  CinC 2015 {len(cinc)}; looked at already, reported: {seen_recs or 'none on disk'}; {a.workers} workers",
          flush=True)

    with vote(), M.versions():
        syn = TG.synthetic(BC.segmenter(a.beat_ckpt))
    gsyn = vote_synthetic()
    print(f"  synthetic: J {len(gsyn['slow'])} and K {len(gsyn['noise'])} streams, {time.time() - t0:.0f} s",
          flush=True)
    per, notes = {}, []
    run_jobs("cinc_job", [(str(p), a.gate_ckpt, a.beat_ckpt) for p in cinc], a.workers, per, notes, t0)
    jobs = ([("icentia_new", "icentia11k", f"{p}_s00", a.extra, a.gate_ckpt, a.beat_ckpt, i, True)
             for i, p in enumerate(sel["accepted"])]
            + [("edb", "edb", n, a.raw, a.gate_ckpt, a.beat_ckpt, i, True) for i, n in enumerate(src["edb"])]
            + [("fantasia", "fantasia", n, a.raw, a.gate_ckpt, a.beat_ckpt, i, True)
               for i, n in enumerate(src["fantasia"])]
            + [("icentia_seen", "icentia11k", f"{p}_s00", a.extra, a.gate_ckpt, a.beat_ckpt, 0, False)
               for p in seen_recs])
    run_jobs("record_job", jobs, a.workers, per, notes, t0)
    lines, passed, chosen = verdict(per, syn, gsyn, judged)
    with vote(), M.versions():
        pooled = {tag: G.pooled(per, tag) for tag, _ in SOURCES}
        tally = G.pause_tally(per)
        cinc_pooled = TG.pooled_cinc(per)
    print("\nWINDOW AGREEMENT BEFORE A PAUSE OR BRADYCARDIA ALERT: REAL ALERTS, TRUE PAUSES BUILT CLEAN INTO THE "
          "PATIENTS' OWN RECORDINGS, TRUE SLOW RHYTHMS AND PAUSES BUILT, AND CINC 2015'S ALARMS\n" + "\n".join(lines))
    if notes:
        print("  records not run: " + "; ".join(notes))
    a.out.mkdir(parents=True, exist_ok=True)
    path = a.out / OUT_FILE
    keep = {k: {kk: vv for kk, vv in r.items() if kk != "strips"} for k, r in per.items()}
    result = {"lines": lines, "passed": passed, "chosen": chosen, "judged": judged, "rule": list(RULE),
              "beat_ckpt": str(a.beat_ckpt), "beat_caches_here": cache_files, "icentia_new": sel["accepted"],
              "icentia_split": sel["split"], "icentia_skipped": sel["skipped"], "edb": src["edb"],
              "fantasia": src["fantasia"], "seen": seen_recs, "pooled": pooled, "pauses": tally,
              "clean": CFIN.clean_tally(per), "cinc": cinc_pooled, "cinc_sent": sent_pooled(per), "synthetic": syn,
              "vote_synthetic": gsyn, "records": keep, "notes": notes, "pictures": []}
    path.write_text(json.dumps(result, indent=1, default=float))           # kept even if the drawing fails
    result["pictures"] = draw(G.ordered_strips(per), a.out / PIC_DIR)
    path.write_text(json.dumps(result, indent=1, default=float))
    print(f"\n{time.time() - t0:.0f} s; results in {path}; pictures: {', '.join(result['pictures']) or 'none'}",
          flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
