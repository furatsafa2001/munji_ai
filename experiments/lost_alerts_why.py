"""Why the size memory that must earn its say lost real alerts on new patients.

    python experiments/lost_alerts_why.py

Why. memory_trust_eval.py (5 Dec 2026) judged qrs_detect.MEMORY_TRUST on patients nobody had looked at: false
alerts per 24 h 85.5 -> 36.2 on the new Icentia11k patients, but bar D failed (5 real labelled absence alerts lost,
in p02134_s00, p10327_s00 and p10818_s00) and bar B too (one true CinC 2015 bradycardia alarm no longer raised). It
stays off. This finds each lost alert again and shows what the detector did differently there. It changes nothing
and judges nothing: any change it suggests is judged again on patients nobody has looked at.

The expected answer, set before looking: in each lost alert's window, trust counted something inside the real gap
(absence) or between the slow beats (brady) that now did not, taken back by a recovery (search-back or
re-learning) while trust's memory had no say yet (under 3 beats, or under 2 s, often after a restart), where now's
memory turned it down by the size rule. The synthetic cases could not show it: their beats before the standstill
are all one size. With beats alternating 1.0 and 0.4 mV, the memory starts again at every beat, never has its say,
and trust counts the 0.25 mV P waves of the standstill (tests/test_lost_alerts_why.py).

What it does:
  1. From memory_trust_eval.json: the records where trust matched fewer real labelled alerts than now (bar D), and
     the CinC 2015 records whose true alarm now raised with the beat model check and trust did not (bar B).
  2. Each again, both versions, as memory_trust_eval.py ran them (the gate, the beat model, the beat model check,
     the decision layers): the lost alerts, each a real labelled alert an alert of now matched (its family, within
     30 s) and none of trust did. CinC: the alarm, and the first window now raised it in.
  3. For each: whether trust had the finding in any window within 30 s (yes: the decision layer did not send it;
     no: the detector did not see it); then, on the window of now's alert, both detectors with their trace on: the
     beats trust counted that now did not (inside now's gap for absence, anywhere for brady). For each such beat:
     how trust took it, what now did with it, trust's memory at that moment (beats held, their span, restarts
     before it in the window), its size against the patient's patch-on QRS, and its label. Its cause, the first
     that applies (set before looking):
        no say, size rule   trust took it by a recovery while its memory had no say, and now's size rule turned
                            it down
        no say, other line  trust took it by a recovery while its memory had no say; now stopped it on another
                            line
        knock-on            trust took it the normal way, over threshold 1: the levels were already different
                            (from beats taken before)
        other               anything else
     The alert's cause is that of the extra beat trust decided on first (a search-back looks back, so it is the
     order of the decisions, not of time); the others are counted.
  4. One strip per lost alert: the window, the labels by kind, now's beats, trust's beats with the extra ones
     circled, trust's memory restarts, and now's gap shaded.

Reads checkpoints/memory_trust/memory_trust_eval.json and the same records; writes
checkpoints/memory_trust/lost_alerts_why.json and checkpoints/memory_trust/lost_alerts_why/lost_N.png. Runs the
gate and the beat model on those records only: minutes.

--zoom KEY (added 5 Dec 2026, after the strips: p02134_s00's labelled gap is 13.6 s, and an artifact burst set
the strip's scale, so whether what trust counted in it are beats or noise could not be seen). One lost alert of
the record (--which, from lost_alerts_why.json) close up, no model:
  - the labelled gap that overlaps now's gap, from 4 s before to 2 s after, on a scale set by the signal there
    (0.5th to 99.5th percentile), so an artifact burst is cut off instead of flattening the rest;
  - the shapes: the labelled beats of the 10 s before the gap (their mean: the template) against the beats trust
    counted in the gap; the same at 100 random points of the gap (none within 150 ms of a beat trust counted), as
    the baseline for no beat. Twice: the whole beat (R +/- 0.25 s, as seen: its correlation with the template,
    best within 40 ms), and the sharp band (15 to 40 Hz, the notch sign's band, where a QRS keeps its energy and a
    P wave or a slow wave has almost none; Thakor, Webster and Tompkins 1984: the QRS is best at 17 Hz): its sharp
    size, peak to valley there over R +/- 60 ms, against the labelled beats'. On the whole beat a P wave looks
    like a QRS (both are one bump: 0.89 in a built standstill); its sharp size does not (0.12 there, against 1.0
    for beats the labels left out, built). The sharp band's correlation is kept in the file, not read: the
    filter's own ringing makes any bump look alike there (0.78 for those P waves);
  - the RR intervals over time: the labelled beats before the gap, now's and trust's in it;
  - sizes (peak to valley, as the detector reads them), and the gap's own peak to valley against the 0.5 mV
    quiet line.
It judges nothing. How to read it (set before looking): a sharp size like the labelled beats' and well above the
random points', a beat the labels left out; near the random points', not a QRS (a P wave or a slow wave if the
whole beat is alike, noise if not).
Writes checkpoints/memory_trust/lost_alerts_why/zoom_NAME_T.png and lost_alerts_why_zoom.json.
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
import detector_compare as D  # noqa: E402
import memory_trust_eval as MT  # noqa: E402
import missed_beats_why as MW  # noqa: E402

from munji_ai import config as C  # noqa: E402

FS = C.TARGET_FS
WIN = int(C.RULES_WINDOW_SEC * FS)
STEP = int(C.RULES_STRIDE_SEC * FS)
CHECK = MT.CHECK
VERSIONS = MT.VERSIONS
CAUSES = ("no say, size rule", "no say, other line", "knock-on", "other")
EXPECTED = "no say, size rule"
RECOVERED = {"accepted: search-back", "accepted: relearn"}
DS_OF = {"icentia_new": "icentia11k", "edb": "edb", "fantasia": "fantasia"}
CINC_FAMILY = {"asystole": "absence", "bradycardia": "brady", "tachycardia": "tachy"}
BEFORE_SEC = 300.0                                   # the alerts of each version shown before a lost one
OUT_FILE = "lost_alerts_why.json"
PIC_DIR = "lost_alerts_why"
PER_PAGE = 6
NOW_COLOUR, TRUST_COLOUR, EXTRA_COLOUR, GAP_COLOUR = "black", "#56B4E9", MW.TURNED_COLOUR, "0.88"   # Okabe-Ito
ZOOM_BEFORE_SEC, ZOOM_AFTER_SEC = 4.0, 2.0          # the zoom, around the labelled gap
SHAPE_SEC, SHARP_SEC, SHIFT_SEC, TEMPLATE_SEC = 0.25, 0.1, 0.04, 10.0
RANDOM_N, RANDOM_SEED = 100, 0
ZOOM_FILE = "lost_alerts_why_zoom.json"


# ------------------------------------------------------------------ which alerts were lost (pure)
def lost_from_verdict(js: dict) -> tuple:
    """([(record key, the families trust matched fewer real labelled alerts of)], [CinC record names whose true
    alarm now raised with the beat model check and trust did not]), from memory_trust_eval.json."""
    recs, cinc = [], []
    for key, r in sorted(js.get("records", {}).items()):
        if key.startswith("cinc/"):
            a, b = r.get("now", {}), r.get("trust", {})
            if a.get("true") and a.get("raised", {}).get(CHECK) and not b.get("raised", {}).get(CHECK):
                cinc.append(key.split("/", 1)[1])
            continue
        fams = [f for f in MT.FAMILIES
                if r["trust"][CHECK]["caught_real"].get(f, 0) < r["now"][CHECK]["caught_real"].get(f, 0)]
        if fams:
            recs.append((key, fams))
    return recs, cinc


def lost_alerts(labelled: list, eng_now: list, eng_trust: list) -> list:
    """The real labelled alerts an alert of now matched (its family, within MATCH_SEC) and none of trust did, each
    with t_now: the time of now's matching alert nearest it."""
    from munji_ai.eval.eval_rules_holter import MATCH_SEC

    out = []
    for a in labelled:
        t, fam = a["t"], a["family"]
        if not a["real"] or not BC.W.matched(t, fam, eng_now) or BC.W.matched(t, fam, eng_trust):
            continue
        near = [u for u, f in eng_now if f == fam and abs(u - t) <= MATCH_SEC]
        out.append({**a, "t_now": float(min(near, key=lambda u: abs(u - t)))})
    return out


# ------------------------------------------------------------------ the detector on one window (pure)
def memory_states(trace: list, trust: bool) -> list:
    """Before each trace event: (the size memory's beats [(R, size)], whether it had its say), replayed as
    qrs_detect keeps them without a patch-on size, as the rate engine runs here."""
    from munji_ai.rules import qrs_detect as Q

    need = Q.MEMORY_MIN_SEC * FS
    held, out = [], []
    for _, r, what, size, _ in trace:
        say = (len(held) >= Q.MEMORY_MIN_BEATS and held[-1][0] - held[0][0] >= need) if trust else bool(held)
        out.append((list(held), bool(say)))
        if what in MW.MEMORY_IN or what == "memory: carried":
            held.append((int(r), float(size)))
            del held[:-MW.MEMORY_LEN]
        elif what == "memory: restarted":
            held = [(int(r), float(size))]
        elif what == "memory: aged out" and held:
            held.pop(0)
    return out


def traced(x: np.ndarray, trust: bool) -> dict:
    """The rate engine's detector on one window under one version, with its trace on; its report; and whether the
    trace left the beats as they are without it."""
    from munji_ai.rules import qrs_detect as Q
    from munji_ai.rules import rate_engine as R

    keep = Q.MEMORY_TRUST
    try:
        Q.MEMORY_TRUST = bool(trust)
        trace = []
        peaks, _ = Q.detect_qrs(x, FS, min_amp_mv=C.QRS_MIN_AMP_MV, count_rejected=True, trace=trace)
        rep = R.analyse(x, FS)
        same = bool(np.array_equal(peaks, R.detect_beats(x, FS)[0]))
    finally:
        Q.MEMORY_TRUST = keep
    return {"peaks": np.asarray(peaks, np.int64), "trace": trace, "rep": rep, "same": same}


def quiet_gap(x: np.ndarray, peaks: np.ndarray):
    """The longest quiet gap over the pause line, (start, end) in samples, as rate_engine.analyse reads it; None."""
    from munji_ai.rules import rate_engine as R

    edges = np.concatenate([[0], np.asarray(peaks, np.int64), [len(x) - 1]])
    after, before = int(0.45 * FS), int(0.25 * FS)
    best, span = 0, None
    for i in range(len(edges) - 1):
        g = int(edges[i + 1] - edges[i])
        if g / FS <= R.PAUSE_WARNING_SEC:
            continue
        a = edges[i] + (after if i > 0 else 0)
        b = edges[i + 1] - (before if i + 1 < len(edges) - 1 else 0)
        inner = x[a:b] if b > a else x[edges[i]:edges[i + 1]]
        if not (inner.size and float(np.ptp(inner)) >= R.ABSENCE_MAX_PTP_MV) and g > best:
            best, span = g, (int(edges[i]), int(edges[i + 1]))
    return span


def extra_beat(p: int, d_now: dict, d_trust: dict, states: list, ann: np.ndarray, sym, size_mv) -> dict:
    """One beat trust counted that now did not: how trust took it, what now did with it, trust's memory then, and
    its cause (CAUSES)."""
    tt, nt = d_trust["trace"], d_now["trace"]
    idx = MW.nearest(p, MW.candidate_events(tt)) or []
    acc = next((i for i in idx if tt[i][2].startswith("accepted")), None)
    how = tt[acc][2] if acc is not None else "not traced"
    held, say = states[acc] if acc is not None else ([], False)
    nidx = MW.nearest(p, MW.candidate_events(nt))
    now_line = "not candidate" if nidx is None else MW.reason_of([nt[i][2] for i in nidx])
    size = float(tt[acc][3]) if acc is not None else float("nan")
    if how in RECOVERED and not say:
        cause = "no say, size rule" if now_line == "size rule" else "no say, other line"
    elif how == "accepted: normal":
        cause = "knock-on"
    else:
        cause = "other"
    known = size_mv is not None and np.isfinite(size_mv) and size_mv > 0
    return {"at": int(p), "how": how, "now": now_line, "decided": len(tt) if acc is None else int(acc),
            "held": len(held), "span_s": round((held[-1][0] - held[0][0]) / FS, 2) if held else 0.0,
            "say": bool(say), "restarts": 0 if acc is None else sum(e[2] == "memory: restarted" for e in tt[:acc]),
            "size_mv": round(size, 3), "of_patient": round(size / size_mv, 2) if known else None,
            "label": MW.label_of(int(p), ann, sym) or "not labelled", "cause": cause}


def explain(x: np.ndarray, family: str, ann=None, sym=None, size_mv=None) -> dict:
    """One window under both versions: each one's beats, findings and rate; now's quiet gap; trust's memory
    restarts; the beats trust counted that now did not (inside now's gap for absence, anywhere otherwise), each as
    extra_beat gives it, in the order trust decided on them; and the window's cause, the first one's."""
    x = np.asarray(x, float)
    ann = np.zeros(0, np.int64) if ann is None else np.asarray(ann, np.int64)
    sym = np.asarray(["?"] * ann.size if sym is None else sym, dtype=object)
    d_now, d_trust = traced(x, False), traced(x, True)
    gap = quiet_gap(x, d_now["peaks"])
    extra = d_trust["peaks"][~BC.W.near(d_trust["peaks"], d_now["peaks"])]
    if family == "absence":
        extra = extra[(extra > gap[0]) & (extra < gap[1])] if gap else extra[:0]
    states = memory_states(d_trust["trace"], True)
    beats = sorted((extra_beat(int(p), d_now, d_trust, states, ann, sym, size_mv) for p in extra),
                   key=lambda e: e["decided"])

    def side(d):
        return {"beats": [int(p) for p in d["peaks"]], "kinds": sorted(d["rep"].kinds()),
                "bpm": float(d["rep"].bpm), "same": d["same"]}

    return {"now": side(d_now), "trust": side(d_trust), "gap": list(gap) if gap else None, "extra": beats,
            "gone": [int(p) for p in d_now["peaks"][~BC.W.near(d_now["peaks"], d_trust["peaks"])]],
            "restarts": sorted({int(e[1]) for e in d_trust["trace"] if e[2] == "memory: restarted"}),
            "cause": beats[0]["cause"] if beats else "no extra beat",
            "causes": dict(Counter(b["cause"] for b in beats))}


# ------------------------------------------------------------------ one record, both versions
def findings_near(rec: dict, t: float, family: str) -> list:
    """(window end, now has it, trust has it) for every window ending within MATCH_SEC of t, as version_run reads
    each: a finding of the family the decision layer sends, in the beat model check's report (brady: in a window
    the gate passed, as the decision layer counts it)."""
    from munji_ai.eval.eval_rules_holter import MATCH_SEC

    import gate_rule_eval as G

    sig, bm, p5 = rec["sig"], rec["bm"], rec["p5"]
    cum, cov = rec["skip_cum"], rec["cov_cum"]
    lo = max(0, -(-(int(round((t - MATCH_SEC) * FS)) - WIN) // STEP) * STEP)
    hi = min(len(sig) - WIN, (int(round((t + MATCH_SEC) * FS)) - WIN) // STEP * STEP)
    rows = []
    try:
        for s in range(lo, hi + 1, STEP):
            if cum[s + WIN] - cum[s]:
                continue
            ok = G.usable(p5, s, WIN)["mean"] if p5 is not None else True
            whole = cov[s + WIN] - cov[s] == 0
            inside = bm[np.searchsorted(bm, s):np.searchsorted(bm, s + WIN)] - s
            has = {}
            for v in VERSIONS:
                MT.set_version(v)
                rep = BC.reports(sig[s:s + WIN], inside, whole)[CHECK]
                has[v] = MW.has_alert_finding(rep, family) and (bool(ok) or family != "brady")
            rows.append(((s + WIN) / FS, has["now"], has["trust"]))
    finally:
        MT.set_version("now")
    return rows


def explain_record(key: str, rec: dict, verdict_rec: dict | None = None) -> tuple:
    """(one result per lost alert, a strip to draw for each) for a record run under both versions (rerun's
    dict); verdict_rec: the record in memory_trust_eval.json, to check its labelled alerts are the same."""
    labelled = rec["labelled"]
    lost = lost_alerts(labelled, rec["runs"]["now"]["eng"][CHECK], rec["runs"]["trust"]["eng"][CHECK])
    same = verdict_rec is None or (
        [(round(a["t"], 3), a["family"], bool(a["real"])) for a in labelled]
        == [(round(a["t"], 3), a["family"], bool(a["real"])) for a in verdict_rec.get("labelled", [])])
    out, strips = [], []
    for a in lost:
        rows = findings_near(rec, a["t"], a["family"])
        s = int(round(a["t_now"] * FS)) - WIN
        x = np.asarray(rec["sig"][s:s + WIN], float)
        sel = (rec["beats"] >= s) & (rec["beats"] < s + WIN)
        ann = rec["beats"][sel] - s
        sym = rec["sym"][sel] if rec.get("sym") is not None else None
        d = explain(x, a["family"], ann, sym, rec["size"])
        alerts = {v: [round(float(t), 1) for t, f in rec["runs"][v]["eng"][CHECK]
                      if f == a["family"] and a["t"] - BEFORE_SEC <= t <= a["t"] + BEFORE_SEC / 10] for v in VERSIONS}
        r = {"key": key, "family": a["family"], "t": float(a["t"]), "t_now": a["t_now"], "why_real": a["why"],
             "start": s, "where": "decision layer" if any(tr for _, _, tr in rows) else "detector",
             "windows": len(rows), "now_windows": sum(n for _, n, _ in rows),
             "trust_windows": sum(tr for _, _, tr in rows), "alerts_near": alerts, "size_mv": rec["size"],
             "same_as_verdict": bool(same), "detail": d}
        out.append(r)
        strips.append((x, s / FS, ann, sym, d, headline(r)))
    return out, strips


def rerun(ds: str, name: str, raw: Path, gate_ckpt: Path, beat_ckpt: Path) -> dict:
    """One record as memory_trust_eval.record_job runs it, both versions, keeping what explain_record needs."""
    from munji_ai.data import template_pairs as TP
    from munji_ai.eval import eval_rules_holter as H

    sig, beats, skip = BC.W.load(name, raw, ds)
    beats = np.sort(np.asarray(beats, np.int64))
    valid = ~H.missing_mask(ds, name, raw, len(sig))
    _, wide = TP.templates_from_signal(sig, FS, (), TP.TEMPLATE_SEARCH_SEC)
    size = TP.patient_qrs_mv(wide, FS)
    p5 = BC.RG.gate_blocks(gate_ckpt, sig)
    bm, covered, errors = BC.beat_model_beats(sig, p5, valid, BC.segmenter(beat_ckpt))
    bm = np.sort(np.asarray(bm, np.int64))
    pos, sym = MW.labels_with_symbols(ds, name, raw, len(sig))
    return assemble(sig, beats, skip, p5, bm, covered, size, sym if np.array_equal(pos, beats) else None, errors)


def assemble(sig, beats, skip, p5, bm, covered, size, sym=None, errors=0, real=None) -> dict:
    """The record under both versions (memory_trust_eval.version_run) and its labelled alerts, real or not as
    size05_real_eval.is_real says (real: a function (family, x, ann) -> bool in its place, for tests)."""
    runs = {}
    try:
        for v in VERSIONS:
            MT.set_version(v)
            runs[v] = MT.version_run(sig, beats, skip, p5, bm, covered)
    finally:
        MT.set_version("now")
    labelled = []
    for t, fam in runs["now"]["ref"]:
        e = int(round(t * FS))
        s = max(0, e - WIN)
        ann = beats[(beats >= s) & (beats < e)] - s
        ok, why = (real(fam, sig[s:e], ann), "given") if real else MT.S5.is_real(fam, sig[s:e], ann, size)
        labelled.append({"t": float(t), "family": fam, "real": bool(ok), "why": why})
    return {"sig": np.asarray(sig, float), "beats": np.asarray(beats, np.int64), "sym": sym, "bm": bm, "p5": p5,
            "skip_cum": np.concatenate([[0], np.cumsum(skip)]),
            "cov_cum": np.concatenate([[0], np.cumsum(~np.asarray(covered, bool))]),
            "size": float(size) if size is not None else None, "runs": runs, "labelled": labelled,
            "errors": errors}


# ------------------------------------------------------------------ CinC 2015
def cinc_windows(x: np.ndarray, bm: np.ndarray, covered: np.ndarray, kinds: set, lo: int) -> list:
    """(start, now raises it, trust raises it) for every window from lo, as beat_check_eval.cinc_job reads them."""
    rows = []
    try:
        for s in range(lo, len(x) - WIN + 1, STEP):
            whole = bool(covered[s:s + WIN].all())
            inside = bm[(bm >= s) & (bm < s + WIN)] - s
            has = {}
            for v in VERSIONS:
                MT.set_version(v)
                has[v] = bool(BC.reports(x[s:s + WIN], inside, whole)[CHECK].kinds() & kinds)
            rows.append((s, has["now"], has["trust"]))
    finally:
        MT.set_version("now")
    return rows


def cinc_explained(name: str, x: np.ndarray, bm: np.ndarray, covered: np.ndarray, kind: str, lo: int,
                   alarm_kinds: set, lead: str = "") -> tuple:
    """(the result, its strip) for one CinC record whose true alarm trust no longer raises."""
    rows = cinc_windows(x, np.asarray(bm, np.int64), np.asarray(covered, bool), alarm_kinds, lo)
    first = next((s for s, a, b in rows if a and not b), None)
    family = CINC_FAMILY.get(kind, kind)
    d = explain(x[first:first + WIN], family) if first is not None else None
    r = {"key": f"cinc/{name}", "family": family, "kind": kind, "lead": lead, "t": D.CINC_BEFORE_SEC,
         "t_now": None if first is None else (first + WIN) / FS, "start": first, "where": "detector",
         "windows": len(rows), "now_windows": sum(a for _, a, _ in rows), "trust_windows": sum(b for _, _, b in rows),
         "size_mv": None, "detail": d}
    strip = None if d is None else (np.asarray(x[first:first + WIN], float), first / FS, None, None, d, headline(r))
    return r, strip


def cinc_lost(path: Path, gate_ckpt: Path, beat_ckpt: Path) -> tuple:
    """One CinC 2015 record read as beat_check_eval.cinc_job reads it; then cinc_explained."""
    import wfdb

    from munji_ai.data.preprocess import model_path
    from munji_ai.eval import eval_rules_challenge2015 as E

    rec = wfdb.rdrecord(str(Path(path).with_suffix("")))
    kind, _ = E._alarm(rec.comments or [])
    ch = E._pick_lead(rec.sig_name)
    fs = int(round(rec.fs))
    raw = np.asarray(rec.p_signal[:int(D.CINC_BEFORE_SEC * fs), ch], float)
    x = model_path(np.nan_to_num(raw), fs)
    valid = ~np.isnan(raw)
    if len(x) != len(raw):
        valid = valid[np.minimum((np.arange(len(x)) * len(raw) // len(x)), len(raw) - 1)]
    p5 = BC.RG.gate_blocks(gate_ckpt, x)
    bm, covered, _ = BC.beat_model_beats(x, p5, valid, BC.segmenter(beat_ckpt))
    lo = int((D.CINC_BEFORE_SEC - E.LOOKBACK_SEC) * FS)
    return cinc_explained(Path(path).stem, x, bm, covered, kind, lo, E.ALARMS[kind], rec.sig_name[ch])


# ------------------------------------------------------------------ what it found
def headline(r: dict) -> str:
    d = r["detail"]
    at = f"alarm at {r['t']:.0f} s" if r["key"].startswith("cinc/") else f"at {r['t']:.0f} s"
    head = f"{r['key']}, {r['family']} {at}: the {r['where']}"
    if d is None:
        return head + "; no window where now raised it and trust did not"
    n = len(d["extra"])
    if r["family"] == "absence" and d["gap"]:
        head += f"; trust counted {n} in now's {(d['gap'][1] - d['gap'][0]) / FS:.1f} s gap"
    else:
        head += f"; now {d['now']['bpm']:.0f} bpm, trust {d['trust']['bpm']:.0f} bpm ({n} more beats)"
    return head + f"; first: {d['cause']}"


def summary(results: list) -> list:
    lines = []
    for r in results:
        d = r["detail"]
        lines.append(f"{headline(r)}")
        span = "in the 50 s before the alarm" if r["key"].startswith("cinc/") else "within 30 s"
        lines.append(f"  windows {span}: trust read it in {r['trust_windows']} of {r['windows']}, now in "
                     f"{r['now_windows']}" + (f"; alerts of the family, now {r['alerts_near']['now']}, trust "
                                              f"{r['alerts_near']['trust']}" if r.get("alerts_near") else ""))
        if d is None:
            continue
        if not d["extra"]:
            lines.append(f"  no extra beat; now {d['now']['kinds']}, trust {d['trust']['kinds']}")
            continue
        e = d["extra"][0]
        of = f" ({e['of_patient']} of the patient's QRS)" if e["of_patient"] is not None else ""
        lines.append(f"  first decided: {e['size_mv']:.2f} mV{of}, {e['label']}, {e['how']}, the memory holding "
                     f"{e['held']} beat{'' if e['held'] == 1 else 's'} over {e['span_s']:.1f} s "
                     f"({'its say' if e['say'] else 'no say'}; {e['restarts']} restarts before it); now: {e['now']}")
        lines.append(f"  cause: {d['cause']}; all its extra beats: {d['causes']}; memory restarts in the window: "
                     f"{len(d['restarts'])}")
    done = [r for r in results if r["detail"] is not None]
    extra = [e for r in done for e in r["detail"]["extra"]]
    lines.append("")
    lines.append(f"By lost alert: {dict(Counter(r['detail']['cause'] for r in done))}; where: "
                 f"{dict(Counter(r['where'] for r in results))}")
    if extra:
        ratios = [e["of_patient"] for e in extra if e["of_patient"] is not None]
        said = sum(e["say"] for e in extra)
        lines.append(f"Extra beats: {len(extra)}; labels {dict(Counter(e['label'] for e in extra))}; taken by "
                     f"{dict(Counter(e['how'] for e in extra))}; the memory had its say at {said}"
                     + (f"; size against the patient's QRS, median {np.median(ratios):.2f}" if ratios else ""))
    hits = sum(r["detail"]["cause"] == EXPECTED for r in done)
    lines.append(f"The expected answer ({EXPECTED}, set before looking): {hits} of {len(results)} lost alerts")
    return lines


def draw(ax, x: np.ndarray, t0: float, ann, sym, d: dict, head: str, robust: bool = False) -> None:
    """One window: the ECG; the labels under it by kind; over it now's beats, then trust's, the ones only trust
    counted circled; trust's memory restarts; now's gap shaded. robust: the scale from the 0.5th to 99.5th
    percentile, so an artifact burst is cut off instead of flattening the rest."""
    x = np.asarray(x, float)
    tt = t0 + np.arange(len(x)) / FS
    if robust:
        bot, top = (float(v) for v in np.percentile(x, [0.5, 99.5]))
    else:
        top, bot = float(np.max(x)), float(np.min(x))
    h = max(top - bot, 0.2)
    if d["gap"]:
        ax.axvspan(t0 + d["gap"][0] / FS, t0 + d["gap"][1] / FS, color=GAP_COLOUR, lw=0)
    ax.plot(tt, x, lw=0.6, color="0.25")
    ann = np.zeros(0, np.int64) if ann is None else np.asarray(ann, np.int64)
    sym = np.asarray(["?"] * ann.size if sym is None else sym, dtype=object)
    for k in [*MW.LABEL_COLOURS, None]:
        m = np.isin(sym, list(MW.LABEL_COLOURS), invert=True) if k is None else sym == k
        if np.any(m):
            ax.vlines(t0 + ann[m] / FS, bot - 0.14 * h, bot - 0.04 * h, color=MW.LABEL_COLOURS.get(k, MW.OTHER_COLOUR),
                      lw=1.4)
    ax.vlines(t0 + np.asarray(d["now"]["beats"]) / FS, top + 0.04 * h, top + 0.14 * h, color=NOW_COLOUR, lw=1.2)
    tb = np.asarray(d["trust"]["beats"], np.int64)
    ex = np.asarray([e["at"] for e in d["extra"]], np.int64)
    ax.vlines(t0 + tb[~np.isin(tb, ex)] / FS, top + 0.18 * h, top + 0.28 * h, color=TRUST_COLOUR, lw=1.2)
    if ex.size:
        ax.vlines(t0 + ex / FS, top + 0.18 * h, top + 0.28 * h, color=EXTRA_COLOUR, lw=1.6)
        ax.plot(t0 + ex / FS, x[ex], ls="none", marker="o", mfc="none", mec=EXTRA_COLOUR, ms=8, mew=1.3)
    if d["restarts"]:
        rs = np.asarray(d["restarts"], np.int64)
        ax.plot(t0 + rs / FS, np.full(rs.size, top + 0.34 * h), ls="none", marker="v", color="black", ms=4)
    ax.set_title(head, fontsize=8, loc="left")
    ax.set_xlim(t0, t0 + len(x) / FS)
    ax.set_ylim(bot - 0.18 * h, top + 0.40 * h)
    ax.set_ylabel("mV", fontsize=8)
    ax.tick_params(labelsize=8)


def pictures(strips: list, out: Path) -> list:
    """The strips, PER_PAGE to a file; each (x, t0, ann, sym, detail, head)."""
    strips = [s for s in strips if s is not None]
    if not strips:
        return []
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    colours = [*MW.LABEL_COLOURS.values(), MW.OTHER_COLOUR, NOW_COLOUR, TRUST_COLOUR, EXTRA_COLOUR]
    handles = ([Line2D([], [], color=c, lw=2) for c in colours]
               + [Line2D([], [], ls="none", marker="v", color="black", ms=5), Patch(color=GAP_COLOUR)])
    names = ([f"label {k}" for k in MW.LABEL_COLOURS] + ["other label", "now's beats", "trust's beats",
                                                         "counted by trust only", "trust's memory restarted",
                                                         "now's gap"])
    out.mkdir(parents=True, exist_ok=True)
    files = []
    for page in range(0, len(strips), PER_PAGE):
        part = strips[page:page + PER_PAGE]
        tall = 2.3 * len(part) + 0.7
        fig, axes = plt.subplots(len(part), 1, figsize=(12, tall), squeeze=False)
        for ax, s in zip(axes[:, 0], part):
            draw(ax, *s)
        axes[-1, 0].set_xlabel("s in the record (the 40 s window of now's alert)", fontsize=8)
        fig.legend(handles, names, loc="upper center", ncol=5, frameon=False, fontsize=8)
        fig.tight_layout(rect=(0, 0, 1, 1 - 0.7 / tall))
        f = out / f"lost_{page // PER_PAGE + 1}.png"
        fig.savefig(f, dpi=110)
        plt.close(fig)
        files.append(str(f))
    return files


# ------------------------------------------------------------------ the zoom
def labelled_gap(ann: np.ndarray, n: int, near=None) -> tuple:
    """The longest gap between labels (the window's edges count), (start, end) in samples; with near, the longest
    of those that overlap it."""
    edges = np.concatenate([[0], np.sort(np.asarray(ann, np.int64)), [n - 1]])
    gaps = [(int(edges[i]), int(edges[i + 1])) for i in range(len(edges) - 1)]
    if near is not None:
        gaps = [g for g in gaps if min(g[1], near[1]) > max(g[0], near[0])] or gaps
    return max(gaps, key=lambda g: g[1] - g[0])


def shape(x: np.ndarray, r: int, half: float = SHAPE_SEC):
    """R +/- half (s), less its median; None too near an edge."""
    h = int(half * FS)
    if r - h < 0 or r + h + 1 > len(x):
        return None
    s = np.asarray(x[r - h:r + h + 1], float)
    return s - np.median(s)


def best_corr(x: np.ndarray, r: int, tmpl: np.ndarray, half: float = SHAPE_SEC) -> float:
    """The highest correlation with the template within SHIFT_SEC of r (nan: none could be read)."""
    k = int(SHIFT_SEC * FS)
    best = np.nan
    for dr in range(-k, k + 1):
        s = shape(x, r + dr, half)
        if s is None or np.std(s) == 0:
            continue
        c = float(np.corrcoef(s, tmpl)[0, 1])
        best = c if not np.isfinite(best) else max(best, c)
    return best


def sharp_size(bp: np.ndarray, r: int) -> float:
    """Peak to valley of the sharp band around r, over the rate engine's QRS window (R +/- QRS_AMP_HALF_MS)."""
    h = int(C.QRS_AMP_HALF_MS / 1000 * FS)
    seg = bp[max(0, r - h):min(len(bp), r + h + 1)]
    return float(np.ptp(seg)) if seg.size else np.nan


def zoom_detail(x: np.ndarray, ann: np.ndarray, sym, family: str, size_mv) -> dict:
    """The labelled gap that overlaps now's gap, and what each version counted in it against the labelled beats
    before it: shape, size and rhythm (see --zoom in the module docstring)."""
    from munji_ai.rules import notch_sign as NS
    from munji_ai.rules import rate_engine as R

    x = np.asarray(x, float)
    ann = np.asarray(ann, np.int64)
    sym = np.asarray(["?"] * ann.size if sym is None else sym, dtype=object)
    d = explain(x, family, ann, sym, size_mv)
    lg = labelled_gap(ann, len(x), tuple(d["gap"]) if d["gap"] else None)
    lab = ann[(ann <= lg[0]) & (ann >= lg[0] - int(TEMPLATE_SEC * FS))]
    bp = NS.band(x, FS)

    def mean_shape(v, half):
        segs = [g for g in (shape(v, int(r), half) for r in lab) if g is not None]
        return np.mean(segs, axis=0) if segs else None

    tmpl, tmpl_bp = mean_shape(x, SHAPE_SEC), mean_shape(bp, SHARP_SEC)
    lab_sharp = float(np.median([sharp_size(bp, int(r)) for r in lab])) if lab.size else np.nan

    def inside(b):
        b = np.asarray(b, np.int64)
        return b[(b > lg[0] + MW.TOL) & (b < lg[1] - MW.TOL)]

    tb, nb = inside(d["trust"]["beats"]), inside(d["now"]["beats"])
    h = int(SHAPE_SEC * FS)
    rnd = np.random.default_rng(RANDOM_SEED)
    pts = rnd.integers(lg[0] + h, lg[1] - h, RANDOM_N) if lg[1] - lg[0] > 2 * h + 1 else np.zeros(0, np.int64)
    pts = pts[~BC.W.near(pts, tb)] if tb.size else pts
    corr = [best_corr(x, int(r), tmpl) for r in tb] if tmpl is not None else []
    rand = [best_corr(x, int(r), tmpl) for r in pts] if tmpl is not None else []
    sharp = [best_corr(bp, int(r), tmpl_bp, SHARP_SEC) for r in tb] if tmpl_bp is not None else []
    sharp_rand = [best_corr(bp, int(r), tmpl_bp, SHARP_SEC) for r in pts] if tmpl_bp is not None else []
    ok = np.isfinite(lab_sharp) and lab_sharp > 0
    ratio = [sharp_size(bp, int(r)) / lab_sharp for r in tb] if ok else []
    ratio_rand = [sharp_size(bp, int(r)) / lab_sharp for r in pts] if ok else []
    a = lg[0] + (int(0.45 * FS) if lg[0] > 0 else 0)
    b = lg[1] - (int(0.25 * FS) if lg[1] < len(x) - 1 else 0)

    def med(v):
        v = [float(u) for u in v if np.isfinite(u)]
        return round(float(np.median(v)), 3) if v else None

    def span(v):
        v = [float(u) for u in v if np.isfinite(u)]
        return [round(min(v), 3), round(max(v), 3)] if v else None

    return {"detail": d, "gap": list(lg), "gap_s": round((lg[1] - lg[0]) / FS, 2),
            "gap_ptp_mv": round(float(np.ptp(x[a:b])), 3) if b > a else None,
            "before": {"n": int(lab.size), "labels": dict(Counter(str(sym[np.searchsorted(ann, r)]) for r in lab)),
                       "size_mv": med(R.qrs_amplitudes_mv(x, lab, FS)) if lab.size else None,
                       "rr_s": med(np.diff(lab) / FS), "rr_span": span(np.diff(lab) / FS)},
            "now_in": [int(r) for r in nb], "trust_in": [int(r) for r in tb],
            "trust_size_mv": med(R.qrs_amplitudes_mv(x, tb, FS)) if tb.size else None,
            "trust_rr_s": med(np.diff(tb) / FS), "trust_rr_span": span(np.diff(tb) / FS),
            "corr": [round(float(c), 3) for c in corr], "corr_median": med(corr), "corr_span": span(corr),
            "random_median": med(rand), "random_span": span(rand), "random_n": len(rand),
            "sharp": [round(float(c), 3) for c in sharp], "sharp_median": med(sharp), "sharp_span": span(sharp),
            "sharp_random_median": med(sharp_rand), "sharp_random_span": span(sharp_rand),
            "sharp_ratio_median": med(ratio), "sharp_ratio_span": span(ratio),
            "sharp_ratio_random_median": med(ratio_rand), "sharp_ratio_random_span": span(ratio_rand),
            "template": None if tmpl is None else [round(float(v), 4) for v in tmpl],
            "template_sharp": None if tmpl_bp is None else [round(float(v), 4) for v in tmpl_bp], "size_mv": size_mv}


def zoom_lines(z: dict, key: str, t0: float) -> list:
    g0, g1 = (t0 + v / FS for v in z["gap"])
    bf = z["before"]
    pat = f"; the patient's patch-on QRS {z['size_mv']:.2f} mV" if z.get("size_mv") else ""
    return [f"{key}: the labelled gap {g0:.1f} to {g1:.1f} s ({z['gap_s']:.1f} s); peak to valley inside it "
            f"{z['gap_ptp_mv']} mV (the quiet line 0.5 mV){pat}",
            f"  the {bf['n']} labelled beats of the {TEMPLATE_SEC:.0f} s before it {bf['labels']}: size median "
            f"{bf['size_mv']} mV; RR median {bf['rr_s']} s {bf['rr_span']}",
            f"  in the gap, now counted {len(z['now_in'])}, trust {len(z['trust_in'])}: trust's size median "
            f"{z['trust_size_mv']} mV; RR median {z['trust_rr_s']} s {z['trust_rr_span']}",
            f"  against the labelled beats, trust's beats in the gap and {z['random_n']} random points of it:",
            f"    whole beat (R +/- {SHAPE_SEC:.2f} s), correlation best within {SHIFT_SEC * 1000:.0f} ms: median "
            f"{z['corr_median']} {z['corr_span']}; random {z['random_median']} {z['random_span']}",
            f"    sharp size (15 to 40 Hz, R +/- {C.QRS_AMP_HALF_MS} ms) over the labelled beats': median "
            f"{z['sharp_ratio_median']} {z['sharp_ratio_span']}; random {z['sharp_ratio_random_median']} "
            f"{z['sharp_ratio_random_span']}"]


def crop(d: dict, lo: int, hi: int) -> dict:
    """explain's detail with every position moved to start at lo, and only those in [lo, hi) kept."""
    def keep(v):
        return [int(p) - lo for p in v if lo <= int(p) < hi]

    gap = d["gap"]
    return {**d, "now": {**d["now"], "beats": keep(d["now"]["beats"])},
            "trust": {**d["trust"], "beats": keep(d["trust"]["beats"])},
            "extra": [{**e, "at": int(e["at"]) - lo} for e in d["extra"] if lo <= int(e["at"]) < hi],
            "restarts": keep(d["restarts"]),
            "gap": None if gap is None else [max(gap[0], lo) - lo, min(gap[1], hi) - lo]}


def draw_zoom(z: dict, x: np.ndarray, t0: float, ann, sym, head: str, path: Path) -> str:
    """The zoom's picture: the gap close up; the shapes; the RR intervals over time."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    x = np.asarray(x, float)
    ann = np.asarray(ann, np.int64)
    sym = np.asarray(["?"] * ann.size if sym is None else sym, dtype=object)
    lo = max(0, z["gap"][0] - int(ZOOM_BEFORE_SEC * FS))
    hi = min(len(x), z["gap"][1] + int(ZOOM_AFTER_SEC * FS))
    fig = plt.figure(figsize=(13, 7))
    grid = fig.add_gridspec(2, 3, height_ratios=(1.3, 1.0))
    ax = fig.add_subplot(grid[0, :])
    sel = (ann >= lo) & (ann < hi)
    draw(ax, x[lo:hi], t0 + lo / FS, ann[sel] - lo, sym[sel], crop(z["detail"], lo, hi), head, robust=True)
    ax.axvspan(t0 + z["gap"][0] / FS, t0 + z["gap"][1] / FS, ymin=0, ymax=0.03, color="0.3", lw=0)
    ax.set_xlabel("s in the record (dark bar at the bottom: the labelled gap)", fontsize=8)

    from munji_ai.rules import notch_sign as NS

    before = ann[(ann <= z["gap"][0]) & (ann >= z["gap"][0] - int(TEMPLATE_SEC * FS))]
    notes = (f"correlation median {z['corr_median']}, random points {z['random_median']}",
             f"sharp size over the labelled beats' median {z['sharp_ratio_median']}, random points "
             f"{z['sharp_ratio_random_median']}")
    for col, v, half, tmpl, what, note in ((0, x, SHAPE_SEC, z["template"], "whole beat", notes[0]),
                                           (1, NS.band(x, FS), SHARP_SEC, z["template_sharp"], "sharp band 15 to 40 Hz",
                                            notes[1])):
        bx = fig.add_subplot(grid[1, col])
        tt = (np.arange(2 * int(half * FS) + 1) - int(half * FS)) / FS * 1000
        for r, colour in [(r, "0.6") for r in before] + [(r, EXTRA_COLOUR) for r in z["trust_in"]]:
            g = shape(v, int(r), half)
            if g is not None:
                bx.plot(tt, g, color=colour, lw=0.7, alpha=0.8)
        if tmpl is not None:
            bx.plot(tt, tmpl, color="black", lw=2)
        bx.set_title(f"{what}: grey, labelled before (black, mean); orange, trust's in the gap\n{note}", fontsize=8,
                     loc="left")
        bx.set_xlabel("ms from R", fontsize=8)
        bx.set_ylabel("mV", fontsize=8)
        bx.tick_params(labelsize=8)

    cx = fig.add_subplot(grid[1, 2])
    for b, colour, mark, name in ((before, "#0072B2", "o", "labelled, before the gap"),
                                  (np.asarray(z["trust_in"], np.int64), EXTRA_COLOUR, "o", "trust, in the gap"),
                                  (np.asarray(z["now_in"], np.int64), NOW_COLOUR, "x", "now, in the gap")):
        if len(b) > 1:
            cx.plot(t0 + b[1:] / FS, np.diff(b) / FS, ls="none", marker=mark, color=colour, ms=5, label=name)
    cx.axvspan(t0 + z["gap"][0] / FS, t0 + z["gap"][1] / FS, color=GAP_COLOUR, lw=0)
    cx.set_title("RR intervals over time (each beat's interval from the one before)", fontsize=8, loc="left")
    cx.set_xlabel("s in the record", fontsize=8)
    cx.set_ylabel("s", fontsize=8)
    cx.tick_params(labelsize=8)
    cx.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return str(path)


def zoom(key: str, which: int, a) -> int:
    """--zoom: one lost alert of one record, from lost_alerts_why.json, close up."""
    f = a.out / OUT_FILE
    if not f.exists():
        print(f"no {f}: run experiments/lost_alerts_why.py first")
        return 1
    res = [r for r in json.loads(f.read_text())["results"] if r["key"] == key]
    if not res or key.startswith("cinc/"):
        print(f"no lost alert of {key} with labels in {f}")
        return 1
    r = res[min(which, len(res) - 1)]
    tag, name = key.split("/", 1)
    ds, raw = DS_OF[tag], (a.extra if tag == "icentia_new" else a.raw)
    sig, beats, _ = BC.W.load(name, raw, ds)
    beats = np.sort(np.asarray(beats, np.int64))
    pos, sym = MW.labels_with_symbols(ds, name, raw, len(sig))
    s = int(r["start"])
    x = np.asarray(sig[s:s + WIN], float)
    sel = (beats >= s) & (beats < s + WIN)
    ann = beats[sel] - s
    sy = sym[sel] if np.array_equal(pos, beats) else None
    z = zoom_detail(x, ann, sy, r["family"], r["size_mv"])
    lines = zoom_lines(z, key, s / FS)
    print("\nCLOSE UP\n" + "\n".join(lines))
    out = a.out / PIC_DIR / f"zoom_{name}_{r['t']:.0f}.png"
    pic = draw_zoom(z, x, s / FS, ann, sy, f"{key}, {r['family']} at {r['t']:.0f} s, close up", out)
    (a.out / ZOOM_FILE).write_text(json.dumps({"key": key, "t": r["t"], "lines": lines, "zoom": z, "picture": pic},
                                              indent=1, default=float))
    print(f"\npicture: {pic}; numbers in {a.out / ZOOM_FILE}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--verdict", type=Path, default=MT.OUT / MT.OUT_FILE, help="memory_trust_eval.py's results")
    ap.add_argument("--raw", type=Path, default=C.RAW_DIR)
    ap.add_argument("--extra", type=Path, default=BM.EXTRA, help="where the new Icentia11k patients were fetched")
    ap.add_argument("--gate-ckpt", type=Path, default=Path("checkpoints/quality_gate.pt"))
    ap.add_argument("--beat-ckpt", type=Path, default=BC.BEAT_CKPT)
    ap.add_argument("--cinc", type=Path, default=D.CINC_DIR)
    ap.add_argument("--out", type=Path, default=MT.OUT)
    ap.add_argument("--zoom", default=None, help="a record key (e.g. icentia_new/p02134_s00): its lost alert close up")
    ap.add_argument("--which", type=int, default=0, help="with --zoom: which of the record's lost alerts")
    a = ap.parse_args(argv)
    if a.zoom:
        return zoom(a.zoom, a.which, a)
    t0 = time.time()
    if not a.verdict.exists():
        print(f"no {a.verdict}: run experiments/memory_trust_eval.py first")
        return 1
    for p, what in ((a.gate_ckpt, "quality gate"), (a.beat_ckpt, "beat model")):
        if not p.exists():
            print(f"no {what} at {p}")
            return 1
    js = json.loads(a.verdict.read_text())
    recs, cinc = lost_from_verdict(js)
    print(f"from {a.verdict}: real alerts lost in {[k for k, _ in recs] or 'no record'}; CinC true alarms lost: "
          f"{cinc or 'none'}", flush=True)
    results, strips, notes = [], [], []
    for key, fams in recs:
        tag, name = key.split("/", 1)
        try:
            rec = rerun(DS_OF[tag], name, a.extra if tag == "icentia_new" else a.raw, a.gate_ckpt, a.beat_ckpt)
            r, s = explain_record(key, rec, js["records"].get(key))
            results += r
            strips += s
            print(f"  {key}: {len(r)} lost ({', '.join(fams)})  {time.time() - t0:.0f} s", flush=True)
        except Exception as e:                                   # report, do not stop the run
            notes.append(f"{key}: {type(e).__name__}: {e}")
    paths = {p.stem: p for p in D.cinc_records(a.cinc)}
    for name in cinc:
        try:
            r, s = cinc_lost(paths[name], a.gate_ckpt, a.beat_ckpt)
            results.append(r)
            strips.append(s)
            print(f"  cinc/{name}  {time.time() - t0:.0f} s", flush=True)
        except Exception as e:                                   # report, do not stop the run
            notes.append(f"cinc/{name}: {type(e).__name__}: {e}")
    lines = summary(results)
    print("\nWHY THE SIZE MEMORY THAT MUST EARN ITS SAY LOST REAL ALERTS\n" + "\n".join(lines))
    if notes:
        print("  not run: " + "; ".join(notes))
    if not all(r.get("same_as_verdict", True) for r in results):
        print("  note: a record's labelled alerts differ from memory_trust_eval.json's")
    files = pictures(strips, a.out / PIC_DIR)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / OUT_FILE).write_text(json.dumps({"lines": lines, "results": results, "pictures": files, "notes": notes},
                                             indent=1, default=float))
    print(f"\n{time.time() - t0:.0f} s; results in {a.out / OUT_FILE}; pictures: {', '.join(files) or 'none'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
