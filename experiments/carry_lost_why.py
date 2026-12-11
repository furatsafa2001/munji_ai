"""Why the size memory that goes on from window to window lost real alerts on new patients.

    python experiments/carry_lost_why.py

Why. memory_carry_eval.py (5 Dec 2026) judged qrs_detect.MEMORY_CARRY on patients nobody had looked at: false
alerts per 24 h 86.3 -> 24.3 on the new Icentia11k patients (109 of the 124 patients with a false alert had fewer),
but bar D failed (real labelled absence alerts matched 21 -> 13 of 53, lost in p02795_s00, p04984_s00, p06610_s00,
p09192_s00, p09348_s00 and p10911_s00, five of them with a patch-on QRS under 0.5 mV) and bar B too (CinC b187l's
true bradycardia, which MEMORY_TRUST lost as well). It stays off. This finds each lost alert again and shows what
the detector did differently there. It changes nothing and judges nothing: any change it suggests is judged again
on patients nobody has looked at.

The expected answer, set before looking: in each lost alert's window, carry counted something inside the real gap
(absence) or between the slow beats (brady) that now did not, taken back by a recovery (search-back or
re-learning), because the memory carry was handed from the windows before was smaller than the one now's window
built for itself: it had come to hold P waves or noise, which then kept it small (they come again and again, at
their own size), where the window's own memory started from a real beat and turned them down by the size rule.

What it does:
  1. From memory_carry_eval.json: the records where carry matched fewer real labelled alerts than now (bar D), and
     the CinC 2015 records whose true alarm now raised with the beat model check and carry did not (bar B).
  2. Each again, both versions, as memory_carry_eval.py ran them (the gate, the beat model, the beat model check,
     the decision layers, the memory handed from window to window): the lost alerts, each a real labelled alert an
     alert of now matched (its family, within 30 s; absence on the same gap) and none of carry did. CinC: the first
     window from the 50 s before the alarm that now raised it in and carry did not.
  3. For each, on the window of now's alert, both detectors with their trace on, carry's with the memory it was
     handed there: the beats carry counted that now did not (inside now's gap for absence, anywhere for brady). For
     each such beat: how carry took it, what now did with it, each version's memory then (its median), its size
     against the patient's patch-on QRS, its sharp size (15 to 40 Hz, lost_alerts_why.sharp_size: a P wave keeps
     little there) against the beats of the window (the labelled ones; on CinC, now's), its label, and how far it
     is from the nearest label (a QRS sits near its label; a P wave a PR interval or so before one, or far from any
     inside a pause). Its cause, the first that applies (set before looking):
        smaller memory, size rule   carry took it by a recovery while its memory was under now's, and now's size
                                    rule turned it down
        smaller memory, other line  carry took it by a recovery while its memory was under now's; now stopped it
                                    on another line
        knock-on                    carry took it the normal way, over threshold 1 (the levels were already
                                    different, from beats taken before)
        other                       anything else
     The alert's cause is that of the extra beat carry decided on first; the others are counted. Also: the memory
     carry was handed at the window's start (its beats, their median against the window's beats, how many are
     labelled beats, how far they are from the nearest label), and that median against the window's beats for
     every window of the 300 s before (its drift).
  4. One row per lost alert: the window; and now's gap close up (absence) or the first extra beat (brady), each on
     a scale set by the signal shown, so an artifact burst is cut off instead of flattening the rest.

Reads checkpoints/memory_carry/memory_carry_eval.json and the same records; writes
checkpoints/memory_carry/carry_lost_why.json and checkpoints/memory_carry/carry_lost_why/lost_N.png. Runs the gate
and the beat model on those records only: minutes.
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
import lost_alerts_why as LW  # noqa: E402
import memory_carry_eval as E  # noqa: E402
import missed_beats_why as MW  # noqa: E402

from munji_ai import config as C  # noqa: E402

FS = C.TARGET_FS
WIN = int(C.RULES_WINDOW_SEC * FS)
STEP = int(C.RULES_STRIDE_SEC * FS)
CHECK = E.CHECK
VERSIONS = E.VERSIONS
CAUSES = ("smaller memory, size rule", "smaller memory, other line", "knock-on", "other")
EXPECTED = CAUSES[0]
RECOVERED = LW.RECOVERED
DS_OF = LW.DS_OF
CINC_FAMILY = LW.CINC_FAMILY
BEFORE_SEC = LW.BEFORE_SEC                           # the alerts and the memory's drift shown before a lost one
CLOSE_SEC = 1.0                                      # the close-up: now's gap and this much each side
BRADY_CLOSE_SEC = 3.0                                # ... or the first extra beat and this much each side
OUT_FILE = "carry_lost_why.json"
PIC_DIR = "carry_lost_why"
PER_PAGE = 4
NOW_COLOUR, CARRY_COLOUR, EXTRA_COLOUR, GAP_COLOUR = (LW.NOW_COLOUR, LW.TRUST_COLOUR, LW.EXTRA_COLOUR,
                                                      LW.GAP_COLOUR)


def _med(v) -> float:
    v = [float(u) for u in v if u is not None and np.isfinite(u)]
    return float(np.median(v)) if v else float("nan")


def _r(v, k: int = 3):
    return None if v is None or not np.isfinite(v) else round(float(v), k)


def _to_label_ms(p: int, ann) -> float | None:
    """How far, in ms, position p is from the nearest beat label (None without labels): a QRS the detector found
    sits near its label; a P wave a PR interval or so before one, or nowhere near one inside a pause."""
    ann = np.asarray([] if ann is None else ann, np.int64)
    return round(float(np.min(np.abs(ann - int(p)))) * 1000.0 / FS) if ann.size else None


# ------------------------------------------------------------------ which alerts were lost (pure)
def lost_from_verdict(js: dict) -> tuple:
    """([(record key, the families carry matched fewer real labelled alerts of)], [CinC record names whose true
    alarm now raised with the beat model check and carry did not]), from memory_carry_eval.json."""
    recs, cinc = [], []
    for key, r in sorted(js.get("records", {}).items()):
        if key.startswith("cinc/"):
            a, b = r.get("now", {}), r.get("carry", {})
            if a.get("true") and a.get("raised", {}).get(CHECK) and not b.get("raised", {}).get(CHECK):
                cinc.append(key.split("/", 1)[1])
            continue
        fams = [f for f in E.FAMILIES
                if r["carry"][CHECK]["caught_real"].get(f, 0) < r["now"][CHECK]["caught_real"].get(f, 0)]
        if fams:
            recs.append((key, fams))
    return recs, cinc


def lost_alerts(labelled: list, eng_now: list, eng_carry: list) -> list:
    """The real labelled alerts an alert of now matched (memory_carry_eval.caught: its family within MATCH_SEC,
    absence on the same gap) and none of carry did, each with t_now: the time of now's matching alert nearest it."""
    out = []
    for a in labelled:
        t, fam, gap = a["t"], a["family"], a.get("gap")
        if not a["real"] or not E.caught(t, fam, gap, eng_now) or E.caught(t, fam, gap, eng_carry):
            continue
        near = [u for u, f, g in eng_now if E.caught(t, fam, gap, [(u, f, g)])]
        out.append({**a, "t_now": float(min(near, key=lambda u: abs(u - t)))})
    return out


# ------------------------------------------------------------------ the memory carry is handed
def carries(sig: np.ndarray, skip: np.ndarray, p_wave=None, template=None) -> dict:
    """{window start: the memory carry starts that window from}, by memory_carry_eval.version_run's chain (a window
    with missing samples is not analysed: the memory is handed across it, aged); p_wave: the record's P wave, for the
    P-wave check (p_wave_lost_why.py), or None; template: the record's QRS template, for SHAPE_CHECK
    (carry_fix_lost_why.py, which sets the switch), or None."""
    from munji_ai.rules import qrs_detect as Q
    from munji_ai.rules import rate_engine as R

    cum = np.concatenate([[0], np.cumsum(np.asarray(skip, bool))])
    out, carry = {}, []
    for s in range(0, len(sig) - WIN + 1, STEP):
        if cum[s + WIN] - cum[s]:
            carry = Q.carry_on(carry, STEP, FS)
            continue
        out[s] = carry
        carry = R.analyse(np.asarray(sig[s:s + WIN], float), FS, carry=carry, carry_at=STEP, p_wave=p_wave,
                          template=template).carry
    return out


def drift(sig: np.ndarray, starts: dict, ref, s_to: int) -> list:
    """[(window start in s, the handed memory's median over the window's beats' median size)] for the windows of
    the BEFORE_SEC up to s_to; ref(s) gives a window's beats (samples in the window)."""
    from munji_ai.rules import rate_engine as R

    out = []
    for s in sorted(k for k in starts if s_to - BEFORE_SEC * FS <= k <= s_to):
        held = _med([v for _, v in starts[s]])
        x = np.asarray(sig[s:s + WIN], float)
        b = np.asarray(ref(s), np.int64)
        size = _med(R.qrs_amplitudes_mv(x, b, FS)) if b.size else float("nan")
        out.append((round(s / FS, 1), _r(held / size if np.isfinite(size) and size > 0 else float("nan"), 2)))
    return out


# ------------------------------------------------------------------ the detector on one window (pure)
def traced(x: np.ndarray, carry=None, p_wave=None, template=None) -> dict:
    """The rate engine's detector on one window, its trace on; carry: the memory handed to it (None: now); p_wave:
    the record's P wave, or None; template: the record's QRS template, for SHAPE_CHECK, or None. Its report; and
    whether the trace left the beats as they are without it."""
    from munji_ai.rules import qrs_detect as Q
    from munji_ai.rules import rate_engine as R

    trace = []
    peaks, _ = Q.detect_qrs(x, FS, min_amp_mv=C.QRS_MIN_AMP_MV, count_rejected=True, trace=trace, carry=carry,
                            p_wave=p_wave, template=template)
    if carry is None:
        rep = R.analyse(x, FS, p_wave=p_wave, template=template)
        plain = R.detect_beats(x, FS, p_wave=p_wave, template=template)[0]
    else:
        rep = R.analyse(x, FS, carry=carry, carry_at=STEP, p_wave=p_wave, template=template)
        plain = R.detect_beats(x, FS, carry=carry, p_wave=p_wave, template=template)[0]
    return {"peaks": np.asarray(peaks, np.int64), "trace": trace, "rep": rep,
            "same": bool(np.array_equal(peaks, plain))}


def extra_beat(p: int, d_now: dict, d_carry: dict, st_now: list, st_carry: list, ann: np.ndarray, sym, size_mv,
               bp: np.ndarray, ref_sharp: float) -> dict:
    """One beat carry counted that now did not: how carry took it, what now did with it, each memory's median then,
    its sizes, its label, and its cause (CAUSES)."""
    tt, nt = d_carry["trace"], d_now["trace"]
    idx = MW.nearest(p, MW.candidate_events(tt)) or []
    acc = next((i for i in idx if tt[i][2].startswith("accepted")), None)
    how = tt[acc][2] if acc is not None else "not traced"
    held = st_carry[acc][0] if acc is not None else []
    nidx = MW.nearest(p, MW.candidate_events(nt))
    now_line = "not candidate" if nidx is None else MW.reason_of([nt[i][2] for i in nidx])
    nheld = st_now[nidx[0]][0] if nidx else []
    m_carry, m_now = _med([v for _, v in held]), _med([v for _, v in nheld])
    size = float(tt[acc][3]) if acc is not None else float("nan")
    smaller = np.isfinite(m_carry) and (not np.isfinite(m_now) or m_carry < m_now)
    if how in RECOVERED and smaller:
        cause = "smaller memory, size rule" if now_line == "size rule" else "smaller memory, other line"
    elif how == "accepted: normal":
        cause = "knock-on"
    else:
        cause = "other"
    known = size_mv is not None and np.isfinite(size_mv) and size_mv > 0
    sharp = LW.sharp_size(bp, int(p))
    return {"at": int(p), "how": how, "now": now_line, "decided": len(tt) if acc is None else int(acc),
            "size_mv": _r(size), "of_patient": _r(size / size_mv, 2) if known else None,
            "memory_carry_mv": _r(m_carry), "memory_now_mv": _r(m_now),
            "sharp_of_beats": _r(sharp / ref_sharp, 2) if np.isfinite(ref_sharp) and ref_sharp > 0 else None,
            "label": MW.label_of(int(p), ann, sym) or "not labelled", "to_label_ms": _to_label_ms(p, ann),
            "cause": cause}


def explain(x: np.ndarray, family: str, carry_in: list, ann=None, sym=None, size_mv=None, ann_all=None,
            sym_all=None, p_wave=None, carry_template=None) -> dict:
    """One window under both versions: each one's beats, findings and rate; now's quiet gap (absence only); the
    memory carry was handed (its beats, their median against the window's beats, how many are labelled: ann_all,
    sym_all, every label of the record counted from the window's start); the beats carry counted that now did not
    (inside now's gap for absence, anywhere otherwise), each as extra_beat gives it, in the order carry decided on
    them; and the window's cause, the first one's. p_wave: the record's P wave, for both detectors, or None.
    carry_template: the record's QRS template, for carry's detector alone (carry_fix_lost_why.py: carry_fix_eval's
    carry_a against now_p, with SHAPE_CHECK set by the caller), or None."""
    from munji_ai.rules import notch_sign as NS
    from munji_ai.rules import rate_engine as R

    x = np.asarray(x, float)
    ann = np.zeros(0, np.int64) if ann is None else np.asarray(ann, np.int64)
    sym = np.asarray(["?"] * ann.size if sym is None else sym, dtype=object)
    d_now, d_carry = traced(x, p_wave=p_wave), traced(x, list(carry_in), p_wave=p_wave, template=carry_template)
    gap = LW.quiet_gap(x, d_now["peaks"]) if family == "absence" else None
    extra = d_carry["peaks"][~BC.W.near(d_carry["peaks"], d_now["peaks"])]
    if family == "absence":
        extra = extra[(extra > gap[0]) & (extra < gap[1])] if gap else extra[:0]
    st_now, st_carry = LW.memory_states(d_now["trace"], False), LW.memory_states(d_carry["trace"], False)
    bp = NS.band(x, FS)
    ref = ann if ann.size else d_now["peaks"]
    ref_sharp = _med([LW.sharp_size(bp, int(r)) for r in ref])
    ref_mv = _med(R.qrs_amplitudes_mv(x, ref, FS)) if ref.size else float("nan")
    beats = sorted((extra_beat(int(p), d_now, d_carry, st_now, st_carry, ann, sym, size_mv, bp, ref_sharp)
                    for p in extra), key=lambda e: e["decided"])
    held = _med([v for _, v in carry_in])
    labelled, to_label = None, None
    if ann_all is not None:
        lab_all = np.asarray(ann_all, np.int64)
        sym_all = np.asarray(["?"] * lab_all.size if sym_all is None else sym_all, dtype=object)
        labelled = sum(MW.label_of(int(p), lab_all, sym_all) is not None for p, _ in carry_in)
        if carry_in and lab_all.size:
            to_label = round(_med([_to_label_ms(p, lab_all) for p, _ in carry_in]))

    def side(d):
        return {"beats": [int(p) for p in d["peaks"]], "kinds": sorted(d["rep"].kinds()),
                "bpm": float(d["rep"].bpm), "same": d["same"]}

    return {"now": side(d_now), "carry": side(d_carry), "gap": list(gap) if gap else None, "extra": beats,
            "gone": [int(p) for p in d_now["peaks"][~BC.W.near(d_now["peaks"], d_carry["peaks"])]],
            "handed": {"n": len(carry_in), "median_mv": _r(held), "labelled": labelled, "to_label_ms": to_label,
                       "of_beats": _r(held / ref_mv, 2) if np.isfinite(ref_mv) and ref_mv > 0 else None},
            "beats_mv": _r(ref_mv), "cause": beats[0]["cause"] if beats else "no extra beat",
            "causes": dict(Counter(b["cause"] for b in beats))}


# ------------------------------------------------------------------ one record, both versions
def rerun(ds: str, name: str, raw: Path, gate_ckpt: Path, beat_ckpt: Path) -> dict:
    """One record as memory_carry_eval.record_job runs it, both versions, keeping what explain_record needs."""
    from munji_ai.data import template_pairs as TP
    from munji_ai.eval import eval_rules_holter as H

    sig, beats, skip = BC.W.load(name, raw, ds)
    beats = np.sort(np.asarray(beats, np.int64))
    valid = ~H.missing_mask(ds, name, raw, len(sig))
    _, wide = TP.templates_from_signal(sig, FS, (), TP.TEMPLATE_SEARCH_SEC)
    size = TP.patient_qrs_mv(wide, FS)
    p5 = BC.RG.gate_blocks(gate_ckpt, sig)
    bm, covered, errors = BC.beat_model_beats(sig, p5, valid, BC.segmenter(beat_ckpt))
    pos, sym = MW.labels_with_symbols(ds, name, raw, len(sig))
    return assemble(sig, beats, skip, p5, bm, covered, size, sym if np.array_equal(pos, beats) else None, errors)


def assemble(sig, beats, skip, p5, bm, covered, size, sym=None, errors=0, real=None) -> dict:
    """The record under both versions (memory_carry_eval.version_run), its labelled alerts, real or not as
    size05_real_eval.is_real says (real: a function (family, x, ann) -> bool in its place, for tests), and the
    memory carry starts each window from."""
    sig, beats = np.asarray(sig, float), np.sort(np.asarray(beats, np.int64))
    runs = {}
    try:
        for v in VERSIONS:
            E.set_version(v)
            runs[v] = E.version_run(sig, beats, skip, p5, bm, covered)
    finally:
        E.set_version("now")
    labelled = []
    for t, fam, gap in runs["now"]["ref"]:
        e = int(round(t * FS))
        s = max(0, e - WIN)
        ann = beats[(beats >= s) & (beats < e)] - s
        ok, why = (real(fam, sig[s:e], ann), "given") if real else E.S5.is_real(fam, sig[s:e], ann, size)
        labelled.append({"t": float(t), "family": fam, "real": bool(ok), "why": why, "gap": list(gap)})
    return {"sig": sig, "beats": beats, "sym": sym, "size": float(size) if size is not None else None, "runs": runs,
            "labelled": labelled, "errors": errors, "starts": carries(sig, skip)}


def explain_record(key: str, rec: dict, verdict_rec: dict | None = None) -> tuple:
    """(one result per lost alert, a strip to draw for each) for a record run under both versions (assemble's
    dict); verdict_rec: the record in memory_carry_eval.json, to check its labelled alerts are the same."""
    labelled = rec["labelled"]
    lost = lost_alerts(labelled, rec["runs"]["now"]["eng"][CHECK], rec["runs"]["carry"]["eng"][CHECK])
    same = verdict_rec is None or (
        [(round(a["t"], 3), a["family"], bool(a["real"])) for a in labelled]
        == [(round(a["t"], 3), a["family"], bool(a["real"])) for a in verdict_rec.get("labelled", [])])
    beats, sym_rec = rec["beats"], rec.get("sym")
    out, strips = [], []
    for a in lost:
        s = int(round(a["t_now"] * FS)) - WIN
        x = np.asarray(rec["sig"][s:s + WIN], float)
        sel = (beats >= s) & (beats < s + WIN)
        ann = beats[sel] - s
        sym = sym_rec[sel] if sym_rec is not None else None
        d = explain(x, a["family"], rec["starts"].get(s, []), ann, sym, rec["size"], beats - s, sym_rec)
        d["drift"] = drift(rec["sig"], rec["starts"], lambda k: beats[(beats >= k) & (beats < k + WIN)] - k, s)
        alerts = {v: [round(float(t), 1) for t, f, _ in rec["runs"][v]["eng"][CHECK]
                      if f == a["family"] and a["t"] - BEFORE_SEC <= t <= a["t"] + BEFORE_SEC / 10] for v in VERSIONS}
        r = {"key": key, "family": a["family"], "t": float(a["t"]), "t_now": a["t_now"], "why_real": a["why"],
             "gap_labelled": a.get("gap"), "start": s, "alerts_near": alerts, "size_mv": rec["size"],
             "same_as_verdict": bool(same), "detail": d}
        out.append(r)
        strips.append((x, s / FS, ann, sym, d, headline(r)))
    return out, strips


# ------------------------------------------------------------------ CinC 2015
def cinc_explained(name: str, x: np.ndarray, valid: np.ndarray, bm: np.ndarray, covered: np.ndarray, kind: str,
                   lo: int, alarm_kinds: set, lead: str = "", p_wave=None, reports=None) -> tuple:
    """(the result, its strip) for one CinC record whose true alarm carry no longer raises: the windows judged
    (from lo), the memory handed on from the record's start as memory_carry_eval.cinc_job hands it, and the first
    window now raised the alarm in and carry did not, explained (no beat labels: now's beats are the reference).
    p_wave: the record's P wave, or None; reports(x, beats, whole, carry): a window's reports (default
    memory_carry_eval.reports)."""
    from munji_ai.rules import qrs_detect as Q
    from munji_ai.rules import rate_engine as R

    x, bm, covered = np.asarray(x, float), np.asarray(bm, np.int64), np.asarray(covered, bool)
    if reports is None:
        def reports(w, beats, whole, c):
            return E.reports(w, beats, whole, c, STEP)
    starts, carry = {}, []
    for s in range(lo % STEP, len(x) - WIN + 1, STEP):
        if s < lo and not np.asarray(valid[s:s + WIN], bool).all():
            carry = Q.carry_on(carry, STEP, FS)
            continue
        starts[s] = carry
        carry = R.analyse(x[s:s + WIN], FS, carry=carry, carry_at=STEP, p_wave=p_wave).carry
    rows = []
    for s in range(lo, len(x) - WIN + 1, STEP):
        whole = bool(covered[s:s + WIN].all())
        inside = bm[(bm >= s) & (bm < s + WIN)] - s
        has = {v: bool(reports(x[s:s + WIN], inside, whole, c)[0][CHECK].kinds() & alarm_kinds)
               for v, c in (("now", None), ("carry", starts.get(s, [])))}
        rows.append((s, has["now"], has["carry"]))
    first = next((s for s, a, b in rows if a and not b), None)
    family = CINC_FAMILY.get(kind, kind)
    d = None
    if first is not None:
        d = explain(x[first:first + WIN], family, starts.get(first, []), p_wave=p_wave)
        d["drift"] = drift(x, starts, lambda k: R.detect_beats(x[k:k + WIN], FS, p_wave=p_wave)[0], first)
    r = {"key": f"cinc/{name}", "family": family, "kind": kind, "lead": lead, "t": D.CINC_BEFORE_SEC,
         "t_now": None if first is None else (first + WIN) / FS, "start": first, "windows": len(rows),
         "now_windows": sum(a for _, a, _ in rows), "carry_windows": sum(b for _, _, b in rows), "size_mv": None,
         "detail": d}
    strip = None if d is None else (x[first:first + WIN], first / FS, None, None, d, headline(r))
    return r, strip


def cinc_lost(path: Path, gate_ckpt: Path, beat_ckpt: Path) -> tuple:
    """One CinC 2015 record read as memory_carry_eval.cinc_job reads it; then cinc_explained."""
    import wfdb

    from munji_ai.data.preprocess import model_path
    from munji_ai.eval import eval_rules_challenge2015 as EC

    rec = wfdb.rdrecord(str(Path(path).with_suffix("")))
    kind, _ = EC._alarm(rec.comments or [])
    ch = EC._pick_lead(rec.sig_name)
    fs = int(round(rec.fs))
    raw = np.asarray(rec.p_signal[:int(D.CINC_BEFORE_SEC * fs), ch], float)
    x = model_path(np.nan_to_num(raw), fs)
    valid = ~np.isnan(raw)
    if len(x) != len(raw):
        valid = valid[np.minimum((np.arange(len(x)) * len(raw) // len(x)), len(raw) - 1)]
    p5 = BC.RG.gate_blocks(gate_ckpt, x)
    bm, covered, _ = BC.beat_model_beats(x, p5, valid, BC.segmenter(beat_ckpt))
    lo = int((D.CINC_BEFORE_SEC - EC.LOOKBACK_SEC) * FS)
    return cinc_explained(Path(path).stem, x, valid, bm, covered, kind, lo, EC.ALARMS[kind], rec.sig_name[ch])


# ------------------------------------------------------------------ what it found
def headline(r: dict) -> str:
    d = r["detail"]
    at = f"alarm at {r['t']:.0f} s" if r["key"].startswith("cinc/") else f"at {r['t']:.0f} s"
    head = f"{r['key']}, {r['family']} {at}"
    if d is None:
        return head + "; no window where now raised it and carry did not"
    n = len(d["extra"])
    if r["family"] == "absence" and d["gap"]:
        head += f"; carry counted {n} in now's {(d['gap'][1] - d['gap'][0]) / FS:.1f} s gap"
    else:
        head += f"; now {d['now']['bpm']:.0f} bpm, carry {d['carry']['bpm']:.0f} bpm ({n} more beats)"
    h = d["handed"]
    return head + (f"; handed memory {h['median_mv']} mV ({h['of_beats']} of the beats')"
                   if h["median_mv"] is not None else "; handed no memory") + f"; first: {d['cause']}"


def summary(results: list) -> list:
    lines = []
    for r in results:
        d = r["detail"]
        lines.append(headline(r))
        if r.get("alerts_near"):
            lines.append(f"  alerts of the family, now {r['alerts_near']['now']}, carry {r['alerts_near']['carry']}")
        elif "windows" in r:
            lines.append(f"  windows in the 50 s before the alarm: carry raised it in {r['carry_windows']} of "
                         f"{r['windows']}, now in {r['now_windows']}")
        if d is None:
            continue
        h = d["handed"]
        lines.append(f"  the memory handed at the window's start: {h['n']} beats, median {h['median_mv']} mV against "
                     f"the window's beats' {d['beats_mv']} mV"
                     + (f", {h['labelled']} of them labelled beats" if h["labelled"] is not None else "")
                     + (f", the nearest label a median {h['to_label_ms']} ms away" if h.get("to_label_ms") is not None
                        else ""))
        ratios = [v for _, v in d.get("drift", []) if v is not None]
        if ratios:
            lines.append(f"  over the {BEFORE_SEC:.0f} s before: the handed memory over the window's beats, median "
                         f"{np.median(ratios):.2f}, lowest {min(ratios):.2f}, under 0.5 in "
                         f"{sum(v < 0.5 for v in ratios)} of {len(ratios)} windows")
        if not d["extra"]:
            lines.append(f"  no extra beat; now {d['now']['kinds']}, carry {d['carry']['kinds']}")
            continue
        e = d["extra"][0]
        of = f" ({e['of_patient']} of the patient's QRS)" if e["of_patient"] is not None else ""
        near = f" ({e['to_label_ms']} ms from the nearest label)" if e.get("to_label_ms") is not None else ""
        lines.append(f"  first decided: {e['size_mv']} mV{of}, sharp size {e['sharp_of_beats']} of the beats', "
                     f"{e['label']}{near}, {e['how']}; carry's memory then {e['memory_carry_mv']} mV, now's "
                     f"{e['memory_now_mv']} mV; now: {e['now']}")
        lines.append(f"  cause: {d['cause']}; all its extra beats: {d['causes']}")
    done = [r for r in results if r["detail"] is not None]
    extra = [e for r in done for e in r["detail"]["extra"]]
    lines.append("")
    lines.append(f"By lost alert: {dict(Counter(r['detail']['cause'] for r in done))}")
    if extra:
        sharp = [e["sharp_of_beats"] for e in extra if e["sharp_of_beats"] is not None]
        lines.append(f"Extra beats: {len(extra)}; labels {dict(Counter(e['label'] for e in extra))}; taken by "
                     f"{dict(Counter(e['how'] for e in extra))}"
                     + (f"; sharp size against the beats', median {np.median(sharp):.2f}" if sharp else ""))
    hits = sum(r["detail"]["cause"] == EXPECTED for r in done)
    lines.append(f"The expected answer ({EXPECTED}, set before looking): {hits} of {len(results)} lost alerts")
    return lines


def close_span(d: dict, n: int) -> tuple:
    """The close-up, samples of the window: now's gap +/- CLOSE_SEC; or the first extra beat +/- BRADY_CLOSE_SEC;
    or the middle of the window."""
    if d["gap"]:
        lo, hi = d["gap"][0] - int(CLOSE_SEC * FS), d["gap"][1] + int(CLOSE_SEC * FS)
    else:
        mid = d["extra"][0]["at"] if d["extra"] else n // 2
        lo, hi = mid - int(BRADY_CLOSE_SEC * FS), mid + int(BRADY_CLOSE_SEC * FS)
    return max(0, lo), min(n, hi)


def pictures(strips: list, out: Path) -> list:
    """The strips, PER_PAGE to a file, each a row: the window, and the close-up; each strip (x, t0, ann, sym,
    detail, head)."""
    strips = [s for s in strips if s is not None]
    if not strips:
        return []
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    colours = [*MW.LABEL_COLOURS.values(), MW.OTHER_COLOUR, NOW_COLOUR, CARRY_COLOUR, EXTRA_COLOUR]
    handles = [Line2D([], [], color=c, lw=2) for c in colours] + [Patch(color=GAP_COLOUR)]
    names = ([f"label {k}" for k in MW.LABEL_COLOURS] + ["other label", "now's beats", "carry's beats",
                                                         "counted by carry only", "now's gap"])
    out.mkdir(parents=True, exist_ok=True)
    files = []
    for page in range(0, len(strips), PER_PAGE):
        part = strips[page:page + PER_PAGE]
        tall = 2.6 * len(part) + 0.7
        fig, axes = plt.subplots(len(part), 2, figsize=(15, tall), squeeze=False,
                                 gridspec_kw={"width_ratios": [3, 2]})
        for row, (x, t0, ann, sym, d, head) in zip(axes, part):
            x = np.asarray(x, float)
            dd = {**d, "trust": d["carry"], "restarts": []}
            LW.draw(row[0], x, t0, ann, sym, dd, head, robust=True)
            lo, hi = close_span(d, len(x))
            a = None if ann is None else np.asarray(ann, np.int64)
            keep = None if a is None else (a >= lo) & (a < hi)
            sy = None if sym is None or a is None else np.asarray(sym, dtype=object)[keep]
            LW.draw(row[1], x[lo:hi], t0 + lo / FS, None if a is None else a[keep] - lo, sy, LW.crop(dd, lo, hi),
                    "close up", robust=True)
        for ax in axes[-1]:
            ax.set_xlabel("s in the record", fontsize=8)
        fig.legend(handles, names, loc="upper center", ncol=5, frameon=False, fontsize=8)
        fig.tight_layout(rect=(0, 0, 1, 1 - 0.7 / tall))
        f = out / f"lost_{page // PER_PAGE + 1}.png"
        fig.savefig(f, dpi=110)
        plt.close(fig)
        files.append(str(f))
    return files


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--verdict", type=Path, default=E.OUT / E.OUT_FILE, help="memory_carry_eval.py's results")
    ap.add_argument("--raw", type=Path, default=C.RAW_DIR)
    ap.add_argument("--extra", type=Path, default=BM.EXTRA, help="where the new Icentia11k patients were fetched")
    ap.add_argument("--gate-ckpt", type=Path, default=Path("checkpoints/quality_gate.pt"))
    ap.add_argument("--beat-ckpt", type=Path, default=BC.BEAT_CKPT)
    ap.add_argument("--cinc", type=Path, default=D.CINC_DIR)
    ap.add_argument("--out", type=Path, default=E.OUT)
    a = ap.parse_args(argv)
    t0 = time.time()
    if not a.verdict.exists():
        print(f"no {a.verdict}: run experiments/memory_carry_eval.py first")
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
    print("\nWHY THE SIZE MEMORY THAT GOES ON FROM WINDOW TO WINDOW LOST REAL ALERTS\n" + "\n".join(lines))
    if notes:
        print("  not run: " + "; ".join(notes))
    if not all(r.get("same_as_verdict", True) for r in results):
        print("  note: a record's labelled alerts differ from memory_carry_eval.json's")
    files = pictures(strips, a.out / PIC_DIR)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / OUT_FILE).write_text(json.dumps({"lines": lines, "results": results, "pictures": files, "notes": notes},
                                             indent=1, default=float))
    print(f"\n{time.time() - t0:.0f} s; results in {a.out / OUT_FILE}; pictures: {', '.join(files) or 'none'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
