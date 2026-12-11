"""Why the QRS shape check lost real alerts in patients with a small QRS (carry_fix_eval.py's carry_a).

    python experiments/carry_fix_lost_why.py              # the lost alerts, then every new patient's template fit
    python experiments/carry_fix_lost_why.py --no-fit     # the lost alerts only

Why. carry_fix_eval.py (6 Dec 2026) failed. On 300 new Icentia11k patients, SHAPE_CHECK with the memory that goes on
(carry_a) cut false alerts per 24 h from 83.13 to 57.40, but lost a real absence in p04800_s00 (patch-on QRS 0.38 mV)
and one in p08124_s00 (0.24 mV); SHAPE_CHECK alone (now_a, no memory handed on) lost the same two and a real
bradycardia in p07034_s00 (0.33 mV); and all three versions under test lost both real absences of p02161_s00 (0.22 mV;
looked at already, reported). Every real alert a version lost was in a patient whose patch-on QRS was under
config.SMALL_QRS_MV (0.5 mV), and the 81 patients under it raised 938 of now_p's 1,176 false alerts (with the beat
model check). This finds each alert carry_a lost again and shows what the detector did differently there, as
p_wave_lost_why.py did for p_wave_eval.py, now with the record's QRS template; and how well the patients' own beats
fit their template. It changes nothing and judges nothing: any change it suggests is judged again on patients nobody
has looked at.

What the verdict says already: the shape check alone is enough to lose them (now_a, with no memory handed on, lost
the same ones).

The expected answer, set before looking, for each lost alert, in the window of now_p's alert:
  a. the first wave carry_a counted inside the real gap, where now_p counted none, was taken by a recovery
     (search-back or re-learning);
  b. carry_a's size memory was then empty or smaller than now_p's, and now_p's size rule turned the wave down (a and
     b together: the cause "emptier memory, size rule");
  c. the shape check had kept the window's beats out of carry_a's memory: "memory: not added, shape" for at least
     half the beats it had accepted the normal way before it took the wave;
  d. because the patient's beats there do not look like the patch-on template: the window's normal (N) labelled
     beats correlate with it under 0.90 (their median; beat_match.ALIKE_C, the shape check's line), a QRS this small
     being moved by noise.

What it does:
  1. From carry_fix_eval.json: the records where carry_a matched fewer real labelled alerts than now_p (bar D, and the
     patient looked at already); and the CinC 2015 records whose true alarm now_p raised with the beat model check and
     carry_a did not (none in the run of 6 Dec: named if any, not explained).
  2. Each record again, both versions, as carry_fix_eval.py ran them (the gate, the beat model, the beat model check,
     the decision layers; the P wave and the QRS template learnt at patch-on; the memory handed from window to
     window): the lost alerts, each a real labelled alert (real_check's verdict) an alert of now_p matched (its
     family within 30 s; absence on the same gap, by more than 150 ms) and none of carry_a did.
  3. For each, carry_lost_why.explain on now_p's window, carry_a's detector with the template: the waves carry_a
     counted that now_p did not, how, and the cause of each (CAUSES, the first that applies, set before looking):
        emptier memory, size rule    a recovery took it while carry_a's memory was empty or smaller than now_p's,
                                     and now_p's size rule turned it down
        emptier memory, other line   the same; now_p stopped it on another line
        knock-on                     carry_a took it the normal way, over threshold 1 (the levels were already
                                     different, from what was taken or turned down before)
        other                        anything else
     The alert's cause is that of the first wave carry_a decided on. Also: each wave's correlation with the template
     (or that the template does not fit there, which the check passes) and against the P wave
     (p_wave_lost_why.p_marks); carry_a's trace in the window before the first wave; the window's normal labelled
     beats against the template; and the parts of the expected answer.
  4. For the record: its normal labelled beats against the template; where the template was learnt; the P wave
     learnt step by step (p_wave_lost_why.learning).
  5. Reported, not judged (--no-fit skips it): for every new Icentia11k patient of the run, the share of its normal
     labelled beats at 0.90 or more with its patch-on template (the share the shape check lets into the memory), by
     patch-on QRS under and over 0.5 mV.
  6. Pictures as carry_lost_why.py's; in them and in its lines, now is now_p and carry is carry_a (both checked).

Reads checkpoints/carry_fix/carry_fix_eval.json and the same records; writes
checkpoints/carry_fix/carry_fix_lost_why.json and checkpoints/carry_fix/carry_fix_lost_why/lost_N.png. Runs the gate
and the beat model on the records with a lost alert only; the fit reads every new patient's record.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import beat_check_eval as BC  # noqa: E402
import beat_check_more as BM  # noqa: E402
import carry_fix_eval as CF  # noqa: E402
import carry_lost_why as CW  # noqa: E402
import missed_beats_why as MW  # noqa: E402
import p_wave_lost_why as PWL  # noqa: E402
import real_recount as RR  # noqa: E402

from munji_ai import config as C  # noqa: E402
from munji_ai.rules import beat_match as BMT  # noqa: E402

FS = C.TARGET_FS
WIN, STEP = CW.WIN, CW.STEP
CHECK = CF.CHECK
NOW, CARRY = CF.BASE, "carry_a"
FAMILIES = CF.FAMILIES
ALIKE_C = BMT.ALIKE_C
CAUSES = ("emptier memory, size rule", "emptier memory, other line", "knock-on", "other")
EXPECTED = CAUSES[0]
PARTS = {"a": "the first wave taken by a recovery",
         "b": "carry_a's memory then empty or smaller than now_p's, and now_p's size rule turned it down",
         "c": "the shape check had kept at least half the window's normal-way beats out of carry_a's memory",
         "d": "the window's normal labelled beats under 0.90 with the template (median)"}
DS_OF = {**CW.DS_OF, "icentia_seen": "icentia11k"}
SMALL_QRS_MV = CF.SMALL_QRS_MV
OUT_FILE = "carry_fix_lost_why.json"
PIC_DIR = "carry_fix_lost_why"


def _r(v, k: int = 2):
    return None if v is None or not np.isfinite(v) else round(float(v), k)


def _f(v, k: int = 2) -> str:
    return "none" if v is None or not np.isfinite(v) else f"{v:.{k}f}"


# ------------------------------------------------------------------ which alerts were lost (pure)
def lost_from_verdict(js: dict) -> tuple:
    """([(record key, the families carry_a matched fewer real labelled alerts of)], [CinC record names whose true
    alarm now_p raised with the beat model check and carry_a did not]), from carry_fix_eval.json. The patient looked at
    already is in it too."""
    recs, cinc = [], []
    for key, r in sorted(js.get("records", {}).items()):
        if key.startswith("cinc/"):
            a, b = r.get(NOW, {}), r.get(CARRY, {})
            if a.get("true") and a.get("raised", {}).get(CHECK) and not b.get("raised", {}).get(CHECK):
                cinc.append(key.split("/", 1)[1])
            continue
        fams = [f for f in FAMILIES
                if r[CARRY][CHECK]["caught_real"].get(f, 0) < r[NOW][CHECK]["caught_real"].get(f, 0)]
        if fams:
            recs.append((key, fams))
    return recs, cinc


# ------------------------------------------------------------------ the template and the beats (pure)
def fits(x: np.ndarray, at, tpl_w) -> np.ndarray:
    """Each position's correlation with the QRS template as the shape check reads it (qrs_detect.qrs_like, through
    p_wave.fit: the best over the alignment lag); nan where the template does not fit inside x (the check passes
    those)."""
    x, at = np.asarray(x, np.float64), np.asarray(at, np.int64)
    pre, L, lag = BMT.sizes(FS)
    out = np.full(at.size, np.nan)
    ok = (at - pre - lag >= 0) & (at - pre + L + lag <= len(x))
    if ok.any():
        _, ext = BMT.beat_windows(x, at[ok], FS)
        out[ok] = BMT.best_corr(ext, np.asarray(tpl_w, np.float64))
    return out


def fit_summary(corr) -> dict:
    """{n, median, share}: how many correlations (those that fit), their median and the share at ALIKE_C or more;
    None for both with none."""
    c = np.asarray(corr, float)
    c = c[np.isfinite(c)]
    if not c.size:
        return {"n": 0, "median": None, "share": None}
    return {"n": int(c.size), "median": float(np.median(c)), "share": float(np.mean(c >= ALIKE_C))}


def normal_beats(ann, sym) -> np.ndarray:
    """The normal (N) labelled beats; every labelled beat when the symbols are not known."""
    ann = np.asarray(ann, np.int64)
    return ann if sym is None else ann[np.asarray(sym, dtype=object) == "N"]


# ------------------------------------------------------------------ causes and the expected answer (pure)
def emptier(e: dict) -> bool:
    """carry_a's size memory, when it took the wave, empty or smaller than now_p's (which held something)."""
    mc, mn = e.get("memory_carry_mv"), e.get("memory_now_mv")
    return mn is not None and (mc is None or mc < mn)


def cause_of(e: dict) -> str:
    """The cause of one wave carry_a counted and now_p did not (CAUSES), from carry_lost_why.extra_beat's reading of
    it: how carry_a took it, its memory and now_p's then (None: empty), and the line that stopped it in now_p."""
    if e["how"] in CW.RECOVERED and emptier(e):
        return CAUSES[0] if e["now"] == "size rule" else CAUSES[1]
    if e["how"] == "accepted: normal":
        return CAUSES[2]
    return CAUSES[3]


def before(trace: list, upto: int) -> dict:
    """In carry_a's trace before event upto: the beats accepted the normal way, those the shape check kept out of the
    memory, the recoveries it turned down; the memory's beats handed on, added and aged out."""
    ev = Counter(e[2] for e in trace[:upto])
    return {"normal": ev["accepted: normal"], "kept_out_shape": ev["memory: not added, shape"],
            "recovery_shape": ev["search-back: shape"] + ev["relearn: shape"],
            "carried": ev["memory: carried"], "added": ev["memory: first"] + ev["memory: added"],
            "aged_out": ev["memory: aged out"]}


def parts_of(d: dict, counts: dict, window_fit: dict) -> dict:
    """The parts of the expected answer (PARTS) for one lost alert: d, the window as explain_record leaves it; counts,
    before()'s up to the first wave; window_fit, fit_summary of the window's normal labelled beats."""
    e = d["extra"][0] if d["extra"] else None
    med = window_fit.get("median")
    return {"a": e is not None and e["how"] in CW.RECOVERED,
            "b": e is not None and emptier(e) and e["now"] == "size rule",
            "c": counts["normal"] > 0 and counts["kept_out_shape"] >= 0.5 * counts["normal"],
            "d": med is not None and med < ALIKE_C}


# ------------------------------------------------------------------ one record, both versions
def assemble(sig, beats, skip, p5, bm, covered, size, pw, tpl, sym=None, errors=0, real=None) -> dict:
    """The record under now_p and carry_a (carry_fix_eval.version_run, with the record's P wave pw and QRS template
    tpl), its labelled alerts, real or not as carry_fix_eval.py judged them (size05_real_eval, then real_check with
    the record; real: a function (family, x, ann) -> bool in their place, for tests), and the memory carry_a starts
    each window from."""
    sig, beats = np.asarray(sig, float), np.sort(np.asarray(beats, np.int64))
    runs = {}
    try:
        for v in (NOW, CARRY):
            CF.set_version(v)
            runs[v] = CF.version_run(sig, beats, skip, p5, bm, covered, pw, tpl)
        CF.set_version(CARRY)
        starts = CW.carries(sig, skip, p_wave=pw, template=tpl)
    finally:
        CF.restore()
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
            "labelled": labelled, "errors": errors, "starts": starts, "pw": pw, "tpl": tpl}


def rerun(ds: str, name: str, raw: Path, gate_ckpt: Path, beat_ckpt: Path) -> dict:
    """One record as carry_fix_eval.record_job runs it, now_p and carry_a, keeping what explain_record needs; the
    record's normal labelled beats against its template; the P wave learnt step by step."""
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
    rec["learning"] = PWL.learning(sig, FS, (), TP.TEMPLATE_SEARCH_SEC)
    rec["template_at"] = None if tpl is None else [_r(tpl.start, 1), _r(tpl.end, 1)]
    rec["record_fit"] = None if tpl is None else fit_summary(fits(sig, normal_beats(beats, sym), tpl.waveform))
    return rec


def explain_record(key: str, rec: dict, verdict_rec: dict | None = None) -> tuple:
    """(one result per lost alert, a strip to draw for each) for a record run under both versions (assemble's dict,
    with rerun's extras when there); verdict_rec: the record in carry_fix_eval.json, to check its labelled alerts are
    the same."""
    labelled, pw, tpl = rec["labelled"], rec.get("pw"), rec.get("tpl")
    tpl_w = None if tpl is None else np.asarray(getattr(tpl, "waveform", tpl), np.float64)
    lost = PWL.lost_alerts(labelled, rec["runs"][NOW]["eng"][CHECK], rec["runs"][CARRY]["eng"][CHECK])
    same = verdict_rec is None or (
        [(round(a["t"], 3), a["family"], bool(a["real_new"])) for a in labelled]
        == [(round(a["t"], 3), a["family"], bool(a["real_new"])) for a in verdict_rec.get("labelled", [])])
    beats, sym_rec = rec["beats"], rec.get("sym")
    out, strips = [], []
    for a in lost:
        s = int(round(a["t_now"] * FS)) - WIN
        x = np.asarray(rec["sig"][s:s + WIN], float)
        sel = (beats >= s) & (beats < s + WIN)
        ann = beats[sel] - s
        sym = sym_rec[sel] if sym_rec is not None else None
        handed = list(rec["starts"].get(s, []))
        try:
            CF.set_version(CARRY)
            d = CW.explain(x, a["family"], handed, ann, sym, rec["size"], beats - s, sym_rec, p_wave=pw,
                           carry_template=tpl)
            trace = CW.traced(x, handed, p_wave=pw, template=tpl)["trace"]
        finally:
            CF.restore()
        d["drift"] = CW.drift(rec["sig"], rec["starts"], lambda k: beats[(beats >= k) & (beats < k + WIN)] - k, s)
        PWL.p_marks(x, d, pw)
        corr = fits(x, [e["at"] for e in d["extra"]], tpl_w) if tpl_w is not None else np.full(len(d["extra"]), np.nan)
        for e, c in zip(d["extra"], corr):
            e["cause"] = cause_of(e)
            e["template_corr"], e["template_fits"] = _r(c), bool(np.isfinite(c))
        d["cause"] = d["extra"][0]["cause"] if d["extra"] else "no extra beat"
        d["causes"] = dict(Counter(e["cause"] for e in d["extra"]))
        counts = before(trace, d["extra"][0]["decided"] if d["extra"] else len(trace))
        wfit = fit_summary(fits(x, normal_beats(ann, sym), tpl_w) if tpl_w is not None else [])
        near = {v: [round(float(t), 1) for t, f, _ in rec["runs"][v]["eng"][CHECK]
                    if f == a["family"] and a["t"] - CW.BEFORE_SEC <= t <= a["t"] + CW.BEFORE_SEC / 10]
                for v in (NOW, CARRY)}
        r = {"key": key, "family": a["family"], "t": float(a["t"]), "t_now": a["t_now"],
             "why_real": a.get("why_new", a["why"]), "gap_labelled": a.get("gap"), "start": s,
             "alerts_near": {"now": near[NOW], "carry": near[CARRY]}, "size_mv": rec["size"],
             "same_as_verdict": bool(same), "template": tpl is not None, "template_at": rec.get("template_at"),
             "record_fit": rec.get("record_fit"), "learning": rec.get("learning"), "trace_before": counts,
             "window_fit": wfit, "parts": parts_of(d, counts, wfit), "detail": d}
        out.append(r)
        strips.append((x, s / FS, ann, sym, d, CW.headline(r)))
    return out, strips


# ------------------------------------------------------------------ every new patient's fit (reported)
def fit_job(args: tuple) -> tuple:
    """One new Icentia11k patient: its patch-on QRS (from the verdict) and how its normal labelled beats fit the
    template it learns at patch-on (fit_summary)."""
    key, name, raw, size = args
    try:
        from munji_ai.data import template_pairs as TP

        sig, beats, _ = BC.W.load(name, raw, "icentia11k")
        tpl, _ = TP.templates_from_signal(sig, FS, (), TP.TEMPLATE_SEARCH_SEC)
        if tpl is None:
            return key, {"size_mv": size, "template": False}, ""
        pos, sym = MW.labels_with_symbols("icentia11k", name, raw, len(sig))
        nb = normal_beats(beats, sym if np.array_equal(pos, np.sort(beats)) else None)
        return key, {"size_mv": size, "template": True, **fit_summary(fits(sig, nb, tpl.waveform))}, ""
    except Exception as e:                                       # report, do not stop the run
        return key, None, f"{type(e).__name__}: {e}"


def run_fit(jobs: list, workers: int, t0: float) -> tuple:
    """({key: fit_job's row}, [notes]), the jobs spread over workers."""
    import carry_fix_lost_why as M                           # by module name, so spawned workers find it

    rows, notes = {}, []
    if workers <= 1:
        results = map(M.fit_job, jobs)
    else:
        import multiprocessing

        ex = ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"))
        results = (f.result() for f in as_completed([ex.submit(M.fit_job, j) for j in jobs]))
    for i, (key, row, note) in enumerate(results):
        if row is None:
            notes.append(f"{key}: {note}")
        else:
            rows[key] = row
        if (i + 1) % 25 == 0 or i + 1 == len(jobs):
            print(f"  fit {i + 1}/{len(jobs)}  {time.time() - t0:.0f} s", flush=True)
    if workers > 1:
        ex.shutdown()
    return rows, notes


def fit_lines(rows: dict) -> list:
    """The fit by patch-on QRS, under and over SMALL_QRS_MV: the records, the median share of beats fitting (and its
    quartiles), and how many records have under half fitting."""
    groups = {"under": [], "over": [], "none": 0}
    for r in rows.values():
        size = r.get("size_mv")
        if not r.get("template") or not r.get("n") or size is None or not np.isfinite(size):
            groups["none"] += 1
        else:
            groups["under" if size < SMALL_QRS_MV else "over"].append(r)
    lines = [f"(reported) the new Icentia11k patients' normal labelled beats against their patch-on template "
             f"(correlation {ALIKE_C} or more: the shape check lets them into the size memory), by patch-on QRS:"]
    for k, label in (("under", f"under {SMALL_QRS_MV} mV"), ("over", f"{SMALL_QRS_MV} mV or more")):
        g = groups[k]
        if not g:
            lines.append(f"  {label}: no record")
            continue
        sh = np.array([r["share"] for r in g], float)
        q1, q2, q3 = np.percentile(sh, [25, 50, 75])
        lines.append(f"  {label}: {len(g)} records; share of beats fitting, median {q2:.2f} (25th to 75th percentile "
                     f"{q1:.2f} to {q3:.2f}); under half fitting in {int(np.sum(sh < 0.5))} of them")
    lines.append(f"  no template, no normal labelled beats or no size: {groups['none']}")
    return lines


# ------------------------------------------------------------------ what it found
def shape_lines(r: dict) -> list:
    """The shape check's part of one lost alert: carry_a's trace before the first wave, the window's and the record's
    normal labelled beats against the template, the waves against it and the P wave, and the expected answer's
    parts."""
    if not r.get("template"):
        return ["  no QRS template learnt: the shape check did nothing here"]
    cnt, wf, rf, ext = r["trace_before"], r["window_fit"], r.get("record_fit"), r["detail"]["extra"]
    lines = [f"  carry_a before the first wave: {cnt['normal']} beats accepted the normal way, the shape check kept "
             f"{cnt['kept_out_shape']} of them out of the memory and turned down {cnt['recovery_shape']} recoveries; "
             f"the memory: {cnt['carried']} beats handed on, {cnt['added']} added, {cnt['aged_out']} aged out",
             f"  normal labelled beats against the template (learnt at {r.get('template_at')} s): the window's "
             f"{wf['n']}, correlation median {_f(wf['median'])}, {_f(wf['share'])} of them at {ALIKE_C} or more"
             + (f"; the record's {rf['n']}, median {_f(rf['median'])}, {_f(rf['share'])} at {ALIKE_C} or more"
                if rf else "")]
    if ext:
        g = r.get("learning") or {}
        pw = (f"called the patient's P wave {sum(bool(e.get('p_wave')) for e in ext)} of {len(ext)}"
              if g.get("found") else f"no P wave learnt (stopped at: {g.get('stopped')})")
        lines.append(f"  carry_a's waves against the template: "
                     f"{['no fit' if e['template_corr'] is None else e['template_corr'] for e in ext]}; {pw}")
    lines.append("  the expected answer: " + ", ".join(f"{k} {'yes' if v else 'no'}" for k, v in r["parts"].items()))
    return lines


def why_lines(results: list) -> list:
    """Each lost alert (carry_lost_why.summary's lines, then shape_lines), then the totals and the expected answer."""
    lines = []
    for r in results:
        one = CW.summary([r])
        lines += (one[:one.index("")] if "" in one else one) + shape_lines(r)
    done = [r for r in results if r["detail"] is not None]
    extra = [e for r in done for e in r["detail"]["extra"]]
    lines.append("")
    lines.append(f"By lost alert, the first wave carry_a counted: {dict(Counter(r['detail']['cause'] for r in done))}")
    if extra:
        cs = [e["template_corr"] for e in extra if e["template_corr"] is not None]
        lines.append(f"The waves carry_a counted and now_p did not: {len(extra)}; taken by "
                     f"{dict(Counter(e['how'] for e in extra))}; correlation with the template, median "
                     f"{_f(float(np.median(cs)) if cs else None)}; where it does not fit: "
                     f"{sum(not e['template_fits'] for e in extra)}")
    lines.append(f"The expected answer (set before looking), of the {len(results)} lost alerts:")
    for k, what in PARTS.items():
        lines.append(f"  {k}. {what}: {sum(bool(r['parts'][k]) for r in done)}")
    lines.append(f"  all four: {sum(all(r['parts'].values()) for r in done)}")
    return lines


# ------------------------------------------------------------------ running
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--verdict", type=Path, default=CF.OUT / CF.OUT_FILE, help="carry_fix_eval.py's results")
    ap.add_argument("--raw", type=Path, default=C.RAW_DIR)
    ap.add_argument("--extra", type=Path, default=BM.EXTRA, help="where the new Icentia11k patients were fetched")
    ap.add_argument("--gate-ckpt", type=Path, default=Path("checkpoints/quality_gate.pt"))
    ap.add_argument("--beat-ckpt", type=Path, default=BC.BEAT_CKPT)
    ap.add_argument("--no-fit", action="store_true", help="skip every new patient's template fit (reported)")
    ap.add_argument("--workers", type=int, default=max(1, min(4, (os.cpu_count() or 2) - 1)))
    ap.add_argument("--out", type=Path, default=CF.OUT)
    a = ap.parse_args(argv)
    t0 = time.time()
    if not a.verdict.exists():
        print(f"no {a.verdict}: run experiments/carry_fix_eval.py first")
        return 1
    for p, what in ((a.gate_ckpt, "quality gate"), (a.beat_ckpt, "beat model")):
        if not p.exists():
            print(f"no {what} at {p}")
            return 1
    js = json.loads(a.verdict.read_text())
    recs, cinc = lost_from_verdict(js)
    print(f"from {a.verdict}: real alerts {CARRY} lost in {[k for k, _ in recs] or 'no record'}; CinC true alarms "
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
    print("\nWHY THE QRS SHAPE CHECK LOST REAL ALERTS (now: now_p, carry: carry_a, both checked)\n" + "\n".join(lines))
    if notes:
        print("  not run: " + "; ".join(notes))
    if not all(r.get("same_as_verdict", True) for r in results):
        print("  note: a record's labelled alerts differ from carry_fix_eval.json's")
    files = CW.pictures(strips, a.out / PIC_DIR)
    a.out.mkdir(parents=True, exist_ok=True)
    path = a.out / OUT_FILE
    out = {"lines": lines, "results": results, "pictures": files, "notes": notes,
           "counts": dict(Counter(r["family"] for r in results))}
    path.write_text(json.dumps(out, indent=1, default=float))
    print(f"\n{time.time() - t0:.0f} s; results in {path}; pictures: {', '.join(files) or 'none'}", flush=True)
    if a.no_fit:
        return 0
    sizes = {k: r.get("size_mv") for k, r in js.get("records", {}).items()}
    jobs = [(f"icentia_new/{p}_s00", f"{p}_s00", a.extra, sizes.get(f"icentia_new/{p}_s00"))
            for p in js.get("icentia_new", [])]
    print(f"\nevery new patient's template fit (reported): {len(jobs)} records, {a.workers} workers", flush=True)
    if a.workers > 1:
        os.environ.setdefault("OMP_NUM_THREADS", "1")
    rows, fit_notes = run_fit(jobs, a.workers, t0)
    fl = fit_lines(rows)
    print("\n" + "\n".join(fl))
    if fit_notes:
        print("  not read: " + "; ".join(fit_notes))
    out.update(fit=rows, fit_lines=fl, fit_notes=fit_notes)
    path.write_text(json.dumps(out, indent=1, default=float))
    print(f"\n{time.time() - t0:.0f} s; results in {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
