"""Why the memory that goes on lost two real alerts with the P-wave check on (p_wave_eval.py's step 2).

    python experiments/p_wave_lost_why.py

Why. p_wave_eval.py (6 Dec 2026): step 1 passed, so P_WAVE_CHECK is on. Step 2 failed: with the check on, the memory
that goes on (MEMORY_CARRY) cut false alerts on 300 new Icentia11k patients from 60.31 to 17.44 per 24 h, but lost
CinC 2015 b187l's true bradycardia (no P wave was learnt for it) and a real absence in Icentia11k p02161_s00
(patch-on QRS 0.22 mV). This finds each lost alert again and shows what the detector did differently there, as
carry_lost_why.py did for memory_carry_eval.py, now with each record's P wave; and why no P wave was learnt where
none was. It changes nothing and judges nothing: any change it suggests is judged again on patients nobody has
looked at.

The expected answer, set before looking:
  - b187l: no P wave learnt because its 300 s hold no patch-on stretch (no 10 s at 40 to 100 bpm with one main
    shape); and carry counted waves between the slow beats, taken by a recovery while its memory was smaller than
    now's (carry_lost_why's cause "smaller memory, size rule").
  - p02161_s00: carry counted something inside the real gap that now did not, by the same cause.
Whatever carry counted, the check did not take it for the patient's P wave (it cannot have, or carry would not have
counted it): the lines say why not, or that no P wave was learnt.

What it does:
  1. From p_wave_eval.json: the records where carry_p matched fewer real labelled alerts than now_p (bar D), and the
     CinC 2015 records whose true alarm now_p raised with the beat model check and carry_p did not (bar B).
  2. Each again, both versions, as p_wave_eval.py ran them, with the record's P wave learnt as at patch-on: the lost
     alerts, each a real labelled alert (real_check's verdict) an alert of now_p matched (its family within 30 s;
     absence on the same gap, by more than 150 ms) and none of carry_p did. CinC: the first window from the 50 s
     before the alarm that now_p raised it in and carry_p did not.
  3. For each, carry_lost_why.explain on that window with the P wave: the beats carry_p counted that now_p did not,
     how and why (carry_lost_why's causes), and for each its correlation and size against the P wave, its
     correlation with the QRS template, and the first reason the check did not call it the patient's P wave (it
     cannot have, or carry_p would not have counted it).
  4. For each record, the P wave learnt step by step (learning): the beats found where the app searches; the 10 s
     stretches, those at 40 to 100 bpm, those with one shape too; the patch-on stretch, its beats, those matching its
     template at 0.90; how steady the wave before them is; its size against 1/32 of the QRS's; where it stopped.
  5. Pictures as carry_lost_why.py's. In them and in its lines, now is now_p and carry is carry_p (both checked).

Reads checkpoints/p_wave/p_wave_eval.json and the same records; writes checkpoints/p_wave/p_wave_lost_why.json and
checkpoints/p_wave/p_wave_lost_why/lost_N.png. Runs the gate and the beat model on those records only: minutes.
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
import carry_lost_why as CW  # noqa: E402
import detector_compare as D  # noqa: E402
import missed_beats_why as MW  # noqa: E402
import p_wave_eval as PE  # noqa: E402
import real_recount as RR  # noqa: E402

from munji_ai import config as C  # noqa: E402

FS = C.TARGET_FS
WIN, STEP = CW.WIN, CW.STEP
CHECK = PE.CHECK
NOW, CARRY = "now_p", "carry_p"
STOPS = ("too few beats", "no patch-on stretch", "too few matching beats", "no steady wave before the beats",
         "under 1/32 of the QRS")
EXPECTED_STOP = STOPS[1]
OUT_FILE = "p_wave_lost_why.json"
PIC_DIR = "p_wave_lost_why"


def _r(v, k: int = 2):
    return None if v is None or not np.isfinite(v) else round(float(v), k)


# ------------------------------------------------------------------ which alerts were lost (pure)
def lost_from_verdict(js: dict) -> tuple:
    """([(record key, the families carry_p matched fewer real labelled alerts of)], [CinC record names whose true
    alarm now_p raised with the beat model check and carry_p did not]), from p_wave_eval.json."""
    recs, cinc = [], []
    for key, r in sorted(js.get("records", {}).items()):
        if key.startswith("cinc/"):
            a, b = r.get(NOW, {}), r.get(CARRY, {})
            if a.get("true") and a.get("raised", {}).get(CHECK) and not b.get("raised", {}).get(CHECK):
                cinc.append(key.split("/", 1)[1])
            continue
        fams = [f for f in PE.FAMILIES
                if r[CARRY][CHECK]["caught_real"].get(f, 0) < r[NOW][CHECK]["caught_real"].get(f, 0)]
        if fams:
            recs.append((key, fams))
    return recs, cinc


def lost_alerts(labelled: list, eng_now: list, eng_carry: list) -> list:
    """The real labelled alerts (real_check's verdict, real_new) an alert of now_p matched (real_recount.caught_strict:
    its family within 30 s; absence on the same gap, by more than 150 ms) and none of carry_p did, each with t_now:
    the time of now_p's matching alert nearest it."""
    out = []
    for a in labelled:
        t, fam, gap = a["t"], a["family"], a.get("gap")
        if not a["real_new"] or not RR.caught_strict(t, fam, gap, eng_now):
            continue
        if RR.caught_strict(t, fam, gap, eng_carry):
            continue
        near = [u for u, f, g in eng_now if RR.caught_strict(t, fam, gap, [(u, f, g)])]
        out.append({**a, "t_now": float(min(near, key=lambda u: abs(u - t)))})
    return out


# ------------------------------------------------------------------ the P wave, step by step (pure)
def learning(x: np.ndarray, fs: int, blocked=(), search_sec: float | None = None) -> dict:
    """The P wave learnt step by step, as p_wave.from_signal and p_wave.learn learn it: the beats found where the app
    searches (template_pairs.detect_all); the 10 s stretches, those at 40 to 100 bpm, those with one shape too
    (beat_match.calibrations); the patch-on stretch (beat_match.first_template); its beats, those matching its
    template at 0.90; the share of them the wave before them matches at 0.90 (steady; beat_match.stretch_template
    needs 0.80); its size over the QRS's (share; 1/32 needed); and stopped, the first step that stopped it (STOPS),
    None when found (found agrees with p_wave.from_signal)."""
    from munji_ai.data import template_pairs as TP
    from munji_ai.rules import beat_match as BMT
    from munji_ai.rules import p_wave as PW

    x = np.asarray(x, np.float64)
    end = None if search_sec is None else int(search_sec * fs)
    p, ext = BMT.beat_windows(x, TP.detect_all(x, fs, end=end), fs)
    t = p / fs
    out = {"beats": int(len(p)), "searched_sec": _r((len(x) if end is None else min(end, len(x))) / fs, 1),
           "found": False}
    if len(p) < BMT.CAL_MIN_BEATS:
        return {**out, "stopped": STOPS[0]}
    out["stretches"] = BMT.calibrations(t, ext, fs)[1]
    tpl = BMT.first_template(t, ext, fs, blocked=list(blocked))
    if tpl is None:
        return {**out, "stopped": STOPS[1]}
    out["stretch_sec"] = [_r(tpl.start, 1), _r(tpl.end, 1)]
    _, _, lag = BMT.sizes(fs)
    idx = np.flatnonzero((t >= tpl.start) & (t < tpl.end))
    out["in_stretch"] = int(idx.size)
    if idx.size < BMT.CAL_MIN_BEATS:
        return {**out, "stopped": STOPS[2]}
    r, k = BMT.best_corr(ext[idx], tpl.waveform, with_shift=True)
    good = r >= BMT.CAL_MATCH
    out["matching"] = int(good.sum())
    centres = p[idx][good] + (k[good] - lag)
    a, b = int(round(PW.SEARCH_FROM_SEC * fs)), int(round(PW.SEARCH_TO_SEC * fs))
    centres = centres[centres - a >= 0]
    if centres.size < BMT.CAL_MIN_BEATS:
        return {**out, "stopped": STOPS[2]}
    area = np.median(x[(centres - a)[:, None] + np.arange(a - b + 1)[None, :]], axis=0)
    before = a - int(np.argmax(np.abs(area - np.median(area))))
    half, L = int(round(PW.P_HALF_SEC * fs)), PW.p_len(fs)
    starts = centres - before - half - lag
    starts = starts[(starts >= 0) & (starts + L + 2 * lag <= len(x))]
    out["before_r_ms"] = int(round(1000.0 * before / fs))
    if starts.size < BMT.CAL_MIN_BEATS:
        return {**out, "stopped": STOPS[2]}
    win = x[starts[:, None] + np.arange(L + 2 * lag)[None, :]]
    rr, _ = BMT.best_corr(win, np.median(win[:, lag:lag + L], axis=0), with_shift=True)
    out["steady"] = _r(float(np.mean(rr >= BMT.CAL_MATCH)))
    ptpl = BMT.stretch_template(win, L, lag)
    if ptpl is None:
        return {**out, "stopped": STOPS[3]}
    out["share"] = _r(float(np.ptp(ptpl)) / max(float(np.ptp(tpl.waveform)), 1e-12), 3)
    if np.ptp(ptpl) < PW.MIN_SHARE_OF_R * np.ptp(tpl.waveform):
        return {**out, "stopped": STOPS[4]}
    return {**out, "stopped": None, "found": True}


NOT_P = ("does not fit in the window", "unlike the P wave", "not the P wave's size", "more like the QRS")


def not_p(cp: float, sp: float, cq: float) -> str | None:
    """The first reason p_wave.is_p says no (NOT_P), from its correlation (cp) and size (sp) against the P wave and
    its correlation against the QRS template (cq); None where it says yes."""
    from munji_ai.rules import beat_match as BMT

    if not np.isfinite(cp):
        return NOT_P[0]
    if cp < BMT.ALIKE_C:
        return NOT_P[1]
    if not 1.0 / BMT.SIZE_FACTOR <= sp <= BMT.SIZE_FACTOR:
        return NOT_P[2]
    if not np.isfinite(cq) or cp <= cq:
        return NOT_P[3]
    return None


def p_marks(x: np.ndarray, d: dict, pw) -> None:
    """Adds to each extra beat of d (carry_lost_why.explain's) its correlation with the P wave (p_corr), its size
    against it (p_size) and its correlation with the QRS template (qrs_corr), at its own best shift, whether the
    check calls it the patient's P wave (p_wave) and if not why (not_p); all None with no P wave learnt."""
    from munji_ai.rules import beat_match as BMT
    from munji_ai.rules import p_wave as PW

    x = np.asarray(x, float)
    pre_q, _, lag = BMT.sizes(FS)
    for e in d["extra"]:
        if pw is None:
            e.update(p_wave=None, p_corr=None, p_size=None, qrs_corr=None, not_p=None)
            continue
        cp, sp = PW.fit(x, e["at"], pw.p, (pw.p.size - 1) // 2, lag)
        cq, _ = PW.fit(x, e["at"], pw.qrs, pre_q, lag)
        e.update(p_wave=bool(PW.is_p(x, e["at"], pw, FS)), p_corr=_r(cp), p_size=_r(sp), qrs_corr=_r(cq),
                 not_p=not_p(cp, sp, cq))


# ------------------------------------------------------------------ one record, both versions
def assemble(sig, beats, skip, p5, bm, covered, size, pw, sym=None, errors=0, real=None) -> dict:
    """The record under now_p and carry_p (p_wave_eval.version_run, with the record's P wave pw), its labelled
    alerts, real or not as p_wave_eval.py judged them (size05_real_eval, then real_check with the record; real: a
    function (family, x, ann) -> bool in their place, for tests), and the memory carry_p starts each window from."""
    sig, beats = np.asarray(sig, float), np.sort(np.asarray(beats, np.int64))
    runs = {}
    try:
        for v in (NOW, CARRY):
            PE.set_version(v)
            runs[v] = PE.version_run(sig, beats, skip, p5, bm, covered, pw)
    finally:
        PE.restore()
    labelled = []
    for t, fam, gap in runs[NOW]["ref"]:
        e = int(round(t * FS))
        s = max(0, e - WIN)
        ann = beats[(beats >= s) & (beats < e)] - s
        ok, why = (real(fam, sig[s:e], ann), "given") if real else PE.S5.is_real(fam, sig[s:e], ann, size)
        labelled.append({"t": float(t), "family": fam, "real": bool(ok), "why": why, "gap": list(gap)})
    if real:
        labelled = [{**a, "real_old": a["real"], "real_new": a["real"], "why_new": "given"} for a in labelled]
    else:
        labelled = RR.judged(sig, beats, labelled, size)
    return {"sig": sig, "beats": beats, "sym": sym, "size": float(size) if size is not None else None, "runs": runs,
            "labelled": labelled, "errors": errors, "starts": CW.carries(sig, skip, p_wave=pw), "pw": pw}


def rerun(ds: str, name: str, raw: Path, gate_ckpt: Path, beat_ckpt: Path) -> dict:
    """One record as p_wave_eval.record_job runs it, now_p and carry_p, keeping what explain_record needs, and the P
    wave learnt step by step."""
    from munji_ai.data import template_pairs as TP
    from munji_ai.eval import eval_rules_holter as H
    from munji_ai.rules import p_wave as PW

    sig, beats, skip = BC.W.load(name, raw, ds)
    beats = np.sort(np.asarray(beats, np.int64))
    valid = ~H.missing_mask(ds, name, raw, len(sig))
    _, wide = TP.templates_from_signal(sig, FS, (), TP.TEMPLATE_SEARCH_SEC)
    size = TP.patient_qrs_mv(wide, FS)
    pw = PW.from_signal(sig, FS, (), TP.TEMPLATE_SEARCH_SEC)
    p5 = BC.RG.gate_blocks(gate_ckpt, sig)
    bm, covered, errors = BC.beat_model_beats(sig, p5, valid, BC.segmenter(beat_ckpt))
    pos, sym = MW.labels_with_symbols(ds, name, raw, len(sig))
    rec = assemble(sig, beats, skip, p5, bm, covered, size, pw, sym if np.array_equal(pos, beats) else None, errors)
    rec["learning"] = learning(sig, FS, (), TP.TEMPLATE_SEARCH_SEC)
    return rec


def explain_record(key: str, rec: dict, verdict_rec: dict | None = None) -> tuple:
    """(one result per lost alert, a strip to draw for each) for a record run under both versions (assemble's dict);
    verdict_rec: the record in p_wave_eval.json, to check its labelled alerts are the same."""
    labelled, pw = rec["labelled"], rec.get("pw")
    lost = lost_alerts(labelled, rec["runs"][NOW]["eng"][CHECK], rec["runs"][CARRY]["eng"][CHECK])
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
        d = CW.explain(x, a["family"], rec["starts"].get(s, []), ann, sym, rec["size"], beats - s, sym_rec, p_wave=pw)
        d["drift"] = CW.drift(rec["sig"], rec["starts"], lambda k: beats[(beats >= k) & (beats < k + WIN)] - k, s)
        p_marks(x, d, pw)
        near = {v: [round(float(t), 1) for t, f, _ in rec["runs"][v]["eng"][CHECK]
                    if f == a["family"] and a["t"] - CW.BEFORE_SEC <= t <= a["t"] + CW.BEFORE_SEC / 10]
                for v in (NOW, CARRY)}
        r = {"key": key, "family": a["family"], "t": float(a["t"]), "t_now": a["t_now"],
             "why_real": a.get("why_new", a["why"]), "gap_labelled": a.get("gap"), "start": s,
             "alerts_near": {"now": near[NOW], "carry": near[CARRY]}, "size_mv": rec["size"],
             "same_as_verdict": bool(same), "learning": rec.get("learning"), "detail": d}
        out.append(r)
        strips.append((x, s / FS, ann, sym, d, CW.headline(r)))
    return out, strips


# ------------------------------------------------------------------ CinC 2015
def cinc_lost(path: Path, gate_ckpt: Path, beat_ckpt: Path) -> tuple:
    """One CinC 2015 record read as p_wave_eval.cinc_job reads it, its P wave learnt from its 300 s; then
    carry_lost_why.cinc_explained with it, and the P wave step by step."""
    import wfdb

    from munji_ai.data.preprocess import model_path
    from munji_ai.eval import eval_rules_challenge2015 as EC
    from munji_ai.rules import p_wave as PW

    rec = wfdb.rdrecord(str(Path(path).with_suffix("")))
    kind, _ = EC._alarm(rec.comments or [])
    ch = EC._pick_lead(rec.sig_name)
    fs = int(round(rec.fs))
    raw = np.asarray(rec.p_signal[:int(D.CINC_BEFORE_SEC * fs), ch], float)
    x = model_path(np.nan_to_num(raw), fs)
    valid = ~np.isnan(raw)
    if len(x) != len(raw):
        valid = valid[np.minimum((np.arange(len(x)) * len(raw) // len(x)), len(raw) - 1)]
    pw = PW.from_signal(x, FS)
    p5 = BC.RG.gate_blocks(gate_ckpt, x)
    bm, covered, _ = BC.beat_model_beats(x, p5, valid, BC.segmenter(beat_ckpt))
    lo = int((D.CINC_BEFORE_SEC - EC.LOOKBACK_SEC) * FS)
    return cinc_with(Path(path).stem, x, valid, bm, covered, kind, lo, EC.ALARMS[kind], rec.sig_name[ch], pw)


def cinc_with(name: str, x, valid, bm, covered, kind: str, lo: int, alarm_kinds: set, lead: str, pw) -> tuple:
    """carry_lost_why.cinc_explained with the P wave pw (both versions checked, as p_wave_eval.cinc_job runs them),
    the extra beats marked against it, and the P wave step by step (learnt from the whole record, as cinc_job)."""
    def reports(w, beats, whole, c):
        return PE.reports(w, beats, whole, c, STEP, pw)

    r, strip = CW.cinc_explained(name, x, valid, bm, covered, kind, lo, alarm_kinds, lead, p_wave=pw,
                                 reports=reports)
    if r["detail"] is not None:
        p_marks(np.asarray(x, float)[r["start"]:r["start"] + WIN], r["detail"], pw)
    r["learning"] = learning(x, FS)
    return r, strip


# ------------------------------------------------------------------ what it found
def p_lines(results: list) -> list:
    """The P wave of each record, step by step, and carry's extra beats against it."""
    lines = ["", "The P wave of each record, learnt as at patch-on:"]
    for r in results:
        g = r.get("learning") or {}
        st = g.get("stretches") or {}
        parts = ["learnt" if g.get("found") else f"none, stopped at: {g.get('stopped')}",
                 f"{g.get('beats')} beats in the {g.get('searched_sec')} s searched"]
        if st:
            parts.append(f"10 s stretches {st.get('stretches')}, at 40 to 100 bpm {st.get('rate')}, with one shape "
                         f"too {st.get('shape')}")
        if "in_stretch" in g:
            parts.append(f"patch-on stretch {g.get('stretch_sec')} s: {g['in_stretch']} beats, {g.get('matching')} "
                         "matching its template")
        if "steady" in g:
            parts.append(f"the wave {g.get('before_r_ms')} ms before R steady in {g['steady']} of them (0.80 needed)")
        if "share" in g:
            parts.append(f"its size {g['share']} of the QRS's (1/32 needed)")
        lines.append(f"  {r['key']}: " + "; ".join(parts))
        marks = [e for e in ((r.get("detail") or {}).get("extra") or []) if e.get("p_wave") is not None]
        if marks:
            cp, sp = CW._med([e["p_corr"] for e in marks]), CW._med([e["p_size"] for e in marks])
            cq = CW._med([e["qrs_corr"] for e in marks])
            lines.append(f"    carry's extra beats against the P wave: correlation median {cp:.2f} (0.90 to be "
                         f"alike), size {sp:.2f} of it (1/2 to 2), with the QRS template {cq:.2f}; called P waves: "
                         f"{sum(e['p_wave'] for e in marks)} of {len(marks)}; why not: "
                         f"{dict(Counter(e['not_p'] for e in marks if e['not_p']))}")
    cinc = [r for r in results if r["key"].startswith("cinc/") and not (r.get("learning") or {}).get("found")]
    hits = sum((r.get("learning") or {}).get("stopped") == EXPECTED_STOP for r in cinc)
    lines.append(f"The expected answer for the P wave ({EXPECTED_STOP}, set before looking): {hits} of the "
                 f"{len(cinc)} CinC records without one")
    return lines


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--verdict", type=Path, default=PE.OUT / PE.OUT_FILE, help="p_wave_eval.py's results")
    ap.add_argument("--raw", type=Path, default=C.RAW_DIR)
    ap.add_argument("--extra", type=Path, default=BM.EXTRA, help="where the new Icentia11k patients were fetched")
    ap.add_argument("--gate-ckpt", type=Path, default=Path("checkpoints/quality_gate.pt"))
    ap.add_argument("--beat-ckpt", type=Path, default=BC.BEAT_CKPT)
    ap.add_argument("--cinc", type=Path, default=D.CINC_DIR)
    ap.add_argument("--out", type=Path, default=PE.OUT)
    a = ap.parse_args(argv)
    t0 = time.time()
    if not a.verdict.exists():
        print(f"no {a.verdict}: run experiments/p_wave_eval.py first")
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
            rec = rerun(CW.DS_OF[tag], name, a.extra if tag == "icentia_new" else a.raw, a.gate_ckpt, a.beat_ckpt)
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
    lines = CW.summary(results) + p_lines(results)
    print("\nWHY THE MEMORY THAT GOES ON LOST REAL ALERTS WITH THE P-WAVE CHECK ON (now: now_p, carry: carry_p)\n"
          + "\n".join(lines))
    if notes:
        print("  not run: " + "; ".join(notes))
    if not all(r.get("same_as_verdict", True) for r in results):
        print("  note: a record's labelled alerts differ from p_wave_eval.json's")
    files = CW.pictures(strips, a.out / PIC_DIR)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / OUT_FILE).write_text(json.dumps({"lines": lines, "results": results, "pictures": files, "notes": notes,
                                              "counts": dict(Counter(r["family"] for r in results))},
                                             indent=1, default=float))
    print(f"\n{time.time() - t0:.0f} s; results in {a.out / OUT_FILE}; pictures: {', '.join(files) or 'none'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
