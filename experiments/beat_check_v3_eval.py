"""The beat model check with the beat model the app ships (v3), against no check, in the app as it is today (now_p):
does the check withhold a real alert? (14 December 2026)

    caffeinate -i python experiments/beat_check_v3_eval.py                                  # the run, judged
    python experiments/beat_check_v3_eval.py --icentia 5 --edb 2 --fantasia 2 --ltstdb 2   # a quick look, not judged

Why. Before the app sends a bradycardia, pause or tachycardia finding it checks it against the beat model's beats
(beat_check_eval.CHECK; config.BEAT_CHECK, BEAT_CHECK_TACHY), and withholds it when they leave no such finding. The
check was adopted on 3 December (beat_check_more.py: fewer false alerts, no real alert lost), and every evaluation of
the rate alerts since has run it. On 14 December the machine many of them ran on (Safa's Mac, p_wave_eval.py among
them) was found to hold beat model v2 (epoch 12) as checkpoints/beat_segmenter.pt; the scripts read that file without
a fingerprint check, and the date on it cannot say since when it was there. The app ships v3 (epoch 10,
exports/beat_segmenter.json). So the check's safety bars may have been measured on v2 only. This measures them on v3.

What is compared, in one run: the app today (now_p, as must_count_eval.py sets it: the gate as deployed, leads on,
the P-wave check, each record's P wave and QRS template learnt once at patch-on, GAP_SEARCH and MUST_COUNT off), its
rate alerts from the same rate reports without the check (OURS) and with it (CHECK), the beat model the exported
checkpoint (refused otherwise, as the gate). The check can only take findings away, so the question is whether it takes
a real one.

The data (fixed before running), no test split: must_count_eval.py's (14 December), so the run stays comparable with
it. Nothing here is chosen or tuned, so patients looked at before are fine.
    Icentia11k, new patients: gap_search_eval.py's 300 (its selection file, on disk).
    EDB and Fantasia: every train and val record (beat_check_more.records).
    LTSTDB: every train and val record with a lead near CM5 (ltstdb_eval.plan), on that lead.
    CinC 2015: the training alarms experts labelled.
    Synthetic: beat_check_eval.synthetic, the beat model on every window.
    Built true pauses: 8 in every record of the four sources (gap_search_eval.PAUSES_PER_RECORD), built and measured
        as there (carry_recheck_eval.build_pause, version_run on the stretch; clean when every leftover is under
        0.15 mV, pause_leftovers.pause_left).
    Left out: the streams that run no beat model check (gap_search_eval's J and K, must_count_eval's L and M, the heart
        blocks of p_wave_eval.p_streams): the check is not in them, so the beat model changes nothing there.

Real labelled alerts and their matching: as carry_recheck_eval.py (an absence REAL by real_check.judge_local, the
UNSURE ones apart; an absence matched only on the same gap), both ways matched by matches_local.

Pass (fixed before running), with the check against without it:
    A. no error: the beat model, every record, every built pause, every synthetic case; no record failed;
    B. CinC 2015, each alarm type: every true alarm raised without the check is raised with it, and no false one is
       raised with the check alone;
    C. synthetic: every right answer without the check kept with it (beat_check_eval.lost_synthetic);
    D. no REAL labelled alert caught without the check is missed with it: new Icentia11k patients, EDB, Fantasia,
       LTSTDB (the UNSURE absences counted apart, reported);
    I. built true pauses, clean, of the new patients: on every one the app alerts on without the check, it alerts
       with it too, as strong (an asystole where it was one). Judged when the app sends a pause alert (not an
       asystole) without the check on gap_search_eval.MIN_PAUSE_ALERTED (200) of them or more, as there.
    Judged only on every record of the four sources (no --icentia, --edb, --fantasia or --ltstdb) and with CinC true
    alarms. Passes: the check's safety bars hold on v3. Fails: what was lost is listed, and the team decides (no new
    neural model; the check stays as it is meanwhile).
Reported, not judged: false alerts per 24 h without and with the check, each source, by family and at a patch-on QRS
under config.SMALL_QRS_MV; heart rate within EC13 (the same both ways: it is the detector's); the UNSURE absences;
CinC each way; the built pauses of every source, clean and not. Not drawn: what is lost is named by record and time.

Expected answer (written 14 December 2026, before any run; ours): A to I pass, and the check cuts false alerts on
every source (on 3 December, with the app as it was then and other patients, beat_check_more.py measured 112.6 to
94.8 per 24 h; not comparable, so not a bar).

About 4 hours on four workers (LTSTDB's 24 h records on three, about 2 GB each). It took 6.2 hours (22,201 s,
the quick look's jobs reused).

Result (15 December 2026, Safa's Mac, the exported checkpoints, every record of the four sources): FAIL on D and I.
    A. no error: ok.
    B. CinC 2015 (336 records), without -> with the check: asystole true 6 -> 6 of 21, false 14 -> 14 of 88;
       bradycardia true 28 -> 28 of 46, false 6 -> 5 of 41; tachycardia true 86 -> 86 of 131, false 4 -> 4 of 9: ok.
    C. synthetic, 40 cases: ok.
    D. FAIL. New Icentia11k patients (300 records, 341 h): brady 15 -> 14 of 15, lost icentia_new/p02915_s00 brady at
       72.5 s; absence 0 -> 0 of 0. EDB (78 records, 155 h) brady 19 -> 19 of 19; Fantasia (32, 63 h) brady
       5 -> 5 of 5; LTSTDB (40, 915 h) absence 0 -> 0 of 1. UNSURE absences caught without the check and missed
       with it: 1 (icentia_new/p04555_s00 at 580.0 s), none elsewhere.
    I. FAIL. 558 clean built pauses of the new patients; the app alerts on 543 without the check (311 of them pause
       alerts, so judged); with the check 7 get no alert (each pause -> None): p05483_s00 at 2880 s, p07347_s00 at
       790 s, p06644_s00 at 2360 s, p03196_s00 at 790 s, p04128_s00 at 3930 s, p08971_s00 at 1780 s, p03096_s00 at
       810 s.
    Reported. False alerts per 24 h, without -> with the check: new Icentia11k 105.13 -> 66.33 (absence 50.70 -> 37.18,
       brady 52.18 -> 26.90, tachy 2.25 -> 2.25), at a patch-on QRS under 0.5 mV (67 records) 337.08 -> 237.96;
       EDB 4.95 -> 3.25; Fantasia 0.38 -> 0.00; LTSTDB 20.63 -> 2.07, under 0.5 mV (3 records) 181.35 -> 23.10.
       Heart rate within EC13: new Icentia11k 0.9189, EDB 0.9993, Fantasia 0.9999, LTSTDB 0.9986. Built pauses weaker
       with the check, clean and not clean: new Icentia11k 7 of 558 and 315 of 1,204; EDB 11 of 43 and 182 of 499;
       Fantasia 0 of 13 and 68 of 243; LTSTDB 0 of 26 and 95 of 278.
    Against the expected answer: wrong on D and I; the cut in false alerts was as expected. Before 14 December (likely
    on v2) no real alert was lost to the check (beat_check_more.py), and must_count_eval.py's now_p, with the check,
    raised a real bradycardia in p02915_s00; no run before this one compared built pauses with and without the
    check. As written above, the check stays as it is and the team decides. Why each was withheld:
    experiments/beat_check_v3_why.py (15 December 2026).

Reads the records gap_search_eval.py and ltstdb_eval.py fetched; writes
checkpoints/beat_check_v3/beat_check_v3_eval.json (--out). A stopped run goes on from where it stopped (each job kept
as it ends, as must_count_eval.py).
"""

from __future__ import annotations

import argparse
import hashlib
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
import carry_fix_eval as CF  # noqa: E402
import carry_recheck_eval as G  # noqa: E402
import detector_compare as D  # noqa: E402
import gap_search_eval as GSE  # noqa: E402
import ltstdb_eval as LE  # noqa: E402  (registers LTSTDB in this process and in each worker)
import must_count_eval as MC  # noqa: E402
import pause_leftovers as PL  # noqa: E402
import real_check as RC  # noqa: E402
import size05_real_eval as S5  # noqa: E402
import template_guard_eval as TG  # noqa: E402

from munji_ai import config as C  # noqa: E402

FS = C.TARGET_FS
OURS, CHECK = BC.OURS, BC.CHECK
ENGINES = (OURS, CHECK)
WAY = {OURS: "without the check", CHECK: "with the check"}
BASE = MC.BASE                                             # now_p
SOURCES = MC.SOURCES                                       # the new patients, EDB, Fantasia, LTSTDB
JUDGED_TAG = MC.JUDGED_TAG                                 # icentia_new: bar I's built pauses
FAMILIES = G.FAMILIES
RANK = G.RANK
CINC_SKIPS = ("no true or false label for a rate alarm", "no ECG lead", "no signal in the 50 s before the alarm")
OUT = Path("checkpoints/beat_check_v3")
OUT_FILE = "beat_check_v3_eval.json"
SYNTHETIC_FILE = MC.SYNTHETIC_FILE                         # kept beside the jobs (MC.kept leaves it out)
SIGNATURE_FILE = MC.SIGNATURE_FILE


# ------------------------------------------------------------------ the app today
@contextmanager
def now_p():
    """The app's switches as must_count_eval.py sets now_p, for template_guard_eval's jobs too; all put back."""
    keep = (TG.RUN, TG.REPORTED, TG.set_version, TG.restore)
    TG.RUN, TG.REPORTED, TG.set_version, TG.restore = (BASE,), BASE, MC.set_version, MC.restore
    MC.set_version(BASE)
    try:
        yield
    finally:
        MC.restore()
        TG.RUN, TG.REPORTED, TG.set_version, TG.restore = keep


def exported(key: str, path: Path, exports: Path = Path("exports")) -> tuple:
    """(is the checkpoint the one the app's TFLite file was made from, its SHA-256): exports/<model>.json's record."""
    from munji_ai.inference.app_reference import EXPORT_NAMES

    rec = json.loads((Path(exports) / f"{EXPORT_NAMES[key]}.json").read_text()).get("checkpoint") or {}
    got = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    return got == rec.get("sha256"), got


# ------------------------------------------------------------------ one record
def labelled_of(sig, beats, ref: list, size) -> list:
    """The record's labelled alerts as carry_recheck_eval.record_job judges them (size05's, then judge_local's)."""
    win = int(C.RULES_WINDOW_SEC * FS)
    out = []
    for t, fam, gap in ref:
        e = int(round(t * FS))
        s = max(0, e - win)
        real, why = S5.is_real(fam, sig[s:e], beats[(beats >= s) & (beats < e)] - s, size)
        out.append({"t": t, "family": fam, "real": bool(real), "why": why, "gap": list(gap)})
    return G.judged_local(sig, beats, out, size)


def pause_windows(beats, skip, n: int) -> list:
    """carry_recheck_eval.pause_windows with gap_search_eval's eight a record."""
    keep = G.PAUSES_PER_RECORD
    G.PAUSES_PER_RECORD = GSE.PAUSES_PER_RECORD
    try:
        return G.pause_windows(beats, skip, n)
    finally:
        G.PAUSES_PER_RECORD = keep


def pause_case(name: str, sig, beats, skip, valid, c: int, kind: str, gap_sec: float, size, pw, tpl, gate_ckpt,
               model) -> dict:
    """One built pause, as carry_recheck_eval.pause_case builds and runs it and carry_final_eval.pause_case measures
    its leftovers, with both ways' alert on its gap (engines)."""
    win = int(C.RULES_WINDOW_SEC * FS)
    s = c - win // 2
    row = {"centre": int(c), "start": int(s), "kind": kind, "gap_sec": gap_sec, "built": False}
    y, kept, gap = G.build_pause(sig, beats, c, kind, gap_sec)
    if y is None:
        row["why_not"] = kept
        return row
    s0, s1 = s - int(G.HISTORY_SEC * FS), s + win + int(G.AFTER_SEC * FS)
    ys = y[s0:s1]
    lab = kept[(kept >= s0) & (kept < s1)] - s0
    p5 = BC.RG.gate_blocks(gate_ckpt, ys)
    bm, covered, errors = BC.beat_model_beats(ys, p5, np.asarray(valid[s0:s1], bool), model)
    g = (gap[0] - s0, gap[1] - s0)
    with now_p():
        rr = G.version_run(ys, lab, np.asarray(skip[s0:s1], bool), p5, bm, covered, pw, tpl,
                           [(s - s0, s - s0 + win - 1)])
    ann = kept[(kept >= s) & (kept < s + win)] - s
    verdict, why, _ = RC.judge_local("absence", y[s:s + win], ann, size, {"sig": y, "beats": kept, "start": s})
    got = {}
    for e in ENGINES:
        h = G.on_gap(rr["eng"][e], g)
        got[e] = {"kind": h["kind"], "t": None if h["t"] is None else h["t"] + s0 / FS}
    row.update(built=True, gap=[int(gap[0]), int(gap[1])], gap_len_sec=(gap[1] - gap[0]) / FS, errors=errors,
               local={"verdict": verdict, "why": why}, labels=G.on_gap(rr["ref"], g)["kind"], engines=got,
               versions={BASE: {"kind": got[CHECK]["kind"]}})
    lf = PL.pause_left(name, row, sig, beats)
    if not lf["built_again"]:
        raise RuntimeError(f"leftovers not measured: {lf['why']}")
    row.update({k: lf[k] for k in ("clean", "left_max_mv", "left_max_share", "n_taken", "noise_mv")})
    return row


def record_job(args: tuple) -> tuple:
    """One record (must_count_eval.py's job): now_p's rate alerts both ways, its labelled alerts judged and matched
    both ways, and its built pauses."""
    tag, ds, name, raw, gate_ckpt, beat_ckpt, turn, build = args
    try:
        from munji_ai.data import template_pairs as TP
        from munji_ai.eval import eval_rules_holter as H

        sig, beats, skip = BC.W.load(name, raw, ds)
        beats = np.sort(np.asarray(beats, np.int64))
        valid = ~H.missing_mask(ds, name, raw, len(sig))
        tpl, wide, pw = CF.learnt(sig, TP.TEMPLATE_SEARCH_SEC)
        size = TP.patient_qrs_mv(wide, FS)
        p5 = BC.RG.gate_blocks(gate_ckpt, sig)
        model = BC.segmenter(beat_ckpt)
        bm, covered, errors = BC.beat_model_beats(sig, p5, valid, model)
        with now_p():
            rr = G.version_run(sig, beats, skip, p5, bm, covered, pw, tpl)
        ref = rr["ref"]
        labelled = labelled_of(sig, beats, ref, size)
        out = {"hours": rr["used"] * C.RULES_STRIDE_SEC / 3600.0, "size_mv": size, "template": tpl is not None,
               "errors": errors, "labelled": labelled, "hr_ok": rr["hr_ok"], "hr_n": rr["hr_n"], "pauses": []}
        for e in ENGINES:
            out[e] = G.matches_local(labelled, rr["eng"][e], ref)
        if build:
            for k, (c, rr_sec) in enumerate(pause_windows(beats, skip, len(sig))):
                kind, gap_sec = G.CASES[(k + turn) % len(G.CASES)]
                try:
                    row = pause_case(name, sig, beats, skip, valid, c, kind, gap_sec, size, pw, tpl, gate_ckpt, model)
                except Exception as err:                     # one pause: named, counted by bar A
                    row = {"centre": int(c), "kind": kind, "gap_sec": gap_sec, "built": False,
                           "why_not": f"error: {type(err).__name__}: {err}"}
                row["rr_sec"] = rr_sec
                out["pauses"].append(row)
        return tag, name, out, ""
    except Exception as e:                                       # report, do not stop the run
        return tag, name, None, f"{type(e).__name__}: {e}"


def cinc_job(args: tuple) -> tuple:
    """template_guard_eval.cinc_job on now_p alone: which alarm kinds each way raised in the lookback."""
    with now_p():
        tag, name, out, note = TG.cinc_job(args)
    if out is not None:
        out = {"size_mv": out["size_mv"], "template": out["template"], **out[BASE]}
    return tag, name, out, note


def synthetic(model) -> dict:
    """beat_check_eval.synthetic, the app's switches as now_p."""
    with now_p():
        return BC.synthetic(model)


# ------------------------------------------------------------------ the jobs, kept as they end
def code_files() -> list:
    """must_count_eval.code_files from this file: every file of munji_ai, and every experiment imported at any depth."""
    import ast

    root = Path(__file__).resolve().parents[1]
    exp = root / "experiments"
    todo, seen = [Path(__file__).resolve()], set()
    while todo:
        f = todo.pop()
        if f in seen:
            continue
        seen.add(f)
        for node in ast.walk(ast.parse(f.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                names = [n.name for n in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
                names = [node.module]
            else:
                continue
            for n in names:
                g = exp / (n.split(".")[0] + ".py")
                if g.exists():
                    todo.append(g.resolve())
    return sorted(set((root / "munji_ai").rglob("*.py")) | seen)


def signature(gate_ckpt: Path, beat_ckpt: Path) -> dict:
    return {"what": "now_p, with and without the beat model check", "pauses_per_record": GSE.PAUSES_PER_RECORD,
            "code": MC.digest(code_files()), "gate_ckpt": MC.digest([gate_ckpt]), "beat_ckpt": MC.digest([beat_ckpt])}


def run_jobs(fn_name: str, jobs: list, workers: int, per: dict, notes: list, t0: float, folder=None) -> None:
    """must_count_eval.run_jobs with this file's jobs: each result into per, and kept in folder as it ends; a job
    that gave no result into notes as (key, note)."""
    import beat_check_v3_eval as M                          # by module name, so spawned workers find it

    fn = getattr(M, fn_name)
    todo = [j for j in jobs if MC.key_of(fn_name, j) not in per]
    if len(todo) < len(jobs):
        print(f"  {len(jobs) - len(todo)} of these {len(jobs)} kept from before: not run again", flush=True)
    if not todo:
        return
    if workers <= 1:
        results = ((j, fn(j)) for j in todo)
    else:
        import multiprocessing
        from concurrent.futures import ProcessPoolExecutor, as_completed

        ex = ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"))
        futs = {ex.submit(fn, j): j for j in todo}
        results = ((futs[f], f.result()) for f in as_completed(futs))
    for i, (job, (tag, name, r, note)) in enumerate(results):
        if r is None:
            notes.append((f"{tag}/{name}", note))
        else:
            per[f"{tag}/{name}"] = r
            if folder is not None:
                MC.keep(folder, f"{tag}/{name}", job, r)
        print(f"  {i + 1}/{len(todo)}  {tag}/{name}  {time.time() - t0:.0f} s" + (f"  ({note})" if note else ""),
              flush=True)
    if workers > 1:
        ex.shutdown()


# ------------------------------------------------------------------ the bars
def records_of(per: dict, tag: str) -> dict:
    return {k: r for k, r in per.items() if k.startswith(tag + "/")}


def per_24h(recs: dict, e: str) -> tuple:
    """(false alerts per 24 h, by family per 24 h) one way over these records."""
    hours = sum(r["hours"] for r in recs.values())
    fam = Counter()
    for r in recs.values():
        fam.update(r[e]["false"])
    k = 24.0 / hours if hours else float("nan")
    return sum(fam.values()) * k, {f: round(n * k, 2) for f, n in sorted(fam.items())}


def lost_labelled(recs: dict) -> tuple:
    """(REAL labelled alerts caught without the check and missed with it, the same for the UNSURE ones,
    {family: [REAL, caught without, caught with]})."""
    real, unsure, counts = [], [], {f: [0, 0, 0] for f in FAMILIES}
    for k, r in recs.items():
        for a, o, c in zip(r["labelled"], r[OURS]["hits"], r[CHECK]["hits"]):
            if a["real_new"] and a["family"] in counts:
                counts[a["family"]][0] += 1
                counts[a["family"]][1] += bool(o)
                counts[a["family"]][2] += bool(c)
            if o and not c:
                where = f"{k} {a['family']} at {a['t']:.1f} s"
                if a["real_new"]:
                    real.append(where)
                elif a.get("unsure"):
                    unsure.append(where)
    return real, unsure, counts


def pause_rows(recs: dict, clean: bool | None = True) -> list:
    return [dict(p, record=k) for k, r in recs.items() for p in r.get("pauses", [])
            if p.get("built") and (clean is None or bool(p.get("clean")) == clean)]


def weaker_pauses(rows: list) -> list:
    """Built pauses the app alerts on without the check where its alert with the check is weaker or none."""
    return [p for p in rows if p["engines"][OURS]["kind"] is not None
            and RANK[p["engines"][CHECK]["kind"]] < RANK[p["engines"][OURS]["kind"]]]


def errors_of(per: dict, syn: dict, notes: list) -> list:
    """Bar A's errors, named."""
    out = [f"{k}: the beat model, {len(r['errors'])}" for k, r in per.items() if r.get("errors")]
    out += [f"{k}: built pause at {p['centre'] / FS:.0f} s: {p['why_not']}" for k, r in per.items()
            for p in r.get("pauses", []) if str(p.get("why_not", "")).startswith("error")]
    out += [f"{k}: built pause at {p['centre'] / FS:.0f} s: the beat model, {len(p['errors'])}" for k, r in per.items()
            for p in r.get("pauses", []) if p.get("errors")]
    out += [f"synthetic {n}: {r['errors']}" for n, r in syn.items() if r.get("errors")]
    out += [f"{k}: {note}" for k, note in notes if not (k.startswith("cinc/") and note in CINC_SKIPS)]
    return out


def judge(per: dict, syn: dict, notes: list, judged: bool) -> tuple:
    """(lines, passed or None when not judged, bars)."""
    lines, bars = [], {}
    errs = errors_of(per, syn, notes)
    bars["A"] = not errs
    lines.append("A. no error: " + ("ok" if not errs else f"{len(errs)}: " + "; ".join(errs[:10])))

    cinc = BC.pooled_cinc({k: r for k, r in per.items() if k.startswith("cinc/")})
    lines.append(f"B. CinC 2015, alarms experts labelled ({cinc['records']} records), raised without -> with the check")
    ok_b, have_cinc = True, False
    for kind in D.CINC_KINDS:
        kc = cinc[kind]
        if not (kc["true"] or kc["false"]):
            continue
        have_cinc = have_cinc or kc["true"] > 0
        lost = kc[CHECK]["lost_true"]
        more_false = kc[CHECK]["on_false"] > kc[OURS]["on_false"]
        ok = not lost and not more_false
        ok_b = ok_b and ok
        lines.append(f"  {kind:<12s} true {kc[OURS]['on_true']} -> {kc[CHECK]['on_true']} of {kc['true']}   false "
                     f"{kc[OURS]['on_false']} -> {kc[CHECK]['on_false']} of {kc['false']}   "
                     + ("ok" if ok else "LOST: " + ", ".join(lost) + ("; MORE FALSE" if more_false else "")))
    if not have_cinc:
        lines.append("  no CinC 2015 true alarms: not judged")
    bars["B"] = ok_b

    gone = BC.lost_synthetic(syn, CHECK)
    bars["C"] = not gone
    lines.append(f"C. synthetic: {len(syn)} cases, every right answer without the check kept with it   "
                 + ("ok" if not gone else "LOST: " + ", ".join(gone)))

    ok_d, missing = True, []
    for tag, label in SOURCES:
        recs = records_of(per, tag)
        if not recs:
            missing.append(label)
            continue
        hours = sum(r["hours"] for r in recs.values())
        real, unsure, counts = lost_labelled(recs)
        ok_d = ok_d and not real
        lines.append(f"{label}: {len(recs)} records, {hours:.0f} h")
        lines.append("  D. REAL labelled alerts matched, without -> with the check: "
                     + ", ".join(f"{f} {n[1]} -> {n[2]} of {n[0]}" for f, n in counts.items())
                     + "   " + ("ok" if not real else "REAL ALERTS LOST: " + "; ".join(real)))
        lines.append(f"     (reported) UNSURE absences caught without the check and missed with it: {len(unsure)}"
                     + (f" ({'; '.join(unsure[:5])}{' ...' if len(unsure) > 5 else ''})" if unsure else ""))
        fo, fam_o = per_24h(recs, OURS)
        fc, fam_c = per_24h(recs, CHECK)
        lines.append(f"     (reported) false alerts per 24 h {fo:.2f} -> {fc:.2f}   by family {fam_o} -> {fam_c}")
        small = {k: r for k, r in recs.items() if r["size_mv"] is not None and np.isfinite(r["size_mv"])
                 and r["size_mv"] < C.SMALL_QRS_MV}
        if small:
            so, sc = per_24h(small, OURS)[0], per_24h(small, CHECK)[0]
            lines.append(f"     (reported) patch-on QRS under {C.SMALL_QRS_MV} mV: {len(small)} records, false alerts "
                         f"per 24 h {so:.2f} -> {sc:.2f}")
        hr_n = sum(r["hr_n"] for r in recs.values())
        if hr_n:
            lines.append(f"     (reported) heart rate within EC13: {sum(r['hr_ok'] for r in recs.values()) / hr_n:.4f}")
        built = pause_rows(recs, None)
        clean = [p for p in built if p.get("clean")]
        dirty = [p for p in built if not p.get("clean")]
        lines.append(f"     (reported) built pauses: {len(built)} built, {len(clean)} clean; weaker with the check: "
                     f"clean {len(weaker_pauses(clean))}, not clean {len(weaker_pauses(dirty))}")
    bars["D"] = ok_d

    rows = pause_rows(records_of(per, JUDGED_TAG), True)
    n_pause = sum(p["engines"][OURS]["kind"] == "pause" for p in rows)
    alerted = sum(p["engines"][OURS]["kind"] is not None for p in rows)
    weak = weaker_pauses(rows)
    enough = n_pause >= GSE.MIN_PAUSE_ALERTED
    bars["I"] = (not weak) if enough else None
    lines.append(f"I. built true pauses, clean, of the new patients: {len(rows)}; the app alerts on {alerted} without "
                 f"the check ({n_pause} pause alerts, {GSE.MIN_PAUSE_ALERTED} needed to judge); with the check weaker "
                 f"or none on {len(weak)}   "
                 + ("ok" if enough and not weak else "not judged: too few" if not enough else "WEAKER: "
                    + "; ".join(f"{p['record']} at {p['centre'] / FS:.0f} s ({p['engines'][OURS]['kind']} -> "
                                f"{p['engines'][CHECK]['kind']})" for p in weak[:10])))
    judged = judged and have_cinc and not missing and enough
    if not judged:
        why = ([f"missing {', '.join(missing)}"] if missing else []) + ([] if have_cinc else ["no CinC true alarms"]) \
            + ([] if enough else ["too few built pauses for I"])
        lines.append("-> not judged (a part, or a quick look" + (f"; {'; '.join(why)}" if why else "") + ")")
        return lines, None, bars
    passed = all(bars[b] for b in ("A", "B", "C", "D", "I"))
    lines.append("-> PASS: the check's safety bars hold on the beat model the app ships" if passed
                 else "-> FAIL: " + ", ".join(b for b in ("A", "B", "C", "D", "I") if not bars[b])
                 + " (listed above); the team decides")
    return lines, passed, bars


# ------------------------------------------------------------------ the run
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", type=Path, default=C.RAW_DIR)
    ap.add_argument("--extra", type=Path, default=BM.EXTRA, help="where the new Icentia11k patients and LTSTDB are")
    ap.add_argument("--cache-dir", type=Path, default=None, help="where the beat caches are (default: config)")
    ap.add_argument("--gate-ckpt", type=Path, default=Path("checkpoints/quality_gate.pt"))
    ap.add_argument("--beat-ckpt", type=Path, default=BC.BEAT_CKPT)
    ap.add_argument("--exports", type=Path, default=Path("exports"))
    ap.add_argument("--cinc", type=Path, default=D.CINC_DIR, help="the folder CinC 2015's training.zip is unpacked in")
    ap.add_argument("--icentia", type=int, default=None, help=f"new Icentia11k patients (default {GSE.N_ICENTIA})")
    ap.add_argument("--edb", type=int, default=-1, help="EDB records (-1: every train and val one)")
    ap.add_argument("--fantasia", type=int, default=-1, help="Fantasia records (-1: every train and val one)")
    ap.add_argument("--ltstdb", type=int, default=-1, help="LTSTDB records (-1: every one with a lead near CM5)")
    ap.add_argument("--workers", type=int, default=max(1, min(4, (os.cpu_count() or 2) - 1)))
    ap.add_argument("--ltstdb-workers", type=int, default=None,
                    help="workers for LTSTDB's 24 h records (default: --workers, at most 3: about 2 GB each)")
    ap.add_argument("--fresh", action="store_true", help="start again: what a stopped run kept is dropped")
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args(argv)

    for key, p in (("gate", a.gate_ckpt), ("beat", a.beat_ckpt)):
        if not p.exists():
            print(f"no {key} checkpoint at {p}")
            return 1
        ok, got = exported(key, p, a.exports)
        if not ok:
            print(f"{p} is not the {key} checkpoint the app's TFLite file was made from (SHA-256 {got[:12]}; "
                  f"exports/{key} records another): refused")
            return 1
    n_ic = GSE.N_ICENTIA if a.icentia is None else a.icentia
    judged = a.icentia is None and a.edb == -1 and a.fantasia == -1 and a.ltstdb == -1
    seen, cache_files = BM.cached_patients(a.cache_dir)
    t0 = time.time()
    try:
        sel = GSE.select_new(a.extra, n_ic, a.raw, seen)
    except FileNotFoundError as e:
        print(f"no {e}: run gap_search_eval.py's --download-only first (it chose the new patients this run reuses)")
        return 1
    except BM.Transient as e:
        print(f"PhysioNet could not be reached ({e}). What was fetched is kept; run the same command again.")
        return 1
    if len(sel["accepted"]) < n_ic:
        print("not enough new patients")
        return 1
    runs, left, test = LE.plan(a.extra, LE.RECORDS, seen)
    if judged and any(w == "not on disk whole" for w in left.values()):
        print("LTSTDB is not on disk whole. Once:\n  python experiments/ltstdb_eval.py --download-only")
        return 1
    runs = runs[:a.ltstdb] if a.ltstdb >= 0 else runs
    src = {}
    for ds, lim in (("edb", a.edb), ("fantasia", a.fantasia)):
        try:
            names, _ = BM.records(ds, a.raw, seen)
        except FileNotFoundError:
            print(f"no {ds} under {a.raw}. Once:\n  python -m munji_ai.data.download {ds}")
            return 1
        src[ds] = names[:lim] if lim >= 0 else names
    cinc = D.cinc_records(a.cinc)
    if not cinc:
        print(f"no CinC 2015 records in {a.cinc}: unpack its training.zip there (gap_search_eval.py says how)")
        return 1
    if a.workers > 1:
        os.environ.setdefault("OMP_NUM_THREADS", "1")
    lw = a.ltstdb_workers or max(1, min(3, a.workers))
    print(f"  {BASE} without and with the beat model check ({a.beat_ckpt}, the export's): new Icentia11k patients "
          f"{len(sel['accepted'])}, EDB {len(src['edb'])}, Fantasia {len(src['fantasia'])}, LTSTDB {len(runs)} "
          f"(left out {len(left)}; the test split, {test} records, not read), CinC 2015 {len(cinc)}; {a.workers} "
          f"workers, LTSTDB {lw}", flush=True)

    import pickle
    import shutil

    folder = a.out / MC.KEPT_DIR
    if a.fresh and folder.exists():
        shutil.rmtree(folder)
    folder.mkdir(parents=True, exist_ok=True)
    sig, sig_file = signature(a.gate_ckpt, a.beat_ckpt), folder / SIGNATURE_FILE
    if sig_file.exists() and json.loads(sig_file.read_text()) != sig:
        print(f"what a stopped run kept in {folder} was made with other code or checkpoints, so it cannot be "
              "used with this run; to start again, the same command with --fresh")
        return 1
    sig_file.write_text(json.dumps(sig))
    cinc_jobs = [(str(p), a.gate_ckpt, a.beat_ckpt) for p in cinc]
    jobs = ([("icentia_new", "icentia11k", f"{p}_s00", a.extra, a.gate_ckpt, a.beat_ckpt, i, True)
             for i, p in enumerate(sel["accepted"])]
            + [("edb", "edb", n, a.raw, a.gate_ckpt, a.beat_ckpt, i, True) for i, n in enumerate(src["edb"])]
            + [("fantasia", "fantasia", n, a.raw, a.gate_ckpt, a.beat_ckpt, i, True)
               for i, n in enumerate(src["fantasia"])])
    lt_jobs = [("ltstdb", LE.DS, n, a.extra, a.gate_ckpt, a.beat_ckpt, i, True) for i, (n, _) in enumerate(runs)]
    order = [("cinc_job", j) for j in cinc_jobs] + [("record_job", j) for j in jobs + lt_jobs]
    have, per = MC.kept(folder), {}
    for fn_name, j in order:
        k = MC.key_of(fn_name, j)
        if k in have and have[k]["job"] == MC.job_id(j):
            per[k] = have[k]["result"]
    if per:
        print(f"  going on from where it stopped: {len(per)} of {len(order)} jobs kept in {folder} (--fresh starts "
              "again)", flush=True)
    syn_file = folder / SYNTHETIC_FILE
    if syn_file.exists():
        syn = pickle.loads(syn_file.read_bytes())
        print("  synthetic: kept from before", flush=True)
    else:
        syn = synthetic(BC.segmenter(a.beat_ckpt))
        tmp = syn_file.with_name(syn_file.name + ".part")
        tmp.write_bytes(pickle.dumps(syn))
        tmp.replace(syn_file)
        print(f"  synthetic: {len(syn)} cases, {time.time() - t0:.0f} s", flush=True)
    notes: list = []
    run_jobs("cinc_job", cinc_jobs, a.workers, per, notes, t0, folder)
    run_jobs("record_job", jobs, a.workers, per, notes, t0, folder)
    run_jobs("record_job", lt_jobs, lw, per, notes, t0, folder)
    per = {MC.key_of(f, j): per[MC.key_of(f, j)] for f, j in order if MC.key_of(f, j) in per}
    lines, passed, bars = judge(per, syn, notes, judged)
    print("\nTHE BEAT MODEL CHECK WITH THE BEAT MODEL THE APP SHIPS (v3): DOES IT WITHHOLD A REAL ALERT?\n"
          + "\n".join(lines))
    left_out = [f"{k} ({n})" for k, n in notes if k.startswith("cinc/") and n in CINC_SKIPS]
    if left_out:
        print(f"  left out ({len(left_out)}): " + "; ".join(left_out[:8]) + (" ..." if len(left_out) > 8 else ""))
    a.out.mkdir(parents=True, exist_ok=True)
    path = a.out / OUT_FILE
    result = {"lines": lines, "passed": passed, "bars": bars, "judged": passed is not None,
              "beat_ckpt": str(a.beat_ckpt), "beat_ckpt_sha256": exported("beat", a.beat_ckpt, a.exports)[1],
              "beat_caches_here": cache_files, "icentia_new": sel["accepted"], "edb": src["edb"],
              "fantasia": src["fantasia"], "ltstdb": [n for n, _ in runs], "ltstdb_left_out": left,
              "synthetic": syn, "records": per, "notes": [list(n) for n in notes]}
    path.write_text(json.dumps(result, indent=1, default=float))
    print(f"\n{time.time() - t0:.0f} s; results in {path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
