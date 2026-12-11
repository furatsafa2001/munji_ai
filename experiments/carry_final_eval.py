"""The memory that goes on (carry_a, carry_g) against the app today (now_p), the last time: fewer false alerts with no
real pause lost, judged on the true pauses built clean, on patients nobody has looked at.

    caffeinate -i python experiments/carry_final_eval.py --download-only      # fetch the new patients
    caffeinate -i python experiments/carry_final_eval.py                      # the run, judged
    python experiments/carry_final_eval.py --icentia 5 --edb 2 --fantasia 2   # a quick look, not judged

Why. carry_recheck_eval.py (7 Dec 2026) failed: on 300 new Icentia11k patients carry_a cut false alerts per 24 h from
89.09 to 70.97 (95% interval of the cut 9.09 to 27.67) and carry_g to 74.69 (8.32 to 21.34); every other bar held but
I for both (the same 5 built pauses now_p alerted on, missed or weaker) and D for carry_a (a REAL brady in p02165_s00,
patch-on QRS 0.42 mV). pause_miss_why.py and pause_leftovers.py (8 Dec) found that the build leaves part of the beats
it takes out: the largest leftover of a built pause a median 0.23 mV, 22% of its beat, and only 356 of the 1,304
built clean (every leftover under 0.15 mV). now_p alerted on 338 of the clean ones (95%) and on 549 of the 948 others
(58%); neither fix missed a clean pause now_p alerted on, or sent less on one: bar I's 5 were all not clean. A built
pause with leftovers a detector can count is no true pause, so bar I is judged here on the clean built pauses only,
and on the new patients' only (EDB's and Fantasia's records are the same in every run, and their built pauses were
looked into on 8 Dec). Nothing else changes. This is the last run on the memory that goes on: what it gives is the
answer.

The versions, the data and bars A to H as carry_recheck_eval.py's docstring gives them, with:
    Icentia11k, new patients: the next N_ICENTIA in carry_fix_eval.pool()'s order after every patient the eight
        earlier runs took or skipped (AFTER: carry_recheck_eval.py's seven and carry_recheck_eval.py itself), kept in
        SELECTION_FILE. Without the eight selection files there is no knowing which patients are new: refused.
    Built true pauses: up to PAUSES_PER_RECORD (6; 4 before) in each record of the three sources, built as
        carry_recheck_eval.pause_case builds them, and each measured as pause_leftovers.pause_left measures it:
        clean when the size left at the R of every beat taken out (rate_engine.qrs_amplitudes_mv: peak to valley
        within config.QRS_AMP_HALF_MS) is under CLEAN_MV, config.QRS_MIN_AMP_MV (0.15 mV), the app's beat floor from
        EC13. A block's P waves, left going on by design, lie before what is measured (the build takes out from
        real_check_eval.PRE_BLOCK before the R).

Pass (fixed before running), each of carry_a and carry_g against now_p, judged on its own, with the beat model check:
    A to H as carry_recheck_eval.py's (bar A counting each built pause's stretch and its leftovers' measure), and
    I. built true pauses, clean, of the new Icentia11k patients: on every one now_p sends an absence alert on, it
       sends one too, as strong (an asystole where now_p's is an asystole). Judged only when now_p alerts on
       MIN_ALERTED of them or more.
    Of the versions that pass, the one with the fewest false alerts per 24 h on the new Icentia11k patients goes on in
    the app once agreed (ties: carry_a, the fewer changes). None: everything stays as it is, and the memory that goes
    on is recorded as tried and not taken. No run after this one.
Reported, not judged: as carry_recheck_eval.py; the built pauses clean and not, by source and patch-on QRS, now_p's
alerts on each; each fix's misses on the pauses not clean and on EDB's and Fantasia's clean ones; its alerts on the
clean pauses now_p sends none on, and how much later than now_p's its first alert on a clean one comes. Drawn: as
carry_recheck_eval.py, the built pauses a fix misses (clean ones first, the others last), each title saying clean or
not.

Fetches into data/beat_check_extra (--extra); writes checkpoints/carry_final/carry_final_eval.json and the pictures in
checkpoints/carry_final/pictures (--out).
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

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import beat_check_eval as BC  # noqa: E402
import beat_check_more as BM  # noqa: E402
import carry_recheck_eval as G  # noqa: E402
import detector_compare as D  # noqa: E402
import p_wave_eval as PE  # noqa: E402
import pause_leftovers as PL  # noqa: E402
import template_guard_eval as TG  # noqa: E402

from munji_ai import config as C  # noqa: E402

FS = C.TARGET_FS
CHECK = BC.CHECK
BASE, STEPS = G.BASE, G.STEPS
SOURCES = G.SOURCES
N_ICENTIA = 300
AFTER = G.AFTER + (G.SELECTION_FILE,)                      # the patients already used: eight runs
SELECTION_FILE = "selection_carry_final.json"
PAUSES_PER_RECORD = 6
CLEAN_MV = PL.CLEAN_MV                                     # every leftover under this: a clean built pause
MIN_ALERTED = 100                                          # bar I judged from this many clean ones now_p alerts on
JUDGED_TAG = "icentia_new"                                 # bar I: the new patients' clean built pauses
NOT_CLEAN_RANK = 3                                         # their pictures after every other
OUT = Path("checkpoints/carry_final")
OUT_FILE = "carry_final_eval.json"
PIC_DIR = "pictures"
KEEP_CASE = G.pause_case                                   # carry_recheck_eval's, wrapped by pause_case


# ------------------------------------------------------------------ the new Icentia11k patients
def select_new(extra: Path, n: int, raw: Path, seen: set, log=print, fetcher=None) -> dict:
    """template_guard_eval.select_new after the eight earlier runs, kept in this run's own SELECTION_FILE."""
    keep = TG.AFTER, TG.SELECTION_FILE
    TG.AFTER, TG.SELECTION_FILE = AFTER, SELECTION_FILE
    try:
        return TG.select_new(extra, n, raw, seen, log, fetcher)
    finally:
        TG.AFTER, TG.SELECTION_FILE = keep


# ------------------------------------------------------------------ one record
def pause_case(name: str, sig, beats, skip, valid, c: int, kind: str, gap_sec: float, size, pw, tpl, gate_ckpt,
               model) -> tuple:
    """carry_recheck_eval.pause_case, and the built pause's leftovers (pause_leftovers.pause_left): clean, the largest
    leftover, its share of its beat, how many beats were taken out, the gap's noise. Its picture, if any, says clean
    or not; a clean one's comes first, the others' last. A measure that did not run raises (counted by bar A)."""
    row, st = KEEP_CASE(name, sig, beats, skip, valid, c, kind, gap_sec, size, pw, tpl, gate_ckpt, model)
    if not row.get("built"):
        return row, st
    lf = PL.pause_left(name, row, sig, beats)
    if not lf["built_again"]:
        raise RuntimeError(f"leftovers not measured: {lf['why']}")
    row.update({k: lf[k] for k in ("clean", "left_max_mv", "left_max_share", "n_taken", "noise_mv")})
    if st is not None:
        st["title"] += (f"\n{'clean' if row['clean'] else 'NOT CLEAN'}: the largest leftover "
                        f"{PL.PM.num(row['left_max_mv'], '.2f', ' mV')}")
        st["rank"] = 0 if row["clean"] else NOT_CLEAN_RANK
    return row, st


def record_job(args: tuple) -> tuple:
    """carry_recheck_eval.record_job, PAUSES_PER_RECORD built pauses a record, each with its leftovers (pause_case);
    carry_recheck_eval as it was after."""
    keep = G.PAUSES_PER_RECORD, G.pause_case
    G.PAUSES_PER_RECORD, G.pause_case = PAUSES_PER_RECORD, pause_case
    try:
        return G.record_job(args)
    finally:
        G.PAUSES_PER_RECORD, G.pause_case = keep


def cinc_job(args: tuple) -> tuple:
    """carry_recheck_eval.cinc_job."""
    return G.cinc_job(args)


def run_jobs(fn_name: str, jobs: list, workers: int, per: dict, notes: list, t0: float) -> None:
    import carry_final_eval as M                             # by module name, so spawned workers find it

    fn = getattr(M, fn_name)
    if workers <= 1:
        results = map(fn, jobs)
    else:
        import multiprocessing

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


# ------------------------------------------------------------------ bar I, on the clean built pauses
def built_of(per: dict, tag: str) -> list:
    """The built pauses of one source: [(record, its patch-on group, row)]."""
    return [(name, r["group"], p) for name, r in sorted(PE.records_of(per, tag).items()) for p in r.get("pauses", [])
            if p["built"]]


def missed(rows: list, b: str) -> list:
    """The pauses of rows now_p alerts on and b misses or sends less on: [(record, row)]."""
    return [(n, p) for n, _, p in rows if p["versions"][BASE]["kind"] and b in G.weaker(p["versions"])]


def alerted_on(rows: list) -> int:
    return sum(bool(p["versions"][BASE]["kind"]) for _, _, p in rows)


def pause_bar(per: dict, b: str) -> tuple:
    """(lines, ok, judged) for bar I, b against now_p, on the new patients' clean built pauses; reported: its misses
    on the pauses not clean and on EDB's and Fantasia's clean ones, its alerts on the clean ones now_p sends none on,
    and how much later than now_p's its first alert on a clean one comes."""
    rows = built_of(per, JUDGED_TAG)
    clean = [r for r in rows if r[2].get("clean")]
    alerted = [(n, p) for n, _, p in clean if p["versions"][BASE]["kind"]]
    lost = missed(clean, b)
    judged = len(alerted) >= MIN_ALERTED
    ok = judged and not lost
    asys = sum(p["versions"][BASE]["kind"] == "asystole" for _, p in alerted)
    names = ", ".join(f"{n} at {p['start'] / FS:.0f} s ({p['kind']} {p['gap_len_sec']:.1f} s: "
                      f"{p['versions'][BASE]['kind']} -> {p['versions'][b]['kind'] or 'none'})" for n, p in lost[:10])
    word = (f"MISSED OR WEAKER ({len(lost)}): {names}" + (f" and {len(lost) - 10} more" if len(lost) > 10 else "")
            if lost else "ok")
    if not judged:
        word += f"; not judged (now_p alerts on fewer than {MIN_ALERTED})"
    lines = [f"I. built true pauses, clean (every leftover under {CLEAN_MV} mV), of the new patients: {len(clean)} of "
             f"the {len(rows)} built in {len({n for n, _, _ in rows})} records; now_p alerts on {len(alerted)} ({asys} "
             f"as asystole); {b} on every one, as strong   {word}"]
    dirty = [r for tag, _ in SOURCES for r in built_of(per, tag) if not r[2].get("clean")]
    others = [r for tag, _ in SOURCES if tag != JUDGED_TAG for r in built_of(per, tag) if r[2].get("clean")]
    gained = [p for _, _, p in clean if not p["versions"][BASE]["kind"] and p["versions"][b]["kind"]]
    late = [p["versions"][b]["t"] - p["versions"][BASE]["t"] for _, p in alerted if p["versions"][b]["t"] is not None]
    later = [d for d in late if d > 0]
    lines.append(f"   (reported) {b} misses or sends less than now_p on {len(missed(dirty, b))} of the "
                 f"{alerted_on(dirty)} pauses not clean now_p alerts on, and on {len(missed(others, b))} of the "
                 f"{alerted_on(others)} clean ones of EDB and Fantasia; it alerts on {len(gained)} clean pauses of the "
                 f"new patients now_p does not; its first alert on a clean one now_p alerts on: later in {len(later)}"
                 + (f" (by up to {max(later):.1f} s)" if later else "") + f", earlier in {sum(d < 0 for d in late)}, "
                 f"at the same time in {sum(d == 0 for d in late)}")
    return lines, ok, judged


def clean_tally(per: dict) -> dict:
    """The built pauses, clean and not: by source (how many, now_p's alerts on them), by patch-on group (how many);
    the largest leftover's median over all."""
    out, every = {}, []
    for tag, _ in SOURCES:
        rows = built_of(per, tag)
        every += rows
        out[tag] = {k: {"built": len(v), "alerted": alerted_on(v)}
                    for k, v in (("clean", [r for r in rows if r[2].get("clean")]),
                                 ("not clean", [r for r in rows if not r[2].get("clean")]))}
    out["by_group"] = {g: {"clean": sum(gg == g and bool(p.get("clean")) for _, gg, p in every),
                           "not clean": sum(gg == g and not p.get("clean") for _, gg, p in every)}
                       for g in G.RCE.GROUPS}
    out["left_max_median_mv"] = PL.PM.med([p["left_max_mv"] for _, _, p in every if p.get("left_max_mv") is not None])
    return out


def clean_lines(per: dict) -> list:
    t = clean_tally(per)
    lines = [f"(reported) built pauses clean (every leftover under {CLEAN_MV} mV) and not, now_p alerting on each; "
             f"the largest leftover, median {PL.PM.num(t['left_max_median_mv'], '.2f', ' mV')}"]
    for tag, label in SOURCES:
        c, d = t[tag]["clean"], t[tag]["not clean"]
        lines.append(f"  {label}: clean {c['built']} (now_p alerts on {c['alerted']}), not clean {d['built']} "
                     f"(on {d['alerted']})")
    lines.append(f"  by patch-on QRS (under {G.SMALL_QRS_MV} mV, at it or more, no template): "
                 + "; ".join(f"{g}: clean {v['clean']}, not clean {v['not clean']}" for g, v in t["by_group"].items()))
    return lines


# ------------------------------------------------------------------ the verdict
def verdict(per: dict, syn: dict, judged: bool) -> tuple:
    """(lines, passed, chosen): carry_recheck_eval.verdict with bar I on the new patients' clean built pauses
    (pause_bar); passed {version: True, False, or None when not judged}; chosen, the version that goes on (of those
    that pass, the fewest false alerts per 24 h on the new patients; ties, the first in STEPS), or None."""
    lines = G.reported(per, syn) + clean_lines(per)
    errors = G.errors_of(per, syn)
    passed = {}
    for v, title, _ in STEPS:
        sl, checks, missing, have_cinc = G.step(per, syn, v)
        il, iok, ijudged = pause_bar(per, v)
        checks += [iok, errors == 0]
        lines.append(f"{title}: {BASE} -> {v}")
        lines += ["  " + ln for ln in sl + il]
        lines.append(f"  A. errors (beat model, records, built pauses' stretches and leftovers): {errors}")
        if not judged or missing or not have_cinc or not ijudged:
            why = ("a quick look" if not judged else "missing: " + ", ".join(missing) if missing
                   else "no CinC true alarms" if not have_cinc
                   else f"now_p alerts on fewer than {MIN_ALERTED} clean built pauses of the new patients")
            lines.append(f"  -> not judged ({why})")
            passed[v] = None
        else:
            passed[v] = bool(all(checks))
            lines.append("  -> " + ("PASS" if passed[v] else "FAIL"))
    ok = [v for v in passed if passed[v]]
    chosen = None
    if ok:
        ic = G.pooled(per, JUDGED_TAG)
        chosen = min(ok, key=lambda v: ic[v][CHECK]["false_24h"])
        what = dict((v, w) for v, _, w in STEPS)[chosen]
        lines.append(f"-> {chosen} goes on once agreed: {what} (of those that pass, the fewest false alerts on the "
                     "new patients)")
    elif all(p is False for p in passed.values()):
        lines.append("-> none passes: everything stays as it is; the memory that goes on is recorded as tried and not "
                     "taken")
    else:
        lines.append("-> not judged")
    return lines, passed, chosen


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
        print(f"no {e}: the selections of the eight earlier runs say which patients are not new. Run their "
              "--download-only first (beat_check_more, memory_trust_eval, memory_carry_eval, p_wave_eval, "
              "carry_fix_eval, template_guard_eval, real_check_eval, carry_recheck_eval).")
        return 1
    except BM.Transient as e:
        print(f"PhysioNet could not be reached ({e}). What was fetched is kept; run the same command again.")
        return 1
    size = sum(f.stat().st_size for p in sel["accepted"]
               for f in (a.extra / "icentia11k" / BM.rel(p)).parent.glob(f"{p}_s00.*"))
    print(f"  new Icentia11k patients: {len(sel['accepted'])} of {n_ic} ({size / 1e6:.0f} MB in {a.extra}), after "
          f"the {sel['left_out']} the eight earlier runs took or skipped; by split {sel['split']}; skipped "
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

    syn = TG.synthetic(BC.segmenter(a.beat_ckpt))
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
    lines, passed, chosen = verdict(per, syn, judged)
    print("\nTHE MEMORY THAT GOES ON, THE LAST TIME: REAL PAUSES BY THE LOCAL CHECK, AND TRUE PAUSES BUILT CLEAN INTO "
          "THE PATIENTS' OWN RECORDINGS\n" + "\n".join(lines))
    if notes:
        print("  records not run: " + "; ".join(notes))
    a.out.mkdir(parents=True, exist_ok=True)
    path = a.out / OUT_FILE
    keep = {k: {kk: vv for kk, vv in r.items() if kk != "strips"} for k, r in per.items()}
    result = {"lines": lines, "passed": passed, "chosen": chosen, "judged": judged, "beat_ckpt": str(a.beat_ckpt),
              "beat_caches_here": cache_files, "icentia_new": sel["accepted"], "icentia_split": sel["split"],
              "icentia_skipped": sel["skipped"], "edb": src["edb"], "fantasia": src["fantasia"], "seen": seen_recs,
              "pooled": {tag: G.pooled(per, tag) for tag, _ in SOURCES}, "pauses": G.pause_tally(per),
              "clean": clean_tally(per),
              "guard": {tag: TG.guard_stats(per, tag) for tag, _ in SOURCES + (("cinc", ""),)},
              "cinc": TG.pooled_cinc(per), "synthetic": syn, "records": keep, "notes": notes, "pictures": []}
    path.write_text(json.dumps(result, indent=1, default=float))           # kept even if the drawing fails
    result["pictures"] = G.draw(G.ordered_strips(per), a.out / PIC_DIR)
    path.write_text(json.dumps(result, indent=1, default=float))
    print(f"\n{time.time() - t0:.0f} s; results in {path}; pictures: {', '.join(result['pictures']) or 'none'}",
          flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
