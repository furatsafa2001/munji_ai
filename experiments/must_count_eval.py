"""EC13's must-count size in the detector's size rule (qrs_detect.MUST_COUNT) against the app today (now_p): a true
pause that starts with a small beat alerted on, and no real alert lost, no false alert added.

    caffeinate -i python experiments/must_count_eval.py                                     # the run, judged
    python experiments/must_count_eval.py --icentia 5 --edb 2 --fantasia 2 --ltstdb 2      # a quick look, not judged

Each record's result is kept as it ends (--out/kept), with the job it came from: a run stopped for any reason goes on
from where it stopped when the same command is run again. What was kept with other code or checkpoints is refused
(signature: munji_ai, the experiments this one imports, the two checkpoints' bytes); --fresh starts again.

Why
---
The one true labelled pause the app missed on LTSTDB (ltstdb_eval.py, 13 Dec 2026), in s30771 (lead A-S, patch-on QRS
2.54 mV), 3.5 s from 49,390.0 s, began with a labelled beat of 0.73 mV. The detector's size rule turned it down (a
recovered beat under half the 2.67 mV remembered) in 15 of the 16 windows holding it (ltstdb_beat_why.py), so the gap
it measured began at the beat before and held that beat, 0.99 mV peak to peak: not quiet, no alert
(ltstdb_miss_why.py). ANSI/AAMI EC13:2002 (4.2.6.1) asks a rate meter to count QRS complexes of 0.5 to 5 mV and not to
respond to 0.15 mV or less; it asks nothing of P waves. The size rule is ours, there to keep P waves out of a real
pause, and a peaked P wave of 0.25 mV or more is already the sign of right atrial enlargement. qrs_detect.MUST_COUNT
(off): a recovered beat of config.QRS_MUST_COUNT_MV (0.5 mV) or more is never turned down by the size rule; under it,
nothing changes.
Before: the patient's size from patch-on (ref_amp_mv) with the same 0.5 mV line (sized_ok) failed its bars on
30 Nov 2026 (docs/patient_qrs_size.md, runs 1 and 2: caught labelled alerts lost in 2 patients), before the labelled
alerts were judged REAL or not; that change also started the size memory from the patch-on size. This one leaves the
memory as it is and judges by REAL labelled alerts (real_check.judge_local), as every run since 7 Dec 2026.

The versions, both as gap_search_eval.py runs now_p (the gate as deployed, leads on, the beat model check, the P-wave
check, each record's P wave and QRS template learnt once at patch-on):
    now_p: the app today;
    must_p: now_p with qrs_detect.MUST_COUNT on.

The data (fixed before running), no test split:
    Icentia11k, new patients: gap_search_eval.py's 300 (its selection file, on disk; Part C ran the same), never run
        with MUST_COUNT. The idea came from LTSTDB, not from them.
    EDB and Fantasia: every train and val record (beat_check_more.records).
    LTSTDB: every train and val record with a lead near CM5 (ltstdb_eval.plan; fetched by ltstdb_eval.py), on that lead.
        s30771's pause is where the idea came from: reported, not judged (WATCH).
    CinC 2015: the training alarms experts labelled.
    Synthetic: template_guard_eval.synthetic and gap_search_eval's J and K streams, as there; and two of this file's,
    streamed as gap_search_eval streams J and K (carry_fix_eval.streamed, the template and P wave learnt from the
    stream's start, no beat model check):
      L, the need: SINUS_SEC at L_BPM (85, s30771's rate), then one beat of SMALL_MV (0.55, 0.7, 0.9 mV) on time, a true
        pause of 3.5 or 7 s (no beat, no P wave), then AFTER_PAUSE_SEC at L_BPM; the patient's QRS 2.0, 2.5, 3.0 mV;
        all of it moved by L_PHASE_SEC (0 to 2 s by 0.5) so the rate windows fall at five places on it: a window that
        starts between the beat before and the small one learns the small one first, and s30771 had none: 90 streams
        (gap_search_eval.beats_mv's beat);
      M, the guard: the same patients and pauses with no small beat, and inside the pause the P waves the ventricles do
        not follow (an AV block), at the sinus rate, 0.20, 0.25 and 0.30 mV (normal to enlarged atria); or, instead, a
        tall T wave (M_TALL_T, 0.6 of the QRS) on every beat; 2 seeds: 48 streams.
    Built true pauses: PAUSES_PER_RECORD (8) in every record of Icentia11k, EDB, Fantasia and LTSTDB, built and measured
        as gap_search_eval.py builds and measures them.

Real labelled alerts and their matching: as carry_recheck_eval.py (an absence REAL by real_check.judge_local, matched
only on the same gap; the UNSURE ones apart).

Pass (fixed before running), must_p against now_p, with the beat model check:
    A. no error: the beat model, every record, every built pause's stretch, every stream;
    B. CinC 2015, each alarm type: true alarms raised not fewer, false not more;
    C. synthetic: every right answer kept;
    D. no REAL labelled alert lost: Icentia11k new patients, EDB, Fantasia, LTSTDB;
    E. heart rate within EC13 not lower by more than 0.5 percentage points, each of those four;
    F. false alerts per 24 h not higher by more than 0.1, each of those four (no harm: the change is for safety, a cut
       is reported, not asked for);
    H. each heart block of p_wave_eval.p_streams(): the ventricles' rate read and a bradycardia alert sent;
    I. built true pauses, clean, of the new patients: every one now_p sends an absence alert on, must_p too, as strong
       (gap_search_eval's bar I, judged with MIN_PAUSE_ALERTED or more);
    J. a true sinus bradycardia of 30 to 39 bpm keeps every alert (gap_search_eval's J);
    K. a true pause with noise just under 0.5 mV inside keeps its alert (gap_search_eval's K);
    L. the need: in every L stream, must_p sends an absence alert after the sinus stretch;
    M. the guard: in every M stream, every kind of alert now_p sends, must_p sends too, no later; now_p alerting in one
       at least.
    Judged only on every record of the four sources (no --icentia, --edb, --fantasia or --ltstdb) and with CinC true
    alarms. must_p passes: MUST_COUNT can go on once the team agrees. Fails: it stays off.
Reported, not judged: s30771's true pause in each version (WATCH); the cut in false alerts on the new patients with its
95% interval; false alerts by family and at a patch-on QRS under 0.5 mV; L by beat size; the UNSURE absences; the
built pauses by source.

Measured while this file was built (13 Dec 2026): L and M hold no model, so they come out the same on any machine:
L, now_p alerts in 66 of the 90 streams (it misses where no window starts between the beat before and the small one),
must_p in all 90; M, must_p loses nothing in the 48. tests/test_must_count.py: P waves of 0.20 to 0.30 mV after the
patient's beats still read asystole, and steady rhythms give the same beats.
Expected answer for the rest (written 13 Dec 2026, before any run; ours): A to K pass; false alerts a little lower,
mostly at a patch-on QRS of 1 mV or more (a cut under 1 per 24 h on the new patients); s30771's pause caught by
must_p, or still lost to the beat model check, which counted two waves inside it (0.16 and 0.39 mV).

About 7 hours on four workers (LTSTDB's 24 h records on three, about 2 GB each).

Reads the records gap_search_eval.py and ltstdb_eval.py fetched; writes checkpoints/must_count/must_count_eval.json and
the pictures of anything lost in checkpoints/must_count/pictures (--out).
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
import carry_recheck_eval as G  # noqa: E402
import detector_compare as D  # noqa: E402
import gap_search_eval as GSE  # noqa: E402
import ltstdb_eval as LE  # noqa: E402  (registers LTSTDB in this process and in each worker)
import p_wave_eval as PE  # noqa: E402
import patient_size_eval as PS  # noqa: E402
import template_guard_eval as TG  # noqa: E402

from munji_ai import config as C  # noqa: E402
from munji_ai.rules import gap_search as GS  # noqa: E402
from munji_ai.rules import qrs_detect as Q  # noqa: E402

FS = C.TARGET_FS
BASE, MUST = GSE.BASE, "must_p"
GAP_NAME = GSE.GAP                                         # gap_p: how gap_search_eval's lines name its candidate
RUN = (BASE, MUST)
WHAT = "qrs_detect.MUST_COUNT on: a recovered beat of EC13's must-count size (0.5 mV) or more is counted"
STEPS = ((MUST, "EC13's must-count size in the size rule", WHAT),)
MUST_DEFAULT = Q.MUST_COUNT                                # as imported (off), put back after every job
CHECK = BC.CHECK
SOURCES = GSE.SOURCES + (("ltstdb", "LTSTDB, a lead near CM5"),)
JUDGED_TAG = GSE.JUDGED_TAG                                # icentia_new
WATCH = ("s30771", 49390.0)                                # LTSTDB's missed true pause (ltstdb_miss_why.py)
ABSENCE = ("pause", "asystole")
SINUS_SEC = GSE.SINUS_SEC
AFTER_PAUSE_SEC = GSE.AFTER_PAUSE_SEC
L_BPM = 85.0                                               # s30771's rate before its pause
L_QRS_MV = (2.0, 2.5, 3.0)                                 # a patient whose beats are big (s30771: 2.54 mV)
SMALL_MV = (0.55, 0.7, 0.9)                                # the beat before the pause: EC13's range, under half of them
L_GAP_SEC = (3.5, 7.0)                                     # a pause and an asystole due
L_PHASE_SEC = (0.0, 0.5, 1.0, 1.5, 2.0)                    # where the rate windows (every 2.5 s) fall on the beats
M_P_MV = (0.20, 0.25, 0.30)                                # P waves inside the pause: normal to enlarged atria
M_TALL_T = 0.6                                             # a tall T wave, of the QRS
M_SEEDS = (1, 2)
OUT = Path("checkpoints/must_count")
OUT_FILE = "must_count_eval.json"
PIC_DIR = "pictures"
KEPT_DIR = "kept"                                          # under --out: each job as it ends, so a stopped run goes on
SIGNATURE_FILE = "signature.json"                          # ... with the settings they were made with
SYNTHETIC_FILE = "synthetic.pkl"
EXPECTED = ("measured while built: L, now_p 66 of 90, must_p 90; M, nothing lost. Expected (before the run): A to K "
            "pass; false alerts a little lower; s30771's pause caught by must_p, or still lost to the beat model check")
_PATCHED = {}


# ------------------------------------------------------------------ the two versions
def set_version(v: str) -> None:
    """now_p as gap_search_eval sets it (template_guard_eval's now_p, GAP_SEARCH off); must_p, MUST_COUNT on too."""
    if v not in RUN:
        raise ValueError(v)
    GSE._TG_SET(BASE)
    GS.GAP_SEARCH = False
    Q.MUST_COUNT = v == MUST


def restore() -> None:
    """The app's switches back as they were imported, MUST_COUNT and GAP_SEARCH among them."""
    GSE._TG_RESTORE()
    GS.GAP_SEARCH = GSE.GAP_DEFAULT
    Q.MUST_COUNT = MUST_DEFAULT


def reports(x, bm, whole: bool, carry, step: int, pw, tpl) -> tuple:
    """carry_fix_eval.reports as imported (gap_search_eval's tally left out: no search runs here)."""
    return GSE._CF_REPORTS(x, bm, whole, carry, step, pw, tpl)


@contextmanager
def versions():
    """gap_search_eval.versions over RUN, with this file's set_version, restore and reports, must_p in gap_p's place,
    and LTSTDB among carry_recheck_eval's sources; all put back after, the switches too."""
    if _PATCHED:                                           # already in: one level only
        yield
        return
    _PATCHED.update({"RUN": GSE.RUN, "STEPS": GSE.STEPS, "GAP": GSE.GAP, "set_version": GSE.set_version,
                     "restore": GSE.restore, "reports": GSE.reports, "G.SOURCES": G.SOURCES})
    try:
        GSE.RUN, GSE.STEPS, GSE.GAP = RUN, STEPS, MUST
        GSE.set_version, GSE.restore, GSE.reports = set_version, restore, reports
        G.SOURCES = SOURCES
        with GSE.versions():
            yield
    finally:
        restore()
        GSE.RUN, GSE.STEPS, GSE.GAP = _PATCHED["RUN"], _PATCHED["STEPS"], _PATCHED["GAP"]
        GSE.set_version, GSE.restore, GSE.reports = (_PATCHED["set_version"], _PATCHED["restore"],
                                                     _PATCHED["reports"])
        G.SOURCES = _PATCHED["G.SOURCES"]
        _PATCHED.clear()


# ------------------------------------------------------------------ the jobs
def record_job(args: tuple) -> tuple:
    """gap_search_eval.record_job over now_p and must_p (eight built pauses a record)."""
    with versions():
        tag, name, out, note = GSE.record_job(args)
    if out is not None:
        out.pop("gap_search", None)
    return tag, name, out, note


def cinc_job(args: tuple) -> tuple:
    with versions():
        tag, name, out, note = GSE.cinc_job(args)
    if out is not None:
        out.pop("gap_search", None)
    return tag, name, out, note


def key_of(fn_name: str, job: tuple) -> str:
    """The key a job's result is kept under: tag/record, cinc/alarm record (the names the jobs give back)."""
    return f"cinc/{Path(job[0]).stem}" if fn_name == "cinc_job" else f"{job[0]}/{job[2]}"


def job_id(job: tuple) -> list:
    """What a job was run with (its record's turn included), kept beside its result: a kept result is used again
    only for the very same job."""
    return [str(v) for v in job]


def kept_file(folder: Path, key: str) -> Path:
    return Path(folder) / (key.replace("/", "__") + ".pkl")


def keep(folder: Path, key: str, job: tuple, r) -> None:
    """One job's result kept as it ends, written whole or not at all (a stop while writing leaves only a .part)."""
    import pickle

    f = kept_file(folder, key)
    tmp = f.with_name(f.name + ".part")
    tmp.write_bytes(pickle.dumps({"job": job_id(job), "result": r}))
    tmp.replace(f)


def kept(folder: Path) -> dict:
    """{key: {"job", "result"}}: every job a stopped run kept in folder (a file that cannot be read is done again)."""
    import pickle

    out = {}
    for f in sorted(Path(folder).glob("*.pkl")):
        if f.name == SYNTHETIC_FILE:
            continue
        try:
            got = pickle.loads(f.read_bytes())
            out[f.stem.replace("__", "/", 1)] = {"job": list(got["job"]), "result": got["result"]}
        except Exception:                                    # noqa: BLE001  (cut short or not ours: done again)
            pass
    return out


def digest(paths) -> str:
    """sha256 over the files' bytes and names (the path inside the repo, else the file name), in path order: the
    same files give the same digest wherever the repo is."""
    import hashlib

    root = Path(__file__).resolve().parents[1]
    h = hashlib.sha256()
    for f in sorted({Path(x).resolve() for x in paths}):
        try:
            name = f.relative_to(root).as_posix()
        except ValueError:
            name = f.name
        h.update(name.encode() + b"\0" + f.read_bytes() + b"\0")
    return h.hexdigest()


def code_files() -> list:
    """Every file of munji_ai, and every experiment this one imports at any depth (imports inside functions too),
    read from the files themselves, so the same code gives the same list in any run."""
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
    """What every kept result depends on beyond its job: the versions, the built pauses a record, the code
    (code_files) and the two checkpoints' bytes."""
    return {"versions": list(RUN), "pauses_per_record": GSE.PAUSES_PER_RECORD, "code": digest(code_files()),
            "gate_ckpt": digest([gate_ckpt]), "beat_ckpt": digest([beat_ckpt])}


def run_jobs(fn_name: str, jobs: list, workers: int, per: dict, notes: list, t0: float, folder=None) -> None:
    """fn_name over the jobs not in per yet; each result into per, and kept in folder as it ends."""
    import must_count_eval as M                              # by module name, so spawned workers find it

    fn = getattr(M, fn_name)
    todo = [j for j in jobs if key_of(fn_name, j) not in per]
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
            notes.append(f"{tag}/{name}: {note}")
        else:
            per[f"{tag}/{name}"] = r
            if folder is not None:
                keep(folder, f"{tag}/{name}", job, r)
        print(f"  {i + 1}/{len(todo)}  {tag}/{name}  {time.time() - t0:.0f} s" + (f"  ({note})" if note else ""),
              flush=True)
    if workers > 1:
        ex.shutdown()


# ------------------------------------------------------------------ L and M
def need_streams() -> list:
    """L: [(name, size of the small beat, the stream on the model path, QRS mV, pause s)] (module docstring)."""
    out = []
    rr = 60.0 / L_BPM
    for qrs in L_QRS_MV:
        for small in SMALL_MV:
            for gap in L_GAP_SEC:
                for k, phase in enumerate(L_PHASE_SEC):
                    before = GSE.sinus_times(0.5 + phase, SINUS_SEC + phase, L_BPM)
                    at = before[-1] + rr
                    after = GSE.sinus_times(at + gap, at + gap + AFTER_PAUSE_SEC, L_BPM)
                    sec = after[-1] + 1.0
                    x = (GSE.beats_mv(sec, np.r_[before, after], qrs, seed=1 + k)
                         + GSE.beats_mv(sec, [at], small, seed=1 + k, noise=0.0))
                    out.append((f"QRS {qrs} mV, a beat of {small} mV, then a true pause of {gap:g} s, the windows "
                                f"{phase:g} s on", small, PE.on_path(x), qrs, gap))
    return out


def guard_streams() -> list:
    """M: [(name, what, the stream on the model path, QRS mV, pause s)] (module docstring)."""
    out = []
    rr, pr = 60.0 / L_BPM, 0.16                            # beats_mv's P wave peaks pr s before its R
    for qrs in L_QRS_MV:
        for gap in L_GAP_SEC:
            for seed in M_SEEDS:
                before = GSE.sinus_times(0.5, SINUS_SEC, L_BPM)
                nxt = before[-1] + gap
                after = GSE.sinus_times(nxt, nxt + AFTER_PAUSE_SEC, L_BPM)
                sec = after[-1] + 1.0
                beats = np.r_[before, after]
                base = GSE.beats_mv(sec, beats, qrs, seed=seed)
                p_at = np.arange(before[-1] + rr, nxt - 0.5 * rr, rr)
                for p_mv in M_P_MV:
                    x = base + GSE.beats_mv(sec, p_at + pr, 0.0, p_mv=p_mv, pr=pr, seed=seed, noise=0.0)
                    out.append((f"P waves of {p_mv} mV inside, QRS {qrs} mV, a true pause of {gap:g} s, seed {seed}",
                                f"P waves of {p_mv} mV", PE.on_path(x), qrs, gap))
                x = GSE.beats_mv(sec, beats, qrs, t_mv=M_TALL_T, seed=seed)
                out.append((f"a tall T wave, QRS {qrs} mV, a true pause of {gap:g} s, seed {seed}", "tall T",
                            PE.on_path(x), qrs, gap))
    return out


def synthetic(model) -> tuple:
    """(syn, gsyn): template_guard_eval.synthetic and gap_search_eval.gap_synthetic over now_p and must_p, and L
    (gsyn["need"]) and M (gsyn["guard"]) streamed the same way; their errors in gsyn["errors"]."""
    with versions():
        syn = TG.synthetic(model)
        gsyn = GSE.gap_synthetic()
        gsyn["need"], e1 = GSE.streamed_each(need_streams(), False)
        gsyn["guard"], e2 = GSE.streamed_each(guard_streams(), False)
    gsyn["errors"] = gsyn["errors"] + e1 + e2
    return syn, gsyn


def caught_after(row: dict, v: str, t0: float = SINUS_SEC) -> bool:
    """An absence alert (pause or asystole) in version v at t0 or after."""
    return any(k in ABSENCE and t >= t0 for t, k in row["alerts"][v])


def need_bar(gsyn: dict) -> tuple:
    """(lines, ok) of bar L."""
    rows = gsyn["need"]
    got = {v: [n for n, r in rows.items() if caught_after(r, v)] for v in RUN}
    missed = [n for n in rows if n not in got[MUST]]
    ok = bool(rows) and not missed
    if ok:
        word = "ok"
    elif not rows:
        word = "FAILED: no streams"
    else:
        word = "MISSED: " + "; ".join(missed[:10]) + (f" and {len(missed) - 10} more" if len(missed) > 10 else "")
    lines = [f"L. a true pause after a beat of EC13's range smaller than half the patient's ({len(rows)} streams: "
             f"QRS {', '.join(map(str, L_QRS_MV))} mV, the beat {', '.join(map(str, SMALL_MV))} mV, five places, "
             f"{', '.join(f'{g:g}' for g in L_GAP_SEC)} s): an absence alert sent, {BASE} {len(got[BASE])}, {MUST} "
             f"{len(got[MUST])}   {word}"]
    for small in SMALL_MV:
        sub = [n for n in rows if f"a beat of {small} mV," in n]
        now, must = (sum(n in got[v] for n in sub) for v in RUN)
        lines.append(f"     (reported) the beat {small} mV: {len(sub)} streams, {BASE} {now}, {MUST} {must}")
    return lines, ok


def guard_bar(gsyn: dict) -> tuple:
    """(lines, ok) of bar M: gap_search_eval.synthetic_bar over M's streams, must_p in gap_p's place."""
    parts = [(f"P waves of {p} mV", (lambda n, p=p: n.startswith(f"P waves of {p} mV"))) for p in M_P_MV]
    parts.append(("a tall T wave", lambda n: n.startswith("a tall T wave")))
    lines, ok = GSE.synthetic_bar(gsyn["guard"], "M", f"a true pause with P waves of {M_P_MV[0]} to {M_P_MV[-1]} mV "
                                  f"inside, or after tall T waves ({M_TALL_T} of the QRS); QRS 2 to 3 mV", parts)
    return [ln.replace(GAP_NAME, MUST) for ln in lines], ok


# ------------------------------------------------------------------ the verdict
def bars_of(per: dict, syn: dict) -> dict:
    """Bars B to H, must_p against now_p, by name (module docstring: F is no harm, each source)."""
    out = {}
    cinc = TG.pooled_cinc(per)
    for kind in D.CINC_KINDS:
        ka, kb = cinc[BASE][kind], cinc[MUST][kind]
        if not (ka["true"] or ka["false"]):
            continue
        out[f"B true {kind}"] = kb[CHECK]["on_true"] >= ka[CHECK]["on_true"]
        out[f"B false {kind}"] = kb[CHECK]["on_false"] <= ka[CHECK]["on_false"]
    out["C"] = not PE.lost_synthetic(syn, BASE, MUST)
    out["H"] = not PE.h_lines(syn, BASE, MUST)[1]
    for tag, _ in SOURCES:
        p = G.pooled(per, tag)
        if not p["records"]:
            continue
        out[f"D {tag}"] = not PE.lost(per, tag, BASE, MUST, "caught_real")
        out[f"E {tag}"] = p[MUST]["hr"] >= p[BASE]["hr"] - PS.HR_MARGIN
        out[f"F {tag}"] = p[MUST][CHECK]["false_24h"] <= p[BASE][CHECK]["false_24h"] + PS.FALSE_MARGIN
    return out


def no_harm_f(lines: list, per: dict) -> list:
    """carry_recheck_eval.step's lines with the new patients' false-alert line judged as this file's bar F (not
    higher by more than patient_size_eval.FALSE_MARGIN), not as a cut asked for."""
    p = G.pooled(per, JUDGED_TAG)
    if not p["records"]:
        return lines
    ok = p[MUST][CHECK]["false_24h"] <= p[BASE][CHECK]["false_24h"] + PS.FALSE_MARGIN
    out = []
    for ln in lines:
        if ln.startswith("  F. false alerts per 24 h"):
            ln = ln.rsplit("   ", 1)[0] + f"   not higher by over {PS.FALSE_MARGIN:g}: " + ("ok" if ok else "HIGHER")
        elif ln.startswith("  G. false alerts per 24 h"):
            ln = "  F." + ln[4:]
        out.append(ln)
    return out


def watch_line(per: dict) -> str:
    """(reported) s30771's true pause: matched by each version or not."""
    name, at = WATCH
    r = per.get(f"ltstdb/{name}")
    if r is None:
        return f"(reported) {name}'s true pause at {at:.0f} s, where the idea came from: the record was not run"
    hits = {v: [h for a, h in zip(r["labelled"], r[v][CHECK].get("hits", []))
                if a.get("real_new") and a["family"] == "absence" and abs(float(a["t"]) - at) <= 60.0] for v in RUN}
    if not hits[BASE] and not hits[MUST]:
        return f"(reported) {name}'s true pause at {at:.0f} s: not among this run's REAL labelled absences"
    said = ", ".join(f"{v} {'caught' if any(h) else 'missed'}" for v, h in hits.items())
    return f"(reported) {name}'s true pause at {at:.0f} s, where the idea came from: {said}"


def judge(per: dict, syn: dict, gsyn: dict, judged: bool) -> tuple:
    """(lines, passed True, False or None, bars): must_p's bars A to M against now_p."""
    with versions():
        sl, _, missing, have_cinc = G.step(per, syn, MUST)
        sl = no_harm_f(sl, per)
        il, iok, ijudged = GSE._pause_bar(per)
        jl, jok = GSE.slow_bar(gsyn)
        kl, kok = GSE.noise_bar(gsyn)
        ll, lok = need_bar(gsyn)
        ml, mok = guard_bar(gsyn)
        b = bars_of(per, syn)
        errors = G.errors_of(per, syn) + len(gsyn["errors"])
        watch = watch_line(per)
        lt = CFIN.built_of(per, "ltstdb")
        lt_clean = [r for r in lt if r[2].get("clean")]
        il.append(f"   (reported) LTSTDB: {MUST} misses or sends less than now_p on {len(CFIN.missed(lt_clean, MUST))} "
                  f"of the {CFIN.alerted_on(lt_clean)} clean built pauses now_p alerts on ({len(lt_clean)} clean of "
                  f"{len(lt)} built)")
    jl, kl, il = ([ln.replace(GAP_NAME, MUST) for ln in part] for part in (jl, kl, il))
    b.update({"A": errors == 0, "I": iok if ijudged else "MISSED OR WEAKER" not in il[0], "J": jok, "K": kok,
              "L": lok, "M": mok})
    lines = [f"{WHAT}: {BASE} -> {MUST}"] + ["  " + ln for ln in sl + il + jl + kl + ll + ml]
    lines.append(f"  A. errors (beat model, records, built pauses, streams): {errors}")
    lines.append("  " + watch)
    failed = [k for k, v in b.items() if not v]
    lines.append(f"  bars failed: {', '.join(failed) or 'none'}")
    if not judged or missing or not have_cinc or not ijudged:
        why = ("a quick look" if not judged else "missing: " + ", ".join(missing) if missing
               else "no CinC true alarms" if not have_cinc
               else f"now_p sends a pause alert on fewer than {GSE.MIN_PAUSE_ALERTED} clean built pauses")
        lines.append(f"-> not judged ({why})")
        passed = None
    else:
        passed = not failed
        lines.append("-> must_p passes: MUST_COUNT can go on once the team agrees" if passed
                     else "-> it does not pass: MUST_COUNT stays off")
    lines.append(EXPECTED)
    return lines, passed, b


# ------------------------------------------------------------------ running
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", type=Path, default=C.RAW_DIR)
    ap.add_argument("--extra", type=Path, default=BM.EXTRA, help="where the new Icentia11k patients and LTSTDB are")
    ap.add_argument("--cache-dir", type=Path, default=None, help="where the beat caches are (default: config)")
    ap.add_argument("--gate-ckpt", type=Path, default=Path("checkpoints/quality_gate.pt"))
    ap.add_argument("--beat-ckpt", type=Path, default=BC.BEAT_CKPT)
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
    for p, what in ((a.gate_ckpt, "quality gate"), (a.beat_ckpt, "beat model")):
        if not p.exists():
            print(f"no {what} at {p}")
            return 1
    src = {}
    for ds, lim in (("edb", a.edb), ("fantasia", a.fantasia)):
        try:
            names, out_ = BM.records(ds, a.raw, seen)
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
    print(f"  {BASE} and {MUST}: new Icentia11k patients {len(sel['accepted'])}, EDB {len(src['edb'])}, Fantasia "
          f"{len(src['fantasia'])}, LTSTDB {len(runs)} ({dict(Counter(ld for _, ld in runs))}; left out {len(left)}; "
          f"the test split, {test} records, not read), CinC 2015 {len(cinc)}; {a.workers} workers, LTSTDB {lw}",
          flush=True)

    import pickle
    import shutil

    folder = a.out / KEPT_DIR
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
    have, per = kept(folder), {}
    for fn_name, j in order:
        k = key_of(fn_name, j)
        if k in have and have[k]["job"] == job_id(j):
            per[k] = have[k]["result"]
    if per:
        print(f"  going on from where it stopped: {len(per)} of {len(order)} jobs kept in {folder} (--fresh starts "
              "again)", flush=True)
    syn_file = folder / SYNTHETIC_FILE
    if syn_file.exists():
        syn, gsyn = pickle.loads(syn_file.read_bytes())
        print("  synthetic: kept from before", flush=True)
    else:
        syn, gsyn = synthetic(BC.segmenter(a.beat_ckpt))
        tmp = syn_file.with_name(syn_file.name + ".part")
        tmp.write_bytes(pickle.dumps((syn, gsyn)))
        tmp.replace(syn_file)
        print(f"  synthetic: J {len(gsyn['slow'])}, K {len(gsyn['noise'])}, L {len(gsyn['need'])} and M "
              f"{len(gsyn['guard'])} streams, {time.time() - t0:.0f} s", flush=True)
    notes = []
    run_jobs("cinc_job", cinc_jobs, a.workers, per, notes, t0, folder)
    run_jobs("record_job", jobs, a.workers, per, notes, t0, folder)
    run_jobs("record_job", lt_jobs, lw, per, notes, t0, folder)
    per = {key_of(f, j): per[key_of(f, j)] for f, j in order if key_of(f, j) in per}     # one order, stopped or not
    lines, passed, bars = judge(per, syn, gsyn, judged)
    print("\nEC13'S MUST-COUNT SIZE IN THE SIZE RULE: REAL ALERTS, TRUE PAUSES BUILT CLEAN INTO THE PATIENTS' OWN "
          "RECORDINGS, AND TRUE PAUSES BUILT AFTER A SMALL BEAT\n" + "\n".join(lines))
    if notes:
        print("  records not run: " + "; ".join(notes))
    with versions():
        pooled = {tag: G.pooled(per, tag) for tag, _ in SOURCES}
        tally = G.pause_tally(per)
        cinc_pooled = TG.pooled_cinc(per)
    a.out.mkdir(parents=True, exist_ok=True)
    path = a.out / OUT_FILE
    keep = {k: {kk: vv for kk, vv in r.items() if kk != "strips"} for k, r in per.items()}
    result = {"lines": lines, "passed": passed, "bars": bars, "judged": judged, "beat_ckpt": str(a.beat_ckpt),
              "beat_caches_here": cache_files, "icentia_new": sel["accepted"], "edb": src["edb"],
              "fantasia": src["fantasia"], "ltstdb": [n for n, _ in runs], "ltstdb_left_out": left,
              "pooled": pooled, "pauses": tally, "clean": CFIN.clean_tally(per), "cinc": cinc_pooled,
              "synthetic": syn, "gap_synthetic": gsyn, "records": keep, "notes": notes, "pictures": []}
    path.write_text(json.dumps(result, indent=1, default=float))           # kept even if the drawing fails
    with versions():
        result["pictures"] = GSE.draw(G.ordered_strips(per), a.out / PIC_DIR)
    path.write_text(json.dumps(result, indent=1, default=float))
    print(f"\n{time.time() - t0:.0f} s; results in {path}; pictures: {', '.join(result['pictures']) or 'none'}",
          flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
