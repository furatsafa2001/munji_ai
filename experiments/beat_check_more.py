"""More data for the beat model check: does the cut hold on many new patients, with no true alert lost?

    caffeinate -i python experiments/beat_check_more.py --download-only      # fetch the new Icentia11k patients
    caffeinate -i python experiments/beat_check_more.py                      # the run, judged
    python experiments/beat_check_more.py --icentia 5 --edb 2 --fantasia 2    # a quick look, not judged

Why. beat_check_eval.py passed on 2 Dec 2026, but on few patients the beat model never learnt from: 16 h of
Icentia11k, where 12 false alerts became 8. Before the check goes into the app, this asks the same question of
about 35 times as many hours, on patients nobody has looked at. Nothing is trained, and nothing of the check
changes: the rule, the windows, the gate line and the thresholds are beat_check_eval.py's.

The rule (unchanged: beat_check_eval.checked, the candidate beat_check)
    A brady finding is sent only when the beat model's beats give one too; a pause only when they give a pause or
    an asystole. Asystole is never held. Tachycardia and fast-narrow are untouched. A window the beat model did
    not cover whole keeps every finding.

The data (fixed before running): no test split, nothing the beat model learnt from
    Icentia11k, new patients: N_ICENTIA of them, segment s00 each (about 70 min). The candidates are the
        patients numbered p02000 and up that sit in the val split (data.splits.assign), in a fixed hash order
        (ORDER_SEED). Val patients are never trained on. The pipeline downloads p00000 to p01999 only
        (config.SAMPLE_PATIENTS; data.download takes patients in sorted order), so these were not in the val
        cache that chose the beat model's epoch either. A candidate is skipped, and named, when it is already
        under data/raw (a bigger download was made here), when a beat cache here holds it (beat_train.npz,
        beat_val.npz), when PhysioNet lacks one of its files, or when its annotations hold no beat; the next in
        the order is taken. Fetched into data/beat_check_extra, never data/raw, so no manifest or cache reads them.
    EDB (European ST-T): every train and val record in data/raw/edb. Ambulatory, 79 subjects aged 30 to 84 with
        ischaemia; V5 first, the lead nearest CM5. No stage of the beat model reads it (registry: shockable only).
    Fantasia: every train and val record in data/raw/fantasia. Healthy, at rest, 20 young and 20 elderly. No
        stage of the beat model reads it either.
    CinC 2015 and the synthetic cases, exactly as beat_check_eval.py: the safety checks.

Pass (fixed before running), all must hold, for beat_check:
    A. the beat model ran on every record without an error;
    B. CinC 2015: not fewer true alarms raised than ours alone, for each type;
    C. synthetic: every brady or absence finding of the right family that ours gives is kept;
    D. no true alert lost: in each source (new Icentia11k, EDB, Fantasia), for brady and for absence, the labelled
       alerts the check's alerts match are not fewer than those ours alone matches;
    E. new Icentia11k patients: fewer false alerts per 24 h, and the 95% interval of the cut (patients resampled
       BOOT_N times, BOOT_SEED) above zero, so the cut is not one or two patients;
    F. EDB and Fantasia, each: false alerts per 24 h not higher than ours alone by more than 0.1 (bar D1's margin).
    A record that cannot be read is named and left out of the sums; it does not stop the verdict.
    Reported, not judged: brady and pause apart; how many patients carry the cut; beat_check_asys; how much of
    the time a finding was held, and how much the beat model covered whole.
    PASS: build the check into the app (a separate step: the decision layer, then Dart). FAIL: the app stays as
    it is.

Fetches into data/beat_check_extra (--extra); writes checkpoints/beat_check/beat_check_more.json (--out).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import beat_check_eval as BC  # noqa: E402
import detector_compare as D  # noqa: E402
import patient_size_eval as PS  # noqa: E402

from munji_ai import config as C  # noqa: E402

OURS, CHECK, CHECK_ASYS, CANDS = BC.OURS, BC.CHECK, BC.CHECK_ASYS, BC.CANDS
OUT_FILE = "beat_check_more.json"
EXTRA = Path("data/beat_check_extra")
SELECTION_FILE = "selection.json"
PN_ICENTIA = "https://physionet.org/files/icentia11k-continuous-ecg/1.0"
N_ICENTIA = 300
FIRST_NEW = C.SAMPLE_PATIENTS["icentia11k"]      # the pipeline's download: p00000 to p01999
LAST_PATIENT = 10999                              # Icentia11k: p00000 to p10999
ORDER_SEED = "beat_check_more"
FAMILIES = ("brady", "absence")
BOOT_N, BOOT_SEED = 2000, 20261203
FETCH_BATCH, FETCH_TRIES, FETCH_TIMEOUT = 8, 4, 60.0
SOURCES = (("icentia_new", "Icentia11k, new patients"), ("edb", "EDB"), ("fantasia", "Fantasia"))


# ------------------------------------------------------------------ who the beat model has seen
def cached_patients(cache_dir=None) -> tuple:
    """(patients, files): every patient in a beat cache here (training and validation), and which files."""
    found, files = set(), []
    for name in ("beat_train.npz", "beat_val.npz"):
        p = Path(cache_dir or C.CACHE_DIR) / name
        if p.exists():
            with np.load(p, allow_pickle=False) as d:
                found |= {str(v) for v in d["patient"]}
            files.append(str(p))
    return found, files


# ------------------------------------------------------------------ the new Icentia11k patients
def candidates() -> list:
    """Every Icentia11k patient numbered FIRST_NEW or above in the val split, in the fixed hash order."""
    from munji_ai.data import splits as S

    pids = [f"p{k:05d}" for k in range(FIRST_NEW, LAST_PATIENT + 1)]
    val = [p for p in pids if S.assign(f"icentia11k:{p}") == "val"]
    return sorted(val, key=lambda p: hashlib.sha256(f"{ORDER_SEED}:{p}".encode()).hexdigest())


def rel(pid: str) -> str:
    """A patient's segment s00 as PhysioNet lays it out: p02345 -> p02/p02345/p02345_s00."""
    return f"p{int(pid[1:]) // 1000:02d}/{pid}/{pid}_s00"


class Transient(Exception):
    """PhysioNet could not be reached: stop, keep what was fetched, and go on later (nothing is marked)."""


def _get(url: str, dest: Path, tries: int = FETCH_TRIES, timeout: float = FETCH_TIMEOUT,
         wait: float = 2.0) -> bool:
    """Fetch url to dest, kept if already there. False when PhysioNet has no such file; Transient when it cannot
    be reached."""
    from urllib.error import HTTPError, URLError
    from urllib.request import Request, urlopen

    if dest.exists() and dest.stat().st_size > 0:
        return True
    tmp = dest.with_name(dest.name + ".part")
    err = None
    for k in range(tries):
        try:
            with urlopen(Request(url, headers={"User-Agent": "munji-beat-check"}), timeout=timeout) as r:
                tmp.write_bytes(r.read())
            tmp.replace(dest)
            return True
        except HTTPError as e:
            if e.code == 404:
                return False
            err = e
        except (URLError, TimeoutError, OSError) as e:
            err = e
        time.sleep(wait * (k + 1))
    raise Transient(f"{url}: {type(err).__name__}: {err}")


def fetch(pid: str, extra: Path, **kw) -> str:
    """'' when the patient's segment s00 is on disk with its beats annotated, else why it is skipped."""
    import wfdb

    from munji_ai.eval.eval_rules_holter import BEAT_SYMBOLS

    stem = Path(extra) / "icentia11k" / rel(pid)
    stem.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("hea", "dat", "atr"):
        if not _get(f"{PN_ICENTIA}/{rel(pid)}.{ext}", stem.parent / f"{stem.name}.{ext}", **kw):
            return f"PhysioNet has no .{ext}"
    try:
        head = wfdb.rdheader(str(stem))
        ann = wfdb.rdann(str(stem), "atr")
    except Exception as e:                                       # noqa: BLE001
        return f"unreadable: {type(e).__name__}"
    if not head.sig_len:
        return "no signal"
    if not np.isin(np.asarray(ann.symbol), list(BEAT_SYMBOLS)).any():
        return "no beat annotated"
    return ""


def _log(msg: str) -> None:
    print(msg, flush=True)


def select_icentia(extra: Path, n: int, raw: Path, seen: set, log=_log, fetcher=None) -> dict:
    """The new patients, fixed by the order: the first n that are on disk (fetched if need be) with their beats
    annotated. Kept in extra/icentia11k/selection.json, so a second run takes the same ones and fetches nothing."""
    fetcher = fetcher or fetch
    path = Path(extra) / "icentia11k" / SELECTION_FILE
    old = json.loads(path.read_text()) if path.exists() else {}
    accepted, skipped = list(old.get("accepted", [])), dict(old.get("skipped", {}))
    local = Path(raw) / "icentia11k"
    todo = [p for p in candidates() if p not in skipped and p not in accepted]
    i = 0

    def save():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"order_seed": ORDER_SEED, "first_new": FIRST_NEW, "accepted": accepted,
                                    "skipped": skipped}, indent=1))

    try:
        while len(accepted) < n and i < len(todo):
            batch = []
            while len(batch) < FETCH_BATCH and i < len(todo):
                p = todo[i]
                i += 1
                if (local / rel(p)).parent.exists():
                    skipped[p] = "already under data/raw"
                elif f"icentia11k:{p}" in seen:
                    skipped[p] = "in a beat cache"
                else:
                    batch.append(p)
            if not batch:
                continue
            with ThreadPoolExecutor(max_workers=len(batch)) as ex:
                why = list(ex.map(lambda p: fetcher(p, extra), batch))
            for p, w in zip(batch, why):
                if len(accepted) >= n:
                    break
                if w:
                    skipped[p] = w
                else:
                    accepted.append(p)
            log(f"  new patients {len(accepted)}/{n}, skipped {len(skipped)}")
    finally:
        save()
    return {"accepted": accepted[:n], "skipped": skipped}


# ------------------------------------------------------------------ EDB and Fantasia
def records(ds: str, raw: Path, seen: set) -> tuple:
    """(names, left out): a dataset's train and val records on disk; test ones and any a beat cache holds left
    out (test records are counted, never read)."""
    from munji_ai.data import splits as S
    from munji_ai.data.loader import _patient_id, list_records
    from munji_ai.data.registry import get

    d = get(ds)
    names, out = [], Counter()
    for n in list_records(ds, raw):
        pid = _patient_id(d, n)
        if S.assign(pid) == "test":
            out["test split"] += 1
        elif pid in seen:
            out["in a beat cache"] += 1
        else:
            names.append(n)
    return names, dict(out)


# ------------------------------------------------------------------ one record
def holter_job(args: tuple) -> tuple:
    """One record: labelled alerts, and each candidate's alerts, false and matched, by family (the beat model's
    beats, the windows and the gate exactly as beat_check_eval.holter_job)."""
    tag, ds, name, raw, gate_ckpt, beat_ckpt = args
    try:
        from munji_ai.eval import eval_rules_holter as H

        sig, beats, skip = BC.W.load(name, raw, ds)
        valid = ~H.missing_mask(ds, name, raw, len(sig))
        p5 = BC.RG.gate_blocks(gate_ckpt, sig)
        bm, covered, errors = BC.beat_model_beats(sig, p5, valid, BC.segmenter(beat_ckpt))
        run = BC.alert_run(sig, beats, skip, p5, bm, covered)
        ref = run["ref"]
        out = {"hours": run["used"] * C.RULES_STRIDE_SEC / 3600.0, "windows": run["used"], "whole": run["whole"],
               "held": run["held"], "labelled": dict(Counter(f for _, f in ref)), "errors": errors, "cand": {}}
        for c in CANDS:
            eng = run["eng"][c]
            out["cand"][c] = {"false": dict(Counter(f for t, f in eng if not BC.W.matched(t, f, ref))),
                              "caught": dict(Counter(f for t, f in ref if BC.W.matched(t, f, eng))),
                              "eng": len(eng)}
        return tag, name, out, ""
    except Exception as e:                                       # report, do not stop the run
        return tag, name, None, f"{type(e).__name__}: {e}"


def run_jobs(jobs: list, workers: int, per: dict, notes: list, t0: float) -> None:
    import beat_check_more as M                              # by module name, so spawned workers find it

    if workers <= 1:
        results = map(M.holter_job, jobs)
    else:
        import multiprocessing

        ex = ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"))
        results = (f.result() for f in as_completed([ex.submit(M.holter_job, j) for j in jobs]))
    for i, (tag, name, r, note) in enumerate(results):
        if r is None:
            notes.append(f"{tag}/{name}: {note}")
        else:
            per[f"{tag}/{name}"] = r
        print(f"  {i + 1}/{len(jobs)}  {tag}/{name}  {time.time() - t0:.0f} s" + (f"  ({note})" if note else ""),
              flush=True)
    if workers > 1:
        ex.shutdown()


# ------------------------------------------------------------------ pooled
def pooled(per: dict, tag: str) -> dict:
    recs = {k.split("/", 1)[1]: r for k, r in per.items() if k.startswith(tag + "/")}
    hours = sum(r["hours"] for r in recs.values())
    windows = sum(r["windows"] for r in recs.values())
    out = {"records": len(recs), "hours": hours, "errors": sum(len(r["errors"]) for r in recs.values()),
           "labelled": dict(sum((Counter(r["labelled"]) for r in recs.values()), Counter())),
           "whole_share": sum(r["whole"] for r in recs.values()) / windows if windows else float("nan")}
    for c in CANDS:
        fam = sum((Counter(r["cand"][c]["false"]) for r in recs.values()), Counter())
        false = sum(fam.values())
        out[c] = {"false": false, "false_24h": false * 24.0 / hours if hours else float("nan"),
                  "by_family": dict(fam),
                  "caught": dict(sum((Counter(r["cand"][c]["caught"]) for r in recs.values()), Counter())),
                  "held_share": sum(r["held"].get(c, 0) for r in recs.values()) / windows if windows else float("nan")}
    out["lost"] = sorted(f"{n} ({f})" for n, r in recs.items() for f in FAMILIES
                         if r["cand"][CHECK]["caught"].get(f, 0) < r["cand"][OURS]["caught"].get(f, 0))
    out["rows"] = [(r["hours"], sum(r["cand"][OURS]["false"].values()), sum(r["cand"][CHECK]["false"].values()))
                   for r in recs.values()]
    return out


def cut_interval(rows: list, n: int = BOOT_N, seed: int = BOOT_SEED) -> dict:
    """Ours's false alerts minus the check's, per 24 h, with its 95% interval (patients resampled n times), and
    how many patients carry it."""
    nan = float("nan")
    if not rows:
        return {"cut_24h": nan, "low": nan, "high": nan, "patients": 0, "with_false": 0, "with_cut": 0,
                "top5_share": nan}
    h, b, a = (np.asarray(v, float) for v in zip(*rows))
    point = 24.0 * (b.sum() - a.sum()) / h.sum() if h.sum() > 0 else nan
    idx = np.random.default_rng(seed).integers(0, len(h), size=(n, len(h)))
    hs = h[idx].sum(axis=1)
    cuts = 24.0 * (b[idx].sum(axis=1) - a[idx].sum(axis=1)) / np.where(hs > 0, hs, np.nan)
    low, high = (np.nanpercentile(cuts, [2.5, 97.5]) if np.isfinite(cuts).any() else (nan, nan))
    d = b - a
    return {"cut_24h": float(point), "low": float(low), "high": float(high), "patients": int(len(h)),
            "with_false": int((b > 0).sum()), "with_cut": int((d > 0).sum()),
            "top5_share": float(np.sort(d)[::-1][:5].sum() / d.sum()) if d.sum() > 0 else nan}


# ------------------------------------------------------------------ the verdict
def safety_lines(per: dict, syn: dict) -> tuple:
    """(lines, checks, have_cinc, CinC errors) for bars B and C, as beat_check_eval.verdict gives them."""
    lines, checks = [], []
    cinc = BC.pooled_cinc(per)
    lines.append(f"CinC 2015, alarms experts labelled ({cinc['records']} records), raised: ours alone -> with the "
                 f"beat model check (asystole checked too)")
    have_cinc = False
    for kind in D.CINC_KINDS:
        k = cinc[kind]
        if not (k["true"] or k["false"]):
            continue
        have_cinc = have_cinc or k["true"] > 0
        ok = k[CHECK]["on_true"] >= k[OURS]["on_true"]
        checks.append(ok)
        lines.append(f"  {kind:<12s} true {k[OURS]['on_true']:3d} -> {k[CHECK]['on_true']:3d} "
                     f"({k[CHECK_ASYS]['on_true']:3d}) of {k['true']:3d}   false {k[OURS]['on_false']:3d} -> "
                     f"{k[CHECK]['on_false']:3d} ({k[CHECK_ASYS]['on_false']:3d}) of {k['false']:3d}   "
                     + ("ok" if ok else "TRUE ALARMS LOST: " + ", ".join(k[CHECK]["lost_true"])))
    if not have_cinc:
        lines.append("  no CinC 2015 true alarms: safety not checked")
    lost = BC.lost_synthetic(syn)
    right = sum(1 for r in syn.values() if r[OURS])
    checks.append(not lost)
    lines.append(f"Synthetic, right answers ours gives: {right} windows, kept {right - len(lost)}"
                 + ("   ok" if not lost else "   LOST: " + ", ".join(lost)))
    return lines, checks, have_cinc, cinc["errors"]


def verdict(per: dict, syn: dict, judged: bool) -> tuple:
    """(lines, passed): the bars fixed before running. passed is None when not judged."""
    lines, checks, have_cinc, errors = safety_lines(per, syn)
    missing = []
    for tag, label in SOURCES:
        p = pooled(per, tag)
        if not p["records"]:
            missing.append(label)
            continue
        a, b, z = p[OURS], p[CHECK], p[CHECK_ASYS]
        errors += p["errors"]
        lines.append(f"{label}: {p['records']} records, {p['hours']:.0f} h")
        ok_d = not p["lost"]
        checks.append(ok_d)
        lines.append("  true alerts (labelled) matched, ours -> with the check: "
                     + ", ".join(f"{f} {a['caught'].get(f, 0)} -> {b['caught'].get(f, 0)} of "
                                 f"{p['labelled'].get(f, 0)}" for f in FAMILIES)
                     + "   " + ("ok" if ok_d else "TRUE ALERTS LOST: " + ", ".join(p["lost"])))
        if tag == "icentia_new":
            ci = cut_interval(p["rows"])
            ok = b["false_24h"] < a["false_24h"] and ci["low"] > 0
            verdict_word = "ok" if ok else ("NOT LOWER" if not b["false_24h"] < a["false_24h"]
                                            else "THE INTERVAL REACHES ZERO")
        else:
            ci = None
            ok = b["false_24h"] <= a["false_24h"] + PS.FALSE_MARGIN
            verdict_word = "ok" if ok else "HIGHER"
        checks.append(ok)
        lines.append(f"  false per 24 h {a['false_24h']:.2f} -> {b['false_24h']:.2f}   by family {a['by_family']} -> "
                     f"{b['by_family']}   {verdict_word}")
        if ci:
            top = (f"the 5 biggest cuts are {100 * ci['top5_share']:.0f}% of it" if np.isfinite(ci["top5_share"])
                   else "no patient has fewer")
            lines.append(f"  the cut: {ci['cut_24h']:.2f} per 24 h, 95% interval {ci['low']:.2f} to {ci['high']:.2f}; "
                         f"{ci['with_cut']} of the {ci['with_false']} patients with a false alert have fewer; {top}")
        lines.append(f"  (reported) asystole checked too: {z['false_24h']:.2f} {z['by_family']}; a brady or pause "
                     f"finding held in {100 * b['held_share']:.1f}% of the windows; covered whole "
                     f"{100 * p['whole_share']:.1f}%")
    errors += sum(len(r.get("errors", [])) for r in syn.values())
    checks.append(errors == 0)
    lines.append(f"beat model errors: {errors}")
    if not judged or missing or not have_cinc:
        why = ("a quick look" if not judged else "missing: " + ", ".join(missing) if missing
               else "no CinC true alarms")
        lines.append(f"-> not judged ({why})")
        return lines, None
    passed = bool(all(checks))
    lines.append("-> " + ("PASS: on many new patients the check cuts false alerts and loses no true alert"
                          if passed else "FAIL: the app stays as it is"))
    return lines, passed


# ------------------------------------------------------------------ running
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", type=Path, default=C.RAW_DIR)
    ap.add_argument("--extra", type=Path, default=EXTRA, help="where the new Icentia11k patients are fetched")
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
    ap.add_argument("--out", type=Path, default=BC.OUT)
    a = ap.parse_args(argv)

    n_ic = N_ICENTIA if a.icentia is None else a.icentia
    seen, cache_files = cached_patients(a.cache_dir)
    print("  beat caches here: " + (", ".join(cache_files) if cache_files else
                                    "none (the val split and the download range keep the new patients out)"),
          flush=True)
    t0 = time.time()
    try:
        sel = select_icentia(a.extra, n_ic, a.raw, seen)
    except Transient as e:
        print(f"PhysioNet could not be reached ({e}). What was fetched is kept; run the same command again.")
        return 1
    size = sum(f.stat().st_size for p in sel["accepted"]
               for f in (a.extra / "icentia11k" / rel(p)).parent.glob(f"{p}_s00.*"))
    print(f"  new Icentia11k patients: {len(sel['accepted'])} of {n_ic} ({size / 1e6:.0f} MB in {a.extra}); "
          f"skipped {dict(Counter(sel['skipped'].values()))}", flush=True)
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
            names, left = records(ds, a.raw, seen)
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
    if a.workers > 1:
        os.environ.setdefault("OMP_NUM_THREADS", "1")
    judged = a.icentia is None and a.edb == -1 and a.fantasia == -1
    print(f"  CinC 2015 {len(cinc)}; {a.workers} workers", flush=True)

    syn = BC.synthetic(BC.segmenter(a.beat_ckpt))
    per, notes = {}, []
    BC.run_jobs("cinc_job", [(str(p), a.gate_ckpt, a.beat_ckpt) for p in cinc], a.workers, per, notes, t0)
    jobs = ([("icentia_new", "icentia11k", f"{p}_s00", a.extra, a.gate_ckpt, a.beat_ckpt) for p in sel["accepted"]]
            + [("edb", "edb", n, a.raw, a.gate_ckpt, a.beat_ckpt) for n in src["edb"]]
            + [("fantasia", "fantasia", n, a.raw, a.gate_ckpt, a.beat_ckpt) for n in src["fantasia"]])
    run_jobs(jobs, a.workers, per, notes, t0)
    lines, passed = verdict(per, syn, judged)
    print("\nTHE BEAT MODEL BEFORE BRADY AND PAUSE ALERTS, MORE DATA\n" + "\n".join(lines))
    if notes:
        print("  records not run: " + "; ".join(notes))
    a.out.mkdir(parents=True, exist_ok=True)
    pools = {tag: {k: v for k, v in pooled(per, tag).items() if k != "rows"} for tag, _ in SOURCES}
    (a.out / OUT_FILE).write_text(json.dumps(
        {"lines": lines, "passed": passed, "judged": judged, "beat_ckpt": str(a.beat_ckpt),
         "beat_caches_here": cache_files, "icentia_new": sel["accepted"], "icentia_skipped": sel["skipped"],
         "edb": src["edb"], "fantasia": src["fantasia"], "pooled": pools, "synthetic": syn, "records": per,
         "notes": notes}, indent=1, default=float))
    print(f"\n{time.time() - t0:.0f} s; results in {a.out / OUT_FILE}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
