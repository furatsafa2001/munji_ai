"""LTSTDB: how many false bradycardia and pause alerts the app gives today on the public recordings nearest MUNJI's
lead (CM5) and use (24 h, ambulatory). A measurement: it changes nothing in the app.

    python experiments/ltstdb_eval.py --download-only      # once: the headers, then the records to run (up to
                                                           # about 5 GB)
    python experiments/ltstdb_eval.py --records 3          # a quick look, not judged (how long a record takes)
    caffeinate -i python experiments/ltstdb_eval.py        # the run, judged

Why
---
The app's false rate alerts were measured on Icentia11k: 91.7 a day with the beat model check on 300 new patients,
67 of them (22.3%) with a patch-on QRS under 0.5 mV, who gave 72% of the false alerts (false_by_size.py, 12 Dec
2026). Icentia11k is recorded with the CardioSTAT "in a modified lead 1 position" (its PhysioNet page), not CM5.
On EDB (Holter chest leads, V5 first) no record had a patch-on QRS under 0.5 mV and the app gave 3.7 false alerts a
day (false_by_size.py), but EDB's records are 2 h long. LTSTDB is the public data nearest MUNJI's lead and use:
21 to 24 h Holter records at 250 Hz, chest leads among which V5 and EASI A-S (EASI's S electrode sits on the
manubrium, where CM5's negative one does), beat labels checked by experts. This asks whether the 91.7 a day is
MUNJI's number or the number of Icentia11k's lead.

The data (fixed before running; no test split)
------------------------------------------------
LTSTDB 1.0.0 (PhysioNet, Open Data Commons Attribution 1.0): 86 records of 80 subjects, 21 to 24 h, 250 Hz, two or
three leads. Beat labels (.atr): two Holter technicians annotated each record independently, their streams were
merged and a cardiologist adjudicated the differences (Jager et al. 2003, Med Biol Eng Comput 41:172-183, as on the
PhysioNet page). A subject is a record's name less its last digit: s20271 to s20274 are one subject, and so are
s30731 and s30732, s30741 and s30742, s30751 and s30752 (86 records, 80 subjects). The project's hashed split
(data.splits) puts 8 records of 8 subjects in test: they are never fetched and never read. No model stage reads
LTSTDB: it is not in the repo's registry, and this file registers it in its own process only, with no stage.
Fetched into data/beat_check_extra/ltstdb (--extra), never data/raw, so no manifest or cache reads it: each train and
val record's header first, and its beat labels and signal only when it has a lead of LEADS; FETCH_PARALLEL records at
once, a cut connection going on where it stopped (12 Dec 2026: PhysioNet cut three signal files after 6 to 16 MB).
The lead: one per record, the first of LEADS that its header names. CM5's positive site first (CM5, CC5, MV5, V5),
then A-S (negative electrode on the manubrium, as CM5's), then the neighbours V4 and V6 (ours). A record with none of
them is left out and named. Headers read on PhysioNet (12 Dec 2026): s30701 names E-S, A-S, A-I (A-S runs); s30661
V4, V3, II (V4 runs); s20011 ML2, MV2 and s20041 "ECG" twice (both left out).

What runs: carry_recheck_eval.record_job, now_p only
-----------------------------------------------------
now_p is the app today as gap_search_eval.py and prob_search_eval.py ran it (their 91.68 a day on Icentia11k): the
gate as deployed, leads on, the beat model check, the P-wave check, each record's template and P wave learnt once at
patch-on; the labelled alerts judged by judge_local (REAL or UNSURE); PAUSES_PER_RECORD true pauses built into every
record and measured as carry_final_eval.py measures them (clean when every leftover is under 0.15 mV). The beat model
check of these runs leaves tachycardia untouched (beat_check_eval.py), so tachycardia is counted as it was before
BEAT_CHECK_TACHY (10 Dec 2026), as in the 91.7 and EDB's 3.7: it is reported apart, not judged.

The reading (fixed before running)
-----------------------------------
A. Small signal: the records with a patch-on QRS under 0.5 mV (config SMALL_QRS_MV, ANSI/AAMI EC13's lower bound),
   their share of every record run, with its 95% Wilson interval, beside Icentia11k's 67 of 300 (22.3%).
   Fewer than Icentia11k when the interval's top is under 22.3%; else not shown fewer.
B. The aim asked for (11 Dec 2026), 2 to 3 false alerts a day (AIM = 3, as false_by_size.py): false bradycardia and
   pause alerts a day with the beat model check (families brady and absence), with a 95% interval, subjects resampled
   BOOT_N times (BOOT_SEED). At the aim when the interval's top is AIM or under; above the aim when its bottom is over
   AIM; else not decided. The aim is for every alert together, and tachycardia here is before BEAT_CHECK_TACHY (0.63
   a day after it on the new Icentia11k patients, tachy_check_eval.py): at the aim here is needed for the aim, not
   enough.
C. Safety, reported: the labelled alerts judge_local calls REAL that now_p does not catch, named; and the clean
   built pauses now_p alerts on.
Judged only on every train and val record (no --records). A record that cannot be run is named and left out of the
sums; it does not stop the reading. A quick look prints the same lines, marked not judged.

Reported, not judged: the false alerts by family (ours alone and with the check), by patch-on QRS band (under 0.5,
0.5 to 0.75, 0.75 to 1, 1 mV or more, no template: display bands; the first edge is EC13's, the others only
display), and by lead; the heart rate within EC13; the labelled alerts; the 10 worst records; the records left out
and why; templates and P waves learnt.

Expected answer (written 12 Dec 2026, before any run; ours)
------------------------------------------------------------
  - About 18 to 50 of the 78 train and val records have a lead of LEADS: the 18 three-lead records (s30...) are all
    out of the test split and likely all have one, as the two read do; many two-lead records name no lead near
    CM5, as s20011 and s20041 do.
  - A: 0 to 10% of the records under 0.5 mV, the interval's top under 22.3%: fewer small signals than Icentia11k.
  - B: 1 to 8 false bradycardia and pause alerts a day, mostly pauses (EDB: 3.1 pause, 0.5 brady): likely not
    decided against the aim.
  - C: every REAL labelled alert caught; now_p alerts on 95% or more of the clean built pauses.

A whole 24 h record is read at once (about 0.5 GB for three leads), so 3 workers by default. Writes
checkpoints/ltstdb_eval/ltstdb_eval.json (--out). The test split is never fetched and never read.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import threading
import time
from collections import Counter, defaultdict
from contextlib import contextmanager
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import beat_check_eval as BC  # noqa: E402
import beat_check_more as BM  # noqa: E402
import carry_final_eval as CFIN  # noqa: E402
import carry_recheck_eval as G  # noqa: E402
import template_guard_eval as TG  # noqa: E402

from munji_ai.data import registry as REG  # noqa: E402

DS = TAG = "ltstdb"
SLUG, VERSION = "ltstdb", "1.0.0"
RECORDS = (                                                # PhysioNet's RECORDS file for LTSTDB 1.0.0: 86
    "s20011", "s20021", "s20031", "s20041", "s20051", "s20061", "s20071", "s20081", "s20091", "s20101", "s20111",
    "s20121", "s20131", "s20141", "s20151", "s20161", "s20171", "s20181", "s20191", "s20201", "s20211", "s20221",
    "s20231", "s20241", "s20251", "s20261", "s20271", "s20272", "s20273", "s20274", "s20281", "s20291", "s20301",
    "s20311", "s20321", "s20331", "s20341", "s20351", "s20361", "s20371", "s20381", "s20391", "s20401", "s20411",
    "s20421", "s20431", "s20441", "s20451", "s20461", "s20471", "s20481", "s20491", "s20501", "s20511", "s20521",
    "s20531", "s20541", "s20551", "s20561", "s20571", "s20581", "s20591", "s20601", "s20611", "s20621", "s20631",
    "s20641", "s20651", "s30661", "s30671", "s30681", "s30691", "s30701", "s30711", "s30721", "s30731", "s30732",
    "s30741", "s30742", "s30751", "s30752", "s30761", "s30771", "s30781", "s30791", "s30801")
SUBJECT_RE = r"^(s\d{4})\d$"                               # the record name less its last digit
LEADS = ("CM5", "CC5", "MV5", "V5", "A-S", "V4", "MV4", "V6", "MV6")
FAMS = ("brady", "absence")                                # judged; tachycardia reported apart
BASE, CHECK, OURS = G.BASE, BC.CHECK, BC.OURS              # now_p; beat_check; ours alone
SMALL_QRS_MV = G.SMALL_QRS_MV                              # 0.5 mV: EC13's lower bound
BANDS = ((0.0, SMALL_QRS_MV, f"under {SMALL_QRS_MV:g} mV"), (SMALL_QRS_MV, 0.75, f"{SMALL_QRS_MV:g} to 0.75 mV"),
         (0.75, 1.0, "0.75 to 1 mV"), (1.0, math.inf, "1 mV or more"))
ICENTIA_SMALL = (67, 300)                                  # false_by_size.py, 12 Dec 2026: under 0.5 mV, of all
AIM = 3.0                                                  # false alerts a day: the aim asked for, 2 to 3
BOOT_N, BOOT_SEED = BM.BOOT_N, 20261212
PAUSES_PER_RECORD = 8                                      # gap_search_eval.py's
WORST = 10
PN = f"https://physionet.org/files/{SLUG}/{VERSION}"
FETCH_PARALLEL = 4                                         # records fetched at once
FETCH_TRIES, FETCH_STALL, FETCH_TIMEOUT = 200, 6, 60.0     # tries a file; in a row with no new byte; s a read
FETCH_WAIT, CHUNK, EVERY_MB = 5.0, 1 << 20, 10             # s before a try again; bytes a read; MB a progress line
BYTES = {"212": 1.5, "16": 2.0, "61": 2.0, "80": 1.0, "310": 4.0 / 3.0, "311": 4.0 / 3.0}
OUT = Path("checkpoints/ltstdb_eval")
OUT_FILE = "ltstdb_eval.json"
EXPECTED = ("expected (before the run): A 0 to 10% under 0.5 mV, fewer than Icentia11k; B 1 to 8 a day, mostly "
            "pauses, likely not decided; C every REAL alert caught, 95% or more of the clean built pauses alerted on")


# ------------------------------------------------------------------ the data
def register() -> None:
    """LTSTDB in this process's registry only (the repo's registry file is not changed): no model stage reads it."""
    if DS in REG.REGISTRY:
        return
    REG.REGISTRY[DS] = REG.Dataset(
        key=DS, slug=SLUG, version=VERSION, fs=250, channel=0, role="train", labels="rhythm",
        patient_re=SUBJECT_RE, stages=(), channel_names=LEADS,
        note="Long-Term ST Database: 86 Holter records of 80 subjects, 21 to 24 h; read by ltstdb_eval.py only.")


register()                                                 # at import, so spawned workers have it too


def subject_of(name: str) -> str:
    m = re.match(SUBJECT_RE, name)
    if not m:
        raise ValueError(f"not an LTSTDB record name: {name!r}")
    return m.group(1)


def split_of(name: str) -> str:
    """The project's hashed split of the record's subject."""
    from munji_ai.data import splits as S
    from munji_ai.data.loader import _patient_id

    return S.assign(_patient_id(REG.get(DS), name))


def lead_of(names) -> str | None:
    """The first of LEADS the header names (any case), as the header writes it; None for none."""
    have = {str(n).strip().lower(): str(n).strip() for n in names}
    for want in LEADS:
        if want.lower() in have:
            return have[want.lower()]
    return None


def complete(stem: Path) -> bool:
    """The record's header, its signal file at the size the header gives, and its expert beat labels (.atr)."""
    import wfdb

    stem = Path(stem)
    atr = stem.with_suffix(".atr")
    if not (stem.with_suffix(".hea").exists() and atr.exists() and atr.stat().st_size > 0):
        return False
    try:
        h = wfdb.rdheader(str(stem))
    except Exception:                                      # noqa: BLE001  (a part-written header)
        return False
    need = defaultdict(float)
    for f, fmt in zip(h.file_name or [], h.fmt or []):
        if str(fmt) not in BYTES:
            return False
        need[f] += BYTES[str(fmt)] * (h.sig_len or 0)
    return bool(need) and all((stem.parent / f).exists() and (stem.parent / f).stat().st_size >= math.floor(b)
                              for f, b in need.items())


def download(url: str, dest: Path, tries: int = FETCH_TRIES, stall: int = FETCH_STALL, timeout: float = FETCH_TIMEOUT,
             wait: float = FETCH_WAIT, opener=None, log=None) -> bool:
    """url to dest, a cut connection costing nothing: kept if dest is there; else written to dest.part chunk by chunk,
    each try asking only for the bytes still missing (HTTP Range; a server that sends the whole file again is read from
    the start), so the .part keeps what came, for the next try and the next run; dest when whole. False when PhysioNet
    has no such file (404). BM.Transient after `stall` tries in a row with no new byte, or `tries` in all. A progress
    line each EVERY_MB MB (log)."""
    import http.client
    from urllib.error import HTTPError, URLError
    from urllib.request import Request, urlopen

    dest = Path(dest)
    if dest.exists() and dest.stat().st_size > 0:
        return True
    opener = opener or urlopen
    part = dest.with_name(dest.name + ".part")
    done = part.stat().st_size if part.exists() else 0
    total, err, still, said = None, None, 0, done // (EVERY_MB << 20)
    for _ in range(tries):
        before = done
        headers = {"User-Agent": "munji-ltstdb"}
        if done:
            headers["Range"] = f"bytes={done}-"
        try:
            with opener(Request(url, headers=headers), timeout=timeout) as r:
                if done and getattr(r, "status", 200) != 206:     # Range not honoured: the whole file again
                    done = before = 0
                size = r.headers.get("Content-Range") or ""
                length = r.headers.get("Content-Length")
                if "/" in size and size.rsplit("/", 1)[1].strip().isdigit():
                    total = int(size.rsplit("/", 1)[1])
                elif length is not None:
                    total = done + int(length)
                with open(part, "ab" if done else "wb") as f:
                    while True:
                        b = r.read(CHUNK)
                        if not b:
                            break
                        f.write(b)
                        done += len(b)
                        if log and total and done // (EVERY_MB << 20) > said:
                            said = done // (EVERY_MB << 20)
                            log(f"      {dest.name}: {done / 1e6:.0f} of {total / 1e6:.0f} MB")
            if total is None or done >= total:
                part.replace(dest)
                return True
            err = f"cut at {done} of {total} bytes"
        except HTTPError as e:
            if e.code == 404:
                return False
            if e.code == 416 and part.exists():                  # every byte already in the .part
                part.replace(dest)
                return True
            err = f"HTTPError {e.code}"
        except (URLError, TimeoutError, OSError, http.client.HTTPException) as e:
            err = f"{type(e).__name__}: {str(e)[:80]}"
        still = 0 if done > before else still + 1
        if still >= stall:
            break
        time.sleep(wait * min(still + 1, 6))
    raise BM.Transient(f"{url}: {err} ({done} bytes kept for the next run)")


def fetch(extra: Path, names, get=None, log=print, parallel: int = FETCH_PARALLEL) -> dict:
    """The records named into extra/ltstdb from PhysioNet, `parallel` records at once, each file with download (a cut
    connection goes on where it stopped, in this run or the next): each record's header first; one with no lead of
    LEADS stays at its header (named; nothing more fetched); the others' expert beat labels (.atr) and signal file. A
    record on disk whole is kept. {fetched, present, no_lead {name: its leads}, failed {name: why}}."""
    import wfdb
    from concurrent.futures import ThreadPoolExecutor, as_completed

    say = threading.Lock()

    def said(line):
        with say:
            log(line)

    get = get or (lambda url, to: download(url, to, log=said))
    dest = Path(extra) / DS
    dest.mkdir(parents=True, exist_ok=True)
    names = sorted(names)

    def one(i: int, n: str) -> tuple:
        """(what, detail, line) for one record."""
        stem, at, t0 = dest / n, f"  {i + 1}/{len(names)}  {n}  ", time.time()
        why, lead = "", None
        try:
            if not get(f"{PN}/{n}.hea", dest / f"{n}.hea"):
                why = f"PhysioNet has no {n}.hea"
            else:
                head = wfdb.rdheader(str(stem))
                sig_names = [str(x) for x in (head.sig_name or [])]
                lead = lead_of(sig_names)
                if lead is None:
                    leads = ", ".join(sig_names)
                    return "no_lead", leads, at + f"no lead near CM5 ({leads}): its header only"
                if complete(stem):
                    return "present", None, at + f"already there ({lead})"
                if not get(f"{PN}/{n}.atr", dest / f"{n}.atr"):
                    why = f"PhysioNet has no {n}.atr"
                files = sorted(set(head.file_name or []))
                for f in ([] if why else files):
                    if not get(f"{PN}/{f}", dest / f):
                        why = f"PhysioNet has no {f}"
                        break
                if not why and not complete(stem):
                    why = "not whole after the download"
        except BM.Transient as e:
            why = f"PhysioNet out of reach: {e}"
        except Exception as e:                             # noqa: BLE001  (a broken header: named)
            why = f"{type(e).__name__}: {str(e)[:120]}"
        if why:
            return "failed", why, at + "failed" + (f" ({lead})" if lead else "") + f": {why}"
        mb = sum((dest / f).stat().st_size for f in files) / 1e6
        return "fetched", None, at + f"ok ({lead}): {mb:.0f} MB in {(time.time() - t0) / 60:.1f} min"

    out = {"fetched": [], "present": [], "no_lead": {}, "failed": {}}
    with ThreadPoolExecutor(max_workers=max(1, parallel)) as ex:
        jobs = {ex.submit(one, i, n): n for i, n in enumerate(names)}
        for job in as_completed(jobs):
            n = jobs[job]
            what, detail, line = job.result()
            if what in ("no_lead", "failed"):
                out[what][n] = detail
            else:
                out[what].append(n)
            said(line)
    out["fetched"].sort()
    out["present"].sort()
    return out


def plan(extra: Path, names=RECORDS, seen=frozenset()) -> tuple:
    """(runs [(name, lead)], left out {name: why}, test records): the test split counted and never read; then the
    records of a subject in a beat cache, with no lead of LEADS (by the header), or not on disk whole, named."""
    import wfdb
    from munji_ai.data.loader import _patient_id

    runs, left, test = [], {}, 0
    for n in sorted(names):
        if split_of(n) == "test":
            test += 1
            continue
        stem = Path(extra) / DS / n
        if _patient_id(REG.get(DS), n) in seen:
            left[n] = "in a beat cache"
            continue
        try:
            sig_names = [str(s) for s in (wfdb.rdheader(str(stem)).sig_name or [])]
        except Exception:                                  # noqa: BLE001  (no header, or a part-written one)
            left[n] = "not on disk whole"
            continue
        lead = lead_of(sig_names)
        if lead is None:
            left[n] = "no lead near CM5 (" + ", ".join(sig_names) + ")"
        elif not complete(stem):
            left[n] = "not on disk whole"
        else:
            runs.append((n, lead))
    return runs, left, test


# ------------------------------------------------------------------ one record
@contextmanager
def only_now():
    """carry_recheck_eval runs now_p alone, PAUSES_PER_RECORD built pauses a record measured as carry_final_eval
    measures them (clean or not); all put back after, the app's switches too."""
    keep = G.VERSIONS, G.STEPS, G.MARKS, G.PAUSES_PER_RECORD, G.pause_case
    try:
        G.VERSIONS, G.STEPS, G.MARKS = (BASE,), (), ("judge_local", BASE)
        G.PAUSES_PER_RECORD, G.pause_case = PAUSES_PER_RECORD, CFIN.pause_case
        yield
    finally:
        G.VERSIONS, G.STEPS, G.MARKS, G.PAUSES_PER_RECORD, G.pause_case = keep
        TG.restore()


def record_job(job: tuple) -> tuple:
    """One record, now_p alone (only_now): carry_recheck_eval.record_job; its pictures' data dropped, its lead kept."""
    lead, args = job
    with only_now():
        tag, name, out, note = G.record_job(args)
    if out is not None:
        out.pop("strips", None)
        out["lead"] = lead
    return tag, name, out, note


def run_jobs(jobs: list, workers: int, per: dict, notes: list, t0: float) -> None:
    import ltstdb_eval as M                                  # by module name, so spawned workers find it

    if workers <= 1:
        results = map(M.record_job, jobs)
    else:
        import multiprocessing
        from concurrent.futures import ProcessPoolExecutor, as_completed

        ex = ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"))
        results = (f.result() for f in as_completed([ex.submit(M.record_job, j) for j in jobs]))
    for i, (tag, name, r, note) in enumerate(results):
        if r is None:
            notes.append(f"{name}: {note}")
        else:
            per[name] = r
        print(f"  {i + 1}/{len(jobs)}  {tag}/{name}  {time.time() - t0:.0f} s" + (f"  ({note})" if note else ""),
              flush=True)
    if workers > 1:
        ex.shutdown()


# ------------------------------------------------------------------ the counts
def false_of(r: dict, fams=FAMS, c: str = CHECK) -> int:
    f = r[BASE][c]["false"]
    return int(sum(f.get(k, 0) for k in fams))


def per_day(recs, fams=FAMS, c: str = CHECK) -> float:
    recs = list(recs)
    hours = sum(r["hours"] for r in recs)
    return 24.0 * sum(false_of(r, fams, c) for r in recs) / hours if hours > 0 else float("nan")


def rate_interval(per: dict, fams=FAMS, n: int = BOOT_N, seed: int = BOOT_SEED) -> dict:
    """False alerts a day with the check, and its 95% interval: subjects (not records) resampled n times."""
    subs = defaultdict(lambda: [0.0, 0.0])
    for name, r in per.items():
        s = subs[subject_of(name)]
        s[0] += r["hours"]
        s[1] += false_of(r, fams)
    nan = float("nan")
    rows = np.array(list(subs.values()), float).reshape(-1, 2)
    if not len(rows) or rows[:, 0].sum() <= 0:
        return {"per_day": nan, "low": nan, "high": nan, "subjects": len(rows)}
    idx = np.random.default_rng(seed).integers(0, len(rows), (n, len(rows)))
    hours, false = rows[idx, 0].sum(1), rows[idx, 1].sum(1)
    rates = 24.0 * false[hours > 0] / hours[hours > 0]
    low, high = (np.percentile(rates, [2.5, 97.5]) if len(rates) else (nan, nan))
    return {"per_day": 24.0 * rows[:, 1].sum() / rows[:, 0].sum(), "low": float(low), "high": float(high),
            "subjects": len(rows)}


def wilson(k: int, n: int, z: float = 1.959963984540054) -> tuple:
    """The 95% Wilson interval of k of n."""
    if n <= 0:
        return float("nan"), float("nan")
    p, d = k / n, 1.0 + z * z / n
    c = (p + z * z / (2 * n)) / d
    m = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - m), min(1.0, c + m)


def size_of(r: dict) -> float | None:
    s = r.get("size_mv")
    return float(s) if s is not None and np.isfinite(s) else None


def band_of(size) -> str:
    if size is None:
        return "no template"
    for lo, hi, label in BANDS:
        if lo <= size < hi:
            return label
    return "no template"


def real_missed(recs: dict) -> tuple:
    """([(record, family, t)], REAL labelled alerts): the labelled alerts judge_local calls REAL that now_p, with the
    check, does not catch on the same gap (carry_recheck_eval.matches_local's hits)."""
    missed, real = [], 0
    for name, r in sorted(recs.items()):
        hits = r[BASE][CHECK].get("hits", [])
        for a, h in zip(r["labelled"], hits):
            if a.get("real_new") and a["family"] in FAMS:
                real += 1
                if not h:
                    missed.append((name, a["family"], float(a["t"])))
    return missed, real


def built_pauses(recs: dict) -> dict:
    """The built pauses: how many were built, how many clean, and now_p's alerts on each."""
    rows = [p for r in recs.values() for p in r.get("pauses", []) if p.get("built")]
    clean = [p for p in rows if p.get("clean")]
    return {"built": len(rows), "alerted": sum(bool(p["versions"][BASE]["kind"]) for p in rows),
            "clean": len(clean), "clean_alerted": sum(bool(p["versions"][BASE]["kind"]) for p in clean)}


def fam_text(recs, c: str) -> str:
    fam = sum((Counter(r[BASE][c]["false"]) for r in recs), Counter())
    hours = sum(r["hours"] for r in recs)
    return ", ".join(f"{k} {24.0 * fam.get(k, 0) / hours:.2f}" if hours > 0 else f"{k} -"
                     for k in ("absence", "brady", "tachy"))


# ------------------------------------------------------------------ the lines
def report_lines(recs: dict, left: dict, test: int, notes: list) -> list:
    rs = list(recs.values())
    hours = sum(r["hours"] for r in rs)
    subjects = len({subject_of(n) for n in recs})
    lines = [f"LTSTDB 1.0.0: {len(rs)} records of {subjects} subjects, {hours:.0f} h, one lead each "
             f"({dict(Counter(r['lead'] for r in rs))}); the test split ({test} records) not read; left out "
             f"{len(left)}" + (": " + "; ".join(f"{n} {w}" for n, w in sorted(left.items())) if left else ""),
             f"false alerts a day, ours alone: {fam_text(rs, OURS)}",
             f"false alerts a day with the beat model check: {fam_text(rs, CHECK)}   (tachy: before BEAT_CHECK_TACHY, "
             "reported apart)"]
    n_hr = sum(r[BASE]["hr_n"] for r in rs)
    lab = Counter(a["family"] for r in rs for a in r["labelled"])
    real = Counter(a["family"] for r in rs for a in r["labelled"] if a.get("real_new"))
    unsure = Counter(a["family"] for r in rs for a in r["labelled"] if a.get("unsure"))
    lines.append(f"heart rate within EC13: {sum(r[BASE]['hr_ok'] for r in rs) / n_hr:.4f}" if n_hr else
                 "heart rate within EC13: -")
    lines.append(f"labelled alerts: {dict(lab)}; REAL by judge_local {dict(real)}; UNSURE {dict(unsure)}; templates "
                 f"learnt {sum(bool(r.get('template')) for r in rs)}, P waves "
                 f"{sum(bool((r.get('p_wave') or {}).get('found')) for r in rs)}")
    lines.append("BY PATCH-ON QRS (display bands; the first edge EC13's): false bradycardia and pause alerts a day "
                 "with the check")
    for label in [b[2] for b in BANDS] + ["no template"]:
        grp = [r for r in rs if band_of(size_of(r)) == label]
        if grp:
            lines.append(f"  {label:<14s} {len(grp):3d} records, {sum(r['hours'] for r in grp):6.0f} h: "
                         f"{per_day(grp):6.2f} ({fam_text(grp, CHECK)})")
    lines.append("BY LEAD: records, hours, false bradycardia and pause alerts a day with the check, median patch-on "
                 "QRS")
    for lead in sorted({r["lead"] for r in rs}):
        grp = [r for r in rs if r["lead"] == lead]
        sizes = [s for s in (size_of(r) for r in grp) if s is not None]
        lines.append(f"  {lead:<5s} {len(grp):3d} records, {sum(r['hours'] for r in grp):6.0f} h: {per_day(grp):6.2f}"
                     f"; median QRS " + (f"{np.median(sizes):.2f} mV" if sizes else "-"))
    worst = sorted(((false_of(r), n) for n, r in recs.items() if false_of(r)), reverse=True)[:WORST]
    lines.append("the worst records (false bradycardia and pause alerts with the check): " + ("; ".join(
        f"{n} {f} in {recs[n]['hours']:.1f} h ({recs[n]['lead']}, QRS "
        + (f"{size_of(recs[n]):.2f} mV)" if size_of(recs[n]) is not None else "no template)") for f, n in worst)
        or "none"))
    if notes:
        lines.append("records not run: " + "; ".join(notes))
    lines.append(EXPECTED)
    return lines


def reading(recs: dict, judged: bool) -> tuple:
    """(lines, result): A, B and C (module docstring)."""
    rs = list(recs.values())
    n, k = len(rs), sum(1 for r in rs if size_of(r) is not None and size_of(r) < SMALL_QRS_MV)
    low, high = wilson(k, n)
    ic = ICENTIA_SMALL[0] / ICENTIA_SMALL[1]
    a = bool(n) and high < ic
    lines = [f"A. small signal: {k} of {n} records under {SMALL_QRS_MV:g} mV at patch-on"
             + (f" ({k / n:.1%}, 95% {low:.1%} to {high:.1%})" if n else "")
             + f"; Icentia11k {ICENTIA_SMALL[0]} of {ICENTIA_SMALL[1]} ({ic:.1%}) -> "
             + ("fewer than Icentia11k" if a else "not shown fewer than Icentia11k")]
    ri = rate_interval(recs)
    if not np.isfinite(ri["per_day"]):
        b = "no hours"
    elif ri["high"] <= AIM:
        b = "at the aim"
    elif ri["low"] > AIM:
        b = "above the aim"
    else:
        b = "not decided: the interval holds the aim"
    lines.append(f"B. false bradycardia and pause alerts a day with the beat model check: {ri['per_day']:.2f} (95% "
                 f"{ri['low']:.2f} to {ri['high']:.2f}, {ri['subjects']} subjects resampled); the aim {AIM:g} a "
                 f"day -> {b}")
    missed, real = real_missed(recs)
    bp = built_pauses(recs)
    lines.append(f"C. (reported) REAL labelled alerts now_p does not catch: {len(missed)} of {real}"
                 + (" (" + "; ".join(f"{nm} {f} at {t:.0f} s" for nm, f, t in missed) + ")" if missed else "")
                 + f"; clean built pauses now_p alerts on: {bp['clean_alerted']} of {bp['clean']} ({bp['built']} "
                 f"built, now_p alerts on {bp['alerted']})")
    if not judged:
        lines.append("-> a quick look: not judged")
    return lines, {"A": {"under": k, "records": n, "low": low, "high": high, "fewer": a},
                   "B": dict(ri, verdict=b), "C": {"missed": missed, "real": real, "built": bp}}


# ------------------------------------------------------------------ running
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--extra", type=Path, default=BM.EXTRA, help="where LTSTDB is fetched to (EXTRA/ltstdb)")
    ap.add_argument("--download-only", action="store_true", help="fetch the train and val records, then stop")
    ap.add_argument("--fetch-parallel", type=int, default=FETCH_PARALLEL, help="records fetched at once")
    ap.add_argument("--records", type=int, default=None, help="this many records only: a quick look, not judged")
    ap.add_argument("--cache-dir", type=Path, default=None, help="where the beat caches are (default: config)")
    ap.add_argument("--gate-ckpt", type=Path, default=Path("checkpoints/quality_gate.pt"))
    ap.add_argument("--beat-ckpt", type=Path, default=BC.BEAT_CKPT)
    ap.add_argument("--workers", type=int, default=max(1, min(3, (os.cpu_count() or 2) - 1)))
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args(argv)
    t0 = time.time()
    wanted = [n for n in RECORDS if split_of(n) != "test"]
    if a.download_only:
        print(f"  LTSTDB: {len(wanted)} train and val records of {len(RECORDS)} into {a.extra / DS} (the test split "
              f"is not fetched)", flush=True)
        got = fetch(a.extra, wanted, parallel=a.fetch_parallel)
        print(f"  with a lead near CM5: fetched {len(got['fetched'])}, already there {len(got['present'])}; no lead "
              f"near CM5 {len(got['no_lead'])} (their headers only); failed {len(got['failed'])}"
              + ("; run the same command again: it goes on where it stopped, nothing fetched is lost"
                 if got["failed"] else ""), flush=True)
        return 1 if got["failed"] else 0
    seen, _ = BM.cached_patients(a.cache_dir)
    runs, left, test = plan(a.extra, RECORDS, seen)
    judged = a.records is None
    missing = [n for n, why in left.items() if why == "not on disk whole"]
    if judged and missing:
        print(f"{len(missing)} of the {len(wanted)} train and val records are not on disk whole. Once:\n"
              "  python experiments/ltstdb_eval.py --download-only")
        return 1
    if not runs:
        print(f"no LTSTDB record to run under {a.extra / DS}. Once:\n  python experiments/ltstdb_eval.py "
              "--download-only")
        return 1
    for p, what in ((a.gate_ckpt, "quality gate"), (a.beat_ckpt, "beat model")):
        if not p.exists():
            print(f"no {what} at {p}")
            return 1
    if a.records is not None:
        runs = runs[:max(0, a.records)]
    if a.workers > 1:
        os.environ.setdefault("OMP_NUM_THREADS", "1")
    print(f"  LTSTDB: {len(runs)} records to run ({dict(Counter(lead for _, lead in runs))}); left out {len(left)}; "
          f"the test split ({test} records) not read; {a.workers} workers; {BASE} only", flush=True)
    jobs = [(lead, (TAG, DS, n, a.extra, a.gate_ckpt, a.beat_ckpt, i, True)) for i, (n, lead) in enumerate(runs)]
    recs, notes = {}, []
    run_jobs(jobs, a.workers, recs, notes, t0)
    lines = report_lines(recs, left, test, notes)
    rlines, res = reading(recs, judged)
    print("\nLTSTDB: THE APP TODAY (now_p) ON A LEAD NEAR CM5, 24 h HOLTER RECORDS\n"
          + "\n".join(lines + [""] + rlines))
    a.out.mkdir(parents=True, exist_ok=True)
    path = a.out / OUT_FILE
    path.write_text(json.dumps({"lines": lines + rlines, "reading": res, "judged": judged, "version": BASE,
                                "leads": LEADS, "records": recs, "left_out": left, "test_records": test,
                                "notes": notes, "beat_ckpt": str(a.beat_ckpt)}, indent=1, default=float))
    print(f"\n{time.time() - t0:.0f} s; results in {path}. The test split was not fetched or read.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
