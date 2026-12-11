"""The sustained tachycardia alert (rate_engine: 180 bpm or more held 30 s, warning) on the fast rhythms a
cardiologist labelled in SHDB-AF (PhysioNet shdb-af 1.0.1: 24 h Holter recordings of AF patients), fetched in two
steps so that only the fast stretches are downloaded, not the 8.3 GB.

    caffeinate -i python experiments/shdb_tachy_eval.py                  # step 1, then step 2 if it found enough
    caffeinate -i python experiments/shdb_tachy_eval.py --count-only     # step 1 only
    python experiments/shdb_tachy_eval.py --records 5                    # a quick look, not judged

Why. tachy_rules_eval.py could not judge its bar T: 10 REAL labelled tachycardia alerts in the records the models did
not learn from, fewer than the 20 it needs (9 matched). SHDB-AF is new to every model here (not in data/registry.py),
and AF with a fast ventricular rate is what it holds.

Step 1, the annotation files only (.hea, .atr, .qrs: a few hundred KB a recording). Over each whole recording, the
rules and decision layer that make the labelled alerts in every earlier run (carry_recheck_eval.version_run's, on the
beats: eval_rules_holter.reference_report) are run on the recording's beats, before the first beat, after the last
and gaps over 15 s left out as rate_alert_why.load leaves them (the signal's dropouts are read in step 2). Each
labelled tachycardia alert is kept with the experts' rhythm over the run that set it off (the fastest run of 30 s,
NOTIFY_SUSTAIN_SEC, in its window, as rate_engine.held_rates_for finds it), over the run's fast part: its beat to beat
intervals at 180 bpm or faster. The rule trims a run's slowest intervals, so it can fire 20 s into a fast rhythm, the
run's first seconds slow; the fast part is what the label is held against. The alert is FAST, a CANDIDATE, when at
least half of that part (FAST_SHARE) lies in a fast label (AFIB, AFL, AT, PAT or NOD); one mostly in N (everything
else, sinus rhythm among it) is counted apart. With fewer than MIN_REAL (20) candidates the run stops there: step 2
could not judge T either.

Step 2, the fast stretches only: for each candidate, the lead ECG1 (modified CC5, the nearest to the patch's CM5) from
PRE_SEC (600 s) before its window to POST_SEC (120 s) after it, the stretches of one recording merged, read from
PhysioNet by byte range. Each stretch is run as tachy_rules_eval.record_job runs a record: the app today (now_p: the
gate as deployed, leads on, the beat model check, the P-wave check; P wave, QRS template and patch-on QRS size learnt
at the stretch's start, as at a patch-on 10 min before), and the labelled alerts on the recording's beats, the
signal's dropouts left out too. A labelled alert is REAL when size05_real_eval.is_real calls it real (its beats are
visible and the detector finds no beats they lack) AND it is FAST; matched when the app sends a tachycardia
alert within 30 s of it (eval_rules_holter.MATCH_SEC). One within 30 s of its stretch's end is left out: the app had
no time to match it.

The data (fixed before running): every SHDB-AF recording with an .atr, but
    the test split: a recording whose patient (shdbaf:<Subject_ID>, AdditionalData.csv, metadata only) splits.assign
        puts in test is never fetched. train and val are both unseen here: no model learnt from SHDB-AF;
    016 and 030: duplicates, by PhysioNet's release notes.

The beats are not an expert's. SHDB-AF's beats (.qrs) are epltd's (Pan and Tompkins), not reviewed; only the rhythm
labels are a cardiologist's. So a labelled alert here is our rule on a detector's beats inside an expert's fast rhythm:
a detector that counts T waves at a fast rate makes a labelled alert the app is right not to send, and a miss may be
the reference's. Every miss is drawn, the recording's beats and the app's marked, to be looked at.

Pass (fixed before running), with the beat model check:
    A. every stretch was read and ran, and the beat model without an error;
    T. of the REAL labelled tachycardia alerts, the app matches at least MIN_CAUGHT (90%), tachy_rules_eval.py's bar.
       Judged with MIN_REAL (20) of them or more; with fewer, reported, not judged.
    T is not judged when A fails. T passes: its figures go to the docs. T fails: the misses (recording and time, kept
    in the results, drawn) are looked at for their cause; nothing in the app changes without approval.

Expected, written before the run: step 1 finds 20 candidates or more: LTAFDB's 70 train and val AF recordings, about
as long, gave 26 REAL labelled alerts. T passes, as LTAFDB did (9 of 10 in its val split, 16 of 16 in train); misses,
if any, in fast irregular AF, where one detector or the other misses or double counts beats.

Reported, not judged: T without the beat model check; by rhythm label and by split; the patients (alerts of one patient
are not independent, so the Wilson interval is narrower than it should be); paced recordings (PPM_on_Holter) apart;
labelled alerts not REAL and why; the app's false alerts in the stretches (chosen stretches, not daily life: no bar).

Fetches into data/beat_check_extra/shdbaf (--extra); writes checkpoints/shdb_tachy/ (--out): COUNT_FILE (step 1),
OUT_FILE (step 2) and the pictures.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import beat_check_eval as BC  # noqa: E402
import beat_check_more as BM  # noqa: E402
import carry_fix_eval as CF  # noqa: E402
import carry_recheck_eval as G  # noqa: E402
import rate_vote_eval as V  # noqa: E402
import tachy_rules_eval as TR  # noqa: E402

from munji_ai import config as C  # noqa: E402

FS = C.TARGET_FS
OURS, CHECK = BC.OURS, BC.CHECK
BASE, FAMILY = TR.BASE, TR.FAMILY                          # the app today; the tachycardia alerts
DATASET = "shdbaf"                                         # the patient key, shdbaf:<Subject_ID> (slug, no hyphen)
PN_DIR = "shdb-af/1.0.1"
URL = f"https://physionet.org/files/{PN_DIR}/"
DUPLICATES = ("016", "030")                                # PhysioNet's release notes: duplicates
FAST = ("AFIB", "AFL", "AT", "PAT", "NOD")                 # SHDB-AF's fast rhythm labels; N is everything else
FAST_SHARE = 0.5                                           # FAST: this share of a run's fast part in a fast label
LEAD = "ECG1"                                              # modified CC5
PRE_SEC = 600.0                                            # fetched before a candidate's window
POST_SEC = 120.0                                           # and after it
MIN_CAUGHT = TR.MIN_CAUGHT                                 # bar T (docstring)
MIN_REAL = TR.MIN_REAL
N_CAUGHT_DRAWN = 6                                         # matched alerts drawn beside every miss
PER_PAGE, MAX_PAGES = 6, 10
READER = None                                              # wfdb.rdrecord unless set (the tests)
NET = "PhysioNet could not be reached ({}). What was fetched is kept; run the same command again."
OUT = Path("checkpoints/shdb_tachy")
COUNT_FILE = "shdb_tachy_count.json"
OUT_FILE = "shdb_tachy_eval.json"


# ------------------------------------------------------------------ the recordings
def _number(v) -> str:
    """A CSV value as text, a whole number without its decimals ('1.0' -> '1')."""
    v = str(v or "").strip()
    return str(int(float(v))) if re.fullmatch(r"\d+(\.0+)?", v) else v


def _yes(v) -> bool:
    return str(v or "").strip().lower() in ("1", "1.0", "yes", "y", "true", "t")


def _no(v) -> bool:
    return str(v or "").strip().lower() in ("0", "0.0", "no", "n", "false", "f")


def record_list(path: Path) -> list:
    """The record names in a RECORDS file."""
    return [ln.strip() for ln in path.read_text().splitlines() if ln.strip()]


def subjects(path: Path) -> dict:
    """{record: {"subject", "annotated", "paced"}} from AdditionalData.csv. The columns are found by name: Subject_ID
    and Data_ID (or Study ID and UID); ValueError when they are not there."""
    data = path.read_bytes()
    text = None
    for enc in ("utf-8-sig", "cp932"):
        try:
            text = data.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    rows = list(csv.DictReader(io.StringIO(text if text is not None else data.decode("latin-1"))))
    if not rows:
        raise ValueError("no rows")
    col = {re.sub(r"[^a-z0-9]", "", k.lower()): k for k in rows[0] if k}
    subj = next((col[k] for k in ("subjectid", "studyid") if k in col), None)
    rec = next((col[k] for k in ("dataid", "uid") if k in col), None)
    if subj is None or rec is None:
        raise ValueError(f"no Subject_ID or Data_ID among {list(rows[0])}")
    ann, ppm = col.get("annotated"), col.get("ppmonholter")
    out = {}
    for r in rows:
        name = _number(r.get(rec))
        if not name:
            continue
        out[f"{int(name):03d}" if name.isdigit() else name] = {
            "subject": _number(r.get(subj)), "annotated": str(r.get(ann) or "").strip() if ann else "",
            "paced": _yes(r.get(ppm)) if ppm else False}
    return out


def plan(names: list, meta: dict, limit: int | None = None) -> tuple:
    """({record: {"subject", "split", "paced"}}, left out {why: how many}): the recordings to fetch. Duplicates, those
    AdditionalData.csv does not hold or calls not annotated, and the test split are left out, never fetched."""
    from munji_ai.data import splits as S

    keep, left = {}, Counter()
    for n in names:
        m = meta.get(n)
        if n in DUPLICATES:
            left["duplicate (016, 030)"] += 1
        elif m is None or not m["subject"]:
            left["not in AdditionalData.csv"] += 1
        elif _no(m["annotated"]):
            left["not annotated"] += 1
        else:
            split = S.assign(f"{DATASET}:{m['subject']}")
            if split == "test":
                left["test split"] += 1
            else:
                keep[n] = {"subject": m["subject"], "split": split, "paced": bool(m["paced"])}
    if limit is not None:
        keep = dict(list(keep.items())[:limit])
    return keep, dict(left)


def fetch_annotations(name: str, folder: Path) -> str:
    """'' when the recording's header, rhythm labels and beats are on disk; else why it is left out (no .atr: not
    labelled; its beats are then not fetched). BM.Transient when PhysioNet cannot be reached."""
    for ext, why in (("hea", "no header"), ("atr", "no rhythm labels (.atr)"), ("qrs", "no beats (.qrs)")):
        if not BM._get(URL + f"{name}.{ext}", folder / f"{name}.{ext}"):
            return why
    return ""


def fetch_all(keep: dict, folder: Path, log=print) -> dict:
    """{record: why} for the recordings fetch_annotations left out; BM.FETCH_BATCH fetched at a time."""
    from concurrent.futures import ThreadPoolExecutor

    why = {}
    with ThreadPoolExecutor(max_workers=BM.FETCH_BATCH) as ex:
        for i, (n, w) in enumerate(zip(keep, ex.map(lambda n: fetch_annotations(n, folder), keep))):
            if w:
                why[n] = w
            if (i + 1) % 10 == 0 or i + 1 == len(keep):
                log(f"  annotation files: {i + 1}/{len(keep)}", flush=True)
    return why


# ------------------------------------------------------------------ labels and beats
def beats_of(ann) -> np.ndarray:
    """An annotation's beats (eval_rules_holter.BEAT_SYMBOLS), sorted samples."""
    from munji_ai.eval.eval_rules_holter import BEAT_SYMBOLS

    keep = np.isin(np.asarray(ann.symbol), list(BEAT_SYMBOLS))
    return np.sort(np.asarray(ann.sample, np.int64)[keep])


def rhythm(ann) -> tuple:
    """(starts, labels): each rhythm label of an .atr (aux note '(AFIB' and the like; one of SHDB-AF's labels
    without its '(' too) and the sample it starts at, in order; each lasts until the next."""
    starts, labels = [], []
    for s, a in zip(ann.sample, ann.aux_note or []):
        a = str(a or "").replace("\x00", "").strip()
        lab = a[1:].strip().upper() if a.startswith("(") else a.upper()
        if lab and (a.startswith("(") or lab in FAST + ("N",)):
            starts.append(int(s))
            labels.append(lab)
    order = np.argsort(np.asarray(starts, np.int64), kind="stable")
    return np.asarray(starts, np.int64)[order], [labels[i] for i in order]


def label_seconds(starts, labels: list, n_in: int, fs: float, a: float, b: float) -> dict:
    """{label: seconds of [a, b) it covers}, a and b in seconds of the recording; 'none' before the first label."""
    out = Counter()
    edges = np.concatenate([np.asarray(starts, float) / fs, [n_in / fs]])
    if a < edges[0]:
        out["none"] += min(b, edges[0]) - a
    first = max(int(np.searchsorted(edges, a, side="right")) - 1, 0)
    for i in range(first, min(int(np.searchsorted(edges, b, side="left")), len(labels))):
        lo, hi = max(a, edges[i]), min(b, edges[i + 1])
        if hi > lo:
            out[labels[i]] += hi - lo
    return {k: float(v) for k, v in out.items()}


def held_run(beats: np.ndarray, s: int, e: int) -> np.ndarray:
    """The beats (samples) of the fastest run of those in [s, e) lasting NOTIFY_SUSTAIN_SEC, as
    rate_engine.held_rates_for finds it (each beat's run the fewest following intervals adding up to it, its rate their
    trimmed mean; the first fastest); all of them when there is none."""
    from munji_ai.rules import rate_engine as R

    b = np.sort(np.asarray(beats, np.int64))
    b = b[(b >= s) & (b < e)]
    rr = np.diff(b) / FS
    cs = np.concatenate([[0.0], np.cumsum(rr)])
    best, out = np.inf, b
    for i in range(rr.size):
        j = int(np.searchsorted(cs, cs[i] + C.NOTIFY_SUSTAIN_SEC, side="left"))
        if j > rr.size:
            break
        m = R._trimmed_mean(np.sort(rr[i:j]), C.RATE_RUN_TRIM)
        if 0 < m < best:
            best, out = m, b[i:j + 1]
    return out


def rhythm_of(starts, labels: list, n_in: int, fs: float, run: np.ndarray) -> dict:
    """The experts' rhythm over a run's fast part, run its beats in seconds of the recording: the seconds of its
    intervals at NOTIFY_TACHY_URGENT_BPM or faster, of those in a fast label, their main label, and whether it is
    FAST (FAST_SHARE of them or more in a fast label)."""
    run = np.asarray(run, float)
    cov = Counter()
    for a, b in zip(run[:-1], run[1:]):
        if b - a <= 60.0 / C.NOTIFY_TACHY_URGENT_BPM:
            cov.update(label_seconds(starts, labels, n_in, fs, a, b))
    part, fast = sum(cov.values()), sum(v for k, v in cov.items() if k in FAST)
    return {"part_sec": round(part, 2), "fast_sec": round(fast, 2), "label": max(cov, key=cov.get) if cov else "none",
            "fast": bool(part > 0 and fast >= FAST_SHARE * part)}


# ------------------------------------------------------------------ step 1: the labelled alerts
def spans(beats: np.ndarray, n: int) -> tuple:
    """(starts, ends), in order and apart: what the labelled alerts leave out without the signal, as
    rate_alert_why.load does: before the first beat, after the last, gaps over patient_size_eval.UNANNOTATED_SEC."""
    import patient_size_eval as PS

    b = np.sort(np.asarray(beats, np.int64))
    if b.size == 0:
        return np.array([0], np.int64), np.array([n], np.int64)
    gap = np.flatnonzero(np.diff(b) / FS > PS.UNANNOTATED_SEC)
    lo = ([0] if b[0] > 0 else []) + [int(b[k]) for k in gap] + ([int(b[-1]) + 1] if b[-1] + 1 < n else [])
    hi = ([int(b[0])] if b[0] > 0 else []) + [int(b[k + 1]) for k in gap] + ([n] if b[-1] + 1 < n else [])
    return np.asarray(lo, np.int64), np.asarray(hi, np.int64)


def skipped(lo: np.ndarray, hi: np.ndarray, starts: np.ndarray, win: int) -> np.ndarray:
    """For each window [s, s + win), whether a span [lo, hi) (in order, apart) overlaps it."""
    starts = np.asarray(starts, np.int64)
    out = np.zeros(starts.size, bool)
    if lo.size == 0:
        return out
    i = np.searchsorted(hi, starts, side="right")         # the first span ending after s
    ok = i < lo.size
    out[ok] = lo[i[ok]] < starts[ok] + win
    return out


def labelled_alerts(beats: np.ndarray, n: int) -> tuple:
    """([time in s], windows read): the tachycardia alerts the rules and decision layer send on the beats over n
    samples, window by window, as carry_recheck_eval.version_run makes its labelled alerts (its dl_ref)."""
    from munji_ai.decision.decision_layer import DecisionConfig, DecisionLayer
    from munji_ai.eval.eval_rules_holter import FAMILY_OF, reference_report
    from munji_ai.rules import rate_engine as R

    win, step = int(C.RULES_WINDOW_SEC * FS), int(C.RULES_STRIDE_SEC * FS)
    starts = np.arange(0, max(n - win + 1, 0), step, dtype=np.int64)
    lo, hi = spans(beats, n)
    skip = skipped(lo, hi, starts, win)
    b = np.sort(np.asarray(beats, np.int64))
    dl = DecisionLayer(DecisionConfig(rate_vote=None))
    out, used = [], 0
    for s, sk in zip(starts.tolist(), skip.tolist()):
        t = (s + win) / FS
        if sk:
            dl.on_rate(t, R.RateReport(), usable=True, lead_off=False, complete=False)
            continue
        used += 1
        r = reference_report(b[np.searchsorted(b, s):np.searchsorted(b, s + win)], s, s + win)
        out += [float(t) for a in dl.on_rate(t, r, usable=True, lead_off=False)
                if a.severity != "info" and FAMILY_OF.get(a.kind) == FAMILY]
    return out, used


def count_job(args: tuple) -> tuple:
    """Step 1 for one recording on disk: its header's rate, length and lead, the hours read, its labels' hours, and
    each labelled tachycardia alert with the experts' rhythm over its window."""
    name, folder, info = args
    try:
        import wfdb

        stem = str(Path(folder) / name)
        hea = wfdb.rdheader(stem)
        fs, n_in = float(hea.fs), int(hea.sig_len)
        names = [str(s).strip().lower() for s in (hea.sig_name or [])]
        lead = names.index(LEAD.lower()) if LEAD.lower() in names else 0
        q = beats_of(wfdb.rdann(stem, "qrs"))
        starts, labels = rhythm(wfdb.rdann(stem, "atr"))
        beats = np.round(q * FS / fs).astype(np.int64)
        V.set_version(BASE)
        times, used = labelled_alerts(beats, int(round(n_in * FS / fs)))
        win = int(C.RULES_WINDOW_SEC * FS)
        runs = [held_run(beats, int(round(t * FS)) - win, int(round(t * FS))) / FS for t in times]
        hours = label_seconds(starts, labels, n_in, fs, 0.0, n_in / fs)
        out = {**info, "fs": fs, "sig_len": n_in, "lead": lead, "lead_name": (hea.sig_name or ["?"])[lead],
               "beats": int(q.size), "hours": used * C.RULES_STRIDE_SEC / 3600.0,
               "label_hours": {k: round(v / 3600.0, 3) for k, v in hours.items()},
               "alerts": [{"t": t, **rhythm_of(starts, labels, n_in, fs, r)} for t, r in zip(times, runs)]}
        return name, out, ""
    except Exception as e:                                       # report, do not stop the run
        return name, None, f"{type(e).__name__}: {e}"
    finally:
        V.restore()


def candidates(rec: dict) -> list:
    """A recording's step 1 alerts that are FAST."""
    return [a for a in rec["alerts"] if a["fast"]]


def count_lines(count: dict, left: dict, why: dict, notes: list) -> tuple:
    """(lines, candidates): step 1's report."""
    recs = list(count.values())
    cand = [(r, a) for r in recs for a in candidates(r)]
    other = [a for r in recs for a in r["alerts"] if not a["fast"]]
    hours = Counter()
    for r in recs:
        hours.update(r["label_hours"])
    lines = [f"recordings left out: {left or 'none'}; not fetched: {dict(Counter(why.values())) or 'none'}; "
             f"not read: {len(notes)}" + (f" ({'; '.join(notes[:3])})" if notes else ""),
             f"read: {len(recs)} recordings of {len({r['subject'] for r in recs})} patients, by split "
             f"{dict(Counter(r['split'] for r in recs))}, {sum(r['hours'] for r in recs):.0f} h; the experts' labels "
             f"(h): {dict((k, round(v, 1)) for k, v in hours.most_common())}",
             f"labelled tachycardia alerts on the recordings' beats: {len(cand) + len(other)}; CANDIDATES (FAST: half "
             f"their run's fast part or more in a fast label): {len(cand)}, by label "
             f"{dict(Counter(a['label'] for _, a in cand))}, by split {dict(Counter(r['split'] for r, _ in cand))}, "
             f"{len({r['subject'] for r, _ in cand})} patients; "
             f"not FAST, apart: {len(other)}, by label {dict(Counter(a['label'] for a in other))}"]
    enough = len(cand) >= MIN_REAL
    lines.append(f"-> {len(cand)} candidates: "
                 + ("step 2" if enough else f"fewer than {MIN_REAL}, SHDB-AF cannot judge T; stop here"))
    return lines, len(cand)


# ------------------------------------------------------------------ step 2: the stretches
def stretches(rec: dict) -> list:
    """[(a, b)]: samples of the recording (its own rate) to fetch around its candidates, PRE_SEC before each window
    to POST_SEC after it, merged."""
    fs, n_in = rec["fs"], rec["sig_len"]
    out = []
    for a, b in sorted((max(0, int((c["t"] - C.RULES_WINDOW_SEC - PRE_SEC) * fs)),
                        min(n_in, int(np.ceil((c["t"] + POST_SEC) * fs)))) for c in candidates(rec)):
        if out and a <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


def _mv(units: str) -> float:
    """The factor from a header's units to mV."""
    u = str(units or "").strip().lower().replace("\u00b5", "u").replace("\u03bc", "u")
    return {"uv": 1e-3, "v": 1e3}.get(u, 1.0)


def stretch_path(folder: Path, name: str, a: int, b: int) -> Path:
    return Path(folder) / "stretches" / f"{name}_{a}_{b}.npz"


def fetch_stretch(name: str, a: int, b: int, lead: int, folder: Path, tries: int = BM.FETCH_TRIES,
                  wait: float = 2.0) -> Path:
    """The lead's samples [a, b) of the recording, read from PhysioNet by byte range and kept (in mV, NaN where the
    recording has none); kept if already there. BM.Transient when PhysioNet cannot be reached."""
    path = stretch_path(folder, name, a, b)
    if path.exists():
        return path
    import wfdb

    reader = READER or wfdb.rdrecord
    err = None
    for k in range(tries):
        try:
            rec = reader(name, pn_dir=PN_DIR, sampfrom=int(a), sampto=int(b), channels=[int(lead)])
            x = np.asarray(rec.p_signal, np.float64)[:, 0] * _mv(rec.units[0])
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(path.stem + ".part.npz")
            np.savez_compressed(tmp, raw=x, fs=float(rec.fs), a=int(a), b=int(b), units=str(rec.units[0]))
            tmp.replace(path)
            return path
        except FileNotFoundError:
            raise
        except Exception as e:                                   # noqa: BLE001
            err = e
            time.sleep(wait * (k + 1))
    raise BM.Transient(f"{name} [{a}, {b}): {type(err).__name__}: {err}")


def missing(raw: np.ndarray, fs: float, n_out: int) -> np.ndarray:
    """eval_rules_holter.missing_mask on samples already read: NaN, and runs of one value unchanged FROZEN_SEC, at
    TARGET_FS (n_out samples)."""
    from munji_ai.eval.eval_rules_holter import FROZEN_SEC

    raw = np.asarray(raw, np.float64)
    miss = np.isnan(raw)
    run = max(2, int(FROZEN_SEC * fs))
    same = np.concatenate([[False], np.diff(raw) == 0])
    edges = np.flatnonzero(np.diff(np.concatenate([[0], same.astype(np.int8), [0]])))
    for lo, hi in zip(edges[::2], edges[1::2]):                # runs of "equal to the one before"
        if hi - lo + 1 >= run:
            miss[max(lo - 1, 0):hi] = True
    pos = np.minimum((np.arange(n_out) * len(raw) / max(n_out, 1)).astype(np.int64), len(raw) - 1)
    return miss[pos]


def stretch_job(args: tuple) -> tuple:
    """One stretch, run as tachy_rules_eval.record_job runs a record: its hours and patch-on QRS size, the beat model's
    errors, its labelled tachycardia alerts (each with the experts' rhythm over its window, REAL or not and why,
    matched with the beat model check and without, the rates held 30 s on the recording's beats and on the app's) and
    the app's false ones, times in seconds of the recording; and a picture's data for each FAST labelled alert."""
    name, a, b, folder, gate_ckpt, beat_ckpt, info = args
    try:
        import wfdb

        import patient_size_eval as PS
        from munji_ai.data import preprocess as pp
        from munji_ai.data import template_pairs as TP
        from munji_ai.eval import eval_rules_holter as H
        from munji_ai.eval.eval_rules_holter import reference_report
        from munji_ai.rules import rate_engine as R

        z = np.load(stretch_path(folder, name, a, b))
        raw, fs = np.asarray(z["raw"], np.float64), float(z["fs"])
        sig = pp.model_path(np.nan_to_num(raw, nan=0.0, posinf=0.0, neginf=0.0), int(round(fs)))
        stem = str(Path(folder) / name)
        q = beats_of(wfdb.rdann(stem, "qrs"))
        q = q[(q >= a) & (q < b)] - a
        beats = np.sort(np.round(q * len(sig) / max(len(raw), 1)).astype(np.int64))
        starts, labels = rhythm(wfdb.rdann(stem, "atr"))
        miss = missing(raw, fs, len(sig))                      # rate_alert_why.load and record_job, on the stretch
        gone = miss | H.outside_annotation(beats, len(sig))
        drop, _ = H.dropout_gaps(beats, gone)
        skip = gone | drop | H.unannotated_mask(beats, len(sig), PS.UNANNOTATED_SEC)
        tpl, wide, pw = CF.learnt(sig, TP.TEMPLATE_SEARCH_SEC)
        size = TP.patient_qrs_mv(wide, FS)
        p5 = BC.RG.gate_blocks(gate_ckpt, sig)
        bm, covered, errors = BC.beat_model_beats(sig, p5, ~miss, BC.segmenter(beat_ckpt))
        V.set_version(BASE)                                      # the app today: no vote, no second search
        run = G.version_run(sig, beats, skip, p5, bm, covered, pw, tpl)
        got = TR.tachy_alerts(sig, beats, run, size)
        seen = [run["ref_seen"][i] for i, (_, fam, _) in enumerate(run["ref"]) if fam == FAMILY]
        win, t0, end = int(C.RULES_WINDOW_SEC * FS), a / fs, len(sig) / FS
        labelled, pictures = [], []
        for lab, s_ in zip(got["labelled"], seen):
            e = int(round(lab["t"] * FS))
            s = max(0, e - win)
            ann = beats[(beats >= s) & (beats < e)] - s
            app = np.asarray([p for p in s_["peaks"] if s <= p < e], np.int64) - s
            ref_bpm = reference_report(ann, 0, e - s).fast_sustained_bpm
            app_bpm = R.held_rates_for(np.diff(app) / FS, C.NOTIFY_SUSTAIN_SEC)[1] if app.size > 1 else float("nan")
            rhy = rhythm_of(starts, labels, info["sig_len"], fs, t0 + held_run(beats, s, e) / FS)
            row = {**lab, "t": t0 + lab["t"], **rhy, "late": bool(lab["t"] > end - H.MATCH_SEC),
                   "ref_bpm": float(ref_bpm), "app_bpm": float(app_bpm)}
            labelled.append(row)
            if row["fast"] and not row["late"]:
                pictures.append({"x": sig[s:e].astype(np.float32), "ann": ann, "app": app, "start": t0 + s / FS,
                                 "row": dict(row, record=name)})
        out = {**info, "record": name, "start_s": t0, "end_s": t0 + len(raw) / fs, "hours": run["used"] *
               C.RULES_STRIDE_SEC / 3600.0, "size_mv": size, "errors": list(errors), "labelled": labelled,
               "false": {c: [t0 + t for t in v] for c, v in got["false"].items()}}
        return f"{name}/{a}", out, pictures, ""
    except Exception as e:                                       # report, do not stop the run
        return f"{name}/{a}", None, [], f"{type(e).__name__}: {e}"
    finally:
        V.restore()


def run_jobs(fn: str, jobs: list, workers: int, log=print) -> list:
    """[result] of this module's job fn over jobs (in workers processes), in the order they end."""
    import shdb_tachy_eval as M                                # by module name, so spawned workers find it

    job, t0 = getattr(M, fn), time.time()
    if workers <= 1:
        results = map(job, jobs)
    else:
        import multiprocessing
        from concurrent.futures import ProcessPoolExecutor, as_completed

        ex = ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"))
        results = (f.result() for f in as_completed([ex.submit(job, j) for j in jobs]))
    out = []
    for i, r in enumerate(results):
        out.append(r)
        log(f"  {i + 1}/{len(jobs)}  {r[0]}  {time.time() - t0:.0f} s" + (f"  ({r[-1]})" if r[-1] else ""), flush=True)
    if workers > 1:
        ex.shutdown()
    return out


# ------------------------------------------------------------------ the verdict
def entries(per: dict) -> list:
    """Every labelled tachycardia alert of the stretches, with its recording's patient, split and pacing."""
    return [{**a, "record": r["record"], "subject": r["subject"], "split": r["split"], "paced": r["paced"]}
            for _, r in sorted(per.items()) for a in r["labelled"]]


def is_real(a: dict) -> bool:
    """REAL for bar T: size05_real_eval.is_real's, and FAST."""
    return bool(a["real"]) and bool(a["fast"])


def _hms(t: float) -> str:
    h, r = divmod(int(t), 3600)
    return f"{h:02d}:{r // 60:02d}:{r % 60:02d}"


def verdict(per: dict, judged: bool, notes: list) -> tuple:
    """(lines, passed): bar A and bar T; passed {T: True, False or None when not judged}."""
    lab = entries(per)
    late = [a for a in lab if a["late"]]
    lab = [a for a in lab if not a["late"]]
    real = [a for a in lab if is_real(a)]
    hours = sum(r["hours"] for r in per.values())
    lines = [f"(reported) {len(per)} stretches of {len({r['record'] for r in per.values()})} recordings, "
             f"{len({r['subject'] for r in per.values()})} patients, {hours:.1f} h. Labelled tachycardia alerts "
             f"{len(lab)}: FAST and REAL {len(real)}; FAST, not REAL "
             f"{dict(Counter(a['why'] for a in lab if a['fast'] and not a['real'])) or 'none'}; "
             f"not FAST {dict(Counter(a['label'] for a in lab if not a['fast'])) or 'none'}; too near a "
             f"stretch's end, left out: {len(late)}"]
    for what, key in (("label", "label"), ("split", "split")):
        for v in sorted({a[key] for a in real}):
            some = [a for a in real if a[key] == v]
            lines.append(f"  {what} {v}: REAL matched {TR.share(sum(a[CHECK] for a in some), len(some))}")
    lines.append(f"  without the beat model check: {TR.share(sum(a[OURS] for a in real), len(real))}")
    paced = [a for a in real if a["paced"]]
    lines.append(f"  paced recordings (PPM_on_Holter): {TR.share(sum(a[CHECK] for a in paced), len(paced))}")
    pats = Counter(a["subject"] for a in real)
    whole = sum(all(a[CHECK] for a in real if a["subject"] == p) for p in pats)
    lines.append(f"  patients with REAL alerts: {len(pats)} (most from one: {max(pats.values()) if pats else 0}); "
                 f"every one matched in {whole} of them")
    false = sum(len(r["false"][CHECK]) for r in per.values())
    lines.append(f"  the app's false tachycardia alerts in the stretches (chosen, not daily life; no bar): {false} in "
                 f"{hours:.1f} h, without the check {sum(len(r['false'][OURS]) for r in per.values())}")
    for a in [a for a in real if not a[CHECK]]:
        lines.append(f"  MISSED {a['record']} at {_hms(a['t'])} ({a['split']}): {a['label']}, {a['fast_sec']:.0f} of "
                     f"{a['part_sec']:.0f} s fast in a fast label; held 30 s on the recording's beats "
                     f"{a['ref_bpm']:.0f} bpm, on the app's {a['app_bpm']:.0f}")
    errors = sum(len(r["errors"]) for r in per.values()) + len(notes)
    why_t = ("a quick look" if not judged else "A failed" if errors else f"fewer than {MIN_REAL} REAL"
             if len(real) < MIN_REAL else "")
    caught = sum(a[CHECK] for a in real)
    t_ok = None if why_t else bool(caught >= MIN_CAUGHT * len(real))
    lines.append(f"A. stretches not read or run, and the beat model's errors: {errors}"
                 + ("   ok" if not errors else "   FAILED") + (f" ({'; '.join(notes[:3])})" if notes else ""))
    word = f"not judged ({why_t})" if why_t else "ok" if t_ok else "MISSED"
    lines.append(f"T. REAL labelled tachycardia alerts matched, with the beat model check: "
                 f"{TR.share(caught, len(real))}; at least {100 * MIN_CAUGHT:.0f}%   {word}")
    lines.append("-> T passes" if t_ok else "-> T not judged" if t_ok is None else
                 "-> T fails: the misses are kept in the results and drawn, for a look at their cause; nothing in "
                 "the app changes without approval")
    return lines, {"T": t_ok}


# ------------------------------------------------------------------ the pictures
def chosen(pictures: list) -> list:
    """Every REAL miss, then the first N_CAUGHT_DRAWN REAL matched alerts, then the FAST ones not REAL, by time."""
    order = sorted(pictures, key=lambda p: (p["row"]["record"], p["row"]["t"]))
    miss = [p for p in order if is_real(p["row"]) and not p["row"][CHECK]]
    hit = [p for p in order if is_real(p["row"]) and p["row"][CHECK]][:N_CAUGHT_DRAWN]
    rest = [p for p in order if not is_real(p["row"])][:N_CAUGHT_DRAWN]
    return miss + hit + rest


def draw(pictures: list, out: Path) -> list:
    """PER_PAGE windows to a file (at most MAX_PAGES): each labelled alert's 40 s window and a close-up of its middle
    6 s; the recording's beats under the trace, the app's above it."""
    pictures = chosen(pictures)
    if not pictures:
        return []
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    colours = {"trace": "#333333", "ann": "#0072B2", "app": "#E69F00"}
    out.mkdir(parents=True, exist_ok=True)
    files = []
    for page in range(0, min(len(pictures), PER_PAGE * MAX_PAGES), PER_PAGE):
        part = pictures[page:page + PER_PAGE]
        fig, axes = plt.subplots(len(part), 2, figsize=(15, 2.6 * len(part) + 0.7), squeeze=False,
                                 gridspec_kw={"width_ratios": [3, 1]})
        for row, p in zip(axes, part):
            x, r = np.asarray(p["x"], float), p["row"]
            mid = len(x) // 2
            for ax, (lo, hi) in zip(row, ((0, len(x)), (max(0, mid - 3 * FS), min(len(x), mid + 3 * FS)))):
                k = np.arange(lo, hi)
                ax.plot(p["start"] + k / FS, x[lo:hi], color=colours["trace"], lw=0.7)
                top, bot = float(np.max(x[lo:hi])), float(np.min(x[lo:hi]))
                h = max(top - bot, 1e-6)
                for key, y0 in (("ann", bot - 0.12 * h), ("app", top + 0.04 * h)):
                    m = np.asarray(p[key], float)
                    m = m[(m >= lo) & (m < hi)]
                    ax.vlines(p["start"] + m / FS, y0, y0 + 0.08 * h, color=colours[key], lw=1.4)
                ax.set_ylim(bot - 0.2 * h, top + 0.2 * h)
                ax.set_ylabel("mV", fontsize=8)
                ax.tick_params(labelsize=7)
            state = ("MISSED" if not r[CHECK] else "matched") + ("" if is_real(r) else f", not REAL ({r['why']})")
            row[0].set_title(f"{r['record']} at {_hms(r['t'])}: {r['label']}, {r['fast_sec']:.0f} of "
                             f"{r['part_sec']:.0f} s fast in a fast label; held 30 s {r['ref_bpm']:.0f} bpm on the "
                             f"recording's beats, {r['app_bpm']:.0f} on the app's; {state}", fontsize=8, loc="left")
            row[1].set_title("the middle 6 s", fontsize=8, loc="left")
        for ax in axes[-1]:
            ax.set_xlabel("s in the recording", fontsize=8)
        fig.legend([Line2D([], [], color=colours[k], lw=2) for k in ("ann", "app")],
                   ["the recording's beats (epltd, not reviewed)", "the app's beats"], loc="upper right", fontsize=8,
                   ncol=2, frameon=False)
        fig.tight_layout(rect=(0, 0, 1, 0.97))
        path = out / f"shdb_tachy_{page // PER_PAGE + 1}.png"
        fig.savefig(path, dpi=110)
        plt.close(fig)
        files.append(str(path))
    return files


# ------------------------------------------------------------------ running
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--extra", type=Path, default=BM.EXTRA, help="where SHDB-AF's files are fetched (under shdbaf/)")
    ap.add_argument("--gate-ckpt", type=Path, default=Path("checkpoints/quality_gate.pt"))
    ap.add_argument("--beat-ckpt", type=Path, default=BC.BEAT_CKPT)
    ap.add_argument("--records", type=int, default=None, help="the first N recordings only: a quick look, not judged")
    ap.add_argument("--count-only", action="store_true", help="step 1 only: the annotation files and the count")
    ap.add_argument("--workers", type=int, default=max(1, min(4, (os.cpu_count() or 2) - 1)))
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args(argv)

    folder = a.extra / DATASET
    folder.mkdir(parents=True, exist_ok=True)
    judged = a.records is None
    t0 = time.time()
    if not a.count_only:
        for p, what in ((a.gate_ckpt, "quality gate"), (a.beat_ckpt, "beat model")):
            if not p.exists():
                print(f"no {what} at {p}")
                return 1
    try:
        if not BM._get(URL + "AdditionalData.csv", folder / "AdditionalData.csv"):
            print(f"PhysioNet has no AdditionalData.csv in {PN_DIR}")
            return 1
        meta = subjects(folder / "AdditionalData.csv")
        names = record_list(folder / "RECORDS") if BM._get(URL + "RECORDS", folder / "RECORDS") else sorted(meta)
        keep, left = plan(names, meta, a.records)
        print(f"  SHDB-AF: {len(names)} recordings; to fetch {len(keep)}; left out {left or 'none'}", flush=True)
        why = fetch_all(keep, folder)
    except BM.Transient as e:
        print(NET.format(e))
        return 1
    except ValueError as e:
        print(f"AdditionalData.csv could not be read: {e}")
        return 1
    if a.workers > 1:
        os.environ.setdefault("OMP_NUM_THREADS", "1")
    count, notes1 = {}, []
    print("step 1: the labelled tachycardia alerts on each recording's beats", flush=True)
    for name, r, note in run_jobs("count_job", [(n, folder, keep[n]) for n in keep if n not in why], a.workers):
        if r is None:
            notes1.append(f"{name}: {note}")
        else:
            count[name] = r
    lines1, n_cand = count_lines(count, left, why, notes1)
    print("\nSTEP 1: THE COUNT\n" + "\n".join(lines1), flush=True)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / COUNT_FILE).write_text(json.dumps({"lines": lines1, "candidates": n_cand, "left": left, "not_fetched":
                                                why, "notes": notes1, "records": count}, indent=1, default=float))
    if a.count_only or (judged and n_cand < MIN_REAL):
        print(f"\n{time.time() - t0:.0f} s; the count in {a.out / COUNT_FILE}", flush=True)
        return 0
    todo = [(n, s, e) for n in sorted(count) for s, e in stretches(count[n])]
    print(f"\nstep 2: {len(todo)} stretches, {sum((e - s) / count[n]['fs'] for n, s, e in todo) / 3600:.1f} h",
          flush=True)
    notes = []
    try:
        for i, (n, s, e) in enumerate(todo):
            fetch_stretch(n, s, e, count[n]["lead"], folder)
            if (i + 1) % 10 == 0 or i + 1 == len(todo):
                print(f"  stretches fetched: {i + 1}/{len(todo)}", flush=True)
    except BM.Transient as e:
        print(NET.format(e))
        return 1
    info = {n: {k: count[n][k] for k in ("subject", "split", "paced", "sig_len")} for n in count}
    jobs = [(n, s, e, folder, a.gate_ckpt, a.beat_ckpt, info[n]) for n, s, e in todo]
    per, pictures = {}, []
    for key, r, pics, note in run_jobs("stretch_job", jobs, a.workers):
        if r is None:
            notes.append(f"{key}: {note}")
        else:
            per[key] = r
            pictures += pics
    lines, passed = verdict(per, judged, notes)
    print("\nSTEP 2: THE SUSTAINED TACHYCARDIA ALERT ON SHDB-AF'S FAST RHYTHMS\n" + "\n".join(lines), flush=True)
    files = draw(pictures, a.out)
    path = a.out / OUT_FILE
    path.write_text(json.dumps({"lines": lines, "passed": passed, "judged": judged, "beat_ckpt": str(a.beat_ckpt),
                                "count": lines1, "stretches": per, "notes": notes, "pictures": files}, indent=1,
                               default=float))
    print(f"\n{time.time() - t0:.0f} s; results in {path}" + (f"; pictures: {len(files)} in {a.out}" if files else ""),
          flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
