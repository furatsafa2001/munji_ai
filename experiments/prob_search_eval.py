"""Part C (item 4): before a pause or bradycardia alert, search the gap with the beat model's own probabilities, strict
and plain, at 0.5 and 0.3, beside GAP_SEARCH, on the patients gap_search_eval.py ran (11 Dec 2026). A measurement: it
changes nothing in the app.

    python experiments/prob_search_eval.py --icentia 5 --edb 2 --fantasia 2    # a quick look first, not judged
    caffeinate -i python experiments/prob_search_eval.py                       # the run, judged (hours: six
                                                                               # versions, three times gap_search_eval)

Why
---
experiments/small_beat_probs.py (11 Dec): of the beats beat model v3 misses on its validation data, 64.2% of those
under 0.5 mV have a clear peak in its probability, so the model sees them and post-processing drops them; a quarter
(26%) are under 0.1, out of any search's reach. merge_runs_eval.py (11 Dec): joining touching classes brings back the
large missed beats, not the small ones; FAIL, off. gap_search_eval.py (9 Dec, 300 Icentia11k patients): GAP_SEARCH
passed every bar, but false alerts fell only from 91.68 to 87.81 per 24 h, because at most intervals it learnt no beat
of the patient's: the beats near them were not alike the patch-on beat (gap_search_unlearnt_why.py: 83%). EDB e0112
(small_beat_probs.py, part B): a movement got a beat's probability (0.838 and 0.997), so the probability alone cannot
tell a movement from a beat; likeness to the patient's beats next to it can (team decision, 11 Dec 2026: the strict
search is the candidate, the plain one only for comparison).

The search (here only; gap_search.search's frame, its _look replaced)
---------------------------------------------------------------------
Everything gap_search.py does, but how the beats are found inside each long interval: the same windows searched (a
pause, a sustained or profound bradycardia), the same long intervals and trims (gap_search._intervals), the same
UNSURE rules (no patch-on template, another rate, an asystole in the window, an error: every finding sent), the same
re-run and verdicts (gap_search._judge: a pause withheld when no quiet gap over the pause line is left; a brady finding
withheld when none is left, a profound one lowered to the re-run's sustained one).
  q, the QRS probability of a sample: 1 - P(background), beat model v3's softmax on the app's beat windows (20 s every
     10 s, normalised as beat_check_eval.beat_model_beats normalises them, the gate as deployed at the morphology line
     on records, CinC alarms and built pauses; every window on the synthetic streams, which are streamed as usable).
     Each sample takes q from the analysed window whose centre is nearest (the owned window, as small_beat_probs.py
     measured it); a sample in no analysed window has none. Read from the same model run the beat check reads.
  1. Inside the part searched [lo, hi): any sample with no q: the interval is UNSURE (NO_PROB), the finding sent.
  2. The candidates: each run of q at the threshold (THRESHOLDS: 0.5 and 0.3) or over, one at its highest q, moved
     to R as the beat check places the model's beats (the largest 5-18 Hz band-passed value within 75 ms:
     detector_compare.place_and_floor), kept inside [lo, hi); two closer than the detector's refractory period
     (gap_search.REFRACTORY): the higher q.
  3. The patient's beat next to the interval: gap_search.local_templates (its own rules: 6 beats or more within
     10 s, both sides, else before, else after; one main shape held by 60% at 0.90; a wide span and whole beat from 3)
     from ALL the detector's beats near it, not only those alike the patch-on template (the team's words: "the
     patient's beats next to the gap"; gap_search learns only from those alike the patch-on beat, which left 83% of
     its intervals unlearnt).
  4. Guards, gap_search's in its order: over the EC13 floor (0.15 mV, rate_engine.qrs_amplitudes_mv); not the patch-on
     P wave (p_wave.is_p); not the P wave learnt here from the beats of step 3 (p_wave.learn).
  Strict (the candidate): step 3 must learn a beat, else the interval is UNSURE (gap_search.NO_LOCAL) and the finding
     is sent; and every candidate kept must be alike that beat as gap_search.found judges a position (shape 0.90 or
     more, half to twice its size, the wide span with the T wave 0.90 or more), within the alignment lag
     (beat_match.LAG_SEC, 40 ms) of its R. Turned down otherwise (NOT_ALIKE), with the reason counted.
  Plain (comparison only): no likeness asked; with no beat learnt in step 3 the P wave learnt here is not asked
     either.

The versions (RUN), each with the gate as deployed, leads on, the beat model check and the P-wave check, each record's
template and P wave learnt once at patch-on, handed to every rate window (as gap_search_eval.py):
    now_p      the app today;
    gap_p      GAP_SEARCH on (rules/gap_search.py, as delivered);
    strict_05, strict_03   the strict probability search at 0.5 and 0.3: the candidates;
    plain_05,  plain_03    the plain one: for comparison only, never chosen.
In one run, on the same patients: runs on different patients do not compare (team decision, 11 Dec 2026).

The data: gap_search_eval.py's, every part of it, nothing new (fixed before running; no test split)
------------------------------------------------------------------------------------------------
The 300 Icentia11k patients of its selection file (selection_gap_search.json: looked at already, so this measures on
alerts seen before), EDB and Fantasia (train and val), CinC 2015's labelled alarms (b187l among them), the synthetic
cases and streams (template_guard_eval.synthetic, heart blocks among them), PAUSES_PER_RECORD (8) true pauses built
into every record, and J's and K's streams. The safety cases the team named (11 Dec 2026), and their bars:
    true pauses built clean into real recordings                    I
    CinC 2015's true alarms (bradycardia, asystole; b187l)            B
    synthetic heart blocks                                            H (and C: every synthetic case and stream)
    a true sinus bradycardia of 30 to 39 bpm, long QT and long PR      J
    noise under 0.5 mV inside a true pause                            K
    and the real labelled alerts of the patients (REAL by judge_local) D
The probability search runs on J's and K's streams and the heart blocks with q of the beat model on every window of
the stream: so they test it, not its absence.

Bars (fixed before running): gap_search_eval.py's A to K, each candidate against now_p, worded as there
-------------------------------------------------------------------------------------------------------
Safety, a real case not lost: A (no error anywhere: the beat model, the search, the probabilities of every window
searched found), B's true alarms raised not fewer, C, D, H, I, J, K. The rest: B's false alarms not more, E (heart
rate within EC13), F (fewer false alerts on the Icentia11k patients, the 95% interval of the cut above zero), G (EDB
and Fantasia not more by over 0.1 per 24 h). A version passes when every bar passes, as GAP_SEARCH did. Judged only as
gap_search_eval.py judges (the whole data; CinC true alarms; now_p sends a pause alert on 200 clean built pauses or
more), and only when this file's bars and carry_recheck_eval.step's agree; else nothing is chosen.

The choice (fixed before running; team decision, 11 Dec 2026)
-------------------------------------------------------------
Only a strict version can be chosen. Of the strict versions that pass, the one that takes away the most false alerts:
the fewest false alerts per 24 h with the beat model check on the Icentia11k patients. Both pass: strict_03 only when
it has fewer than strict_05 and the 95% interval of its further cut is above zero (beat_check_more.cut_interval,
patients resampled); else strict_05, the more careful (a tie goes to 0.5). Neither passes: nothing is built.
Chosen means the next step, not the app: an evaluation in the app on new patients with bars of its own, once the team
agrees.

Reported, not judged: false alerts and the cut by patch-on QRS (under 0.5 mV, 0.5 mV or more, no template), with the
REAL alerts and clean built pauses each version loses there (the problem sits in the first group); the search's work
in each version (windows searched, verdicts, why not judged, candidates, beats kept, candidates turned down and why);
the time a rate window took; the rest of gap_search_eval.py's reported lines for gap_p.
Drawn (carry_recheck_eval.draw): where a strict version loses what now_p sends, with the beats now_p, strict_05 and
strict_03 counted.

Expected answer (written 11 Dec 2026, before any run)
-----------------------------------------------------
  - now_p and gap_p give gap_search_eval.py's 9 Dec numbers on these patients (false alerts with the check 91.68 and
    87.81 per 24 h). If not, the app changed since; the comparison inside this run still holds.
  - strict: it judges more intervals than gap_p (fewer NO_LOCAL), and takes away more false alerts than gap_p, mostly
    in the patients under 0.5 mV: about 70 to 85 per 24 h at 0.5, 1 to 5 fewer at 0.3. Its candidates turned down
    mostly by the EC13 floor (quiet gaps); of those not alike, most for size (under half the beat next to the gap), as
    gap_search_kept_why.py expected for gap_p.
  - strict loses no safety case: CinC's true alarms, the heart blocks, J and K kept; the clean built pauses kept (their
    leftovers are under the EC13 floor, so bar I says little here; B, H, J and K are the real tests).
  - plain takes away more than strict and loses a safety case at 0.3 at least (noise in K, or a T or P wave in J).
  - strict_05 passes and is chosen; strict_03 passes too but its further cut's interval reaches zero.

Fetches nothing when gap_search_eval.py's patients are on the disk (--extra); writes
checkpoints/prob_search/prob_search_eval.json and its pictures (--out). The test split is never read.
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
import carry_fix_eval as CF  # noqa: E402
import carry_recheck_eval as G  # noqa: E402
import detector_compare as D  # noqa: E402
import gap_search_eval as GSE  # noqa: E402
import p_wave_eval as PE  # noqa: E402
import patient_size_eval as PS  # noqa: E402
import template_guard_eval as TG  # noqa: E402

from munji_ai import config as C  # noqa: E402
from munji_ai.rules import beat_match as BMT  # noqa: E402
from munji_ai.rules import gap_search as GS  # noqa: E402
from munji_ai.rules import p_wave as PW  # noqa: E402
from munji_ai.rules import qrs_detect as Q  # noqa: E402
from munji_ai.rules import rate_engine as RE  # noqa: E402

FS = C.TARGET_FS
OURS, CHECK = BC.OURS, BC.CHECK
BASE, GAP = GSE.BASE, GSE.GAP                              # now_p, gap_p
THRESHOLDS = (0.5, 0.3)                                    # team decision, 11 Dec 2026
PROB = {"strict_05": (0.5, True), "strict_03": (0.3, True), "plain_05": (0.5, False), "plain_03": (0.3, False)}
STRICT = ("strict_05", "strict_03")                        # the candidates, the more careful first
RUN = (BASE, GAP) + tuple(PROB)
CANDS = RUN[1:]                                            # each judged against now_p
WHAT = {GAP: "GAP_SEARCH on (rules/gap_search.py)",
        **{v: f"the {'strict' if s else 'plain'} probability search at {t}" for v, (t, s) in PROB.items()}}
STEPS = tuple((v, WHAT[v], WHAT[v]) for v in CANDS)        # carry_recheck_eval.weaker over every candidate
DRAW_STEPS = tuple(s for s in STEPS if s[0] in STRICT)     # the pictures: where a strict version loses
SOURCES = GSE.SOURCES
JUDGED_TAG = GSE.JUDGED_TAG                                # icentia_new
GROUPS = G.RCE.GROUPS                                      # under, over, none
GROUP_TEXT = {"under": f"patch-on QRS under {G.SMALL_QRS_MV} mV", "over": f"patch-on QRS {G.SMALL_QRS_MV} mV or more",
              "none": "no patch-on template"}
LAG = BMT.sizes(FS)[2]                                     # a candidate alike the beat within this of its R
LOCATE = int(Q.LOCATE_MS / 1000.0 * FS)                    # R within this of a candidate (place_and_floor)
REFRACTORY = GS.REFRACTORY
NO_PROB = "no beat model probability over the part searched"
NOT_ALIKE = "not alike the beats next to the gap"
SHAPE, SMALL, BIG, WIDE = "shape", "under half the size", "over twice the size", "the wide span (T wave)"
OUT = Path("checkpoints/prob_search")
OUT_FILE = "prob_search_eval.json"
PIC_DIR = "pictures"
DRAWN_AS = {"strict_05": "carry_a", "strict_03": "carry_g"}   # carry_recheck_eval.draw colours by name
KEEP_PROBS = 16                                            # signals whose probabilities are kept at once

_GS_SEARCH, _GS_LOOK = GS.search, GS._look                 # as imported
_BC_BEATS, _CF_STREAMED = BC.beat_model_beats, CF.streamed
_V = [BASE]                                                # the version running
_CUR = [None]                                              # the probabilities of the window CF.reports is on
_PROBS: list = []                                          # [(signal, q)]: the signals the beat model ran on
_STREAM_Q: dict = {}                                       # id(stream) -> (stream, as float64, q)
_MODEL = [None]                                            # the beat model, for the synthetic streams
_TALLY: dict = {}                                          # where -> version -> tally
_IN_REPORTS = [False]                                      # reports() tallies the search; elsewhere prob_search does
_PATCHED: dict = {}


# ------------------------------------------------------------------ the probabilities
def own(q: np.ndarray, dist: np.ndarray, s: int, qw: np.ndarray) -> None:
    """Write one window's probabilities (starting at s) where its centre is nearer than any written so far."""
    idx = np.arange(s, s + len(qw))
    d = np.abs(idx - (s + (len(qw) - 1) / 2.0))
    m = d < dist[idx]
    q[idx[m]], dist[idx[m]] = qw[m], d[m]


def beat_model_beats_q(x, p5=None, valid=None, model=None) -> tuple:
    """(beats, covered, errors, q): beat_check_eval.beat_model_beats, the same windows, beats, cover and errors, and
    q per sample (1 - P(background) of the owned window; NaN in no analysed window), from the same model run."""
    import torch

    from munji_ai.data.preprocess import normalize
    from munji_ai.models.beat_segmenter import clean_mask
    from munji_ai.train.train_beat import mask_to_events

    x = np.asarray(x, float)
    n, blen = len(x), C.window_samples("beat")
    starts = BC.beat_windows(n, p5, valid)
    covered = np.zeros(n, bool)
    q, dist = np.full(n, np.nan, np.float32), np.full(n, np.inf)
    found, errors = [], []
    for i in range(0, len(starts), BC.BATCH):
        chunk = starts[i:i + BC.BATCH]
        try:
            xb = np.stack([normalize(x[s:s + blen]) for s in chunk]).astype(np.float32)
            with torch.no_grad():
                out = model(torch.from_numpy(xb))
                masks = clean_mask(out.argmax(dim=1).cpu().numpy())
                qs = (1.0 - torch.softmax(out.float(), dim=1)[:, 0]).cpu().numpy()
        except Exception as e:                                   # report, do not stop the run
            errors.append(f"{chunk[0] / FS:.0f} s: {type(e).__name__}: {str(e)[:80]}")
            continue
        for s, m, qw in zip(chunk, masks, qs):
            covered[s:s + blen] = True
            found += [s + int(pos) for pos, _ in mask_to_events(np.asarray(m))]
            own(q, dist, s, np.asarray(qw, np.float32))
    kept, last = [], -np.inf
    for b in sorted(found):
        if b > last + C.BEAT_DEDUP_SEC * FS:
            kept.append(b)
            last = b
    return D.place_and_floor(x, np.asarray(kept, np.int64)), covered, errors, q


def register(sig, q) -> None:
    _PROBS.append((sig, q))
    del _PROBS[:-KEEP_PROBS]


def offset(x, base) -> int | None:
    """Where the window x starts in base when x is a slice of it; None otherwise."""
    if not (isinstance(x, np.ndarray) and isinstance(base, np.ndarray)) or x.ndim != 1 or base.ndim != 1:
        return None
    if x.dtype != base.dtype or x.strides != base.strides or not np.may_share_memory(x, base):
        return None
    d = x.__array_interface__["data"][0] - base.__array_interface__["data"][0]
    st = base.strides[0]
    if st == 0 or d % st:
        return None
    off = d // st
    return int(off) if 0 <= off and off + len(x) <= len(base) else None


def window_q(x):
    """The probabilities of the window x (a slice of a signal the beat model ran on), or None."""
    for base, q in reversed(_PROBS):
        off = offset(x, base)
        if off is not None:
            return q[off:off + len(x)]
    return None


def beat_model_beats(x, p5=None, valid=None, model=None) -> tuple:
    """beat_check_eval.beat_model_beats, the signal's probabilities kept for the search."""
    beats, covered, errors, q = beat_model_beats_q(x, p5, valid, model)
    register(x, q)
    return beats, covered, errors


def streamed(x, pw=None, tpl=None, block_from=None) -> dict:
    """carry_fix_eval.streamed, with q of the beat model on every window of the stream kept for the search (worked out
    once a stream, whatever the version)."""
    key = id(x)
    if key not in _STREAM_Q or _STREAM_Q[key][0] is not x:
        xs = np.ascontiguousarray(x, dtype=np.float64)
        if _MODEL[0] is None:
            raise RuntimeError("no beat model for the synthetic streams' probabilities")
        _STREAM_Q[key] = (x, xs, beat_model_beats_q(xs, None, None, _MODEL[0])[3])
    _, xs, q = _STREAM_Q[key]
    register(xs, q)
    return _CF_STREAMED(xs, pw, tpl, block_from)


# ------------------------------------------------------------------ the search
def candidates(q: np.ndarray, lo: int, hi: int, thr: float, bp: np.ndarray) -> list:
    """[(at, q)] inside [lo, hi), in order (module docstring, step 2)."""
    seg = np.asarray(q[lo:hi], float)
    on = np.concatenate([[False], seg >= thr, [False]])
    edges = np.flatnonzero(np.diff(on.astype(np.int8)))
    out = []
    for a, b in zip(edges[::2], edges[1::2]):
        c = lo + int(a) + int(np.argmax(seg[a:b]))
        s0, s1 = max(0, c - LOCATE), min(len(bp), c + LOCATE + 1)
        r = s0 + int(np.argmax(bp[s0:s1]))
        if lo <= r < hi:
            out.append((r, float(seg[a:b].max())))
    keep = []
    for r, qq in sorted(out, key=lambda e: -e[1]):
        if all(abs(r - k) >= REFRACTORY for k, _ in keep):
            keep.append((r, qq))
    return sorted(keep)


def unlike_why(x: np.ndarray, r: int, loc: dict) -> str:
    """Why a candidate is not alike the beat learnt (beat_match.match's shape and size, then the wide span)."""
    p, ext = BMT.beat_windows(x, np.array([r]), FS)
    if not len(p):
        return SHAPE
    shape, size = BMT.match(ext, BMT.Template(loc["template"], FS, 0.0, 0.0), FS)
    if shape[0] < BMT.ALIKE_C:
        return SHAPE
    if size[0] < 1.0 / BMT.SIZE_FACTOR:
        return SMALL
    if size[0] > BMT.SIZE_FACTOR:
        return BIG
    return WIDE


class Look:
    """gap_search._look's place for one window (module docstring, steps 1 to 4)."""

    def __init__(self, rep, thr: float, strict: bool):
        self.rep, self.thr, self.strict = rep, thr, strict
        self._q = self._bp = self._near = None

    def probs(self, x: np.ndarray) -> np.ndarray:
        if self._q is None:
            cur = _CUR[0]
            q = cur if cur is not None and len(cur) == len(x) else window_q(x)
            if q is None:
                raise LookupError("the window's beat model probabilities were not found")
            self._q = q
        return self._q

    def __call__(self, x, fs, iv, alike_beats, p_wave) -> None:
        q = self.probs(x)
        if self._bp is None:
            self._bp = np.abs(Q._preprocess(np.asarray(x, float), FS)[0])
            self._near = BMT.beat_windows(x, np.sort(np.asarray(self.rep.peaks, np.int64)), fs)[0]
        if iv.hi > iv.lo and np.isnan(np.asarray(q[iv.lo:iv.hi], float)).any():
            iv.unsure = NO_PROB
            return
        loc = GS.local_templates(x, self._near, iv.start, iv.end, iv.beat_before, iv.beat_after)
        if loc is None and self.strict:
            iv.unsure = GS.NO_LOCAL
            return
        p_here = None
        if loc is not None:
            iv.side = loc["side"]
            here = BMT.Template(loc["template"], int(fs), 0.0, len(x) / fs + 1.0)
            p_here = PW.learn(x, fs, loc["beats"], here)
            iv.p_here = p_here is not None
        for r, qq in candidates(q, iv.lo, iv.hi, self.thr, self._bp):
            e = {"at": int(r), "q": qq, "amp_mv": float(RE.qrs_amplitudes_mv(x, np.array([r]), fs)[0]), "unlike": ""}
            if e["amp_mv"] <= C.QRS_MIN_AMP_MV:
                e["why"] = GS.UNDER_FLOOR
            elif PW.is_p(x, r, p_wave, fs):
                e["why"] = GS.P_PATCH_ON
            elif PW.is_p(x, r, p_here, fs):
                e["why"] = GS.P_HERE
            elif self.strict and not GS.found(x, loc["template"], loc["wide"], r - LAG, r + LAG + 1):
                e["why"], e["unlike"] = NOT_ALIKE, unlike_why(x, r, loc)
            else:
                e["why"] = ""
            e["kept"] = not e["why"]
            iv.found.append(e)


def prob_search(x, fs, rep, template=None, p_wave=None) -> None:
    """gap_search.search in the version running: as delivered for gap_p, with Look in place of its _look for a
    probability version, put back after. Outside carry_fix_eval.reports (the synthetic cases and streams) what it
    did is tallied here, its errors for bar A."""
    v = _V[0]
    keep = GS._look
    if v in PROB:
        GS._look = Look(rep, *PROB[v])
    try:
        _GS_SEARCH(x, fs, rep, template, p_wave)
    finally:
        GS._look = keep
        if not _IN_REPORTS[0]:
            t = _TALLY.setdefault("synthetic", {}).setdefault(v, new_tally())
            t["windows"] += 1
            if rep.gap_search is not None:
                count(t, rep.gap_search)


# ------------------------------------------------------------------ the versions
def set_version(v: str) -> None:
    """now_p as template_guard_eval sets it; every other version the search on, as the version says."""
    if v not in RUN:
        raise ValueError(v)
    GSE._TG_SET(BASE)
    GS.GAP_SEARCH = v != BASE
    _V[0] = v


def restore() -> None:
    GSE._TG_RESTORE()
    GS.GAP_SEARCH = GSE.GAP_DEFAULT
    _V[0] = BASE


def new_tally() -> dict:
    return {"windows": 0, "seconds": 0.0, "searched": 0, "outcome": Counter(), "why": Counter(), "unsure": Counter(),
            "candidates": 0, "added": 0, "down": Counter(), "unlike": Counter(), "errors": 0, "error_text": []}


def tally(v: str) -> dict:
    return _TALLY.setdefault(GSE._WHERE[0], {}).setdefault(v, new_tally())


def reports(x, bm, whole: bool, carry, step: int, pw, tpl) -> tuple:
    """carry_fix_eval.reports with the window's probabilities at hand, timed and tallied by version and place."""
    t0 = time.perf_counter()
    _CUR[0], _IN_REPORTS[0] = window_q(x), True
    try:
        reps, handed = GSE._CF_REPORTS(x, bm, whole, carry, step, pw, tpl)
    finally:
        _CUR[0], _IN_REPORTS[0] = None, False
    t = tally(_V[0])
    t["windows"] += 1
    t["seconds"] += time.perf_counter() - t0
    if reps[OURS].gap_search is not None:
        count(t, reps[OURS].gap_search)
    return reps, handed


def count(t: dict, gs) -> None:
    """What the search did in one window (its GapSearch), added to a tally."""
    t["searched"] += 1
    t["outcome"].update(f"{k}: {o}" for k, o in gs.outcome.items())
    if gs.why.startswith("error"):
        t["errors"] += 1
        t["why"]["error"] += 1
        if len(t["error_text"]) < GSE.MAX_ERRORS_KEPT:
            t["error_text"].append(gs.why)
    elif gs.why:
        t["why"][gs.why] += 1
    t["unsure"].update(iv.unsure for iv in gs.intervals if iv.unsure)
    t["added"] += int(len(gs.added))
    for iv in gs.intervals:
        t["candidates"] += len(iv.found)
        t["down"].update(e["why"] for e in iv.found if e.get("why"))
        t["unlike"].update(e["unlike"] for e in iv.found if e.get("unlike"))


def plain(t: dict) -> dict:
    return {k: dict(v) if isinstance(v, Counter) else v for k, v in t.items()}


def merged(tallies) -> dict:
    out = new_tally()
    for t in tallies:
        for k, v in t.items():
            if isinstance(out[k], Counter):
                out[k].update(v)
            else:
                out[k] += v
    return out


@contextmanager
def versions(steps=STEPS):
    """gap_search_eval.versions over RUN, with this file's set_version, restore and reports, the beat model's
    probabilities kept (beat_check_eval.beat_model_beats, carry_fix_eval.streamed) and gap_search.search in the
    version running; steps: carry_recheck_eval's STEPS (DRAW_STEPS while the jobs run: the pictures). All put back."""
    if _PATCHED:                                           # already in: one level only
        yield
        return
    _PATCHED.update({"RUN": GSE.RUN, "STEPS": GSE.STEPS, "set_version": GSE.set_version, "restore": GSE.restore,
                     "reports": GSE.reports})
    try:
        GSE.RUN, GSE.STEPS = RUN, steps
        GSE.set_version, GSE.restore, GSE.reports = set_version, restore, reports
        BC.beat_model_beats, CF.streamed, GS.search = beat_model_beats, streamed, prob_search
        with GSE.versions():
            yield
    finally:
        restore()
        GSE.RUN, GSE.STEPS = _PATCHED["RUN"], _PATCHED["STEPS"]
        GSE.set_version, GSE.restore, GSE.reports = (_PATCHED["set_version"], _PATCHED["restore"],
                                                     _PATCHED["reports"])
        BC.beat_model_beats, CF.streamed, GS.search, GS._look = _BC_BEATS, _CF_STREAMED, _GS_SEARCH, _GS_LOOK
        _CUR[0] = None
        _PATCHED.clear()


# ------------------------------------------------------------------ the jobs
def record_job(args: tuple) -> tuple:
    """gap_search_eval.record_job over RUN (eight built pauses a record), with this run's tally."""
    _TALLY.clear()
    _PROBS.clear()
    with versions(DRAW_STEPS):
        tag, name, out, note = GSE.record_job(args)
    if out is not None:
        out.pop("gap_search", None)
        out["prob_search"] = {w: {v: plain(t) for v, t in vs.items()} for w, vs in _TALLY.items()}
    _PROBS.clear()
    return tag, name, out, note


def cinc_job(args: tuple) -> tuple:
    _TALLY.clear()
    _PROBS.clear()
    with versions(DRAW_STEPS):
        tag, name, out, note = GSE.cinc_job(args)
    if out is not None:
        out.pop("gap_search", None)
        out["prob_search"] = {w: {v: plain(t) for v, t in vs.items()} for w, vs in _TALLY.items()}
    _PROBS.clear()
    return tag, name, out, note


def run_jobs(fn_name: str, jobs: list, workers: int, per: dict, notes: list, t0: float) -> None:
    import prob_search_eval as M                             # by module name, so spawned workers find it

    fn = getattr(M, fn_name)
    if workers <= 1:
        results = map(fn, jobs)
    else:
        import multiprocessing
        from concurrent.futures import ProcessPoolExecutor, as_completed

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


def synthetic(model) -> tuple:
    """(syn, gsyn): template_guard_eval.synthetic and gap_search_eval.gap_synthetic over RUN, the streams' q from the
    beat model on every window; gsyn["prob_search"]: what each version's search did in the streams."""
    _MODEL[0] = model
    _STREAM_Q.clear()
    _PROBS.clear()
    _TALLY.clear()
    try:
        with versions(DRAW_STEPS):
            syn = TG.synthetic(model)
            gsyn = GSE.gap_synthetic()
        gsyn["prob_search"] = {v: plain(t) for v, t in _TALLY.get("synthetic", {}).items()}
    finally:
        _STREAM_Q.clear()
        _PROBS.clear()
        _TALLY.clear()
    return syn, gsyn


# ------------------------------------------------------------------ the bars
def false_of(r: dict, v: str) -> int:
    return int(sum(r[v][CHECK]["false"].values()))


def search_errors(per: dict, v: str, gsyn: dict | None = None) -> int:
    """The search's errors in version v: records, built pauses, CinC, and the synthetic streams."""
    n = sum(t.get(v, {}).get("errors", 0) for r in per.values() for t in r.get("prob_search", {}).values())
    return n + (gsyn or {}).get("prob_search", {}).get(v, {}).get("errors", 0)


def bars_of(per: dict, syn: dict, c: str) -> dict:
    """Bars B to H of carry_recheck_eval.step, c against now_p, by name ("safety" ones and the rest apart)."""
    out = {}
    cinc = TG.pooled_cinc(per)
    for kind in D.CINC_KINDS:
        ka, kb = cinc[BASE][kind], cinc[c][kind]
        if not (ka["true"] or ka["false"]):
            continue
        out[f"B true {kind}"] = kb[CHECK]["on_true"] >= ka[CHECK]["on_true"]
        out[f"B false {kind}"] = kb[CHECK]["on_false"] <= ka[CHECK]["on_false"]
    out["C"] = not PE.lost_synthetic(syn, BASE, c)
    out["H"] = not PE.h_lines(syn, BASE, c)[1]
    for tag, _ in SOURCES:
        p = G.pooled(per, tag)
        if not p["records"]:
            continue
        out[f"D {tag}"] = not PE.lost(per, tag, BASE, c, "caught_real")
        out[f"E {tag}"] = p[c]["hr"] >= p[BASE]["hr"] - PS.HR_MARGIN
        if tag == JUDGED_TAG:
            ci = BM.cut_interval(PE.cut_rows(per, tag, BASE, c))
            out["F"] = bool(p[c][CHECK]["false_24h"] < p[BASE][CHECK]["false_24h"] and ci["low"] > 0)
        else:
            out[f"G {tag}"] = p[c][CHECK]["false_24h"] <= p[BASE][CHECK]["false_24h"] + PS.FALSE_MARGIN
    return out


def is_safety(name: str) -> bool:
    return name.split(" ")[0] in ("A", "C", "D", "H", "I", "J", "K") or name.startswith("B true")


def choose(passed: dict, per: dict) -> tuple:
    """(chosen or None, why): the choice (module docstring)."""
    ok = [v for v in STRICT if passed.get(v)]
    if not ok:
        return None, "no strict version passes: nothing is built"
    if len(ok) == 1:
        return ok[0], f"{ok[0]} is the only strict version that passes"
    rows = PE.cut_rows(per, JUDGED_TAG, "strict_05", "strict_03")
    ci = BM.cut_interval(rows)
    f5, f3 = (sum(r[i] for r in rows) for i in (1, 2))
    if f3 < f5 and ci["low"] > 0:
        return "strict_03", (f"both pass; strict_03 takes away {ci['cut_24h']:.2f} more per 24 h, 95% interval "
                             f"{ci['low']:.2f} to {ci['high']:.2f}, above zero")
    return "strict_05", (f"both pass; strict_03's further cut {ci['cut_24h']:.2f} per 24 h, 95% interval "
                         f"{ci['low']:.2f} to {ci['high']:.2f}: not above zero, so the more careful 0.5")


def judge(per: dict, syn: dict, gsyn: dict, judged: bool) -> tuple:
    """(lines, passed {version: True, False or None}, chosen, why, bars {version: {bar: passed}}): each candidate's
    bars A to K against now_p, then the choice."""
    with versions():
        return _judge(per, syn, gsyn, judged)


def _judge(per: dict, syn: dict, gsyn: dict, judged: bool) -> tuple:
    lines, passed, bars = [], {}, {}
    shared = G.errors_of(per, syn) + len(gsyn["errors"])
    keep = GSE.GAP
    for c in CANDS:
        GSE.GAP = c
        try:
            sl, checks, missing, have_cinc = G.step(per, syn, c)
            il, iok, ijudged = GSE._pause_bar(per)
            jl, jok = GSE.slow_bar(gsyn)
            kl, kok = GSE.noise_bar(gsyn)
        finally:
            GSE.GAP = keep
        jl, kl = ([ln.replace(GAP, c) for ln in part] for part in (jl, kl))
        b = bars_of(per, syn, c)
        same = all(checks) == all(b.values())
        errors = shared + search_errors(per, c, gsyn)
        b.update({"I": iok, "J": jok, "K": kok, "A": errors == 0})
        bars[c] = b
        lines.append(f"{WHAT[c]}: {BASE} -> {c}")
        lines += ["  " + ln for ln in sl + il + jl + kl]
        lines.append(f"  A. errors (beat model, records, built pauses, the search, the probabilities, J's and K's "
                     f"streams): {errors}")
        unsafe = [k for k, v in b.items() if not v and is_safety(k)]
        other = [k for k, v in b.items() if not v and not is_safety(k)]
        lines.append(f"  safety bars lost: {', '.join(unsafe) or 'none'}; the others failed: "
                     f"{', '.join(other) or 'none'}")
        if not same:
            lines.append("  -> not judged: carry_recheck_eval.step and this file's bars disagree")
            passed[c] = None
        elif not judged or missing or not have_cinc or not ijudged:
            why = ("a quick look" if not judged else "missing: " + ", ".join(missing) if missing
                   else "no CinC true alarms" if not have_cinc
                   else f"now_p sends a pause alert on fewer than {GSE.MIN_PAUSE_ALERTED} clean built pauses")
            lines.append(f"  -> not judged ({why})")
            passed[c] = None
        else:
            passed[c] = bool(all(b.values()))
            lines.append("  -> " + ("PASS" if passed[c] else "FAIL"))
    if any(passed.get(v) is None for v in STRICT):
        chosen, why = None, "not judged: nothing is chosen"
    else:
        chosen, why = choose(passed, per)
    lines.append(f"-> {why}" + (f": {chosen} goes to the next step, an evaluation in the app on new patients with "
                                "bars of its own, once the team agrees" if chosen else ""))
    return lines, passed, chosen, why, bars


# ------------------------------------------------------------------ reported
def group_lines(per: dict) -> list:
    """(reported) the Icentia11k patients by patch-on QRS: false alerts with the check per 24 h, the cut against now_p
    with its 95% interval, the REAL alerts and clean built pauses each version loses."""
    recs = PE.records_of(per, JUDGED_TAG)
    built = CFIN.built_of(per, JUDGED_TAG)
    lines = ["RESULTS BY PATCH-ON QRS (Icentia11k patients; false alerts with the beat model check, per 24 h)"]
    for grp in GROUPS:
        rs = [r for r in recs.values() if r.get("group") == grp]
        if not rs:
            continue
        hours = sum(r["hours"] for r in rs)
        per24 = {v: 24.0 * sum(false_of(r, v) for r in rs) / hours if hours > 0 else float("nan") for v in RUN}
        clean = [row for row in built if row[1] == grp and row[2].get("clean")]
        lines.append(f"  {GROUP_TEXT[grp]}: {len(rs)} patients, {hours:.0f} h; now_p {per24[BASE]:.2f}; clean built "
                     f"pauses now_p alerts on {CFIN.alerted_on(clean)}")
        for c in CANDS:
            ci = BM.cut_interval([(r["hours"], false_of(r, BASE), false_of(r, c)) for r in rs])
            lost = sum(r[c][CHECK]["caught_real"].get(f, 0) < r[BASE][CHECK]["caught_real"].get(f, 0)
                       for r in rs for f in PE.FAMILIES)
            lines.append(f"    {c:<10s} {per24[c]:7.2f}   cut {ci['cut_24h']:6.2f} (95% {ci['low']:.2f} to "
                         f"{ci['high']:.2f})   REAL alerts lost {lost}   clean built pauses missed or weaker "
                         f"{len(CFIN.missed(clean, c))}")
    return lines


def search_lines(per: dict, gsyn: dict | None = None) -> list:
    """(reported) what each version's search did, by source and place (the synthetic streams too), and the time a
    rate window took."""
    lines = ["THE SEARCH IN EACH VERSION (a window each 2.5 s: one gap counted in each window it is in): windows "
             "searched; verdicts; why not judged (window; intervals); candidates, beats kept; turned down (why; not "
             "alike: why)"]
    every = {v: [] for v in RUN}
    places = ([(tag + "/", lab, "record") for tag, lab in SOURCES] + [("cinc/", "CinC 2015", "cinc")]
              + [(tag + "/", lab + ", built pauses", "built") for tag, lab in SOURCES])
    for prefix, label, where in places:
        rows = [r.get("prob_search", {}).get(where, {}) for k, r in per.items() if k.startswith(prefix)]
        if not rows:
            continue
        lines.append(f"  {label}")
        for v in CANDS:
            t = merged(r.get(v, new_tally()) for r in rows)
            every[v].append(t)
            if not t["windows"]:
                continue
            lines.append(f"    {v:<10s} {t['searched']} of {t['windows']}; {dict(sorted(t['outcome'].items()))}; "
                         f"{dict(t['why']) or '-'}; {dict(t['unsure']) or '-'}; {t['candidates']}, {t['added']}; "
                         f"{dict(t['down']) or '-'} ({dict(t['unlike']) or '-'})")
        for v in (BASE,):
            every[v].append(merged(r.get(v, new_tally()) for r in rows))
    syn_t = (gsyn or {}).get("prob_search", {})
    if syn_t:
        lines.append("  synthetic streams (template_guard_eval's, J's and K's)")
        for v in CANDS:
            t = merged([syn_t.get(v, new_tally())])
            lines.append(f"    {v:<10s} {t['searched']} of {t['windows']}; {dict(sorted(t['outcome'].items()))}; "
                         f"{dict(t['why']) or '-'}; {dict(t['unsure']) or '-'}; {t['candidates']}, {t['added']}; "
                         f"{dict(t['down']) or '-'} ({dict(t['unlike']) or '-'})")
    ms = []
    for v in RUN:
        t = merged(every[v])
        ms.append(f"{v} {1000.0 * t['seconds'] / t['windows']:.1f}" if t["windows"] else f"{v} -")
        if t["error_text"]:
            lines.append(f"  {v}'s search errors, the first: {'; '.join(t['error_text'][:GSE.MAX_ERRORS_KEPT])}")
    lines.append("  a rate window's analysis with the beat model check, ms, on this machine: " + ", ".join(ms))
    return lines


def draw(strips: list, out: Path) -> list:
    """carry_recheck_eval.draw with the beats now_p, strict_05 and strict_03 counted (in the colours it gives now_p,
    carry_a and carry_g), named by version in the legend."""
    keep = G.MARKS, G.VERSIONS
    renamed = [dict(s, marks={DRAWN_AS.get(k, k): v for k, v in s.get("marks", {}).items()}) for s in strips if s]
    G.MARKS, G.VERSIONS = ("judge_local", BASE) + tuple(DRAWN_AS[v] for v in STRICT), (BASE,) + STRICT
    try:
        return G.draw(renamed, out)
    finally:
        G.MARKS, G.VERSIONS = keep


# ------------------------------------------------------------------ running
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", type=Path, default=C.RAW_DIR)
    ap.add_argument("--extra", type=Path, default=BM.EXTRA, help="where gap_search_eval.py's patients are")
    ap.add_argument("--cache-dir", type=Path, default=None, help="where the beat caches are (default: config)")
    ap.add_argument("--gate-ckpt", type=Path, default=Path("checkpoints/quality_gate.pt"))
    ap.add_argument("--beat-ckpt", type=Path, default=BC.BEAT_CKPT)
    ap.add_argument("--cinc", type=Path, default=D.CINC_DIR, help="the folder CinC 2015's training.zip is unpacked in")
    ap.add_argument("--icentia", type=int, default=None,
                    help=f"Icentia11k patients (default {GSE.N_ICENTIA}; fewer is a quick look)")
    ap.add_argument("--edb", type=int, default=-1, help="EDB records (-1: every train and val one)")
    ap.add_argument("--fantasia", type=int, default=-1, help="Fantasia records (-1: every train and val one)")
    ap.add_argument("--workers", type=int, default=max(1, min(4, (os.cpu_count() or 2) - 1)))
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args(argv)

    n_ic = GSE.N_ICENTIA if a.icentia is None else a.icentia
    seen, cache_files = BM.cached_patients(a.cache_dir)
    t0 = time.time()
    if not (a.extra / "icentia11k" / GSE.SELECTION_FILE).exists():
        print(f"no {a.extra / 'icentia11k' / GSE.SELECTION_FILE}: this runs on gap_search_eval.py's patients. Run "
              "gap_search_eval.py --download-only first.")
        return 1
    try:
        sel = GSE.select_new(a.extra, n_ic, a.raw, seen)
    except FileNotFoundError as e:
        print(f"no {e}: the selections of the earlier runs are needed to read gap_search_eval.py's own.")
        return 1
    except BM.Transient as e:
        print(f"PhysioNet could not be reached ({e}). Run the same command again.")
        return 1
    print(f"  Icentia11k patients of gap_search_eval.py: {len(sel['accepted'])} of {n_ic}; by split {sel['split']}",
          flush=True)
    if len(sel["accepted"]) < n_ic:
        print("not enough patients")
        return 1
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
        print(f"no CinC 2015 records in {a.cinc}")
        return 1
    seen_recs = [p for p in G.SEEN if (a.extra / "icentia11k" / BM.rel(p)).parent.exists()]
    if a.workers > 1:
        os.environ.setdefault("OMP_NUM_THREADS", "1")
    judged = a.icentia is None and a.edb == -1 and a.fantasia == -1
    print(f"  CinC 2015 {len(cinc)}; looked at already, reported: {seen_recs or 'none on disk'}; {a.workers} workers; "
          f"versions {', '.join(RUN)}", flush=True)

    syn, gsyn = synthetic(BC.segmenter(a.beat_ckpt))
    print(f"  synthetic: J {len(gsyn['slow'])} and K {len(gsyn['noise'])} streams, {time.time() - t0:.0f} s",
          flush=True)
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
    lines, passed, chosen, why, bars = judge(per, syn, gsyn, judged)
    with versions():                                         # carry_recheck_eval.weaker over every candidate
        extra = group_lines(per) + search_lines(per, gsyn)
    print("\nPART C: THE PROBABILITY SEARCH INSIDE THE GAP, STRICT AND PLAIN, AT 0.5 AND 0.3, BESIDE GAP_SEARCH, "
          "AGAINST THE APP TODAY\n" + "\n".join(extra + [""] + lines))
    if notes:
        print("  records not run: " + "; ".join(notes))
    with versions():
        pooled = {tag: G.pooled(per, tag) for tag, _ in SOURCES}
        tally = G.pause_tally(per)
        cinc_pooled = TG.pooled_cinc(per)
    a.out.mkdir(parents=True, exist_ok=True)
    path = a.out / OUT_FILE
    keep = {k: {kk: vv for kk, vv in r.items() if kk != "strips"} for k, r in per.items()}
    result = {"lines": extra + lines, "passed": passed, "bars": bars, "chosen": chosen, "why": why, "judged": judged,
              "versions": RUN, "thresholds": THRESHOLDS, "beat_ckpt": str(a.beat_ckpt), "beat_caches_here": cache_files,
              "icentia": sel["accepted"], "icentia_split": sel["split"], "edb": src["edb"],
              "fantasia": src["fantasia"], "seen": seen_recs, "pooled": pooled, "pauses": tally,
              "clean": CFIN.clean_tally(per), "cinc": cinc_pooled, "synthetic": syn, "gap_synthetic": gsyn,
              "records": keep, "notes": notes, "pictures": []}
    path.write_text(json.dumps(result, indent=1, default=float))           # kept even if the drawing fails
    result["pictures"] = draw(G.ordered_strips(per), a.out / PIC_DIR)
    path.write_text(json.dumps(result, indent=1, default=float))
    print(f"\n{time.time() - t0:.0f} s; results in {path}; pictures: {', '.join(result['pictures']) or 'none'}. The "
          "test split was not opened.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
