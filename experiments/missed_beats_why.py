"""Which line of the detector loses the beats behind the false rate alerts the beat model check leaves, and why
the size memory turns real beats down.

    python experiments/missed_beats_why.py
    python experiments/missed_beats_why.py --records 5        # a quick look
    python experiments/missed_beats_why.py --trust            # the same windows with qrs_detect.MEMORY_TRUST on

Why. alerts_left.py sorted the false brady and absence alerts the check leaves by beat size: "half size" (the
beats the detector missed were under half the size of those it found), "floor" and "missed". That says how big
the missed beats were, not which line of rules/qrs_detect.py turned each one down. The line-by-line reading of
5 Dec 2026 named the candidates; this measures them, on the same windows. It changes nothing and judges nothing.

Part 1, the line. For every false alert in alerts_left.json (its question 2), on the alert's 40 s window:
  - the detector as deployed (rate_engine.detect_beats) runs again with its trace on (qrs_detect.detect_qrs,
    trace=...), after a check that it gives the same beats as without the trace;
  - every labelled beat it missed (no beat within 150 ms, EC57) gets the line that turned it down, read from
    the trace of the candidate whose R is nearest it (within 150 ms). The first that applies, in this order:
      EC13 floor     under 0.15 mV peak to valley when it was considered (big_enough): never counted, by the
                     standard
      size rule      passed a recovery's threshold (search-back, the stall rule or re-learning) but was under
                     half the size the detector remembered in this window (like_this_patient)
      took another   a search-back took an earlier candidate instead, and this one was not looked at again
      threshold      under threshold 1 (about a quarter of the recent beats' level in the integrated signal)
                     and not taken back by a search-back or re-learning
      other          the refractory period or the T-wave check (neither expected: see TRACE_EVENTS)
      not candidate  no peak of the integrated signal near it (find_peaks keeps only the larger of two peaks
                     closer than 231 ms)
  - per alert: the reason behind most of its missed beats, and whether a re-learning was undone in the window
    (it found nothing of the remembered size, so the old levels came back and the window can stay stuck);
  - what if, as a diagnostic only, the size rule were off (qrs_detect.AMP_RECOVER_FRACTION = 0): does the
    alert's finding leave its window? Not a proposed change: the size rule is what keeps P waves from being
    counted in a real pause (tests/test_rules.py, section 8b).
A beat's reason is the first line that stopped it. One line can also stop beats through another: a beat the size
rule keeps out leaves the levels high, so the beats after it can fail at the threshold. The what-if counts that
whole effect for the size rule, per alert; the reasons count the first stop, per beat.

Part 2, the memory (added 5 Dec 2026, after part 1 found the size rule behind 59% of the missed beats). The size
memory holds the last 8 beats accepted the normal way that look like the usual beat (qrs_detect.remember); its
first beat goes in unchecked, and only beats accepted the normal way ever enter it. For every labelled beat the
size rule turned down, the trace gives the remembered size (m) and the beats the memory held at that moment
(replayed from the trace's memory events). What was behind it, by what the memory held, the first that applies
(set before looking):
  not labelled        most remembered beats (ties included) are not near a label (150 ms): artifact or noise
                      taken as a beat, or beats nobody labelled
  other labels        most are labelled, and mostly not as the patient's usual beat (N, L, R, B): V, S, Q...
  usual beats, and then, by the median size of labelled beats near them (the 8 nearest each, itself left out):
    big usual beats     m is over twice the size of the beats around the remembered ones: they were big
                        beats when they went in
    beats got smaller   ... not, but over twice the size of the 8 beats nearest the turned-down one: the beats
                        got smaller since
    small among bigger  neither: the beats around this one would pass, it is a small beat among bigger ones
"Twice" is the size rule's own half (qrs_detect.AMP_RECOVER_FRACTION); 8 is the memory's own length. Also, per
window: the first beat that went into the memory (its label, or "not labelled"); and m against the median of the
8 labelled beats nearest each turned-down beat. Sizes are peak to valley over +/- 60 ms (rate_engine), as the
detector reads them.

Part 3, the memory at each turn-down (added 5 Dec 2026, after part 2 found the memory holding mostly beats that
are not the patient's usual ones: Icentia11k's "Q", unclassifiable, 78%; not labelled 20%). For every labelled
beat the size rule turned down:
  - how many beats the memory held (it holds up to 8);
  - m against the beats around the remembered ones when they went in (the median of the 8 labelled beats nearest
    each, itself left out), for every kind of memory: over twice, the remembered beats were out of place among
    the beats of their own time (a usual beat then would have been turned down too); under twice, the beats
    around them were as big then (the signal itself was bigger then, or as noisy);
  - the turned-down beat's own label.
And pictures of up to 12 of the false alerts whose main reason is the size rule, by what the memory held (PICS),
one patient each, spread over the patients: the ECG, the labels by kind, the detector's beats, the beats the
size rule turned down, and the beats in the memory at the first turn-down.

--trust: the same windows with the size memory that must earn its say (qrs_detect.MEMORY_TRUST on): how many of
the false findings stay. A look at the windows the change was formed on, never its verdict
(experiments/memory_trust_eval.py judges it on new patients). Written apart: missed_beats_why_trust.json and
missed_beats_why_trust/.

Reads checkpoints/beat_check/alerts_left/alerts_left.json and the same records (as alerts_left.py loads them);
writes checkpoints/beat_check/missed_beats_why.json and the pictures in checkpoints/beat_check/missed_beats_why/.
No model and no gate: seconds to minutes.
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

import rate_alert_why as W  # noqa: E402

from munji_ai import config as C  # noqa: E402

FS = C.TARGET_FS
TOL = W.TOL                                          # 150 ms, EC57
WIN = int(C.RULES_WINDOW_SEC * FS)
LEFT = Path("checkpoints/beat_check/alerts_left/alerts_left.json")
EXTRA = Path("data/beat_check_extra")                # where beat_check_more.py fetched the new patients
OUT = Path("checkpoints/beat_check")
OUT_FILE = "missed_beats_why.json"
REASONS = ("EC13 floor", "size rule", "took another", "threshold", "other", "not candidate")
FLOOR = {"floor", "search-back: floor", "relearn: floor"}
SIZE = {"size rule", "search-back: size rule", "relearn: size rule"}
OTHER = {"refractory", "relearn: refractory", "T wave"}
GROUPS = ("QRS < 0.5 mV", "0.5 to 1 mV", "1 mV or more", "no template")
MEMORY_IN = {"memory: first", "memory: added"}
MEMORY_LEN = 8                                       # as qrs_detect.remember keeps (checked by the replay)
NEAREST = 8                                          # labelled beats around a turned-down beat: the memory's length
USUAL = set("NLRB")                                  # the patient's own conducted beat: normal, bundle branch block
MEMORY_CAUSES = ("not labelled", "other labels", "big usual beats", "beats got smaller", "small among bigger")
HELD_BINS = ((1, 1), (2, 2), (3, 4), (5, 8))         # beats in the memory at a turn-down
PICS = (("other labels", 6), ("not labelled", 3), ("big usual beats", 1), ("beats got smaller", 1),
        ("small among bigger", 1))                   # pictures by what the memory held: up to 12 alerts
PER_PAGE = 6
PIC_DIR = "missed_beats_why"
LABEL_COLOURS = {"N": "#009E73", "Q": "#0072B2", "V": "#CC79A7", "S": "#E69F00"}   # Okabe-Ito, colour-blind safe
OTHER_COLOUR, TURNED_COLOUR = "#999999", "#D55E00"


# ------------------------------------------------------------------ the reading of a trace (pure)
def reason_of(events: list) -> str:
    """The line that turned a missed beat down, from the trace events of its candidate."""
    ev = set(events)
    if ev & FLOOR:
        return "EC13 floor"
    if ev & SIZE:
        return "size rule"
    if "search-back took another beat" in ev:
        return "took another"
    if ev and ev <= OTHER:
        return "other"
    return "threshold"


def candidate_events(trace: list) -> dict:
    """The trace's event indices by candidate, keyed (candidate, R)."""
    by = {}
    for i, e in enumerate(trace):
        by.setdefault((int(e[0]), int(e[1])), []).append(i)
    return by


def nearest(label: int, by: dict, tol: int = TOL):
    """The event indices of the candidate whose R is nearest the label (within tol), or None."""
    best, dist = None, tol + 1
    for (_, r), idx in sorted(by.items()):
        if abs(r - label) < dist:
            best, dist = idx, abs(r - label)
    return best


def attribute(label: int, trace: list, by: dict | None = None) -> str:
    idx = nearest(label, candidate_events(trace) if by is None else by)
    return "not candidate" if idx is None else reason_of([trace[i][2] for i in idx])


def main_of(items: list, order: tuple) -> str:
    """The item behind most of an alert's beats (ties: the earlier in order), or "none"."""
    c = Counter(items)
    return min(c, key=lambda k: (-c[k], order.index(k))) if c else "none"


def main_reason(reasons: list) -> str:
    return main_of(reasons, REASONS)


def group_of(size) -> str:
    if size is None or not np.isfinite(size):
        return "no template"
    return "QRS < 0.5 mV" if size < 0.5 else "0.5 to 1 mV" if size < 1.0 else "1 mV or more"


# ------------------------------------------------------------------ the memory (pure)
def memory_at(trace: list) -> tuple:
    """The beats the size memory held, [(R, size)], at each size-rule event (by event index), replayed from the
    trace's memory events; and whether the replay gives the median the trace recorded at every event."""
    held, at, ok = [], {}, True
    for i, (_, r, what, size, mem) in enumerate(trace):
        med = float(np.median([s for _, s in held])) if held else None
        ok = ok and (med is None) == (mem is None) and (med is None or abs(med - mem) <= 1e-9)
        if what in SIZE:
            at[i] = list(held)
        if what in MEMORY_IN or what == "memory: carried":
            held.append((int(r), float(size)))
            del held[:-MEMORY_LEN]
        elif what == "memory: restarted":
            held = [(int(r), float(size))]
        elif what == "memory: aged out" and held:
            held.pop(0)
    return at, ok


def label_of(pos: int, ann: np.ndarray, sym, tol: int = TOL):
    """The symbol of the nearest label within tol of pos, or None."""
    if ann.size == 0:
        return None
    j = int(np.argmin(np.abs(ann - pos)))
    return str(sym[j]) if abs(int(ann[j]) - pos) <= tol else None


def nearest_sizes(pos: int, ann: np.ndarray, sizes: np.ndarray) -> np.ndarray:
    """The sizes of the NEAREST labelled beats to pos, leaving out any label within TOL of it (itself)."""
    far = np.flatnonzero(np.abs(ann - pos) > TOL)
    return sizes[far[np.argsort(np.abs(ann[far] - pos), kind="stable")[:NEAREST]]]


def memory_cause(held: list, m: float, j: int, ann: np.ndarray, sizes: np.ndarray, sym, frac: float) -> tuple:
    """Why the remembered size m turned down labelled beat j (an index into ann); held: the memory's beats,
    [(R, size)]. Returns (cause, m over the median size of the NEAREST labelled beats to j, m over the median size
    of the labelled beats around the remembered ones, the remembered beats' labels other than usual ones); a ratio
    is None where there is nothing to divide by."""
    near = nearest_sizes(int(ann[j]), ann, sizes)
    local = float(np.median(near)) if near.size else float(np.median(sizes))
    ratio = m / local if local > 0 else None
    if not held:                                     # only with a patch-on size, which the app does not pass
        return "none", ratio, None, []
    around = np.concatenate([nearest_sizes(r, ann, sizes) for r, _ in held])
    then = float(np.median(around)) if around.size else local
    then_ratio = m / then if then > 0 else None
    labs = [label_of(r, ann, sym) for r, _ in held]
    n_none = sum(s is None for s in labs)
    n_usual = sum(s in USUAL for s in labs)
    if 2 * n_none >= len(labs):
        cause = "not labelled"
    elif len(labs) - n_none - n_usual > n_usual:
        cause = "other labels"
    else:
        cause = ("big usual beats" if frac * m > then else "beats got smaller" if frac * m > local
                 else "small among bigger")
    return cause, ratio, then_ratio, [s for s in labs if s is not None and s not in USUAL]


# ------------------------------------------------------------------ one window
def has_alert_finding(rep, family: str) -> bool:
    return any(f.family == family and f.notify for f in rep.findings)


def window_detail(x: np.ndarray, ann: np.ndarray, sym) -> dict:
    """The detector on one window with its trace on, the line behind each missed labelled beat, and for each the
    size rule turned down: (index into ann, the memory's beats, the remembered size, then memory_cause's four)."""
    from munji_ai.rules import qrs_detect as Q
    from munji_ai.rules import rate_engine as R

    trace = []
    peaks, _ = Q.detect_qrs(x, FS, min_amp_mv=C.QRS_MIN_AMP_MV, count_rejected=True, trace=trace)
    by = candidate_events(trace)
    lost = np.flatnonzero(~W.near(ann, peaks))
    reasons = [attribute(int(ann[j]), trace, by) for j in lost]
    sizes = R.qrs_amplitudes_mv(x, ann, FS) if ann.size else np.zeros(0)
    at, replay_ok = memory_at(trace)
    turned = []
    for j, why in zip(lost, reasons):
        if why == "size rule":
            i = next(k for k in nearest(int(ann[j]), by) if trace[k][2] in SIZE)
            turned.append((int(j), at[i], trace[i][4])
                          + memory_cause(at[i], trace[i][4], int(j), ann, sizes, sym, Q.AMP_RECOVER_FRACTION))
    return {"trace": trace, "peaks": peaks, "lost": lost, "reasons": reasons, "turned": turned,
            "replay_ok": bool(replay_ok)}


def window_job(x: np.ndarray, ann: np.ndarray, family: str, sym=None) -> dict:
    """One false alert's window: each missed labelled beat with its reason and size, the memory behind each the
    size rule turned down, and the what-if. sym: the labels' symbols (None: not known, read as "?")."""
    from munji_ai.rules import qrs_detect as Q
    from munji_ai.rules import rate_engine as R

    x, ann = np.asarray(x, float), np.asarray(ann, np.int64)
    sym = np.asarray(["?"] * ann.size if sym is None else sym, dtype=object)
    d = window_detail(x, ann, sym)
    trace, peaks, lost, reasons, turned = d["trace"], d["peaks"], d["lost"], d["reasons"], d["turned"]
    replay_ok = d["replay_ok"]
    same = bool(np.array_equal(peaks, R.detect_beats(x, FS)[0]))
    missed = ann[lost]
    amps = R.qrs_amplitudes_mv(x, missed, FS) if missed.size else np.zeros(0)
    causes = [t[3] for t in turned]
    other = Counter(s for t in turned for s in t[6])
    ratios = [round(float(t[4]), 3) for t in turned if t[4] is not None]
    then_by = {}
    for t in turned:
        if t[5] is not None:
            then_by.setdefault(t[3], []).append(round(float(t[5]), 3))
    first = next((e for e in trace if e[2] == "memory: first"), None)
    first_in = "none" if first is None else (label_of(int(first[1]), ann, sym) or "not labelled")

    keep = Q.AMP_RECOVER_FRACTION
    try:
        base = has_alert_finding(R.analyse(x, FS), family)
        Q.AMP_RECOVER_FRACTION = 0.0
        off = has_alert_finding(R.analyse(x, FS), family)
    finally:
        Q.AMP_RECOVER_FRACTION = keep
    return {"family": family, "labelled": int(ann.size), "found": int(ann.size - missed.size),
            "reasons": dict(Counter(reasons)), "main": main_reason(reasons),
            "amps_mv": {k: [round(float(a), 3) for a, r in zip(amps, reasons) if r == k] for k in set(reasons)},
            "undone": any(e[2] == "relearn: undone" for e in trace), "same": same,
            "finding": base, "finding_size_rule_off": off,
            "memory": dict(Counter(causes)), "memory_main": main_of(causes, MEMORY_CAUSES + ("none",)),
            "ratios": ratios,
            "other_labels": dict(other), "first_in_memory": first_in, "replay_ok": bool(replay_ok),
            "held_n": [len(t[1]) for t in turned], "then_by": then_by,
            "turned_labels": dict(Counter(str(sym[t[0]]) for t in turned))}


# ------------------------------------------------------------------ one record
def labels_with_symbols(ds: str, name: str, raw: Path, n_out: int) -> tuple:
    """Every labelled beat (sample at TARGET_FS) and its symbol, sorted by sample, read as
    eval_rules_holter.annotated_beats reads them (record_job checks they are the same beats)."""
    import wfdb

    from munji_ai.eval import eval_rules_holter as H

    hea = next(H.dataset_dir(H.get(ds), raw).rglob(f"{name}.hea"))
    stem = str(hea.with_suffix(""))
    n_in = wfdb.rdheader(stem).sig_len
    for ext in ("atr", "ecg", "qrs"):
        try:
            ann = wfdb.rdann(stem, ext)
        except Exception:                                  # noqa: BLE001
            continue
        sym = np.asarray(ann.symbol)
        keep = np.isin(sym, list(H.BEAT_SYMBOLS))
        if keep.any():
            pos = np.round(np.asarray(ann.sample)[keep] * n_out / max(n_in, 1)).astype(np.int64)
            o = np.argsort(pos, kind="stable")
            return pos[o], sym[keep][o]
    return np.zeros(0, np.int64), np.zeros(0, dtype=object)


def set_trust(on: bool) -> None:
    from munji_ai.rules import qrs_detect as Q

    Q.MEMORY_TRUST = bool(on)


def record_job(args: tuple) -> tuple:
    """Every false alert of one record; a sixth item, true, runs it with qrs_detect.MEMORY_TRUST on."""
    key, ds, name, raw, items = args[:5]
    set_trust(len(args) > 5 and args[5])
    try:
        sig, beats, _ = W.load(name, raw, ds)
        beats = np.sort(np.asarray(beats, np.int64))
        pos, sym = labels_with_symbols(ds, name, raw, len(sig))
        symbols_ok = bool(np.array_equal(pos, beats))
        out = []
        for it in items:
            s = int(it["start"])
            x = sig[s:s + WIN]
            sel = (beats >= s) & (beats < s + WIN)
            ann = beats[sel] - s
            r = window_job(x, ann, it["family"], sym[sel] if symbols_ok else None)
            r.update(t=float(it["t"]), start=s, symbols_ok=symbols_ok,
                     labels_as_left=[int(v) for v in ann] == [int(v) for v in it["labels"]])
            out.append(r)
        return key, out, ""
    except Exception as e:                                   # report, do not stop the run
        return key, None, f"{type(e).__name__}: {e}"
    finally:
        set_trust(False)


def run_jobs(jobs: list, workers: int, per: dict, notes: list, t0: float) -> None:
    import missed_beats_why as M                         # by module name, so spawned workers find it

    if workers <= 1:
        results = map(M.record_job, jobs)
    else:
        import multiprocessing

        ex = ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"))
        results = (f.result() for f in as_completed([ex.submit(M.record_job, j) for j in jobs]))
    for i, (key, r, note) in enumerate(results):
        if r is None:
            notes.append(f"{key}: {note}")
        else:
            per[key] = r
        print(f"  {i + 1}/{len(jobs)}  {key}  {time.time() - t0:.0f} s" + (f"  ({note})" if note else ""), flush=True)
    if workers > 1:
        ex.shutdown()


# ------------------------------------------------------------------ what it shows
def summary(per: dict, sizes: dict) -> list:
    alerts = [(k, a) for k, rs in per.items() for a in rs]
    if not alerts:
        return ["no false alert to explain"]

    def counts(sel) -> Counter:
        c = Counter()
        for _, a in sel:
            c.update(a["reasons"])
        return c

    def line(c: Counter) -> str:
        n = sum(c.values())
        return "; ".join(f"{k} {c[k]} ({100 * c[k] / n:.0f}%)" for k in REASONS if c.get(k)) if n else "none"

    fam = Counter(a["family"] for _, a in alerts)
    allc = counts(alerts)
    lines = [f"{len(alerts)} false alerts ({', '.join(f'{f} {n}' for f, n in sorted(fam.items()))}), "
             f"{sum(allc.values())} labelled beats missed in their windows",
             "Missed beats, by the line that turned them down:",
             "  all:     " + line(allc)]
    for f in sorted(fam):
        lines.append(f"  {f + ':':<8} " + line(counts([z for z in alerts if z[1]["family"] == f])))
    lines.append("  by the patient's signal at patch-on:")
    for g in GROUPS:
        sel = [z for z in alerts if group_of(sizes.get(z[0])) == g]
        if sel:
            lines.append(f"    {g} ({len(sel)} alerts): " + line(counts(sel)))
    mains = Counter(a["main"] for _, a in alerts)
    lines.append("False alerts, by the reason behind most of their missed beats: "
                 + "; ".join(f"{k} {mains[k]}" for k in REASONS + ("none",) if mains.get(k)))
    lines.append(f"  a re-learning undone in the window (it can stay stuck): "
                 f"{sum(a['undone'] for _, a in alerts)} of {len(alerts)}")
    gone = [(k, a) for k, a in alerts if a["finding"] and not a["finding_size_rule_off"]]
    by_f = Counter(a["family"] for _, a in gone)
    lines.append(f"What if the size rule were off (a diagnostic, not a change): the alert's finding leaves its window "
                 f"in {len(gone)} of {len(alerts)} ("
                 + ", ".join(f"{f} {by_f.get(f, 0)} of {n}" for f, n in sorted(fam.items())) + ")")
    lines.append(f"Checks: the trace changed no beat in {sum(a['same'] for _, a in alerts)} of {len(alerts)} windows; "
                 f"the alert's finding is in its window in {sum(a['finding'] for _, a in alerts)}; "
                 f"labels as in alerts_left.json in {sum(a['labels_as_left'] for _, a in alerts)}")
    return lines


def memory_summary(per: dict) -> list:
    alerts = [a for rs in per.values() for a in rs]
    c, other, ratios = Counter(), Counter(), []
    for a in alerts:
        c.update(a["memory"])
        other.update(a["other_labels"])
        ratios += a["ratios"]
    n = sum(c.values())
    if not n:
        return ["no labelled beat turned down by the size rule"]

    def share(k) -> str:
        return f"{c.get(k, 0)} ({100 * c.get(k, 0) / n:.0f}%)"

    q = np.percentile(ratios, [10, 50, 90]) if ratios else [np.nan] * 3
    labs = ", ".join(f"{k} {v}" for k, v in other.most_common()) or "none"
    lines = [f"{n} labelled beats the size rule turned down, in {sum(1 for a in alerts if a['memory'])} false alerts",
             f"The remembered size against the 8 labelled beats nearest each: {q[1]:.1f}x their median "
             f"(10% of the beats {q[0]:.1f}x or less, 90% {q[2]:.1f}x or less)",
             "What was behind each, by what the memory held (most of its beats):",
             "  not labelled beats (artifact or noise taken as a beat, or beats nobody labelled): "
             + share("not labelled"),
             f"  other beat labels ({labs}): " + share("other labels"),
             "  the patient's usual beats (N, L, R, B):",
             "    over twice the size of the beats around them when they went in: " + share("big usual beats"),
             "    of their size then; the 8 beats nearest this one under half (the beats got smaller): "
             + share("beats got smaller"),
             "    the 8 nearest would pass (a small beat among bigger ones): " + share("small among bigger")]
    if c.get("none"):
        lines.append(f"  the memory started from a patch-on size (not expected): {share('none')}")
    mains = Counter(a["memory_main"] for a in alerts if a["main"] == "size rule")
    lines.append(f"False alerts whose main reason is the size rule ({sum(mains.values())}), by what was behind most "
                 "of their turned-down beats: "
                 + "; ".join(f"{k} {mains[k]}" for k in MEMORY_CAUSES + ("none",) if mains.get(k)))
    first = Counter(a["first_in_memory"] for a in alerts)
    lines.append(f"The first beat into the memory, per window ({len(alerts)}): "
                 + "; ".join(f"{k} {v}" for k, v in first.most_common()))
    lines.append(f"Checks: the memory replayed as the detector held it in {sum(a['replay_ok'] for a in alerts)} of "
                 f"{len(alerts)} windows; labels with their symbols in {sum(a['symbols_ok'] for a in alerts)} of "
                 f"{len(alerts)}")
    return lines


def held_summary(per: dict) -> list:
    """Part 3: the memory at each turn-down."""
    from munji_ai.rules import qrs_detect as Q

    alerts = [a for rs in per.values() for a in rs]
    held = [h for a in alerts for h in a["held_n"]]
    if not held:
        return ["no labelled beat turned down by the size rule"]
    twice = 1.0 / Q.AMP_RECOVER_FRACTION

    def pct(k: int, n: int) -> str:
        return f"{k} ({100 * k / n:.0f}%)" if n else "0"

    bins = [(f"{lo}" if lo == hi else f"{lo} to {hi}", sum(lo <= h <= hi for h in held)) for lo, hi in HELD_BINS]
    lines = [f"{len(held)} turn-downs by the size rule; beats in the memory then: "
             + "; ".join(f"{b} {pct(k, len(held))}" for b, k in bins)]
    by = {}
    for a in alerts:
        for k, v in a["then_by"].items():
            by.setdefault(k, []).extend(v)
    allv = [v for vs in by.values() for v in vs]
    if allv:
        q = np.percentile(allv, [10, 50, 90])
        over = sum(v > twice for v in allv)
        lines += [f"The remembered size against the labelled beats around the remembered ones when they went in: "
                  f"{q[1]:.1f}x their median (10% of the turn-downs {q[0]:.1f}x or less, 90% {q[2]:.1f}x or less)",
                  f"  over twice, out of place among the beats of their own time: {pct(over, len(allv))}; twice or "
                  f"under, the beats around them as big then: {pct(len(allv) - over, len(allv))}",
                  "  by what the memory held: "
                  + "; ".join(f"{k} {np.median(by[k]):.1f}x, over twice "
                              f"{pct(sum(v > twice for v in by[k]), len(by[k]))}"
                              for k in MEMORY_CAUSES + ("none",) if by.get(k))]
    labs = Counter()
    for a in alerts:
        labs.update(a["turned_labels"])
    lines.append("The turned-down beats' own labels: "
                 + "; ".join(f"{k} {pct(v, sum(labs.values()))}" for k, v in labs.most_common()))
    return lines


# ------------------------------------------------------------------ the pictures
def patient_of(key: str) -> str:
    """The patient behind a record key: icentia_new/p08717_s00 is p08717; other records are their own."""
    tag, name = key.split("/", 1)
    return name.split("_s")[0] if tag.startswith("icentia") else name


def spread(items: list, n: int) -> list:
    """Up to n of [(key, index)], each from a different patient, spread evenly over the patients in sorted order."""
    by = {}
    for it in items:
        by.setdefault(patient_of(it[0]), []).append(it)
    pats = sorted(by)
    if not pats or n <= 0:
        return []
    pick = sorted({int(round(v)) for v in np.linspace(0, len(pats) - 1, min(n, len(pats)))})
    return [by[pats[p]][0] for p in pick]


def choose_pictures(per: dict) -> list:
    """[(key, index)] of the false alerts to draw: those whose main reason is the size rule, PICS of each kind."""
    out = []
    for cause, n in PICS:
        out += spread([(k, i) for k, rs in sorted(per.items()) for i, a in enumerate(rs)
                       if a["main"] == "size rule" and a["memory_main"] == cause], n)
    return out


def draw_strip(ax, x: np.ndarray, ann: np.ndarray, sym, d: dict, head: str, cause: str) -> None:
    """One window: the ECG; the labels under it by kind; over it the detector's beats and the beats the size rule
    turned down; the memory's beats at the first turn-down circled at their peak. cause: what was behind most of the
    window's turn-downs (part 2)."""
    tt = np.arange(len(x)) / FS
    top, bot = float(np.max(x)), float(np.min(x))
    h = max(top - bot, 0.2)
    ax.plot(tt, x, lw=0.6, color="0.25")
    for k in [*LABEL_COLOURS, None]:
        m = np.isin(sym, list(LABEL_COLOURS), invert=True) if k is None else sym == k
        if np.any(m):
            ax.vlines(ann[m] / FS, bot - 0.14 * h, bot - 0.04 * h, color=LABEL_COLOURS.get(k, OTHER_COLOUR), lw=1.4)
    ax.vlines(np.asarray(d["peaks"]) / FS, top + 0.04 * h, top + 0.14 * h, color="black", lw=1.2)
    turned = d["turned"]
    if turned:
        ax.vlines(ann[[t[0] for t in turned]] / FS, top + 0.18 * h, top + 0.28 * h, color=TURNED_COLOUR, lw=1.4)
        _, held, m, _, ratio = turned[0][:5]
        half = int(C.QRS_AMP_HALF_MS / 1000 * FS)
        rs = np.asarray([r for r, _ in held], np.int64)
        if rs.size:
            segs = [x[max(0, r - half):r + half + 1] for r in rs]
            ys = [float(g[np.argmax(np.abs(g - np.median(x)))]) for g in segs]
            ax.plot(rs / FS, ys, ls="none", marker="o", mfc="none", mec="black", ms=7, mew=1.2)
        note = (f"behind most turn-downs: {cause}; at the first, the memory held {len(held)} "
                f"beat{'' if len(held) == 1 else 's'}, {m:.2f} mV"
                + (f", {ratio:.1f}x the 8 labels nearest" if ratio else ""))
    else:
        note = "no beat turned down by the size rule"
    ax.set_title(f"{head}; {note}", fontsize=8, loc="left")
    ax.set_xlim(0, len(x) / FS)
    ax.set_ylim(bot - 0.18 * h, top + 0.32 * h)
    ax.set_ylabel("mV", fontsize=8)
    ax.tick_params(labelsize=8)


def pictures(per: dict, jobs: dict, out: Path) -> list:
    """The strips of choose_pictures, PER_PAGE to a file; jobs: record_job's arguments by record key."""
    chosen = choose_pictures(per)
    if not chosen:
        return []
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    handles = ([Line2D([], [], color=c, lw=2) for c in [*LABEL_COLOURS.values(), OTHER_COLOUR, "black",
                                                         TURNED_COLOUR]]
               + [Line2D([], [], ls="none", marker="o", mfc="none", mec="black", ms=7, mew=1.2)])
    names = ([f"label {k}" for k in LABEL_COLOURS] + ["other label", "the detector's beats",
                                                      "turned down by the size rule",
                                                      "in the memory at the first turn-down"])
    out.mkdir(parents=True, exist_ok=True)
    files, cache = [], {}
    for page in range(0, len(chosen), PER_PAGE):
        part = chosen[page:page + PER_PAGE]
        fig, axes = plt.subplots(len(part), 1, figsize=(12, 2.3 * len(part) + 0.5), squeeze=False)
        for ax, (key, i) in zip(axes[:, 0], part):
            a = per[key][i]
            _, ds, name, raw = jobs[key][:4]
            if key not in cache:
                sig, beats, _ = W.load(name, raw, ds)
                beats = np.sort(np.asarray(beats, np.int64))
                pos, sym = labels_with_symbols(ds, name, raw, len(sig))
                cache[key] = (sig, beats, sym if np.array_equal(pos, beats) else None)
            sig, beats, sym = cache[key]
            s = int(a["start"])
            x = np.asarray(sig[s:s + WIN], float)
            sel = (beats >= s) & (beats < s + WIN)
            ann = beats[sel] - s
            sy = np.asarray(sym[sel] if sym is not None else ["?"] * ann.size, dtype=object)
            draw_strip(ax, x, ann, sy, window_detail(x, ann, sy), f"{key} at {a['t']:.0f} s, {a['family']}",
                       a["memory_main"])
        axes[-1, 0].set_xlabel("s (the 40 s window ending at the alert)", fontsize=8)
        fig.legend(handles, names, loc="upper center", ncol=4, frameon=False, fontsize=8)
        fig.tight_layout(rect=(0, 0, 1, 1 - 0.55 / (2.3 * len(part) + 0.5)))
        f = out / f"memory_{page // PER_PAGE + 1}.png"
        fig.savefig(f, dpi=110)
        plt.close(fig)
        files.append(str(f))
    return files


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--left", type=Path, default=LEFT, help="alerts_left.py's results")
    ap.add_argument("--raw", type=Path, default=C.RAW_DIR)
    ap.add_argument("--extra", type=Path, default=EXTRA)
    ap.add_argument("--records", type=int, default=-1, help="only the first N records (-1: all)")
    ap.add_argument("--workers", type=int, default=max(1, min(4, (os.cpu_count() or 2) - 1)))
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--trust", action="store_true", help="qrs_detect.MEMORY_TRUST on (a look, not the verdict)")
    a = ap.parse_args(argv)

    if not a.left.exists():
        print(f"no {a.left}: run experiments/alerts_left.py first")
        return 1
    res = json.loads(a.left.read_text())
    recs = {k: r for k, r in sorted(res.get("records", {}).items()) if r.get("left")}
    if a.records >= 0:
        recs = dict(list(recs.items())[:a.records])
    jobs = []
    for key, r in recs.items():
        tag, name = key.split("/", 1)
        ds = "icentia11k" if tag == "icentia_new" else tag
        jobs.append((key, ds, name, a.extra if tag == "icentia_new" else a.raw, r["left"], a.trust))
    if a.workers > 1:
        os.environ.setdefault("OMP_NUM_THREADS", "1")
    print(f"  {sum(len(j[4]) for j in jobs)} false alerts in {len(jobs)} records; {a.workers} workers", flush=True)
    t0 = time.time()
    per, notes = {}, []
    run_jobs(jobs, a.workers, per, notes, t0)
    sizes = {k: r.get("size_mv") for k, r in recs.items()}
    lines = summary(per, sizes)
    if notes:
        lines.append("records not run: " + "; ".join(notes[:10]) + (" ..." if len(notes) > 10 else ""))
    mlines = memory_summary(per) if per else []
    hlines = held_summary(per) if per else []
    files = []
    pic_dir, out_file = (PIC_DIR + "_trust", OUT_FILE.replace(".json", "_trust.json")) if a.trust else (PIC_DIR,
                                                                                                         OUT_FILE)
    if per:
        set_trust(a.trust)
        try:
            files = pictures(per, {j[0]: j for j in jobs}, a.out / pic_dir)
            hlines.append(f"Pictures: {len(files)} file(s) in {a.out / pic_dir}" if files else "Pictures: none to draw")
        except Exception as e:                               # the numbers stand without them
            hlines.append(f"Pictures not drawn: {type(e).__name__}: {e}")
        finally:
            set_trust(False)
    if a.trust:
        alerts = [z for rs in per.values() for z in rs]
        fam = Counter(z["family"] for z in alerts)
        stay = Counter(z["family"] for z in alerts if z["finding"])
        lines.insert(0, f"WITH qrs_detect.MEMORY_TRUST ON (a look at the windows the change was formed on): the "
                        f"finding stays in {sum(stay.values())} of {len(alerts)} false alerts ("
                        + ", ".join(f"{f} {stay.get(f, 0)} of {n}" for f, n in sorted(fam.items())) + ")")
    print("\nWHICH LINE LOSES THE BEATS BEHIND THE FALSE ALERTS LEFT\n" + "\n".join(lines))
    print("\nWHY THE REMEMBERED SIZE TURNS REAL BEATS DOWN\n" + "\n".join(mlines))
    print("\nTHE MEMORY AT EACH TURN-DOWN\n" + "\n".join(hlines))
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / out_file).write_text(json.dumps({"lines": lines, "memory_lines": mlines, "held_lines": hlines,
                                              "pictures": files, "left": str(a.left), "trust": a.trust,
                                              "records": per, "notes": notes, "sizes": sizes},
                                             indent=1, default=float))
    print(f"\n{time.time() - t0:.0f} s; results in {a.out / out_file}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
