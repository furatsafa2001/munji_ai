"""CinC 2015's rate alarms judged by the app's own rules beside the Challenge's: the beats measured on the pulse wave
(the arterial pressure, else the photoplethysmogram), what the app's rules say was due from those beats, and what the
app sent.

    python experiments/cinc_by_our_rules.py

Why. Every evaluation counts the app against CinC 2015's expert labels, and the experts labelled by the Challenge's
definitions (its page, Table 1): asystole is no QRS for at least 4 s, extreme bradycardia a heart rate lower than
40 bpm for 5 consecutive beats, extreme tachycardia higher than 140 bpm for 17 consecutive beats; the event's onset
lies within the 10 s before the alarm, at 5 min. The app sends on its own rules (rate_engine.NOTIFY): a pause over 3 s
and an asystole over 6 s (config.PAUSE_WARNING_SEC, ASYSTOLE_CRITICAL_SEC, 2018 ESC), a bradycardia under 40 bpm held
30 s and a profound one at 30 bpm or under held 30 s (NOTIFY_BRADY_URGENT_BPM, NOTIFY_BRADY_EMERGENT_BPM,
NOTIFY_SUSTAIN_SEC), a tachycardia of 180 bpm or more held 30 s (NOTIFY_TACHY_URGENT_BPM). So an alarm true by the
Challenge can be not due by the app's rules (by design), and one false by it can hold something the app's rules call
due (a pause of 3 to 4 s). This counts both, beside the Challenge's count, from beats the app did not find.

The reference: the beats on the pulse wave. Each record holds one or more pulsatile waveforms beside its two ECG leads
(the Challenge's page); the arterial pressure (ABP) is read when it is there and whole, else the photoplethysmogram
(PLETH) (ours: the arterial line moves less). Pulses found by Zong et al. 2003 (wabp, the open-source onset detector),
at 250 Hz: the low-pass y[n] = 2y[n-1] - y[n-2] + x[n] - 2x[n-5] + x[n-10]; the slope sum function (SSF), the rises of
y summed over 128 ms (32 samples); a pulse where SSF crosses 60% of its base, kept when SSF rises by VALIDATE_FRAC of
the base or more within 150 ms either side of the crossing; 300 ms closed after each pulse; the base moved 10% of the
way to each pulse's SSF peak (wabp.m). Ours, and said so: a pulse's time is the steepest point of its rise within
128 ms of the crossing, less the filter's delay (4 samples) (Zong's onset, where SSF passes 1% of its peak, moves with
the noise on a small pulse and with the pulse before at a fast rate; the steepest rise is one of the usual marks of a
pulse's arrival, and the delay below is measured to the same mark, so only its steadiness counts); the base starts at
the median of the SSF peaks of the 2 s blocks from REF_FROM_SEC to the first window (Zong starts it at 3 times the
mean SSF of the first 10 s: the same pulse peak, but one flush of the arterial line there would set it far too high);
no pulse is taken at the read's start until SSF is under the threshold (one may be half way); after each NO_PULSE_SEC
with no pulse (wabp.c lowers its threshold after 2.5 s) the base halves, at most LOWERINGS times, and climbs back with
the pulses that follow; VALIDATE_FRAC (the paper gives no number). A channel is read from REF_FROM_SEC (later, after
its last missing sample, if at least LEARN_MIN_SEC is left before the first window), must be whole from the first
window on, and needs MIN_PULSES pulses in the 50 s before the alarm.

The delay: a pulse reaches the sensor after its QRS. Each record's is the median, over its pulses in the 50 s before
the alarm, of the time back from the pulse's time to the steepest point of the ECG lead read within DELAY_RANGE
before it (ours); measured when DELAY_MIN pulses or more give one and half of them or more lie within DELAY_AGREE of
that median, else the median of the measured delays is used. The reference's beats are the pulses' times less the
delay. Known: a beat in a record's last delay (a quarter of a second or so) would reach the pulse wave only after the
record ends, so a gap still open at the end can read up to that much too long.

Checked against the experts: whether the reference shows the Challenge's event crossing the 10 s before the alarm: a
gap of 4 s or more between its beats (the record's end an edge), or 5 beats spanning over 6 s (under 40 bpm; a gap
still open at the end counts as the next beat when it is longer than 1.5 s), or 17 beats spanning under 16 x 60/140 s
(over 140 bpm). A true alarm where it does not, or a false one where it does, is counted apart (the reference does not
agree with the experts there: a beat too weak to make a pulse, artifact, a pulse with no QRS) and drawn.

The app's rules on the reference: eval_rules_holter.reference_report, the evaluations' own reference (the app's rules,
rate_engine.classify_gap and rate_findings, on given beats, the window's edges counting), on the app's windows (40 s
every 2.5 s from 50 s before the alarm). Due: a kind the app sends for that alarm (eval_rules_challenge2015.NOTIFIED)
in any window.

What the app sent: the app today (now_p) as cinc_asystole_why runs it (template_guard_eval.cinc_job's windows, the
quality gate, the beat model check); sent is a kind of NOTIFIED in a window's report after the check, as the
evaluations count it (the decision layer is not run, as in them). By their definition: raised, as the evaluations count
it (eval_rules_challenge2015.ALARMS in the windows before the alarm). By ours: those windows and, in a long record (30 s
past the alarm, eval_rules_challenge2015.AFTER_SEC; both the ECG and the pulse wave whole to its end), the windows past
it, the same windows for the app and for the reference: a rule held 30 s needs the time.

Each alarm, the first that holds (fixed before looking):
    true: no reference; the reference does not show it; due and sent at the level due (the most urgent kind due, or a
        more urgent one, rate_engine.NOTIFY_LEVELS); due and sent below it; due and not sent; not due, sent; not due,
        the record ends at the alarm (a rule held 30 s, or an asystole over 6 s, cannot be met by data that end within
        10 s of the event's onset); not due.
    false: no reference; the reference shows it; sent and due; sent and not due; due and not sent; neither.

Expected (written before looking):
    the reference shows the event on 85% or more of the true asystole and bradycardia alarms and 70% or more of the
        true tachycardia ones (a beat too weak to make a pulse goes uncounted there), on under 10% of the false ones;
    asystole, true: due on all it shows (a gap of 4 s is a pause); an asystole due on 40 to 70% of them; sent on 80% or
        more (the evaluations: a pause on 17 of 21); sent below the level due on 3 to 8 (the app's longest quiet gap
        under the reference's); due and not sent on 1 to 4;
    bradycardia, true: due on 20 to 50%; the record ends at the alarm on most of the short ones; sent on 80% or more
        of the due;
    tachycardia, true: due on under 15% (180 bpm held 30 s); not due on most of the long ones, the record ends at the
        alarm on most of the short ones;
    false: the app sends on 10 to 40% of the false asystole alarms, a pause due on 0 to 5 of those; on the others
        sent, not due.
Pass bar (before the run, ours): the reference judges a type only where it shows the event on PASS_TRUE or more of its
true alarms read and on PASS_FALSE or under of its false ones read; otherwise that type's counts by the app's rules are
printed and marked as not judged.
Decision (before the run): true alarms due by the app's rules and not sent, where the reference judges, are the app's
misses by its own rules: 0 or 1 a type, and the gap to the Challenge's counts is the lines, the client's choice; more,
and they are the next thing to look at (drawn). False alarms sent and due are false by the Challenge's line only.

Reported: per type and label, the counts above, the names in each group to look at, the pulse channel and the delay.
Drawn: every alarm due and not sent, and every one where the reference does not agree with the experts (at most
MAX_DRAWN of each, by name): the ECG lead read and the beats the app counted, the pulse wave under it with its
pulses' times and the reference's beats, the alarm.

Reads the CinC 2015 training records (--cinc, as detector_compare); writes
checkpoints/cinc_by_our_rules/cinc_by_our_rules.json and its pictures (--out).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import beat_check_eval as BC  # noqa: E402
import carry_fix_eval as CF  # noqa: E402
import cinc_asystole_why as AW  # noqa: E402
import detector_compare as D  # noqa: E402
import template_guard_eval as TG  # noqa: E402

from munji_ai import config as C  # noqa: E402
from munji_ai.eval import eval_rules_challenge2015 as CE  # noqa: E402
from munji_ai.rules import rate_engine as RE  # noqa: E402

FS = C.TARGET_FS
ALARM = D.CINC_BEFORE_SEC                                  # the alarm, 300 s into every record
FIRST = ALARM - CE.LOOKBACK_SEC                            # the first window's start, 50 s before it
VERSION = TG.BASE                                          # now_p, the app today
TYPES = ("asystole", "bradycardia", "tachycardia")         # eval_rules_challenge2015.ALARMS
# the Challenge (its page, Table 1)
ONSET_SEC = 10.0                                           # the event's onset within the 10 s before the alarm
CINC_ASYSTOLE_SEC = 4.0                                    # no QRS for at least 4 s
CINC_BRADY = (40.0, 5)                                     # lower than 40 bpm for 5 consecutive beats
CINC_TACHY = (140.0, 17)                                   # higher than 140 bpm for 17 consecutive beats
DEFINITIONS = {"asystole": "no QRS for 4 s or more", "bradycardia": "under 40 bpm for 5 beats",
               "tachycardia": "over 140 bpm for 17 beats"}
SENDS = {"asystole": f"a pause over {C.PAUSE_WARNING_SEC:g} s, an asystole over {C.ASYSTOLE_CRITICAL_SEC:g} s",
         "bradycardia": f"under {C.NOTIFY_BRADY_URGENT_BPM} bpm held {C.NOTIFY_SUSTAIN_SEC:g} s, profound at "
                        f"{C.NOTIFY_BRADY_EMERGENT_BPM} or under",
         "tachycardia": f"{C.NOTIFY_TACHY_URGENT_BPM} bpm or more held {C.NOTIFY_SUSTAIN_SEC:g} s"}
# the pulse wave: Zong et al. 2003, wabp
PULSE_NAMES = ("ABP", "PLETH")                             # ours: the arterial line first, it moves less
ZONG_FS = 250                                              # Zong 2003's filter and windows are set at 250 Hz
SSF_WIN = 32                                               # 128 ms, Zong 2003
THRESHOLD_FRAC = 0.6                                       # of the base, Zong 2003
VALIDATE_SEC = 0.15                                        # either side of the crossing, Zong 2003
EYE_CLOSE_SEC = 0.3                                        # Zong 2003
FILTER_DELAY = 4                                           # samples: the low-pass is ((1 - z^-5) / (1 - z^-1))^2 / 25
BASE_STEP = 0.1                                            # wabp.m: the base moves 0.1 of the way to each pulse's peak
NO_PULSE_SEC = 2.5                                         # wabp.c (NDP): the threshold is lowered after 2.5 s
LOWERINGS = 2                                              # ours: it halves at most twice
VALIDATE_FRAC = 0.2                                        # ours: the paper gives no number
BLOCK_SEC = 2.0                                            # ours: the base starts at the median of 2 s blocks' peaks
REF_FROM_SEC = 200.0                                       # ours: read from 50 s before the first window
LEARN_MIN_SEC = 10.0                                       # ours, as Zong's 10 s: left before the first window
MIN_PULSES = 10                                            # ours: in the 50 s before the alarm
# the delay from the QRS to the pulse's time (ours)
DELAY_RANGE = (0.08, 0.5)                                  # s before a pulse's time searched for the steepest ECG point
DELAY_AGREE = 0.06                                         # s
DELAY_MIN = 10                                             # pulses
# judged and shown (ours)
PASS_TRUE, PASS_FALSE = 0.80, 0.20                         # the reference judges a type (docstring)
MAX_DRAWN = 20                                             # of each group drawn
PER_PAGE = 5
SHOWN_BEFORE_SEC, SHOWN_AFTER_SEC = 20.0, 10.0
OUT = Path("checkpoints/cinc_by_our_rules")
OUT_FILE = "cinc_by_our_rules.json"
PIC_DIR = "pictures"
TRUE_OUT = ("no reference", "the reference does not show it", "due, sent at the level due", "due, sent below it",
            "due, not sent", "not due, sent", "not due, the record ends at the alarm", "not due")
FALSE_OUT = ("no reference", "the reference shows it", "sent and due", "sent and not due", "due and not sent",
             "neither")
LOOK_AT = (TRUE_OUT[1], TRUE_OUT[3], TRUE_OUT[4], TRUE_OUT[5], FALSE_OUT[1], FALSE_OUT[2], FALSE_OUT[4])
GROUPS = {"due_not_sent": (TRUE_OUT[4], FALSE_OUT[4]), "not_agreeing": (TRUE_OUT[1], FALSE_OUT[1])}
LEFT_OUT = ("no true or false label for a rate alarm", "no ECG lead", "no signal in the 50 s before the alarm")


# ------------------------------------------------------------------ the pulse wave
def zong(p: np.ndarray, fs: int, learn_end: int) -> np.ndarray:
    """The pulses' times (s from p's start) by Zong 2003 as the docstring sets it out; the base starts from the 2 s
    blocks of p[:learn_end]. p at ZONG_FS (CinC's pulse waves are at 250 Hz)."""
    if int(fs) != ZONG_FS:
        raise ValueError(f"the pulse wave is at {fs} Hz; Zong 2003 is set at {ZONG_FS} Hz")
    p = np.asarray(p, float)
    h = np.convolve(np.ones(5), np.ones(5)) / 25.0                 # the difference equation, as one filter, gain 1
    y = np.convolve(p - p[0], h)[:len(p)] + p[0]
    dy = np.diff(y, prepend=y[0])
    ssf = np.convolve(np.clip(dy, 0.0, None), np.ones(SSF_WIN))[:len(y)]
    blk = int(BLOCK_SEC * fs)
    peaks = [ssf[i:i + blk].max() for i in range(SSF_WIN, learn_end - blk + 1, blk)]
    kept = float(np.median(peaks)) if peaks else 0.0
    if not np.isfinite(kept) or kept <= 0.0:
        return np.zeros(0)
    eye, half, quiet = int(EYE_CLOSE_SEC * fs), int(VALIDATE_SEC * fs), int(NO_PULSE_SEC * fs)
    n, out = len(ssf), []
    under = np.flatnonzero(ssf[SSF_WIN:] <= THRESHOLD_FRAC * kept)     # not half way through a pulse at the start
    t = last = SSF_WIN + (int(under[0]) if under.size else 0)
    lowered = 0
    while t < n - half:
        stop = n - half if lowered == LOWERINGS else min(n - half, last + (lowered + 1) * quiet)
        thr = THRESHOLD_FRAC * kept
        above = np.flatnonzero(ssf[t:stop] > thr)
        if not above.size:
            if lowered < LOWERINGS and stop < n - half:          # NO_PULSE_SEC more with no pulse: the base halves
                kept *= 0.5
                lowered += 1
            t = max(stop, t + 1)
            continue
        i = t + int(above[0])
        peak = float(ssf[i:i + half + 1].max())
        if peak - float(ssf[max(0, i - half):i + 1].min()) < VALIDATE_FRAC * kept:
            below = np.flatnonzero(ssf[i:stop] <= thr)                # not a pulse's rise: past it
            t = i + (int(below[0]) if below.size else max(stop - i, 1))
            continue
        lo = max(0, i - SSF_WIN)
        out.append(lo + int(np.argmax(dy[lo:i + SSF_WIN + 1])) - FILTER_DELAY)    # the steepest rise around it
        kept += BASE_STEP * (peak - kept)
        last, lowered = i, 0
        t = i + eye
    return np.asarray(out, float) / fs


def pulse_delay(x: np.ndarray, pulses: np.ndarray) -> tuple:
    """(the delay (s) or None, the pulses near it, the pulses that gave one): the median, over the pulses in the 50 s
    before the alarm, of the time back to the steepest point of x (the ECG lead read, model path, FS, from the
    record's start) within DELAY_RANGE before each (docstring)."""
    x = np.asarray(x, float)
    slope = np.abs(np.diff(x, prepend=x[0]))
    lags = []
    for o in pulses[(pulses >= FIRST) & (pulses < ALARM)]:
        a, b = int(round((o - DELAY_RANGE[1]) * FS)), int(round((o - DELAY_RANGE[0]) * FS))
        if a >= 0 and b <= len(x) and b > a:
            lags.append(o - (a + int(np.argmax(slope[a:b]))) / FS)
    if len(lags) < DELAY_MIN:
        return None, 0, len(lags)
    med = float(np.median(lags))
    near = int(np.sum(np.abs(np.asarray(lags) - med) <= DELAY_AGREE))
    return (med if 2 * near >= len(lags) else None), near, len(lags)


def reference(rec, x: np.ndarray, end_sec: float) -> dict:
    """The pulse wave read on one record to end_sec (s): the first of PULSE_NAMES that is whole and has its pulses,
    its pulses' times (s in the record), its delay measured on x, and why each other one was not read."""
    fs = int(round(rec.fs))
    names = [str(n).upper() for n in rec.sig_name]
    first, tried = int(FIRST * fs), []
    for want in PULSE_NAMES:
        if want not in names:
            continue
        raw = np.asarray(rec.p_signal[:int(round(end_sec * fs)), names.index(want)], float)
        if raw.size < int(round(end_sec * fs)) or np.isnan(raw[first:]).any():
            tried.append(f"{want}: samples missing from {FIRST:g} s on")
            continue
        miss = np.flatnonzero(np.isnan(raw[:first]))
        start = max(int(REF_FROM_SEC * fs), int(miss[-1]) + 1 if miss.size else 0)
        if first - start < int(LEARN_MIN_SEC * fs):
            tried.append(f"{want}: under {LEARN_MIN_SEC:g} s whole before {FIRST:g} s")
            continue
        try:
            on = start / fs + zong(raw[start:], fs, first - start)
        except ValueError as e:
            tried.append(f"{want}: {e}")
            continue
        got = int(np.sum((on >= FIRST) & (on < ALARM)))
        if got < MIN_PULSES:
            tried.append(f"{want}: {got} pulses in the 50 s before the alarm")
            continue
        d, near, used = pulse_delay(x, on)
        return {"pulse": want, "channel": names.index(want), "pulses": on, "delay": d, "delay_near": near,
                "delay_used_by": used, "tried": tried}
    return {"pulse": None, "channel": None, "pulses": None, "delay": None, "delay_near": 0, "delay_used_by": 0,
            "tried": tried or ["no pulse wave"]}


# ------------------------------------------------------------------ the rules on the reference
def ours(ref: np.ndarray, end: float) -> tuple:
    """(the kinds, the longest gap (s), the slowest and the fastest rate held 30 s) by the app's rules on the
    reference's beats (s) in the window ending at end (s): eval_rules_holter.reference_report."""
    from munji_ai.eval.eval_rules_holter import reference_report

    s = int(round((end - C.RULES_WINDOW_SEC) * FS))
    rep = reference_report(np.round(np.asarray(ref, float) * FS).astype(np.int64), s, s + int(C.RULES_WINDOW_SEC * FS))
    return rep.kinds(), float(rep.longest_gap_sec), float(rep.slow_sustained_bpm), float(rep.fast_sustained_bpm)


def cinc_event(ref: np.ndarray, kind: str, end: float) -> bool:
    """Whether the reference's beats (s, up to end) show the Challenge's event crossing the 10 s before the alarm."""
    lo, hi = ALARM - ONSET_SEC, ALARM
    b = np.sort(np.asarray(ref, float))
    b = b[b < end]
    if kind == "asystole":
        e = np.append(b, end)
        a, z = e[:-1], e[1:]
        return bool(np.any((z - a >= CINC_ASYSTOLE_SEC) & (a < hi) & (z > lo)))
    bpm, n = CINC_BRADY if kind == "bradycardia" else CINC_TACHY
    span = (n - 1) * 60.0 / bpm
    if kind == "bradycardia" and b.size and end - b[-1] > 60.0 / bpm:
        b = np.append(b, end)                                   # a gap still open slows the rate as long as it lasts
    if b.size < n:
        return False
    a, z = b[:-(n - 1)], b[n - 1:]
    hit = (z - a > span) if kind == "bradycardia" else (z - a < span)
    return bool(np.any(hit & (a < hi) & (z > lo)))


def level(kinds) -> int:
    """The most urgent notification level of kinds (rate_engine.NOTIFY_LEVELS), -1 for none."""
    return max((RE.NOTIFY_LEVELS.index(RE.NOTIFY[k]) for k in kinds if k in RE.NOTIFY), default=-1)


def outcome(r: dict) -> str:
    """The first that holds (docstring), from an alarm's kind, label, reference, event, due, sent and data end."""
    fam = CE.NOTIFIED[r["kind"]]
    due, sent = set(r["due"]) & fam, set(r["sent"]) & fam
    if r["pulse"] is None:
        return TRUE_OUT[0] if r["true"] else FALSE_OUT[0]
    if r["true"]:
        if not r["event"]:
            return TRUE_OUT[1]
        if due:
            return TRUE_OUT[4] if not sent else TRUE_OUT[2] if level(sent) >= level(due) else TRUE_OUT[3]
        if sent:
            return TRUE_OUT[5]
        return TRUE_OUT[7] if r["long"] else TRUE_OUT[6]
    if r["event"]:
        return FALSE_OUT[1]
    if sent:
        return FALSE_OUT[2] if due else FALSE_OUT[3]
    return FALSE_OUT[4] if due else FALSE_OUT[5]


def judge(r: dict, default_delay: float) -> dict:
    """An alarm's answers by both definitions, from its job's answers and the delay used where none was measured."""
    sent = sorted(set().union(*[w["checked"] for w in r["windows"]]) & set(RE.NOTIFY)) if r["windows"] else []
    raised = any(set(w["checked"]) & CE.ALARMS[r["kind"]] for w in r["windows"] if not w["after"])
    out = {"raised": bool(raised), "sent": sent, "delay_used": None, "event": None, "due": [], "ref_gap": None,
           "ref_slow30": None, "ref_fast30": None, "ref_windows": []}
    if r["pulses"] is not None:
        d = r["delay"] if r["delay"] is not None else default_delay
        ref = np.asarray(r["pulses"], float) - d
        per = [(w["end"], *ours(ref, w["end"])) for w in r["windows"]]
        slow = [v[3] for v in per if np.isfinite(v[3])]
        fast = [v[4] for v in per if np.isfinite(v[4])]
        out.update(delay_used=float(d), event=cinc_event(ref, r["kind"], r["end"]),
                   due=sorted(set().union(*[v[1] for v in per]) & set(RE.NOTIFY)) if per else [],
                   ref_gap=max((v[2] for v in per), default=None), ref_slow30=min(slow) if slow else None,
                   ref_fast30=max(fast) if fast else None,
                   ref_windows=[{"end": e, "kinds": sorted(k), "gap": g} for e, k, g, _, _ in per])
    out["outcome"] = outcome({**r, **out})
    return out


# ------------------------------------------------------------------ one alarm
def alarm_job(args: tuple) -> tuple:
    """(record, its answers or None, why not): one CinC rate alarm, now_p as cinc_asystole_why runs it before the
    alarm and, in a long record, past it; the pulse wave's pulses and delay; what a picture needs."""
    path, gate_ckpt, beat_ckpt = args
    path = Path(path)
    try:
        import wfdb

        rec = wfdb.rdrecord(str(path.with_suffix("")))
        kind, label = CE._alarm(rec.comments or [])
        if kind is None or label is None:
            return path.stem, None, LEFT_OUT[0]
        ch = CE._pick_lead(rec.sig_name)
        if ch is None:
            return path.stem, None, LEFT_OUT[1]
        got = AW.lead_signal(rec, ch, ALARM)
        if got is None:
            return path.stem, None, LEFT_OUT[2]
        x, valid = got
        ext = AW.lead_signal(rec, ch, ALARM + CE.AFTER_SEC) if path.stem.lower().endswith("l") else None
        ref = reference(rec, x, ALARM + CE.AFTER_SEC) if ext is not None else None
        if ref is None or ref["pulse"] is None:                   # the pulse wave not whole past it: to the alarm
            ext, ref = None, reference(rec, x, ALARM)
        end = ALARM + CE.AFTER_SEC if ext is not None else ALARM
        model = BC.segmenter(beat_ckpt)
        tpl, _, pw = CF.learnt(x)                                 # learnt as cinc_job learns them
        bm, covered, errors = BC.beat_model_beats(x, BC.RG.gate_blocks(gate_ckpt, x), valid, model)
        errors = list(errors)
        if ext is not None:
            xa, va = ext
            bma, cova, ea = BC.beat_model_beats(xa, BC.RG.gate_blocks(gate_ckpt, xa), va, model)
            errors += list(ea)
        TG.set_version(VERSION)
        try:
            wins = [dict(w, after=False) for w in AW.windows(x, bm, covered, pw, tpl)]
            if ext is not None:
                wins += [dict(w, after=True) for w in AW.windows(xa, bma, cova, pw, tpl, ends_after=ALARM)]
        finally:
            TG.restore()
        out = {"kind": kind, "true": bool(label), "lead": rec.sig_name[ch], "end": end, "long": end > ALARM,
               "errors": len(errors), "template": tpl is not None, "p_wave": pw is not None,
               "windows": [{"end": w["end"], "after": w["after"], "checked": w["checked"], "kinds": w["kinds"],
                            "quiet_gap": w["quiet_gap"]} for w in wins],
               "pulse": ref["pulse"], "tried": ref["tried"], "delay": ref["delay"], "delay_near": ref["delay_near"],
               "delay_used_by": ref["delay_used_by"],
               "pulses": None if ref["pulses"] is None else [round(float(v), 4) for v in ref["pulses"]]}
        out["picture"] = picture(rec, x, None if ext is None else ext[0], wins, ref["channel"], end)
        return path.stem, out, ""
    except Exception as e:                                       # named, the others go on
        return path.stem, None, f"{type(e).__name__}: {e}"


def picture(rec, x, xa, wins: list, channel, end: float) -> dict:
    """What draw needs: the lead read from SHOWN_BEFORE_SEC before the alarm (to SHOWN_AFTER_SEC past it when the
    windows go past it), the beats the app counted (before the alarm in its last window, past it in the window ending
    SHOWN_AFTER_SEC past it or the last), and the pulse wave read over the same seconds."""
    t0 = ALARM - SHOWN_BEFORE_SEC
    t1 = ALARM + (SHOWN_AFTER_SEC if end > ALARM else 0.0)
    a, b, c = int(t0 * FS), int(ALARM * FS), int(t1 * FS)
    before = [w for w in wins if not w["after"]]
    after = [w for w in wins if w["after"]]
    y = np.asarray(x[a:b], np.float32)
    beats = [p / FS for p in before[-1]["beats"] if a <= p < b] if before else []
    if xa is not None and after:
        y = np.concatenate([y, np.asarray(xa[b:c], np.float32)])
        last = next((w for w in after if w["end"] >= t1), after[-1])
        beats += [p / FS for p in last["beats"] if b <= p < c]
    fs = int(round(rec.fs))
    pulse = None if channel is None else np.asarray(rec.p_signal[int(t0 * fs):int(t1 * fs), channel], np.float32)
    return {"start": t0, "ecg": y, "beats": beats, "pulse": pulse, "pulse_fs": fs}


# ------------------------------------------------------------------ reported
def share(k: int, n: int) -> str:
    return f"{k / n:.0%}" if n else "none read"


def passes(rows: list) -> tuple:
    """(judges, (shown, read) on the true alarms, (shown, read) on the false ones) for one type: the pass bar."""
    t = [r["event"] for _, r in rows if r["true"] and r["pulse"]]
    f = [r["event"] for _, r in rows if not r["true"] and r["pulse"]]
    judges = bool(t) and sum(t) >= PASS_TRUE * len(t) and (not f or sum(f) <= PASS_FALSE * len(f))
    return judges, (sum(t), len(t)), (sum(f), len(f))


def names_of(rows: list, what: str) -> str:
    got = [n for n, r in rows if r["outcome"] == what]
    return f"{what} {len(got)}" + (f" ({', '.join(got)})" if got and what in LOOK_AT else "")


def type_lines(kind: str, rows: list) -> list:
    t = [(n, r) for n, r in rows if r["true"]]
    f = [(n, r) for n, r in rows if not r["true"]]
    judges, (st, nt), (sf, nf) = passes(rows)
    out = [f"{kind.upper()} (the Challenge: {DEFINITIONS[kind]}; the app sends: {SENDS[kind]})"]
    tr = [(n, r) for n, r in t if r["pulse"]]
    shown = [(n, r) for n, r in tr if r["event"]]
    out.append(f"  true: {len(t)}; raised by their definition, as the evaluations count it: "
               f"{sum(r['raised'] for _, r in t)}; no reference: {len(t) - len(tr)}")
    out.append(f"    the reference shows the event on {len(shown)} of the {len(tr)} read ({share(len(shown), len(tr))};"
               f" the pass bar {PASS_TRUE:.0%} or more); " + names_of(t, TRUE_OUT[1]))
    out.append(f"    by our rules, on the {len(shown)}: " + "; ".join(names_of(t, o) for o in TRUE_OUT[2:]))
    top = Counter(max(set(r["due"]) & CE.NOTIFIED[kind], key=lambda k: RE.NOTIFY_LEVELS.index(RE.NOTIFY[k]))
                  for _, r in shown if set(r["due"]) & CE.NOTIFIED[kind])
    out.append("    the most urgent kind due: " + (", ".join(f"{k} {v}" for k, v in sorted(top.items())) or "none"))
    fr = [(n, r) for n, r in f if r["pulse"]]
    seen = [n for n, r in fr if r["event"]]
    out.append(f"  false: {len(f)}; the app sent on {sum(bool(set(r['sent']) & CE.NOTIFIED[kind]) for _, r in f)};"
               f" no reference: {len(f) - len(fr)}")
    out.append(f"    the reference shows an event the experts did not on {len(seen)} of the {len(fr)} read "
               f"({share(len(seen), len(fr))}; the pass bar {PASS_FALSE:.0%} or under); " + names_of(f, FALSE_OUT[1]))
    out.append(f"    by our rules, on the {len(fr) - len(seen)}: " + "; ".join(names_of(f, o) for o in FALSE_OUT[2:]))
    out.append(f"  the reference judges this type: {'yes' if judges else 'NO: the counts by our rules are not judged'}"
               f" (it shows {share(st, nt)} of the true read, {share(sf, nf)} of the false)")
    return out


def alarm_line(n: str, r: dict) -> str:
    gap = "none" if r["ref_gap"] is None else f"{r['ref_gap']:.1f} s"
    app_gap = max((w["quiet_gap"] for w in r["windows"]), default=0.0)
    rates = "".join(f", {k} {r[v]:.0f} bpm" for k, v in (("slowest held 30 s", "ref_slow30"),
                                                         ("fastest held 30 s", "ref_fast30")) if r[v] is not None)
    return (f"  {n} ({r['kind']}, {'true' if r['true'] else 'false'}; {r['lead']}, {r['pulse']}, delay "
            f"{r['delay_used']:.2f} s{'' if r['delay'] is not None else ' (the median)'}"
            f"{', 30 s past the alarm' if r['long'] else ''}): {r['outcome']}; due {', '.join(r['due']) or 'nothing'};"
            f" sent {', '.join(r['sent']) or 'nothing'}; the reference's longest gap {gap}{rates}; the app's longest "
            f"quiet gap {app_gap:.1f} s")


def report(per: dict, notes: list, default_delay: float) -> list:
    """The lines printed and kept (docstring)."""
    rows = sorted(per.items())
    by = Counter(r["kind"] for _, r in rows)
    lines = [f"Alarms run on: {len(rows)} (" + ", ".join(f"{k} {by[k]}" for k in TYPES) + ")"]
    left = sorted(n for n in notes if n.split(": ", 1)[-1] in LEFT_OUT)
    failed = sorted(n for n in notes if n.split(": ", 1)[-1] not in LEFT_OUT)
    if left:
        lines.append(f"  left out, as the evaluations leave them out: {len(left)} ({'; '.join(left)})")
    if failed:
        lines.append(f"  FAILED, named, the others went on: {len(failed)} ({'; '.join(failed)})")
    read = Counter(r["pulse"] for _, r in rows)
    ds = [r["delay"] for _, r in rows if r["delay"] is not None]
    lines.append(f"The pulse wave read on {len(rows) - read[None]} (" + ", ".join(f"{k} {read[k]}" for k in PULSE_NAMES)
                 + f"), on none of {read[None]}; its delay after the QRS measured on {len(ds)}"
                 + (f" ({min(ds):.2f} to {max(ds):.2f} s, median {default_delay:.2f} s)" if ds else
                    f" (none: {default_delay:.2f} s used)")
                 + f", that median used on {sum(1 for _, r in rows if r['pulse'] and r['delay'] is None)}")
    for kind in TYPES:
        lines += type_lines(kind, [(n, r) for n, r in rows if r["kind"] == kind])
    look = [(n, r) for n, r in rows if r["outcome"] in LOOK_AT]
    lines.append("Each alarm to look at (" + "; ".join(LOOK_AT) + "):")
    lines += [alarm_line(n, r) for n, r in look] or ["  none"]
    return lines


def draw(rows: list, out: Path, stem: str) -> list:
    """PER_PAGE alarms to a file: the lead read and the beats the app counted above it; the pulse wave read under it,
    its pulses' times dotted, the reference's beats (those less the delay) under that; the alarm."""
    if not rows:
        return []
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    col = {"ecg": "#333333", "beat": "#E69F00", "pulse": "#0072B2", "ref": "#009E73", "alarm": "#CC0000"}
    handles = [Line2D([], [], color=col["ecg"], lw=1), Line2D([], [], color=col["beat"], lw=2),
               Line2D([], [], color=col["pulse"], lw=1), Line2D([], [], color=col["pulse"], marker="o", ls=""),
               Line2D([], [], color=col["ref"], lw=2), Line2D([], [], color=col["alarm"], lw=1, ls="--")]
    names = ["the ECG lead read", "beats the app counted", "the pulse wave read", "its pulses' times",
             "the reference's beats (those less the delay)", "the alarm"]
    out.mkdir(parents=True, exist_ok=True)
    files = []
    for page in range(0, len(rows), PER_PAGE):
        part = rows[page:page + PER_PAGE]
        tall = 3.0 * len(part) + 0.8
        fig, axes = plt.subplots(len(part), 1, figsize=(15, tall), squeeze=False)
        for ax, (name, r) in zip(axes[:, 0], part):
            p = r["picture"]
            x = np.asarray(p["ecg"], float)
            t = p["start"] + np.arange(len(x)) / FS
            ax.plot(t, x, color=col["ecg"], lw=0.7)
            top, bot = float(np.max(x)), float(np.min(x))
            h = max(top - bot, 1e-6)
            ax.vlines(p["beats"], top + 0.05 * h, top + 0.15 * h, color=col["beat"], lw=1.4)
            low = bot - 0.1 * h
            if p["pulse"] is not None and len(p["pulse"]):
                y = np.asarray(p["pulse"], float)
                y = (y - np.nanmin(y)) / max(float(np.nanmax(y) - np.nanmin(y)), 1e-6) * 0.8 * h + bot - 1.0 * h
                tp = p["start"] + np.arange(len(y)) / p["pulse_fs"]
                ax.plot(tp, y, color=col["pulse"], lw=0.7)
                on = np.asarray(r["pulses"] or [], float)
                on = on[(on >= tp[0]) & (on <= tp[-1])]
                ax.plot(on, np.interp(on, tp, y), "o", color=col["pulse"], ms=3)
                refb = on - (r["delay_used"] or 0.0)
                ax.vlines(refb, bot - 1.15 * h, bot - 1.05 * h, color=col["ref"], lw=1.4)
                low = bot - 1.2 * h
            ax.axvline(ALARM, color=col["alarm"], lw=1, ls="--")
            ax.set_xlim(t[0], max(float(t[-1]), ALARM) + 0.2)
            ax.set_ylim(low, top + 0.2 * h)
            ax.set_yticks([])
            ax.tick_params(labelsize=7)
            ax.set_title(f"{name} ({r['kind']}, {'true' if r['true'] else 'false'}; {r['lead']}, {r['pulse']}, "
                         f"delay {(r['delay_used'] or 0.0):.2f} s): {r['outcome']}; due "
                         f"{', '.join(r['due']) or 'nothing'}; sent {', '.join(r['sent']) or 'nothing'}",
                         fontsize=8, loc="left")
        axes[-1, 0].set_xlabel("s in the record (the alarm at 300 s); the ECG on top, the pulse wave under it, scaled "
                               "to fit\nthe reference's beats are the pulses' times less the delay, so they line up "
                               "with the QRS they come from", fontsize=8)
        fig.legend(handles, names, loc="upper center", ncol=len(names), frameon=False, fontsize=8)
        fig.tight_layout(rect=(0, 0, 1, 1 - 0.6 / tall))
        f = out / f"{stem}_page_{page // PER_PAGE + 1}.png"
        fig.savefig(f, dpi=110)
        plt.close(fig)
        files.append(str(f))
    return files


# ------------------------------------------------------------------ running
def run_jobs(jobs: list, workers: int, per: dict, notes: list, t0: float) -> None:
    import cinc_by_our_rules as M                            # by module name, so spawned workers find it

    if workers <= 1:
        results = map(M.alarm_job, jobs)
    else:
        import multiprocessing
        from concurrent.futures import ProcessPoolExecutor, as_completed

        ex = ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"))
        results = (f.result() for f in as_completed([ex.submit(M.alarm_job, j) for j in jobs]))
    for i, (name, r, note) in enumerate(results):
        if r is not None:
            per[name] = r
        else:
            notes.append(f"{name}: {note}")
        print(f"  {i + 1}/{len(jobs)}  {name}  {time.time() - t0:.0f} s" + (f"  ({note})" if note else ""),
              flush=True)
    if workers > 1:
        ex.shutdown()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cinc", type=Path, default=D.CINC_DIR,
                    help="the folder CinC 2015's training.zip is unpacked in (its .hea files are found inside)")
    ap.add_argument("--gate-ckpt", type=Path, default=Path("checkpoints/quality_gate.pt"))
    ap.add_argument("--beat-ckpt", type=Path, default=BC.BEAT_CKPT)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--workers", type=int, default=max(1, min(2, (os.cpu_count() or 2) - 1)))
    a = ap.parse_args(argv)

    recs = D.cinc_records(a.cinc)
    if not recs:
        print(f"no CinC 2015 rate alarms in {a.cinc}. Once:\n  mkdir -p {a.cinc} && curl -L -o "
              f"{a.cinc / 'training.zip'} {D.CINC_URL}\n  unzip -q {a.cinc / 'training.zip'} -d {a.cinc}")
        return 1
    for p, what in ((a.gate_ckpt, "quality gate"), (a.beat_ckpt, "beat model")):
        if not p.exists():
            print(f"no {what} at {p}")
            return 1
    if a.workers > 1:
        os.environ.setdefault("OMP_NUM_THREADS", "1")
    print(f"  CinC 2015 rate alarms: {len(recs)}; {a.workers} workers", flush=True)
    t0 = time.time()
    per, notes = {}, []
    run_jobs([(str(p), a.gate_ckpt, a.beat_ckpt) for p in recs], a.workers, per, notes, t0)
    notes.sort()
    ds = [r["delay"] for r in per.values() if r["delay"] is not None]
    default_delay = float(np.median(ds)) if ds else 0.0
    for r in per.values():
        r.update(judge(r, default_delay))
    lines = report(per, notes, default_delay)
    print("\nCINC 2015'S RATE ALARMS BY THE APP'S RULES BESIDE THE CHALLENGE'S\n" + "\n".join(lines))
    a.out.mkdir(parents=True, exist_ok=True)
    path = a.out / OUT_FILE
    result = {"lines": lines, "default_delay": default_delay, "notes": notes, "pictures": [],
              "records": {n: {k: v for k, v in r.items() if k != "picture"} for n, r in per.items()}}
    path.write_text(json.dumps(result, indent=1, default=float))           # kept even if the drawing fails
    for stem, kinds in GROUPS.items():
        rows = [(n, r) for n, r in sorted(per.items()) if r["outcome"] in kinds][:MAX_DRAWN]
        result["pictures"] += draw(rows, a.out / PIC_DIR, stem)
    path.write_text(json.dumps(result, indent=1, default=float))
    print(f"\n{time.time() - t0:.0f} s; results in {path}; pictures: {', '.join(result['pictures']) or 'none'}",
          flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
