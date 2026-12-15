"""Why the beat model check withheld the alerts beat_check_v3_eval.py found it lost (15 December 2026): in each, the
beats the beat model counted that hold the alert back, where they lie and what they are. A look, not a judgement.

    caffeinate -i python experiments/beat_check_v3_why.py
    python experiments/beat_check_v3_why.py --limit 3      # a quick look: the expected answer is not checked

Why. beat_check_v3_eval.py's run (15 December 2026; ours) failed two of its bars. D: a REAL bradycardia of a new
Icentia11k patient (p02915_s00 at 72.5 s) caught without the check and missed with it. I: 7 of the 558 clean built
pauses of the new patients alerted on without the check got no alert with it. It also reported an UNSURE absence lost
(p04555_s00 at 580.0 s) and built pauses weaker with the check on every source, clean and not clean (EDB 11 of 43
clean). The check withholds a bradycardia or a pause when the beat model's beats in the same 40 s window give no such
finding (rules/beat_check.py). So in each of these the beat model counted beats the finding did not have, inside the
pause or among the slow beats, and what those beats are decides what the loss means:
  - what the build left of the beats it took out is the test's, not a patient's. On 8 December the largest leftover
    of a built pause was a median 0.23 mV (pause_leftovers.py; ours), and 624 of the 655 beats the beat model counted
    inside the built gaps the check cancelled lay at a QRS or T place of a beat taken out (pause_miss_why.py; ours).
    That is why bar I counts only clean pauses (every leftover under 0.15 mV);
  - a clean pause's leftovers are under the 0.15 mV every beat of the check must pass (EC13's floor,
    beat_check.place_and_floor), so a beat counted inside one is likely another wave: the P waves the build leaves
    going on in a block pause (real_check_eval.py takes out only the QRS and T there, as in an AV block), the
    patient's own T wave or P wave at the gap's edges, or noise;
  - a P wave counted as a beat would withhold the pause or the bradycardia of a real AV block.
It changes nothing in the app and judges nothing: the team decides.

The cases (fixed before running), from the run's results (checkpoints/beat_check_v3/beat_check_v3_eval.json):
    lost      every labelled alert the app caught without the check and missed with it, REAL or UNSURE
              (as beat_check_v3_eval.lost_labelled lists them), any source;
    clean     every clean built pause weaker with the check (beat_check_v3_eval.weaker_pauses), any source;
    control   the first CONTROL (20) built pauses of the new patients weaker with the check that are not clean, by
              record and time: the same look where the build's leftovers are known to be the cause.

For each (fixed before running):
  1. Found again. A built pause is built and run again as beat_check_v3_eval.pause_case does; a labelled alert's
     record is run again as its record_job does (the gate, the beat model, now_p's rate alerts both ways, matched as
     there). Found again when the app's alerts both ways are the run's.
  2. The windows that held it: now_p's 40 s rate windows on it (a built pause: overlapping its gap by more than
     real_recount.OVERLAP; a labelled alert: ending within eval_rules_holter.MATCH_SEC of it), each as
     carry_recheck_eval.version_run makes it (now_p's windows depend on nothing before them), where ours's report has
     the finding (an absence on the gap, pause_miss_why.on_report; a bradycardia) and the check's has not. The one
     looked at: the one holding the gap whole, centred nearest it (a bradycardia: the one ending nearest the alert).
  3. In it, the beats counted: the beat model's beats inside the gap, more than pause_miss_why.EDGE_SEC from its edge
     beats; for a bradycardia, those no labelled beat is within EC57's 150 ms of (rate_alert_why.TOL). For each: its
     place; its size as EC13's floor measures it (rate_engine.qrs_amplitudes_mv), on a built pause also on the record
     as recorded; the beat model's class and its highest probability of it, from each beat window that marked a beat
     within qrs_detect.LOCATE_MS of it; whether it is alike the patient's beat by judge_local's search
     (gap_search.found within the alignment lag, the patient's beat at the gap from gap_search.local_templates); and
     whether the app's own P-wave check calls it the patient's P wave (p_wave.is_p, the P wave learnt at patch-on as
     the run learnt it; none learnt: not known). A P wave: at a P place, or called one by that check (a blocked P wave
     lies between the beats, at no P place). Also the gap's noise and leftovers (pause_miss_why.leftovers), and the
     window's mean P(usable).
     Places at a built pause, the first that holds: taken out (inside the span the build subtracted, from
     real_check_eval.PRE_ASYS or PRE_BLOCK before the R of a beat taken out to POST after it: its leftover); P left (a
     block pause, within pause_miss_why.P_SEC before the R of a beat taken out, before that span: the P wave the build
     leaves going on); T before (pause_miss_why.QRS_T_SEC from the beat before the gap: its T wave); P after (P_SEC
     before the beat after the gap, before its QRS: its P wave); between. At a labelled alert (pause_miss_why.places on
     the labelled beats): T, P, between.
  4. What holds it, by the check's own rule (rules/beat_check.check_findings) on the window's beat model beats with
     some of the counted ones taken away: held when the rate engine's rules on them (eval_rules_holter.reference_report)
     give no finding of the family. The cause, the first that holds:
       a built pause: not found again; no window held it; no beat inside; the build's leftover (its beats at a taken
       out place alone hold it); the patient's waves or noise (the others alone hold it); both together;
       a labelled alert: not found again; no window held it; the beats it counted (taken away, the finding comes
       back); other.
     And for each place, whether its beats alone hold it, and whether the P waves alone do.

Expected answer (written 15 December 2026, before any run; ours):
  E1. every case is found again (the same code and checkpoints as the run);
  E2. of the clean built pauses (the run's 18: 7 of the new patients, 11 of EDB), more than half are held by more
      than what the build left: cause "the patient's waves or noise" or "both together";
  E3. of those, more than half are held by the P waves alone;
  E4. of the control, more than half are held by what the build left alone (cause "the build's leftover"), as
      pause_miss_why.py found on 8 December;
  E5. each REAL bradycardia lost (the run's one, p02915_s00 at 72.5 s): the beats it counted bring it back when taken
      away, and more than half of them are the patient's own waves, P waves or at a T place, not noise;
  E6. each UNSURE absence lost (the run's one, p04555_s00 at 580.0 s): no beat it counted inside the gap is alike the
      patient's beat (judge_local's UNSURE says its search found none that close the gap).

Added after the first run, before the second (15 December 2026): the shape of each wave counted. A P wave is a
rounded U, a QRS a sharp V; the size the check reads (peak to valley) cannot tell them apart, its shape may. For each
counted beat and each of the patient's own labelled beats in the window looked at: its width as the app measures a
beat (rate_engine.qrs_widths_ms), and its slope per mV, the steepest slope within config.QRS_AMP_HALF_MS of it over its
size as EC13's floor measures it (rate_engine.qrs_amplitudes_mv): high for a V, low for a U, whatever the size. A
counted beat is rounder when its slope per mV is under every one of the patient's own beats in the window, wider when
its width is over every one of theirs: no number chosen, the patient's own beats are the measure. And whether the
finding comes back with the rounder ones, the wider ones, or both taken away (the check's rule, as in step 4). Known
limit: rate_engine.qrs_widths_ms looks 100 ms each side (config.QRS_SEARCH_HALF_MS), so a wave closer than that to a
beat can take that beat's width; and the patient's own beats in a window can be wide (a PVC), which widens the measure.
Expected answer (written 15 December 2026, after the first run and before the second; ours):
  E7. of the clean built pauses the P waves alone hold (the first run's 5), more than half come back with the rounder
      counted beats taken away;
  E8. of the clean built pauses the build's leftover holds (the first run's 13), fewer than half do: what the build left
      is a narrow spike, as sharp as a QRS.

Result (15 December 2026, the exported checkpoints, 116 s on four workers): 40 cases on 27 records (18 clean built
pauses, 1 REAL bradycardia, 1 UNSURE absence, 20 of the control), every one found again. E1, E3 and E4 as expected; E2
and E5 not; E6 not judged (no patient's beat to compare).
  Clean built pauses (EDB 11, new Icentia11k patients 7; block 10, asystole 8): the build's leftover 13, the patient's
  waves or noise 4, both together 1 (E2: 5 of 18); of those 5, the P waves alone hold 4 (E3). The 39 beats counted
  inside: taken out 23, P left 15, T before 1; none alike the patient's beat; the beat model's class N 35, PVC 2 and
  PAC 2. Every asystole pause was the build's leftover; a P left was counted in 6 of the 10 block pauses.
  Read by eye in the pictures (ours, not counted by the code):
    - the build's own leftover: 11. In 10 a narrow spike where a beat was taken out (EDB e0207, e0210 twice, e0212,
      e0304, e0403, e0413, e1304 twice; p05483_s00), 0.57 to 2.22 mV as recorded and 0.15 to 0.21 mV after the
      build: the clean measure reads a leftover at its beat's R only (pause_leftovers.pause_left), the check where the
      beat model put the beat, within qrs_detect.LOCATE_MS. In p03196_s00, a P wave the asystole build did not take
      away, 0.16 mV, at the floor;
    - the P waves a block keeps going: 3 (EDB e0110 and e0166, 0.20 to 0.26 mV; p04128_s00, 0.17 to 0.20 mV, P waves by
      the app's own check too). A real block's pause would be withheld the same way;
    - noise or narrow spikes the recording itself has, as big after the build as before it: 4 (p03096_s00, one spike of
      0.50 mV; p07347_s00, two of 0.31 and 0.22 mV; p06644_s00 and p08971_s00, gaps with 0.14 and 0.12 mV of noise).
  So 7 of the 18 (3 P waves, 4 noise or spikes; 5 of bar I's 7) are what a patient's recording can do, and 11 are the
  test's.
  Control (20): the build's leftover alone in all 20 (E4); none of the 57 beats counted alike the patient's beat.
  None of the 96 beats that withheld a built pause was alike the patient's beat by judge_local's search.
  The REAL bradycardia (p02915_s00 at 72.5 s): taking away the 16 beats the beat model counted that no labelled beat
  is within 150 ms of brings it back, but they are not P or T waves (E5): 15 lie between the labelled beats, those
  printed 0.64 to 0.95 mV, the beat model's class N; 2 of the 16 alike the patient's beat, most not comparable. The
  beat model missed 7 labelled beats, 4 of them from 52 to 58 s, where artifact of several mV is and it counted none.
  By eye: elsewhere from 40 to 66 s its beats come every 0.8 to 0.9 s, as the labelled rhythm does from 66 s, while
  the labels there are sparse and irregular. So the labels likely miss beats there, and the bradycardia may not be
  real: the check may have been right.
  The UNSURE absence (p04555_s00 at 580.0 s): 3 waves counted inside the labelled gap, 0.19 to 0.22 mV, about 1 s
  apart, much smaller than the patient's beats around it, in 0.13 mV of noise; no P wave learnt. By eye they could be
  small beats or P waves: still a person's to judge.
  It changes nothing: the check stays as it is, and the team decides.

Result of the second run (15 December 2026, the same checkpoints, 116 s on four workers): the first run's counts
came back the same (E1 to E6 as above); E8 as expected, E7 not.
  Clean built pauses (18), the 39 beats counted: rounder than every one of the patient's own beats in the window,
  taken out 1 of 23, P left 4 of 15, T before 0 of 1; wider, taken out 9 of 23, P left 4 of 15, T before 0 of 1.
  Taken away, the rounder ones bring back 1 pause, the wider ones 7, either 8 of 18.
    - E7, 1 of 5: of the pauses the P waves alone hold, only EDB e0110 comes back with the rounder taken away (its
      patient's beats all 60 to 64 /s). The 15 beats counted at a P place have a slope per mV of 52 to 71 /s, the
      patient's own beats in the same windows 41 to 77 /s: as steep for their size as a QRS, where a smooth wave
      104 ms wide gives 26 /s (tests/test_beat_check_v3_why.py). In e0166 all three are steeper than every one of
      the patient's beats (56 to 58 /s against 41 to 51), and two narrower (36 and 44 ms against 52 to 60). A likely
      reason, not measured: on a wave of about 0.2 mV the gap's noise (0.04 to 0.14 mV in these 6 pauses) is much of
      the steepest slope and of the width the app measures; a QRS of 1 mV barely feels it.
    - E8, 0 of 13: the build's narrow spikes are as steep as the patient's beats or steeper (51 to 99 /s). But 9 of
      the 23 beats counted at a taken out place are wider than every one of the patient's beats (56 to 132 ms), and
      the wider ones taken away bring back 6 of these 13 (EDB e0207, e0210 at 5010 s, e0413, e1304 at 6750 s;
      p03196_s00, p07347_s00).
    - The width brings back 2 of the 5 the P waves hold by place: p04128_s00 (P waves by the app's own check too, 96
      and 100 ms against the patient's 56 to 64) and p07347_s00 (100 and 76 ms against 40 to 60, though read by eye
      as two spikes); either brings back 3 of the 5. Where the patient's own beats are wide (p06644_s00 36 to 172
      ms, p08971_s00 40 to 148: wide beats or noise), nothing counted is wider (the known limit).
    - Of the 7 a patient's recording can do (read by eye above), the shape brings back 3 (e0110, p04128_s00,
      p07347_s00), not e0166, p03096_s00, p06644_s00 or p08971_s00.
  Control (20): the rounder ones taken away bring back 3, the wider 9, either 11; the build's leftover is rounder
  (10 of its 55 beats) or wider (18) by this measure too.
  The REAL bradycardia: of the 16 beats, none rounder and 1 wider; it does not come back. The 6 printed are 40 to 76
  ms wide and 40 to 68 /s, within the patient's own (32 to 136 ms, 34 to 70 /s): beats like the patient's, as the
  first run's reading (labels that miss beats there) would have them.
  The UNSURE absence: none of the 3 rounder or wider (the patient's own 40 to 204 ms and 30 to 94 /s, in 0.13 mV of
  noise): the shape cannot tell them either.
  So the slope per mV does not tell these P waves from the patient's beats; the width tells one pause's (p04128_s00)
  but also marks the test's own leftovers, so this test cannot show what it would gain; and a real wide beat (an
  escape beat, a PVC) is wider too: wide escape beats are among what p_wave.py's first try (the share of a wave left
  at 15 to 40 Hz) failed on. Five pauses are no ground for a filter: it changes nothing, and the team decides.

Refused unless the gate and beat checkpoints are the ones the app's files were made from
(app_reference.checkpoint_check) and the beat checkpoint is the run's. Reads the run's results and the records it
names (no test split: the run read none); writes checkpoints/beat_check_v3/beat_check_v3_why.json and the pictures
checkpoints/beat_check_v3/why/page_N.png (an earlier run's pages removed first). About 2 minutes on four workers
(116 s in each run of 15 December: two whole records run again and 38 built pauses).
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
import beat_check_more as BM  # noqa: E402
import beat_check_v3_eval as V  # noqa: E402
import carry_fix_eval as CF  # noqa: E402
import carry_recheck_eval as G  # noqa: E402
import ltstdb_eval as LE  # noqa: E402  (registers LTSTDB in this process and in each worker)
import pause_miss_why as PM  # noqa: E402
import rate_alert_why as W  # noqa: E402
import real_check_eval as RCE  # noqa: E402
import real_recount as RR  # noqa: E402

from munji_ai import config as C  # noqa: E402
from munji_ai.rules import beat_match as BMT  # noqa: E402
from munji_ai.rules import p_wave as PWV  # noqa: E402
from munji_ai.rules import qrs_detect as Q  # noqa: E402
from munji_ai.rules.gap_search import found, local_templates  # noqa: E402

FS = C.TARGET_FS
OURS, CHECK = V.OURS, V.CHECK
RANK = G.RANK
CONTROL = 20
CAUSES_PAUSE = ("not found again", "no window held it", "no beat inside", "the build's leftover",
                "the patient's waves or noise", "both together")
CAUSES_ALERT = ("not found again", "no window held it", "the beats it counted", "other")
NOT_BUILD = ("the patient's waves or noise", "both together")
BUILT_PLACES = ("taken out", "P left", "T before", "P after", "between")
LABEL_PLACES = ("T", "P", "between")                 # pause_miss_why.places' codes 0, 1, 2 for a beat counted
P_PLACES = ("P left", "P after", "P")                # the P places, at a built pause and at a labelled alert
SOURCE_OF = {"icentia_new": ("icentia11k", "extra"), "edb": ("edb", "raw"), "fantasia": ("fantasia", "raw"),
             "ltstdb": (LE.DS, "extra")}
RUN_FILE = V.OUT / V.OUT_FILE
OUT_FILE = "beat_check_v3_why.json"
PIC_DIR = "why"
PER_PAGE = 4
DRAW_CONTROL = 4                                     # pictures of the control: the first ones
LIST_BEATS = 6                                       # counted beats printed a case (all of them in the results file)
COLOURS = {"trace": "#333333", "label": "#0072B2", "bm": "#E69F00", "gap": "#DDDDDD", "taken": "#999999",
           "taken out": "#D55E00", "P left": "#CC79A7", "T before": "#009E73", "P after": "#56B4E9",
           "between": "#000000", "T": "#009E73", "P": "#CC79A7"}


# ------------------------------------------------------------------ the cases
def cases_of(js: dict, control: int = CONTROL) -> list:
    """The cases (docstring), in order: each record's lost labelled alerts and clean weaker pauses, records sorted,
    then the control. [{n, key, what, alert or pause}]."""
    out, dirty = [], []
    for key, r in sorted(js.get("records", {}).items()):
        if key.split("/")[0] not in SOURCE_OF:
            continue
        for a, o, c in zip(r.get("labelled", []), r[OURS]["hits"], r[CHECK]["hits"]):
            if o and not c and (a["real_new"] or a.get("unsure")):
                out.append({"key": key, "what": "real" if a["real_new"] else "unsure", "alert": a})
        for p in r.get("pauses", []):
            if not (p.get("built") and V.weaker_pauses([p])):
                continue
            if p.get("clean"):
                out.append({"key": key, "what": "clean", "pause": p})
            elif key.startswith(V.JUDGED_TAG + "/"):
                dirty.append({"key": key, "what": "control", "pause": p})
    return [dict(c, n=i) for i, c in enumerate(out + dirty[:max(0, control)])]


def at_of(case: dict) -> float:
    """Where a case is, s in the record: a pause's window centre, an alert's time."""
    return case["pause"]["centre"] / FS if "pause" in case else float(case["alert"]["t"])


def base_row(key: str, case: dict) -> dict:
    row = {"n": case["n"], "record": key, "what": case["what"], "at_sec": at_of(case), "inside": []}
    if "pause" in case:
        p = case["pause"]
        row.update(kind=p["kind"], gap_sec=p["gap_sec"], clean=bool(p.get("clean")), left_max_mv=p.get("left_max_mv"),
                   run={e: p["engines"][e]["kind"] for e in (OURS, CHECK)})
    else:
        a = case["alert"]
        row.update(family=a["family"], verdict=a.get("verdict"), why_judged=a.get("why_new"), recall=a.get("recall"))
    return row


# ------------------------------------------------------------------ places and the check's rule
def built_places(n: int, taken, gap, kind: str) -> np.ndarray:
    """Each of n samples' place at a built pause (BUILT_PLACES' codes, the first that holds, docstring step 3): taken,
    the R of each beat taken out; gap, its edge beats; kind, asystole or block (what the build took out)."""
    code = np.full(n, len(BUILT_PLACES) - 1, np.int8)
    q0, q1 = (int(round(v * FS)) for v in PM.QRS_T_SEC)
    p0 = int(round(PM.P_SEC * FS))
    pre = int(round((RCE.PRE_ASYS if kind == "asystole" else RCE.PRE_BLOCK) * FS))
    post = int(round(RCE.POST * FS))

    def put(lo: int, hi: int, k: int) -> None:
        lo, hi = max(0, int(lo)), min(n, int(hi))
        if hi > lo:
            code[lo:hi] = np.minimum(code[lo:hi], k)

    g0, g1 = int(gap[0]), int(gap[1])
    put(g1 - p0, g1 + q0, 3)                         # P after: the beat after the gap's P wave
    put(g0 + q0, g0 + q1 + 1, 2)                     # T before: the beat before the gap's T wave
    for r in np.asarray(taken, np.int64):
        put(r - p0, r - pre, 1)                      # P left: none where the build took the P wave out too
        put(r - pre, r + post + 1, 0)                # taken out: the span the build subtracted
    return code


def holds(beats, drop, n: int, family: str) -> bool:
    """Would the check hold a finding of family (brady or absence) on a window of n samples whose beat model beats are
    beats (window samples), those in drop taken away? Its rule (rules/beat_check.check_findings): held when the rate
    engine's rules on the beats (eval_rules_holter.reference_report) give no finding of the family."""
    from munji_ai.eval.eval_rules_holter import reference_report

    b = np.setdiff1d(np.asarray(beats, np.int64), np.asarray(drop, np.int64))
    return family not in {f.family for f in reference_report(b, 0, int(n)).findings}


def alone_of(beats, counted, codes, n: int, family: str, names: tuple) -> dict:
    """{place: the counted beats at it alone hold the finding (the other counted ones taken away)}."""
    counted, codes = np.asarray(counted, np.int64), np.asarray(codes)
    return {names[k]: holds(beats, counted[codes != k], n, family) for k in sorted(set(codes.tolist()))}


def built_cause(beats, inside, codes, n: int) -> str:
    """The cause at a built pause the check held (docstring step 4), from the window's beat model beats (window
    samples), those inside the gap and their places (BUILT_PLACES' codes)."""
    inside, codes = np.asarray(inside, np.int64), np.asarray(codes)
    if not inside.size:
        return "no beat inside"
    left = codes == BUILT_PLACES.index("taken out")
    if holds(beats, inside[~left], n, "absence"):
        return "the build's leftover"
    if holds(beats, inside[left], n, "absence"):
        return "the patient's waves or noise"
    return "both together"


def is_p_wave(b: dict) -> bool:
    """A counted beat is a P wave (docstring step 3): at a P place, or called the patient's P wave by p_wave.is_p."""
    return b["place"] in P_PLACES or b.get("is_p") is True


def p_alone(beats, counted, rows: list, n: int, family: str) -> bool:
    """Do the P waves among the counted beats (is_p_wave, rows in the order of counted) alone hold the finding?"""
    counted = np.asarray(counted, np.int64)
    p = np.array([is_p_wave(b) for b in rows], bool)
    return bool(p.any()) and holds(beats, counted[~p], n, family)


# ------------------------------------------------------------------ what the beat model said of a beat
def runs_of(mask) -> list:
    """[(first, end, class id)]: the runs train_beat.mask_to_events makes its beats of, each at (first + end) // 2."""
    mask = np.asarray(mask)
    out, i, n = [], 0, len(mask)
    while i < n:
        c = int(mask[i])
        if c == 0 or c == C.BEAT_IGNORE_ID:
            i += 1
            continue
        j = i
        while j < n and int(mask[j]) == c:
            j += 1
        out.append((i, j, c))
        i = j
    return out


def beat_events(x, starts, model) -> list:
    """The beat model on the beat windows starting at starts (samples of x) as beat_check_eval.beat_model_beats runs
    it: [{window, at, cls, p}], each beat's centre (samples of x), class (config.BEAT_CLASSES) and the model's highest
    probability of that class over its run."""
    import torch

    from munji_ai.data.preprocess import normalize
    from munji_ai.models.beat_segmenter import clean_mask

    x = np.asarray(x, float)
    blen = C.window_samples("beat")
    starts = [int(s) for s in starts]
    out = []
    for i in range(0, len(starts), BC.BATCH):
        chunk = starts[i:i + BC.BATCH]
        xb = np.stack([normalize(x[s:s + blen]) for s in chunk]).astype(np.float32)
        with torch.no_grad():
            logits = model(torch.from_numpy(xb))
            prob = torch.softmax(logits, dim=1).cpu().numpy()
            masks = clean_mask(logits.argmax(dim=1).cpu().numpy())
        for s, m, pr in zip(chunk, masks, prob):
            for a, b, c in runs_of(m):
                out.append({"window": s, "at": s + (a + b) // 2, "cls": C.BEAT_CLASSES[c],
                            "p": float(pr[c, a:b].max())})
    return out


def model_at(events: list, r: int) -> list:
    """The beat model's beats within qrs_detect.LOCATE_MS of r (each beat window apart): [{cls, p}]."""
    near = int(round(Q.LOCATE_MS / 1000.0 * FS))
    return [{"cls": e["cls"], "p": round(e["p"], 3)} for e in events if abs(e["at"] - int(r)) <= near]


def alike_at(x, loc: dict | None, r: int) -> bool | None:
    """A beat alike the patient's at r by judge_local's search (gap_search.found within the alignment lag); None
    without the patient's beat."""
    if loc is None:
        return None
    _, _, lag = BMT.sizes(FS)
    return bool(found(x, loc["template"], loc["wide"], int(r) - lag, int(r) + lag + 1))


def beat_rows(x, orig, at, codes, names: tuple, events: list, loc_of, pw, off: int) -> list:
    """Each counted beat (samples of x, which starts at sample off of the record): {t, place, mv, was_mv, model,
    alike, is_p}; orig, x as recorded (a built pause) or None; loc_of(r), the patient's beat at r (or None); pw, the P
    wave learnt at patch-on (or None: is_p not known)."""
    from munji_ai.rules import rate_engine as R

    at = np.asarray(at, np.int64)
    if not at.size:
        return []
    size = R.qrs_amplitudes_mv(np.asarray(x, float), at, FS)
    was = R.qrs_amplitudes_mv(np.asarray(orig, float), at, FS) if orig is not None else [None] * len(at)
    return [{"t": (int(r) + off) / FS, "place": names[int(k)], "mv": float(z),
             "was_mv": None if w is None else float(w), "model": model_at(events, r),
             "alike": alike_at(x, loc_of(r), r), "is_p": None if pw is None else bool(PWV.is_p(x, int(r), pw, FS))}
            for r, k, z, w in zip(at, codes, size, was)]


def gate_p(p5, s: int, win: int) -> float | None:
    """A window's mean P(usable), over the blocks gate_rule_eval.usable's deployed rule reads."""
    if p5 is None:
        return None
    blk = C.window_samples("quality")
    seg = np.asarray(p5)[s // blk:(s + win) // blk]
    return float(seg.mean()) if seg.size else None


def shape_at(x, at) -> tuple:
    """(width in ms, slope per mV in 1/s) of the wave at each of at (samples of x): the app's width of a beat
    (rate_engine.qrs_widths_ms), and the steepest slope within config.QRS_AMP_HALF_MS of it over its size as EC13's
    floor measures it (rate_engine.qrs_amplitudes_mv). A sharp V scores high, a rounded U low, whatever its size."""
    from munji_ai.rules import rate_engine as R

    x, at = np.asarray(x, float), np.asarray(at, np.int64)
    if not at.size:
        return np.zeros(0), np.zeros(0)
    width = R.qrs_widths_ms(x, at, FS)
    d = np.abs(np.diff(x, prepend=x[0])) * FS
    half = max(1, int(C.QRS_AMP_HALF_MS / 1000.0 * FS))
    size = R.qrs_amplitudes_mv(x, at, FS)
    slope = np.array([float(d[max(0, r - half):min(len(d), r + half + 1)].max()) if 0 <= r < len(d) else np.nan
                      for r in at])
    with np.errstate(divide="ignore", invalid="ignore"):
        sharp = np.where(size > 0, slope / size, np.nan)
    return width, sharp


def add_shape(rows: list, x, counted, own) -> tuple:
    """Each counted beat's width and slope per mV (shape_at) into its row, with rounder (slope per mV under every one
    of the patient's own beats own) and wider (width over every one of theirs): (rounder, wider, the own beats'
    {n, width_ms, sharp} as [min, median, max], None without any)."""
    cw, cs = shape_at(x, counted)
    ow, osh = shape_at(x, own)
    ok_w, ok_s = ow[np.isfinite(ow)], osh[np.isfinite(osh)]
    rounder = np.array([bool(ok_s.size and np.isfinite(v) and v < ok_s.min()) for v in cs], bool)
    wider = np.array([bool(ok_w.size and np.isfinite(v) and v > ok_w.max()) for v in cw], bool)
    for b, w, sh, r, wd in zip(rows, cw, cs, rounder, wider):
        b.update(width_ms=None if not np.isfinite(w) else float(w), sharp=None if not np.isfinite(sh) else float(sh),
                 rounder=bool(r), wider=bool(wd))

    def span(v):
        return [float(v.min()), float(np.median(v)), float(v.max())] if v.size else None

    own_s = {"n": int(len(own)), "width_ms": span(ok_w), "sharp": span(ok_s)} if len(own) else None
    return rounder, wider, own_s


def shape_back(beats, counted, rounder, wider, n: int, family: str) -> dict:
    """Does the finding come back with the counted beats rounder, wider, or either, taken away (holds)?"""
    counted = np.asarray(counted, np.int64)
    rounder, wider = np.asarray(rounder, bool), np.asarray(wider, bool)
    return {k: bool(m.any()) and not holds(beats, counted[m], n, family)
            for k, m in (("rounder", rounder), ("wider", wider), ("either", rounder | wider))}


def beat_windows_on(x_len: int, p5, valid, s: int, win: int) -> list:
    """The beat windows the beat model ran on (beat_check_eval.beat_windows) that overlap the rate window at s."""
    blen = C.window_samples("beat")
    return [b for b in BC.beat_windows(x_len, p5, valid) if b < s + win and b + blen > s]


# ------------------------------------------------------------------ now_p's windows, one by one
def families(rep) -> set:
    return {f.family for f in rep.findings}


def window_reports(x, s: int, bm, whole: bool, pw, tpl) -> dict:
    """carry_fix_eval.reports on the window at s, as version_run calls it for now_p (no memory handed on)."""
    step = int(C.RULES_STRIDE_SEC * FS)
    win = int(C.RULES_WINDOW_SEC * FS)
    inside = bm[np.searchsorted(bm, s):np.searchsorted(bm, s + win)] - s
    with V.now_p():
        if Q.MEMORY_CARRY or Q.TEMPLATE_GUARD:
            raise RuntimeError("now_p hands something on from window to window: its windows cannot be looked at one "
                               "by one")
        reps, _ = CF.reports(np.asarray(x[s:s + win], float), inside, whole, None, step, pw, tpl)
    return reps


def gap_windows(ys, skip, p5, bm, covered, pw, tpl, gap) -> list:
    """now_p's rate windows overlapping a built gap (stretch samples) by more than real_recount.OVERLAP, on
    version_run's grid: [{start, whole, covered, gate, ours, check, held}]: ours and check, the absence each report
    found on the gap (pause_miss_why.on_report); held, ours's stronger."""
    win, step = int(C.RULES_WINDOW_SEC * FS), int(C.RULES_STRIDE_SEC * FS)
    cum = np.concatenate([[0], np.cumsum(np.asarray(skip, bool))])
    cov = np.concatenate([[0], np.cumsum(~np.asarray(covered, bool))])
    out = []
    for s in range(0, len(ys) - win + 1, step):
        if cum[s + win] - cum[s] or RR.overlap((s, s + win - 1), gap) <= RR.OVERLAP:
            continue
        whole = bool(cov[s + win] - cov[s] == 0)
        reps = window_reports(ys, s, bm, whole, pw, tpl)
        ours, check = PM.on_report(reps[OURS], s, gap), PM.on_report(reps[CHECK], s, gap)
        out.append({"start": s, "whole": bool(s <= gap[0] and gap[1] < s + win), "covered": whole,
                    "gate": gate_p(p5, s, win), "ours": ours, "check": check, "held": RANK[ours] > RANK[check]})
    return out


def alert_windows(sig, skip, run: dict, pw, tpl, a: dict) -> list:
    """now_p's rate windows ending within eval_rules_holter.MATCH_SEC of a labelled alert, on version_run's grid:
    [{start, end_sec, whole, covered, gate, ours, check, held}]: ours and check, each report has the alert's finding (an
    absence on its labelled gap, pause_miss_why.on_report; else a finding of its family)."""
    from munji_ai.eval.eval_rules_holter import MATCH_SEC

    win, step = int(C.RULES_WINDOW_SEC * FS), int(C.RULES_STRIDE_SEC * FS)
    cum = np.concatenate([[0], np.cumsum(np.asarray(skip, bool))])
    cov = np.concatenate([[0], np.cumsum(~np.asarray(run["covered"], bool))])
    t, fam = float(a["t"]), a["family"]
    gap = tuple(int(v) for v in a["gap"]) if a.get("gap") else None
    out = []
    for s in range(0, len(sig) - win + 1, step):
        end = (s + win) / FS
        if abs(end - t) > MATCH_SEC or cum[s + win] - cum[s]:
            continue
        whole = bool(cov[s + win] - cov[s] == 0)
        reps = window_reports(sig, s, run["bm"], whole, pw, tpl)
        if fam == "absence":
            ours = PM.on_report(reps[OURS], s, gap) is not None
            check = PM.on_report(reps[CHECK], s, gap) is not None
        else:
            ours, check = fam in families(reps[OURS]), fam in families(reps[CHECK])
        out.append({"start": s, "end_sec": end, "whole": bool(gap is not None and s <= gap[0] and gap[1] < s + win),
                    "covered": whole, "gate": gate_p(run["p5"], s, win), "ours": ours, "check": check,
                    "held": bool(ours and not check)})
    return out


def chosen(held: list, mid: float | None = None, t: float | None = None) -> dict:
    """The window looked at (docstring step 2): holding the gap whole, centred nearest it (mid, samples); or, for a
    bradycardia, ending nearest t (s)."""
    half = int(C.RULES_WINDOW_SEC * FS) // 2
    if mid is not None:
        return min(held, key=lambda w: (not w["whole"], abs(w["start"] + half - mid), w["start"]))
    return min(held, key=lambda w: (abs(w["end_sec"] - t), w["start"]))


# ------------------------------------------------------------------ one built pause
def pause_why(key: str, case: dict, sig, beats, skip, valid, size, pw, tpl, gate_ckpt, model) -> tuple:
    """One built pause weaker with the check, found again and looked at (docstring): (its row, its picture's data or
    None)."""
    p, row = case["pause"], base_row(key, case)
    win = int(C.RULES_WINDOW_SEC * FS)
    c, kind, gap_sec = int(p["centre"]), p["kind"], p["gap_sec"]
    again = V.pause_case(key.split("/", 1)[1], sig, beats, skip, valid, c, kind, gap_sec, size, pw, tpl, gate_ckpt,
                         model)
    row["now"] = {e: again["engines"][e]["kind"] for e in (OURS, CHECK)} if again.get("built") else None
    if row["now"] != row["run"] or again.get("gap") != p.get("gap"):
        row["cause"] = "not found again"
        return row, None
    y, kept, gap = G.build_pause(sig, beats, c, kind, gap_sec)
    s = c - win // 2
    s0, s1 = s - int(G.HISTORY_SEC * FS), s + win + int(G.AFTER_SEC * FS)
    ys, orig = np.asarray(y[s0:s1], float), np.asarray(sig[s0:s1], float)
    ok = np.asarray(valid[s0:s1], bool)
    lab = kept[(kept >= s0) & (kept < s1)] - s0
    g = (int(gap[0]) - s0, int(gap[1]) - s0)
    taken = beats[(beats > gap[0]) & (beats < gap[1])] - s0
    p5 = BC.RG.gate_blocks(gate_ckpt, ys)
    bm, covered, _ = BC.beat_model_beats(ys, p5, ok, model)
    bm = np.sort(np.asarray(bm, np.int64))
    looks = gap_windows(ys, np.asarray(skip[s0:s1], bool), p5, bm, covered, pw, tpl, g)
    held = [w for w in looks if w["held"]]
    row.update(windows=len(looks), held_windows=len(held))
    if not held:
        row["cause"] = "no window held it"
        return row, None
    w = chosen(held, mid=(g[0] + g[1]) / 2)
    b0 = w["start"]
    inw = bm[(bm >= b0) & (bm < b0 + win)]
    edge = int(PM.EDGE_SEC * FS)
    inside = inw[(inw > g[0] + edge) & (inw < g[1] - edge)]
    codes = built_places(len(ys), taken, g, kind)[inside]
    row["cause"] = built_cause(inw - b0, inside - b0, codes, win)
    row["alone"] = alone_of(inw - b0, inside - b0, codes, win, "absence", BUILT_PLACES) if inside.size else {}
    events = beat_events(ys, beat_windows_on(len(ys), p5, ok, b0, win), model)
    loc = local_templates(ys, lab, g[0], g[1], True, True)
    left = PM.leftovers(ys, orig, g, taken, bm)
    row.update(window_sec=(b0 + s0) / FS, whole=w["whole"], gate=w["gate"], gap_len_sec=(g[1] - g[0]) / FS,
               noise_mv=left["noise_mv"], patient_beat=loc is not None,
               taken=[{"t": (t["at"] + s0) / FS, "left_mv": t["size_mv"], "beat_mv": t["beat_mv"]}
                      for t in left["taken"]],
               inside=beat_rows(ys, orig, inside, codes, BUILT_PLACES, events, lambda r: loc, pw, s0))
    row["p_alone"] = p_alone(inw - b0, inside - b0, row["inside"], win, "absence")
    rounder, wider, row["own_shape"] = add_shape(row["inside"], ys, inside, lab[(lab >= b0) & (lab < b0 + win)])
    row["shape_back"] = shape_back(inw - b0, inside - b0, rounder, wider, win, "absence")
    title = (f"{key} at {row['at_sec']:.0f} s ({case['what']}): built {kind} of {gap_sec:.1f} s, "
             f"{'clean' if row['clean'] else 'not clean'}; {row['run'][OURS]} without the check, "
             f"{row['run'][CHECK] or 'none'} with it\n{row['cause']}: {len(inside)} beat{'s' * (len(inside) != 1)} "
             f"counted inside; window mean P(usable) {w['gate'] if w['gate'] is None else round(w['gate'], 2)}")
    strip = strip_of(ys[b0:b0 + win], (b0 + s0) / FS, lab - b0, inw - b0,
                     [(int(r - b0), b["place"], b["is_p"] is True) for r, b in zip(inside, row["inside"])],
                     taken - b0, (g[0] - b0, g[1] - b0), title)
    return row, strip


# ------------------------------------------------------------------ one labelled alert
def record_run(sig, beats, skip, valid, pw, tpl, gate_ckpt, model) -> dict:
    """The record as beat_check_v3_eval.record_job runs it: the gate, the beat model, now_p's rate alerts both ways."""
    p5 = BC.RG.gate_blocks(gate_ckpt, sig)
    bm, covered, errors = BC.beat_model_beats(sig, p5, valid, model)
    with V.now_p():
        rr = G.version_run(sig, beats, skip, p5, bm, covered, pw, tpl)
    return {"p5": p5, "bm": np.sort(np.asarray(bm, np.int64)), "covered": covered, "errors": errors, "eng": rr["eng"]}


def far_from(beats, at, tol: int) -> np.ndarray:
    """Which of at have no beat of beats (sorted) within tol samples."""
    beats, at = np.asarray(beats, np.int64), np.asarray(at, np.int64)
    if not beats.size:
        return np.ones(len(at), bool)
    i = np.clip(np.searchsorted(beats, at), 1, len(beats) - 1) if len(beats) > 1 else np.zeros(len(at), np.int64)
    d = np.minimum(np.abs(beats[i] - at), np.abs(beats[np.maximum(i - 1, 0)] - at))
    return d > tol


def alert_why(key: str, case: dict, sig, beats, skip, valid, pw, tpl, run: dict, model) -> tuple:
    """One labelled alert caught without the check and missed with it, found again and looked at (docstring): (its row,
    its picture's data or None)."""
    from munji_ai.eval.eval_rules_holter import reference_report

    a, row = case["alert"], base_row(key, case)
    fam, t = a["family"], float(a["t"])
    win = int(C.RULES_WINDOW_SEC * FS)
    row["now"] = {e: bool(RR.caught_strict(t, fam, a.get("gap"), run["eng"][e])) for e in (OURS, CHECK)}
    if not (row["now"][OURS] and not row["now"][CHECK]):
        row["cause"] = "not found again"
        return row, None
    if fam not in ("brady", "absence"):
        row.update(cause="other", why="only a bradycardia or an absence is looked at")
        return row, None
    looks = alert_windows(sig, skip, run, pw, tpl, a)
    held = [w for w in looks if w["held"]]
    row.update(windows=len(looks), held_windows=len(held))
    if not held:
        row["cause"] = "no window held it"
        return row, None
    gap = tuple(int(v) for v in a["gap"]) if fam == "absence" else None
    w = chosen(held, mid=(gap[0] + gap[1]) / 2) if gap else chosen(held, t=t)
    s = w["start"]
    bm = run["bm"]
    inw = bm[(bm >= s) & (bm < s + win)]
    lab = beats[(beats >= s) & (beats < s + win)]
    if gap:
        edge = int(PM.EDGE_SEC * FS)
        counted = inw[(inw > gap[0] + edge) & (inw < gap[1] - edge)]
        loc = local_templates(sig, beats, gap[0], gap[1], True, True)

        def loc_of(r):
            return loc
    else:
        counted = inw[far_from(beats, inw, W.TOL)]
        cache: dict = {}

        def loc_of(r):
            i = int(np.searchsorted(beats, r))
            if i == 0 or i >= len(beats):
                return None
            k = (int(beats[i - 1]), int(beats[i]))
            if k not in cache:
                cache[k] = local_templates(sig, beats, k[0], k[1], True, True)
            return cache[k]
    near = beats[(beats >= s - win) & (beats < s + 2 * win)] - s     # the labelled beats around, past its edges too
    codes = PM.places(win, near)[counted - s]
    family = "absence" if gap else fam
    back = bool(counted.size) and not holds(inw - s, counted - s, win, family)
    row["cause"] = "the beats it counted" if back else "other"
    row["alone"] = alone_of(inw - s, counted - s, codes, win, family, LABEL_PLACES) if counted.size else {}
    events = beat_events(sig, beat_windows_on(len(sig), run["p5"], valid, s, win), model)
    ref, got = reference_report(lab - s, 0, win), reference_report(inw - s, 0, win)
    row.update(window_sec=s / FS, whole=w["whole"], gate=w["gate"],
               labelled={"beats": int(lab.size), "bpm": ref.bpm, "findings": [f.kind for f in ref.findings]},
               beat_model={"beats": int(inw.size), "bpm": got.bpm, "findings": [f.kind for f in got.findings]},
               missed=int(far_from(bm, lab, W.TOL).sum()) if not gap else None,
               inside=beat_rows(sig, None, counted, codes, LABEL_PLACES, events, loc_of, pw, 0))
    row["p_alone"] = p_alone(inw - s, counted - s, row["inside"], win, family)
    rounder, wider, row["own_shape"] = add_shape(row["inside"], sig, counted, lab)
    row["shape_back"] = shape_back(inw - s, counted - s, rounder, wider, win, family)
    if gap:
        left = PM.leftovers(np.asarray(sig, float), np.asarray(sig, float), gap, [], inw)
        row.update(gap_len_sec=(gap[1] - gap[0]) / FS, noise_mv=left["noise_mv"], patient_beat=loc is not None)
    title = (f"{key} {fam} at {t:.1f} s ({case['what']}, {a.get('verdict')}): caught without the check, missed with it"
             f"\n{row['cause']}: {len(counted)} beat{'s' * (len(counted) != 1)} counted "
             + ("inside the labelled gap" if gap else "that no labelled beat is within 150 ms of")
             + f"; window mean P(usable) {w['gate'] if w['gate'] is None else round(w['gate'], 2)}")
    rel = (gap[0] - s, gap[1] - s) if gap else None
    strip = strip_of(sig[s:s + win], s / FS, lab - s, inw - s,
                     [(int(r - s), b["place"], b["is_p"] is True) for r, b in zip(counted, row["inside"])], [], rel,
                     title, around=None if gap else counted - s)
    return row, strip


# ------------------------------------------------------------------ one record
def record_job(args: tuple) -> tuple:
    """One record's cases (pause_why, alert_why), loaded and learnt as beat_check_v3_eval.record_job: (record key,
    rows, pictures' data, note)."""
    key, ds, name, raw, gate_ckpt, beat_ckpt, todo = args
    try:
        from munji_ai.data import template_pairs as TP
        from munji_ai.eval import eval_rules_holter as H

        sig, beats, skip = BC.W.load(name, raw, ds)
        beats = np.sort(np.asarray(beats, np.int64))
        skip = np.asarray(skip, bool)
        valid = ~H.missing_mask(ds, name, raw, len(sig))
        tpl, wide, pw = CF.learnt(sig, TP.TEMPLATE_SEARCH_SEC)
        size = TP.patient_qrs_mv(wide, FS)
        model = BC.segmenter(beat_ckpt)
        run, rows, strips = None, [], []
        for case in todo:
            try:
                if "pause" in case:
                    row, strip = pause_why(key, case, sig, beats, skip, valid, size, pw, tpl, gate_ckpt, model)
                else:
                    if run is None:
                        run = record_run(sig, beats, skip, valid, pw, tpl, gate_ckpt, model)
                    row, strip = alert_why(key, case, sig, beats, skip, valid, pw, tpl, run, model)
            except Exception as err:                         # one case: named, counted by E1
                row, strip = dict(base_row(key, case), cause="error", why=f"{type(err).__name__}: {err}"), None
            rows.append(row)
            strips.append(strip)
        return key, rows, strips, ""
    except Exception as e:                                       # report, do not stop the run
        return key, [], [], f"{type(e).__name__}: {e}"


def jobs_of(cases: list, raw: Path, extra: Path, gate_ckpt: Path, beat_ckpt: Path) -> list:
    """One job a record, its cases in order."""
    by: dict = {}
    for c in cases:
        by.setdefault(c["key"], []).append(c)
    out = []
    for key, todo in by.items():
        tag, name = key.split("/", 1)
        ds, where = SOURCE_OF[tag]
        out.append((key, ds, name, extra if where == "extra" else raw, gate_ckpt, beat_ckpt, todo))
    return out


def run_jobs(jobs: list, workers: int, t0: float) -> tuple:
    """(rows, {case n: picture's data}, notes): each job's, as they end."""
    import beat_check_v3_why as M                         # by module name, so spawned workers find it

    rows, strips, notes = [], {}, []
    if workers <= 1:
        results = (M.record_job(j) for j in jobs)
    else:
        import multiprocessing
        from concurrent.futures import ProcessPoolExecutor, as_completed

        ex = ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"))
        futs = [ex.submit(M.record_job, j) for j in jobs]
        results = (f.result() for f in as_completed(futs))
    for i, (key, rs, ss, note) in enumerate(results):
        if note:
            notes.append((key, note))
        rows += rs
        strips.update({r["n"]: s for r, s in zip(rs, ss) if s is not None})
        print(f"  {i + 1}/{len(jobs)}  {key}  {time.time() - t0:.0f} s" + (f"  ({note})" if note else ""), flush=True)
    if workers > 1:
        ex.shutdown()
    return sorted(rows, key=lambda r: r["n"]), strips, notes


# ------------------------------------------------------------------ the answer
def expected(rows: list) -> list:
    """[(E, what, held: True, False or None when there is nothing to judge it on)] (docstring)."""
    def half(k: int, n: int):
        return None if n == 0 else k > n / 2

    clean = [r for r in rows if r["what"] == "clean"]
    ctrl = [r for r in rows if r["what"] == "control"]
    nb = [r for r in clean if r["cause"] in NOT_BUILD]
    out = [("E1", "every case found again", all(r["cause"] not in ("not found again", "error") for r in rows)),
           ("E2", f"clean built pauses held by more than the build's leftover: {len(nb)} of {len(clean)}",
            half(len(nb), len(clean))),
           ("E3", f"of those, held by the P waves alone: {sum(bool(r.get('p_alone')) for r in nb)} of {len(nb)}",
            half(sum(bool(r.get("p_alone")) for r in nb), len(nb))),
           ("E4", "control held by the build's leftover alone: "
            f"{sum(r['cause'] == CAUSES_PAUSE[3] for r in ctrl)} of {len(ctrl)}",
            half(sum(r["cause"] == CAUSES_PAUSE[3] for r in ctrl), len(ctrl)))]
    brady = [r for r in rows if r["what"] == "real" and r.get("family") == "brady"]
    if brady:
        each = []
        for r in brady:
            pt = sum(is_p_wave(b) or b["place"] == "T" for b in r["inside"])
            each.append(r["cause"] == "the beats it counted" and pt > len(r["inside"]) / 2)
        out.append(("E5", "REAL bradycardias lost brought back by the beats counted, most P waves or at a T place: "
                    f"{sum(each)} of {len(each)}", all(each)))
    else:
        out.append(("E5", "no REAL bradycardia lost", None))
    unsure = [r for r in rows if r["what"] == "unsure" and r.get("family") == "absence"]
    if unsure:
        al = [[b["alike"] for b in r["inside"]] for r in unsure]
        known = all(r["cause"] == "the beats it counted" and v and None not in v for r, v in zip(unsure, al))
        out.append(("E6", "UNSURE absences lost with no beat inside alike the patient's: "
                    f"{sum(not any(v) for v in al)} of {len(al)}", all(not any(v) for v in al) if known else None))
    else:
        out.append(("E6", "no UNSURE absence lost", None))
    pa = [r for r in clean if r.get("p_alone")]
    k7 = sum(bool((r.get("shape_back") or {}).get("rounder")) for r in pa)
    out.append(("E7", f"clean built pauses the P waves alone hold, back with the rounder taken away: {k7} of {len(pa)}",
                half(k7, len(pa))))
    lo = [r for r in clean if r["cause"] == CAUSES_PAUSE[3]]
    k8 = sum(bool((r.get("shape_back") or {}).get("rounder")) for r in lo)
    out.append(("E8", f"clean built pauses the build's leftover holds, back with the rounder taken away: {k8} of "
                f"{len(lo)}", None if not lo else k8 < len(lo) / 2))
    return out


def beat_text(b: dict) -> str:
    model = ", ".join(f"{m['cls']} {m['p']:.2f}" for m in b["model"]) or "no beat of the model there"
    alike = {True: "alike the patient's beat", False: "not alike", None: "no patient's beat to compare"}[b["alike"]]
    was = f", {b['was_mv']:.2f} mV as recorded" if b.get("was_mv") is not None else ""
    p = {True: "a P wave by the app's check", False: "not a P wave by it", None: "no P wave learnt"}[b.get("is_p")]
    shape = ""
    if b.get("width_ms") is not None or b.get("sharp") is not None:
        flags = [k for k in ("rounder", "wider") if b.get(k)]
        shape = (f"; {num(b.get('width_ms'), '.0f', ' ms')} wide, {num(b.get('sharp'), '.0f', ' /s')} slope per mV"
                 + (f", {' and '.join(flags)}" if flags else ""))
    return f"{b['place']} at {b['t']:.2f} s, {b['mv']:.2f} mV{was} ({model}; {alike}; {p}{shape})"


def num(v, f: str, unit: str = "") -> str:
    return "?" if v is None else f"{v:{f}}{unit}"


def case_lines(r: dict) -> list:
    if "kind" in r:
        head = (f"  {r['record']} at {r['at_sec']:.0f} s: built {r['kind']} of {r['gap_sec']:.1f} s, "
                f"{'clean' if r['clean'] else 'not clean'}" + (f" (largest leftover {r['left_max_mv']:.2f} mV)"
                                                               if r.get("left_max_mv") is not None else "")
                + f": {r['cause']}")
    else:
        head = f"  {r['record']} {r['family']} at {r['at_sec']:.1f} s ({r['what']}, {r.get('verdict')}): {r['cause']}"
    out = [head + (f" ({r['why']})" if r.get("why") else "")]
    if r.get("alone"):
        out.append("      alone holds it: " + ", ".join(f"{k} {'yes' if v else 'no'}" for k, v in r["alone"].items())
                   + f"; the P waves alone: {'yes' if r.get('p_alone') else 'no'}")
    if r.get("labelled"):
        out.append(f"      the labelled beats: {r['labelled']['beats']}, {r['labelled']['bpm']:.1f} bpm, "
                   f"{r['labelled']['findings']}; the beat model's: {r['beat_model']['beats']}, "
                   f"{r['beat_model']['bpm']:.1f} bpm, {r['beat_model']['findings']}"
                   + (f"; labelled beats it missed: {r['missed']}" if r.get("missed") is not None else ""))
    if r.get("noise_mv") is not None:
        out.append(f"      the gap's noise {r['noise_mv']:.3f} mV; window from {r['window_sec']:.1f} s")
    beats = r.get("inside", [])
    if beats:
        out.append(f"      {len(beats)} counted: {sum(is_p_wave(b) for b in beats)} P waves; "
                   + counts(Counter(b["place"] for b in beats)))
    own = r.get("own_shape")
    if beats and own:
        sb = r.get("shape_back") or {}
        out.append(f"      the patient's own {own['n']} beats: {num((own['width_ms'] or [None] * 3)[0], '.0f')} to "
                   f"{num((own['width_ms'] or [None] * 3)[2], '.0f')} ms wide, slope per mV "
                   f"{num((own['sharp'] or [None] * 3)[0], '.0f')} to {num((own['sharp'] or [None] * 3)[2], '.0f')} /s;"
                   f" counted rounder {sum(bool(b.get('rounder')) for b in beats)}, wider "
                   f"{sum(bool(b.get('wider')) for b in beats)} of {len(beats)}; back with them taken away: rounder "
                   f"{'yes' if sb.get('rounder') else 'no'}, wider {'yes' if sb.get('wider') else 'no'}, either "
                   f"{'yes' if sb.get('either') else 'no'}")
    out += [f"      {beat_text(b)}" for b in beats[:LIST_BEATS]]
    if len(beats) > LIST_BEATS:
        out.append(f"      ... {len(beats) - LIST_BEATS} more in the results file")
    return out


def counts(c: Counter) -> str:
    return ", ".join(f"{k} {n}" for k, n in c.most_common()) or "none"


def tally_lines(rows: list, what: str, label: str) -> list:
    """A group of cases: how many, by source (and kind), their causes, the beats counted, then each case."""
    rs = [r for r in rows if r["what"] == what]
    if not rs:
        return [f"{label}: none"]
    built = what in ("clean", "control")
    beats = [b for r in rs for b in r.get("inside", [])]
    head = f"{label}: {len(rs)} ({counts(Counter(r['record'].split('/')[0] for r in rs))})"
    if built:
        head += f", by kind {counts(Counter(r['kind'] for r in rs))}"
    causes = Counter(r["cause"] for r in rs)
    order = CAUSES_PAUSE + CAUSES_ALERT[2:] + ("error",)
    lines = [head, "   causes: " + ", ".join(f"{k} {causes[k]}" for k in order if causes.get(k)),
             f"   beats counted: {counts(Counter(b['place'] for b in beats))}; P waves "
             f"{sum(is_p_wave(b) for b in beats)} of {len(beats)}; alike the patient's beat "
             f"{sum(b['alike'] is True for b in beats)} of {len(beats)}; the beat model's class "
             f"{counts(Counter(b['model'][0]['cls'] for b in beats if b['model']))}"]
    if any("rounder" in b for b in beats):
        by = Counter(b["place"] for b in beats)
        rd = Counter(b["place"] for b in beats if b.get("rounder"))
        wd = Counter(b["place"] for b in beats if b.get("wider"))
        lines.append("   rounder than every one of the patient's own beats: "
                     + ", ".join(f"{k} {rd[k]} of {n}" for k, n in by.most_common())
                     + "; wider: " + ", ".join(f"{k} {wd[k]} of {n}" for k, n in by.most_common())
                     + "; cases back with the rounder taken away "
                     + f"{sum(bool((r.get('shape_back') or {}).get('rounder')) for r in rs)}, the wider "
                     + f"{sum(bool((r.get('shape_back') or {}).get('wider')) for r in rs)}, either "
                     + f"{sum(bool((r.get('shape_back') or {}).get('either')) for r in rs)} of {len(rs)}")
    if built:
        nb = [r for r in rs if r["cause"] in NOT_BUILD]
        lines.append(f"   held by more than the build's leftover {len(nb)}; of those, by the P waves alone "
                     f"{sum(bool(r.get('p_alone')) for r in nb)}")
    for r in rs:
        lines += case_lines(r)
    return lines


def report(rows: list, notes: list, judged: bool) -> list:
    lines = tally_lines(rows, "clean", "CLEAN BUILT PAUSES WEAKER WITH THE CHECK")
    lines += tally_lines(rows, "real", "REAL LABELLED ALERTS LOST")
    lines += tally_lines(rows, "unsure", "UNSURE ABSENCES LOST")
    lines += tally_lines(rows, "control", "CONTROL: BUILT PAUSES WEAKER WITH THE CHECK, NOT CLEAN")
    if notes:
        lines.append("records that gave no result: " + "; ".join(f"{k}: {n}" for k, n in notes))
    lines.append("EXPECTED ANSWER (written before any run)"
                 + ("" if judged else ": not checked (a quick look, or a record gave no result)"))
    if judged:
        for e, what, held in expected(rows):
            lines.append(f"  {e}. {what}: " + {True: "as expected", False: "NOT as expected",
                                               None: "nothing to judge it on"}[held])
    return lines


# ------------------------------------------------------------------ pictures
def strip_of(x, start_sec: float, labels, bm, marked: list, taken, gap, title: str, around=None) -> dict:
    """One picture's data: the window x (from start_sec s), the labelled beats, the beat model's beats, the counted
    ones [(sample, place, a P wave by the app's check)], the beats taken out, the gap ((lo, hi) or None) and the close
    up's span: the gap with 2 s each side, else 10 s around the counted beats (around)."""
    n, pad = len(x), int(2 * FS)
    if gap is not None:
        focus = (max(0, int(gap[0]) - pad), min(n, int(gap[1]) + pad))
    else:
        mid = int(np.median(around)) if around is not None and len(around) else n // 2
        focus = (max(0, mid - int(5 * FS)), min(n, mid + int(5 * FS)))
    return {"x": np.asarray(x, np.float32), "start_sec": float(start_sec), "labels": [int(v) for v in labels],
            "bm": [int(v) for v in bm], "marked": [(int(p), k, bool(q)) for p, k, q in marked],
            "taken": [int(v) for v in taken],
            "gap": None if gap is None else (int(gap[0]), int(gap[1])), "focus": focus, "title": title}


def draw(strips: list, out: Path) -> list:
    """PER_PAGE pictures a page: the window and a close up; the labelled beats under the trace, the beat model's above
    it, each counted beat circled and marked by its place (a P over the mark: the app's P-wave check calls it a P
    wave), the beats taken out dashed, the gap shaded."""
    strips = [s for s in strips if s]
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("page_*.png"):
        old.unlink()
    if not strips:
        return []
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    files = []
    for page in range(0, len(strips), PER_PAGE):
        part = strips[page:page + PER_PAGE]
        tall = 2.9 * len(part) + 1.0
        fig, axes = plt.subplots(len(part), 2, figsize=(15, tall), squeeze=False, gridspec_kw={"width_ratios": [3, 2]})
        shown, any_p = [], False
        for row, st in zip(axes, part):
            x, t0 = np.asarray(st["x"], float), st["start_sec"]
            for ax, (lo, hi) in zip(row, ((0, len(x)), st["focus"])):
                lo, hi = max(0, int(lo)), min(len(x), int(hi))
                k = np.arange(lo, hi)
                ax.plot(t0 + k / FS, x[lo:hi], color=COLOURS["trace"], lw=0.7)
                if st["gap"]:
                    ax.axvspan(t0 + st["gap"][0] / FS, t0 + st["gap"][1] / FS, color=COLOURS["gap"], zorder=0)
                top, bot = float(np.max(x[lo:hi])), float(np.min(x[lo:hi]))
                h = max(top - bot, 1e-6)
                for v in st["taken"]:
                    if lo <= v < hi:
                        ax.axvline(t0 + v / FS, color=COLOURS["taken"], lw=0.8, ls="--", zorder=0)
                for pos, y0, colour in ((st["labels"], bot - 0.12 * h, COLOURS["label"]),
                                        (st["bm"], top + 0.06 * h, COLOURS["bm"])):
                    p = np.asarray(pos, float)
                    p = p[(p >= lo) & (p < hi)]
                    ax.vlines(t0 + p / FS, y0, y0 + 0.08 * h, color=colour, lw=1.4)
                for v, place, isp in st["marked"]:
                    if lo <= v < hi:
                        ax.plot(t0 + v / FS, x[v], "o", ms=6, mfc="none", mec=COLOURS[place], mew=1.6)
                        ax.vlines(t0 + v / FS, top + 0.17 * h, top + 0.27 * h, color=COLOURS[place], lw=2.2)
                        if isp:
                            ax.text(t0 + v / FS, top + 0.29 * h, "P", fontsize=6, color=COLOURS[place],
                                    ha="center", va="bottom")
                            any_p = True
                        if place not in shown:
                            shown.append(place)
                ax.set_ylim(bot - 0.2 * h, top + 0.4 * h)
                ax.set_ylabel("mV", fontsize=8)
                ax.tick_params(labelsize=7)
            row[0].set_title(st["title"], fontsize=8, loc="left")
            row[1].set_title("close up", fontsize=8, loc="left")
        for ax in axes[-1]:
            ax.set_xlabel("s in the record", fontsize=8)
        handles = [Line2D([], [], color=COLOURS["label"], lw=2), Line2D([], [], color=COLOURS["bm"], lw=2),
                   Patch(color=COLOURS["gap"]), Line2D([], [], color=COLOURS["taken"], lw=1, ls="--")]
        names = ["labelled beats", "the beat model's beats", "the gap", "a beat taken out (built pause)"]
        for place in shown:
            handles.append(Line2D([], [], color=COLOURS[place], lw=2, marker="o", mfc="none"))
            names.append(f"counted: {place}")
        if any_p:
            handles.append(Line2D([], [], color=COLOURS["trace"], lw=0, marker="$P$"))
            names.append("a P wave by the app's P-wave check")
        fig.legend(handles, names, loc="upper center", ncol=min(len(names), 5), frameon=False, fontsize=8)
        fig.tight_layout(rect=(0, 0, 1, 1 - 0.6 / tall))
        f = out / f"page_{page // PER_PAGE + 1}.png"
        fig.savefig(f, dpi=110)
        plt.close(fig)
        files.append(str(f))
    return files


def to_draw(rows: list, strips: dict) -> list:
    """The pictures, most needed first: the labelled alerts lost, the clean built pauses, the first of the control."""
    order = {"real": 0, "unsure": 1, "clean": 2, "control": 3}
    ctrl = [r["n"] for r in rows if r["what"] == "control"][:DRAW_CONTROL]
    keep = [r for r in rows if r["n"] in strips and (r["what"] != "control" or r["n"] in ctrl)]
    return [strips[r["n"]] for r in sorted(keep, key=lambda r: (order[r["what"]], r["n"]))]


# ------------------------------------------------------------------ the run
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=Path, default=RUN_FILE, help="beat_check_v3_eval.py's results")
    ap.add_argument("--raw", type=Path, default=C.RAW_DIR)
    ap.add_argument("--extra", type=Path, default=BM.EXTRA, help="where the new Icentia11k patients and LTSTDB are")
    ap.add_argument("--checkpoints", type=Path, default=Path("checkpoints"))
    ap.add_argument("--exports", type=Path, default=Path("exports"))
    ap.add_argument("--control", type=int, default=CONTROL, help="built pauses not clean, looked at as a control")
    ap.add_argument("--limit", type=int, default=None, help="only the first cases: a quick look, not checked")
    ap.add_argument("--workers", type=int, default=max(1, min(4, (os.cpu_count() or 2) - 1)))
    ap.add_argument("--out", type=Path, default=V.OUT)
    a = ap.parse_args(argv)

    from munji_ai.inference.app_reference import CHECKPOINTS, checkpoint_check

    if not a.run.exists():
        print(f"no {a.run}: run experiments/beat_check_v3_eval.py first (this looks at what it found)")
        return 1
    ckpt = {k: a.checkpoints / CHECKPOINTS[k] for k in ("gate", "beat")}
    for k, p in ckpt.items():
        if not p.exists():
            print(f"no {k} checkpoint at {p}")
            return 1
        ok, what = checkpoint_check(k, a.checkpoints, a.exports)
        if not ok:
            print(f"{p} is not the {k} checkpoint the app's file was made from ({what}): refused")
            return 1
    js = json.loads(a.run.read_text())
    sha = V.exported("beat", ckpt["beat"], a.exports)[1]
    if js.get("beat_ckpt_sha256") != sha:
        print(f"the run used another beat checkpoint (SHA-256 {str(js.get('beat_ckpt_sha256'))[:12]}, this one "
              f"{sha[:12]}): refused")
        return 1
    cases = cases_of(js, a.control)
    judged = a.limit is None
    if a.limit is not None:
        cases = cases[:a.limit]
    if not cases:
        print("the run lost nothing: nothing to look at")
        return 0
    print(f"  {len(cases)} cases: " + ", ".join(f"{k} {n}" for k, n in Counter(c["what"] for c in cases).items())
          + f"; {len({c['key'] for c in cases})} records, {a.workers} workers", flush=True)
    if a.workers > 1:
        os.environ.setdefault("OMP_NUM_THREADS", "1")
    t0 = time.time()
    rows, strips, notes = run_jobs(jobs_of(cases, a.raw, a.extra, ckpt["gate"], ckpt["beat"]), a.workers, t0)
    judged = judged and not notes
    lines = report(rows, notes, judged)
    print("\nWHY THE BEAT MODEL CHECK WITHHELD WHAT IT LOST (v3)\n" + "\n".join(lines))
    a.out.mkdir(parents=True, exist_ok=True)
    files = draw(to_draw(rows, strips), a.out / PIC_DIR)
    path = a.out / OUT_FILE
    path.write_text(json.dumps({"lines": lines, "judged": judged, "expected": expected(rows) if judged else None,
                                "rows": rows, "notes": [list(n) for n in notes], "run": str(a.run),
                                "beat_ckpt_sha256": sha, "pictures": files}, indent=1, default=float))
    print(f"\n{time.time() - t0:.0f} s; results in {path}; {len(files)} pages of pictures in {a.out / PIC_DIR}",
          flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
