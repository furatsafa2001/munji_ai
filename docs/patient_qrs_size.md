# The patient's QRS size from patch-on, and the T-wave check

Status (30 November 2026): run 1 done. **Both failed their bars**: the T-wave
check stays off, and the patient's size is not adopted (the app does not pass
it). Results: "Run 1" below. Run 2 planned: the size only from 0.5 mV, on
patients run 1 did not use, and the rate alerts behind the quality gate (bars
fixed before running): "Run 2" at the end.

## Why

Three findings of the pacemaker test (`docs/pacemaker_test.md`, "Why the rate
fails"):

1. **Small paced beats lost after one large beat.** The detector keeps a
   memory of the patient's QRS size (ours, `rules/qrs_detect.py`) and will
   only recover a missed beat that is at least half that size. The memory is
   learned anew in every 40 s window, from the first beats found. When a large
   beat comes first (an intrinsic or fusion beat, or what is left of a pacing
   spike), every paced beat under half its size can no longer be recovered. On
   the PTB-XL paced records where GE 12SL and Glasgow Uni-G agree on the rate,
   16 of the 22 wrong records were missed beats (`pacemaker_why_ptbxl.png`).
2. **Ventricular standstill read as a normal rate after 40 s.** The same
   memory is what stops P waves from being counted when the ventricles stop,
   but only in a window that still holds some of the patient's beats. A window
   holding only P waves of 0.20 to 0.30 mV learns them as its beats: 40 beats,
   60 bpm, no asystole (synthetic, `tests/test_rules.py` section 11). The
   asystole alert goes out at the start; 40 s later the rate looks normal.
   Hospital monitors carry the same warning (Philips: during complete heart
   block or pacemaker failure, P waves taller than 1/5 of the R wave can be
   counted and cardiac arrest missed).
3. **The T-wave check was off.** A test line (`is_t = False`) left in on 31
   October turned it off, while the detector's own docstring and
   `docs/rules_engine.md` describe it as on. Every rate result since 31 October
   was measured with it off.

## What changes

- **T-wave check back on** (`qrs_detect.T_WAVE_CHECK = True`), as documented:
  a peak under 360 ms and under half the running RR after a QRS, with under
  60% of its slope, is a T wave.
- **The patient's QRS size from patch-on.** The app already makes the
  patient's template at patch-on (`template_pairs.templates_from_signal`: the
  first qualifying 10 s within 30 min; the comparator and the wide-baseline
  model use it). Its QRS size, peak to valley over +/- 60 ms around R
  (`template_pairs.patient_qrs_mv`), is passed to the rate engine:
  `analyse(x, fs, ref_amp_mv)`. In the detector:
  - the size memory starts from it, instead of from the first beat of the
    window;
  - a beat under 0.5 mV is accepted only if it is at least half the
    remembered size (the rule recovered beats already follow). ANSI/AAMI EC13
    asks a rate meter to count QRS complexes of 0.5 to 5 mV, so a beat of 0.5
    mV or more is always counted (`config.QRS_MUST_COUNT_MV`). Below it is
    where the P waves of standstill sit.

  Until the app has a template (the first minutes after patch-on), the
  detector is exactly as before. Monitors work the same way: Philips relearns
  the patient's beat automatically whenever ECG monitoring is switched on.
- **Not changed:** the 50% share, the EC13 floor (0.15 mV), every threshold
  and timing.

Synthetic checks (`tests/test_rules.py`, section 11), all passing: a whole
window of P waves (0.20, 0.25, 0.30 mV) with the patient's QRS at 1 mV reads
asystole; one large beat followed by small beats of the patient's own size
reads 75 bpm (without the size: 1 beat, asystole); beats of 0.6 mV are still
counted for a patient whose QRS is 2 mV; without a size, nothing changes.

## What it cannot do

- **A patient whose own beat at patch-on is large, and who is paced only
  sometimes, with small paced beats.** Those beats stay under half the
  remembered size and can still be lost: a false slow rate or asystole.
  Hospital monitors warn of the same (GE: low-amplitude QRS beats may impair
  paced beat detection and cause false asystole alarms).
- **Pacing pulses with no heartbeat after them** (a pacemaker that fails to
  capture). On the 0.5-40 Hz signal at 250 Hz, what is left of a pulse looks
  like a QRS. Synthetic test, pulses of 2 to 700 mV and 0.1 to 2 ms (the range
  IEC 60601-2-27 asks monitors to reject), through the chip's 0.5-40 Hz band
  (its filter order is not known to us; 2nd order assumed): today 28
  of the 32 settings are counted as beats, from 2 mV up; with the size (patient
  QRS 1 mV), 21, from 5 mV up. The asystole would be missed. Rejecting pacing
  pulses needs pulse detection in the hardware, as monitors have; monitors
  still warn that rate meters may count pacemaker pulses during cardiac
  arrest. This stays a limit in the model card.
- **P waves of 0.5 mV or more, or at least half a small patient's QRS** (a
  patient QRS of 0.4 mV): still counted.

## The run: four versions on the same data

`experiments/patient_size_eval.py`:

| Version | T-wave check | Patient size |
|---|---|---|
| now | off | no (as since 31 October) |
| T | on | no |
| size | off | yes |
| T+size | on | yes |

Data, never the test split:
- **NSRDB**: the train and val records, 24 h each, through
  `eval_rules_holter.evaluate_record` (heart rate within EC13, alerts caught
  against the same rules on the annotated beats, false alerts). Template on
  the first 30 min, as the app.
- **Icentia11k**: the first record (patch-on) of 20 patients, train and val,
  seeded draw; same measures. The closest data to the patch.
- **PhysioNet/CinC 2015**: the training alarms for asystole, extreme
  bradycardia and extreme tachycardia, true and false
  (`eval_rules_challenge2015`). Template on the 250 s before the 50 s the
  engine is run on.
- **PTB-XL**: the pacemaker test's 271 paced and 271 unpaced 10 s records,
  folds 1 to 9. The template is made on the same 10 s, all there is: a mixed
  record's template can be its large beats, so PTB-XL can understate what the
  size does.
- **Synthetic**: the pacing pulses above (2nd-order band assumed), with the
  patient's QRS at 1.0 and 0.4 mV; whole windows of standstill P waves (0.20
  to 0.30 mV).

## Pass bars (fixed 30 November 2026, before running)

**No harm**, a version against its baseline:
- NSRDB and Icentia11k, each: heart rate within EC13 not lower by more than
  0.5 percentage points; no reference alert lost (alerts caught, all
  families, not fewer); false alerts per 24 h (all families) not higher by
  more than 0.1.
- CinC 2015: true alarms raised (asystole, bradycardia, tachycardia) not
  fewer; false alarms raised not more.
- PTB-XL unpaced: records right not fewer.
- Pulses: no pulse setting counted that the baseline does not count.

**Bar T, the T-wave check:** "T" against "now", no harm. Pass: it stays on.
Fail: it goes back off, and the detector's docstring and
`docs/rules_engine.md` are corrected to say it is off.

**Bar S, the patient's size:** against the T-wave setting kept ("T+size"
against "T", or "size" against "now"): no harm, and every whole window of
standstill P waves reads asystole for a patient QRS of 1 mV. Pass: adopted;
the app passes the size to the rate engine (Furat, Dart port). Fail: not
adopted.

**Bar P1, the paced heart rate** (as in `docs/pacemaker_test.md`), on the
version kept: paced records right at least the unpaced share less two
standard errors. Reported either way; it decides what the model card says
about paced patients.

## How to run

```
python tests/test_rules.py
python tests/test_patient_size_eval.py
caffeinate -i python experiments/patient_size_eval.py
```

About an hour on the Mac (4 workers); NSRDB is most of it. A quick look
first: `--parts pulses ptbxl` (a minute). Results:
`checkpoints/patient_size/patient_size_eval.json`.

## Run 1 (30 November)

PTB-XL, NSRDB (18 records, train and val) and 20 Icentia11k patients;
CinC 2015 skipped (not at `data/challenge2015/training` on the Mac). 1,419 s.

| | now | T | size |
|---|---|---|---|
| NSRDB: rate within EC13 | 0.9982 | 0.9982 | 0.9987 |
| NSRDB: alerts caught | 9 of 637 | 9 | 9 |
| NSRDB: false alerts per 24 h | 2.44 | 2.57 | 0.38 |
| Icentia11k: rate within EC13 | 0.9460 | 0.9557 | 0.9487 |
| Icentia11k: alerts caught | 13 of 31 | 15 | 4 |
| Icentia11k: false alerts per 24 h | 110.59 | 112.70 | 61.09 |
| PTB-XL unpaced right (of 271) | 264 | 264 | 264 |
| PTB-XL paced right (of 271) | 85.2% | 85.2% | 84.9% |

(No quality gate, as in eval_rules_holter: false alerts are an upper bound.
The reference alerts are the same rules on the annotated beats.)

- **Bar T: FAIL.** False alerts rose by more than 0.1 per 24 h on both (NSRDB
  +0.13, Icentia11k +2.1), although the rate within EC13 rose on Icentia11k and
  2 more alerts were caught. The T-wave check stays off; the detector's
  docstring and `docs/rules_engine.md` now say so.
- **Bar S ("size" against "now"): FAIL.** False alerts fell by 84% on NSRDB and
  45% on Icentia11k and the rate within EC13 rose on both, but 9 of the 13
  alerts "now" caught on Icentia11k were lost. Not adopted. Standstill read as
  asystole and no pulse setting was added, as on the synthetic checks.
- **Bar P1: FAIL** on every version: the paced rate did not improve. PTB-XL's
  10 s templates (247 of 271 paced records had one) are made on the same 10 s,
  so a mixed record's size is its large beats; the run cannot show the size
  helping paced patients, and did not.
- **Pulses** (reported): counted in 28 of 32 settings now, 21 with the size
  (patient QRS 1 mV).

What it means: the paced-patient limit stays (model card); the standstill and
pacing-pulse limits are written in `docs/rules_engine.md`. The size cut false
alerts by half or more; why it lost alerts on Icentia11k is not known yet.

## Run 2 (planned 30 November 2026): the size from 0.5 mV, fresh patients, behind the gate

Fixed before running. Script: `experiments/rate_gate_eval.py`.

**Why.**
- Run 1 ran the rate engine without the quality gate, so its false alerts
  (Icentia11k 110.6 per 24 h) are an upper bound. In the app a rate finding
  needs a window the gate accepts, and so does an absence finding when the
  lead status is unknown. The figure as deployed is not known.
- In run 1 the size cut false alerts (NSRDB by 84%, Icentia11k by 45%) but
  lost 9 of the 13 alerts caught on Icentia11k, all in 2 patients whose
  patch-on QRS was under 0.5 mV (p00093 about 0.37 mV, p00205 0.12 to 0.42
  mV). Under 0.5 mV the patient's own QRS is outside the range EC13 asks a
  rate meter to count (0.5 to 5 mV), and Philips recommends over 0.5 mV for
  arrhythmia monitoring. There the template's size is not a reference to
  trust, and the small-signal notice asks the patient to move the patch
  instead (`docs/small_qrs.md`).

**The change tested ("size05").** The size from patch-on goes to the rate
engine only when it is 0.5 mV or more (`config.QRS_MUST_COUNT_MV`). Under it
the detector runs as now. Nothing else changes.

**A second hypothesis, formed after seeing run 1.** So it is judged on
patients run 1 did not use: 60 Icentia11k train or val patients (their first
record, as at patch-on), drawn with seed 1, run 1's 20 left out (by its own
draw and by its results file). NSRDB is used again; all its records are 1 mV
or more, so there size05 is run 1's "size". The test split is not read.

**Measured, no bar:** the rate engine as deployed ("now") behind the gate, on
NSRDB and the fresh patients: rate within EC13, alerts caught, false alerts
per 24 h; and the false alerts per hour by patch-on QRS size (under 0.5, 0.5
to 1, 1 mV or more), with and without the gate. These replace the upper
bounds in `docs/small_qrs.md` and in the limitations.

**Bar S5, "size05" against "now":**
- With the gate and without it, on NSRDB and on the fresh Icentia11k
  patients, each (bar S's no-harm lines, unchanged):
  - heart rate within EC13 not lower by more than 0.5 percentage points;
  - no reference alert lost (alerts caught, all families, not fewer);
  - false alerts per 24 h not higher by more than 0.1.
- Synthetic, as bar S: a whole window of standstill P waves (0.20 to 0.30
  mV) reads asystole for a patient QRS of 1 mV; no pacing-pulse setting
  counted that "now" does not count.
- Gain: on the fresh Icentia11k patients behind the gate, fewer false alerts
  per 24 h than "now". Without a gain there is nothing to add it for.
- Pass: adopted. The app passes the patch-on size from 0.5 mV (Furat, Dart
  port), and `docs/rules_engine.md` says so. Fail: not adopted, written down
  here.
- Reported, not judged: run 1's "size" on the fresh patients.

```
python tests/test_rate_gate_eval.py
caffeinate -i python experiments/rate_gate_eval.py
```

Results: `checkpoints/rate_gate/rate_gate_eval.json`.

## References

- Philips IntelliVue, ST/AR arrhythmia warnings (P waves counted in heart
  block or pacemaker failure; automatic relearning when monitoring is switched
  on): manualslib.com/manual/1310620/Philips-Intellivue-Trx.html?page=32,
  manualsonline.com/manuals/mfg/philips/mp4050.html?p=132
- GE ApexPro, pacemaker warnings (low-amplitude QRS and false asystole; rate
  meters counting pacemaker pulses during arrest):
  manualslib.com/manual/2186928/Ge-Apexpro.html?page=122
- IEC 60601-2-27:2011, 201.12.1.101.13, pacemaker pulse rejection, as quoted
  in monitor manuals (amplitude 2 to 700 mV, width 0.1 to 2 ms):
  manualslib.com/manual/2985592/Edan-Elite-V5.html?page=264
- ANSI/AAMI EC13: QRS detection range 0.5 to 5 mV; no response to 0.15 mV or
  less (`config.QRS_MIN_AMP_MV`, `config.ABSENCE_MAX_PTP_MV`).
