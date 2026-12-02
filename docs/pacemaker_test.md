# Paced patients: real paced ECG through MUNJI

Status (1 December 2026): run 1 done. **P1 failed on PTB-XL** (the heart
rate on paced records); P2 passed where it could be judged. Results and the
next step: "Run 1" below. Planned: the same questions on four long paced
records (MITDB), "Long paced records" at the end.

## Why

Paced patients are a documented limit: none in any training set, and over 1
in 50 people aged 75 and over have a pacemaker (Open Heart 2014). What can go
wrong, from how monitors and pacemakers are known to interact:
- **Rate:** a pacing spike counted as a beat doubles the rate; a wide paced
  QRS missed halves it, or reads as a pause. ANSI/AAMI EC13 asks a heart-rate
  meter to reject pacing pulses and to be within 10% or 5 bpm.
- **False emergency alerts:** ShockableNet never saw a paced rhythm; the
  template comparator sees a paced beat as "unlike" the patient's own beat
  in a patient paced only part of the time.
- **Width:** a paced patient's own beat is wide; the wide-baseline model
  should say so at patch-on.

## The data (experiments/pacemaker_survey.py, 30 November)

Only outside the test split. On this branch every MITDB record is marked
test; on main, the DS1/DS2 division of MITDB (de Chazal et al. 2004, as
ANSI/AAMI EC57 recommends) puts the 4 paced records (102, 104, 107, 217) in
neither half: they are no model's development or test data. Run 1 did not
open them; the long-record check below does (decided 1 December). DS2 stays
closed until the end-to-end test.
- **SDDB 32**: a 24.3 h Holter tape (atr, audited), paced in 205 minutes
  (80% or more of the beats paced, 3.4 h) and mixed in 3; the rest of the tape
  is the same patient unpaced: the control. Its VFDB excerpt (990 to 1026
  min, which ShockableNet trained on) and everything after it (the VF at
  16.8 h) are left out.
- **VFDB 602** (training record): 24.5 min marked "(PM" (pacemaker rhythm).
  ShockableNet: the fold model of `checkpoints/shock_cv_aha` that held 602 out.
- **PTB-XL**: 271 paced records of 10 s (V5) in folds 1 to 9 (fold 10, the
  authors' test fold, is not read), against 271 unpaced records from the same
  folds (seeded draw). The wide-baseline model trained on folds 1 to 8: its
  width calls are judged on fold 9 only (29 paced records).

This is little: one Holter patient, 24 minutes, and 10 s records. The test can
find a failure; it cannot show that paced patients are safe.

## Pass bars (fixed 30 November, before running)

**Bar P1, heart rate.** A window is right when the engine's rate is within
10% or 5 bpm of the rate from the annotated beats (EC13), paced beats
included.
- SDDB 32: per minute, the share of right windows; the paced minutes' mean
  must be at least the unpaced minutes' mean less two standard errors of the
  paced mean (about 95%).
- PTB-XL: per record, the engine's rate over the 10 s against GE 12SL's
  (PTB-XL+, `RR_Mean_Global`); the paced records' share right at least the
  unpaced share less two standard errors.

**Bar P2, no false emergency alert in paced rhythm.**
- SDDB 32 paced minutes, and VFDB 602's "(PM" stretches: no VF/VT alert
  (ShockableNet) and no "WCT, possible VT" (template comparator) that is not
  within 60 s of an annotated ventricular event (3 or more ventricular beats
  over 100 bpm, VF, VT, flutter).
- SDDB 32 paced minutes: no critical rate alert (asystole, pause, rate at or
  under 30) that the same rules on the annotated beats do not raise within
  30 s.

**Reported, not judged:** rate warnings; beats counted twice (10 s records
with 1.5 times or more the expected beats); whether a template is made at
patch-on; whether the patient's beat is called wide; ShockableNet's positive
windows.

**What follows.** If P1 or P2 fails, the failure is named, in the model card
and here, and a fix is looked for. If both pass, no failure was found in the
little paced data there is: the model card says so, and the limit stays
until paced patients are tested clinically.

## How to run

```
python tests/test_pacemaker_test.py
caffeinate -i python experiments/pacemaker_test.py --plot 8
```

Results: `checkpoints/pacemaker/pacemaker_test.json` (and
`pacemaker_alerts.png`, a picture of each emergency alert in paced rhythm).

## Run 1 (30 November)

```
SDDB 32: 0.0 h paced, 0.0 h mixed, 16.5 h unpaced (kept 16.5 h)
VFDB 602 (fold 4): 24.5 min of (PM; template made
  P2 emergency alerts in (PM rhythm, no ventricular event within 60 s: 0
PTB-XL V5, 10 s: 271 paced, 271 unpaced records (no errors)
  P1 rate within EC13 of 12SL's: paced 85.2% (n 271, SE 2.2%), unpaced 97.4%  ->  FAIL
  reported, paced: counted twice 4 of 271; template made 90%; called wide on fold 9 92% (n 26);
                   ShockableNet positive windows 0.0%, records with one 0
  reported, unpaced: counted twice 0 of 271; template made 100%; called wide on fold 9 13% (n 31);
                   ShockableNet positive windows 0.2%, records with one 1
```

- **P1 fails on PTB-XL:** the engine's rate is right on 85% of paced records
  against 97% of unpaced ones (the bar needed 93% or more). The failure is
  named here; it goes in the model card once its cause is known (below).
- **P2 passes on VFDB 602:** no false emergency alert in 24.5 min of paced
  rhythm. On PTB-XL, ShockableNet raised no positive window on any paced
  record.
- **Width works as expected:** paced beats are wide, and the wide-baseline
  model called 92% of fold 9's paced records wide (13% of unpaced).
- **SDDB 32 tested nothing about pacing.** All its paced minutes come after
  the cardiac arrest (VF at 16:45:18; PhysioNet's clinical table: "sinus with
  intermittent demand ventricular pacing; CPR at time of cardiac arrest"),
  and the bar leaves the arrest and everything after it out, as it should: a
  rhythm after an arrest and CPR is not a paced patient's everyday rhythm.
  The survey counted those minutes and this page then listed them as data
  without checking where they were. That was a mistake; the bar is not
  changed after the run.

## Why the rate fails (sorting set before looking)

`experiments/pacemaker_why.py` reads the run's results and measures each
PTB-XL record again. Every record P1 called wrong is sorted, in this order:
no rate; extra beats (2 or more over 12SL's QRS count); missed beats (2 or
more under, with how many lost beats under EC13's 0.15 mV floor); averaging
(count right, and the engine's beats give the right rate averaged as 12SL
does, mean RR, not median); other. Beside that: whether GE 12SL and Glasgow
Uni-G disagree on the record's rate (then the reference itself is unsure),
and atrial fibrillation or flutter (PTB-XL's AFIB, AFLT). The verdict does
not change; these only name the cause. A picture shows the 8 paced records
furthest off, with the beats the engine found and the raw 500 Hz V5 (pacing
spikes). It also shows what SDDB 32's paced stretch after the arrest is.

```
python tests/test_pacemaker_why.py
python experiments/pacemaker_why.py
```

A fix comes after the cause is known, from published methods (EC13 asks a
rate meter to reject pacing pulses), and is tested on data it was not built
on.

## The cause, and the fix (30 November)

`pacemaker_why.py` on the paced records the test called wrong:
```
paced: rate wrong 40 of 271
  why: no rate 2, extra beats 6, missed beats 28, averaging 3, other 1  (under 0.15 mV: 0)
  reference unsure (12SL and Uni-G differ): 18 of the wrong, 44 of all
  AF or flutter: 4 of 271
unpaced: rate wrong 7 of 271, all averaging (median against 12SL's mean, uneven rhythms)
both references agree: paced right 90.3% (n 227), unpaced 97.4%: still a failure
by reference agreement (wrong paced records): missed beats 16 agree / 12 differ;
  extra beats 1 / 5; averaging 3 / 0; other 1 / 0; no rate 1 / 1
```
- **Missed beats** (16 of the 22 wrong records where both references agree):
  the detector's size memory learned a large beat first and then refused
  every paced beat under half its size (picture: `pacemaker_why_ptbxl.png`).
  None of it was the EC13 floor; AF explains none of it.
- **Extra beats:** one record counted its tall T waves; the T-wave check
  turned out to be off (`docs/patient_qrs_size.md`).
- **ecg 17601:** MUNJI is right (60 bpm); both references counted the atrial
  and the ventricular pacing spikes.
- **SDDB 32 after the arrest:** paced at 76-83 bpm from 17.4 h to 20.9 h; the
  engine read the three strips exactly as the annotated beats (not judged: the
  bar leaves the arrest and after out).

The fix (approved 30 November): the T-wave check back on, and the patient's
QRS size from the patch-on template given to the rate engine. Plan, bars and
the four-version run: `docs/patient_qrs_size.md`. **Both failed their bars**
(run 1, 30 November): the paced rate did not improve (85%), the limit stays,
and the model cards now name it.

## Long paced records (MITDB), planned 1 December

PTB-XL's paced records are 10 s long, and the detector's size memory is
learned anew in every 40 s window from its first beats; the app runs it on a
continuous recording. Whether the 85% holds there is not known.

**Data.** MITDB 102, 104, 107 and 217: 30 min each, 360 Hz, the
cardiologists' beat labels ('/' paced, 'f' fusion of paced and normal). Read
on channel 0 (V5 in 102 and 104, MLII in 107 and 217) through the model
path at 250 Hz. In neither half of the DS1/DS2 division (see "The data"); the
script refuses any other MITDB record.

**Measured, no bar: nothing here is adopted.**
- **Rate:** the rate engine against the same rules on the labelled beats,
  window by window: within EC13, as the mean per minute that is paced, mixed
  or unpaced (as P1 on SDDB); false rate alerts, without and with the quality
  gate. Versions now, size and size05 (`docs/patient_qrs_size.md`).
- **Beats:** the detector on consecutive 40 s windows, each learning on its
  own as in the app: labelled beats found within 150 ms (EC57), by label;
  detections with no label; each label's QRS size.
- **Emergency alerts (as P2):** the app's path (gate, ShockableNet as
  deployed, the template comparator from the patch-on template): VF/VT or
  WCT alerts with no ventricular event within 60 s.
- **Width:** the wide-baseline model on the patch-on template.

**What it decides:** the paced limit's wording (the share on long records
beside PTB-XL's 85%), whether paced beats are missed on long records, and P2
on two more hours of real paced ECG. A fix, if one is needed, is judged
later on other data.

```
python tests/test_paced_long_eval.py
python -m munji_ai.data.download mitdb        # only if data/raw/mitdb is not there
caffeinate -i python experiments/paced_long_eval.py
```

Results: `checkpoints/pacemaker/paced_long_eval.json`.

