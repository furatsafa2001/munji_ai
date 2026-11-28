# The template comparator: slow VT and WCT

Status (28 November 2026): step 1, the training data, built. The pass bars
below are fixed now, before any model is trained or tested.

## What the client asked

MUNJI AI Abnormalities (CM5):
- **VT**: an immediate emergency alert; a wide-complex rhythm over 100 bpm.
- **WCT**: a fast rhythm with wide QRS, "possible VT".

## Thresholds: the medical standards

- **Over 100 bpm**: the VT definition (2017 AHA/ACC/HRS), and the client's.
- **30 s**: sustained VT, by the same guideline.
- **100 to 120 is alerted too**: any ventricular rhythm over 100 is VT by
  definition, and a wide tachycardia is treated as VT until proven otherwise.

The share of beats (80%, `config.VT_SUSTAINED_PVC_FRACTION`) and the model's
cut-off are measurement settings, set by testing, not clinical thresholds.

## Why a comparator

- The beat model judges a beat by its neighbours. In sustained VT no normal
  beat is near, so it calls VT beats normal: 0 of 11 sustained VT alerted,
  2% of their beats called PVC (beat v3 evaluation, 25 November).
- The correlation template (`rules/beat_match`) finds 46 to 58% of slow VT
  runs on VTaC (handover, 23 November).
- ICDs and the wearable defibrillator judge each beat against the patient's
  own sinus beat (morphology discrimination; LifeVest's baseline template).

The comparator learns that judgement: given the patient's template and one
beat, is the beat ventricular? It sees no neighbours.

## Steps

1. **Data** (`munji_ai/data/template_pairs.py`, done): Icentia11k, train and
   val patients; the template as the app makes it at patch-on; ventricular,
   normal (half at 100 bpm or more) and supraventricular beats from later in
   the wear, found by the app's detector. The current rule's verdict on every
   beat is kept as the baseline.
2. **Model**: a small network on (template, beat), trained on train patients,
   chosen on val patients.
3. **Rule**: over 100 bpm and 80% or more of beats ventricular for 30 s ->
   emergency alert "possible VT", ECG strip kept. Then tested for false
   alerts; those bars are set at that step, before its tests.
4. **Port** into the app code, as the SVT tracker was.

## Pass bars for the model (fixed before testing)

All on patients the model never trained on. The test split stays untouched
until the end-to-end test.

**A. Icentia11k val patients, beat by beat**
- Normal beats called ventricular: **1% or less**; normal beats at 100 bpm or
  more: **2% or less**. Why: the alert needs 80% of beats for 30 s; a few
  percent leaves sinus tachycardia far from it.
- Supraventricular beats called ventricular: **5% or less** (some are
  aberrant, wide by nature).
- PVCs called ventricular: **higher than the current rule**
  (`beat_match.unlike`) at the same rate on normal beats.

**B. Real VT, from sources it never saw** (VTaC true alarms, SDDB runs, VFDB
and CUDB VT; the template from the same recording's ordinary rhythm, as in
`experiments/template_vtac.py`)
- Runs of 10 beats or more at 100 to 150 bpm: the median share of beats
  called ventricular **80% or more**, and **3 runs in 4** reaching 80%. Why:
  that is what the alert rule needs.
- Better than the current rule on the same runs.

If A or B fails, the model is not used, and the result is written down.

## Known limits

- Few real sustained slow VT episodes exist in public data (VFDB 611, part of
  607; none in the 9 SDDB tapes read on 28 November).
- AIVR (40 to 120 bpm, usually benign) overlaps slow VT at 100 to 120.
- Scar VT may not look like the patient's PVCs.
- A patient whose own beat is already wide (BBB, paced): an SVT keeps that
  shape. Planned fix, separate: a "wide baseline" flag in the patient profile
  (from the 12-lead ECG, or a BBB model later) that turns the SVT alert into
  "WCT, possible VT".
