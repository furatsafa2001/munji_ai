# Small signal at patch-on

Status (30 November 2026): built (`decision_layer.on_patch_template`,
`config.SMALL_QRS_MV`), tested (`tests/test_decision_layer.py`, "Small signal
at patch-on"). The app's part (screens and notices) is Furat's.

## Why

The run of 30 November (`docs/patient_qrs_size.md`) gave, for each recording,
the patient's QRS size on the patch-on template and the false rate alerts of
the rate engine as it is (no quality gate, so an upper bound):

| Patient QRS on the patch-on template | Patients | Hours | False rate alerts | Per hour |
|---|---|---|---|---|
| Icentia11k, under 0.5 mV | 5 | 5.9 | 84 | 14.2 |
| Icentia11k, 0.5 to 1 mV | 10 | 11.4 | 17 | 1.5 |
| Icentia11k, 1 mV or more | 5 | 6.0 | 4 | 0.7 |
| NSRDB (all 1 mV or more) | 18 | 383 | 39 (38 in record 16272, an hour of motion artifact) | 0.1 |

A quarter of the Icentia11k patients (5 of 20) had a QRS under 0.5 mV, and
they raised 80% of the false alerts (84 of 105). In two of them the beats were
0.12 to 0.42 mV, close to the 0.15 mV floor under which no beat may be
counted (EC13). There, a beat, a P wave and noise are hard to tell apart by
any rule. One small patient (p00059, 0.20 mV) had none: small does not always
mean false alerts, but it is where they come from.

What monitors do: Philips advises choosing a lead with a stable QRS of
adequate amplitude, recommended greater than 0.5 mV, for arrhythmia
monitoring; EC13 asks a rate meter to count QRS complexes of 0.5 to 5 mV. A
monitor can switch leads; the patch has one, so the remedy is to move the
patch.

## The rule

The app makes the patient's template at patch-on (first qualifying 10 s within
30 min; `template_pairs.templates_from_signal`). Its QRS size, peak to valley
over +/- 60 ms around R (`template_pairs.patient_qrs_mv`), goes to the
decision layer: `on_patch_template(t, qrs_mv)`.

- **Under 0.5 mV, the first time:** a "small_signal" notice for the patient:
  move the patch to its place and press it on firmly.
- **The patient moves it:** the app treats this as a new patch-on: it makes
  every template again (the comparator's, the wide-baseline model's, the
  notch sign's), since a moved patch changes the beat's shape, and sends the
  new size.
- **Still under 0.5 mV:** one "small_signal_persistent" notice for the
  caregiver: heart-rate alerts are less reliable for this patient.
- **0.5 mV or more:** nothing; the count starts again, so a later small
  template (an electrode drying out) starts with the patient again.
- The doctor's report holds the size (`patch_qrs_mv`, `small_signal`).
- **No alert is ever turned off by it**: a small signal makes alerts less
  reliable in both directions, and a real asystole must still go out.

Ours: one move before the caregiver is told (`config.SMALL_QRS_TRIES = 2`).
From the sources: the 0.5 mV line.

## What it does not do

- It does not change how beats are counted. The false alerts of a patient
  whose QRS stays small stay as they are; the notice makes them known.
- The numbers come from Icentia11k's modified lead I. CM5 usually shows a
  larger QRS, so fewer MUNJI patients should be under 0.5 mV; how many is not
  known until the patch is worn.
- It is not tremor, pacing pulses or a long ventricular standstill
  (`docs/rules_engine.md`, known limits).

## References

- Philips, arrhythmia monitoring algorithm application note (lead choice,
  recommended QRS amplitude over 0.5 mV): cdn.shopify.com/s/files/1/0834/9256/9409/files/arrhythmia-monitoring-algorithm.pdf;
  Philips IntelliVue (0.15 mV minimum detection level per EC13):
  kitchen.manualsonline.com/manuals/mfg/philips/mp2030.html?p=128
- ANSI/AAMI EC13: QRS detection range 0.5 to 5 mV; no response to 0.15 mV or
  less.
