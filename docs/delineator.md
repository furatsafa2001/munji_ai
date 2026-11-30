# Delineator: P, QRS and T boundaries on one lead

Status: trained on LUDB; Gate A passed, Gate B failed on width alone, Gate C
failed (23 Nov 2026); Gate C2 built, not yet run. Pass criteria below were
written before each gate's first run.

## Why

Wide-complex tachycardia (WCT) is alerted on QRS width in patch monitoring
(ARIC Zio: wide QRS tachycardia over 120 bpm held 30 s). The rate engine's
width failed against cardiologists (QTDB -50 +/- 35 ms, LUDB V5 -47 +/- 17.5 ms)
and NeuroKit2's wavelet delineators failed as well
(experiments/qrs_delineation.py). The beat model's WCT rule fired on 0 of 11
sustained VT episodes in VFDB. A delineator that measures width within IEC
60601-2-25 limits would give a width-based WCT rule that does not depend on
beat labels, a narrow-QRS condition for naming SVT, and P waves for AV block
later.

Published single-lead results that set the expectation:

- Jimenez-Perez et al., Front Cardiovasc Med 2024 (U-Net): QTDB, single lead,
  QRS onset 0.5 +/- 11.2 ms, end 3.7 +/- 13.1 ms.
- Alam and Stultz 2024 (lead I): QRS duration MAE 6.3 to 6.6 ms, SD 8.4 to
  9.6 ms on internal and external sets.
- Joung et al., PLoS ONE 2024: models strong on benchmarks may do poorly on
  arrhythmias that are underrepresented in them, such as tachycardias. Hence
  Gate B.

No ready model could be reused: DelineatorSwitchAndCompose (Jimenez-Perez) is
training code without weights under GPL-3.0, and no weights were found for the
others. This model is trained here.

## What was built

| File | Holds |
| --- | --- |
| munji_ai/data/delineation.py | LUDB reader, P/QRS/T masks (IGNORE outside the marked stretch), LUDB split, reading boundaries off a mask, scores |
| munji_ai/models/delineator.py | the beat segmenter's U-Net plus a full-resolution path (the stem's stride of 4 is 16 ms, over the 10 ms tolerance); sliding-window inference |
| munji_ai/train/train_delineator.py | training on LUDB train records, every lead; selection on validation QRS duration error; checkpoint written on every improvement |
| experiments/delineator_gate.py | Gate A, on experiments/qrs_delineation.py's readers and scoring, unchanged |
| experiments/delineator_gate_b.py | Gate B: width and change from the patient's baseline on VT and fast beats from above |
| tests/test_delineator_gate_b.py | Gate B on synthetic WFDB records; prints ALL CHECKS PASSED |
| experiments/delineator_gate_c.py | Gate C: the WCT rule (rate over 120 held 30 s, width change from the baseline) on CUDB/VFDB VT and daily-life records |
| tests/test_delineator_gate_c.py | Gate C on synthetic beats and records; prints ALL CHECKS PASSED |
| experiments/delineator_gate_c2.py | Gate C2: width at the rate engine's beats, beside every template rule and their union |
| tests/test_delineator_gate_c2.py | Gate C2 on synthetic records; prints ALL CHECKS PASSED |
| tests/test_delineation.py | synthetic WFDB records; prints ALL CHECKS PASSED |

Data and split: LUDB, 200 ten-second 12-lead records from 200 people, every
lead marked on its own by cardiologists. Split by record with its own key
(`ludb:<record>`) through splits.assign: about 70% train, 15% validation, 15%
test. The MUNJI splits and test set are not involved. QTDB is never trained
on.

## Pass criteria

### Gate A: width accuracy (experiments/delineator_gate.py)

- PRIMARY. LUDB V5, test-split records only: QRS duration error within IEC
  60601-2-25, mean within +/-10 ms and SD 10 ms.
- REPORTED, not gated. QTDB each lead on its own (the expert marked both leads
  together, so one lead reads shorter), with the better-lead figure; wide
  (>= 120 ms) separation on both sets; P and T detection on LUDB.

Result (best epoch 42): LUDB V5 test +4.0 +/- 9.1 ms, found 100%, PASS.
Wide separation on V5 0.96 (the engine 0.70); P F1 0.931 on V5. Not passed:
all leads together +5.8 +/- 13.4; QTDB each lead +5.9 +/- 19.6 (better lead:
onset +0.2 +/- 9.7, end +4.9 +/- 9.9). Caveats: 31 test records (281 V5
beats), the SD is near the limit, and beats the expert measured 20 ms or more
wider than usual were seen as much less widened (V5: 36 ms by the expert, 10
by the model, 8 beats; all leads 24 against 4, 136 beats). That is what
Gate B tests.

### Gate B: width on VT beats (experiments/delineator_gate_b.py)

Beats in runs of 3 or more with every RR under 0.6 s (over 100 bpm): VT runs
(V beats) against runs from above (N, A, a, J, S, j, e, n). Two measures on
the same beats: width against 120 ms, and change from the patient's own
baseline (the median width of the record's first 30 resting usual beats, as
at patch-on). Bundle branch block runs (L, R, B) are reported apart: a fast
rhythm with BBB is a WCT, which the alert names "possible VT", and the
baseline is what can tell it apart.

Data: INCART lead V5 (PRIMARY; 75 records, 32 patients, not in MUNJI's
splits). SVDB train and validation patients (REPORTED; channel 0, not a chest
lead). MITDB is not used: it is MUNJI's benchmark, forced whole into the test
split.

- PRIMARY. INCART V5: at least 0.95 of VT-run beats and of from-above beats
  have a QRS read, and at 120 ms at least 0.90 of VT-run beats read wide and
  at least 0.90 of from-above beats read narrow.
- REPORTED. 95% intervals by resampling records; run level; width against
  change as AUC on the same beats (the better one goes to Gate C; best cuts
  are picked on this data, so they are directions, not results); BBB runs;
  every V beat; VT runs per record; SVDB.

INCART has no expert widths, so this measures separation, not accuracy.

Result: PRIMARY FAIL. INCART V5, 75 records from 32 patients: QRS found for
0.98 of VT-run beats (982 beats, 145 runs, 9 patients) and 1.00 of from-above
beats (25,648 beats). At 120 ms, from-above beats read narrow 0.99 (0.98 to
0.99), but VT-run beats read wide only 0.73 (0.56 to 0.85); median VT width
132 ms. One patient (14, three records) holds 363 of the 982 VT beats, read
at 116 ms. Change from the baseline separated better on the same beats: AUC
0.937 against 0.912 for width, and at run level 0.988 against 0.964 (best
cut +16 ms, balanced accuracy 0.98, picked on these runs). Patient 14's VT
reads +40 ms from its 76 ms baseline. No fast BBB run was found, so the
baseline's benefit for BBB is untested. SVDB (channel 0, reported): VT wide
0.84, from above narrow 0.86; run-level AUC change 0.942, width 0.924.

### Gate C: the WCT rule (experiments/delineator_gate_c.py)

The rule, fixed after Gate B and before this run: the delineator's own QRS
complexes as beats; a baseline as at patch-on (median width of the record's
first 30 resting beats, RR 0.6 to 1.5 s, outside ventricular, paced, noisy or
unknown rhythm labels); every 2.5 s (5 s on the long negative sets), over the
last 30 s of beats: rate over 120 bpm (ARIC; the rate engine's trimmed mean)
and median width minus the baseline +16 ms or more (Gate B's run-level cut).
Scored as the template rule (template_wct.score), on the same records, test
patients skipped.

- PRIMARY. More sustained VT episodes alerted than the best template rule
  (8 of 11) in CUDB and VFDB, at no more than 0.29 false alerts per 24 h on
  NSRDB (the wearable-defibrillator goal used for ShockableNet).
- REPORTED. False alerts on LTAFDB, SVDB, CUDB and VFDB; VT under 30 s; the
  same rule over 100 bpm (the client's VT is over 100) and ARIC as written
  (median width 120 ms or more) beside it, not gated; per episode and per
  false alert detail.

Result: PRIMARY FAIL. 6 of 11 sustained VT episodes (FAIL), 0.06 false alerts
per 24 h on NSRDB (PASS), 0.00 on SVDB; 137 records, test patients skipped;
10 records (9 CUDB) without a baseline. On these Holter leads the delineator
found about twice the beats inside VT (VFDB 422: 246 against 105 bpm on the
signal) and read them narrower than the patient's baseline (change -2 to -74
ms in 10 of 11 episodes): it splits the wide VT complex. Several VFDB "VT"
episodes run at 76 to 105 bpm on the signal, under the ARIC 120. Reported:
the same rule over 100 bpm 6 of 11, with more false alerts (SVDB 7.8 per 24
h); ARIC as written (width 120 ms) 9 of 11 but 87 false alerts per 24 h on
CUDB and 34 on VFDB, where the baseline widths read 116 to 184 ms.

### Gate C2: width at the rate engine's beats (experiments/delineator_gate_c2.py)

Fixed before the run: the beats are the template rule's own (the rate
engine's detector on every 40 s window afresh); the delineator only measures
the QRS that holds each beat; the baseline is the median width of the
template's own patch-on stretch. Every window, over its last 30 s of beats:
rate over 120 bpm (trimmed mean) and median width minus the baseline +16 ms
or more, with at least half the beats measured.

- PRIMARY. More sustained VT episodes alerted than the best template rule
  measured in the same run, at no more than 0.29 false alerts per 24 h on
  NSRDB.
- REPORTED. The width rule over 100 bpm; every template configuration
  (gate off) and each OR the width rule. The best of those is picked on the
  same 11 episodes, so it is a direction, not a result.

## How to run (macOS or Colab)

```
python experiments/qrs_delineation.py --download --sets ludb qtdb   # once
python tests/test_delineation.py
python -m munji_ai.train.train_delineator --ludb data/ludb
python experiments/delineator_gate.py --checkpoint checkpoints/delineator.pt --baselines
```

`--baselines` adds NeuroKit2 to the same table (pip install neurokit2).

Gate B:

```
python tests/test_delineator_gate_b.py
python experiments/delineator_gate_b.py --download                  # INCART once, about 800 MB
python experiments/delineator_gate_b.py --checkpoint checkpoints/delineator.pt
```

Gate C (CUDB, VFDB, NSRDB, SVDB and LTAFDB under data/raw; LTAFDB is the long one):

```
python tests/test_delineator_gate_c.py
python experiments/delineator_gate_c.py --checkpoint checkpoints/delineator.pt --device mps
```

Gate C2 (CUDB, VFDB, NSRDB and SVDB under data/raw):

```
python tests/test_delineator_gate_c2.py
python experiments/delineator_gate_c2.py --checkpoint checkpoints/delineator.pt --device mps
```

On Apple silicon `--device mps` is about 30 times faster than the CPU with
64-window batches (0.7 s against 22.7 s per 30 min of signal, measured).

## Licences

LUDB, QTDB and INCART: Open Data Commons Attribution License v1.0 (PhysioNet).
DelineatorSwitchAndCompose is GPL-3.0 and is cited, not used.

## Not done here

- No Gate C2 result yet.
- No TFLite export: only after Gates A to C pass.
- Not connected to the rate engine or the decision layer.
