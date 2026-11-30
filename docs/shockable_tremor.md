# ShockableNet trained with real tremor

Status (30 November 2026): run 1 failed V2 and is not used; run 2 (tremor
on non-shockable windows only) next. Bars unchanged.

## Why

The tremor stress test (`docs/tremor_stress.md`) found ShockableNet calling
Parkinsonian-type tremor at 4 to 9 Hz VF/VT while the patient's own QRS
complexes were plainly there: 15 false emergencies per 24 h of tremor at
6 dB. A check on the patient's own beats in the decision layer failed its
safety bar (`docs/own_beat_check.md`): the template comparator, never trained
on VF, called VF waves the patient's own beats. ShockableNet itself has to
learn that a regular heartbeat under tremor waves is not VF.

The model already trains with real recorded artifact (NSTDB electrode motion
and muscle noise, `--augment`), because artifact is the main cause of false
alarms in wearable defibrillators. Tremor was missing from it.

## What changes

Only the training data: with `--tremor`, a quarter of the training windows
get real tremor added (training knobs, judged by the bars below):
- from the tremordb training subjects only (2, 4, 6, 7); subjects 8 and 5
  are held out for the test, chosen by hash before any training;
- as electrode motion or as muscle bursts once per tremor cycle, at 4-6,
  6-9 and 8-12 Hz;
- at -6 to 24 dB, the stress test's range;
- on non-shockable windows only (from run 2; run 1 put it on both classes).

Architecture, loss, epochs, selection rule and every other flag stay as they
were for the model in the app (`checkpoints/shockable_final_aha`, epoch 14:
`--augment`, extra negatives `data/cache/shockable_extra_neg_v3.npz`).

Starting point (tremor run 4, `docs/tremor_stress.md`): the model in the app
fails bar E with 32.4 false emergencies per 24 h of tremor at 6 dB.

## Pass bars (fixed 29 November, before training)

All out of fold (5 folds by patient, train and val splits; the test split is
never read), at the threshold chosen by the rule that set 0.56: the middle of
the range of thresholds that meet both V1 and V2.

- **V1, safety:** every sustained VF/VT episode (30 s or more) on CUDB and
  VFDB caught, as the current model catches all 83.
- **V2, false alarms:** 0.29 or fewer per 24 h on the daily-life recordings
  (NSRDB, STDB, EDB, Fantasia), the wearable defibrillator goal (Poole et al.
  2022).
- **E, tremor:** the final model, on 20 Icentia11k val patients not used in
  the earlier tremor runs (`--skip 20`) and the held-out tremor subjects
  only: 0.29 or fewer emergency alerts caused by tremor per 24 h, at every
  level. The current model is run on the same setup beside it.

If V1 or V2 fails, the new model is not used, whatever E says.

## Run 1 (29 November): FAIL on V2, not used

Tremor on both classes, `checkpoints/shock_cv_tremor`. Out of fold, beside
the model in the app's own folds (`checkpoints/shock_cv_aha`), same tool
(`eval/false_alarm_rate.py`, gate off):

| | Model in the app, 0.56 | Run 1, 0.56 |
|---|---|---|
| Sustained VF/VT caught (V1) | 83 of 83 | 83 of 83 (0.50 to 0.56; 82 at 0.58) |
| False alarms per 24 h, NSRDB (V2) | 0.2 | 28.3 |
| EDB, STDB, Fantasia | 0 | 0 to 0.2 |

Run 1's NSRDB alarms come from three records (19140, 16420, 16786), late in
the 24 h tapes: a flat line after the leads come off, and long stretches of
heavy artifact with no clear QRS (`experiments/shock_alarm_look.py`). Both
models sit near the threshold there; run 1 sits above it. Why: run 1 put
tremor on VF windows too and called them VF, so it learned that strong waves
without a clear QRS are VF. That pairing does not happen: VF stops the
circulation, the person is unconscious within seconds, and tremor goes with
consciousness (Parkinsonian tremor stops in sleep). Run 2 puts tremor on
non-shockable windows only; nothing else changes, the bars stand.

## Run 2 (30 November): FAIL on V2, not used

Tremor on non-shockable windows only, `checkpoints/shock_cv_tremor2`:

| Threshold | Sustained caught (V1) | NSRDB per 24 h | EDB per 24 h | STDB, Fantasia |
|---|---|---|---|---|
| 0.50 | 83 of 83 | 10.4 | 1.4 | 9.7, 0 |
| 0.52 | 83 of 83 | 5.7 | 1.4 | 0, 0 |
| 0.54 | 83 of 83 | 3.1 | 1.1 | 0, 0 |
| 0.56 | 83 of 83 | 2.0 | 1.1 | 0, 0 |
| 0.58 | 82 of 83 | 1.2 | 1.2 | 0, 0 |
| 0.60 | 82 of 83 | 0.7 | 0.9 | 0, 0 |

No threshold meets V1 and V2 together; the model in the app gives 0.2 and 0
at 0.56. Half of the alarms at 0.50 come from NSRDB 19140 (lead-off and
artifact late in the tape). Better than run 1 (NSRDB 28.3), still ten times
the model in the app. Next, before any further training: does it remove the
tremor alarms at all (bar E on a fold model; Icentia11k is in no fold)?

## How to run

```
python tests/test_tremor_bank.py
python -m munji_ai.data.tremor_bank --build
python -m munji_ai.train.cross_validate --stage shockable --augment --tremor --save-models \
    --extra-negatives data/cache/shockable_extra_neg_v3.npz --out checkpoints/shock_cv_tremor2
python -m munji_ai.eval.false_alarm_rate --models checkpoints/shock_cv_tremor2 \
    --thresholds 0.50 0.52 0.54 0.56 0.58 0.60 --datasets cudb vfdb nsrdb stdb edb fantasia
python -m munji_ai.train.train_shockable --augment --tremor --epochs 25 --patience 25 \
    --extra-negatives data/cache/shockable_extra_neg_v3.npz --out checkpoints/shockable_tremor --threshold <chosen>
python experiments/tremor_stress.py --shock-ckpt checkpoints/shockable_tremor/shockable_net.pt --skip 20
python experiments/tremor_stress.py --skip 20                # the model in the app, same setup (run 4)
```
