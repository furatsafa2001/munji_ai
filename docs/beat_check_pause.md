# The beat check before a pause: off (`config.BEAT_CHECK_PAUSE`)

Status (15 December 2026): **the team switched the beat model check off for
pauses.** A pause (no beat for more than 3 s) is sent when its window comes, as
with the check off. Bradycardia and tachycardia keep the check. Asystole was
never held and is unchanged. The rule stays in the code behind the switch.

## What changes in the app

| | Before (3 to 15 Dec) | Now |
|---|---|---|
| Pause | waited 10 to 17.5 s for the beat model's beats, held if they gave no pause or asystole | decided when its window comes, never held |
| Asystole | sent when its window came, never held | the same |
| Bradycardia, tachycardia | checked | the same |
| A pause right before an asystole | the asystole went first; the pause was not sent after it | the pause is sent, then the episode escalates to asystole |

So a pause alert now reaches the phone 10 to 17.5 s sooner. In the Dart port,
the absence family does not wait for the beat check
(`DecisionLayer._checked_families`); `tests/test_beat_check.py`
(`pause_off_tests`) is the behaviour to match.

## Why

The beat model can count something that is not a beat inside a real pause,
and the check then held the pause.

- `experiments/beat_check_v3_eval.py` (15 Dec, beat model v3, 300 new
  Icentia11k patients): with the check, 7 of 558 clean built pauses got no
  alert; 11 of 43 on EDB were weaker.
- `experiments/beat_check_v3_why.py`: what the beat model counted in the 18
  clean built pauses it held: in 11, what was left of the beats taken out to
  build them (the test itself); in 3, P waves the "block" build leaves, as in a
  heart block; in 4, noise or spikes in the recording itself. The split is read
  by eye from the pictures.
- Two ways that lose no pause were measured or worked out
  (`experiments/beat_check_alike_eval.py`, 25,984 s):
  - the guard: the check holds a pause only when the beats in the gap are alike
    the patient's own beat (the app's gap search). It weakened none of the
    clean built pauses, by the new measure (519) or the old (558); the check
    alone weakened 2 and 7. It passed bars A, B, C, D and I.
  - not checking pauses at all: the check-off run's pause and asystole alerts
    with the check's bradycardia and the rest (ours, worked out from the same
    run's printed rates; below).

## The cost: false alerts per 24 h

| Source | No check | The check | The guard | Pauses not checked (now) |
|---|---|---|---|---|
| Icentia11k, 300 new patients (341 h) | 105.13 | 66.33 | 76.54 | 79.85 |
| EDB | 4.95 | 3.25 | 4.80 | 4.79 |
| Fantasia | 0.38 | 0.00 | 0.00 | 0.00 |
| LTSTDB, the lead nearest CM5 (915 h) | 20.63 | 2.07 | 5.43 | 6.47 |

The last column is ours, worked out from the run's printed rates, not run on
its own: no check's pause and asystole alerts, plus the check's bradycardia and
other alerts. The bradycardia rates were the same with the check and with the
guard (Icentia11k 26.90, LTSTDB 0.29), so in these runs the pause and
bradycardia families did not change each other (a reading). The guard gives
back 10.21 of the 13.52 pause alerts a day the check saved on Icentia11k
(75.5%), 3.36 of 4.40 on LTSTDB and all on EDB.

## Why not the guard

Both lose no pause. The guard sends 3.31 false alerts a day fewer on
Icentia11k (1.04 on LTSTDB, none on EDB), but it needs the gap search and the
patient's local beat in the app, more to port and to check, as with
`GAP_SEARCH`. A pause alert is a warning: it goes to the patient, and the
caregiver sees it in the app, with no push or SMS (`docs/alerts.md`; that was
the route on 15 December 2026, and since 16 December the patient is asked first,
the caregiver told either way). The simpler rule was taken. The guard stays measured in
`experiments/beat_check_alike_eval.py`, for the patch's own recordings.

## Limits (not measured)

- **Bradycardia in a heart block.** If the beat model counts P waves as beats,
  the bradycardia check can hold a real bradycardia (seen only with a stand-in
  beat model while building the guard). Neither this change nor the guard
  covers it; a heart-block test is left for later.
- Tachycardia: a P wave counted as a beat adds a beat, so it cannot hide a real
  tachycardia; at worst a false one is sent.
- The evaluations' own copy of the rule (`experiments/beat_check_eval.checked`,
  used through `carry_recheck_eval.py` by the later evaluations) still holds
  pauses: they measure the rule as it was measured. An evaluation of the app
  as it is now drops pauses from it.

## Checked

- `tests/test_beat_check.py`: the old pause tests run with the switch on; the
  new ones (`pause_off_tests`) with the app's setting, among them 60 mixed
  streams in which every pause and asystole alert is the check-off one and
  every bradycardia and tachycardia alert the check's.
- `experiments/pause_check_off_eval.py`: the whole app path on the golden
  file's 17 cases, three ways, expected answers written before the run.
  Result (15 December 2026, 61 s): E1 to E5 as expected, 17 of 17 cases
  each. The one change: synthetic/asystole sends a pause at 125.0 s, then
  its asystole at 127.5 s.
- `export/app_golden.py`: the golden file made again (15 December 2026, 55 s):
  E1 to E5 as expected; every answer as before but synthetic/asystole's.

## Files

- `munji_ai/config.py` (`BEAT_CHECK_PAUSE`), `munji_ai/decision/decision_layer.py`
  (`DecisionConfig.beat_check_pause`), `munji_ai/rules/beat_check.py`
  (`check_findings(..., pause=)`).
