# The held-out test split: how it is kept closed

Status (15 December 2026; the "possible" list closed and the final-test rule decided on 16 December): **one guard,
in the code every script reads data through** (`munji_ai/data/test_guard.py`, commit 9d4655b). The test records
scripts read before it existed are listed below and in `munji_ai/data/test_seen.json`; what the final test does with
them is the team's decision (the last section).

## What the test split is

- The patient-level split (`munji_ai/data/splits.py`, `SPLIT_SEED` 20260817): each patient's hash sends all of its
  records to train, val or test (`config.SPLIT_FRACTIONS` 0.70, 0.15, 0.15).
- MITDB by the de Chazal division: DS2 is test (202 sits with 201 in DS1).
- A dataset registered as a benchmark (role `"val"`: MITDB, AFDB, CinC 2011) is test whole, MITDB DS1 aside.
- Besides these, read by their own code: PTB-XL fold 10, and VTaC's own test patients.
- It is opened once, for the final end-to-end test.

`splits.split_of(dataset, record)` gives one record's split exactly as `splits.build` gives it, from the names alone
(no data needed).

## Why one guard

Until 15 December 2026 each script kept the test split out on its own. Three had a real guard
(`eval_rules_holter.py`, `plot_eval.py`, `experiments/brady_lost_why.py`). Others read it by default
(`eval_quality.py`, the VTaC scripts), read whole datasets with no split filter (INCART, STDB, QTDB), or had a guard
that let everything through when it failed (`except Exception: return set()`). The pipeline review of 15 December
listed them (items 22 to 31).

## Where the guard is

| Where | What it refuses while the test split is closed |
|---|---|
| `loader.load_record` | a test record's signal, before any file is opened |
| `splits.records_in` | the test split's record list |
| `windows.load_cache` | a test cache |
| `windows.build_stage` | builds no test cache (says so) |

The noise library (NSTDB, role `"noise"`) is not patient data and is not guarded.

**It fails closed:** a record whose split cannot be worked out (an unknown dataset, a name its pattern does not read)
is refused, not let through. `test_guard.keep_off_test(dataset, records)` leaves a dataset's test records out of a
list, for a script that reads a whole dataset.

## Opening it

- A script's own `--allow-test` (`eval_rules_holter.py`, `eval_quality.py`, `vt_detect_feasibility.py`,
  `vt_detector.py`, `vf_vt_feasibility.py`) or `--yes-touch-test` (`plot_eval.py`) calls `test_guard.allow(reason)`.
- For a script with no such option: `MUNJI_ALLOW_TEST` set to the reason in the environment.
- Either way the reason is printed once, and worker processes inherit it.

## Changed with it (15 December 2026)

- `eval_quality.py`: the default split is val; the test split needs `--allow-test`.
- `eval_rules_holter.py`: `--splits test` without `--allow-test` is refused (before, `--splits test` alone read it).
- `vt_detect_feasibility.py`, `train/vt_detector.py`, `vf_vt_feasibility.py --vtac`: VTaC's test patients are left
  out unless `--allow-test`. Before, the first two scored them by default.
- `experiments/fragment_check.py`, `experiments/fragment_external.py`: with no split manifest they stop, where they
  went on with nothing left out.
- The VTaC scripts, with the test split closed, say so and give no verdict on it (before: no `test AUC nan`).
- `diagnose_beat.py`, `gated_beat.py`: their usage lines no longer show `--split test`. That option, there and in
  `inspect_patient.py` and `inference/pipeline.py`, now stops at `load_cache` unless the split is opened.
- Seven tests made up records under real names that fall in the test split (VFDB 418, 421 and 425, EDB e0103,
  Fantasia f1o01). No real data was read, but the guard goes by name, so the made-up records now carry train-split
  names (VFDB 419 to 428 without 421 and 425, EDB e0105, Fantasia f1o02).
- `tests/test_beat_match.py` and `tests/test_fast_narrow_tracker.py`, which also read a few real records when they are
  on disk, read CUDB cu01, a test record. They now read cu02. cu01 goes in the list of what was read.

Not changed: scripts that read LUDB (`delineator_gate.py`, `qrs_delineation.py`) and the tremor subjects
(`tremor_stress.py`) through their own readers, by design on their test parts (`docs/tremor_stress.md`). They go in
the list of what was read. Nor `tests/test_rhythm_tokens.py` and `tests/test_beat_data.py`, which read the rhythm
labels and the INCART headers of every downloaded record, test ones included, to check the label map and the patient
table; they compute no score.

## Checked

`tests/test_test_guard.py`: `split_of` gives `build`'s split for 852 names (every MITDB record, INCART's 75 and
hashed names); a test record is refused by `load_record` before any file is opened, `records_in` and `load_cache`
refuse the test split, `keep_off_test` leaves the test records out in order; unknown names are refused; `allow`
opens it and sets the variable for workers; `eval_rules_holter --splits test` alone is refused; `eval_quality`'s
default is val. The tests of the three VTaC scripts run each once closed (the test patients left out, no verdict)
and once with `--allow-test`.

The whole test suite was run on this change (152 files, without data): all pass, `test_qrs_delineation.py` skipped
(NeuroKit2 not installed). `test_export_template_models.py` failed once in the parallel run and passed in five runs
after it; it reads no data.

## Read before the guard

Worked out from the split code (`splits.split_of`) and the repo alone, no data opened: which records each script that
reads data could reach, and which results in the repo (`docs/`, the `logs/*.txt` logs, docstrings) show it ran on them.
An inventory written by the team on 15 December, apart from this one, came to the same records; the command history
of the beat and quality tools' author added the one run below that left nothing in the repo.
`tests/test_test_seen.py` checks the list against the split code: every record listed is a test record, and where a
script read a whole dataset, every test record of it is listed. `test_guard.seen_before()` gives the records read.

### Read: a result in the repo, or the command history of whoever ran it

| Data | Test records | Read by | Evidence | What it gave |
|---|---|---|---|---|
| STDB | 300, 303, 307, 309, 314, 324, 327: all 7 of its test records | `experiments/fast_narrow_exercise.py` | `logs/ex_off.txt`, `logs/ex_on.txt`: 28 recordings, 13.5 h; stdb 309 in the table | the SVT rule's wrong labels on sinus tachycardia in exercise. STDB is ShockableNet's data |
| INCART | patients 5 (I09, I10, I11), 13 (I27, I28), 15 (I33, I34), 28 (I65, I66, I67): all 4 of its test patients | `experiments/delineator_gate_b.py` | `docs/delineator.md`: 75 records from 32 patients | gate B, which failed; the delineator was not adopted. INCART is the beat model's data |
| QTDB excerpts of test records (15 min each) | MITDB DS2 sel100, 103, 117, 123, 213, 221, 231, 232, 233 (9 of DS2's 21); STDB sel307; SVDB sel847, sel871; EDB sele0121, sele0129, sele0136 | `eval/eval_qrs_width_qtdb.py`, `experiments/qrs_delineation.py`, `experiments/delineator_gate.py` | `docs/delineator.md`: QTDB -50 +/- 35 ms (QRS width), +5.9 +/- 19.6 ms (the delineator) | QRS width against cardiologists' marks, which failed and was not adopted. The excerpts are from QTDB's table 2 (physionet.org/files/qtdb/1.0.0/doc/node4.html) |
| CUDB | cu01 | `tests/test_beat_match.py`, `tests/test_fast_narrow_tracker.py` (cu02 since 9d4655b) | `docs/fast_narrow_rhythm.md:259`; the tests read it when it was on disk | two code paths compared on it, no performance number |
| VTaC | its own test split, whole | `eval/vt_detect_feasibility.py`, `train/vt_detector.py` (October 2026) | `vt_detector.py`'s docstring: event AUC 0.785 on VTaC's test patients | the VT detector's feasibility; not adopted. Already decided: no VTaC test result is shown as held out |
| The beat model's test cache as it stood on 29 October 2026 | today's MITDB DS2 (all 21), SVDB's 10 test records, and Icentia11k's test patients in that cache (the beat stage was those three, and MITDB, then a benchmark, was test whole: registry at 36fdd8f) | `eval/gated_beat.py --split test`, once, most likely on 29 October, with the beat model before v3 | its author's command history; nothing in the repo | totals only (F1 of the windows the gate passed and refused), not kept. `GATE_COMBINER`, set the same day, was chosen on 3,906 validation windows (`config.py`) |

Which Icentia11k test patients the October beat cache held depends on what was downloaded then, which the repo does
not record, so `seen_before()` does not list them: a beat model result on Icentia11k's test patients says so as a
whole.

STDB's 28 recordings, its 7 test ones among them, are a row of the SVT rule's results (`docs/fast_narrow_rhythm.md`,
exercise). The one STDB record a choice there rests on, 317 (the onset at 100 bpm, rejected), is a train record;
whether anything else rested on a test record is open (the review's item 25).

### An experiment's own held-out part (not the final test)

- LUDB's test split for the delineator (31 records, `delineation.ludb_split`): `experiments/delineator_gate.py`, by
  design (LUDB V5 test +4.0 +/- 9.1 ms, gate A PASS). LUDB is not in the final test.
- Tremor subjects 8 and 5 (`tremor_bank.TEST_SUBJECTS`): `experiments/tremor_stress.py`, by design (run 4, 32.4
  alerts per 24 h at 6 dB). A later tremor result on them is not a first look.

### Possible: none left (16 December 2026)

Until 16 December this held scripts that could have read the test split with nothing in the repo to say whether
they did: `eval/eval_rules_holter.py` (any test record with `--splits test`, which needed no `--allow-test`), and
`experiments/fragment_check.py`, `fragment_external.py`, `doctor_vt_check.py`, `shock_alarm_look.py` and
`rate_alert_why.py` (CUDB cu01 and cu18, VFDB 418, 421, 425 and 612: a guard that let everything through when it
failed, or a `--records` list with no split check). The command histories show none of them read a test record; they
are now under "Checked: not read", with what did run.

### Labels only

`tests/test_rhythm_tokens.py` and `tests/test_beat_data.py` read the rhythm labels of every downloaded
record and the INCART headers, to check the label map and the patient table; they give no score.

### Checked: not read

- PTB-XL fold 10: `pacemaker_survey.py` and `pacemaker_test.py` skip it by name.
- AFDB: only `pacemaker_survey.py` names it, and skips it (a benchmark dataset is test whole).
- MITDB DS2 itself: no script reads it outside the split code; only the QTDB excerpts and the October beat cache
  above.
- The quality and beat tools (`eval_quality`, `diagnose_beat`, `inspect_patient`, `inference/pipeline`): their
  author's command history (1,612 commands, back to before `eval_quality` was added) holds no test run but the one
  `gated_beat` run above; `eval_quality` ran twice, each with `--split val`.
- The gate and beat model work of 11 to 15 December (`merge_runs_eval`, `small_beat_probs`, `prob_search_eval`,
  `gate_norm_comparator`, `raw_golden`): validation only, each says so in its output.
- The VFDB records the tests read for real (426, 607) and NSRDB: no test records among them.
- The scripts that were "possible" until 16 December: `eval_rules_holter.py --splits test`, `fragment_check.py` and
  `fragment_external.py` never ran. `doctor_vt_check.py`, `shock_alarm_look.py` and `rate_alert_why.py` ran with
  their default records only, none of them test: LTAFDB 204 and 206 (train); NSRDB 19140 and 16786 (train) and 16420
  (val); and the new patients of `rate_gate_eval`, drawn from train and val with the split file. Evidence: their
  author's command history (2,395 lines; the project's first command is on line 13), and the other author's history
  above, which holds no test run of them. The splits are `split_of`'s, from the names alone, no data opened (checked
  again on 16 December 2026).

### Open

- VFDB and SDDB tapes (the review's item 31): `experiments/sddb_slow_vt_survey.py` reads only the SDDB tapes it finds
  under a train VFDB record, but a test VFDB record cut from the same patient's tape as a train one would not be seen,
  because that needs the test record opened. PhysioNet's page gives 22 recordings of subjects with sustained VT or
  VF, and does not say one per subject. Open.
- NSTDB is the noise library, mixed into every split's gate windows by design (`augment.load_noise`), and not
  guarded. Its hash would put bw, 118e12, 118e18 and 119e06 in test, but no patient is in it. The tremor's muscle
  artifact is split by time instead (first 70% for training, last 30% for the tremor test; `tremor_bank.py`).

## For the final test (decided 16 December 2026)

The records read above are no longer unseen. What biases a held-out result is a choice made after seeing it: a test
set used again, with choices resting on it, can itself be fitted (Dwork et al., Generalization in adaptive data
analysis and holdout reuse, NeurIPS 2015, arXiv:1506.02629). A test set is kept apart from everything built on the
rest (Chicco and Jurman, The ABC recommendations for validation of supervised machine learning results in biomedical
sciences, Front Big Data 2022;5:979465, doi:10.3389/fdata.2022.979465). The team's decision, stricter than the
recommendation it replaces (which kept MITDB DS2 in the primary result):

1. **Two numbers for every final-test result.** The primary one on the test records never read before only
   (`seen_before()` gives the ones to leave out); a second one on every test record, with beside it which of its
   records were read before and how (the tables above).
2. **"Held out" names only a result on records never read.** VTaC: no held-out result (as already decided).
3. **The beat model.** Part of its public test data was read: MITDB DS2 and SVDB's test records whole, the
   Icentia11k test patients the October cache held (which the repo does not record, so Icentia11k's test patients go
   in its second number only), and INCART's 4 test patients. LTAFDB's test records were not: LTAFDB joined the
   beat stage in November 2026, after the October read, and nothing listed above read them (its beat labels were
   manually reviewed, registry.py). So its primary number comes from LTAFDB's test records. A test on the patch's
   own recordings, labelled by a physician, comes once there are some: there are none while MUNJI is in
   development, so it is not a condition of the final test on the public split.
4. LUDB and tremor subjects 8 and 5 are not the final test; a result on them says it is not a first look.
