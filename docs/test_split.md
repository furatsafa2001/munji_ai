# The held-out test split: how it is kept closed

Status (15 December 2026): **one guard, in the code every script reads data through** (`munji_ai/data/test_guard.py`).
The list of test records read before it existed, and what the final test leaves out because of them, is the next
step (the pipeline review's items 24 to 31).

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
