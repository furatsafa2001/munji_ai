# MUNJI AI

The AI side of MUNJI: a chest patch (single lead, CM5) streams ECG over Bluetooth to a phone app, and the models and rules here decide which alerts reach the patient and the caregivers. The phone app (Flutter, a separate repo) ports this code stage by stage and checks itself against the golden files in `exports/`.

## Where things are

- `munji_ai/config.py`: every threshold, with its source.
- `munji_ai/inference/app_reference.py`: what the phone app runs, as the reference.
- `munji_ai/decision/decision_layer.py`: which alert, who is told, and how.
- `munji_ai/rules/`: the rate engine and the SVT tracker (`fast_narrow.py`).
- `munji_ai/export/app_golden_v2.py`: the golden files for the app port.
- `docs/alerts.md`: alerts, routing and the known limits. `docs/rules_engine.md`: the rules. `docs/test_split.md`: the test split and what was read of it.
- `experiments/`: one-off measurements. Each script's docstring holds its expectation and its result.
- `tests/`: each `tests/test_*.py` runs on its own from the repo root; `python tests/run_all.py` runs them all.
- `logs/` and `archive/`: old logs and old scripts. Don't build on them.

Run `source .venv/bin/activate` before running anything.

## Rules

1. **Test split.** Never read it. The guard in the loaders (`munji_ai/data/test_guard.py`) refuses test records: never pass `--allow-test`, never set `MUNJI_ALLOW_TEST`, never work around the guard. The split is opened once, for the final end-to-end test, and only when the user says so. If the guard refuses, stop and tell the user.
2. **Git.** Never commit, push, rebase or rewrite history. The user reviews the diff and commits.
3. **Public repo.** No emails, people's names, phone numbers, local paths or chat links in any file.
4. **Ask first** before training a model, adding a model, or adding or changing a threshold, a decision rule or an alert route. Decisions are the user's. If a task looks wrong, stop and say why instead of changing it.
5. **Sources.** Every number in code or docs has a source: a paper (with its DOI), a guideline, a dataset, or a run of ours, marked "ours" with the script that made it.
6. **Expect before you run.** For a measurement, write the expected answer and the pass rule in the script's docstring before the run, then add the result after it. Never change an expectation after seeing the result.
7. **Safety.** When a check is unsure, the alert is sent. Asystole is never held back. Model outputs are not diagnoses: alert text says what was seen, not what the patient has.
8. **Golden files.** Make them with `--tflite`. A change to anything the app runs means remaking them and saying what changed and why.
9. **Tests.** Run the test files for what you changed. Never skip or weaken a test to make it pass. The full `python tests/run_all.py` takes about 20 minutes: ask before running it.
10. **English** in code, comments and docs. Plain words, no em dashes.
11. **Scope.** Do what was asked, then stop and report what changed, what was run and what came out.
