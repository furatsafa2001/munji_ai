# Beat rules in daily life: Icentia11k validation

Status (6 December 2026): method fixed before the first run (below). Script:
`python -m munji_ai.eval.eval_beats_model --part icentia`. Results go at the
end after the run.

## Why

The healthy-subject check (NSRDB, 18 subjects, 384 h) gave no false WCT,
NSVT, bigeminy or trigeminy (docs/model_card_beat_en.md, 7.6). Those subjects
are 20 to 50 years old with almost no ectopy. MUNJI's patients are older and
many have real ectopic beats, so a false finding there is a different thing: a
finding the model gives and the expert labels do not. The beat model's
precision also depends on how common ectopy is, and its cache is rich in
ectopy on purpose (model card, 2.3), so its validation precision may not hold
on ordinary days. Nothing has measured this yet.

## Data

- Icentia11k validation patients (split by patient, seed 20260817), those
  downloaded. A single-lead chest patch, ambulatory, older patients: the
  closest public data to MUNJI.
- Records the beat cache did not read. Each patient's records are put in the
  cache's order (SHA-256 of the seed and the record name); the first 10 are the
  ones the cache read (`MAX_RECORDS_PER_PATIENT["beat"]`), so the next 3 are
  taken (`--records-per-patient`). A record is about 70 minutes, so 43
  patients give about 150 hours.
- Only the annotated span of each record. The test split is never read.

## Method

- **The app's path:** 20 s windows every 10 s, the beat model, the decision
  layer (`on_beats`), unchanged. The gate at the morphology line (0.90), mean
  of the four 5 s pieces, **each piece normalised by itself, as the app does**
  (inference/pipeline.py). Earlier beat-path evaluations scored the gate on
  pieces left at the 20 s window's scale; `eval/gate_beat_windows.py` measures
  the difference.
- **Reference:** the same decision layer fed with the expert beat labels over
  the same windows (those the gate passed). Expert findings that need windows
  the gate refused are counted apart, as "lost to the gate".
- **Findings:** NSVT (3 or more PVCs over 100 bpm, under 30 s), a run of 30 s
  or more and its WCT alert, couplets, triplets, bigeminy, trigeminy. The
  decision layer only counts the last four; each is timed by the end of the
  window that counted it.
- **Matching:** same kind within 30 s, one to one.
- **Reported:** per finding, the expert's and the model's counts, matched,
  false (model only), missed (expert only), per 24 h, and the share of the
  model's findings that are right. The PVC burden of each record, model
  against expert, by report tier (5%, 10%, 15%). PVC share of beats and PACs
  per 24 h. False findings by patient, to see whether a few patients carry
  them.

## No bar

There is no published bar for report items. WCT is the only alert among these
findings; any false WCT is read against the template comparator's 0.30 per
24 h (docs/template_comparator.md). What to do with a finding that is often
false (hold it back from the report, or mark it as unconfirmed) is decided
after the run, with the numbers.

## Limits known before the run

- The Icentia labels are the reference, and they are not perfect: the same
  kind of beat was labelled two ways within 20 s for one patient (beat v3
  evaluation, section 9). Some "false" findings may be label noise.
- A record is about 70 minutes, so the burden is per record (about an hour),
  not per day.
- A couplet the model gives where the expert has a triplet counts as one false
  couplet and one missed triplet.

## Results

After the run.
