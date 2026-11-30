# Tremor stress test: does tremor raise false emergency alerts?

Status (29 November 2026): research done; method and pass bars fixed before
any run (below). Script: `experiments/tremor_stress.py`. Runs 1 and 2 done
(results at the end): bar E fails from 6 dB on (ShockableNet calls 4 to 9 Hz
motion tremor VF/VT while the patient's own QRS complexes are plainly there);
bar G fails because its SNR label does not fit narrowband tremor. A fix is
proposed, not built.

## Why

The client's list: the AI must recognise artifact before analysing the ECG,
to avoid false alarms such as VF; chest muscle contraction is named. Tremor is
common in older people (Parkinson's disease, essential tremor) and is a known
cause of ECG artifact that looks like an arrhythmia:

- Tremor artifact mimics atrial flutter or fibrillation, VT and VF (case
  reports; "pseudo-VT"). Artifact mistaken for VT has led to needless
  procedures (Knight et al., NEJM 1999).
- In 100 outpatients with Parkinsonian rest tremor, 78% showed baseline
  undulation and 11% showed AF/flutter or VT mimics, more often with high
  tremor scores (Hwang et al., Int J Cardiol 2014).
- In MUNJI, ShockableNet is not silenced by the quality gate (the gate
  discarded about 60% of real VF windows: VF looks like poor signal), so
  tremor reaches it directly. The comparator's WCT rule runs on beats the
  detector finds, and tremor peaks can be counted as beats.

## Facts used

- Parkinsonian rest tremor: typically 4 to 6 Hz (PhysioNet tremordb
  description); the reported range is 4 to 9 Hz. Essential tremor: 4 to
  12 Hz (MDS consensus, 2018). Enhanced physiologic tremor reaches 8 to 12 Hz.
- Tremor artifact comes from the muscles near the electrodes and from electrode
  movement. Moving limb electrodes onto the torso removed tremor pseudo-flutter
  (Baranchuk and Kang 2009), but artifact is also seen in leads over the
  pectoral muscle. A chest patch is less exposed, not immune; how large the
  artifact is on CM5 is unknown, so the test sweeps its size.
- No public database has a chest ECG with labelled tremor artifact. The
  accepted way to test a detector against artifact is the noise stress test:
  known clean ECG plus real recorded artifact at fixed signal-to-noise ratios
  of 24, 18, 12, 6, 0 and -6 dB (MIT-BIH Noise Stress Test Database, Moody et
  al. 1984, used by ANSI/AAMI EC57).

## Method (fixed before running)

**ECG:** Icentia11k val patients: a single-lead chest patch, an older
population, never used to train or tune these models. The template comes from
the first record, as the app makes it at patch-on (assumed to be a moment
without tremor); tremor is then added to a later record for its whole length
(about 70 minutes), the worst case of a tremor that never stops. The test
split is never read.

**Tremor:** real Parkinsonian rest tremor from PhysioNet tremordb (finger
velocity, about 60 s per recording): the 8 high-amplitude subjects, deep brain
stimulation off and medication off, so the tremor is at its strongest.
Recordings whose main frequency is outside 4 to 9 Hz are left out and listed.
Pieces are joined at random with short cross-fades. To cover essential and
physiologic tremor the same waveforms are also played 1.5 and 2 times faster:

| Band | Speed | Covers |
|---|---|---|
| 4-6 Hz | as recorded | Parkinsonian rest tremor |
| 6-9 Hz | 1.5x | essential tremor, older patients |
| 8-12 Hz | 2x | essential and enhanced physiologic tremor |

**Two kinds of tremor artifact**, the two ways tremor reaches an electrode:
- motion: the tremor waveform itself (electrode and skin movement);
- muscle bursts: real muscle artifact (NSTDB "ma", the last 30%, never used to
  train ShockableNet; the gate saw all of NSTDB) switched on once per tremor
  cycle, as muscles fire in tremor.

Both go through the app's filter (`preprocess.model_path`) and are added at
24, 18, 12, 6, 0 and -6 dB. SNR is defined as in the gate's training data
(RMS of the ECG over RMS of the artifact), so each 5 s window's own SNR gives
its label the same way: 3 dB or more is usable.

**What runs:** the app's path, unchanged.
- The quality gate on every 5 s window.
- ShockableNet every 2.5 s into the decision layer (P 0.56, 4 of 6 windows).
- The detector, the template comparator with the size check, and the gate on
  20 s beat windows (morphology line 0.90, every 10 s) into
  `DecisionLayer.on_template_beats`.
- One decision layer per record, called in time order, as in the app.

The same record is also run without tremor. An alert counts as caused by
tremor when the clean run has no alert of the same kind within 60 s of it.

## Pass bars

**Bar G, the gate recognises tremor** (the gate's own targets,
`docs/model1_quality_gate.md`): for each kind and band, over all levels,
- usable windows (own SNR 3 dB or more) passed: 95% or more;
- unusable windows (under 3 dB) rejected: 90% or more;

at P(usable) 0.5. Pass rates at the app's lines (0.60 rhythm, 0.90
morphology) are reported beside them.

**Bar E, no false emergency from tremor:** emergency alerts caused by tremor
(VF/VT from ShockableNet, WCT from the comparator) at most 0.29 per 24 hours
of tremor, at every SNR level (kinds and bands pooled, about 140 hours per
level with 20 patients). 0.29 per patient-day is the wearable defibrillator
goal (Poole et al. 2022) that set ShockableNet's threshold.

Reported, not judged: each kind and band on its own, VF/VT and WCT apart, the
share of ShockableNet windows over threshold, beats found per minute, the
clean run's own alerts, and pictures of tremor-caused alerts (`--plot`).

## How to run

```
aws s3 sync --no-sign-request s3://physionet-open/tremordb/1.0.0/ data/raw/tremordb
python experiments/tremor_stress.py --list            # check the tremor recordings first
python experiments/tremor_stress.py --patients 2      # a quick look (too few hours to judge)
python experiments/tremor_stress.py --plot 12         # the run, with pictures
python tests/test_tremor_stress.py                    # the script's own checks, no data needed
```

Needs `checkpoints/quality_gate.pt`,
`checkpoints/shockable_final/shockable_net.pt`,
`checkpoints/template_comparator/template_comparator.pt` and
`data/cache/noise_bank.npz`. Writes `checkpoints/tremor/tremor_stress.json`.

## Run 1 (29 November): FAIL, and a scaling error

20 patients, 23.3 h per condition. Without tremor: no emergency alert.
- Bar G: FAIL. The gate passed every window, rejected none of those under
  3 dB. The pictures show why: under motion tremor at 0 dB the QRS complexes
  stand out clearly above the tremor waves, so the windows are readable and
  passing them is right. A label set by RMS ratio, as for NSTDB's broadband
  noise, does not say whether a narrowband tremor hides the QRS. The bar
  stands as written; this is recorded as the reason it fails.
- Bar E: FAIL at every level, 10 to 95 alerts per 24 h; VF/VT from motion
  tremor at 4 to 9 Hz, a few WCT. The 12 pictures (one patient, 0 dB) all
  show regular QRS complexes of the patient's own shape between the tremor
  waves: plain false alarms, the "pseudo-VF" of the case reports. Muscle
  bursts gave none.
- Scaling error: the tremor was scaled against the RMS of the whole 70 min
  record. A stretch of large noise in a record raises that RMS, so in such
  records the "24 dB" tremor was far larger than 24 dB against the ECG. The
  method says the level is per 5 s window, as in the gate's data. Changed
  for run 2: the level is set against the record's typical ECG (the median
  RMS of its 5 s windows); each record's whole RMS over that level is
  printed, with the alerts per patient; the pictures take one alert per
  condition, mildest tremor first, and a second picture shows what each
  level looks like. Nothing else changed.

## Run 2 (29 November): the scaling fixed, FAIL

20 patients, 23.3 h per condition, the same records and tremor as run 1.
The two records run 1 had over-scaled are p00025 and p00056 (whole RMS 32 and
38 times their typical level); the rest are 1 to 2.4.
- Bar E: 24, 18 and 12 dB PASS (no alert); 6 dB 15.1, 0 dB 60.8 and -6 dB
  78.1 per 24 h, FAIL. Almost all VF/VT from motion tremor at 4 to 9 Hz
  (4-6 Hz at 6 dB: 7% of ShockableNet windows over threshold, 78 alerts),
  in all 20 patients, not one or two. Muscle bursts: none. WCT: 5, all at
  -6 dB. Pictures: every alert shows the patient's own QRS complexes,
  regular, between the tremor waves, at 6 dB plainly so.
- Bar G: FAIL as before; the gate passes every window. The level pictures
  show the QRS clear at 0 dB and still visible at -6 dB under motion tremor,
  so passing them is right: the RMS label is wrong for narrowband tremor.
  The gate is not changed.
- Proposed (not built, needs approval): the wearable defibrillator's check.
  Before a VF/VT alert, look for the patient's own beats in the windows that
  confirmed it: beats like the patch-on template, of a possible size, at a
  regular rate under 150 bpm (ShockableNet's own shockable-VT line). If they
  are there, the heart is beating in an organised way: no VF, and no
  shockable VT; the alert is held and the ECG kept for the doctor. Safety
  bar first: no sustained VF/VT episode lost on CUDB and VFDB; then bar E
  again.

## Run 3 (29 November): with the own-beat check, still FAIL

`docs/own_beat_check.md`. The tremor test sends each ShockableNet window's
beats to the decision layer; `--own-beats` turns the check on for the test
(it is off in the app after bar S failed). Bar E unchanged.
- Bar E: 24 to 12 dB no alert; 6 dB 2.75 per 24 h (run 2: 15.1), 0 dB 14.1
  (60.8), -6 dB 42.4 (78.1): FAIL. 403 episodes held. Muscle bursts none;
  WCT 5 at -6 dB as before.
- Bar S did not run: the shockable cache no longer matched the out-of-fold
  file. The script now reads the record-to-fold map from the out-of-fold
  file itself.
- Next, decided before looking: why the remaining alerts were not held (a
  table by reason, the beats marked in the pictures, the share of beats the
  comparator calls the patient's own); any change that follows is confirmed
  on 20 fresh val patients (`--skip 20`), and bar S runs before it is used.

## Run 4 (29 November): the model in the app, fresh patients, held-out tremor

Runs 1 to 3 used `checkpoints/shockable_final/shockable_net.pt`, an older
ShockableNet (epoch 8, extra negatives v2). The model in the app is
`checkpoints/shockable_final_aha/shockable_net.pt` (epoch 14, extra negatives
v3, threshold 0.56; `exports/shockable_net.json`), now the default. Run 4:
that model, 20 Icentia11k val patients after the first 20 (`--skip 20`), the
held-out tremor subjects 8 and 5 only, the own-beat check off.
- Without tremor, on the same records: 2 VF/VT alerts (2.06 per 24 h).
- Bar E: FAIL. 24 dB none; 18 and 12 dB 0.17 per 24 h (one alert each);
  6 dB 32.4, 0 dB 65.9, -6 dB 79.8 per 24 h. Motion tremor at every speed
  (8-12 Hz too, from 0 dB); muscle bursts none.
- Bar G: FAIL as before (the gate passes the windows).
So the model in the app does no better than the older one; ShockableNet is
retrained with tremor (`docs/shockable_tremor.md`).

## From now on: held-out tremor subjects

ShockableNet may now train with tremor from tremordb (`docs/shockable_tremor.md`),
so the test uses only the held-out subjects 8 and 5 by default
(`--tremor-subjects test`; `all` repeats runs 1 to 3).

## Known limits

- Modelled artifact: real tremor and real muscle noise, but their combination
  on a chest patch is a model; the real patch trial is the final check.
- Template made without tremor; a patient who trembles all through patch-on
  is not covered here.
- Tremor from Parkinson's patients only; the faster bands are the same
  waveforms played faster, not recordings of essential tremor.

## Sources

- Hwang et al. 2014, Parkinsonian tremor ECG artifacts in 100 patients (Int J Cardiol 173:597).
- Knight et al. 1999, clinical consequences of artifact mimicking VT (NEJM 341:1270).
- Tremor mimicking VT, CMAJ 2015: https://pmc.ncbi.nlm.nih.gov/articles/PMC4500729
- Baranchuk and Kang 2009, pseudo-atrial flutter from Parkinson tremor (Cardiology Journal 16:373).
- MDS consensus on the classification of tremors (2018): https://pmc.ncbi.nlm.nih.gov/articles/6530552/
- Tremor frequency ranges by disorder: https://pmc.ncbi.nlm.nih.gov/articles/PMC3478569/table/T2
- PhysioNet tremordb: https://physionet.org/content/tremordb/1.0.0/
- MIT-BIH Noise Stress Test Database: https://physionet.org/content/nstdb/1.0.0/
