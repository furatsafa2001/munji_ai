# ShockableNet — Model Card

| | |
|---|---|
| **Model** | `munji_ai/models/shockable_net.py` |
| **Task** | Detect shockable ventricular rhythm (ventricular fibrillation and rapid ventricular tachycardia) in 5-second windows of single-lead ambulatory ECG |
| **Version** | 1.0 · December 2026 (checkpoint epoch 14) |
| **Repository** | `github.com/furatsafa2001/munji_ai` |
| **Author** | Safa Khan, AI team |
| **Organisation** | مؤسسة عبدالرحمن المعشي لهندسة البرمجيات (Abdulrahman Al-Maashi Software Engineering Est.) |

---

## 0. Pipeline at a glance

![End-to-end pipeline](pipeline_en.png)

---

## 1. Purpose and scope

Munji is a wearable single-lead ECG patch for continuous home monitoring of cardiac patients, with caregiver alerting. ShockableNet is the component responsible for the one event that kills within minutes: a ventricular rhythm that no longer pumps blood. It classifies each 5-second window as `shockable` or `not_shockable`, and its output feeds a confirmation rule before any alarm is raised (§5.5).

The alarm is named "VF/VT": both rhythms need the same response from the person beside the patient, an emergency call. Which of the two it is, is the work of a second stage that runs in shadow mode and has its own card (`docs/model_card_vfvt_namer_en.md`).

The model does **not** detect ischaemia, infarction, valve disease or heart failure. Its scope is the two rhythm classes named above, and nothing in its output should be read as absence of other disease.

---

## 2. Data

### 2.1 Sources

All data is public and drawn from PhysioNet. Six databases feed this stage.

| Database | Version | Records | Native rate | Role here | Annotation type |
|---|---|---|---|---|---|
| CUDB — Creighton University Ventricular Tachyarrhythmia | 1.0.0 | 35 | 250 Hz | Shockable + negatives | Beat labels + event markers `[` `]` for VF episodes |
| VFDB — MIT-BIH Malignant Ventricular Arrhythmia | 1.0.0 | 22 | 250 Hz | Shockable + negatives | Rhythm labels in `aux_note` |
| NSRDB — MIT-BIH Normal Sinus Rhythm | 1.0.0 | 18 | 128 Hz | Negatives | Beat labels only |
| Fantasia | 1.0.0 | 40 | 250 Hz | Negatives | Beat labels only (`.ecg`) |
| STDB — MIT-BIH ST Change | 1.0.0 | 28 | 360 Hz | Negatives | Beat labels only |
| EDB — European ST-T | 1.0.0 | 90 | 250 Hz | Negatives | Rhythm labels + ST/T episode markers |

**Why these six.** CUDB and VFDB are the standard shockable-rhythm corpora in the AED literature and are the only open sources of ventricular fibrillation with rhythm-level annotation. The other four were added to supply ordinary rhythm from the population the device is for. NSRDB contributes screened healthy sinus rhythm; Fantasia contributes 20 elderly healthy subjects; STDB contributes cardiac patients in sinus rhythm under exertion; EDB contributes 79 ambulatory cardiac patients aged 30 to 84. Together they cover young and old, healthy and cardiac, at rest and moving.

Training also draws hard negatives from real ambulatory days of Icentia11k and LTAFDB (§5.2). Neither is used in any evaluation of this model.

### 2.2 Annotation handling

Each database encodes rhythm differently, and several conventions had to be resolved before the labels were usable.

**CUDB.** Fibrillation episodes are marked by WFDB event symbols `[` (onset) and `]` (end), not by rhythm strings. The stretch before the first `[` is labelled `(N` — by definition pre-arrest. The stretch after `]` is labelled `UNKNOWN` and dropped: the post-fibrillation state is not known to be safe.

**VFDB.** Rhythm labels appear in `aux_note`. `(NOISE` is retained as an interval marker rather than removed, because PhysioNet's annotation key specifies that the previous rhythm continues through a noise episode; windows dominated by it are dropped.

**One label per 5-second window** (`munji_ai/data/shockable_labels.py`). Every window is measured on its own, following the AHA framework for shock-advisory algorithms (Kerber et al. 1997) as Figuera et al. (2016) apply it to CUDB and VFDB:

- **Shockable:** VF of 200 µV or more peak to peak; VT at 150 bpm or more, the rate measured by the window's own autocorrelation; and VT with no repeating rate (polymorphic VT). Checked against cardiologist labels: every one of the 31 irregular VT windows in the ECG Fragment Database was VF or torsade de pointes (`experiments/shockable_labels_check.py`).
- **Intermediate, left out of training and of the threshold choice:** VT under 150 bpm, fine VF under 200 µV, and windows across a rhythm change. The AHA framework sets no performance goal for them; they are reported, not scored (§6.3).

One rate per episode, the earlier way, read smooth or small VT far too slow: 47% of the windows it called slow VT were 150 bpm or more (`experiments/vt_rate_check.py`).

**Beat-only databases (NSRDB, Fantasia, STDB).** These carry no rhythm-change markers. A `baseline_rhythm` field in the registry declares the whole record sinus — safe by construction for NSRDB and Fantasia, whose subjects were screened, and an assumption for STDB's supervised stress tests that measurement supported (VF sensitivity unchanged after inclusion).

**EDB.** Its ST and T episode markers are left outside the rhythm map, so the loader treats them as unrecognised rhythm and drops the windows they dominate. This loses coverage but mislabels nothing.

### 2.3 Class definition

```
SHOCKABLE_LABELS          = "aha-window-v2"
SHOCKABLE_WINDOW_RHYTHMS  = ("VF", "VT_FAST", "VT_IRREGULAR")               # shockable
SHOCKABLE_WINDOW_EXCLUDED = ("NOISE", "UNKNOWN", "VT_SLOW", "VF_FINE")      # left out
VT_FAST_BPM               = 150.0
FINE_VF_MAX_PTP_MV        = 0.2
SHOCKABLE_WINDOW_PURITY   = 1.0          # one rhythm over the whole window
```

### 2.4 Windows and splits

| Parameter | Value |
|---|---|
| Window | 5.0 s (1250 samples at 250 Hz) |
| Stride | 2.5 s (50% overlap) |
| Rhythm purity | one rhythm over the whole window |
| Per-patient cap | 400 windows, episode-bearing windows prioritised |
| Split | 70 / 15 / 15 by **patient**, seed 20260817 |

Splitting is at patient level: no subject appears in more than one split. A leak check runs at build time and raises on any overlap.

| Split | Windows | Patients | shockable | not_shockable |
|---|---|---|---|---|
| train | 19,499 | 167 | 2,596 | 16,903 |
| val | 3,451 | 32 | 418 | 3,033 |
| test | held out | | | |

The test split has not been read during any part of development and is reserved for one final measurement of the whole pipeline.

---

## 3. Preprocessing

All inputs pass through `munji_ai/data/preprocess.py`.

1. **Resample to 250 Hz** — scipy polyphase resampling. Native rates range from 128 to 360 Hz. CUDB, VFDB, Fantasia and EDB are native 250 Hz and pass through unchanged.
2. **Band-pass 0.5 – 40 Hz** — 4th-order Butterworth, zero-phase (`sosfiltfilt`), so R-peak timing is preserved (measured drift 0 samples).
3. **Notch at 50 Hz** (Q 30), zero-phase, for mains interference. A separate diagnostic path at 0.05 – 40 Hz is kept for storage; it is not used by this model.
4. **Robust normalisation** — per window, subtract the median and divide by the interquartile range. Scale-free, so a database with miscalibrated gain normalises to the same thing as one with correct units; and a single motion spike barely moves the scale.
5. **Window extraction** as in §2.4.

Augmentation is applied to training batches only (§5.2).

**In the app the filter is the same response, run on the stream** (`munji_ai/inference/pipeline.py`, `app_model_path`; `exports/shockable_net.json`, "preprocessing"). The band-pass and the notch run forward over the samples as they come, and each 0.5 s block is filtered back once the 4 s after it have arrived. A sample is final 4 to 4.5 s after it arrives, so each window is scored that long after its last sample. The notch is at 60 Hz, the Saudi grid; inside the band it differs from the 50 Hz one by under 0.06 dB (`tests/test_device_notch.py`). With this filter ShockableNet's alerts were the same as with the training filter: 83 of 83 sustained episodes and 0.144 false alarms per patient-day (`experiments/filter_window_eval.py`). Filtering forward only gave 0.360 false alarms per patient-day, above the 0.29 bar (`experiments/filter_path_eval.py`).

**The quality gate does not silence this model in the app.** On this project's data, artifact-free criteria discarded about 60% of genuine VF windows: VF looks like poor signal. Electrode lead-off does silence it, because a detached patch cannot show anything.

---

## 4. Architecture

![ShockableNet architecture](shockable_net_architecture.svg)

### 4.1 Layer by layer

| Stage | Layer | Output shape | Parameters |
|---|---|---|---|
| Input | — | 1 × 1250 | — |
| ConvBlock 1 | Conv1d 1→16, k=7, d=1 · BN · GELU · MaxPool 2 · Dropout 0.1 | 16 × 625 | 144 |
| ConvBlock 2 | Conv1d 16→32, k=7, d=1 · BN · GELU · MaxPool 2 · Dropout 0.1 | 32 × 312 | 3,648 |
| ConvBlock 3 | Conv1d 32→64, k=7, d=2 · BN · GELU · MaxPool 2 · Dropout 0.1 | 64 × 156 | 14,464 |
| ConvBlock 4 | Conv1d 64→96, k=7, d=4 · BN · GELU · MaxPool 2 · Dropout 0.1 | 96 × 78 | 43,200 |
| ConvBlock 5 | Conv1d 96→128, k=7, d=8 · BN · GELU · MaxPool 2 · Dropout 0.1 | 128 × 39 | 86,272 |
| Global pooling | concat[ mean(t), max(t), std(t) ] | 384 | — |
| Head | Linear 384→64 · GELU · Dropout 0.1 | 64 | 24,640 |
| Output | Linear 64→2 | 2 | 130 |
| **Total** | | | **172,498** |

**Footprint.** 674 KB in float32, 20.3 M multiply-accumulates per 5-second window. On one
CPU thread of an Apple M-series laptop, 0.52 ms per window against a 2.5 s stride — a duty
cycle of 0.021% of one core, or about 0.10% on a phone CPU five times slower.

**Shipped in float32, deliberately.** Dynamic int8 quantisation would cut the weights to
168 KB, but it saves no time at all (0.54 ms against 0.52 ms) and, measured on 2,000
validation windows, it moves three decisions — one of which turns a genuinely shockable
window into a safe one. Counting the flips would have called that negligible at 0.15%;
reading their direction does not. Half a megabyte is not worth a new miss in the one class
this model exists to catch.

### 4.2 Design rationale

**Small on purpose.** The model runs on a phone beside three other networks (signal quality, beat segmentation, rhythm classification). At 172k parameters it is an order of magnitude below the 770k ConvNeXt-based detectors in recent literature and well under the budget of commercial implantable algorithms. A five-block convolutional stack with a two-layer head follows the published pattern for resource-constrained ventricular arrhythmia detection.

**Dilation instead of depth.** Dilation doubles from block 3 onward (1, 1, 2, 4, 8), so the receptive field at the final block spans roughly 1.6 seconds of signal — several beats — without adding parameters. Fibrillation is a property of the whole trace, not of one complex, and the network has to see enough of it to judge.

**Three-statistic pooling.** Mean and max are the usual choices. Standard deviation across time is added because it directly encodes the distinction this task turns on: regular rhythm produces spiky, high-variance activations (a QRS, then quiet), while fibrillation produces continuous activity and low variance. It is a measure of irregularity obtained without detecting a single beat, which is why it stays robust under motion artifact where R-peak detectors fail.

**Local ConvBlock copy.** Each of the four models in the pipeline keeps its own `ConvBlock` rather than importing a shared one. They are tuned against different failure modes, and a change made for the quality gate must not silently alter a detector whose sensitivity is a safety claim.

**Compatibility with published work.** The architecture is a project-internal design, not a reproduction of a paper. Its choices sit within published practice: five convolutional blocks and a two-layer head match the resource-constrained detector in Zhao et al. (arXiv 2008.08060); the 5-second window matches the segment length used on the same databases in Hybrid 1D-CNN/Bi-LSTM work; the parameter count sits between the 70k baseline and 770k main model of the 2025 ConvNeXt AF detector.

---

## 5. Training

### 5.1 Loss

```python
MissPenaltyLoss(
    class_weights   = inverse frequency over {shockable, not_shockable},
    miss_penalty    = 2.5,     # multiplier on false negatives
    label_smoothing = 0.05,
    gamma           = 2.0,     # focal modulation (1 - p)^gamma
)
```

Three components, each addressing a different problem.

**Focal modulation (γ = 2.0)** down-weights windows the model already classifies correctly, so the gradient is not dominated by thousands of obvious sinus windows and goes instead to boundary cases. It also regularises confidence: cross-entropy is known to produce overconfident predictions in high-capacity networks, and focal loss acts as an implicit entropy regulariser. γ = 2 is the published default and the value used throughout the 2026 comparative evaluation of ECG architectures. Setting γ = 0 recovers plain weighted cross-entropy exactly, which made the comparison controlled.

**Miss penalty (2.5)** multiplies the loss on false negatives. Missing fibrillation and raising a false alarm are not equally costly — the first is a death in minutes, the second is a phone call. The penalty is bounded: pushed further, the model labels everything shockable, sensitivity reaches 1.0 and specificity collapses, which is a failure that does not show in the sensitivity column.

**Label smoothing (0.05)** softens the targets slightly. CUDB's own documentation describes its episode boundaries as approximate, so hard labels at the edges would be false precision.

### 5.2 Optimisation and training data

| | |
|---|---|
| Optimiser | AdamW, lr 3 × 10⁻³, weight decay 10⁻⁴ |
| Schedule | OneCycleLR over the full run |
| Batch | 128 |
| Epochs | 25, patience 25, so the schedule runs to its end; epoch 14 selected |
| Gradient clipping | L2 norm 1.0 |
| Device | Apple MPS |

**Augmentation** (`munji_ai/data/train_augment.py`), on training batches only: real electrode-motion and muscle artifact from NSTDB at 3 to 20 dB SNR, small white noise at 20 to 30 dB, and a short stretch (up to 5% of the window) set to baseline, like a brief contact loss.

**Hard negatives** (`munji_ai/data/hard_negatives.py`). Full days of walking, sleeping and loose electrodes are what a capped, shuffled sample of each subject never shows. The model is run over real ambulatory days of Icentia11k (chest patch) and LTAFDB (24-hour Holter with atrial fibrillation); the windows it gets most wrong are kept, with a random sample so ordinary windows stay represented. Every kept window is a true negative: any window annotated shockable or intermediate is dropped, and patients of the test split are skipped. The model in the app was trained with `data/cache/shockable_extra_neg_v3.npz`.

### 5.3 Model selection

The validation metric is **specificity subject to sensitivity ≥ 0.90**. Sensitivity is a constraint, not an objective: among epochs that clear the AHA/AAMI floor for VF, the one with the highest specificity is kept. If no epoch clears the floor, nothing is saved and the script says so. The floor is not negotiable and is never lowered to make a run pass.

### 5.4 Validation protocol

Five-fold cross-validation, folds grouped by patient, over the pooled train and validation splits (22,950 windows, 199 patients): the cross-validation folds of the model in the app (`checkpoints/shock_cv_aha`). Each patient is predicted exactly once by a model that never saw them. The test split is not read.

### 5.5 Operating point and confirmation rule

A window is positive at P(shockable) of 0.56 or more (`config.SHOCKABLE_THRESHOLD`), and an alarm needs 4 positive windows among the last 6 (`CONFIRMATION["vf"] = (4, 6)`); both are written into `exports/shockable_net.json` ("decision"). At a 2.5-second stride, four positive windows span at least 12.5 seconds of signal.

The point was chosen on full recordings, each scored by the fold model that held its patient out (`munji_ai/eval/shockable_report.py`). The order of priorities: never miss a sustained episode (30 s or more), then limit alarm fatigue. Every threshold from 0.54 to 0.58 caught all 83 sustained VF/VT episodes with no more than 0.29 false alarms per patient-day, the performance goal of a wearable defibrillator study (Poole et al. 2022); 0.53 gave 0.43, and 0.59 missed a sustained episode. 0.56 is the middle of that range (0.14 false alarms per patient-day), so a small shift in the final model's scores keeps both.

Two checks after the alarm are built and switched off: the own-beat check (`config.OWN_BEAT_CHECK`, `docs/own_beat_check.md`) and the VF/VT name (shadow mode, §1).

---

## 6. Results

All figures are out-of-fold: every window, recording and episode scored by a model that did not train on its patient.

### 6.1 Per window

| | At 0.56 (operating point) | At 0.50 |
|---|---|---|
| Sensitivity | **0.864** (2,603 of 3,014) | 0.919 |
| Specificity | **0.987** (19,668 of 19,936) | 0.978 |
| ROC AUC | 0.992 | |

Across the five folds at 0.56, sensitivity runs from 0.840 to 0.907 and specificity from 0.961 to 0.999.

### 6.2 Per rhythm class

Reported per class, as AED studies do, because a pooled specificity has no published target and hides which class is failing. The AHA protocol keeps single-rhythm, artifact-free windows (80% of all).

| Rhythm | Windows | Metric | All windows | AHA protocol | AHA target |
|---|---|---|---|---|---|
| Normal sinus rhythm | 18,637 | Specificity | 0.990 | 0.990 | > 0.99 |
| VF | 2,009 | Sensitivity | **0.828** | 0.875 | > 0.90 |
| VT (shockable) | 1,005 | Sensitivity | **0.935** | 0.920 | > 0.75 |
| Other non-shockable | 690 | Specificity | 0.917 | 0.967 | > 0.95 |
| Atrial fibrillation | 444 | Specificity | 1.000 | 1.000 | > 0.95 |
| SVT | 125 | Specificity | 0.864 | 0.885 | > 0.95 |
| Bigeminy | 23 | Specificity | 1.000 | 1.000 | > 0.95 |
| Bradycardia | 16 | Specificity | 1.000 | — | > 0.95 |

Rapid VT clears its target. VF falls short of 0.90 per window (§7). Sinus specificity is 0.9896 on all windows, just under 0.99, and 0.990 under the protocol.

**Specificity per source.** Outside the arrest recordings, 14,900 negative windows from NSRDB, Fantasia, STDB and EDB give 0.9999; inside them (CUDB, VFDB), 5,036 give 0.947.

| Source | Negative windows | Specificity |
|---|---|---|
| EDB | 7,800 | 1.000 |
| Fantasia | 3,200 | 1.000 |
| STDB | 2,100 | 1.000 |
| NSRDB | 1,800 | 0.9994 |
| VFDB | 2,224 | 0.957 |
| CUDB | 2,812 | 0.939 |

### 6.3 Alarms on full arrest recordings

ANSI/AAMI EC57 evaluates VF detection by episode and by duration. Every window of each CUDB and VFDB recording is scored at the deployment stride and the rule of §5.5 is applied; an episode is caught when an alarm fires while it runs (EC57-style matching, not a certified EC57 run).

| | |
|---|---|
| Episodes | 169 |
| Episode sensitivity (ESe) | 0.882 |
| Episode positive predictivity (E+P) | 0.662 |
| Duration sensitivity (DSe) | 0.829 |
| Duration positive predictivity (D+P) | 0.787 |
| **Sustained episodes (30 s or more) caught** | **83 of 83** |
| Median delay, annotated onset to alarm (with the 5 s window) | 5 s |
| Intermediate rhythms (slow VT, fine VF) | 20 min, 96% of it under an alarm |
| Alarms over an intermediate rhythm only (neither true nor false) | 1 |

E+P counts alarms in the quiet stretches of an arrest as false, so it understates precision in a home setting; the false-alarm burden at home is measured on full days (§6.4).

### 6.4 False alarms on full days

On full ambulatory and resting days (NSRDB, STDB, EDB, Fantasia), every window scored at the deployment stride: **0.14 false alarms per patient-day** at the operating point. No quality gate is applied, so this is an upper bound. The wearable defibrillator study goal is 0.29 (Poole et al. 2022).

### 6.5 Motion noise

Held-out NSTDB electrode-motion and muscle noise added at 6 dB SNR to the same windows: sensitivity 0.864 clean against 0.783 noisy, specificity 0.987 against 0.991.

### 6.6 Comparison with published work

| Study | Data | VF sens. | NSR spec. |
|---|---|---|---|
| Cascade SBAE (2026) | CUDB+VFDB+SDDB+AFDB, manufacturer test set | 0.975 | 0.993 |
| CNNED cascade (2024) | CUDB+VFDB+SDDB+AFDB, manufacturer test set | — | 0.9935 |
| Defibtech commercial algorithm | clean ECG | 0.986 | 0.995 |
| CNN time-frequency (2023) | CUDB+VFDB | 0.945 (VT) | 0.983 |
| **ShockableNet, all windows** | 6 PhysioNet DBs, 199 patients | **0.828** | **0.990** |
| **ShockableNet, AHA protocol** | same | 0.875 | **0.990** |

Sinus specificity sits within the published range (0.983 to 0.995). Per-window sensitivity on fibrillation is below it. Published figures are measured on curated test sets, often supplied by the device manufacturer, after excluding a substantial share of patients; the figures here are on raw PhysioNet with every patient retained. A monitor alarms on confirmed episodes, not single windows, and on episodes every sustained VF/VT was caught (§6.3).

### 6.7 Figures

All seven come from `munji_ai/eval/shockable_report.py` on the cross-validation predictions, so every window shown was scored by a model that never trained on its patient.

![ROC](shockable_cv_roc.png)

**ROC.** AUC 0.992; the operating point at 0.56 is marked.

![Rates against the threshold](shockable_cv_threshold.png)

**Rates against the threshold.** Per-window sensitivity and specificity for every threshold, with the operating point and the AHA VF goal of 0.90 per window.

![Per rhythm](shockable_cv_per_rhythm.png)

**Per rhythm at 0.56,** all windows and AHA protocol, against the AHA targets (§6.2).

![Confusion matrix](shockable_cv_confusion.png)

**Confusion at 0.56.** 19,668 correct rejections against 268 windows wrongly called shockable; 2,603 shockable windows caught against 411 missed.

![Motion noise](shockable_cv_noise.png)

**Motion noise at 6 dB** (§6.5).

![Detection delay](shockable_cv_delay.png)

**Detection delay** on the arrest recordings: seconds from the annotated onset to the alarm, counting the 5-second window; median 5 s.

![Spread over folds](shockable_cv_folds.png)

**Spread over the five folds** at 0.56, per window.

### 6.8 The model the app runs

The app runs `exports/shockable_net.tflite`, exported from checkpoint epoch 14 on 22 November 2026. On 3,451 validation windows it gives PyTorch's scores to within 6.7 × 10⁻⁷, and no window lands on the other side of 0.56: sensitivity 0.844 and specificity 0.998 from both (`exports/shockable_net.json`, "verification"). `exports/shockable_net_golden.json` holds windows with their expected scores, for the app's own test.

---

## 7. Known limitations

**VF sensitivity per window is below the AHA goal.** 0.828 on all windows and 0.875 under the AHA protocol, against 0.90. Every window of the arrest recordings is counted, artifact and rhythm changes included. A monitor alarms on confirmed episodes: all 83 sustained episodes were caught and episode sensitivity is 0.882 (§6.3).

**SVT and other non-shockable rhythms are called shockable more often than the goal allows.** Specificity 0.864 on SVT and 0.917 on other non-shockable rhythms (0.885 and 0.967 under the protocol), against 0.95. A fast, regular rhythm can look like rapid VT to a 5-second window; the confirmation rule stands between a window and an alarm, and full days gave 0.14 false alarms per patient-day.

**Precision on arrest recordings.** E+P is 0.662 against the 0.80 a wearable study reported (§6.3, Sadrawi et al. 2017); alarms in the quiet stretches of an arrest count as false.

**The population is missing from open data.** No open database contains ordinary rhythm from elderly cardiac patients recorded while moving, which is the population and condition the device is for. The nearest sources and the hard negatives from Icentia11k and LTAFDB each close part of the gap. Closing the rest requires data from the device itself, clinically annotated.

**Public data is optimistic.** Fibrillation in CUDB and VFDB is coarse, high-amplitude, and cleanly bounded. Field fibrillation several minutes into an arrest looks different, and detection on public corpora is documented to be easier than on out-of-hospital recordings. Figures here are a comparison point, not an expected field rate.

**Prevalence is unrealistic.** Shockable rhythm is 13% of windows here and near zero in a home monitor. At field prevalence, the same specificity produces proportionally more false alarms; the confirmation rule is the mitigation.

**Strong tremor.** Tremor at 4 to 9 Hz, such as Parkinsonian tremor, can raise a false VF/VT alert (the tremor test: `docs/tremor_stress.md`).

**Paced patients.** No false VF/VT alert in 24.5 min of paced rhythm (VFDB 602, judged by the fold model that held it out) and no positive window on 271 paced 10 s records (PTB-XL). The heart rate beside it is less reliable: right (EC13) on 85% of paced records against 97% of unpaced, mostly small paced beats missed after a large one. Pacing pulses with no heartbeat after them can be counted as beats, so an asystole in pacemaker failure can be missed (synthetic). Hospital monitors carry the same warnings; rejecting pacing pulses needs the hardware (`docs/pacemaker_test.md`, `docs/patient_qrs_size.md`).

**The patch chip's own filters are not settled.** The MAX30003 filters on chip: a digital high-pass at 0.5 Hz, which can be turned off, and an analog high-pass set by a capacitor. With the digital one off and the analog one at about 0.35 Hz (1 µF, the reference design's value; the patch's own is not yet known), ShockableNet's alerts held (83 of 83 sustained episodes, 0.072 false alarms per patient-day) but RhythmNet's did not (178 of 187 AF episodes of 6 minutes or more, and 34 false AF alerts on NSRDB against 2) (`experiments/filter_window_eval.py`, reported, not judged). We recommend an analog high-pass of 0.05 Hz or lower, the low-frequency limit of the AHA/ACC/HRS recommendations (Kligfield et al. 2007), about 10 µF by the datasheet's formula. This is with the hardware engineer.

**Single lead.** The model sees one projection of the cardiac vector. It is not designed to detect ischaemia and does not attempt to.

**Not clinical judgement.** The output is an alert to a caregiver, not a diagnosis. Every alert should be acted on by a person.

---

## 8. Files

| Path | Role |
|---|---|
| `munji_ai/models/shockable_net.py` | Model, loss, class weights |
| `munji_ai/train/train_shockable.py` | Single-split training with episode-level reporting |
| `munji_ai/train/cross_validate.py` | Patient-grouped k-fold, out-of-fold predictions |
| `munji_ai/data/shockable_labels.py` | One label per window, the AHA framework (§2.2) |
| `munji_ai/data/hard_negatives.py`, `munji_ai/data/train_augment.py` | Hard negatives and augmentation (§5.2) |
| `munji_ai/eval/shockable_report.py` | Every figure of §6 from the cross-validation |
| `munji_ai/eval/false_alarm_rate.py` | Alarms on full recordings |
| `munji_ai/eval/report_by_rhythm.py` | Per-class metrics against AHA targets |
| `munji_ai/eval/aha_protocol.py` | Artifact-free single-rhythm evaluation |
| `munji_ai/decision/decision_layer.py` | The VF/VT alarm: threshold, 4 of 6, lead-off |
| `exports/shockable_net.tflite`, `.json`, `_golden.json` | The model the app runs, its settings and checks (§6.8) |
| `munji_ai/data/registry.py` | Dataset definitions and stage assignment |
| `munji_ai/data/loader.py` | Annotation parsing, rhythm intervals |
| `munji_ai/data/windows.py` | Window extraction, cache, config hash |
| `munji_ai/config.py` | All thresholds and constants |

---

## 9. References

### Standards

1. Kerber RE, Becker LB, Bourland JD, et al. Automatic External Defibrillators for Public Access Defibrillation: Recommendations for Specifying and Reporting Arrhythmia Analysis Algorithm Performance. *Circulation.* 1997;95(6):1677–1682. https://www.ahajournals.org/doi/full/10.1161/01.CIR.95.6.1677
2. ANSI/AAMI DF80. Medical electrical equipment — Particular requirements for the basic safety and essential performance of cardiac defibrillators.
3. ANSI/AAMI EC57. Testing and reporting performance results of cardiac rhythm and ST segment measurement algorithms.

### Thresholds and protocol

4. Figuera C, Irusta U, Morgado E, et al. Machine Learning Techniques for the Detection of Shockable Rhythms in Automated External Defibrillators. *PLOS One.* 2016. https://pmc.ncbi.nlm.nih.gov/articles/PMC4956226/ — AHA targets: Se > 90% shockable, Sp > 95% non-shockable, Sp > 99% NSR.
5. Krasteva V, Jekova I. Shock advisory tool: Detection of life-threatening cardiac arrhythmias and shock success prediction by means of a common parameter set. *Biomed Signal Process Control.* 2007;2(1):25–33. https://www.sciencedirect.com/science/article/abs/pii/S1746809407000110 — 150 bpm rapid-VT threshold.
6. Picon A, Irusta U, Álvarez-Gila A, et al. Mixed convolutional and long short-term memory network for the detection of lethal ventricular arrhythmia. *PLOS One.* 2019;14(5):e0216756. https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0216756 — public-corpus optimism; patient-level splitting.
7. Poole JE, Gleva MJ, Birgersdotter-Green U, et al. A wearable cardioverter defibrillator with a low false alarm rate. *J Cardiovasc Electrophysiol.* 2022;33(5):831–842. https://doi.org/10.1111/jce.15417 — performance goal of 0.29 false shock alarms per patient-day.
8. Sadrawi M, Lin CH, Lin YT, et al. Arrhythmia Evaluation in Wearable ECG Devices. *Sensors.* 2017;17(11):2445. https://doi.org/10.3390/s17112445 — VF episode sensitivity and positive predictivity above 0.80 on CUDB, evaluated with ANSI/AAMI EC57.

### Comparison studies

9. Cascade Skip-Connection BiLSTM Autoencoder for CPR Artifact Removal Prior to AED Shock Advisory. *IEEE Open J Comput Soc.* 2026. https://doi.org/10.1109/ojcs.2026.3696482 — training corpus, per-rhythm reporting, 99.30% NSR specificity.
10. Enhancing the accuracy of shock advisory algorithms in AEDs during ongoing CPR using a cascade of CNNEDs. *Comput Biol Med.* 2024. https://www.sciencedirect.com/science/article/pii/S0010482524002646 — AFDB as negative source, 99.35% NSR specificity.
11. Efficient Extraction of Deep Image Features Using a CNN for Detecting VF and VT. *J Imaging.* 2023. https://doi.org/10.3390/jimaging9090190

### Method

12. Mukhoti J, Kulharia V, Sanyal A, et al. Calibrating Deep Neural Networks using Focal Loss. *NeurIPS.* 2020. https://arxiv.org/abs/2002.09437
13. Deep Neural Network Architectures for Electrocardiogram Classification: A Comprehensive Evaluation. 2026. https://arxiv.org/abs/2602.17701 — focal loss, AdamW as standard training recipe.
14. Zhao Z, et al. Personalized Deep Learning for Ventricular Arrhythmias Detection on Medical IoT Systems. 2020. https://arxiv.org/abs/2008.08060 — five-block CNN for resource-constrained detection.

### Data

15. Goldberger AL, Amaral LAN, Glass L, et al. PhysioBank, PhysioToolkit, and PhysioNet. *Circulation.* 2000;101(23):e215–e220.
16. CUDB — https://physionet.org/content/cudb/1.0.0/
17. VFDB — https://physionet.org/content/vfdb/1.0.0/ · annotation key: https://archive.physionet.org/physiobank/database/vfdb/annotations.shtml
18. NSRDB — https://physionet.org/content/nsrdb/1.0.0/
19. Fantasia — https://physionet.org/content/fantasia/1.0.0/
20. STDB — https://physionet.org/content/stdb/1.0.0/
21. EDB — https://physionet.org/content/edb/1.0.0/
22. Icentia11k — https://physionet.org/content/icentia11k-continuous-ecg/1.0/
23. LTAFDB — https://physionet.org/content/ltafdb/1.0.0/
24. NSTDB — https://physionet.org/content/nstdb/1.0.0/

### Filters

25. Kligfield P, Gettes LS, Bailey JJ, et al. Recommendations for the standardization and interpretation of the electrocardiogram: part I. *Circulation.* 2007;115(10):1306–1324. https://doi.org/10.1161/CIRCULATIONAHA.106.180200 — low-frequency cutoff 0.05 Hz, or up to 0.67 Hz for linear digital filters with zero phase distortion.
