# Beat model (beat segmenter v3): Model Card

| | |
|---|---|
| **Model** | `munji_ai/models/beat_segmenter.py` |
| **Task** | Find every heartbeat in 20-second windows of single-lead ECG and label it normal (N), premature atrial (PAC) or premature ventricular (PVC) |
| **Version** | v3 · adopted 25 November 2026 (checkpoint epoch 10) |
| **Repository** | MUNJI AI team |
| **Author** | MUNJI AI team |
| **Organisation** | مؤسسة عبدالرحمن المعشي لهندسة البرمجيات (Abdulrahman Al-Maashi Software Engineering Est.) |

---

## 0. Pipeline at a glance

![End-to-end pipeline](pipeline_en.png)

---

## 1. Purpose and scope

The model labels every sample of a 20 s window as background, N, PAC or PVC. Each labelled region is one beat. It needs no R-peak detector: a detector that fails under motion takes everything after it down, while a segmentation model degrades a beat at a time (Kraft and Rumm 2026, the design this follows).

**What reads its beats.**

| Use | Rule | Reaches |
|---|---|---|
| PVC burden | share of beats that are PVCs, per hour and per day (AHA/ACC/HRS 2017 and EHRA 2014 tiers: 5%, 10%, 15%) | doctor's report |
| PAC count, bigeminy, trigeminy, couplets, triplets, NSVT | counts and patterns (3 cycles or more for bigeminy and trigeminy) | doctor's report |
| Second check before brady and tachycardia alerts | the rate engine's own rules run on the model's beats; a brady or tachycardia alert goes out only if they agree (`config.BEAT_CHECK`, `BEAT_CHECK_TACHY`). Pauses are not checked since 15 December 2026: the model can count a P wave or noise inside a real pause as a beat (`config.BEAT_CHECK_PAUSE`, `docs/beat_check_pause.md`) | caregiver alerts, 10 to 17.5 s later |
| Sustained VT path 2 | 80% or more PVCs over 30 s above 100 bpm | "WCT, possible VT". Fired on 0 of 11 real sustained VT (§7.6); WCT comes from the template comparator |

**What it is not for.** It is not a VT detector: inside sustained VT it calls most beats normal (§7.6). Sustained VT and WCT are caught by ShockableNet and the template comparator. It does not read P waves, ST segments or AV conduction.

---

## 2. Data

### 2.1 Sources

| Database | Native rate | Lead used | Role here | Labels |
|---|---|---|---|---|
| Icentia11k | 250 Hz | the single chest lead (modified lead I) | main source: a single-lead hydrogel chest patch like MUNJI, ambulatory, older-skewing population | automatic beat detection, then beat type by a team of 20 technologists who saw the whole recording |
| SVDB | 128 Hz | first channel | supraventricular ectopy, the best PAC coverage | beat labels |
| LTAFDB | 128 Hz | first channel | AF patients; ventricular runs (484 runs of 3+ outside the test split) | manual review of an automated analysis |
| INCART | 257 Hz | V5, the lead nearest CM5 | wide beats that are not ventricular (RBBB, WPW), which must not be called PVC; ventricular runs | automatic algorithm with manual correction |
| MITDB, DS1 only | 360 Hz | first channel | the standard benchmark's development half (de Chazal et al. 2004); 202 moved to DS1 with 201 (same subject); the 4 paced records used nowhere | beat labels |

MITDB DS2 (without 202) is kept, with the test split of the other databases, for the one end-to-end test.

### 2.2 Labels

**Classes, by ANSI/AAMI EC57.**

| MUNJI class | WFDB beat codes |
|---|---|
| N | N, L, R, e, j (normal, bundle branch block, escape) |
| PAC | A, a, J, S (supraventricular ectopic) |
| PVC | V, E (ventricular ectopic) |
| ignored | F, /, f, Q, ?, B, r, n (fusion, paced, unclassifiable, and codes outside the AAMI map) |

**Masks.** An annotation gives only the R peak, so a region is painted around it: ±50 ms for N and PAC, ±70 ms for PVC (a ventricular beat is wider; width is the feature that separates it on one lead). Ignored beats are painted ±70 ms with a code (255) that takes no part in the loss, the class weights or any score: they are real complexes, and painting them background had taught the model that a real complex is "no beat".

### 2.3 Windows and splits

| Parameter | Value |
|---|---|
| Window | 20 s (5,000 samples at 250 Hz), stride 10 s (each beat seen twice) |
| Normal-only windows | at most 150 per patient, from up to 10 records |
| Windows with a PAC or PVC | all kept, up to 600 per patient |
| Windows with a run of 3+ PVCs | always kept, outside both caps |
| Split | 70 / 15 / 15 by **patient** (hash, seed 20260817); MITDB by DS1 / DS2; a leak check stops the build on any overlap |

What the cache holds (`eval/model_card_facts.py`). Counts are windows; a window with both kinds of ectopy counts in both columns.

**Training**

| Source | Windows | Patients | With a PVC | With a PAC | With a run of 3+ PVCs |
|---|---|---|---|---|---|
| Icentia11k | 54,393 | 234 | 24,439 | 26,749 | 30 |
| INCART | 6,298 | 23 | 5,445 | 678 | 142 |
| LTAFDB | 31,305 | 56 | 18,749 | 12,315 | 1,336 |
| MITDB DS1 | 1,854 | 17 | 1,340 | 456 | 98 |
| SVDB | 7,065 | 59 | 3,848 | 4,505 | 89 |
| **All** | **100,915** | **389** | **53,821** | **44,703** | **1,695** |

**Validation**

| Source | Windows | Patients | With a PVC | With a PAC | With a run of 3+ PVCs |
|---|---|---|---|---|---|
| Icentia11k | 8,573 | 43 | 4,257 | 3,457 | 6 |
| INCART | 585 | 5 | 352 | 165 | 77 |
| LTAFDB | 8,585 | 14 | 4,369 | 4,244 | 34 |
| MITDB DS1 | 297 | 5 | 92 | 118 | 0 |
| SVDB | 967 | 9 | 769 | 323 | 21 |
| **All** | **19,007** | **76** | **9,839** | **8,307** | **138** |

- **Rich in ectopy on purpose.** Normal-only windows are capped and ectopic ones kept, so 53% of training windows hold a PVC and 44% a PAC. Precision depends on how common ectopy is: on ordinary days with few ectopic beats it can be lower than in §7. The healthy-subject check (§7.6) measures that side.
- **Runs are rare even here.** 1,695 training windows hold a run of 3+, 79% of them from LTAFDB. In validation, 77 of the 138 come from INCART's 5 patients, and one of them (patient 27) carries 87% of the validation beats inside runs.

No number in this card comes from the test split.

---

## 3. Preprocessing

1. **Resample to 250 Hz** (polyphase). The patch records at 250 Hz.
2. **Band-pass 0.5 to 40 Hz**, 4th-order Butterworth, zero-phase. The MAX30003 also filters on chip; that it matches this band is still to be checked (§8).
3. **Notch** at 50 Hz (Q 30), zero-phase. The app notches at 60 Hz, the Saudi grid; inside the model band the two differ by under 0.06 dB (`tests/test_device_notch.py`).
4. **Robust normalisation per 20 s window:** subtract the median, divide by the interquartile range / 1.349.
5. **Inside the model:** a second input channel, the first difference of the signal divided by its largest absolute value, so neither channel dominates by size. Rate of change is what separates a narrow complex from a wide one.

**On the phone the filter is the training filter's own response, run on the stream** (`inference/pipeline.py`, `app_model_path`): forward over the samples as they come, and each 0.5 s block filtered back once the 4 s after it have arrived, so a sample is final 4 to 4.5 s after it arrives. On a synthetic ECG it stays within 10 µV of the same filter run over the whole recording, after the first 30 s (`tests/test_windowed_path.py`). Being zero-phase, it does not move R peaks; a filter run forward only moved them by a median +8 ms (487 matched peaks). Its effect on the beat model on real recordings is measured with the end-to-end reference, still to come.

---

## 4. Architecture

A 1D U-Net with a ConvNeXt V2 encoder, after Kraft and Rumm (2026).

| Stage | Layers | Output (channels × samples) | Parameters |
|---|---|---|---|
| Input | signal + scaled first difference | 2 × 5000 | |
| Stem | Conv1d k 4, stride 4 · LayerNorm | 24 × 1250 | 264 |
| Stage 1 | 2 ConvNeXt V2 blocks | 24 × 1250 | 10,320 |
| Down 1 | LayerNorm · Conv1d k 2, stride 2 | 48 × 625 | 2,400 |
| Stage 2 | 2 blocks | 48 × 625 | 39,072 |
| Down 2 | same | 96 × 312 | 9,408 |
| Stage 3 | 3 blocks | 96 × 312 | 227,808 |
| Down 3 | same | 128 × 156 | 24,896 |
| Stage 4 | 2 blocks | 128 × 156 | 268,032 |
| Up 1 to 3 | linear resize to the skip's length · concat skip · Conv1d k 3 · LayerNorm · GELU | 96, 48, 24 channels | 90,936 |
| Head | linear resize to 5000 · Conv1d k 3 · LayerNorm · GELU · Conv1d k 1 | 4 × 5000 | 1,900 |
| **Total** | | | **675,036** |

**ConvNeXt V2 block:** depthwise Conv1d k 7 → LayerNorm → pointwise ×4 → GELU → Global Response Normalization (GRN) → pointwise → residual. GRN normalises each channel against the others, which raises competition between channels (Woo et al. 2023); here the rare signal is the ectopic beat. After the stride-4 stem one step is 16 ms, so kernel 7 spans about 112 ms in stage 1, roughly one QRS, and more in each deeper stage.

**Resize, not fixed upsampling.** 5000 samples reduce to 1250, 625, 312, 156; 312 is not 625 / 2, so a fixed factor would shift the skip connection by a sample.

**On the phone.** 3.0 MB as TFLite float32, run once every 10 s.

---

## 5. Training

| | |
|---|---|
| Loss | weighted cross-entropy + 0.5 × soft Dice per class; ignored samples excluded from both |
| Class weights | inverse frequency, capped at 8. At a cap of 20 both ectopic classes sat at the ceiling and the model called ectopy on thin evidence (precision fell; 56% of the excess were spurious regions) |
| Optimiser | AdamW, learning rate 2 × 10⁻³, weight decay 10⁻⁴, OneCycle schedule, gradient clipping at norm 1.0 |
| Batch, epochs | 16; 15 epochs on CPU |
| Selection | validation macro F1 over the three beat classes, per beat (each annotated beat matched one to one within 150 ms) |
| Chosen | epoch 10, validation macro F1 0.897 |

**Why per beat.** Background is about 88% of samples, so a per-sample score rewards a model that finds nothing; and missing a 140 ms complex costs 35 samples of 5,000. The per-beat score asks what a clinician asks: was each beat found and named right.

**Overfitting.** After epoch 10 the training loss fell 35% (0.0988 to 0.0645 at epoch 15) while validation stayed flat (0.889 to 0.896): the start of memorising, handled by keeping epoch 10. Differences between epochs 9 and 15 are smaller than the confidence interval, so choosing epoch 10 on the validation split gives v3 a small edge that only the test split removes.

---

## 6. Post-processing (what the app runs)

1. **argmax** over the four classes, per sample.
2. **Regions narrower than 60 ms (15 samples) become background.** A real QRS spans about 100 ms; a narrow region is a patch of uncertainty. Measured on the full validation split with an earlier version of the model: 60 ms lifted beat F1 from 0.793 to 0.846 and PVC precision from 0.798 to 0.934, for 0.005 of QRS sensitivity; 80 ms gave the same F1 and lost twice as much sensitivity.
3. **One beat per remaining region**, at sample (first + end) // 2, with the region's class. Adjacent regions of one class are not merged: they sit a median 664 ms apart, the gap between two beats.
4. **Overlapping windows:** a beat within 0.15 s of the one kept before it is the same beat (`config.BEAT_DEDUP_SEC`).
5. **The gate first:** the model runs only on a window whose four 5 s gate windows have a mean P(usable) of 0.90 or more.

**Touching regions of different classes are not joined either.** Joining them before step 2 (`experiments/merge_runs_eval.py`, December 2026) brought back 290 of the 1,075 beats the model misses (§7.10), 256 of them 0.5 mV or more, but beats 150 ms or more from any label rose from 16.15 to 16.23 an hour and false PVCs from 912 to 992. It failed the bar written before the run, so the steps stay as they are.

`exports/beat_segmenter_golden.json` holds the expected masks and beats for 30 validation windows and 6 hand-made masks that test steps 2 and 3 alone.

`exports/beat_path_raw_golden.json` (`munji_ai/export/raw_golden.py`) follows six 70 s signals from the raw samples through the app's path: the app's filter (§3; `StreamFilter` runs it as a port does), the gate per 5 s, windows of 20 s every 10 s, steps 1 to 4. The comparison of the TFLite models with PyTorch on these six signals is still to run (`python -m munji_ai.export.raw_golden --tflite`).

---

## 7. Results

Validation split: 76 patients, 19,007 windows. §7.1 to §7.4 score every window, and windows overlap by half, so most beats count twice; §7.5 counts each beat once.

### 7.1 Headline

| | Sensitivity | Precision |
|---|---|---|
| QRS (any beat) | 0.996 | 0.995 |
| N | 0.988 | 0.980 |
| PAC | 0.806 | 0.831 |
| PVC | 0.833 | 0.950 |
| Macro F1 (N, PAC, PVC) | **0.897** | |

False PVCs: 0.15% of all beats.

### 7.2 How sure: 95% intervals by resampling patients (1,000 draws)

| | Value | 95% interval |
|---|---|---|
| Macro F1 | 0.897 | 0.848 to 0.935 |
| PVC sensitivity | 0.833 | 0.676 to 0.944 |
| PVC precision | 0.950 | 0.923 to 0.969 |
| PAC sensitivity | 0.806 | 0.660 to 0.920 |
| PAC precision | 0.831 | 0.739 to 0.895 |

The intervals are wide because the validation split holds 76 patients.

### 7.3 Per source and per patient

Macro F1 per source: Icentia11k 0.905, SVDB 0.868, LTAFDB 0.917, INCART 0.766 (5 patients), MITDB 0.945 (5 records).

| Per patient | Patients | Median | 10th percentile | Worst |
|---|---|---|---|---|
| PVC sensitivity (20+ PVCs) | 39 | **0.969** | 0.512 | 0.125 |
| PAC sensitivity (20+ PACs) | 33 | **0.871** | 0.512 | 0.031 |
| False PVCs per beat | 76 | 0.037% | 0.307% (90th) | 1.765% |

The usual patient gets 97% of PVCs. The pooled figure is pulled down by about 1 patient in 10. A study of the hardest patients (`eval/hard_patients.py`, 3,363 missed beats) found clear model failures in under 5% of them; the rest were barely-premature PACs that one lead cannot separate from sinus arrhythmia, long ventricular runs, early conducted beats in atrial flutter, and expert labels that disagree with themselves (the same kind of beat labelled two ways within 20 s). Without incartdb:27 alone PVC sensitivity is about 0.90; without ltafdb:47 alone PAC sensitivity is about 0.88.

### 7.4 Confusion matrix (share of each expert row)

| Expert ↓ / Model → | N | PAC | PVC | missed |
|---|---|---|---|---|
| N | 98.8% | 0.7% | 0.1% | 0.3% |
| PAC | 17.2% | 80.6% | 1.0% | 1.2% |
| PVC | 12.1% | 3.5% | 83.3% | 1.0% |

Extra beats (model beat, no expert beat): 4.7 per 1,000 beats. The main error is a premature beat called normal.

### 7.5 Beats by their neighbours

| Where the PVC sits | Beats | Patients | Caught as PVC |
|---|---|---|---|
| alone (normal neighbours) | 9,887 | 54 | 92% |
| in bigeminy | 612 | 9 | 92% |
| in trigeminy | 850 | 15 | 99% |
| in a couplet | 445 | 21 | 64% |
| in a run of 3+ | 966 | 14 | 15% |

| Pattern | Expert episodes | Patients | Caught | Of the model's, right |
|---|---|---|---|---|
| bigeminy | 98 | 9 | 87% | 98% |
| trigeminy | 127 | 14 | 97% | 98% |
| couplet | 215 | 20 | 53% | 78% |

Runs, counted as caught when the model names 3 PVCs in a row (what the NSVT rule needs): runs of 3 to 4 beats (128 beats, 13 patients) 44%; runs of 5 to 9 (67 beats, 4 patients) 60%. The sample is small: 39 short runs, so 44% has a 95% interval of about 29% to 59%.

One pattern explains the table: the model judges a beat against its neighbours. It is strong when the neighbours are normal and weak when the neighbour is another PVC.

### 7.6 Outside the validation split

| Check | Result |
|---|---|
| Sustained VT, 30 s or more (CUDB, VFDB, 11 episodes, 10 patients) | the model sees 92 of 114 beats per minute but calls 96% of them N; the WCT rule fired on 0 of 11, with 0 false WCT alerts |
| Healthy subjects (NSRDB, 18, 384 h) | 0 false WCT, NSVT, bigeminy or trigeminy; PVCs 0.01% of beats; worst hour 1.7%, under the 5% report line |
| Daily life of older patients (Icentia11k validation, 43 patients, 148 h, records the beat cache did not read; `docs/beat_rules_icentia.md`) | No WCT or NSVT, false or true. Couplets: 50 against the expert's 36, 54% of them right (3.7 false per 24 h); bigeminy 3 of 7 right; trigeminy 13 of 18. PVC share 0.61% against 0.56%; burden tier the expert's in 126 of 127 records. PACs 1.5 times the expert's count. 25 of the 32 false findings come from 3 patients |
| Wide beats that are not ventricular (whole validation records) | called PVC: MITDB 109 (LBBB) 0 of 2,492; 118 (RBBB) 1 of 2,262; INCART I70 (WPW) 1 of 1,666; I71 (WPW, AF, BBB) 5 of 1,670 |

### 7.7 Train against validation

| | Train (10,000 windows) | Validation | Gap |
|---|---|---|---|
| QRS F1 | 0.997 | 0.996 | 0.001 |
| N F1 | 0.992 | 0.984 | 0.008 |
| PVC sensitivity | 0.977 | 0.833 | 0.143 |
| PAC sensitivity | 0.963 | 0.806 | 0.157 |

Finding beats and normal beats: no overfitting. Ectopic beats: new patients get lower sensitivity, while precision holds, so the model does not add false ectopy on new patients; the burden reads low for some of them.

### 7.8 Against published work (not directly comparable)

| Study | Data | PVC Se / +P | PAC Se / +P |
|---|---|---|---|
| de Chazal et al. 2004 | MITDB DS2 | 0.777 / 0.819 | 0.759 / 0.385 |
| Kraft and Rumm 2026 | SVDB, held out | 0.897 / 0.946 | 0.797 / 0.751 |
| Kraft and Rumm 2026 | MITDB, 44 records, held out | 0.978 / 0.956 | 0.747 / 0.910 |
| **MUNJI v3, validation** | 5 databases, 76 patients | **0.833 / 0.950** | **0.806 / 0.831** |

Different data and labels. Kraft and Rumm trained on Icentia11k and their own data and tested on whole databases they did not train on; our figures are new patients of databases we trained on. The like-for-like number is MITDB DS2 in the end-to-end test.

### 7.9 On the phone

`exports/beat_segmenter.tflite` gives the same beats as PyTorch in all 19,007 validation windows (481,393 beats): largest probability difference 9.66 × 10⁻⁶, 3 of 95 million samples changed class with no effect on any beat, macro F1 0.8968 both (`exports/beat_segmenter.json`).

### 7.10 The beats it misses

Each validation beat counted once, in the window whose centre is nearest (`experiments/small_beat_probs.py`, December 2026). Size is the QRS peak to valley in mV before normalisation.

| | |
|---|---|
| Beats missed | 1,075 of 347,293 (0.31%) |
| Missed beats under 0.5 mV | 603 (56%) |
| Patients whose patch-on QRS is under 0.5 mV (10 of 76) | miss 1.64% of their beats, against 0.16% at 0.5 mV or more |
| Small missed beats the model sees (QRS probability 0.2 or more, or a region step 2 removed) | 64.2% |
| Small missed beats with a QRS probability under 0.1 | 26% |
| A movement in EDB e0112 (at 59 s) | called PAC, QRS probability 0.838 and 0.997: probability alone does not tell a movement from a beat |

Two changes after the model were measured on this and not adopted:
- **Joining touching classes** before step 2 failed its bar (§6).
- **Searching the model's probabilities inside the gap before a pause or bradycardia alert** (`experiments/prob_search_eval.py`; 300 Icentia11k patients outside the training and validation data). The version that keeps only beats alike the patient's beats next to the gap lost no true alert, but took false alerts only from 91.68 to 88.58 a day, less than the rate engine's own gap search (87.81; built, off in this release). 82% of what the model sees inside false gaps is under the EC13 floor of 0.15 mV. The version without the likeness took them to 54.50 but lost true alerts, EDB e0112's bradycardia among them.

---

## 8. Known limitations

- **Consecutive premature beats are weaker** (PVC and PAC): couplets 53% caught, short runs 44% to 60%. PVCs with normal neighbours are found 92% or more of the time.
- **Long runs and sustained VT are called N.** Do not rely on this model for a VT alert; WCT comes from the template comparator.
- **In about 1 patient in 10 the burden reads low.** Mostly barely-premature or normal-looking beats in the single lead, or inconsistent expert labels in the evaluation data.
- **PACs barely premature (under about 10%) with no visible P-wave change** cannot be told from sinus arrhythmia in one lead.
- **Atrial flutter:** early conducted beats can be called PAC. The rhythm is named by RhythmNet, not by the PAC count.
- **A clearly different premature beat inside bigeminy can be called PAC instead of PVC** (seen in one patient, ltafdb:56).
- **In noisy signal the model misses beats, and the gate passes most of those windows.** Of 103 validation windows with 3 or more missed beats the gate refuses 6; on ltafdb:56's noisy stretch P(usable) is 0.935 (`eval/gate_beat_windows.py`). Those missed beats reach the rules after the model.
- **Counts on ordinary days run high.** On 148 h of Icentia11k validation the model counts 1.5 times the experts' PACs, and about half its couplets are not in the expert labels (§7.6). The report's PAC and couplet counts carry that error.
- **Small beats are missed more.** Patients whose patch-on QRS is under 0.5 mV lose 1.64% of beats, ten times the rest, and a quarter of the small beats missed get a QRS probability under 0.1 (§7.10). Inside false pauses most of what the model sees is under the 0.15 mV floor, so no change after the model brings these beats back: the signal size is the limit.
- **A movement can get a beat's probability** (EDB e0112, §7.10). Only likeness to the patient's own beats tells them apart.
- **Labels from more leads.** LTAFDB's experts saw two leads and INCART's twelve; some differences they saw do not show in our one.
- **Wide intervals:** PVC sensitivity 0.68 to 0.94 (76 validation patients).
- **Epoch chosen on validation** gives a small edge; the end-to-end test decides.
- **No recording from the MUNJI patch yet;** CM5 is not exactly any lead in the training data.
- **The chip's own filters: decided, to be measured on the new board.** The MAX30003 has a digital high-pass at 0.5 Hz, which can be turned off, and an analog high-pass set by a capacitor: about 0.35 Hz with the reference design's 1 µF, at which RhythmNet's alerts changed (`experiments/filter_window_eval.py`). Decided 26 December 2026: the digital one off and the analog one at 0.01 Hz or lower. At 0.01 Hz the beat model's beats differ in 130 of 88,059 windows, a known limit, with EC57's counts kept (`docs/patch_filter.md`).
- **Icentia11k is CC BY-NC-SA 4.0 (non-commercial).** The client must confirm its use or obtain a licence before commercial release.
- **Not a clinical judgement.** Beat labels feed a doctor's report and a second check before rate alerts; a physician reads them.

---

## 9. Files

| Path | Role |
|---|---|
| `munji_ai/models/beat_segmenter.py` | Model, loss, class weights, `clean_mask` |
| `munji_ai/train/train_beat.py` | Training, per-beat scoring, `mask_to_events` |
| `munji_ai/data/windows.py`, `loader.py`, `registry.py` | Windows, masks, labels, sources |
| `munji_ai/eval/compare_beat.py`, `beat_fit.py`, `run_lengths.py`, `ectopy_patterns.py`, `hard_patients.py`, `eval_beats_model.py`, `gate_beat_windows.py` | §7, §8 |
| `munji_ai/eval/model_card_facts.py` | §2.3 |
| `munji_ai/rules/beat_check.py`, `decision/decision_layer.py` | What reads the beats |
| `munji_ai/export/export_tflite.py`, `exports/beat_segmenter.*` | The phone's model, its contract and test vectors |
| `munji_ai/export/raw_golden.py`, `exports/beat_path_raw_golden.json` | The app's path from the raw signal (§6) |
| `experiments/small_beat_probs.py`, `merge_runs_eval.py`, `prob_search_eval.py`, `prob_search_noise_eval.py` | §6, §7.10 |
| `munji_ai/config.py` | `BEAT_CLASSES`, `QRS_HALFWIDTH_MS`, `BEAT_MIN_REGION_MS`, `BEAT_DEDUP_SEC`, `PVC_BURDEN` |

---

## 10. References

### Method
1. Kraft D, Rumm P. Automated Detection of Normal, Atrial, and Ventricular Premature Beats from Single-Lead ECG Using Convolutional Neural Networks. *Sensors.* 2026;26(2):513. https://doi.org/10.3390/s26020513
2. Woo S, Debnath S, Hu R, et al. ConvNeXt V2: Co-designing and Scaling ConvNets with Masked Autoencoders. *CVPR.* 2023. https://arxiv.org/abs/2301.00808

### Standards and benchmark
3. ANSI/AAMI EC57. Testing and reporting performance results of cardiac rhythm and ST segment measurement algorithms.
4. de Chazal P, O'Dwyer M, Reilly RB. Automatic classification of heartbeats using ECG morphology and heartbeat interval features. *IEEE Trans Biomed Eng.* 2004;51(7):1196–1206. https://doi.org/10.1109/TBME.2004.827359

### Data
5. Goldberger AL, Amaral LAN, Glass L, et al. PhysioBank, PhysioToolkit, and PhysioNet. *Circulation.* 2000;101(23):e215–e220.
6. Tan S, Ortiz-Gagné S, Beaudoin-Gagnon N, et al. Icentia11k Single Lead Continuous Raw Electrocardiogram Dataset (version 1.0). PhysioNet. 2022. https://doi.org/10.13026/kk0v-r952
7. SVDB: https://physionet.org/content/svdb/1.0.0/
8. LTAFDB: https://physionet.org/content/ltafdb/1.0.0/
9. INCART: https://physionet.org/content/incartdb/1.0.0/
10. MITDB: https://physionet.org/content/mitdb/1.0.0/
11. Kligfield P, Gettes LS, Bailey JJ, et al. Recommendations for the standardization and interpretation of the electrocardiogram: part I. *Circulation.* 2007;115(10):1306–1324. https://doi.org/10.1161/CIRCULATIONAHA.106.180200 — low-frequency cutoff 0.05 Hz, or up to 0.67 Hz for linear digital filters with zero phase distortion.
