# Quality gate: Model Card

| | |
|---|---|
| **Model** | `munji_ai/models/quality_gate.py` |
| **Task** | Decide whether a 5-second window of single-lead ECG holds readable QRS structure (usable) or not (unusable) |
| **Version** | 1.0 · December 2026 (checkpoint epoch 21) |
| **Repository** | `github.com/furatsafa2001/munji_ai` |
| **Author** | Furat, AI team |
| **Organisation** | مؤسسة عبدالرحمن المعشي لهندسة البرمجيات (Abdulrahman Al-Maashi Software Engineering Est.) |

---

## 0. Pipeline at a glance

![End-to-end pipeline](pipeline_en.png)

---

## 1. Purpose and scope

The gate is the first model in the pipeline. For each 5-second window it gives one number, P(usable): the probability that the window carries QRS complexes clean enough to analyse. It raises no alert itself. Its two possible mistakes cost different things:

- **Refusing usable signal** blinds the models after it for that stretch, and a cardiac event inside it can go unseen.
- **Passing noise** hands it to the models after it, and they can raise a false alert from it.

Different stages need different amounts of quality, so they read the same P(usable) at different lines (§6):

| Line | Value | Read by |
|---|---|---|
| morphology | 0.90 | the beat model: a 20 s window is analysed when the mean P(usable) of its four 5 s windows reaches 0.90 |
| rhythm | 0.60 | the rate rules: a 40 s window counts when the mean P(usable) of its eight 5 s windows reaches 0.60 |

**What the gate does not do.**
- It does not silence VF/VT. Ventricular fibrillation looks like noise (the gate refuses about 60% of real VF windows, §7.4), so ShockableNet runs whatever the gate says; only lead-off silences it (`decision_layer`, `gate_shockable_on_quality = False`).
- It does not detect lead-off. The electrodes do (MAX30003 lead check).
- It does not judge signal size. Every window is normalised before the gate sees it (§3), so a signal 100 times too large looks the same as a normal one. Size checks are rules elsewhere: the EC13 floor in the rate engine, the small-signal notice, and the template comparator's size check.

---

## 2. Data

### 2.1 Sources

The labels are not human judgements. Windows from public recordings ("carriers") are mixed with real recorded noise at a chosen signal-to-noise ratio (SNR), so each label follows from the SNR by construction.

| Database | Role here | Why it is here |
|---|---|---|
| NSRDB | carrier | healthy sinus rhythm |
| SVDB | carrier | supraventricular ectopy, so ectopic beats are not learnt as noise |
| LTAFDB | carrier | atrial fibrillation: irregular by definition; a gate trained on sinus rhythm alone learns "irregular = noise" |
| CUDB | carrier | ventricular tachycardia and fibrillation: wide or chaotic complexes that must not be called noise |
| VFDB | carrier | as CUDB |
| NSTDB | noise library | three recorded noises: baseline wander (`bw`), electrode motion (`em`), muscle artifact (`ma`) |

NSTDB's noise was recorded from physically active volunteers with standard ECG recorders and electrodes placed where the ECG was not visible (Moody et al. 1984).

Windows built from them, by split (`eval/model_card_facts.py`):

| Source | Train windows | Train patients | Val windows | Val patients |
|---|---|---|---|---|
| NSRDB | 900 | 15 | 180 | 3 |
| SVDB | 3,540 | 59 | 540 | 9 |
| LTAFDB | 3,360 | 56 | 840 | 14 |
| CUDB | 1,500 | 25 | 480 | 8 |
| VFDB | 1,080 | 18 | 0 | 0 |
| **All** | **10,380** | **173** | **2,040** | **34** |

After noise injection 75.7% of training windows and 76.1% of validation windows are usable, as the recipe in §2.2 predicts (30% clean, plus 70% × 17/26 of the SNR range at 3 dB or more: 75.8%). No VFDB patient fell in the validation split, so §7 has no VFDB figure and CUDB stands for ventricular arrhythmia there. NSRDB has only 3 validation patients.

### 2.2 Labels

For each carrier window:
1. 30% are kept clean and labelled `usable`.
2. The other 70% get one NSTDB noise, picked at random, at an SNR drawn uniformly from −6 to 20 dB (RMS of the clean window against RMS of the noise segment, from a random offset).
3. The label follows from that SNR: **usable** at 3 dB or more, **unusable** below.

The range −6 to 20 dB replaced an earlier 0 to 24 dB, under which only about 8% of windows were unusable, too few to learn the reject decision.

**Two classes, not three.** The first design had `good` (12 dB or more), `qrs_only` (3 to 12 dB) and `unusable`. The 12 dB line cut through a continuum; merging the first two raised accuracy from 0.66 to 0.92 on the same data. The detail the third class carried comes back as the continuous P(usable), read at a strict line for morphology and a loose one for timing (§6).

### 2.3 Windows and splits

| Parameter | Value |
|---|---|
| Window | 5.0 s (1,250 samples at 250 Hz), stride 5.0 s |
| Per patient | up to 60 windows from up to 6 records |
| Split | 70 / 15 / 15 by **patient**, seed 20260817; a leak check stops the build on any overlap |

No number in this card comes from the test split; it is kept for the one end-to-end test of all models.

---

## 3. Preprocessing

All inputs pass through `munji_ai/data/preprocess.py`.

1. **Resample to 250 Hz.** The carriers are recorded at 128 Hz (NSRDB, SVDB, LTAFDB) and 250 Hz (CUDB, VFDB); the patch records at 250 Hz.
2. **Band-pass 0.5 to 40 Hz**, 4th-order Butterworth, zero-phase. The patch's MAX30003 also filters on chip; that it matches this band is still to be checked (§8).
3. **Notch** at 50 Hz (Q 30), zero-phase. The app notches at 60 Hz, the Saudi grid; inside the model band the two differ by under 0.06 dB (`config.DEVICE_MAINS_HZ`, `tests/test_device_notch.py`).
4. **Noise injection** (training data only, §2.2).
5. **Robust normalisation, per 5 s window:** subtract the median, divide by the interquartile range / 1.349. A single motion spike barely moves this scale, which is the point; the cost is that the gate cannot see absolute size (§8).

In the app the band-pass and the notch are the same response, run on the stream (`munji_ai/inference/pipeline.py`, `app_model_path`): forward over the samples as they come, and each 0.5 s block filtered back once the 4 s after it have arrived. A sample is final 4 to 4.5 s after it arrives, so each 5 s piece is scored that long after its last sample (§7.5).

---

## 4. Architecture

### 4.1 Layer by layer

| Stage | Layer | Output shape | Parameters |
|---|---|---|---|
| Input | normalised window | 1 × 1250 | |
| ConvBlock 1 | Conv1d 1→16, k 7, dilation 1 · BatchNorm · GELU · MaxPool 2 · Dropout 0.1 | 16 × 625 | 144 |
| ConvBlock 2 | Conv1d 16→32, k 7, dilation 1 · same | 32 × 312 | 3,648 |
| ConvBlock 3 | Conv1d 32→64, k 7, dilation 2 · same | 64 × 156 | 14,464 |
| ConvBlock 4 | Conv1d 64→96, k 7, dilation 4 · same | 96 × 78 | 43,200 |
| ConvBlock 5 | Conv1d 96→128, k 7, dilation 8 · same | 128 × 39 | 86,272 |
| Global pooling | concat[ mean over time, max over time ] | 256 | |
| Head | Linear 256→64 · GELU · Dropout 0.1 | 64 | 16,448 |
| Output | Linear 64→2 (usable, unusable) | 2 | 130 |
| **Total** | | | **164,306** |

### 4.2 Design rationale

- **Why a CNN and not features.** The first gate was 10 hand-made signal quality features. They are numbers over the whole window, so a low kurtosis reads the same whether the QRS is buried in noise or genuinely broad, which is what VT looks like. That baseline rejected clean VT as noise. A convolutional stack sees the waveform in time and can tell chaos from a broad regular pattern.
- **Dilation instead of depth.** Dilation grows from block 3 (1, 1, 2, 4, 8), so the last block sees across several beats: whether a pattern repeats is what separates a regular rhythm from noise.
- **Mean and max pooling together.** Mean describes the window's general character; max says whether any strong transient exists at all. A quiet window can still hold one decisive artifact, and the reverse.
- **Small on purpose.** It runs every 5 s on a phone beside the other models: 164,306 parameters, 687 kB as TFLite float32, under 1 ms per window.

---

## 5. Training

| | |
|---|---|
| Loss | cross-entropy with inverse-frequency class weights, label smoothing 0.05, and a penalty of 1.5 on refusing a usable window |
| Optimiser | AdamW, learning rate 3 × 10⁻³, weight decay 10⁻⁴, OneCycle schedule |
| Batch, epochs | 128; up to 30 epochs, patience 8; gradient clipping at norm 1.0 |
| Selection | best validation macro F1, **only among epochs whose rhythm rejection bias stays within 1.05 × 1.34** |
| Chosen | epoch 21, validation macro F1 0.952 (at P(usable) 0.5) |

**The false-reject penalty** encodes that the two mistakes are not equal (§1). It is modest on purpose: at 3.0 the model stopped refusing anything, a gate that gates nothing.

**Rhythm rejection bias** is the ratio of the refusal rate on arrhythmic carriers (SVDB, LTAFDB, CUDB, VFDB) to the refusal rate on sinus rhythm (NSRDB). A gate can score well while refusing exactly the arrhythmias the device exists to catch; this constraint stops such an epoch from being chosen. 1.34 is the bias of the feature baseline (macro F1 0.835) the CNN replaced.

---

## 6. Operating points

| | |
|---|---|
| `GATE_MIN_P["morphology"]` | 0.90: the beat model needs clean morphology |
| `GATE_MIN_P["rhythm"]` | 0.60: the rate rules need only beat timing |
| `GATE_COMBINER` | `mean`: a longer window takes the mean P(usable) of its 5 s windows |

**Why the mean.** Measured on 3,906 beat validation windows (an earlier beat validation set) with this gate:

| Combiner at 0.90 | Windows kept | F1 of the beat model on kept windows | on refused windows |
|---|---|---|---|
| mean | 97.6% | 0.846 | 0.820 |
| min | 87.5% | 0.843 | 0.859 |

Under the mean, refused windows are worse than kept ones, which is what a gate is for. Under the minimum they are better: one bad second refuses nineteen good ones and throws away windows the beat model handled well, at 12.5% of coverage.

On the current beat validation split (19,007 windows, beat model v3) the mean at 0.90 passes 98.1% of windows; macro F1 of the beat model is 0.908 on passed windows and 0.624 on refused ones (`eval/gate_beat_windows.py`).

**Scored as the app runs it.** The app normalises each 5 s piece by itself, as the gate learnt. The beat-path evaluations before December 2026 cut the 20 s window, normalised as a whole, into four pieces and did not normalise them again. On the 19,007 beat validation windows the two ways decide 0.6% of windows differently at 0.90 and none at 0.60, and the median difference in a window's mean P(usable) is 0.001 (`eval/gate_beat_windows.py`). The figures in this card stand.

---

## 7. Results

All figures are on the validation split unless said otherwise. None comes from the test split.

### 7.1 At each line

Single 5 s windows, the whole validation split: 1,553 usable and 487 unusable windows from 34 patients (`eval/model_card_facts.py`; `exports/quality_gate.json` shows PyTorch and TFLite give the same):

| Line | Usable windows passed | Unusable windows refused |
|---|---|---|
| 0.50 (the line the selection score used; the app does not use it) | 97.4% | 93.8% |
| rhythm, 0.60 | 96.6% | 95.5% |
| morphology, 0.90 | 87.3% | 99.4% |

The first targets (`docs/model1_quality_gate.md`) were 95% or more of usable windows passed and 90% or more of unusable windows refused. The rhythm line meets both. The morphology line is strict on purpose and passes 87.3%; a 20 s beat window takes the mean of four, which keeps 97.6% of them (§6).

The median P(usable) is 0.922 on usable windows and 0.012 on unusable ones. The usable median sits only a little above the morphology line, which is why that line refuses 12.7% of usable windows, and why the beat model's windows take the mean of four (§6).

### 7.2 Per source: does it refuse arrhythmias?

| Source (val patients) | Usable windows | Passed at 0.60 | Passed at 0.90 | Unusable windows | Refused at 0.60 | Refused at 0.90 |
|---|---|---|---|---|---|---|
| NSRDB, sinus rhythm (3) | 140 | 98.6% | 87.9% | 40 | 97.5% | 100% |
| SVDB, supraventricular ectopy (9) | 416 | 98.1% | 92.3% | 124 | 95.2% | 100% |
| LTAFDB, AF (14) | 627 | 97.6% | 91.5% | 213 | 94.4% | 98.6% |
| CUDB, VT and VF (8) | 370 | 92.4% | 74.3% | 110 | 97.3% | 100% |

- **AF and supraventricular ectopy are not refused as noise.** LTAFDB and SVDB pass as often as sinus rhythm at the rhythm line, and more often at the strict line.
- **CUDB loses the most.** At 0.60 the gate refuses 7.6% of CUDB's usable windows against 1.4% of NSRDB's; at 0.90, 25.7% against 12.1%. CUDB records hold VT and VF, and the gate refuses about 60% of VF windows (§7.4). That is the likely cause, but this run does not split CUDB by rhythm. ShockableNet does not wait for the gate, so VF/VT detection loses nothing; the rate rules and the beat model lose more windows on such a patient.
- **Noise passed** is highest on LTAFDB: 5.6% of its unusable windows pass the rhythm line.

### 7.3 Per patient

Each validation patient's own rates. Usable: all 34 patients have 10 or more usable windows. Unusable: 30 patients have 10 or more, each 12 to 21, so one window moves a patient's rate by 5 to 8 points.

Usable windows passed, per patient (34 patients):

| Line | Median | 10th percentile | Lowest three |
|---|---|---|---|
| 0.50 | 97.8% | 95.2% | cudb:cu21 88%, cudb:cu06 88%, cudb:cu04 94% |
| 0.60 | 96.9% | 94.5% | cudb:cu06 83%, cudb:cu21 86%, cudb:cu29 93% |
| 0.90 | 89.8% | 78.1% | cudb:cu06 59%, cudb:cu04 60%, cudb:cu21 65% |

Unusable windows refused, per patient (30 patients):

| Line | Median | 10th percentile | Lowest three |
|---|---|---|---|
| 0.50 | 95.1% | 84.5% | svdb:860 82%, ltafdb:13 83%, ltafdb:51 83% |
| 0.60 | 100% | 88.0% | svdb:860 82%, ltafdb:51 83%, ltafdb:60 86% |
| 0.90 | 100% | 99.4% | ltafdb:03 93%, ltafdb:21 94%, ltafdb:51 94% |

The patients whose usable signal is refused most are all CUDB, as in §7.2. The patients whose noise passes most are SVDB and LTAFDB; at the rhythm line the worst passes 3 of its 17 unusable windows (svdb:860).

### 7.4 On real signal, beyond the synthetic labels

These come from the evaluations of the models that read the gate. They test the gate on real recordings, where the noise is not NSTDB's.

| Check | Result | Source |
|---|---|---|
| Ventricular tachycardia (CUDB, VFDB, 46 episodes) | the gate passed 95% of windows inside VT of 30 s or more and 96% inside shorter VT. These databases are also gate carriers, so this is not a held-out figure | `eval_beats_model --part vt`, 22 Nov 2026 |
| Icentia11k daily life, 60 patients not used before (rate rules) | the gate held back 0.1% of rate windows; it was not the cause of the false rate alerts (86% come from beats the detector missed) | `experiments/rate_gate_eval.py`, `rate_alert_why.py` |
| Icentia11k validation, 889 h (template comparator) | after the comparator's size check, 0.30 false WCT alerts per 24 h remain in noise the gate passed, from 3 patients | `docs/template_comparator.md` |
| NSRDB, 18 healthy subjects, rate engine run without the gate (an upper bound) | 38 of 39 false rate alerts came from one hour of motion artifact, up to 10 mV, in record 16272: real artifact the gate has to face. How much of that hour the gate refuses is not reported separately | `docs/small_qrs.md` |
| Tremor (real Parkinsonian tremor recordings, PhysioNet tremordb, also played 1.5 and 2 times faster, added to Icentia11k validation ECG at 24 to −6 dB) | the gate passed every window. The pictures show the QRS standing clear of the tremor waves, so passing them is right; an SNR set by RMS, as for NSTDB's broadband noise, does not say whether a narrowband tremor hides the QRS | `docs/tremor_stress.md`, bar G |
| Ventricular fibrillation (real VF) | the gate refuses about 60% of VF windows: VF looks like poor signal. This is why it never silences ShockableNet | `docs/tremor_stress.md` |
| Beat windows (beat validation split, 19,007 windows, beat model v3) | at 0.90 the gate refuses 1.9% of windows. They hold 2.0% of the beats and 3.5% of the beats the model misses; of the 103 windows with 3 or more missed beats it refuses 6. What it does catch is windows where beat labels go wrong: PVC F1 0.21 in refused windows, 0.92 in passed ones. INCART loses the most, 19.8% of its windows | `eval/gate_beat_windows.py` |
| The noisy stretch of ltafdb:56 (from 40,880 s) where the beat model misses 6 beats in a window | P(usable) 0.935: passed | `eval/gate_beat_windows.py` |
| Icentia11k daily life, 43 validation patients, 148 h of records the beat cache did not read | refused 4.0% of beat windows | `docs/beat_rules_icentia.md` |
| The template comparator's bar C data, each 5 s piece normalised by itself as the app runs it (Icentia11k validation: 40 patients, 139.8 h; and 255 patients, 889 h) | the gate's decision changed in 1.02% and 0.85% of 20 s windows; the comparator's alerts were the same both ways (0 and 11), and bar C passes both ways. The comparator's figures stand | `experiments/gate_norm_comparator.py` |

### 7.5 On the phone

`exports/quality_gate.tflite` agrees with PyTorch on all 2,040 validation windows: largest probability difference 1.13 × 10⁻⁶, no window crossing 0.90 or 0.60 differently (`exports/quality_gate.json`).

From the raw signal: `exports/beat_path_raw_golden.json` (`munji_ai/export/raw_golden.py`) follows six 70 s signals through the app's path: the app's filter (§3; `StreamFilter` runs it as a port does) and each 5 s piece normalised by itself. The comparison of TFLite with PyTorch on these six signals is still to run (`python -m munji_ai.export.raw_golden --tflite`). The gate was trained and measured on the training filter; on real recordings with the app's filter it is measured with the end-to-end reference, still to come.

---

## 8. Known limitations

- **It sees shape, not size.** Normalisation removes absolute amplitude, so noise many times larger than any heartbeat can pass if its shape looks like ECG. Seen on Icentia11k (p00327): false WCT alerts before the comparator's size check. Size is checked by rules: the EC13 floor (0.15 mV), the small-signal notice (QRS under 0.5 mV), the comparator's size check. There is no single size check before every model yet.
- **Trained on synthetic noise.** The labels come from NSTDB noise added to public recordings. Real patch noise (hydrogel drying over days of wear, a patch half off, movement of an elderly patient) is not in the training data, and no recording from the MUNJI patch exists yet.
- **The chip's own filters are not settled.** The MAX30003 has a digital high-pass at 0.5 Hz, which can be turned off, and an analog high-pass set by a capacitor: about 0.35 Hz with the reference design's 1 µF; the patch's own value is not yet known. Its effect on the gate is not measured; at that setting RhythmNet's alerts changed (`experiments/filter_window_eval.py`). The recommendation is 0.05 Hz or lower (AHA/ACC/HRS, Kligfield et al. 2007); this is with the hardware engineer.
- **"Clean" means clean by the carrier's own standard.** The 30% of windows kept clean are labelled usable whatever artifact the original recording already had.
- **Narrowband noise.** The SNR label fits broadband noise; for tremor it does not say whether the QRS is hidden (§7.4).
- **Beats lost in noise get through.** The gate passes most beat windows where the beat model misses beats (it refuses 6 of 103 windows with 3 or more missed beats, §7.4), so those misses reach the rules.
- **The strict line refuses usable signal.** At 0.90, 12.7% of single usable 5 s windows are refused (§7.1); for the beat model's 20 s windows the mean of four keeps 97.6% (§6). The rate rules use 0.60.
- **Patients with ventricular arrhythmia lose the most signal.** On validation the strict line refuses 25.7% of CUDB's usable windows and the rhythm line 7.6% (§7.2); the three patients with the most refused usable windows are all CUDB (§7.3). VF/VT detection does not depend on the gate.
- **Small validation for some sources:** NSRDB has 3 validation patients and VFDB none (§2.1).
- **Lead-off is not its job.** A detached electrode is reported by the lead check and the "check the patch" notice.
- **Long poor signal** pauses the rate, AF, WCT and SVT alerts; the poor_signal notice tells the patient (the gate refused more than 2/3 of the rate windows in 30 s, after Philips ST/AR "Cannot Analyze ECG"). Pause, asystole and VF/VT keep running.
- **Not a clinical judgement.** P(usable) says whether the signal can be read, not whether the heart is well.

---

## 9. Files

| Path | Role |
|---|---|
| `munji_ai/models/quality_gate.py` | Model, loss, class weights |
| `munji_ai/train/train_quality.py` | Training with the bias constraint |
| `munji_ai/data/augment.py` | NSTDB noise mixing and the SNR label |
| `munji_ai/data/windows.py` | Window extraction, cache, config fingerprint |
| `munji_ai/eval/model_card_facts.py` | The numbers in §2.1 and §7.1 to §7.3 |
| `munji_ai/export/export_tflite.py` | TFLite export and parity check |
| `exports/quality_gate.tflite`, `.json`, `_golden.json` | What the app runs, its contract, and its test vectors |
| `munji_ai/export/raw_golden.py`, `exports/beat_path_raw_golden.json` | §7.5: the app's path from the raw signal |
| `munji_ai/eval/gate_beat_windows.py` | §6, §7.4: the gate on beat windows |
| `experiments/gate_norm_comparator.py` | §7.4: the comparator's data, normalised as the app runs it |
| `munji_ai/config.py` | `QUALITY_CLASSES`, `GATE_MIN_P`, `GATE_COMBINER`, `NOISE_SNR_DB_RANGE` |

---

## 10. References

1. Moody GB, Muldrow WE, Mark RG. A noise stress test for arrhythmia detectors. *Computers in Cardiology.* 1984;11:381–384. NSTDB: https://physionet.org/content/nstdb/1.0.0/
2. Goldberger AL, Amaral LAN, Glass L, et al. PhysioBank, PhysioToolkit, and PhysioNet. *Circulation.* 2000;101(23):e215–e220.
3. NSRDB: https://physionet.org/content/nsrdb/1.0.0/
4. SVDB: https://physionet.org/content/svdb/1.0.0/
5. LTAFDB: https://physionet.org/content/ltafdb/1.0.0/
6. CUDB: https://physionet.org/content/cudb/1.0.0/
7. VFDB: https://physionet.org/content/vfdb/1.0.0/
8. Kligfield P, Gettes LS, Bailey JJ, et al. Recommendations for the standardization and interpretation of the electrocardiogram: part I. *Circulation.* 2007;115(10):1306–1324. https://doi.org/10.1161/CIRCULATIONAHA.106.180200 — low-frequency cutoff 0.05 Hz, or up to 0.67 Hz for linear digital filters with zero phase distortion.
