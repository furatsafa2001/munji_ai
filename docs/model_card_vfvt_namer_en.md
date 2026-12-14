# VF/VT namer: Model Card

| | |
|---|---|
| **Model** | `munji_ai/models/vfvt_namer.py` (runtime), fitted by `munji_ai/train/train_vfvt_namer.py` |
| **Task** | Say whether a confirmed ShockableNet alert is ventricular fibrillation (VF) or ventricular tachycardia (VT), from the 5-second windows that confirmed it |
| **Version** | 1.0 · December 2026 (exported 22 November 2026) |
| **Status** | Shadow mode: the alert says "VF/VT", and the name is kept with the ECG recording only (`config.VFVT_NAMING_ENABLED = False`) |
| **Repository** | `github.com/furatsafa2001/munji_ai` |
| **Author** | Safa Khan, AI team |
| **Organisation** | مؤسسة عبدالرحمن المعشي لهندسة البرمجيات (Abdulrahman Al-Maashi Software Engineering Est.) |

---

## 1. Purpose and scope

ShockableNet says "shockable": a ventricular rhythm that may stop the heart
pumping. The namer says which: P(VT) against VF, for each window ShockableNet
calls positive. It runs on no other window, so nothing is computed while
nothing fires.

The alert keeps one name, "VF/VT", whatever the namer says. Both need the same
response from the person beside the patient, an emergency call, so one honest
name is safer than a guess; the AHA's 2025 adult advanced life support
guidelines manage VF and pulseless VT as cardiac arrest. A name, when it is
shown, is information for the doctor and the emergency services. Until doctors'
readings of real patients agree with it, the name is not shown at all (§5).

The namer does not detect VF or VT; ShockableNet does. Slow VT (100 to 150 bpm)
is not in ShockableNet's shockable class; the decision layer's wide-complex
(WCT) alert covers it. The namer does not replace clinical judgement.

---

## 2. Why cardiologists' labels

On CUDB's and VFDB's own rhythm labels, telling VF from VT failed four ways
(AUC 0.3 to 0.6; `munji_ai/eval/vf_vt_feasibility.py` and the naming
experiments). Those labels disagree with cardiologists on which rhythm is
which: of 162 windows that the ECG Fragment Database's cardiologists call VF,
VFDB calls 60 VT (`experiments/shockable_labels_check.py`). A classifier taught
and scored on that truth cannot separate the two even where the signal does, so
the namer learns from the cardiologists' labels.

---

## 3. Data

**Labels.** PhysioNet's ECG Fragment Database (version 1.0.0) re-labels VFDB in
short fragments reviewed by cardiologists of the Almazov Centre. It splits VT
into high rate (VTHR), low rate (VTLR) and torsade de pointes (VTTdP), beside
fibrillation (VF) and ventricular flutter (VFL).

**Signal.** Our own VFDB copy, at 250 Hz. Each fragment's file name gives its
VFDB record and a second, but on a 360 Hz time base, so the true time is 1.44
times the name's. Each fragment is found by its waveform: normalised
cross-correlation of the 1 to 30 Hz band near every time its name could mean,
in both VFDB channels (`munji_ai/data/fragments.py`). 472 of 474 fragments were
found this way, median correlation 0.99. Records of the test split are skipped.

**Windows.** One 5-second window centred on each fragment, normalised as
ShockableNet's input: the namer reads the window the app already has.

| Class | Windows |
|---|---|
| VF | 162 |
| VT | 77 (high rate 58, torsade de pointes 19) |
| Ventricular flutter: scored, never learnt from | 44 |

The VF and VT windows come from 16 VFDB records.

---

## 4. Measures and model

**Ten published measures** (`munji_ai/features/vfvt.py`). VF is disorganised:
complex, high in entropy, its power spread over a band. VT repeats one complex:
periodic, its power at one frequency, a rate that can be counted.

| Measure | What it reads |
|---|---|
| `lz_complexity` | Lempel-Ziv complexity of the signal cut at its median |
| `perm_entropy` | permutation entropy, order 3, delay 2 samples |
| `spectral_entropy` | entropy of the Welch spectrum between 1 and 15 Hz |
| `dominant_hz` | frequency of that spectrum's peak |
| `concentration` | share of the 1 to 15 Hz power within 0.5 Hz of the peak |
| `periodicity` | highest autocorrelation at lags of 0.2 to 0.6 s |
| `kurtosis` | excess kurtosis |
| `skewness` | skewness |
| `zero_crossings` | share of steps where the signal changes sign |
| `bpm_signal` | median rate from the peaks of the rectified signal; missing under 3 peaks |

Lempel-Ziv complexity follows Zhang et al. (1999), permutation entropy Bandt
and Pompe (2002), and the spectral and autocorrelation measures the comparison
of Amann et al. (2005). All but the rate are read off the window standardised to
mean 0 and standard deviation 1, and the rate's peak threshold scales with the
window, so gain and offset change nothing.

**Model.** Mean imputation for a measure that cannot be read, standard scaling,
then logistic regression (C 0.1, balanced classes), fitted on every VF and VT
window:

    v_i   = x_i, or fill_i when x_i is missing
    z_i   = (v_i - mean_i) / scale_i
    P(VT) = 1 / (1 + exp(-(intercept + sum_i coef_i * z_i)))

The runtime is this arithmetic in numpy, read from `exports/vfvt_namer.json`;
the app repeats it in Dart. No PyTorch and no scikit-learn at run time.

**The name** (decision layer, `config.VFVT_NAME_ZONE = (0.1, 0.9)`). When the
alert fires, each window that confirmed it is named VF at P(VT) of 0.1 or less,
VT at 0.9 or more, and nothing in between. The alert is named only when all of
them got the same name; otherwise it stays "VF/VT".

---

## 5. Validation

Out of fold by patient (GroupKFold, 5 folds): each window is scored by a model
that never saw its patient. This is the estimate for new patients; the model
fitted on every window has no held-out score of its own.

| Candidate | AUC (95% interval) |
|---|---|
| **Ten measures, logistic regression (adopted)** | **0.946 (0.889 to 0.988)** |
| Ten measures, random forest | 0.936 (0.87 to 0.99) |
| Rate and regularity (autocorrelation) | 0.79 (0.65 to 0.91) |
| ShockableNet's own pooled features | 0.67 to 0.69 |
| Beat rule (3 PVCs in a row: VT; no beat: VF) | names 45 windows, 8 of them wrong |

`munji_ai/eval/vf_vt_cardiologist.py`; the adopted row is also recorded in
`exports/vfvt_namer.json` ("check"). The bar, set before the experiment, was an
AUC of 0.85: under it, the training script writes nothing.

**With the zone of §4**, out of fold: 81 of the 239 VF and VT windows get a
name, one of them wrong (a VT named VF), and no VF is named VT. None of the 44
flutter windows gets a name.

**The app's arithmetic.** On 283 windows the numpy runtime gives
scikit-learn's P(VT) to a largest difference of 0.0, against a bar of 10⁻⁹.
`exports/vfvt_namer_golden.json` holds 31 windows with their measures and
P(VT), for the app's own test (`tests/test_vfvt_namer.py` runs them in Python).

**Why shadow mode.** These are analytical checks on curated public data, from
16 records of one database. Whether names are ever shown is decided on real
patients: the name of every alert is kept with its ECG recording, for doctors
to read.

---

## 6. Known limitations

**Small and from one source.** 239 windows from 16 VFDB records, labelled by
the cardiologists of one centre. The interval of the AUC (0.89 to 0.99) says how
wide the estimate is.

**Not clinically validated.** Clinical validation needs the target population
and the intended use.

**Flutter gets no name.** Ventricular flutter was never learnt from; it is
scored only.

**Checked on the training filter.** The namer reads the window ShockableNet
reads. The app filters it with the training filter's own zero-phase response,
run on the stream with a 4 s look-ahead (`inference/pipeline.app_model_path`);
with it ShockableNet's alerts were the same as with the training filter
(`experiments/filter_window_eval.py`). The namer's P(VT) was not measured on it,
and the patch chip's own filters are not settled (open with the hardware
engineer).

**Not clinical judgement.** The name is information for the doctor. Every alert
should be acted on by a person.

---

## 7. Files

| Path | Role |
|---|---|
| `munji_ai/features/vfvt.py` | The ten measures, shared by the experiments and the app |
| `munji_ai/models/vfvt_namer.py` | Runtime: numpy, read from the JSON |
| `munji_ai/train/train_vfvt_namer.py` | Fit, check, export (refuses to export under AUC 0.85) |
| `munji_ai/eval/vf_vt_cardiologist.py` | The candidates compared (§5) |
| `munji_ai/data/fragments.py` | Finding the cardiologists' fragments in VFDB |
| `exports/vfvt_namer.json` | Parameters, how each measure is computed, provenance, checks |
| `exports/vfvt_namer_golden.json` | 31 windows with their measures and P(VT) |
| `munji_ai/decision/decision_layer.py` | Naming the alert: the zone, all windows agreeing, shadow mode |
| `tests/test_vfvt_namer.py` | The golden windows in Python |
| `munji_ai/config.py` | `VFVT_NAMING_ENABLED`, `VFVT_NAME_ZONE` |

---

## 8. References

1. Nemirko A, Manilo L, Tatarinova A, Alekseev B, Evdakova E. ECG Fragment Database for the Exploration of Dangerous Arrhythmia (version 1.0.0). *PhysioNet.* 2022. https://doi.org/10.13026/kpfg-xs25
2. Zhang XS, Zhu YS, Thakor NV, Wang ZZ. Detecting ventricular tachycardia and fibrillation by complexity measure. *IEEE Trans Biomed Eng.* 1999;46(5):548–555. https://doi.org/10.1109/10.759055
3. Bandt C, Pompe B. Permutation entropy: a natural complexity measure for time series. *Phys Rev Lett.* 2002;88(17):174102. https://doi.org/10.1103/PhysRevLett.88.174102
4. Amann A, Tratnig R, Unterkofler K. Reliability of old and new ventricular fibrillation detection algorithms for automated external defibrillators. *BioMed Eng OnLine.* 2005;4:60. https://doi.org/10.1186/1475-925X-4-60
5. Wigginton JG, Agarwal S, Bartos JA, et al. Part 9: Adult Advanced Life Support: 2025 American Heart Association Guidelines for Cardiopulmonary Resuscitation and Emergency Cardiovascular Care. *Circulation.* 2025;152(16 suppl 2):S538–S577. https://doi.org/10.1161/CIR.0000000000001376
6. Goldberger AL, Amaral LAN, Glass L, et al. PhysioBank, PhysioToolkit, and PhysioNet. *Circulation.* 2000;101(23):e215–e220.
7. VFDB — https://physionet.org/content/vfdb/1.0.0/
