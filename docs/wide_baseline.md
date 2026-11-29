# The wide-baseline model: is the patient's own beat already wide?

Status (29 November 2026): research done and pass bars fixed, before any data
is built or any model trained; data downloaded (PTB-XL, PTB-XL+, Chapman val);
the builder (`data/wide_templates.py`), the model (`models/wide_baseline.py`)
and the trainer with bars W and X (`train/train_wide_baseline.py`); trained,
bars W and X passed, adopted (results below). In the decision layer:
`set_baseline` once per patch; a wide baseline sends the SVT alert as "WCT,
possible VT", critical (`docs/alerts.md`). Next: the port.

## How to run

```
python -m munji_ai.data.chapman_fetch                     # Chapman val signals (after the headers)
python -m munji_ai.data.wide_templates --workers 4        # templates; PTB-XL fold 10 never read
python -m munji_ai.train.train_wide_baseline              # train, bars W and X; exit 0 pass, 2 fail
```

## Why it is needed

A WCT is a tachycardia with a wide QRS; among its causes are SVT with a
bundle branch block that was already there and a ventricular paced rhythm,
and a wide tachycardia is treated as VT until proven otherwise (PMC7675136,
PMC1860954). The template comparator judges each beat against the patient's
own beat, so in a patient whose own beat is already wide (BBB, paced), an SVT
keeps that wide shape: the comparator calls it alike, and the SVT path would
name it SVT although by width it is a WCT.

The fix: know from the patch-on template, automatically, whether the
patient's own beat is wide. Then an SVT alert in that patient becomes "WCT,
possible VT" at the emergency level. No question to the patient or the doctor
(decided 28 November: detection must be automatic).

A beat that widens only at a fast rate (rate-related aberrancy) is not this
model's job: its beats are unlike the narrow template, and the comparator
already alerts on it as a WCT.

## Clinical facts the model rests on

- Complete LBBB and complete RBBB: QRS 120 ms or more in adults;
  incomplete: 110 to 119 ms (AHA/ACCF/HRS 2009, Part III, Surawicz et al.).
- QRS duration is a global measure, from the earliest onset to the latest
  offset over all leads; one lead reads it shorter, and the QRS is wider in
  the precordial leads than in the limb leads (same statement). In one
  method comparison, lead I differed from the global QRS by 14.2 ms on
  average, 95% limits +-35.6 ms. So the truth comes from 12-lead
  measurements, and the model learns from them; one lead cannot be measured
  with a 120 ms ruler.
- BBB rises with age: 3.4% over 65 (PMC4531556); pacemakers over 1 in 50 at
  75 and over (Open Heart 2014).
- From one lead, a CNN on PTB-XL found complete LBBB with AUC 99.56% and
  complete RBBB 98.94% (lead I alone); with lead I and V5, 99.72% and 99.24%;
  non-specific conduction delay (IVCD) only 68.41% and 68.94% (Saglietto et
  al. 2024). So complete BBB is within reach of one lead; IVCD is not.

## Data

| Set | What | Truth | Use |
|---|---|---|---|
| PTB-XL (Wagner et al. 2020) | 21,799 12-lead ECGs, 10 s, 500 Hz, Germany; up to two cardiologists | SCP statements: CLBBB, CRBBB, IVCD, ILBBB, IRBBB, WPW, PACE (pacemaker) | Folds 1 to 8 train (fit and tune by patient), fold 9 the bars, fold 10 never read until the end-to-end test (the authors' recommended split) |
| PTB-XL+ (Strodthoff et al. 2023) | The same records' features from GE 12SL and Glasgow Uni-G | The global QRS duration of each record (12SL, from the median beat over 12 leads) | The width truth |
| Chapman-Shaoxing-Ningbo (Zheng et al. 2020, 2022) | 45,152 12-lead ECGs, 10 s, 500 Hz, China; one physician labels, a second validates | RBBB, LBBB and other conditions | External check, a different country and device: only patients our split puts in val; test patients never read |

**Lead:** V5, the standard lead nearest CM5 (the patch is a bipolar lead
with its positive electrode at V5). Resampled to 250 Hz and filtered as every
MUNJI source.

**Input:** the template as the app makes it at patch-on, the wide window
(0.30 s before R to 0.50 s after, 201 samples), scaled by its own size. A
10 s record gives one template.

## The model (recommendation, ours)

A small 1D CNN on the template, one output: P(wide), under 100k parameters
like the comparator. Augmentation keeps width: size, polarity, a random
5-tap filter (another lead angle), noise; never a time stretch, which would
change the label. Threshold on tune (a 20% patient split of folds 1 to 8):
the highest that keeps 95% of wide templates (global QRS 120 ms or more)
called wide. Sensitivity first, because the two errors cost differently:
- a wide baseline missed: an SVT in that patient is named SVT, not "WCT,
  possible VT" (under-triage of a possible VT);
- a narrow baseline called wide: that patient's SVT alerts go out as WCT
  emergencies (over-triage, the side the standard takes for a wide
  tachycardia).

## Pass bars (fixed 29 November, before any data was built)

**W. PTB-XL fold 9** (patients never trained or tuned on)
1. Wide, global QRS 120 ms or more (12SL): sensitivity **90% or more**.
2. Narrow, global QRS under 110 ms: specificity **95% or more**.
3. Complete LBBB and complete RBBB (cardiologists): sensitivity **95% or
   more** each. Basis: the single-lead AUCs above.
4. Reported, no bar: incomplete (110 to 119 ms), IVCD (known weak from one
   lead), PACE and WPW (too few in one fold for a firm number), each with its
   95% interval by patient.

**X. Chapman, val patients** (external)
- Normal ECGs (codes only sinus rhythm, sinus bradycardia, sinus
  tachycardia or sinus irregularity) called narrow: **90% or more**.
- Reported, no bar: the LBBB, RBBB, IVB, WPW and pre-excitation codes called
  wide.

Amended 29 November, before any data was built: the first version also asked
for 90% of Chapman's LBBB and RBBB called wide. Chapman's code list
(ConditionNames_SNOMED-CT.csv) gives LBBB's code (164909002) to the left
anterior and posterior fascicular blocks as well, which are narrow, and one
code (59118001) to complete and incomplete RBBB; neither code says whether the
QRS is wide, so neither can carry a sensitivity bar. Sensitivity is judged on
PTB-XL, where the width is measured.

If W or X fails, the model is not used, and the result is written down; the
bars are not moved.

## Results (29 November 2026): bars W and X passed; adopted

Data: PTB-XL 19,601 records read (fold 10 never read), 19,431 with a template
(92.8% the app's own, the rest the matching median); train 17,263 (1,679 wide,
1,137 at 110 to 119 ms, 14,447 narrow), fold 9 2,168 from 1,934 patients.
Chapman val 6,838 read, 6,493 with a template (2,920 normal). Model 56,617
parameters; epoch 27 kept (tune AUROC 0.991), threshold 0.566.

| Bar W, PTB-XL fold 9 | Result | Line |
|---|---|---|
| Wide (global QRS 120 ms or more) called wide | 94.63% (91.5-97.5), n 205 | 90%: PASS |
| Narrow (under 110 ms) called narrow | 96.40% (95.5-97.3), n 1,831 | 95%: PASS |
| Complete LBBB called wide | 98.15% (93.9-100), n 54 | 95%: PASS |
| Complete RBBB called wide | 96.30% (90.4-100), n 54 | 95%: PASS |
| AUROC, wide against narrow | 0.986 | |

Reported (no bar): 110 to 119 ms called wide 56.1%; paced (PACE) 92.3%, n 26;
pacemaker pattern 92.0%, n 25; IVCD 44.2%, n 77 (weak from one lead, as
expected); incomplete RBBB 31.3%; incomplete LBBB 85.7%, n 7; WPW 57.1%, n 7;
left anterior fascicular block 35.0%, n 163, and posterior 72.2%, n 18
(narrow by definition: these patients' SVT alerts would go out as WCT,
over-triage).

| Bar X, Chapman val | Result | Line |
|---|---|---|
| Normal ECGs called narrow | 98.42% (98.0-98.8), n 2,920 | 90%: PASS |

Reported: RBBB code called wide 88.8% (complete and incomplete mixed), LBBB
code 75.9% (with fascicular blocks), IVB 27.2%, WPW 55.6%, n 9.

Decision (29 November): adopted. The app runs it once on each patch-on
template; a wide result makes that patient's SVT alerts "WCT, possible VT",
emergency.

## Known limits

- CM5 is close to V5, not the same lead; amplitude and shape differ. The
  augmentation and the patch's own data, when it comes, are the answer.
- Intermittent or rate-responsive pacing: a template made from the patient's
  own narrow beats, and paced beats later, look unlike it; at over 100 bpm for
  30 s the comparator would alert "WCT, possible VT". A ventricular paced
  rhythm is a cause of WCT by definition; the alert is kept, as a known
  alert path (`docs/alerts.md`).
- IVCD and incomplete BBB near 120 ms: one lead cannot tell them well.

## Sources

- Surawicz et al., AHA/ACCF/HRS recommendations, Part III (2009):
  https://hrsonline.org/documents/interpretation-electrocardiogram-part-iii-intraventricular-conduction-disturbancespdf/download
- Global and single-lead QRS, a method comparison ("Measuring the QRS: how hard can it be?"):
  https://touchcardio.com/arrhythmia/journal-articles/74-measuring-the-qrs-how-hard-can-it-be-a-method-comparison-study/
- Wide QRS tachycardias, causes and the VT default: https://pmc.ncbi.nlm.nih.gov/articles/PMC7675136
- All WCT as VT (Heart 2006): https://pmc.ncbi.nlm.nih.gov/articles/PMC1860954
- Saglietto et al. 2024, single lead against 12 leads on PTB-XL:
  https://frontiersin.org/articles/10.3389/fcvm.2024.1327179/full
- PTB-XL: https://physionet.org/content/ptb-xl/1.0.3/
- PTB-XL+: https://doi.org/10.13026/g6h6-7g88 and https://www.nature.com/articles/s41597-023-02153-8
- Chapman-Shaoxing-Ningbo: https://physionet.org/content/ecg-arrhythmia/1.0.0/
- BBB by age: https://pmc.ncbi.nlm.nih.gov/articles/PMC4531556
- Pacemakers in an ageing population (Open Heart 2014): https://pmc.ncbi.nlm.nih.gov/articles/4265147/
