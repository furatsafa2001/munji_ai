# The notch sign: the patient's own QRS under tremor

Status (30 November 2026): built (`munji_ai/rules/notch_sign.py`), with its
tests; the bars below fixed before any run on real data. **Off in the app
(`config.OWN_BEAT_CHECK = False`) until bars S, S2 and E pass.** Changed since
the first bar runs, each by a development check on development data only:
shape threshold 0.90, Pan-Tompkins' T-wave rule, and a two-stage hold.

## Why

The client's list (Artifact row): the AI must recognise artifact before it
analyses the ECG, to avoid false alarms such as VF, and names chest muscle
contraction among the causes. The tremor stress test found ShockableNet
calling 4 to 9 Hz Parkinsonian-type tremor VF/VT (`docs/tremor_stress.md`,
run 4, the deployed model: 32, 66 and 80 false emergency alerts per 24 h at
6, 0 and -6 dB). Retraining with tremor did not fix it without raising
false alarms on whole days (`docs/shockable_tremor.md`).

The own-beat check (`docs/own_beat_check.md`) holds a VF/VT alert while the
patient's own beats keep coming. Its first source of beats, the template
comparator on the whole signal, failed bar S: it called VF waves the
patient's own beats. This is the second source.

## The method, and where it comes from

Clinicians tell tremor pseudo-VT from real VT by the patient's own QRS
complexes showing through the artifact (Huang et al. 2006, three signs):
- "Spike" sign: spikes among the artifact waves;
- "Notch" sign: notches on the artifact waves;
- both are the normal QRS complexes, marching at the sinus rate (Knight et
  al. 1999; CMAJ 2015: "normal QRS complexes interspersed between artifact
  waves").
- (The "Sinus" sign needs a second lead; the patch has one.)

VF has no organised QRS complexes. VF waves and tremor are slow, a QRS is
sharp:
- VF on the surface ECG: dominant frequency about 4 to 7 Hz (5.25 +/- 0.64 Hz;
  Clayton et al. 1995: 4.1 to 5.2 Hz in the first 5 s).
- Tremor: 4 to 12 Hz (MDS 2018 consensus; Parkinsonian rest tremor 4 to 6 Hz).
- QRS: best separated from T waves, muscle noise and motion with a filter
  centred at 17 Hz (Thakor, Webster and Tompkins 1984).

So the method looks only at the sharp band, where tremor and VF are gone:

| Step | Value | Source |
|---|---|---|
| Band-pass | 15 to 40 Hz, Butterworth order 4, zero phase | lower edge above tremor and VF, at the QRS's best band (Thakor 1984); 40 Hz is the top of the model path. Ours, from these facts. Measured: 4 to 9 Hz at least 56 dB down, 12 Hz 28 dB down, 17 Hz -0.8 dB |
| Square, integrate | 150 ms | Pan and Tompkins 1985 |
| Candidates | peaks 231 ms apart | Pan-Tompkins++, as `rules/qrs_detect.py` |
| Sharp peak | above NPK + 0.25 (SPK - NPK) | Pan and Tompkins 1985. SPK is the patient's own QRS in this band, from the patch-on template, fixed (ours: VF cannot teach it a lower level). NPK is the window's own noise level (ours: two passes in the window) |
| T wave | a sharp peak within 360 ms after the last beat, mean slope over 70 ms under 0.6 of that beat's: dropped | Pan-Tompkins 1985, Pan-Tompkins++ values, as `rules/qrs_detect.py` (added after development run 2) |
| Own beat | its shape in the band, over 120 ms, correlation 0.90 or more with the template's (+/- 12 ms alignment) | 120 ms: the upper limit of a normal QRS. 0.90: the project's own "alike" (`beat_match.ALIKE_C`, chosen on other data). Bar runs 1 used 0.70, the nominal match threshold of Medtronic's Wavelet (Klein et al. 2006); replaced after the development check (below) |

**The hold rule** (decision layer, `_own_beat_hold`). When a VF/VT episode
is confirmed (4 of 6 windows), look at the 17.5 s those windows cover. Hold
the alert only if all of these are true:
- beats were sent with every window (no template: nothing is held);
- own beats kept coming, no gap over 3 s from start to end
  (`PAUSE_WARNING_SEC`);
- every interval between own beats is over 0.4 s, under 150 bpm beat by beat
  (`VT_FAST_BPM`; the old rule used their mean, which a VT with some beats
  called "own" could pass);
- own beats are more than half of all the sharp peaks (ours: in VF the sharp
  peaks are noise, so few of them can look like the patient's QRS).

A held episode is checked again at every positive window. **Two stages**
(`OWN_BEAT_KEEP_MEDIAN`, added after development run 3): to keep a hold, the
same rules, except that the median interval, not every interval, must be
over 0.4 s. One false beat next to a real one no longer ends a hold; a
rhythm with half or more of its intervals fast still does, and so does any
gap over 3 s: VF that starts during tremor is alerted once the own beats
have been gone 3 s. ICDs call VF only when most intervals are fast
(Medtronic's standard detection, 18 of 24 intervals, 75%); ending the hold at
half is earlier. Measured reason: with every interval judged at every
window, a hold could not last a whole minute in a third of the minutes even
without tremor. Each held episode is logged (`vfvt_held`) with its
ECG kept for the doctor. Nothing else is held.

On synthetic signals (`tests/test_notch_sign.py`): every beat found under
4, 6 and 9 Hz tremor down to -6 dB; VF of 0.5 to 4 mV, wide VT at 140 and
200 bpm, and the patient's own shape at 180 bpm all alerted; tremor then VF
alerted within 5.5 s of the VF. That checks the code, not the method: the
bars decide.

## Pass bars (fixed 30 November, before running)

All on ShockableNet as deployed (threshold 0.56, 4 of 6). The order is
fixed: S, then S2, then E; if S or S2 fails, the check is not used, whatever
E says.

**Bar S, safety** (`experiments/own_beat_safety.py --source notch`): the
train and val records of CUDB and VFDB (the test split is never read), each
scored by the fold model of `checkpoints/shock_cv_aha` that held it out,
template made the app's way.
- No VF/VT episode caught without the check is lost with it, of any length
  (run 1 judged only sustained ones; stricter now).
- None is alerted more than 5.5 s later: the own beats gone 3 s, then the
  next 2.5 s window. That is the most a check that sees no own beats in VF
  can add; more means it saw own beats in real VF/VT.

**Bar S2, a hold must end when real VF/VT starts** (`experiments/notch_release.py`,
added with the two-stage hold; bar S cannot test it, as nothing is held
there): every sustained CUDB/VFDB episode of bar S, joined after 90 s of a
development patient's Icentia11k record in which motion tremor (train
subjects) starts at 20 s and goes on through the VF/VT, at 6, 0 and -6 dB;
the fold model that held the VF record out. None caught with the check off
may be lost with it, and none may be alerted more than 5.5 s later. Not
judged if no composite was held at the onset.

**Bar E, tremor** (`experiments/tremor_stress.py --own-beats notch`):
held-out tremor subjects (8 and 5), patients never used before
(`--skip 40`: run 1 used patients 21 to 40). The tremor subjects were seen
once, in run 1; tremordb has only 8, so they stay the test subjects. The
alerts in a record's first 17.5 s are counted, and shown apart: each record
begins already in tremor, so nothing can be held there. Emergency alerts caused
by tremor at most 0.29 per 24 h of tremor at every level (Poole et al.
2022), as fixed for the tremor test.

Reported, not judged: alerts outside shockable stretches with and without the
check (it can only hold alerts, never add one); per kind of tremor, why each
remaining alert was not held.

## Bar S, run 1 (30 November): PASS

50 CUDB and VFDB records, 15.0 h, 10 without a template (nothing can be
held on those), fold models of `checkpoints/shock_cv_aha`.
- Sustained episodes: 83, caught 83 without the check and 83 with it.
- Shorter episodes: 86, caught 71 both ways. None lost.
- Added delay: none (0 of 154 episodes later, largest 0.0 s).
- Alerts outside shockable stretches: 18 both ways. Episodes held: 0.

The check held nothing on real VF/VT: it found no run of the patient's own
beats in any episode. It also held none of the 18 other alerts there. Whether
it holds tremor is bar E's question.

## Bar E, run 1 (30 November): FAIL

Held-out tremor subjects 5 and 8, Icentia11k val patients 21 to 40 (the
first 20 with a template left out), 23.3 h of ECG per condition, the
deployed ShockableNet.
- False emergency alerts per 24 h: 0.34, 0.17, 0.69, 19.6, 50.5, 67.0 at
  24, 18, 12, 6, 0, -6 dB. WCT: none at any level.
- Muscle bursts: no VF/VT alert at 6 dB and below (ShockableNet over its
  threshold in 0.2% of windows or fewer). The problem is the motion tremor.
- Why the 805 VF/VT alerts were not held: "150 bpm or more" in 700 (an
  interval of 0.4 s or less between two own beats somewhere in the 17.5 s);
  "beats not seen all through" in 61, about one per record at -6 dB (the
  record starts already in tremor, so its first 17.5 s cannot hold); no own
  beats 32; a gap over 3 s 12; own beats half or fewer 0.
- Many episodes were held first, then let go: at 6 dB, 4-6 Hz, 47 held and
  43 of the 54 alerts let go by the interval rule. The check finds the own
  beats; one short interval in a long tremor episode ends the hold.

As fixed beforehand, the check is not used. The picture of the alerts:
the extra own beats sit where the recording has its own noise (they appear
at 24 dB too, with almost no tremor), so the likely cause is noise passing
the shape test at 0.70.

## Next: the development check, and how we keep from fitting this data

`experiments/notch_dev.py`, decided before running:
- Development data only: the Icentia11k val patients of tremor runs 1 to 4
  (never bar E's), motion tremor of the TRAIN subjects only, no model run.
- Counts, against Icentia11k's beat labels: normal beats found, false own
  beats per hour, short intervals split into early beats (labelled) and
  false beats, and how often the hold rule would hold.
- Two shape thresholds, both fixed before: 0.70 (Wavelet) and 0.90 (the
  project's own "alike", `beat_match.ALIKE_C`, chosen on other data). No
  search over values. 0.90 replaces 0.70 only if it has fewer false own
  beats and at least as many hold-able spans.
- Then bars S and E again, unchanged: S on CUDB and VFDB; E on patients never
  used (`--skip 40`). The held-out tremor subjects (5 and 8) were seen once
  in bar E run 1; tremordb has only 8 subjects, so they stay the test
  subjects, and this is said with the result.
- Beyond MUNJI's data: bar S is on two other databases (CUDB, VFDB), and the
  method has no learned weights, only the sourced values above.

## Development check, run 1 (30 November)

20 development patients, motion tremor of the train subjects, 23 h clean
and 70 h per tremor level. By the rule fixed before: **0.90 replaces 0.70**.
- False own beats under tremor: 983 per hour at 0.90, 1539 at 0.70.
- Hold-able 17.5 s spans under tremor: 63% at 0.90, 52% at 0.70 (clean:
  79% and 70%).
- Normal beats found: 80 to 88% at 0.90, 89% at 0.70.

Not enough yet: at +6 dB a quarter of the spans still cannot hold, mostly
"150 bpm or more". A long tremor episode is checked again every 2.5 s, so
bar E would still fail; it is not run until this is understood.

Its counts took the same beat twice when two overlapping windows placed it a
sample apart (the decision layer, and so the hold-able shares, did not).
Run 2 keeps beats as the decision layer does (`notch_sign.sent_beats`),
matches labels within 0.15 s (bxb's window: our beat time is the sharpest
point of the QRS, not the R peak), and asks where the false beats are: 0.15
to 0.36 s after a labelled beat is where its T wave is (Pan-Tompkins'
360 ms T-wave rule). If that is where they are, the fix is Pan-Tompkins'
T-wave rule (already in `rules/qrs_detect.py`), not a new number.

## Development check, run 2 (30 November)

- The false own beats per hour were the same with and without tremor
  (p00087: 2953 and 2956): they come from the recordings, not the tremor.
  Icentia11k does not label every beat (the pictures show real beats with no
  label), so that count is not reliable; short pairs and hold-able spans are.
- The pictures of short pairs: in 4 of 8 the false own beat sits about 0.35 s
  after a real beat, on its T wave; others are noise in the recording (a flat
  line, then artifact) or a spike.
- Why 0.90 could not remove them: in the 15-40 Hz band any short sharp event
  rings like the filter, so it looks like the QRS there. Shape cannot tell
  them apart; slope can.

**Added: Pan-Tompkins' T-wave rule** (`NOTCH_T_WAVE`, as `rules/qrs_detect.py`
applies it, Pan-Tompkins++): a sharp peak within 360 ms after the last beat,
with a mean slope over 70 ms under 0.6 of that beat's, is its T wave and
dropped. A premature beat with a full QRS keeps its slope and stays. The rule
looks back, so a window reports peaks only from 0.46 s on; the overlapping
window reports the earlier ones.

Run 3, decision rule fixed before running: at 0.90, the T-wave rule stays
only if it gives fewer short pairs with a false beat AND at least as many
hold-able spans (tremor levels pooled). Also reported: the share of whole
minutes in which every span would hold, closer to what bar E asks.

## Development check, run 3 (30 November): the T-wave rule kept

- Short pairs with a false beat: 192 per hour without the rule, 114 with it.
- Hold-able spans: 63% and 67%; whole minutes held: 42% and 47%.
- Even without tremor, only 66% of whole minutes could be held: a hold
  judged afresh at every window ends at the first false beat. Hence the two
  stages above; run 4 reports how much they hold (not a decision: they can
  only hold more, so bars S, S2 and E decide).
- Three patients (p00084, p00138, p00065) could hold in under 40% of spans:
  their beats no longer match the patch-on template of another day. Nothing
  is held for them; the alert goes out.

## How to run

```
python tests/test_notch_sign.py
python tests/test_decision_layer.py
python tests/test_own_beat_safety.py
python tests/test_tremor_stress.py
python tests/test_notch_release.py

# the development check (development data only; run 4: one stage against two)
python experiments/notch_dev.py
# S, then S2, then E; each runs only if the one before passed
caffeinate -i python experiments/own_beat_safety.py --source notch --plot 12 && \
caffeinate -i python experiments/notch_release.py --plot 8 && \
caffeinate -i python experiments/tremor_stress.py --own-beats notch --tremor-subjects test --skip 40 --plot 12
```

Results: `checkpoints/own_beat/bar_s_notch.json` (and `bar_s_held_notch.png`),
`checkpoints/own_beat/bar_s2.json` (and `bar_s2_late.png`),
`checkpoints/tremor/tremor_stress_notch.json` (and `tremor_alerts_notch.png`).

## For the port

- Once, at patch-on: `hf_template(wide_template)`, from the wide template the
  app already keeps (the median beat, R at 0.30 s): the band-passed QRS
  (31 samples), its polarity and its level SPK.
- With each ShockableNet window (5 s, every 2.5 s): `notch_beats(window)`,
  the sharp peaks as (time, unlike, plausible), sent as the `beats` argument
  of `on_shockable`. Peaks within 0.1 s of the window's edges are left out
  (the overlapping window has them).
- The filter is `scipy.signal.butter(4, [15, 40], btype="band", fs=250,
  output="sos")` run forward and backward (`sosfiltfilt`, its default odd
  padding). The Dart side must match it exactly; a parity test goes with the
  phase 5 parity tests.

## Known limits

- **Pacemakers.** A pacing spike passes the band and can look like the
  patient's QRS: pacing spikes going on during VF could be taken for own beats
  and the alert held (the synthetic spikes in the test were at 0.70, not at
  0.90; real spikes differ). Pacemakers are outside MUNJI's use (documented
  limits); this check makes that limit a safety one.
- QRS much smaller than at patch-on (about half its size or less, posture or
  the patch moved): not seen, so not held. The alert goes out (safe side).
- Muscle bursts (EMG) at 0 dB and below share the band with the QRS: extra
  sharp peaks, so not held. The tremor test reports them per kind.
- The first 17.5 s after the patch is placed: nothing can be held.

## Sources

- Huang C-Y et al. An accurate electrocardiographic algorithm for
  differentiation of tremor-induced pseudo-ventricular tachycardia and true
  ventricular tachycardia. Int J Cardiol 2006;111(1):163-165. The three signs
  explained: https://pmc.ncbi.nlm.nih.gov/articles/PMC3671341
- Knight BP et al. Clinical consequences of electrocardiographic artifact
  mimicking ventricular tachycardia. N Engl J Med 1999;341:1270-4.
- Tremor mimicking ventricular tachycardia, CMAJ 2015:
  https://pmc.ncbi.nlm.nih.gov/articles/PMC4500729
- Thakor NV, Webster JG, Tompkins WJ. Estimation of QRS complex power spectra
  for design of a QRS filter. IEEE Trans Biomed Eng 1984;31(11):702-706.
- Pan J, Tompkins WJ. A real-time QRS detection algorithm. IEEE Trans Biomed
  Eng 1985;32(3):230-236.
- Temporal and spectral analysis of ventricular fibrillation in humans
  (dominant frequency 5.25 +/- 0.64 Hz): https://hal.archives-ouvertes.fr/hal-00614248
- Clayton RH, Murray A, Campbell RWF. Analysis of the body surface ECG
  measured in independent leads during ventricular fibrillation in humans.
  PACE 1995;18(10):1876-1881.
- Bhatia KP et al. Consensus statement on the classification of tremors
  (MDS task force). Mov Disord 2018;33(1):75-87.
- Klein GJ et al. Improving SVT discrimination in single-chamber ICDs: a new
  electrogram morphology-based algorithm (Wavelet, match threshold 70%).
  J Cardiovasc Electrophysiol 2006:
  https://experts.umn.edu/en/publications/improving-svt-discrimination-in-single-chamber-icds-a-new-electro/
- Poole JE et al. 2022, a wearable cardioverter defibrillator with a low
  false alarm rate: https://pmc.ncbi.nlm.nih.gov/articles/PMC9305432
