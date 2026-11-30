# The own-beat check: no VF/VT alert while the patient's own beats keep coming

Status (30 November 2026): the comparator as the source of beats failed bar
S (below). Second source, the notch sign: `docs/notch_sign.md`; the rule now
also needs every interval over 0.4 s and own beats over half of all beats.

Status (29 November 2026): built in the decision layer
(`DecisionLayer.on_shockable(..., beats=...)`), with its tests; bars fixed
before any run on real data. **Switched off (`config.OWN_BEAT_CHECK =
False`): bar S failed.** Tremor run 3: false emergencies cut by 80% at 6 dB,
77% at 0 dB, 46% at -6 dB, bar E still failing (`docs/tremor_stress.md`).

## Bar S, run 1 (29 November): FAIL

50 CUDB and VFDB records, 15.0 h, 10 without a template.
- Sustained episodes: 83, caught 83 without the check, 82 with it. Lost:
  cudb cu32, the episode at 442 s (48 s).
- Shorter episodes: 86, caught 72 both ways.
- 7 of 154 episodes caught both ways were alerted later, the latest by
  355 s (median 0 s).
- Alerts outside shockable stretches: 27 without, 22 with; 17 episodes held.

As stated before the run, the check is not used. Next, decided before
looking: pictures of the lost and delayed episodes, with the beats the check
counted as the patient's own, their rate, and the rate of all beats
(`own_beat_safety.py --plot`, `bar_s_held.png`), to see why real VF/VT was
held. One suspected cause, to confirm or reject on those pictures: the rule
takes the rate from the beats called the patient's own only, so a fast VT of
which some beats are called "alike" looks slow.

## Why

The tremor stress test (`docs/tremor_stress.md`, run 2) found ShockableNet
calling Parkinsonian-type tremor at 4 to 9 Hz VF/VT: 15 false emergency
alerts per 24 h at 6 dB, 61 at 0 dB, in all 20 patients. In every picture the
patient's own QRS complexes are there, regular, between the tremor waves.
That is the sign clinicians use to recognise tremor pseudo-VT (normal QRS
complexes between the artifact waves; Knight et al., NEJM 1999; CMAJ 2015).

## The method, and where it comes from

- VF has no organised QRS complexes (the client's own list: "No organized
  QRS complexes"). Artifact is added on top of a heart that is still beating,
  so the patient's own complexes are still in the trace underneath.
- Wearable defibrillators face the same artifact problem on surface
  electrodes. The LifeVest compares the QRS shape with the baseline recorded
  at fitting and keeps monitoring when they match (FDA PMA P010030 summary,
  as `rules/beat_template.py` records); a WCD patent uses morphological
  similarity to detect noise and suspend the shockable analysis (US patent
  11,793,440). Artifact remains the main cause of their false alarms (Poole
  et al. 2022, whose 0.29 per day goal MUNJI uses; the Swiss WCD registry).
- MUNJI already has the parts: the patch-on template and the template
  comparator with its size check (`docs/template_comparator.md`).

**The rule.** When a VF/VT episode is confirmed (4 of 6 windows), look at
the 17.5 s those 6 windows cover. Hold the alert if, through all of it:
- the app sent the beats with every window (no template, nothing held);
- beats of the patient's own shape (comparator: alike; size check: possible)
  keep coming, with no gap over 3 s (`PAUSE_WARNING_SEC`: a longer gap is a
  pause, so the heart is not shown beating through) from the start of the
  17.5 s to its end;
- their rate is under 150 bpm (`VT_FAST_BPM`: under it ShockableNet's own
  labels call VT not shockable).

A held episode is checked again at every positive window and alerts as soon
as the check fails, so VF that starts during tremor is alerted once the own
beats have been gone 3 s. Each held episode is logged (`vfvt_held` in the
report) with its ECG kept for the doctor. It holds nothing else: AF, rate
warnings and WCT go on.

## Pass bars (fixed 29 November, before running)

**Bar S, safety first** (`experiments/own_beat_safety.py`): on the
shockable stage's train and val records of CUDB and VFDB (the test split is
never read), each scored by the ShockableNet fold model that held it out,
with the template made the app's way from a stretch outside any VT, VF or
noise: every sustained VF/VT episode (30 s or more) caught without the check
is caught with it. None lost. Reported: shorter episodes lost, the delay the
check adds (median and largest), alerts outside shockable stretches with and
without it, episodes held.

**Bar E again** (`experiments/tremor_stress.py`, now with the check on):
emergency alerts caused by tremor at most 0.29 per 24 h at every level, as
fixed for the tremor test.

Both must pass. If bar S fails, the check is not used, whatever bar E says.

## How to run

```
python tests/test_decision_layer.py
python tests/test_own_beat_safety.py
python tests/test_tremor_stress.py
python experiments/own_beat_safety.py                    # bar S, needs checkpoints/shock_cv_v3
caffeinate -i python experiments/tremor_stress.py --own-beats --plot 12   # bar E, the check on
```

`--own-beats` on the tremor test turns the check on for the test while it is off in the app.

## For the port

With each ShockableNet window (every 2.5 s) the app sends the detector's
beats inside the window, each with the comparator's verdict against the
patch-on template and the size check: the same (time, unlike, plausible) as
`on_template_beats`. Without a template it sends none (`beats=None`), and the
check never holds.

## Known limits

- A VT under 150 bpm whose beats the comparator calls alike would be held;
  such a VT is not shockable by ShockableNet's own labels, and the WCT rule
  watches VT over 100 bpm by unlike beats.
- For the first 17.5 s after the patch is placed nothing can be held.

## Sources

- Knight et al. 1999, artifact mimicking VT (NEJM 341:1270).
- Tremor mimicking VT, CMAJ 2015: https://pmc.ncbi.nlm.nih.gov/articles/PMC4500729
- Poole et al. 2022, a wearable cardioverter defibrillator with a low false alarm rate: https://pmc.ncbi.nlm.nih.gov/articles/PMC9305432
- Swiss WCD registry, inappropriate alarms: https://pmc.ncbi.nlm.nih.gov/articles/PMC8432131
- US patent 11,793,440, noise detection in a WCD by morphological similarity: https://patents.google.com/patent/US11793440
