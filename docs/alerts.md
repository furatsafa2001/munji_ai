# MUNJI alerts: the client's list and what the app sends

Status (29 November 2026): every item of the client's list (MUNJI AI
Abnormalities, CM5) is handled in `munji_ai/decision/decision_layer.py`;
`tests/test_decision_layer.py` checks each rule (152 checks) and is the case
list the Dart port must reproduce. No alert needs anything typed in by the
patient or a doctor.

Severity: **critical** is the emergency alert (VT, VF, asystole); **warning**
is sent at once to the patient and the caregiver; **report** goes only to the
doctor's report. VF/VT, WCT, asystole and SVT alerts ask the app to keep the
ECG from 30 s before to 30 s after.

## The list, item by item

| Client's item | What the app does | Severity | From | Basis |
|---|---|---|---|---|
| ST elevation / depression, T-wave changes | not detected | - | - | out of scope, agreed with the client |
| Suspected AV block | not named; a slow rate alerts (below) | - | - | out of scope, agreed with the client |
| Normal sinus rhythm | the patient's baseline and patch-on template | - | rhythm model, template | |
| Sinus bradycardia / tachycardia | rate tiers in the report | report | rate engine | `docs/rules_engine.md` |
| Extreme bradycardia (below 30) | below 40 held 30 s: warning; 30 or less held 30 s: critical | warning / critical | rate engine | ARIC; MCOT |
| Extreme tachycardia (above 180) | 180 or more held 30 s | warning | rate engine | MCOT; ARIC |
| Sinus pause / long pause (over 3 s) | no beat for more than 3 s | warning | rate engine | MCOT; 2018 ACC/AHA/HRS |
| Asystole | no beat for more than 6 s, leads known to be on | critical | rate engine | MCOT; 2018 ESC syncope |
| AF, suspected atrial flutter | "AF/AFL" after 4 of 6 windows, at most once a day; AF burden in the report | warning | rhythm model | `docs/model_card_rhythm_en.md` |
| SVT | "fast_narrow": a sudden fast regular rhythm with the patient's own beat shape | warning | fast narrow tracker | `docs/fast_narrow_rhythm.md` |
| SVT in a patient whose own beat is wide | sent as "WCT, possible VT" | critical | tracker + wide-baseline model | `docs/wide_baseline.md` |
| VT, fast | "VF/VT" after 4 of 6 windows (an own-beat check against tremor is off: the first version failed its safety bar; the second, the notch sign, waits for its bars) | critical | ShockableNet | `docs/model_card_shockable_en.md`, `docs/own_beat_check.md`, `docs/notch_sign.md` |
| VT, slower (about 100 to 150 bpm) | "WCT, possible VT": over 100 bpm, 80% of beats unlike the patient's own, held 30 s | critical | template comparator | `docs/template_comparator.md` |
| VF | "VF/VT" | critical | ShockableNet | |
| Wide-complex tachycardia | "WCT, possible VT" (any of the three paths above, or the beat model's PVCs held 30 s) | critical | comparator, beat model, tracker + wide baseline | treated as VT until proven otherwise |
| PVCs | burden per hour and per day, with tiers | report | beat model | |
| PVC couplets / triplets | counts; NSVT (3 or more over 100 bpm, under 30 s) | report | beat model | 2017 AHA/ACC/HRS |
| Ventricular bigeminy / trigeminy | episodes (3 cycles or more) | report | beat model | |
| PACs | count | report | beat model | |
| Artifact | quality gate before every model; size check on the comparator's beats; "check the patch" notice on lead-off | info | gate, comparator, lead-off | `docs/model1_quality_gate.md` |
| (device) Small signal | patient's QRS on the patch-on template under 0.5 mV: "small_signal" asks the patient to move the patch; still small after the move: "small_signal_persistent" tells the caregiver rate alerts are less reliable. No alert is turned off | info | patch-on template | `docs/small_qrs.md`; Philips (QRS over 0.5 mV); EC13 |
| (device) Poor signal | the gate rejected more than 2/3 of the rate windows of the last 30 s, leads on: "poor_signal" tells the patient the rate, AF, WCT and SVT alerts are paused and asks to press the patch on and keep still; once per episode (it ends after 30 s with no rejected window). Pause, asystole and VF/VT keep running | info | quality gate | IEC 60601-2-27 (a technical alarm when the monitor cannot work); Philips ST/AR "Cannot Analyze ECG" (more than 2/3 of the last 30 s) |

## One event, one alert

- VF/VT first, then WCT, then everything else.
- While a VF/VT or WCT episode is open, the AF alert and the rate warnings
  are held: the person is already being told the most urgent thing. Critical
  rate alerts (profound bradycardia, asystole) are never held.
- While a VF/VT or WCT episode is open, the SVT path is held: a rhythm that
  might be VT is never called SVT.
- A VF/VT alert during a WCT episode is still sent (VT turning into VF).
- (Own-beat check, off: a VF/VT episode it held would hold no other alert,
  its ECG kept and listed for the doctor.)
- The three WCT paths share one episode: one WCT alert per event. The episode
  ends 30 s after the rule last held; a later event alerts again.
- A wide-baseline SVT alert is sent as WCT even after a tachycardia warning
  (it escalates).

## What the app sends in

| Call | When | What |
|---|---|---|
| `on_shockable` | every 2.5 s | P(shockable), the rate report, gate, lead-off, and the window's sharp peaks from the notch sign (own-beat check, `rules/notch_sign.py`) |
| `on_rhythm` | every rhythm window | P(NSR, AF, other), gate, lead-off |
| `on_rate` | every rate window | the rate engine's findings, gate, lead-off |
| `on_beats` | every beat window | the beat model's beats |
| `on_template_beats` | every beat window | per beat: (time, unlike, plausible); unlike = score > the checkpoint's threshold, plausible = the size check |
| `on_fast_narrow` | every 2.5 s | the tracker's events |
| `set_baseline` | once per patch | the wide-baseline model's answer on the patch-on template |

## Known limits

- Strong tremor (Parkinsonian, 4 to 9 Hz, 6 dB or stronger on the patch)
  raises false VF/VT alerts: 15 per 24 h of tremor at 6 dB in the tremor
  stress test (`docs/tremor_stress.md`). The fix tried so far failed its
  safety bar and is off.
- The gate passes some noise: about 0.30 comparator alerts per 24 h in that
  noise (the gate owner is told; the size check removes the worst of it).
- IVCD: the wide-baseline model calls 44% of it wide; left anterior fascicular
  block is called wide 35% of the time (more WCT alerts, never fewer).
- Intermittent or rate-responsive pacing with a narrow template: paced beats
  over 100 bpm for 30 s alert "WCT, possible VT". A ventricular paced rhythm
  is a WCT by definition, so this alert is kept and written down.
- AIVR (usually benign) overlaps slow VT at 100 to 120 bpm.
- Adults only; children are out of scope.
