# MUNJI alerts: the client's list and what the app sends

Status (29 November 2026; the profound bradycardia strip and the ectopy
examples, 13 December 2026; who is told, the client's flow, gaps in the
Bluetooth stream, no automated call and the known limits, 16 December 2026):
every item of the client's list (MUNJI AI
Abnormalities, CM5) is handled in `munji_ai/decision/decision_layer.py`;
`tests/test_decision_layer.py` checks each rule and is the case list the Dart
port must reproduce, with `tests/test_alert_routing.py` for the 13 December
changes. No alert needs anything typed in by the patient or a doctor.

Severity: **critical** is the very urgent tier (VF/VT, WCT, asystole, profound
bradycardia); **warning** is the urgent tier, where the patient is asked first
(below); **report** goes only to the doctor's report. VF/VT, WCT, asystole, profound bradycardia and SVT
alerts ask the app to keep the ECG from 30 s before to 30 s after.

When: a decision on the signal up to T is made when the raw signal reaches
T + 4 s (the app's filter). Bradycardia and sustained tachycardia then wait
10 to 17.5 s more for the beat model check (`BEAT_CHECK`, `BEAT_CHECK_TACHY`;
never more than `BEAT_CHECK_MAX_WAIT_SEC`, 20 s, then sent unchecked). A
pause is not checked (`BEAT_CHECK_PAUSE`, off since 15 December 2026:
`docs/beat_check_pause.md`), and asystole never waits: it reaches the phone
about 12 s after the last beat (10 to 12.5 s: the 6 s, at most one 2.5 s
stride, and the filter's 4 s; `synthetic/asystole`: last beat 119.8 s, sent
at 131.5 s).

Who is told: the client's flow (the flowchart agreed with the client; in the
code since 16 December 2026, `config.py`, `ASK_PATIENT_FIRST`). Every cardiac
alert reaches the patient's phone with a symptom question and is listed in the
caregiver's app. Each carries the route as evidence, `caregiver`, and
`advice: symptoms`; the app runs the route:

| Tier | Alerts | `caregiver` | What the app does |
|---|---|---|---|
| Very urgent (critical) | VF/VT, WCT, asystole, profound bradycardia; an escalation within an episode | `now` | an SMS and an alert notification to the caregivers at once, with the instructions; the patient's alarm and symptom question at the same time |
| Urgent (warning) | pause, sustained bradycardia (below 40), sustained tachycardia (180 or more), AF/AFL, SVT (`fast_narrow`) | `ask_patient_first` | the patient is asked first and has 30 s to answer (`SYMPTOM_REPLY_WAIT_SEC`). Fine: a light notification to the caregiver (the readings are not as usual, the patient says they are fine, please check on them). Symptoms or no answer: an SMS and an alert notification to the caregivers |
| Report | the rate tiers, ectopy, QRS width | none | the doctor's report only |

No automated call and no Critical Alert (the team's decisions, 16 December
2026): every alert reaches the phones as an ordinary push notification, and
the very urgent and urgent ones also as an SMS to the caregivers. The patient
and the caregivers are told to keep Do Not Disturb off, because a phone on
silent or Do Not Disturb may not sound for the notification or the SMS.

Once the caregivers are alerted, each is asked after 1 minute whether they called
the ambulance (`CAREGIVER_CHECK_AFTER_SEC`): no or no answer, an SMS asks them
to call 997; yes or on the way, the instructions, and asked again after 5
minutes (`CAREGIVER_RECHECK_SEC`). When no caregiver answers, the alert is
sent to them again every 5 minutes until one answers (`CAREGIVER_RESEND_SEC`;
the team's decision, 16 December 2026, on the client's item 6). Any alert
kind not in the urgent list goes `now`.

Device notices have no route. `poor_signal` and `small_signal` name the
patient as their `audience`, `small_signal_persistent` the caregiver.
`check_patch` names both, `patient_and_caregiver` (`CHECK_PATCH_AUDIENCE`):
the same ordinary app notification reaches the patient and the caregiver at
once, with no SMS and no sound through silent mode (the team's decision,
16 December 2026). Most stops have an everyday cause, such as a shower or the
phone left in another room, so a louder alert would be too much; a pause
button for the patient was turned down, so the caregiver is told of every
stop. It says what to do by its cause (evidence `cause`;
`CHECK_PATCH_DETAIL` in `decision_layer.py`):

| `cause` | When | Text |
|---|---|---|
| `patch` | a lead off, or the patch not streaming | the patch seems detached; press it back on |
| `bluetooth` | the phone lost the link | the phone lost the patch; bring the phone closer |

A gap the user meant (charging, or the patch switched off) gives no notice:
the app shows it. For a lead off or a lost link, the notice comes when 4 of
the last 6 ShockableNet windows have no signal (`lead_off_rule`): 7.5 to
10 s after the gap starts
in `exports/app_reference_golden_v2.json` (`gap/lead_off` 107.5 s,
`gap/link_down` 110.0 s, both gaps from 100 s).

Why: the urgent tier holds the kinds of the ARIC ECG patch study's alert list
(bradycardia below 40, narrow QRS tachycardia over 180, AF/AFL over 180 or
under 40, each held), with MUNJI's own thresholds and holds, and ARIC has a
reviewer confirm each. In the ISHNE-HRS 2017 consensus's example of
notification criteria for ambulatory telemetry (Table 6; doi
10.1111/anec.12447) only prolonged asystole and sustained regular wide-complex
tachycardia of 160 bpm or more are emergencies, and the consensus recommends
that each practice set its own criteria. Those services have a technician
review each event; MUNJI has none, so on the urgent tier the patient's answer
stands in for it. Most of MUNJI's false rate alerts are pauses, asystole and
slow rates, and most of the false tachycardia alerts come from patients with a
small QRS (`config.py`). SVT is not on the client's flowchart: the team put it
with the urgent tier (16 December 2026), a narrow fast rhythm like sustained
tachycardia; an SVT in a patient whose own beat is wide is sent as WCT. The
flowchart's bradycardia during sleep (the client's item 9) is not done: the
patch cannot tell sleep from waking.

## The list, item by item

| Client's item | What the app does | Severity | From | Basis |
|---|---|---|---|---|
| ST elevation / depression, T-wave changes | not detected | - | - | out of scope, agreed with the client |
| Suspected AV block | not named; a slow rate alerts (below) | - | - | out of scope, agreed with the client |
| Normal sinus rhythm | the patient's baseline and patch-on template | - | rhythm model, template | |
| Sinus bradycardia / tachycardia | rate tiers in the report | report | rate engine | `docs/rules_engine.md` |
| Extreme bradycardia (below 30) | below 40 held 30 s: warning (the patient asked first); 30 or less held 30 s: critical (the caregivers called now), with its ECG kept | warning / critical | rate engine | ARIC; MCOT; ISHNE-HRS 2017 (who is told) |
| Extreme tachycardia (above 180) | 180 or more held 30 s (the patient asked first) | warning | rate engine | MCOT; ARIC; the client's flow (who is told) |
| Sinus pause / long pause (over 3 s) | no beat for more than 3 s (the patient asked first) | warning | rate engine | MCOT; 2018 ACC/AHA/HRS; ISHNE-HRS 2017 (who is told) |
| Asystole | no beat for more than 6 s, leads known to be on | critical | rate engine | MCOT; 2018 ESC syncope |
| AF, suspected atrial flutter | "AF/AFL" after 4 of 6 windows, at most once a day (the patient asked first); AF burden in the report | warning | rhythm model | `docs/model_card_rhythm_en.md` |
| SVT | "fast_narrow": a sudden fast regular rhythm with the patient's own beat shape (the patient asked first) | warning | fast narrow tracker | `docs/fast_narrow_rhythm.md` |
| SVT in a patient whose own beat is wide | sent as "WCT, possible VT" | critical | tracker + wide-baseline model | `docs/wide_baseline.md` |
| VT, fast | "VF/VT" after 4 of 6 windows (an own-beat check against tremor is off: the first version failed its safety bar; the second, the notch sign, waits for its bars) | critical | ShockableNet | `docs/model_card_shockable_en.md`, `docs/own_beat_check.md`, `docs/notch_sign.md` |
| VT, slower (about 100 to 150 bpm) | "WCT, possible VT": over 100 bpm, 80% of beats unlike the patient's own, held 30 s | critical | template comparator | `docs/template_comparator.md` |
| VF | "VF/VT" | critical | ShockableNet | |
| Wide-complex tachycardia | "WCT, possible VT" (any of the three paths above, or the beat model's PVCs held 30 s) | critical | comparator, beat model, tracker + wide baseline | treated as VT until proven otherwise |
| PVCs | count; burden per hour and per day, with tiers; an example strip a day | report | beat model | 2017 AHA/ACC/HRS; 2014 EHRA/HRS/APHRS (tiers) |
| PVC couplets / triplets | counts; NSVT (3 or more over 100 bpm, under 30 s); an example strip of each a day | report | beat model | 2017 AHA/ACC/HRS |
| Ventricular bigeminy / trigeminy | episodes (3 cycles or more); an example strip of each a day | report | beat model | |
| PACs | count; an example strip a day | report | beat model | |
| Artifact | quality gate before every model; size check on the comparator's beats; "check the patch" notice on lead-off or a lost link (by cause, above) | info | gate, comparator, lead-off | `docs/model1_quality_gate.md` |
| (device) Small signal | patient's QRS on the patch-on template under 0.5 mV: "small_signal" asks the patient to move the patch; still small after the move: "small_signal_persistent" tells the caregiver rate alerts are less reliable. No alert is turned off | info | patch-on template | `docs/small_qrs.md`; Philips (QRS over 0.5 mV); EC13 |
| (device) Poor signal | the gate rejected more than 2/3 of the rate windows of the last 30 s, leads on: "poor_signal" tells the patient the rate, AF, WCT and SVT alerts are paused and asks to press the patch on and keep still; once per episode (it ends after 30 s with no rejected window). Pause, asystole and VF/VT keep running | info | quality gate | IEC 60601-2-27 (a technical alarm when the monitor cannot work); Philips ST/AR "Cannot Analyze ECG" (more than 2/3 of the last 30 s) |

## The doctor's report: ectopic beats

The client's list asks for these to be detected but not how the report shows
them; the client agreed to this on 13 December 2026. Ambulatory monitoring
reports give the count and burden of each kind (the ISHNE-HRS 2017 consensus
gives continuous monitoring a class I recommendation for quantifying
arrhythmia burden and patterns), and in those services a technician reviews
the automated analysis first. MUNJI has no technician, so:

1. **Counts, the same way for every kind:** PVCs (count, burden per day and in
   the peak hour, with its tier: 5%, 10%, 15%); couplets, triplets and NSVT
   (counts); bigeminy and trigeminy (episodes); PACs (count). From
   `DecisionLayer.report()`.
2. **One example strip of each kind a day**, for the doctor to check by eye:
   10 s from 2 s before the first such finding of the day
   (`report()["ectopy_examples"]`; recording requests with reason
   `example:<kind>`; the app keeps at least `config.ECG_KEEP_MIN_SEC` of
   signal so it can still save them).
3. **Above the section:** "Automated analysis, not reviewed by a technician.
   Please confirm on the example strips."
4. **Time analysed:** hours analysed, and hours lost to poor signal, lead-off
   and missing samples (`report()["analysis_hours"]`).
5. **Known limits, from daily-life recordings** (Icentia11k val, 43 patients,
   147.6 h; `docs/beat_rules_icentia.md`): couplets and bigeminy may be
   over-reported (54% and 43% of the model's are in the expert labels;
   bigeminy rests on 7), the PAC count may be higher than the real one (1.5
   times the expert's), trigeminy 72%; the PVC burden tier matched the
   expert's in 126 of 127 records.
6. **Known limits, of the report itself** (27 December 2026; for a later
   change in the decision layer, no code change now):
   - No example strip is requested for a sustained VT run (consecutive PVCs
     for 30 s or more, `report()["long_vt_runs"]`): the report lists the runs
     (start, end, beats, rate) and the doctor has no strip of one.
   - An NSVT example strip is 10 s from 2 s before the run's first beat
     (`config.EXAMPLE_STRIP_SEC`, `EXAMPLE_STRIP_LEAD_SEC`), so it holds about
     the run's first 8 s: an NSVT run longer than that (up to 30 s) is cut.

## One event, one alert

- VF/VT first, then WCT, then everything else.
- While a VF/VT or WCT episode is open, the AF alert and the rate warnings
  are held: the person is already being told the most urgent thing.
- A window with samples missing counts nothing cardiac, as a window with a
  lead off does, so a gap never reads as asystole. Critical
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

## One event when an alert escalates (task 9)

The team's decision, 26 December 2026.

- Two rate families can escalate inside one episode:
  - absence: `pause` (no beat for more than 3 s, asks the patient first),
    then `asystole` (more than 6 s, the caregivers at once);
  - brady: `sustained_bradycardia` (below 40 held 30 s, asks the patient
    first), then `profound_bradycardia` (30 or less held 30 s, the
    caregivers at once).
- They are one event. The more serious alert goes out at once, with its own
  route, as before. If the episode already sent an alert, the new alert's
  evidence names it: `replaces`: `{"t": <the earlier alert's t>, "kind":
  <its kind>}`. The app closes the earlier alert as escalated: it stays in
  the record, it is not deleted.
- Only a sent alert is named. An alert held back (for example a pause while
  a VF/VT or WCT alert is open) was not sent, so nothing replaces it.
- A new episode (the old one ended) starts with nothing sent.
- With the pause check on (`BEAT_CHECK_PAUSE`, off), an asystole is sent as
  soon as its window comes, while later pause windows may still wait for the
  check. It names the pause only when the episode is sure to be still open
  (counting each waiting pause as no finding). When that is not sure it
  names nothing, and both alerts stay open.
- Only the decision layer knows that two alerts are one episode, so it says
  so. The phone does not guess.
- Patient monitors do the same: arrhythmia alarms are grouped in chains,
  only the highest alarm of a chain is announced, and a higher alarm
  supersedes the one before. Source: Philips IntelliVue MP40/MP50
  Instructions for Use, section "Arrhythmia Alarm Chaining".
- Nothing else changes: the same alerts, at the same times, with the same
  routes. `exports/decision_replaces_golden.json` holds the cases for the
  port (`munji_ai/export/decision_replaces_golden.py`).

## What the app sends in

From `munji_ai/inference/app_reference.py`, the order the Dart port follows
(its docstring has the order within one time step). A window with any sample
missing runs no model and is still sent, as the last column says.

| Call | When | What | A window with samples missing |
|---|---|---|---|
| `on_patch_template` | at patch-on, and again after a new measurement or a moved patch | the patient's QRS size on the template (mV), for the small-signal notices | |
| `set_baseline` | with each patch-on template | the wide-baseline model's answer on it | |
| `on_shockable` | every 2.5 s | P(shockable), the rate report of the rate window ending then, gate, lead-off; the namer's P(VT) (shadow mode). `beats` is None in the app: the own-beat check is off | P not read (NaN), `usable=False`, `no_data` = `patch`, `bluetooth` or `intended` |
| `on_rhythm` | every rhythm window (30 s every 15 s) | P(NSR, AF, other), gate, lead-off | `usable=False` |
| `on_rate` | every rate window (40 s every 2.5 s) | the rate engine's findings, gate, lead-off | `rate=None`, `complete=False` |
| `on_beats` | every beat window (20 s every 10 s) | the beat model's beats | no beats, `usable=False` |
| `on_template_beats` | every beat window | per beat: (time, unlike, plausible); unlike = score > the checkpoint's threshold, plausible = the size check | no beats, `usable=False` |
| `on_beat_check` | every beat window, and once at the end (`BeatTrack.flush`) | the beat model's beats for the rate check (`BeatTrack.add_window`) | the window marked not analysed |
| `on_fast_narrow` | every 2.5 s | the tracker's events, with their window's gate verdict and lead-off | the tracker starts again after the gap |
| `flush` | at the end of a wear | decides every window still waiting for the beat check | |

## Known limits

- Strong tremor (Parkinsonian, 4 to 9 Hz, 6 dB or stronger on the patch)
  raises false VF/VT alerts: 32.4 per 24 h of tremor at 6 dB in the tremor
  stress test, with the ShockableNet the app ships (run 4,
  `docs/tremor_stress.md`; the 15 once given here was run 2, an older model).
  The fix tried so far failed its safety bar and is off.
- False tachycardia alerts: 2.96 per 24 h on 300 new Icentia11k patients with
  the beat check and beat model v3 (54 to 42 in 341 h), against the bar of
  0.5 (`tachy_rules_eval.py`'s bar F, not met; `config.py`,
  `BEAT_CHECK_TACHY`). Most come from patients whose patch-on QRS is under
  0.5 mV (below).
- The tachycardia check lost none of the 64 true alerts it was measured on
  (SHDB-AF and LTAFDB val; `experiments/tachy_check_eval.py`). With 0 of 64,
  it can still lose up to about 5% of true alerts (95% upper bound, the rule
  of three: 3/64; Hanley and Lippman-Hand, JAMA 1983, PMID 6827763).
- The bradycardia check with beat model v3 withheld 1 of 15 labelled
  bradycardia alerts on the new Icentia11k patients (p02915_s00), where by eye
  the labels likely miss beats (`experiments/beat_check_v3_why.py`); none on
  CinC 2015, EDB or Fantasia (`experiments/beat_check_v3_eval.py`).
- A patch-on QRS under 0.5 mV (`SMALL_QRS_MV`; 22% of the new Icentia11k
  patients) brings most of the false rate alerts (pauses, asystole and slow
  rates): about 278 per 24 h
  or more on those 67 records (278.00 with the gap-search guard; the rule now,
  pauses not checked, sends a little more overall: 79.85 against 76.54; ours,
  `experiments/beat_check_alike_eval.py`, `docs/beat_check_pause.md`), against
  79.85 on all 300. The small-signal notices ask the patient to move the patch.
- Bradycardia during sleep is not told apart from a dangerous one: the patch
  has no motion sensor, so a slow rate in sleep alerts as at any other time
  (the client's item 9; a known limit by the team's decision, 16 December
  2026).
- Bradycardia in a heart block is not measured: if the beat model counts P
  waves as beats, the bradycardia check can withhold a real one (seen only
  with a stand-in model; `docs/beat_check_pause.md`, Limits).
- After any gap in the signal (a lost link, a lead off, charging) the windows
  come back only as they end clear of it: ShockableNet about 10 s after the
  samples return, the rate engine (pause, rate) about 45 s, RhythmNet 35 to
  50 s (`app_reference.py`, Gaps). Nothing is filled in, so nothing cardiac is
  judged on samples that never came.
- An SVT already running when the patch goes on, or one that starts in a gap,
  is not alerted. The SVT alert needs the app's own 30 s rate just before the
  run to be under 150 ("slower before", `docs/fast_narrow_rhythm.md`), and the
  SVT tracker starts again with no rate before it at patch-on and after any
  gap (`app_reference.py`, Gaps). Such a run can still reach the doctor's
  report if it ends abruptly (a known limit by the team's decision, 16
  December 2026).
- A single lead can hide a run: on CinC 2015 `v131l` a true VT run was plain
  on lead II and hardly seen on V, the lead read (`experiments/cinc_strip.py`).
  That V is not the patch's CM5; what CM5 shows of such runs is not known.
- Where a bedside monitor alarms, MUNJI may only report, by design: a run of
  5 ventricular beats is a VT alarm in the PhysioNet/CinC 2015 Challenge
  (Clifford et al. 2016), but a run that ends by itself under 30 s is NSVT,
  report only, here (`v131l`); a rate over 140 for 17 beats is their extreme
  tachycardia, but 140 to 180 is report only here (`t106s`;
  `experiments/cinc_alarm_definition.py`).
- The gate passes some noise: about 0.30 comparator alerts per 24 h in that
  noise (the gate owner is told; the size check removes the worst of it).
- IVCD: the wide-baseline model calls 44% of it wide; left anterior fascicular
  block is called wide 35% of the time (more WCT alerts, never fewer).
- Intermittent or rate-responsive pacing with a narrow template: paced beats
  over 100 bpm for 30 s alert "WCT, possible VT". A ventricular paced rhythm
  is a WCT by definition, so this alert is kept and written down.
- AIVR (usually benign) overlaps slow VT at 100 to 120 bpm.
- Adults only; children are out of scope.
