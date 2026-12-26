"""Decision layer: turns model scores and rate findings into the alerts a person sees.

    from munji_ai.decision.decision_layer import DecisionLayer
    dl = DecisionLayer()
    alerts = dl.on_shockable(t, p_shockable, rate_report, lead_off=False,
                             beats=[(time_s, unlike, plausible), ...],   # own-beat check
                             p_vt=p_vt)
    # call on_shockable before on_rate for the same window; p_vt from the
    # VF-or-VT namer (models/vfvt_namer.py) on positive windows, else None
    alerts = dl.on_rhythm(t, (p_nsr, p_af, p_other), usable=True, lead_off=False)
    alerts = dl.on_rate(t, rate_report, usable=True, lead_off=False, complete=True)
    alerts = dl.on_beats(t, beats_from_mask(mask, t_start), usable=p_usable >= 0.90)
    alerts = dl.on_beat_check(track.add_window(signal, start, analysed, centres))
    # track: rules.beat_check.BeatTrack, the same beat window's beats for the
    # rate check; at the end of a session: on_beat_check(track.flush(signal)),
    # then flush()
    alerts = dl.on_fast_narrow(tracker.push(chunk), usable=True, lead_off=False)
    alerts = dl.on_template_beats(t, [(time_s, unlike, plausible), ...], usable=True)
    dl.set_baseline(wide=True, p_wide=0.93)   # once per patch, from the wide-baseline model
    alerts = dl.on_patch_template(t, qrs_mv)  # each patch-on template: its QRS size (mV)
    summary = dl.report()            # AF burden and counts for the doctor's PDF
    saves = dl.take_recording_requests()   # ECG strips the app should keep (emergencies, SVT, ectopy examples)

Why a separate layer
--------------------
The models and the rate engine each answer one narrow question about one
window. Nobody should be paged by a single window, a single model, or two
models saying the same thing twice. This layer owns every rule between a score
and a phone ringing: thresholds, confirmation, naming, priority, suppression,
once-per-episode, and the daily AF burden. It holds no learned parameters, so
every behaviour can be read, tested and defended.

This is the reference implementation. The app runs the same logic in Dart;
tests/test_decision_layer.py is the behaviour both must match, with
tests/test_alert_routing.py for who is told, the example strips and the time
analysed (13 December 2026).

Rules, and where each comes from
--------------------------------
Shockable (ShockableNet, every 2.5 s)
    A window is positive at P(shockable) >= 0.56 (config.SHOCKABLE_THRESHOLD);
    an alert needs 4 positive windows in the last 6 (config.CONFIRMATION["vf"]).
    Both were chosen on full-day cross-validation: no sustained episode missed
    (83 of 83), 0.14 false alarms per patient-day.

    The alert is named VF/VT: a life-threatening ventricular rhythm. Both
    need the same response, an emergency call, so one honest name is safer
    than a guess. Telling them apart failed four ways on CUDB and VFDB's own
    rhythm labels (AUC 0.3 to 0.6), but those labels disagree with
    cardiologists on which rhythm is which. On the ECG Fragment Database's
    cardiologist labels, ten published measures do separate them (AUC 0.95
    on patients left out, eval/vf_vt_cardiologist.py): that second stage
    names the alert in shadow mode (Naming, below).

    The quality gate does NOT silence it. Measured on this project's data,
    artifact-free criteria discarded about 60% of genuine VF windows: VF looks
    like poor signal. Electrode lead-off does silence it, because a detached
    patch cannot show anything.

    Own-beat check (config.OWN_BEAT_CHECK; docs/own_beat_check.md,
    docs/notch_sign.md). The app sends, with each window, its beats:
    (time, unlike, plausible). The source (config.OWN_BEAT_SOURCE) is the
    notch sign (rules/notch_sign.py: the sharp peaks under the artifact,
    alike or unlike the patch-on template in the 15-40 Hz band); the first
    source, the template comparator, failed bar S. When the episode is
    confirmed, the alert is held if the patient's own beats (alike, of a
    possible size) kept coming through the 17.5 s that confirmed it: no gap
    over 3 s, every interval over 0.4 s (under 150 bpm), more than half of
    the beats sent, and beats sent with every window of those
    17.5 s. Once held, the same at every positive window, except that the
    median interval, not every one, must be over 0.4 s (two stages:
    config.OWN_BEAT_KEEP_MEDIAN). In VF there are no organised QRS
    complexes; in VT that needs a shock the rate is 150 or more. Tremor and
    other artifact sit on top of a heart still beating, which is what
    wearable defibrillators check against their baseline. A held episode is
    checked again at every positive window and alerts as soon as the check
    fails; it is logged (vfvt_held) and its ECG kept. Without beats, nothing
    is held. A held episode holds no other alert: AF, rate warnings and WCT
    go on as usual (the SVT name stays held while ShockableNet sees danger,
    as before).

AF (RhythmNet, every 15 s)
    A window is AF at P(AF) >= 0.60; an alert needs 4 AF windows in the last 6
    (config.CONFIRMATION["af"]): about 0.11 false alerts per day on healthy
    recordings, 91% of 6-minute episodes caught. One alert per episode, and at
    most one per AF_REALERT_S (a day by default), because AF is a warning, not
    an emergency, and repeated alerts for a known rhythm teach people to stop
    reading them. Every AF window still counts towards the burden. Unusable
    windows count neither way. OTHER is never alerted.

Rate rules (rate engine)
    Who is told follows patch-monitoring practice: MCOT notification criteria
    and the ARIC study's alert criteria for the Zio patch in older adults.
    Only these rate findings are ever sent (config, "notification"):

        sustained bradycardia   below 40 held 30 s           urgent   -> warning
        profound bradycardia    30 bpm or less held 30 s     emergent -> critical
        sustained tachycardia   180 bpm or more held 30 s    urgent   -> warning
        pause                   no beat for more than 3 s    urgent   -> warning
        asystole                no beat for more than 6 s    emergent -> critical

    Every other rate finding (below 60 / 50, above 100 / 110, 150-180, and
    the critical tiers when not held 30 s) is graded and counted for the
    doctor's report, never sent. On a healthy NSRDB day those tiers produced about 90
    warnings: the rate really does cross 50 asleep and 110 walking.

    Who is told (the client's flow, in the code since 16 December 2026;
    config, ASK_PATIENT_FIRST). Every cardiac alert reaches the patient with a
    symptom question (evidence "advice": "symptoms") and is listed in the
    caregiver's app; each carries evidence "caregiver": "ask_patient_first"
    (the urgent tier: pause, sustained bradycardia, sustained tachycardia,
    AF/AFL, SVT; the patient is asked first, then the caregiver gets a light
    notification if the patient is fine, an SMS and an alert notification if
    not or with no answer in config.SYMPTOM_REPLY_WAIT_SEC) or "now" (the
    very urgent tier, and any other kind: an SMS and an alert notification to
    the caregivers at once; no automated call). The app runs the route. An
    escalation within an episode (pause to asystole, sustained to profound
    bradycardia) is a new alert with its own route, so the caregivers are
    alerted the moment it becomes an emergency. If the episode already sent
    an alert, the escalation names it (evidence "replaces": {"t", "kind"};
    task 9, the team's decision of 26 December 2026; docs/alerts.md): one
    event, the earlier alert closed as escalated. An alert held back was not
    sent and is never named; a new episode starts with nothing sent. An
    asystole sent at once (_asystole_now, the pause check on) names the
    pause only when the episode is sure to be still open. Device
    notices name their own audience instead ("audience"): poor_signal and
    small_signal the patient, small_signal_persistent the caregiver, and
    check_patch both (CHECK_PATCH_AUDIENCE: the same ordinary app
    notification to the patient and the caregiver at once, no SMS and no
    sound through silent mode; the team's decision, 16 December 2026).

    The engine holds each finding over its run (beats, 30 s, or the gap), so
    one window is confirmed (config.CONFIRMATION, (1, 1)). Findings are
    confirmed per family: pause then asystole is one episode, alerted once and
    escalated once.

    Who judges a finding depends on its basis:
      rate findings need a gate-accepted window, because noise invents beats;
      absence findings (pause, asystole) need the leads reported on. The gate
      is not the judge here: a stopped heart can look like poor signal, and
      ACLS asks for the leads to be checked before a flat line is called
      asystole. With lead status unknown (lead_off=None, public recordings),
      the gate decides instead.
    Nothing cardiac is counted while the leads are off or the window has
    missing samples (complete=False); those windows are counted for the
    technical notices.

    No data (16 December 2026, the team's rule for the patch's Bluetooth,
    inference/ble_packets.PacketStream): a window with samples missing is
    passed to on_shockable with no_data, the cause the app knows: "patch" (a
    lead off, or the patch not streaming), "bluetooth" (the link) or
    "intended" (charging, or switched off by the user). It counts towards the
    detached-patch rule (cfg.lead_off_rule, 4 of the last 6 windows) as a
    window with a lead off does, except "intended", which the app shows and
    no notice follows. The check_patch notice says what to do by cause
    (CHECK_PATCH_DETAIL), carries it as evidence "cause", and goes to the
    patient and the caregiver (CHECK_PATCH_AUDIENCE). Its other
    windows (rate, RhythmNet, the beat model, the comparator, the SVT
    tracker) come as complete=False or usable=False, so a gap is held as a
    lead off is: nothing cardiac counted, no new rule for episodes.

Rate check by the beat model (config.BEAT_CHECK; rules/beat_check.py)
    Most false rate alerts come from beats the rate engine's detector missed.
    Before a brady finding is sent, the beat model's beats in the same 40 s
    window go through the rate engine's own rules: it is kept only if they
    give a brady finding too. A window the beat model did not cover whole
    keeps every finding. A held finding counts as no finding, as the gate's
    rejection does, so an alert in progress can end and a later one start.
    Passed its bars twice (experiments/beat_check_eval.py and
    beat_check_more.py); experiments/beat_check_app.py checks that this
    layer gives the alerts those runs measured.

    Tachycardia (DecisionConfig.beat_check_tachy, config.BEAT_CHECK_TACHY):
    the false tachycardia alerts come from the opposite fault, beats counted
    on top of the real ones (T waves, noise). A tachycardia finding is kept
    only if the beat model's beats give a tachycardia finding too, any of the
    family; the rest is as above. Passed its bars
    (experiments/tachy_check_eval.py); experiments/tachy_check_app.py checks
    that this layer gives the alerts that run measured.

    Pause (DecisionConfig.beat_check_pause, config.BEAT_CHECK_PAUSE, off
    since 15 December 2026; docs/beat_check_pause.md): with it on, a pause is
    kept only if the beat model's beats give a pause or an asystole, the rule
    measured until then. Off, the absence family neither waits nor is checked:
    it is decided when its window comes, as with the check off, while brady
    (and tachy) wait. The beat model can count a P wave or noise inside a real
    pause as a beat, and the check then held the pause.

    The check needs the beat model's beats to be final: 10 to 17.5 s after
    the rate window ends (the beat window that starts in its last 10 s must
    end). So the brady family, and the absence and tachy families with their
    checks on, are decided in window order as their beats become final
    (on_beat_check, or a later on_rate); each alert keeps its window's time t
    and carries how late it went out (evidence "delay_s"). Waiting is
    bounded: after BEAT_CHECK_MAX_WAIT_SEC (one beat window, 20 s) a window
    is decided without the check, so a stalled beat model never holds an
    alert back longer. Everything else (the fast-narrow family, the technical
    notices, and pause and tachycardia with their checks off) is decided when
    the window comes, as before. A fast-narrow event (on_fast_narrow) that
    comes while a sustained tachycardia waits for the check is sent, not
    entered under it: the tachycardia alert is not out yet and may yet be
    held (UNSURE sends), so at worst both are sent for one episode.

    Asystole is never held and never waits: it is sent when its window
    comes (with the pause check off, as the rest of its family is). With the
    pause check on, it is sent then unless the absence episode is sure to be
    open with asystole already told, worked out from the windows decided
    and, for the windows still waiting, with each waiting pause counted as
    no finding (the case in which the episode is likeliest to have ended).
    So no asystole the in-order rule would send is late or missing; at worst
    one is sent twice in an episode, when the episode would have ended had
    the waiting pauses all been held, and the check kept one of them. A
    pause alert is not sent for a moment at or before an asystole already
    sent: the person has been told the more urgent thing. The check is on
    from the first on_beat_check; until then, and with
    DecisionConfig.beat_check off, every family is decided at once as before. tests/test_beat_check.py is the
    behaviour the Dart port must match here.

Second search for missed beats (rules/gap_search.py, switch GAP_SEARCH, off)
    The rate engine itself takes a pause or brady finding away, or lowers a
    profound bradycardia to sustained, before the report reaches on_rate; a
    finding taken away counts as no finding here, as a held one does. This
    layer changes no rule for it. It only keeps each finding the search took
    away or lowered, in a window where that finding would have counted, for
    the doctor's report data (gap_search_withheld, in report()); none of it
    is sent.

Window agreement (config.RATE_VOTE, off; experiments/rate_vote_eval.py)
    The rate engine runs its detector afresh on every 40 s window, every
    2.5 s, so one gap or slow run is read again in each window that holds
    it, each time from another start. A real pause or slow rhythm is in the
    signal and is read again; a pause the detector made by missing beats
    can depend on where its window began. With the switch on
    (DecisionConfig.rate_vote, config.RATE_VOTE_RULE when a config is made),
    a pause or brady episode starts only when its finding is in rule[0] of
    the family's last rule[1] decided windows (3 of 4: the alert at least
    5 s later than with one window); the most urgent of those findings is
    sent, with the time of the window that completes the count. Nothing
    else changes: an asystole starts its episode at once and is never held;
    an open episode escalates and ends as before; tachycardia is not voted.
    UNSURE sends: a window that could not judge the family (leads off,
    missing samples, or, for brady, the gate's rejection, the windows
    _counted leaves out) cannot disagree. While a finding waits it counts as
    agreeing, so a pause followed by a lost signal is still sent; with
    nothing waiting it is left out. The windows a finding was held in and
    the alerts an unsure window completed are counted in report()
    ["rate_vote"]. With the beat check on, the windows are voted in the
    order they are decided, after the check.

Priority
    VF/VT, then WCT, then everything else. While a VF/VT or WCT episode is
    active, AF and rate warnings are held back: the person is already being
    told the most urgent thing (for brady and pause, judged when their
    window is decided). Critical rate alerts are never held.

    The engine no longer names a fast rhythm narrow (SVT) or wide: its width
    estimate failed on the QT Database. Ventricular rhythms come from the
    ventricular-beat detector, and the fast narrow (SVT) label from the
    fast narrow tracker (below). It stays held while ShockableNet saw danger
    in the last 6 windows or a WCT episode is open (ventricular_hold).

Fast narrow rhythm (rules/fast_narrow.FastNarrowTracker, every 2.5 s)
    The tracker compares every beat with the patient's own (a template from
    patch-on) and sends events; docs/fast_narrow_rhythm.md has the rules,
    their basis and the results. on_fast_narrow takes them:

        "alert"     a sudden fast regular rhythm with the usual beat shape:
                    alert "fast_narrow", warning ("possible SVT"). The tracker
                    already sends one per episode, and every episode is
                    alerted: no daily limit, unlike AF (the client's request,
                    26 November 2026). The ECG around it is kept (ECG saving).
        "report"    an entry in the doctor's report, never an alert. It may
                    come minutes after its time: the tracker waits for the
                    run to end, to see whether it ended abruptly.
        "template"  not for this layer: the app stores it on the phone.

    Held, and counted (report()["fast_narrow"]), when:
      ShockableNet saw danger in the last 6 windows (ventricular_hold): a
        rhythm that might be VT is never named SVT;
      the window is not usable or the leads are off: the rule counts beats,
        and noise invents beats (as for the rate findings);
      for the alert only, a sustained-tachycardia notification (180 held
        30 s) is open: the person has already been told about this fast
        heartbeat, so it goes to the report instead of paging twice. Its
        ECG is still kept: it is the same episode, and the rate notification
        keeps none.

Ventricular rhythm by template (models/template_comparator, every beat)
    The comparator judges each beat the app's detector finds against the
    patient's own patch-on template (docs/template_comparator.md). The app
    sends (time, unlike, plausible): unlike = score over the checkpoint's
    threshold; plausible = the size check passed (a "beat" far bigger or
    smaller than any real beat is noise the gate let through).

    Alert "WCT" (possible VT), emergent (critical): over the last 30 s of
    usable beats, the rate is over 100 bpm (60 x (beats - 1) / span), 80% or
    more of the beats are of a possible size, and 80% or more are unlike the
    template. Over 100 bpm with no upper limit: the VT definition (2017
    AHA/ACC/HRS) and the client's ("wide-complex rhythm >100 bpm"); 30 s: the
    sustained-VT definition; a wide tachycardia is treated as VT until proven
    otherwise, so rate-related aberrancy alerts too (a WCT by the client's own
    definition). Bar C: no false alert in labelled signal (255 patients,
    889 h); bar B: 75% of verified VT runs (VFDB) reach the 80%.

    One WCT alert per event, shared with the beat-model rule below and the
    wide-baseline path. The episode ends 30 s after the rule last held. No
    WCT alert while a ShockableNet VF/VT episode is open; a VF/VT alert during
    a WCT episode is still sent (VT turning into VF). While a WCT episode is
    open: the SVT (fast narrow) path is held, so a rhythm that might be VT is
    never named SVT; the AF alert and the rate warnings are held (same event);
    critical rate alerts (profound bradycardia, asystole) are still sent.

Wide baseline (models/wide_baseline, once per patch)
    set_baseline() takes the wide-baseline model's answer on the patch-on
    template: is the patient's own beat already wide (QRS 120 ms or more:
    complete BBB, paced)? In such a patient an SVT keeps the wide shape, so
    the comparator sees it alike; by width it is a WCT. So for a patient with
    a wide baseline, the fast narrow tracker's alert is sent as "WCT"
    (possible VT), emergent, instead of "fast_narrow" (docs/wide_baseline.md,
    bars W and X). Sinus tachycardia still gives no alert: the tracker alerts
    only an abrupt fast regular rhythm.

Beats (BeatSegmenter, every beat window)
    Each beat arrives as (time in seconds, "N" | "PAC" | "PVC");
    beats_from_mask() turns the model's per-sample mask into that, reading it
    the way train_beat.mask_to_events does. Beat windows overlap, so a beat
    closer than BEAT_DEDUP_SEC to the last one is the same beat and is dropped.
    Windows the gate rejects at the morphology line (0.90) count nothing and
    break runs and patterns: a gap is not evidence either way.

    NSVT, report only: 3 or more consecutive PVCs above 100 bpm that end
    within 30 s (2017 AHA/ACC/HRS definition).

    Couplets and triplets, report only (the client's list): runs of exactly
    2 and exactly 3 consecutive PVCs, at any rate. A triplet over 100 bpm is
    also an NSVT.

    Sustained VT, alert "WCT" (possible VT), emergent (critical): over the
    last 30 s of usable beats, at least 80% are PVCs and the rate is above
    100. Emergent because sustained VT is: in a series of 26,438 MCOT
    patients, wide-complex tachycardia was among the potentially emergent
    events (config, "notification"). The share
    replaces "every beat consecutive", because one PVC the model misses would
    split a long run into short pieces that never reach 30 s
    (eval/vt_run_simulation.py). No WCT alert while a ShockableNet VF/VT
    episode is open: the same event is already being told.

    PVC burden, report only: share of PVCs over the last hour (peak kept) and
    per day, once there are PVC_BURDEN_MIN_BEATS beats; tiers from config
    (2017 AHA/ACC/HRS, 2014 EHRA/HRS/APHRS). PAC count, report only.

    Bigeminy (N PVC) and trigeminy (N N PVC), report only: an episode once the
    unit repeats 3 times in a row; a PAC or a gap breaks it.

    For the doctor's report (the client's choice, 13 December 2026; how the
    report shows them: docs/alerts.md). The counts are shown as they are, each
    kind with one example strip a day: an isolated PVC, a couplet, a triplet,
    an NSVT, a bigeminy and a trigeminy episode, a PAC (the first of each kind
    each day, report()["ectopy_examples"]). No technician reviews them, as
    ambulatory monitoring services do, so the doctor checks them by eye.
    report()["analysis_hours"] gives the time analysed and the time lost to
    poor signal, lead-off and missing samples (each rate window adds one
    stride of signal, 2.5 s; each beat window one beat stride, 10 s).

ECG saving
    Every emergency alert (VF/VT, asystole, profound bradycardia, WCT) and
    every SVT alert (fast_narrow) adds a request to keep the ECG from 30 s
    before to 30 s after it (take_recording_requests). The app does the
    saving, from a buffer of at least config.ECG_KEEP_MIN_SEC (a brady alert
    is decided up to 20 s after its window, for the beat model check). For SVT
    the doctor needs the strip to confirm it, and the 30 s before hold the
    start: the alert comes 15 to 23 s into an abrupt run (synthetic SVT at 155
    to 220 bpm, tests/test_fast_narrow_tracker.py). For profound bradycardia
    (13 December 2026) the strip lets the doctor tell a real block from beats
    the detector missed.

    One example strip per kind of ectopic beat finding per day (Beats, below):
    10 s from 2 s before the finding's first beat (config.EXAMPLE_STRIP_SEC,
    EXAMPLE_STRIP_LEAD_SEC), reason "example:<kind>", for the doctor's report.

Naming VF or VT (off: config.VFVT_NAMING_ENABLED)
    Each positive ShockableNet window can carry P(VT) from the namer
    (models/vfvt_namer.py: ten published measures and a logistic regression
    fitted on cardiologists' labels). When the alert fires, the windows that
    confirmed it are read, each named on its own as the namer was evaluated:
    "VT" at P(VT) of 0.9 or more, "VF" at 0.1 or less (config.VFVT_NAME_ZONE),
    no name in between. The alert gets a name only if every one of them got
    the same one; otherwise, or if any of them has no P(VT), it is "VF/VT".
    On patients left out, that zone named 81 of 239 windows, 1 wrongly. An
    alert is named wrongly only when all of its windows are, so per alert a
    wrong name is no more likely than per window; how many alerts get a name
    at all is for shadow mode to show. While off, the alert stays "VF/VT" and
    the name rides with the recording request (shadow mode), to be compared
    with the doctor's reading.

    The beat rule (PVCs in a row in the last 10 s -> "VT", the beat model ran
    and saw no beat -> "VF") is kept as evidence ("beats_guess") and never
    names: on the same cardiologist windows it named 45, 8 wrongly.

Lead-off
    4 lead-off windows in the last 6 raise one "check the patch" notice per
    episode.

Poor signal (on_rate; code review I8)
    A rate window the quality gate rejects pauses that window's rate, AF, WCT
    and SVT alerts; pause, asystole and VF/VT keep running. When more than 2/3
    of the rate windows ending in the last 30 s were rejected with the leads on
    and no samples missing (9 of 12 at 2.5 s), the patient is asked once per
    episode to press the patch on and keep still ("poor_signal"). The episode
    ends after 30 s without a rejected window, as a lead-off episode does. The
    doctor's report counts the rejected windows (poor_signal_windows).
    Basis: IEC 60601-2-27 lists the technical alarm conditions that say the
    monitor cannot work among its essential performance (208.6.6.2.104; a
    hospital-monitor standard, the closest; its timing text was not available
    to us). The rule is the published one of Philips's ST/AR arrhythmia
    algorithm, "Cannot Analyze ECG": more than 2/3 of the time over the last
    30 s noisy (application note "Arrhythmia monitoring algorithm"), applied to
    our windows.

Small signal (on_patch_template; docs/small_qrs.md)
    The patient's QRS on the patch-on template under 0.5 mV
    (config.SMALL_QRS_MV; Philips recommends over 0.5 mV for arrhythmia
    monitoring, EC13 counts 0.5 to 5 mV) makes the rate less reliable: the 5
    of 20 Icentia11k patients under it raised 84 of 105 false rate alerts.
    The first small template asks the patient to move the patch
    ("small_signal"); if the next one is small too, the caregiver is told
    once ("small_signal_persistent"). No alert is turned off.

The client's list (MUNJI AI Abnormalities, CM5) and what this layer does
    ST elevation / depression, T-wave changes    out of scope (agreed with the client)
    Suspected AV block                           out of scope (agreed); a slow rate alerts
    Normal sinus rhythm                          the baseline; no alert
    Sinus bradycardia / tachycardia              doctor's report (rate tiers)
    Extreme bradycardia                          below 40 held 30 s: warning (caregiver in app,
                                                 symptom advice); 30 or less: critical
    Extreme tachycardia                          180 or more held 30 s: warning
    Sinus pause / long pause                     more than 3 s: warning (caregiver in app, symptom advice)
    Asystole                                     more than 6 s, leads on: critical
    AF, suspected atrial flutter                 "AF/AFL": warning
    SVT                                          "fast_narrow": warning; "WCT" if the baseline is wide
    VT                                           "VF/VT" (ShockableNet, fast) or "WCT" (slow): critical
    VF                                           "VF/VT": critical
    Wide-complex tachycardia                     "WCT" (possible VT): critical
    PVCs, couplets / triplets, bigeminy /        doctor's report, with one example strip of each
      trigeminy, PACs                            a day
    Artifact                                     the quality gate, the size check, "check the patch",
                                                 the small-signal and poor-signal notices
"""

from __future__ import annotations

import bisect
import copy
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from .. import config as C
from ..rules.beat_check import check_findings, report_from_beats
from ..rules.rate_engine import NOTIFY_LEVELS

SEVERITY = ("info", "warning", "critical")


def _rate_vote_default():
    """config.RATE_VOTE_RULE while config.RATE_VOTE is on, else None (no window agreement). Read each time a
    DecisionConfig is made, so the switch set at run time holds for every layer made after it."""
    return tuple(C.RATE_VOTE_RULE) if C.RATE_VOTE else None


@dataclass
class DecisionConfig:
    shock_threshold: float = C.SHOCKABLE_THRESHOLD
    shock_rule: tuple = tuple(C.CONFIRMATION["vf"])
    shock_episode_end: int = 12           # negative windows (30 s) that close an episode
    af_threshold: float = 0.60
    af_rule: tuple = tuple(C.CONFIRMATION["af"])
    af_episode_end: int = 40              # windows without AF (10 min) that close an episode
    af_realert_s: float = 24 * 3600.0     # at most one AF alert per this many seconds
    lead_off_rule: tuple = (4, 6)
    poor_signal_rule: tuple = (9, 12)     # more than 2/3 of the rate windows of the last 30 s
    gate_shockable_on_quality: bool = False
    ventricular_hold: tuple = ("fast_narrow",)
    rate_episode_end: int = 6             # windows without the finding that close an episode
    vfvt_naming: bool = C.VFVT_NAMING_ENABLED
    own_beat_check: bool = C.OWN_BEAT_CHECK
    own_beat_keep_median: bool = C.OWN_BEAT_KEEP_MEDIAN
    vfvt_zone: tuple = tuple(C.VFVT_NAME_ZONE)   # P(VT) at or below: VF; at or above: VT
    beat_check: bool = C.BEAT_CHECK
    beat_check_tachy: bool = C.BEAT_CHECK_TACHY   # the tachy family waits for the beat check too
    beat_check_pause: bool = C.BEAT_CHECK_PAUSE   # the absence family waits for it too (off: decided at once)
    beat_check_max_wait: float = C.BEAT_CHECK_MAX_WAIT_SEC
    rate_vote: tuple | None = field(default_factory=_rate_vote_default)   # (n, m) or None: window agreement


@dataclass
class Alert:
    t: float
    kind: str
    severity: str
    source: str
    detail: str = ""
    evidence: dict = field(default_factory=dict)


@dataclass
class RecordingRequest:
    """Keep the ECG from start to end (seconds); the app does the saving."""
    t: float
    start: float
    end: float
    reason: str
    shadow_name: str | None = None


# Alerts that ask for the ECG around them to be kept.
RECORD_ON = ("VF/VT", "VF", "VT", "asystole", "profound_bradycardia", "WCT", "fast_narrow")
EXAMPLE_KINDS = ("PVC", "couplet", "triplet", "NSVT", "bigeminy", "trigeminy", "PAC")


def beats_from_mask(mask, t_start: float, fs: int = C.TARGET_FS) -> list:
    """BeatSegmenter per-sample mask -> [(time_s, "N" | "PAC" | "PVC")].

    Same reading as train.train_beat.mask_to_events: each contiguous run of
    one non-background label is a beat, placed at its centre. Kept here
    without torch, because the app ports this file.
    """
    m = np.asarray(mask).astype(int).ravel()
    out, i, n = [], 0, m.size
    while i < n:
        c = int(m[i])
        if c == 0:
            i += 1
            continue
        j = i
        while j < n and int(m[j]) == c:
            j += 1
        out.append((t_start + ((i + j) // 2) / fs, C.BEAT_CLASSES[c]))
        i = j
    return out


class _Episode:
    """N-of-M confirmation with once-per-episode firing."""

    def __init__(self, rule, end_after):
        self.n, self.m = rule
        self.recent = deque(maxlen=self.m)
        self.end_after = end_after
        self.active = False
        self.quiet = 0

    def step(self, positive: bool) -> bool:
        """True exactly once, when an episode is confirmed."""
        self.recent.append(bool(positive))
        if self.active:
            self.quiet = 0 if positive else self.quiet + 1
            if self.quiet >= self.end_after:
                self.active, self.quiet = False, 0
                self.recent.clear()
            return False
        if sum(self.recent) >= self.n:
            self.active, self.quiet = True, 0
            return True
        return False


@dataclass
class _Waiting:
    """A rate window whose brady and absence findings (and tachy ones, with the tachy check) wait for the beat
    check."""
    t: float
    found: list               # its counted findings of those families
    asystole: bool            # one of them is an asystole (sent at once, never held)
    analysed: dict = field(default_factory=dict)   # family -> the window could judge it (window agreement)


# A window that could not judge a voted family, while one of its findings waits (window agreement).
_UNSURE = object()


class DecisionLayer:
    def __init__(self, cfg: DecisionConfig | None = None):
        self.cfg = cfg or DecisionConfig()
        c = self.cfg
        self._shock = _Episode(c.shock_rule, c.shock_episode_end)
        self._shock_recent: deque = deque(maxlen=c.shock_rule[1])
        self._shock_pvt: deque = deque(maxlen=c.shock_rule[1])   # P(VT) per window, None if negative
        self._shock_alerted = False           # this episode's alert was sent
        self._shock_held = False              # this episode is held by the own-beat check
        self._own: deque = deque()            # (t, unlike, plausible) sent with shockable windows
        self._own_last = -np.inf
        self._own_since = None                # beats sent with every window since this time
        self.vfvt_held: list = []             # (t, evidence), one per held episode
        self._af = _Episode(c.af_rule, c.af_episode_end)
        self._lead = _Episode(c.lead_off_rule, c.shock_episode_end)
        self._poor = _Episode(c.poor_signal_rule, c.shock_episode_end)
        self._rate: dict = {}
        self._rate_level: dict = {}
        self._rate_sent: dict = {}            # family -> (t, kind) of the last alert its open episode sent
        self.gap_search_withheld: list = []   # (t, gap_search.Withheld) of windows that counted; never sent
        self.rate_report_windows: dict = {}
        self.no_data_windows = 0
        self.lead_off_windows = 0
        self.poor_signal_windows = 0
        self._last_af_alert = -np.inf
        self.af_windows = 0
        self.rhythm_windows = 0
        self.other_windows = 0
        self.alerts: list[Alert] = []
        # beats
        self._beats: deque = deque()          # (t, cls), usable windows only
        self._raw: deque = deque()            # (t, cls) as received, for naming
        self._last_beat_t = -np.inf
        self._last_raw_t = -np.inf
        self._last_beats_call = -np.inf
        self._coverage_start = None           # usable beats continuous since
        self.beat_counts = {"N": 0, "PAC": 0, "PVC": 0}
        self.daily_beats: dict = {}           # day index -> [beats, pvcs]
        self.peak_hour_burden = None          # (t, burden, beats)
        self._run: list = []                  # times of the current PVC run
        self.nsvt: list = []                  # (start, end, beats, bpm), under 30 s
        self.long_runs: list = []             # consecutive PVC runs of 30 s or more
        self._since_v = 0                     # normal beats since the last PVC
        self._cycles = {"bigeminy": 0, "trigeminy": 0}
        self.patterns = {"bigeminy": 0, "trigeminy": 0}
        self._vt_active = False
        self._vt_last_true = -np.inf
        self._vt_source = None                # what opened the WCT episode
        self.recording_requests: list = []
        self.ectopy_examples: list = []         # (kind, first beat, last beat, start, end), one per kind a day
        self._examples_kept: set = set()        # (day, kind)
        self.rate_windows = 0                   # every rate window seen (on_rate)
        self.rate_windows_analysed = 0          # ... gate-accepted, leads not off, no samples missing
        self.beat_windows = 0                   # every beat window seen (on_beats)
        self.beat_windows_analysed = 0          # ... the gate passed at the morphology line
        self._recordings_taken = 0
        # fast narrow rhythm: every event the tracker sent, and what became of it
        self.fast_narrow_log: list = []       # (t, kind, outcome, info)
        # ventricular rhythm by template (comparator verdicts per beat)
        self._tb: deque = deque()             # (t, unlike, plausible), usable windows only
        self._tb_last = -np.inf
        self._tb_cov = None                   # usable comparator beats continuous since
        # the patient's own beat, from the wide-baseline model (None: not known yet)
        self.baseline_wide = None
        self.baseline_p = None
        # the patient's QRS size on this patch's template (on_patch_template)
        self.patch_qrs_mv = None
        self._small_tries = 0
        self.runs = {"couplets": 0, "triplets": 0}
        # the beat model's check before brady and tachycardia alerts, and pauses with its switch (on_beat_check)
        self._bc_on = False                   # on from the first on_beat_check
        self._now = -np.inf                   # the latest time any input brought
        self._waiting: deque = deque()        # rate windows whose checked families wait (_checked_families)
        self._bc_beats: list = []             # final beat-model beats (samples), placed and floored
        self._bc_spans: list = []             # analysed beat-window spans (samples), merged
        self._bc_final = -1                   # beats and spans are final before this sample
        self._asys_told_t = -np.inf           # the latest asystole sent when its window came
        self.beat_check_counts = {"checked": 0, "unchecked": 0, "held_brady": 0, "held_pause": 0, "held_tachy": 0}
        # window agreement (cfg.rate_vote): each voted family's last windows, while no episode is open
        self._vote: dict = {}                 # family -> deque of a finding, None (no finding) or _UNSURE
        self.rate_vote_held = {f: 0 for f in VOTED_FAMILIES}     # windows whose finding waited for agreement
        self.rate_vote_unsure = {f: 0 for f in VOTED_FAMILIES}   # alerts an unsure window helped complete

    # ---------------------------------------------------------------- inputs
    def on_shockable(self, t: float, p_shockable: float, rate=None,
                     usable: bool = True, lead_off: bool | None = None,
                     beats=None, p_vt: float | None = None,
                     no_data: str | None = None) -> list[Alert]:
        """One ShockableNet window ending at t. beats: the detector's beats in
        this window, [(time_s, unlike, plausible)] as on_template_beats takes
        them, for the own-beat check; None when there is no template. p_vt:
        the namer's P(VT) for it, or None when the namer did not run; read
        only when the window is positive. no_data: samples of this window are
        missing, and why ("patch", "bluetooth" or "intended"; the module
        docstring, No data); the model did not run, so p_shockable is not
        read."""
        if no_data is not None and no_data not in CHECK_PATCH_DETAIL and no_data != "intended":
            raise ValueError(f"no_data {no_data!r}: one of patch, bluetooth, intended")
        out = []
        cause = no_data if no_data in CHECK_PATCH_DETAIL else "patch"
        if self._lead.step(lead_off is True or no_data in CHECK_PATCH_DETAIL):
            out.append(Alert(t, "check_patch", "info", "device", CHECK_PATCH_DETAIL[cause],
                             {"cause": cause, "audience": CHECK_PATCH_AUDIENCE}))
        if beats is None:
            self._own_since = None                            # a window without beats: start again
        else:
            if self._own_since is None:
                self._own_since = t - C.WINDOW_SEC["shockable"]
            for bt, un, pl in sorted((float(b[0]), bool(b[1]), bool(b[2])) for b in beats):
                if bt > self._own_last + C.BEAT_DEDUP_SEC:
                    self._own.append((bt, un, pl))
                    self._own_last = bt
        while self._own and self._own[0][0] < t - 2 * self._own_span():
            self._own.popleft()
        silenced = (lead_off is True or no_data is not None
                    or (self.cfg.gate_shockable_on_quality and not usable))
        positive = (not silenced) and p_shockable >= self.cfg.shock_threshold
        self._shock_recent.append(positive)
        self._shock_pvt.append(_probability(p_vt) if positive else None)
        started = self._shock.step(positive)
        if not self._shock.active:
            self._shock_alerted = self._shock_held = False
        if started or (self._shock_held and positive):
            hold, ev = self._own_beat_hold(t, keep=self._shock_held) if self.cfg.own_beat_check else (False, {})
            if hold:
                if not self._shock_held:                      # once per held episode
                    self._shock_held = True
                    ev["p_shockable"] = float(p_shockable)
                    req = self._keep_ecg(t, "VF/VT held: own beats")
                    ev["save_ecg"] = {"start": req.start, "end": req.end}
                    self.vfvt_held.append((t, ev))
            else:
                self._shock_held = False
                self._shock_alerted = True
                bpm = getattr(rate, "bpm", float("nan")) if rate is not None else float("nan")
                name, read = self._vfvt_name()
                kind = name if self.cfg.vfvt_naming else "VF/VT"
                out.append(Alert(t, kind, "critical", "shockable", VFVT_DETAIL[kind],
                                 {"p_shockable": float(p_shockable),
                                  "bpm": float(bpm) if np.isfinite(bpm) else None,
                                  "shadow_name": name,
                                  "p_vt": read,
                                  "beats_guess": self._vfvt_guess(t), **ev}))
        return self._emit(out)

    def _own_span(self) -> float:
        """The seconds the confirming windows cover: 5 s + (M - 1) x 2.5 s."""
        return C.WINDOW_SEC["shockable"] + (self.cfg.shock_rule[1] - 1) * C.WINDOW_STRIDE_SEC["shockable"]

    def _own_beat_hold(self, t: float, keep: bool = False) -> tuple:
        """(hold, evidence): did the patient's own beats keep coming through
        the windows that confirmed the episode? All of: beats sent with every
        window of the span; own beats with no gap over OWN_BEAT_MAX_GAP_SEC
        from its start to its end; every interval between them over
        60 / OWN_BEAT_MAX_BPM s (each beat under 150 bpm, not only their
        mean, so VT of which some beats look like the patient's own cannot
        pass for slow); and more than OWN_BEAT_MIN_SHARE of all the beats
        sent in the span.

        keep: the episode is already held (config.OWN_BEAT_KEEP_MEDIAN): the
        rate rule is then their median interval over 60 / OWN_BEAT_MAX_BPM s,
        so one false beat next to a real one does not end the hold, while a
        rhythm with half or more of its intervals fast still does."""
        lo = t - self._own_span()
        inside = [(bt, un, pl) for bt, un, pl in self._own if lo < bt <= t]
        own = [bt for bt, un, pl in inside if not un and pl]
        ev = {"own_beats": len(own), "all_beats": len(inside)}
        if self._own_since is None or self._own_since > lo + 1e-9 or len(own) < 2:
            return False, ev                                  # beats not seen over the whole span
        rr = np.diff(own)
        gap = float(np.max(np.diff([lo] + own + [t])))
        share = len(own) / len(inside)
        median_stage = keep and self.cfg.own_beat_keep_median
        ev.update(own_bpm=float(60.0 * (len(own) - 1) / (own[-1] - own[0])), own_max_gap=gap,
                  own_min_rr=float(np.min(rr)), own_median_rr=float(np.median(rr)), own_share=float(share),
                  stage="keep" if median_stage else "start")
        rr_used = float(np.median(rr)) if median_stage else float(np.min(rr))
        return (gap <= C.OWN_BEAT_MAX_GAP_SEC and rr_used > 60.0 / C.OWN_BEAT_MAX_BPM
                and share > C.OWN_BEAT_MIN_SHARE), ev

    def _shock_alert_open(self) -> bool:
        """A VF/VT alert was sent and its episode is still open."""
        return self._shock.active and self._shock_alerted

    def on_rhythm(self, t: float, probs, usable: bool = True,
                  lead_off: bool | None = None) -> list[Alert]:
        p_nsr, p_af, p_other = (float(v) for v in probs)
        if not usable or lead_off is True:
            self._af.step(False)
            return []
        self.rhythm_windows += 1
        is_af = p_af >= self.cfg.af_threshold
        self.af_windows += int(is_af)
        self.other_windows += int(not is_af and p_other >= max(p_nsr, p_af))
        out = []
        if self._af.step(is_af):
            if self._shock_alert_open() or self._vt_active:   # same event: VF/VT or WCT sent
                return []
            if t - self._last_af_alert >= self.cfg.af_realert_s:
                self._last_af_alert = t
                out.append(Alert(t, "AF/AFL", "warning", "rhythm",
                                 "possible atrial fibrillation or flutter; "
                                 "a doctor should confirm on a 12-lead ECG",
                                 {"p_af": p_af}))
        return self._emit(out)

    def on_rate(self, t: float, rate, usable: bool = True,
                lead_off: bool | None = None, complete: bool = True) -> list[Alert]:
        """One rate-engine window ending at t. lead_off: True, False, or None if unknown.

        With the beat check on (on_beat_check called), its brady findings (and
        tachy ones with cfg.beat_check_tachy, absence ones with
        cfg.beat_check_pause) wait for the beat model's beats and are decided
        from a later call; an asystole among them is sent now. The returned
        alerts can then include those of earlier windows, each with its own t.
        The families that do not wait are decided now, as with the check off."""
        self._now = max(self._now, float(t))
        notices = self._rate_notices(t, usable, lead_off, complete)
        found = self._counted(rate, usable, lead_off, complete)
        analysed = self._analysed(usable, lead_off, complete)
        self._keep_withheld(t, rate, usable, lead_off, complete)
        if not self._checking():
            return self._emit(notices + self._rate_step(t, found, tuple(RATE_FAMILIES), analysed=analysed))
        checked = self._checked_families()
        out = notices + self._rate_step(t, found, tuple(f for f in RATE_FAMILIES if f not in checked),
                                        analysed=analysed)
        late = [f for f in found if f.family in checked]
        asystole = any(f.kind == "asystole" for f in late)
        if asystole:
            out += self._asystole_now(t, late)
        self._waiting.append(_Waiting(float(t), late, asystole, analysed))
        out += self._release()
        self._trim()
        return self._emit(out)

    @staticmethod
    def _analysed(usable: bool, lead_off, complete: bool) -> dict:
        """For each voted family, whether this window could judge it: _counting's rule (rate findings in a
        gate-accepted window, absence findings with the leads on, the gate when unknown; nothing with the leads
        off or samples missing)."""
        if not complete or lead_off is True:
            return {f: False for f in VOTED_FAMILIES}
        return {"absence": bool(lead_off is False or usable), "brady": bool(usable)}

    def _rate_notices(self, t: float, usable: bool, lead_off, complete: bool) -> list:
        """The technical side of a rate window: its counts and the poor-signal notice."""
        self.rate_windows += 1
        if not complete:
            self.no_data_windows += 1
        elif lead_off is True:
            self.lead_off_windows += 1
        poor = complete and lead_off is not True and not usable
        self.poor_signal_windows += int(poor)
        self.rate_windows_analysed += int(complete and lead_off is not True and usable)
        if self._poor.step(poor):
            return [Alert(t, "poor_signal", "info", "device",
                          "the heart signal is unclear; heart-rate, AF, WCT and SVT alerts are "
                          "paused until it clears; press the patch on and keep still",
                          {"audience": "patient"})]
        return []

    def _counted(self, rate, usable: bool, lead_off, complete: bool) -> list:
        """The window's findings that count: rate findings in gate-accepted
        windows, absence findings with the leads on (the gate when unknown),
        nothing when the leads are off or samples are missing."""
        return self._counting(getattr(rate, "findings", []), usable, lead_off, complete)

    def _counting(self, findings, usable: bool, lead_off, complete: bool) -> list:
        """Those of these findings that count, by _counted's rule."""
        if not complete or lead_off is True:
            return []
        out = []
        for f in findings:
            counts = usable if f.basis == "rate" else (lead_off is False or (lead_off is None and usable))
            if not counts:
                continue
            if f.family in self.cfg.ventricular_hold and self.ventricular_activity():
                continue
            out.append(f)
        return out

    def _keep_withheld(self, t: float, rate, usable: bool, lead_off, complete: bool) -> None:
        """For the doctor's report data: each finding the second search for missed beats took away or lowered in
        this window (rate.gap_search.withheld, rules/gap_search.py), where it would have counted by _counted's rule.
        Nothing is sent and nothing else changes."""
        for w in getattr(getattr(rate, "gap_search", None), "withheld", None) or []:
            if self._counting([w.finding], usable, lead_off, complete):
                self.gap_search_withheld.append((float(t), w))

    def _rate_step(self, t: float, found: list, families: tuple, delay: float | None = None,
                   analysed: dict | None = None) -> list:
        """One window's counted findings for these families: the report counts,
        then each family's episode. delay: seconds after t that the window is
        decided, for a window that waited for the beat check. analysed: for
        each voted family, whether the window could judge it (window
        agreement; None: it could)."""
        worst: dict = {}         # family -> most urgent finding that is sent
        graded: dict = {}        # family -> most severe report-only finding
        for f in found:
            if f.family not in families:
                continue
            if f.notify:
                cur = worst.get(f.family)
                if cur is None or (NOTIFY_LEVELS.index(f.notify)
                                   > NOTIFY_LEVELS.index(cur.notify)):
                    worst[f.family] = f
            else:
                cur = graded.get(f.family)
                if cur is None or SEVERITY.index(f.severity) > SEVERITY.index(cur.severity):
                    graded[f.family] = f

        for family, f in graded.items():
            by_sev = self.rate_report_windows.setdefault(family, {})
            by_sev[f.severity] = by_sev.get(f.severity, 0) + 1

        out = []
        for family, key in RATE_FAMILIES.items():
            if family not in families:
                continue
            f = worst.get(family)
            alerting = f is not None
            ep = self._rate_episode(family)
            vote = None
            if self.cfg.rate_vote and family in VOTED_FAMILIES and not ep.active:
                f, vote = self._vote_step(family, f, analysed)
                alerting = f is not None
            started = ep.step(alerting)
            if not ep.active:
                self._rate_level.pop(family, None)
                self._rate_sent.pop(family, None)     # a new episode starts with nothing sent
                continue
            level = self._rate_level.get(family)
            escalated = (alerting and level is not None
                         and NOTIFY_LEVELS.index(f.notify) > NOTIFY_LEVELS.index(level))
            if not (started or escalated):
                continue
            self._rate_level[family] = f.notify
            severity = NOTIFY_SEVERITY[f.notify]
            if (self._shock_alert_open() or self._vt_active) and severity != "critical":
                continue
            if delay is not None and family == "absence" and (f.kind == "asystole" or t <= self._asys_told_t):
                continue          # asystole was sent when its window came; a pause before it is old news
            ev = {"value": float(f.value), "notify": f.notify}
            if delay is not None:
                ev["delay_s"] = delay
            if vote is not None:
                ev["vote"] = vote
            prev = self._rate_sent.get(family)
            if escalated and prev is not None:
                ev["replaces"] = {"t": prev[0], "kind": prev[1]}
            self._rate_sent[family] = (float(t), f.kind)
            out.append(Alert(t, f.kind, severity, "rate", f.detail, ev))
        return out

    def _vote_step(self, family: str, f, analysed: dict | None) -> tuple:
        """Window agreement (cfg.rate_vote = (n, m)) for a voted family with no
        episode open: this window's most urgent sending finding f (or None)
        joins the family's last m windows. Returns (the finding to send, the
        vote) once n of them agree, else (None, None). A window that could
        not judge the family joins as unsure while a finding waits, and then
        agrees (UNSURE sends); with none waiting it joins nothing. An asystole
        agrees at once. The finding sent is the most urgent waiting, the
        newest of equals."""
        n, m = self.cfg.rate_vote
        q = self._vote.get(family)
        if q is None or q.maxlen != m:
            q = self._vote[family] = deque(maxlen=m)
        judged = True if analysed is None else bool(analysed.get(family, True))
        if judged:
            q.append(f)
        elif any(x is not None and x is not _UNSURE for x in q):
            q.append(_UNSURE)
        waiting = [x for x in q if x is not None and x is not _UNSURE]
        unsure = sum(x is _UNSURE for x in q)
        if f is not None and judged and f.kind == "asystole":
            q.clear()
            return f, {"found": len(waiting), "unsure": unsure, "asystole": True}
        if waiting and len(waiting) + unsure >= n:
            q.clear()
            self.rate_vote_unsure[family] += int(unsure > 0)
            best = max(reversed(waiting), key=lambda x: NOTIFY_LEVELS.index(x.notify))
            return best, {"found": len(waiting), "unsure": unsure}
        if f is not None and judged:
            self.rate_vote_held[family] += 1
        return None, None

    def _rate_episode(self, family: str) -> _Episode:
        ep = self._rate.get(family)
        if ep is None:
            ep = self._rate[family] = _Episode(tuple(C.CONFIRMATION[RATE_FAMILIES[family]]),
                                               self.cfg.rate_episode_end)
        return ep

    # rate check by the beat model -------------------------------------------
    def on_beat_check(self, update) -> list[Alert]:
        """The beat model's beats for the rate check: one rules.beat_check.
        BeatUpdate per beat window, in order (BeatTrack.add_window), and one
        from BeatTrack.flush at the end. Turns the check on, then decides every
        waiting window whose beats are now final."""
        if not self.cfg.beat_check:
            return []
        self._bc_on = True
        self._now = max(self._now, float(update.t))
        self._bc_beats.extend(int(b) for b in np.asarray(update.beats, np.int64))
        for a, b in update.spans:
            self._add_span(int(a), int(b))
        self._bc_final = max(self._bc_final, int(update.final))
        out = self._release()
        self._trim()
        return self._emit(out)

    def flush(self) -> list[Alert]:
        """The end of a session: decide every window still waiting, with the
        check where its beats are final and cover it (call after
        on_beat_check(track.flush(signal)))."""
        return self._emit(self._release(flush=True))

    def _checking(self) -> bool:
        return self.cfg.beat_check and self._bc_on

    def _checked_families(self) -> tuple:
        """The families the beat check holds back, in RATE_FAMILIES order: absence with cfg.beat_check_pause,
        CHECKED_FAMILIES, and tachy with cfg.beat_check_tachy."""
        return ((PAUSE_CHECKED if self.cfg.beat_check_pause else ()) + CHECKED_FAMILIES
                + (TACHY_CHECKED if self.cfg.beat_check_tachy else ()))

    def _asystole_now(self, t: float, late: list) -> list:
        """Send this window's asystole now, unless the absence episode is sure
        to be open with asystole already told."""
        if self._asystole_told():
            return []
        f = next(f for f in late if f.kind == "asystole")
        self._asys_told_t = float(t)
        ev = {"value": float(f.value), "notify": f.notify, "delay_s": 0.0}
        prev = self._absence_sent_open()
        if prev is not None:
            ev["replaces"] = {"t": prev[0], "kind": prev[1]}
        # An asystole is the top of its family: nothing escalates past it, so it is not kept in _rate_sent.
        return [Alert(t, f.kind, NOTIFY_SEVERITY[f.notify], "rate", f.detail, ev)]

    def _absence_sent_open(self):
        """(t, kind) of the alert the absence episode sent, if that episode is sure to be still open; else None.
        Sure: run on from the decided windows over the waiting ones with each waiting pause counted as no finding
        (as _asystole_told), the case in which the episode is likeliest to end, it stays open. When it is not
        sure, the asystole names nothing: the phone keeps both alerts (task 9: only the decision layer says that
        two alerts are one event, and only when it knows)."""
        prev = self._rate_sent.get("absence")
        sim = copy.deepcopy(self._rate_episode("absence"))
        if prev is None or not sim.active:
            return None
        for w in self._waiting:
            sim.step(w.asystole)
            if not sim.active:
                return None
        return prev

    def _asystole_told(self) -> bool:
        """The absence episode is open, with asystole told, whatever the check
        does to the waiting windows: their episode run on from the decided
        windows with each waiting pause counted as no finding (an asystole is
        never held), the case in which the episode is likeliest to end."""
        sim = copy.deepcopy(self._rate_episode("absence"))
        told = sim.active and self._rate_level.get("absence") == "emergent"
        for w in self._waiting:
            sim.step(w.asystole)
            told = sim.active and (told or w.asystole)
        return told

    def _release(self, flush: bool = False) -> list:
        """Decide the waiting windows, oldest first, whose beats are final (or
        that waited too long, or all at flush)."""
        win = int(round(C.RULES_WINDOW_SEC * C.TARGET_FS))
        out = []
        while self._waiting:
            w = self._waiting[0]
            end = int(round(w.t * C.TARGET_FS))
            final = self._bc_final >= end
            if not (final or flush or self._now - w.t >= self.cfg.beat_check_max_wait):
                break
            self._waiting.popleft()
            found = w.found
            if final and self._covered(end - win, end):
                lo, hi = bisect.bisect_left(self._bc_beats, end - win), bisect.bisect_left(self._bc_beats, end)
                found, held = check_findings(found, report_from_beats(self._bc_beats[lo:hi], end - win, end),
                                             tachy=self.cfg.beat_check_tachy, pause=self.cfg.beat_check_pause)
                self.beat_check_counts["checked"] += 1
                self.beat_check_counts["held_brady"] += int(any(f.family == "brady" for f in held))
                self.beat_check_counts["held_pause"] += int(any(f.kind == "pause" for f in held))
                self.beat_check_counts["held_tachy"] += int(any(f.family == "tachy" for f in held))
            else:
                self.beat_check_counts["unchecked"] += 1
            out += self._rate_step(w.t, found, self._checked_families(), delay=round(self._now - w.t, 3),
                                   analysed=w.analysed or None)
        return out

    def _covered(self, a: int, b: int) -> bool:
        """Every sample in [a, b) is inside a beat window the beat model analysed."""
        return any(s <= a and e >= b for s, e in self._bc_spans)

    def _add_span(self, a: int, b: int) -> None:
        merged = []
        for s, e in sorted(self._bc_spans + [(a, b)]):
            if merged and s <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(merged[-1][1], e))
            else:
                merged.append((s, e))
        self._bc_spans = merged

    def _trim(self) -> None:
        """Forget beats and spans no waiting or future rate window can need
        (with one more wait's worth kept, in case rate windows lag)."""
        oldest = min(self._waiting[0].t, self._now) if self._waiting else self._now
        if not np.isfinite(oldest):
            return
        keep = int(round((oldest - self.cfg.beat_check_max_wait - C.RULES_WINDOW_SEC) * C.TARGET_FS))
        del self._bc_beats[:bisect.bisect_left(self._bc_beats, keep)]
        self._bc_spans = [(s, e) for s, e in self._bc_spans if e > keep]

    def on_beats(self, t: float, beats, usable: bool = True) -> list[Alert]:
        """One beat-model window. beats: [(time_s, "N" | "PAC" | "PVC")].

        usable: the gate passed this window at the morphology line
        (config.GATE_MIN_P["morphology"]).
        """
        self._last_beats_call = t
        self.beat_windows += 1
        self.beat_windows_analysed += int(bool(usable))
        incoming = sorted((float(bt), str(c)) for bt, c in beats)
        for bt, c in incoming:                              # for naming only
            if bt > self._last_raw_t + C.BEAT_DEDUP_SEC:
                self._raw.append((bt, c))
                self._last_raw_t = bt
        while self._raw and self._raw[0][0] < t - 2 * C.VFVT_NAMING_LOOKBACK_SEC:
            self._raw.popleft()

        if not usable:
            self._break_beats()
            return self._emit(self._vt_step(t, False))

        for bt, c in incoming:
            if bt <= self._last_beat_t + C.BEAT_DEDUP_SEC or c not in self.beat_counts:
                continue
            self._last_beat_t = bt
            if self._coverage_start is None:
                self._coverage_start = bt
            self._add_beat(bt, c)
        keep = max(C.PVC_BURDEN_WINDOW_SEC, C.VT_SUSTAINED_SEC)
        while self._beats and self._beats[0][0] < self._last_beat_t - keep:
            self._beats.popleft()
        self._update_hour_burden()
        return self._emit(self._vt_check(t))

    def on_fast_narrow(self, events, usable: bool = True,
                       lead_off: bool | None = None) -> list[Alert]:
        """Events from FastNarrowTracker (anything with .kind, .t and .info).
        usable: the gate accepted the window they belong to; lead_off as on_rate."""
        out = []
        for e in events:
            kind, t, info = e.kind, float(e.t), dict(getattr(e, "info", {}) or {})
            if kind not in ("alert", "report"):
                continue                                  # "template": the app stores it
            if "fast_narrow" in self.cfg.ventricular_hold and self._possible_vt_open():
                outcome = "held: ventricular"
            elif lead_off is True or not usable:
                outcome = "held: signal"
            elif kind == "report":
                outcome = "entered"
            elif self.baseline_wide and self._vt_active:  # this WCT was already sent
                outcome = "entered: WCT open"
            elif self.baseline_wide:                      # by width a WCT: critical, even
                outcome = "sent: WCT (wide baseline)"     # after a tachycardia warning
                self._vt_active, self._vt_last_true = True, t   # one WCT alert per event
                self._vt_source = "baseline"
                ev = {k: _num(info.get(k)) for k in ("bpm", "onset_drop", "rate_before",
                                                     "regular_ms", "lorenz", "share")}
                ev.update(baseline="wide", p_wide=_num(self.baseline_p))
                out.append(Alert(t, "WCT", "critical", "fast_narrow+baseline",
                                 "wide-complex tachycardia, possible VT: a sudden fast regular "
                                 "rhythm in a patient whose own beat is wide (bundle branch block "
                                 "or paced)", ev))
            elif self._tachy_told():
                outcome = "entered: rate alert open"
                self._keep_ecg(t, "fast_narrow")          # same episode: keep its ECG
            else:
                outcome = "sent"
                out.append(Alert(t, "fast_narrow", "warning", "fast_narrow",
                                 "fast regular heartbeat with the usual beat shape (possible SVT); "
                                 "a doctor should confirm on an ECG",
                                 {k: _num(info.get(k)) for k in ("bpm", "onset_drop", "rate_before",
                                                                 "regular_ms", "lorenz", "share")}))
            self.fast_narrow_log.append((t, kind, outcome, info))
        return self._emit(out)

    def set_baseline(self, wide: bool, p_wide: float | None = None) -> None:
        """The wide-baseline model's answer on this patch's template."""
        self.baseline_wide = bool(wide)
        self.baseline_p = None if p_wide is None else float(p_wide)

    def on_patch_template(self, t: float, qrs_mv: float | None) -> list[Alert]:
        """The patient's QRS size, peak to valley in mV, on a template the app
        has just made for this patch (template_pairs.patient_qrs_mv): at
        patch-on, and again after the patient moves the patch (a moved patch
        is a new patch-on: the app makes every template again).

        Under config.SMALL_QRS_MV the signal is small. The first small template
        asks the patient to move the patch ("small_signal", for the patient);
        when the next is small too, the caregiver is told once
        ("small_signal_persistent", for the caregiver). A template of normal
        size starts the count again. It turns no alert off. None (no template
        yet): nothing.
        """
        if qrs_mv is None or not np.isfinite(qrs_mv):
            return []
        self.patch_qrs_mv = float(qrs_mv)
        if qrs_mv >= C.SMALL_QRS_MV:
            self._small_tries = 0
            return []
        self._small_tries += 1
        ev = {"qrs_mv": round(float(qrs_mv), 3), "limit_mv": C.SMALL_QRS_MV, "try": self._small_tries}
        if self._small_tries == 1:
            return self._emit([Alert(t, "small_signal", "info", "device",
                                     "the heartbeat signal is small; move the patch to its place "
                                     "and press it on firmly", {**ev, "audience": "patient"})])
        if self._small_tries == C.SMALL_QRS_TRIES:
            return self._emit([Alert(t, "small_signal_persistent", "info", "device",
                                     "the heartbeat signal stays small; heart-rate alerts are less "
                                     "reliable for this patient", {**ev, "audience": "caregiver"})])
        return []

    def on_template_beats(self, t: float, beats, usable: bool = True,
                          lead_off: bool | None = None) -> list[Alert]:
        """Comparator verdicts: [(time_s, unlike, plausible)] for the detector's
        beats in one window, as bar C made them:
            unlike    = score > checkpoint info["threshold"]  (strictly above)
            plausible = models.template_comparator.plausible(
                            size_ratio(beat, template), info["size_limits"])
        usable: the gate accepted the window; lead_off as on_rate."""
        if not usable or lead_off is True:
            self._tb.clear()
            self._tb_cov = None
            return self._emit(self._vt_step(t, False))
        for bt, un, pl in sorted((float(b[0]), bool(b[1]), bool(b[2])) for b in beats):
            if bt <= self._tb_last + C.BEAT_DEDUP_SEC:
                continue
            self._tb_last = bt
            if self._tb_cov is None:
                self._tb_cov = bt
            self._tb.append((bt, un, pl))
        while self._tb and self._tb[0][0] < self._tb_last - C.VT_SUSTAINED_SEC - 5.0:
            self._tb.popleft()
        return self._emit(self._template_vt_check(t))

    def _template_vt_check(self, t: float) -> list:
        if self._tb_cov is None or not self._tb:
            return self._vt_step(t, False)
        ref = self._tb[-1][0]
        lo = ref - C.VT_SUSTAINED_SEC
        if self._tb_cov > lo + 60.0 / C.VT_MIN_BPM:          # not 30 s of usable beats yet
            return self._vt_step(ref, False)
        win = [b for b in self._tb if b[0] >= lo]
        span = win[-1][0] - win[0][0] if len(win) > 1 else 0.0
        if span < C.VT_SUSTAINED_SEC - 60.0 / C.VT_MIN_BPM:
            return self._vt_step(ref, False)
        n = len(win)
        bpm = 60.0 * (n - 1) / span
        sized = sum(pl for _, _, pl in win) / n
        share = sum(un and pl for _, un, pl in win) / n
        ok = bpm > C.VT_MIN_BPM and sized >= C.VT_SUSTAINED_PVC_FRACTION and share >= C.VT_SUSTAINED_PVC_FRACTION
        return self._vt_step(ref, ok, share, bpm, source="template")

    def _possible_vt_open(self) -> bool:
        """ShockableNet saw danger, or a WCT episode is open that is not the
        tracker's own (wide baseline): then the tracker's events are held."""
        return (self._shock_alert_open() or any(self._shock_recent)
                or (self._vt_active and self._vt_source != "baseline"))

    def _tachy_told(self) -> bool:
        """A sustained-tachycardia notification is open (sent, episode not over). One still waiting for the beat
        check (cfg.beat_check_tachy) is not: it may yet be held."""
        ep = self._rate.get("tachy")
        return bool(ep is not None and ep.active and "tachy" in self._rate_level)

    def take_recording_requests(self) -> list:
        """Recording requests not yet handed to the app."""
        new = self.recording_requests[self._recordings_taken:]
        self._recordings_taken = len(self.recording_requests)
        return new

    # beat helpers ---------------------------------------------------------
    def _add_beat(self, bt: float, c: str) -> None:
        self._beats.append((bt, c))
        self.beat_counts[c] += 1
        day = self.daily_beats.setdefault(int(bt // C.PVC_BURDEN_DAILY_SEC), [0, 0])
        day[0] += 1
        day[1] += int(c == "PVC")
        if c == "PVC":
            self._run.append(bt)
        else:
            self._close_run()
        if c == "PAC":
            self._example("PAC", bt, bt)
        self._pattern_step(c)

    def _close_run(self) -> None:
        run, self._run = self._run, []
        if len(run) == 1:
            self._example("PVC", run[0], run[0])
        elif len(run) == 2:
            self.runs["couplets"] += 1
            self._example("couplet", run[0], run[-1])
        elif len(run) == 3:
            self.runs["triplets"] += 1
            self._example("triplet", run[0], run[-1])
        if len(run) < C.VT_MIN_BEATS:
            return
        dur = run[-1] - run[0]
        bpm = 60.0 * (len(run) - 1) / dur if dur > 0 else float("inf")
        if bpm <= C.VT_MIN_BPM:
            return
        if dur < C.VT_SUSTAINED_SEC:
            self.nsvt.append((run[0], run[-1], len(run), bpm))
            self._example("NSVT", run[0], run[-1])
        else:
            self.long_runs.append((run[0], run[-1], len(run), bpm))

    def _pattern_step(self, c: str) -> None:
        if c == "PVC":
            # A unit is (N PVC) or (N N PVC). The first unit of a pattern may
            # follow any number of normal beats; the ones after it must keep
            # the exact spacing, or the pattern restarts from this unit.
            for name, normals in (("bigeminy", 1), ("trigeminy", 2)):
                if self._since_v == normals and self._cycles[name] > 0:
                    self._cycles[name] += 1
                elif self._since_v >= normals:
                    self._cycles[name] = 1
                else:
                    self._cycles[name] = 0
                if self._cycles[name] == C.ECTOPY_PATTERN_MIN_CYCLES:
                    self.patterns[name] += 1
                    k = (normals + 1) * C.ECTOPY_PATTERN_MIN_CYCLES     # the beats of those cycles, this PVC last
                    first = self._beats[-k][0] if len(self._beats) >= k else self._beats[0][0]
                    self._example(name, first, self._beats[-1][0])
            self._since_v = 0
        elif c == "N":
            self._since_v += 1
        else:                                   # a PAC breaks the alternation
            self._since_v = 0
            self._cycles = {k: 0 for k in self._cycles}

    def _break_beats(self) -> None:
        """A gap: close what was seen, start runs and patterns afresh."""
        self._close_run()
        self._since_v = 0
        self._cycles = {k: 0 for k in self._cycles}
        self._coverage_start = None

    def _update_hour_burden(self) -> None:
        if not self._beats:
            return
        end = self._last_beat_t
        lo = end - C.PVC_BURDEN_WINDOW_SEC
        recent = [c for bt, c in self._beats if bt > lo]
        # a full hour of beats (within a minute), and enough of them
        if len(recent) < C.PVC_BURDEN_MIN_BEATS or end - self._beats[0][0] < C.PVC_BURDEN_WINDOW_SEC - 60:
            return
        burden = recent.count("PVC") / len(recent)
        if self.peak_hour_burden is None or burden > self.peak_hour_burden[1]:
            self.peak_hour_burden = (end, burden, len(recent))

    def _vt_check(self, t: float) -> list:
        if self._coverage_start is None or not self._beats:
            return self._vt_step(t, False)
        ref = self._last_beat_t
        lo = ref - C.VT_SUSTAINED_SEC
        if self._coverage_start > lo + 60.0 / C.VT_MIN_BPM:     # not 30 s of usable beats yet
            return self._vt_step(ref, False)
        win = [(bt, c) for bt, c in self._beats if bt >= lo]
        span = win[-1][0] - win[0][0] if len(win) > 1 else 0.0
        if span < C.VT_SUSTAINED_SEC - 60.0 / C.VT_MIN_BPM:
            return self._vt_step(ref, False)
        frac = sum(c == "PVC" for _, c in win) / len(win)
        bpm = 60.0 * (len(win) - 1) / span
        ok = frac >= C.VT_SUSTAINED_PVC_FRACTION and bpm > C.VT_MIN_BPM
        return self._vt_step(ref, ok, frac, bpm)

    def _vt_step(self, t: float, ok: bool, frac=None, bpm=None, source: str = "beats") -> list:
        out = []
        if ok:
            if not self._vt_active:
                self._vt_active = True
                self._vt_source = source
                if not self._shock_alert_open():    # rule: one alert per event
                    if source == "template":
                        out.append(Alert(t, "WCT", "critical", "template",
                                         "wide-complex tachycardia, possible VT: beats unlike "
                                         "the patient's own, over 100 bpm, held for 30 s",
                                         {"unlike_share": float(frac), "bpm": float(bpm)}))
                    else:
                        out.append(Alert(t, "WCT", "critical", "beats",
                                         "wide-complex tachycardia, possible VT: "
                                         "ventricular beats held for 30 s",
                                         {"pvc_fraction": float(frac), "bpm": float(bpm)}))
            self._vt_last_true = t
        elif self._vt_active and t - self._vt_last_true > C.VT_SUSTAINED_SEC:
            self._vt_active = False
        return out

    def _vfvt_name(self) -> tuple:
        """The namer's name for the alert being raised, and the P(VT) it read.

        The windows read are the positive ones since the episode's
        confirmation last started (the last m at most): the ones that
        confirmed this alert. Each is named on its own with the zone, the way
        the namer was evaluated; the alert is named only when all agree.
        """
        lo, hi = self.cfg.vfvt_zone
        n = len(self._shock.recent)
        read = [p for p in list(self._shock_pvt)[-n:] if p is not None] if n else []
        names = {"VT" if p >= hi else "VF" if p <= lo else "VF/VT" for p in read}
        name = names.pop() if len(names) == 1 else "VF/VT"
        return name, [p if np.isfinite(p) else None for p in read]

    def _vfvt_guess(self, t: float) -> str:
        """The beat rule: VT / VF / VF/VT from the beats of the last few
        seconds. Evidence only ("beats_guess"); the namer gives the name."""
        lb = C.VFVT_NAMING_LOOKBACK_SEC
        if self._last_beats_call < t - lb:          # no beat-model output for it
            return "VF/VT"
        recent = [c for bt, c in self._raw if t - lb <= bt <= t]
        if not recent:
            return "VF"
        run = best = 0
        for c in recent:
            run = run + 1 if c == "PVC" else 0
            best = max(best, run)
        return "VT" if best >= C.VT_MIN_BEATS else "VF/VT"

    def ventricular_activity(self) -> bool:
        """ShockableNet saw danger recently, its alert is still open, or a
        WCT episode is open."""
        return self._shock_alert_open() or any(self._shock_recent) or self._vt_active

    # --------------------------------------------------------------- outputs
    def report(self) -> dict:
        n = self.rhythm_windows
        return {"rhythm_windows": n,
                "af_windows": self.af_windows,
                "af_burden": self.af_windows / n if n else 0.0,
                "af_minutes": self.af_windows * C.WINDOW_STRIDE_SEC["rhythm"] / 60.0,
                "other_windows": self.other_windows,
                "rate_report_windows": {k: dict(v) for k, v in self.rate_report_windows.items()},
                "no_data_windows": self.no_data_windows,
                "lead_off_windows": self.lead_off_windows,
                "poor_signal_windows": self.poor_signal_windows,
                "beats": dict(self.beat_counts),
                "pac_count": self.beat_counts["PAC"],
                "pvc_burden": self._burden_report(),
                "nsvt": len(self.nsvt),
                "couplets": self.runs["couplets"],
                "triplets": self.runs["triplets"],
                "baseline_wide": self.baseline_wide,
                "patch_qrs_mv": self.patch_qrs_mv,
                "small_signal": bool(self.patch_qrs_mv is not None and self.patch_qrs_mv < C.SMALL_QRS_MV),
                "nsvt_runs": list(self.nsvt),
                "long_vt_runs": list(self.long_runs),
                "bigeminy_episodes": self.patterns["bigeminy"],
                "trigeminy_episodes": self.patterns["trigeminy"],
                "ectopy_examples": [dict(zip(("kind", "first_beat", "last_beat", "start", "end"), e))
                                    for e in self.ectopy_examples],
                "analysis_hours": self._analysis_hours(),
                "recording_requests": [(r.t, r.start, r.end, r.reason, r.shadow_name)
                                       for r in self.recording_requests],
                "fast_narrow": self._fast_narrow_report(),
                "vfvt_held": [(t, dict(ev)) for t, ev in self.vfvt_held],
                "gap_search_withheld": [(t, w.as_dict()) for t, w in self.gap_search_withheld],
                "beat_check": {**self.beat_check_counts, "waiting": len(self._waiting)},
                "rate_vote": {"rule": list(self.cfg.rate_vote) if self.cfg.rate_vote else None,
                              "held": dict(self.rate_vote_held), "unsure": dict(self.rate_vote_unsure)},
                "alerts": [(a.t, a.kind, a.severity) for a in self.alerts]}

    def _fast_narrow_report(self) -> dict:
        """For the doctor: every alert sent and every entry, with its numbers,
        and how many events were held."""
        log = self.fast_narrow_log
        return {"alerts": [(t, info) for t, k, o, info in log if k == "alert" and o == "sent"],
                "wct_wide_baseline": [(t, info) for t, k, o, info in log
                                      if o == "sent: WCT (wide baseline)"],
                "entries": [(t, info) for t, k, o, info in log if o.startswith("entered")],
                "held": sum(o.startswith("held") for _, _, o, _ in log)}

    def _burden_report(self) -> dict:
        def tier(b):
            names = [k for k, v in C.PVC_BURDEN.items() if b >= v]
            return names[-1] if names else ""
        daily = {}
        for day, (n, v) in sorted(self.daily_beats.items()):
            if n >= C.PVC_BURDEN_MIN_BEATS:
                daily[day] = {"beats": n, "pvc": v, "burden": v / n, "tier": tier(v / n)}
        peak = None
        if self.peak_hour_burden is not None:
            t, b, n = self.peak_hour_burden
            peak = {"t": t, "burden": b, "beats": n, "tier": tier(b)}
        return {"peak_hour": peak, "daily": daily}

    def _example(self, kind: str, first: float, last: float) -> None:
        """The first finding of this kind each day: one example strip for the doctor's report (ECG saving)."""
        key = (int(first // C.PVC_BURDEN_DAILY_SEC), kind)
        if key in self._examples_kept:
            return
        self._examples_kept.add(key)
        start = first - C.EXAMPLE_STRIP_LEAD_SEC
        end = start + C.EXAMPLE_STRIP_SEC
        self.recording_requests.append(RecordingRequest(last, start, end, f"example:{kind}"))
        self.ectopy_examples.append((kind, first, last, start, end))

    def _analysis_hours(self) -> dict:
        """Hours of signal: each rate window adds one stride (2.5 s), each beat window one beat stride (10 s)."""
        r, b = C.RULES_STRIDE_SEC / 3600.0, C.WINDOW_STRIDE_SEC["beat"] / 3600.0
        return {"rate": {"monitored": self.rate_windows * r, "analysed": self.rate_windows_analysed * r,
                         "poor_signal": self.poor_signal_windows * r, "lead_off": self.lead_off_windows * r,
                         "no_data": self.no_data_windows * r},
                "beats": {"analysed": self.beat_windows_analysed * b,
                          "poor_signal": (self.beat_windows - self.beat_windows_analysed) * b}}

    def _keep_ecg(self, t: float, reason: str, shadow_name: str | None = None) -> RecordingRequest:
        req = RecordingRequest(t, t - C.ECG_SAVE_BEFORE_SEC, t + C.ECG_SAVE_AFTER_SEC,
                               reason, shadow_name)
        self.recording_requests.append(req)
        return req

    def _emit(self, out: list[Alert]) -> list[Alert]:
        for a in out:
            if a.kind in RECORD_ON:
                req = self._keep_ecg(a.t, a.kind, a.evidence.get("shadow_name"))
                a.evidence["save_ecg"] = {"start": req.start, "end": req.end}
            if a.source != "device":                      # who is told (Rate rules); notices name their audience
                a.evidence["caregiver"] = "ask_patient_first" if a.kind in C.ASK_PATIENT_FIRST else "now"
                a.evidence["advice"] = "symptoms"
        self.alerts.extend(out)
        return out


def _num(v):
    """A plain float for the alert's evidence; None for NaN or missing."""
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if np.isfinite(f) else None


def _probability(p) -> float:
    """p as a probability, or NaN when missing or outside 0 to 1 (no name)."""
    try:
        p = float(p)
    except (TypeError, ValueError):
        return float("nan")
    return p if 0.0 <= p <= 1.0 else float("nan")


# what each name of a ShockableNet alert tells the person
CHECK_PATCH_DETAIL = {
    "patch": "the patch seems detached; press it back on",
    "bluetooth": "the phone lost the patch; bring the phone closer",
}
# who gets check_patch: the patient and the caregiver, the same app notification at once (the team, 16 Dec 2026)
CHECK_PATCH_AUDIENCE = "patient_and_caregiver"
VFVT_DETAIL = {
    "VF/VT": "life-threatening ventricular rhythm: ventricular fibrillation or tachycardia",
    "VF": "life-threatening ventricular rhythm: ventricular fibrillation",
    "VT": "life-threatening ventricular rhythm: ventricular tachycardia",
}

# notification level -> alert severity
NOTIFY_SEVERITY = {"urgent": "warning", "emergent": "critical"}

# rate family -> its config.CONFIRMATION entry
RATE_FAMILIES = {
    "absence": "asystole",
    "brady": "extreme_brady",
    "tachy": "extreme_tachy",
    "fast_narrow": "fast_narrow",
}

# The families the beat check can hold back (rules/beat_check.check_findings):
# decided when the beat model's beats are final. The others are decided at once.
# The absence family joins them with DecisionConfig.beat_check_pause
# (config.BEAT_CHECK_PAUSE, off) and the tachy family with
# DecisionConfig.beat_check_tachy (config.BEAT_CHECK_TACHY):
# DecisionLayer._checked_families.
PAUSE_CHECKED = ("absence",)
CHECKED_FAMILIES = ("brady",)
TACHY_CHECKED = ("tachy",)

# The families window agreement (DecisionConfig.rate_vote) holds: pause and
# bradycardia. An asystole in the absence family is never held.
VOTED_FAMILIES = ("absence", "brady")
