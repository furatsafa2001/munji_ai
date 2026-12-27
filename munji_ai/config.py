"""Central configuration for the MUNJI ECG pipeline.

Every tunable constant lives here. Nothing downstream should hardcode a
sampling rate, window length, or filter cutoff.
"""

from pathlib import Path

# --------------------------------------------------------------------- paths
DATA_ROOT = Path("data")
RAW_DIR = DATA_ROOT / "raw"          # untouched PhysioNet downloads
CACHE_DIR = DATA_ROOT / "cache"      # resampled / filtered numpy arrays
SPLIT_DIR = DATA_ROOT / "splits"     # patient-level split manifests

# ------------------------------------------------------------------ sampling
# Training runs at 250 Hz: MITDB/AFDB/CUDB/VFDB/Icentia are natively 250 or
# resample to it cleanly. The patch firmware sets the MAX30003 to exactly
# 250 samples/s (CNFG_GEN FMSTR=01, CNFG_ECG RATE=01), the same rate the app
# and the .ecg file use, so inference needs no resampling.
# If the firmware rate ever changes, DEVICE_FS changes with it and inference
# must resample DEVICE_FS -> TARGET_FS.
TARGET_FS = 250
DEVICE_FS = 250

# -------------------------------------------------------------------- filters
# Two independent paths, deliberately.
#
# DIAGNOSTIC (0.05 Hz high-pass, per AHA/AAMI diagnostic-bandwidth
# convention) applies to the public databases only. The MAX30003 filters
# on chip. Today's device (ProtoCentral board) has its 0.5 Hz digital
# high-pass on (CNFG_ECG DHPF=1, DLPF=01, 0x405000), so its signal is
# already in the monitoring band. The new board has it off (0x401000) and
# an analog high-pass at 0.01 Hz or lower (docs/patch_filter.md, decided
# 26 December 2026). ST analysis is out of scope (single lead).
#
# MODEL is the standard monitoring band, the band today's chip applies; on
# the new board only the app's filter gives it. Model inputs use this path.
DIAGNOSTIC_BAND = (0.05, 40.0)
MODEL_BAND = (0.5, 40.0)

# The notch every cached window went through (preprocess.model_path and
# diagnostic_path). 50 Hz is not the Saudi grid: Saudi Arabia runs at 60 Hz.
# It stays 50 on purpose. It is part of every cache's fingerprint
# (windows.config_hash), so changing it would rebuild every cache and repeat
# every evaluation, for a filter that barely touches the model band: the
# 0.5-40 Hz band-pass sits below both 50 and 60 Hz, and the patch's MAX30003
# already low-passes at 40 Hz on chip. tests/test_device_notch.py measures it.
MAINS_HZ = 50.0
# The notch the device side runs: the app's filter (pipeline.app_model_path).
# The local grid, 60 Hz in Saudi Arabia, so it removes the interference that
# is actually there. Inside the model band it differs from the training notch
# by under 0.06 dB (tests/test_device_notch.py), so the models see the same
# signal. Not in any cache's fingerprint.
DEVICE_MAINS_HZ = 60.0
NOTCH_Q = 30.0
FILTER_ORDER = 4
# The app's filter (inference.pipeline.app_model_path): the training filter's
# own zero-phase response, run on the stream. Forward over the samples as they
# come; back to front over each APP_FILTER_BLOCK_SEC once
# APP_FILTER_LOOKAHEAD_SEC more has arrived, so a sample is final 4 to 4.5 s
# after it arrives. experiments/filter_window_eval.py (14 Dec 2026): at 4 s,
# RhythmNet's and ShockableNet's alerts were the training filter's exactly
# (83 of 83 sustained VF/VT episodes, 0.144 false alarms per patient-day, 180
# of 187 AF episodes of 6 min or more, 2 false AF alerts on nsrdb); at 2 s,
# one more false AF alert on nsrdb. The forward-only filter had failed
# (experiments/filter_path_eval.py). Not in any cache's fingerprint.
APP_FILTER_BLOCK_SEC = 0.5
APP_FILTER_LOOKAHEAD_SEC = 4.0

# -------------------------------------------------------------------- windows
# Length in seconds per pipeline stage. Rationale in the detection matrix.
WINDOW_SEC = {
    "quality": 5.0,     # signal quality gate
    # 20 s, matching Sensors 2026 (MDPI 26/2/513), whose 1D U-Net reports
    # QRS sensitivity and precision up to 0.999 on this window length. Judging
    # a beat "premature" needs the surrounding rhythm, not just the complex, so
    # a longer window carries information a shorter one cannot. Segmentation
    # also wastes less at the edges: one boundary per 20 s instead of per 8 s.
    "beat": 20.0,       # beat classifier (PVC / PAC), per the reference paper
    "rhythm": 30.0,     # AF — needs enough RR intervals to judge irregularity
    "shockable": 5.0,   # VF / wide-complex, per EC57 convention
}
WINDOW_STRIDE_SEC = {
    "quality": 5.0,
    "beat": 10.0,       # 50% overlap — beats near edges get a second chance
    "rhythm": 15.0,
    "shockable": 2.5,
}


def window_samples(stage: str) -> int:
    return int(round(WINDOW_SEC[stage] * TARGET_FS))


def stride_samples(stage: str) -> int:
    return int(round(WINDOW_STRIDE_SEC[stage] * TARGET_FS))


# --------------------------------------------------------------------- splits
SPLIT_FRACTIONS = {"train": 0.70, "val": 0.15, "test": 0.15}
SPLIT_SEED = 20260817

# MITDB, by the inter-patient division of de Chazal et al. (2004): DS1 to
# develop on, DS2 held out. Published inter-patient results report on DS2, so
# training on DS1 keeps every comparison valid. Agreed with the decision-layer
# side (Nov 2026) on three conditions:
#   DS1 is for the beat model only: no other stage reads it.
#   202 is the same subject as 201 (PhysioNet) but sits in DS2; it moves to
#   DS1 with 201, and DS2 without it is the end-to-end test.
#   The four paced records (102, 104, 107, 217) are in neither half, as AAMI
#   EC57 excludes them; they are used nowhere.
MITDB_DS1 = ("101", "106", "108", "109", "112", "114", "115", "116", "118",
             "119", "122", "124", "201", "203", "205", "207", "208", "209",
             "215", "220", "223", "230")
MITDB_DS2 = ("100", "103", "105", "111", "113", "117", "121", "123", "200",
             "202", "210", "212", "213", "214", "219", "221", "222", "228",
             "231", "232", "233", "234")
MITDB_PACED = ("102", "104", "107", "217")
MITDB_MOVED_TO_DS1 = ("202",)
# DS1 records that validate the beat model rather than train it. Hashing by
# patient put all four bundle branch block records in train, leaving nothing
# to check BBB on before the final test. Rule, fixed before any training: for
# each block type, the record that also carries ventricular runs trains (207,
# 105-beat run; 124, 18-beat run) and the other validates (109 LBBB, 118 RBBB).
# 101, 115 and 122 are where the hash put them (val, or test, which DS1 has none
# of). Beat counts per record: tools run on 23 Nov 2026 over the annotations.
MITDB_DS1_VAL = ("101", "109", "115", "118", "122")

# ---------------------------------------------------- beat segmentation masks
# The beat classifier predicts a per-sample mask rather than one label per
# window, so it needs no R-peak detector at inference. Annotations give only
# the R-peak index, so a region is painted around each one.
#
# Widths are deliberately class-dependent and physiological: a normal QRS is
# under 120 ms, a ventricular ectopic beat is wider. The model learning to
# paint wider regions for PVCs is the intended behaviour — width is the
# discriminating feature on a single lead.
BEAT_CLASSES = ("background", "N", "PAC", "PVC")
BEAT_CLASS_ID = {c: i for i, c in enumerate(BEAT_CLASSES)}
QRS_HALFWIDTH_MS = {"N": 50.0, "PAC": 50.0, "PVC": 70.0}

# Real QRS complexes that belong to none of the three classes. AAMI EC57 puts
# fusion beats (F) in class F, and paced beats (/), fusions of paced and normal
# (f) and unclassifiable beats (Q) in class Q; neither class is one MUNJI
# reports. The rest are WFDB beat codes outside the AAMI mapping (? not
# classified, B bundle branch block unspecified, r R-on-T, n supraventricular
# escape), left unmapped until a source settles their class.
#
# Their samples were painted background, which taught the model that a real
# complex is "no beat" (MITDB 208 alone carries 373 fusion beats). They are now
# painted BEAT_IGNORE_ID: left out of the loss, the class weights and every
# score, so the model is neither rewarded nor punished for what it says there.
# The half-width is the widest class's: these beats are wide.
BEAT_IGNORE_ID = 255
BEAT_IGNORE_SYMBOLS = ("F", "/", "f", "Q", "?", "B", "r", "n")
BEAT_IGNORE_HALFWIDTH_MS = 70.0

# Predicted mask regions narrower than this are dropped before beats are read
# off the mask. A real QRS spans about 100 ms; anything much narrower is a
# patch of uncertainty, not a complex.
#
# Measured on the full validation split: 60 ms lifts beat F1 from 0.793 to
# 0.846 and PVC precision from 0.798 to 0.934, costing 0.005 of QRS
# sensitivity. 80 ms gives the same F1 while losing twice as much sensitivity.
BEAT_MIN_REGION_MS = 60.0

# ------------------------------------------------------------------ PVC burden
# Share of beats in a period that are ventricular. The thresholds come from
# published consensus, not from this project:
#
#   2017 AHA/ACC/HRS expert consensus   >= 15% of daily heartbeats
#   2014 EHRA/HRS/APHRS expert consensus >= 10,000 PVCs per 24 h
#   Reviewed series                      no cardiomyopathy below 10%
#
# A commercial insertable monitor using the 10% threshold reported 84%
# patient-level sensitivity at 100% PPV against 24-hour Holter.
PVC_BURDEN = {"info": 0.05, "warning": 0.10, "critical": 0.15}

# The window burden is measured over. Burden is defined clinically over 24
# hours, and a short window means something different: 20 seconds of bigeminy
# is 50% burden and is not a finding. One hour is the shortest period that is
# not dominated by a single run; the daily figure is the one that matches the
# literature and the one a clinician will ask for.
PVC_BURDEN_WINDOW_SEC = 3600.0
PVC_BURDEN_DAILY_SEC = 86400.0

# Below this many beats the percentage is noise. Ten PVCs out of thirty beats
# is 33% and tells you nothing.
PVC_BURDEN_MIN_BEATS = 200

# ------------------------------------------------- ventricular rhythms from beats
# Read off the beat model's labels by the decision layer (on_beats).
#
# VT, by definition. 2017 AHA/ACC/HRS ventricular arrhythmia guideline,
# definitions table: VT is 3 or more consecutive complexes of ventricular
# origin at more than 100 bpm (cycle length under 600 ms); sustained when it
# lasts more than 30 s, nonsustained when it ends on its own before.
#
# Sustained VT alerts as emergent: in the 26,438-patient MCOT series above,
# wide-complex tachycardia was among the potentially emergent events.
VT_MIN_BEATS = 3
VT_MIN_BPM = 100.0              # strictly above
VT_SUSTAINED_SEC = 30.0

# Sustained VT is read as "at least this share of the last 30 s of beats is
# ventricular", not "every beat". Engineering, not clinical: the beat model
# misses some PVCs, and one missed PVC splits a strict consecutive run into
# short pieces that never reach 30 s, so a long VT never alerts.
# eval/vt_run_simulation.py measured that effect; 0.80 tolerates about one
# missed PVC in five.
VT_SUSTAINED_PVC_FRACTION = 0.80

# Bigeminy: a PVC alternating with a normal beat; trigeminy: every third beat a
# PVC (StatPearls, "Premature Ventricular Contraction", NCBI Bookshelf). The
# minimum of three repeated cycles is a detection convention used by
# arrhythmia-analysis software (e.g. US patent 12268527: "at least three
# consecutive pairs ... are required"), not a guideline value.
ECTOPY_PATTERN_MIN_CYCLES = 3

# Beat windows overlap (20 s every 10 s), so a beat arrives twice with its time
# shifted by a few ms. Two beats closer than this are one. Engineering: under
# the 200 ms refractory period QRS detectors use (Pan and Tompkins 1985),
# over the jitter of a mask centre between windows.
BEAT_DEDUP_SEC = 0.15

# Keep the patient's template up to date (rules/beat_match.TemplateUpdater):
# a second, current template re-made as ICDs re-make theirs. Measured in
# experiments/template_update.py (normal beats called unlike 9-11% -> 4-5%,
# no template learnt from VT). Off in the SVT tracker until the SVT results
# are checked with it (experiments/fast_narrow_template.py --template-update).
TEMPLATE_UPDATE = False

# ECG saved around an emergency alert (VF/VT, asystole, profound bradycardia,
# sustained VT) and the SVT alert (fast_narrow): the decision layer asks, the app
# saves. Team decision to auto-save a short strip around these events so the
# doctor sees what triggered the alert; for SVT, the client's request (26
# November 2026); for profound bradycardia, the team's (13 December 2026): it is
# an emergency like the others, and the strip lets the doctor tell a real block
# from beats the detector missed, the cause of 86% of the false rate alerts
# (experiments/rate_alert_why.py). A brady alert is decided up to
# BEAT_CHECK_MAX_WAIT_SEC after its window (the beat model check), so its strip
# can start up to 50 s before the request: the app keeps at least
# ECG_KEEP_MIN_SEC of signal.
ECG_SAVE_BEFORE_SEC = 30.0
ECG_SAVE_AFTER_SEC = 30.0
# One example strip of each kind of ectopic beat finding (PVC, couplet,
# triplet, NSVT, bigeminy, trigeminy, PAC) per day, for the doctor's report (the
# client's choice, 13 December 2026: counts as they are, each with an example
# the doctor checks by eye, since no technician reviews them; docs/alerts.md).
# 10 s, the length of a standard 12-lead ECG's rhythm strip; starting 2 s before
# the finding's first beat, so the beats before it and its onset show. Ours.
EXAMPLE_STRIP_SEC = 10.0
EXAMPLE_STRIP_LEAD_SEC = 2.0
# The signal the app keeps, so any strip asked for can still be saved: an NSVT
# just under VT_SUSTAINED_SEC (30 s) is seen in a beat window that ends up to a
# beat window (20 s) later, so its example starts about 52 s before the request.
# Derived, rounded up.
ECG_KEEP_MIN_SEC = 60.0

# Naming a ShockableNet alert VF or VT. The name comes from the signal: P(VT)
# of each positive ShockableNet window, from ten published measures and a
# logistic regression (models/vfvt_namer.py, fitted by
# train/train_vfvt_namer.py on cardiologists' labels). Each window that
# confirmed the alert is named with this zone, and the alert only when all of
# them agree (decision_layer). Out of fold by patient on 239
# cardiologist-labelled VFDB windows (eval/vf_vt_cardiologist.py) the AUC was
# 0.946 (0.89 to 0.99); with this zone 81 windows were named and 1 wrongly,
# the rest left "VF/VT". The strictest zone tested, chosen for safety, not
# tuned. The beat model's rule (PVCs in a row -> VT, no beat -> VF) named 45
# with 8 wrong on the same windows, so it is kept only as evidence
# ("beats_guess"). Off until shadow mode agrees with doctors' readings: while
# off the alert stays "VF/VT" and the name rides with the recording only.
VFVT_NAMING_ENABLED = False
VFVT_NAME_ZONE = (0.1, 0.9)      # P(VT) at or below: "VF"; at or above: "VT"
VFVT_NAMING_LOOKBACK_SEC = 10.0  # the beat rule's look-back (beats_guess)

# --------------------------------------------------------------- window labels
# Fraction of a window that must fall inside a rhythm episode for the window to
# carry that label. Below this the window is ambiguous and is dropped rather
# than assigned to either class.
RHYTHM_PURITY = 0.7
SHOCKABLE_PURITY = 0.5

RHYTHM_CLASSES = ("NSR", "AF", "OTHER")
SHOCKABLE_CLASSES = ("not_shockable", "shockable")

# Which rhythm labels count as shockable.
#
# VFL is mapped to VF upstream, so "VF" covers fibrillation and flutter.
# VT is split by measured rate rather than taken as one class: only rapid VT
# is shockable, slow VT is treated medically. The annotations carry no rate,
# so it is derived from RR intervals inside each episode — see
# windows.split_vt_by_rate. An episode whose rate cannot be measured stays
# "VT" and is excluded, which is the conservative side for a false alarm but
# not for a miss; those episodes are worth inspecting rather than ignoring.
SHOCKABLE_RHYTHMS = ("VF", "VT_FAST")
VT_FAST_BPM = 150.0

# Labels that mark ambiguity rather than a rhythm. A window dominated by one of
# these is dropped, never assigned to a class.
#
# NOISE   the original annotators marked this stretch unreadable. Deleting the
#         annotation is worse than keeping it: intervals run until the next
#         marker, so removing NOISE makes the preceding rhythm extend across it
#         and unreadable signal gets labelled as that rhythm.
# UNKNOWN whatever follows a ventricular fibrillation episode. Often asystole,
#         VT, or defibrillation artifact — asserting sinus rhythm there teaches
#         the model that a still-dangerous rhythm is safe.
AMBIGUOUS_RHYTHMS = ("NOISE", "UNKNOWN")

# Excluded from the shockable stage on top of the above: VT whose rate could
# not be measured. Neither shockable nor safe — unknown. Labelling it
# not_shockable is the wrong side of the miss/false-alarm trade.
SHOCKABLE_EXCLUDED = AMBIGUOUS_RHYTHMS + ("VT",)

# Shockable labels, one per window (data/shockable_labels.py): the AHA
# framework for shock advisory algorithms as published work applies it to
# CUDB and VFDB. Used by the shockable cache and by the shockable evaluation
# (false_alarm_rate.truth_flags), so training and scoring read the same labels.
#
# AHA (Kerber et al., Circulation 1997;95:1677) sorts rhythms into shockable
# (coarse VF, rapid VT), nonshockable, and intermediate (fine VF, other VT);
# intermediate rhythms have no performance goal and are reported only.
# Figuera et al. (PLoS ONE 2016;11:e0159654), on these same databases: "slow
# VT (rate under 150 bpm) and fine VF were excluded", fine VF being under
# 200 uV peak to peak, and "segments with rhythm transitions were excluded".
# Their labels were revised by hand; here each window is measured:
#   VT rate   autocorrelation of the window. The episode rate used before
#             (windows._episode_bpm) read smooth or small VT far too slow:
#             47% of the windows it called VT_SLOW, trained as NOT shockable,
#             were 150 bpm or more (experiments/vt_rate_check.py).
#   fine VF   peak to peak of the window, model path, mV.
# An irregular VT window has no rate to compare with 150: it does not repeat,
# which is polymorphic VT. It is shockable. AHA's shockable VT category covers
# polymorphic VT and flutter (performance table, Kerber 1997, as AED makers
# report it), and AHA 2025 ACLS shocks polymorphic VT unsynchronised, like VF.
# Checked against cardiologist labels (ECG Fragment Database: VFDB re-labelled
# at LETI with Almazov Centre cardiologists; experiments/shockable_labels_check.py):
# every one of the 31 irregular VT windows there was VF or torsade de pointes.
#
# SHOCKABLE_PURITY and SHOCKABLE_EXCLUDED above still describe the episode
# labels of windows.split_vt_by_rate, which the VT experiments read. They stay
# unchanged in every cache's fingerprint; this block is in the shockable
# cache's alone, so changing it invalidates that cache and no other.
SHOCKABLE_LABELS = "aha-window-v2"   # v2: irregular VT shockable, not left out
SHOCKABLE_WINDOW_PURITY = 1.0        # one rhythm over the whole window
FINE_VF_MAX_PTP_MV = 0.2             # VF under this, peak to peak: fine VF
VT_RATE_LAG_SEC = (0.2, 1.2)         # autocorrelation search: 300 to 50 bpm
VT_RATE_NEAR_TOP = 0.85              # first peak this close to the highest: not a multiple
VT_RATE_MIN_REGULARITY = 0.5         # highest peak under this: irregular, no rate
SHOCKABLE_WINDOW_RHYTHMS = ("VF", "VT_FAST", "VT_IRREGULAR")
SHOCKABLE_WINDOW_EXCLUDED = AMBIGUOUS_RHYTHMS + ("VT_SLOW", "VF_FINE")
# Two classes, not three. The old good / qrs_only / unusable split put an
# arbitrary 12 dB line through a continuum; merging the first two raised
# accuracy from 0.66 to 0.92 on identical data. The remaining boundary is
# physical: is there recoverable QRS structure or not.
QUALITY_CLASSES = ("usable", "unusable")

# The detail qrs_only used to carry comes back as a continuous score. Different
# stages need different amounts of signal quality, so they threshold the same
# P(usable) at different points rather than sharing one hard label.
#
#   beat classifier needs clean morphology       -> strict
#   rule engine needs only R-peak timing         -> permissive
GATE_MIN_P = {"morphology": 0.90, "rhythm": 0.60}

# How several gate decisions over one longer window combine into one.
#
# The gate judges 5 s windows; beat windows are 20 s and rhythm windows 30 s,
# so each carries four or six gate decisions that can disagree.
#
#   "mean"  average P(usable) across the sub-windows
#   "min"   the worst sub-window decides
#
# Measured on 3,906 beat validation windows with the trained gate:
#
#   mean @ 0.90   keeps 97.6%   passed F1 0.846   rejected F1 0.820
#   min  @ 0.90   keeps 87.5%   passed F1 0.843   rejected F1 0.859
#
# The rejected column settles it. Under "mean" the dropped windows are worse
# than the kept ones, which is what a gate is for. Under "min" they are
# better, so it discards windows the classifier was handling, and costs 12.5%
# of coverage to do it.
#
# "min" fails structurally, not by tuning: one bad second disqualifies
# nineteen good ones, and the segmenter labels each sample independently.
GATE_COMBINER = "mean"

# Caveat on the above. P(usable) over the beat cache has a median of 0.922 and
# a 10th-to-90th range of 0.906 to 0.938 — a very narrow spread, because
# Icentia and SVDB are comparatively clean. The measurement shows the gate
# costs nothing on clean data; it does not show the gate is unnecessary. A
# moving patient will produce a far wider spread.

# ---------------------------------------------------------------- cache limits
# Icentia has ~11k patients of multi-day recording — orders of magnitude more
# windows than are useful. Roughly 95% of beats are normal, so the constraint
# is class balance, not volume.
SAMPLE_PATIENTS = {"icentia11k": 2000}
MAX_WINDOWS_PER_PATIENT = {"quality": 60, "beat": 150, "rhythm": 80, "shockable": 400}

# How many of a patient's records to read at all. Icentia holds ~50 segments per
# patient; reading every one to take 3 windows from each wastes almost all of
# the time in loading and filtering. Ten segments still span roughly 12 hours,
# and the build runs five times faster.
#
# Datasets with a single record per patient are unaffected.
MAX_RECORDS_PER_PATIENT = {"quality": 6, "beat": 10, "rhythm": 8, "shockable": 50}
# Ceiling per stage, sized so the cache stays loadable in memory. Beat windows
# are 20 s rather than 5 s, so the same count costs four times as much — 300k
# would be 4.5 GB. These are guardrails, not targets: 235 patients at 150
# windows each comes to ~35k, well under.
MAX_WINDOWS_PER_STAGE = {"quality": 120_000, "beat": 150_000,
                         "rhythm": 150_000, "shockable": 120_000}
# Share of retained windows allowed to contain no ectopic beat / no episode.
NEGATIVE_KEEP_RATE = {"beat": 0.15, "rhythm": 0.35, "shockable": 0.5}

# For the beat stage the per-patient cap applies to NORMAL windows only.
# Windows carrying at least one PAC or PVC are all kept, because they are the
# scarce thing: each ectopic class is under 1% of mask samples, and the
# previous code shuffled ectopic and normal windows together before
# truncating, so it discarded ectopic windows at random.
#
# The reference paper keeps every segment containing an ectopic beat and
# samples 1% of the purely normal ones. This is the same idea with a ceiling,
# so one patient with very frequent ectopy cannot fill the cache alone.
BEAT_KEEP_ALL_ECTOPIC = True
BEAT_MAX_ECTOPIC_PER_PATIENT = 600

# The ceiling holds across all of a patient's records (it used to apply per
# record), and ectopic windows no longer use up the normal-window cap above.
# They did: a multi-record patient with frequent ectopy spent the whole cap on
# the first record read and every other record was skipped, so an INCART
# patient whose VT sits in their third half-hour could lose it.
#
# Windows holding a run of at least this many consecutive ventricular beats are
# always kept and do not count toward the ceiling, which then bounds the other
# ectopic windows only; 0 turns this off. A long-term record can
# carry thousands of ectopic windows, and the ceiling used to drop runs at
# random with the rest. Runs are where the beat model fails (an earlier model:
# PVC sensitivity 0.93 isolated, about 0.84 in runs of 3 to 4, about 0.05 inside
# sustained VT. v3: 0.92 isolated, docs/model_card_beat_en.md 7.5; 0.64 in runs
# of 3 to 4, eval/run_lengths.py; 96% of the beats inside sustained VT called
# normal, the card's 7.6),
# three consecutive ventricular beats at 100 bpm or more is the definition of
# VT, and runs are rare enough that keeping all of them costs little.
BEAT_ALWAYS_KEEP_RUNS = 3

CACHE_DTYPE = "float16"

# --------------------------------------------------------------- augmentation
# SNR range for NSTDB noise injection. 20 dB is barely perceptible; below 0 dB
# noise dominates the signal entirely.
#
# Widened from (0, 24) after measuring the resulting class balance. With a
# uniform draw over that range and the bands below, only ~8% of windows landed
# in 'unusable' — too few for the classifier to learn the reject decision at
# all. This range gave roughly 50/25/25 across the three classes of the time,
# still 'good'-heavy, and it should be: most real windows genuinely are usable.
# With the two classes now, 76% of windows are usable (30% left clean plus 70%
# of the rest at 3 dB or more; docs/model_card_quality_gate_en.md, 2.1).
#
# Fixing the data beats compensating in the loss. Class weights can rebalance a
# skewed set but cannot invent examples that were never generated.
NOISE_SNR_DB_RANGE = (-6.0, 20.0)
AUGMENT_PROB = 0.5

# ------------------------------------------------------------------ rule tiers
# Every clinical number here has a published source, written beside it with
# its comparison. The measured rate is continuous, so "below 60" and "at or
# below 59" are different rules; the second left 59-60 unclassified.
#
# HR_BRADY  rate strictly BELOW the value
#   info      60  conventional definition of bradycardia
#   warning   50  2018 ACC/AHA/HRS bradycardia guideline: sinus bradycardia
#                 is a rate below 50 while awake
#   critical  40  2018 ACC/AHA/HRS: sinus node dysfunction is diagnosed on
#                 symptoms with a rate below 40; NEWS2 (Royal College of
#                 Physicians 2017) gives 40 or less its most abnormal score
#
# HR_TACHY  info and warning strictly ABOVE; critical AT OR ABOVE
#   info     100  conventional definition of tachycardia
#   warning  110  NEWS2: 111-130 scores 2 (91-110 scores 1)
#   critical 150  AHA adult tachyarrhythmia algorithm: rate typically >= 150
#
# These tiers grade findings for the doctor's report. Who is NOTIFIED is a
# separate decision, below under "notification".
HR_BRADY = {"info": 60, "warning": 50, "critical": 40}     # strictly below
HR_TACHY = {"info": 100, "warning": 110, "critical": 150}  # see semantics above

# A rate finding needs the rate held over this many consecutive beats.
# PhysioNet/CinC Challenge 2015 alarm definitions
# (Clifford et al., Physiol Meas 2016): extreme bradycardia, HR < 40 for 5
# consecutive beats; extreme tachycardia, HR > 140 for 17 consecutive beats.
# No source gives a count for the milder tiers, so each tier uses its family's
# count. These counts replace N-of-M window confirmation for the rate rules.
RATE_RUN_BEATS = {"brady": 5, "tachy": 17}
# The rate of a run is 60 / the mean RR after dropping this fraction of the
# longest and of the shortest intervals, the way bedside monitors average
# heart rate (the 3 longest and 3 shortest of 16 RR dropped, the residual 10
# averaged; EC13 requires monitors to disclose their averaging). One missed
# beat or one pause cannot make or break a run; an irregular fast rhythm
# (AF at 160) still counts; a burst shorter than half the run does not.
RATE_RUN_TRIM = 3 / 16

# Pause (warning): longest beat-to-beat gap strictly longer than this.
# 2018 ACC/AHA/HRS: pauses longer than 3 s in sinus node dysfunction;
# 2018 ESC syncope guidelines: a symptomatic pause longer than 3 s.
PAUSE_WARNING_SEC = 3.0
# Asystole (critical): gap strictly longer than this. 2018 ESC syncope
# guidelines: an asymptomatic pause longer than 6 s is significant on its own.
# (CinC 2015 used 4 s for ICU alarms; the clinical guideline is preferred.)
ASYSTOLE_CRITICAL_SEC = 6.0
# A gap is read as pause or asystole only if it is quiet: nothing inside it
# reaches this, peak to valley. Monitors meeting EC13 / IEC 60601-2-27 must
# detect QRS complexes from 0.5 to 5 mV, so a deflection of 0.5 mV inside a
# "gap" is either a beat the detector missed or artifact: the gap is
# unreadable, not empty. Asystole is the absence of electrical activity; sensor
# noise and the P waves of ventricular standstill (about 0.1-0.25 mV) stay
# below it. Measured need: NSRDB 16272, an hour of motion artifact up to 10 mV
# read as repeated asystole when beats under it were missed.
ABSENCE_MAX_PTP_MV = 0.5

# Wide QRS at or above this. AHA adult tachyarrhythmia algorithm (QRS >= 0.12 s);
# wide-complex tachycardia is defined as QRS >= 120 ms.
NARROW_QRS_MS = 120
# The fast narrow-complex label uses the same line as the critical tachy tier.
FAST_NARROW_BPM = 150

# A detected peak counts as a beat only if its QRS is larger than this, peak
# to valley, in millivolts. ANSI/AAMI EC13: a heart-rate meter must not respond
# to a QRS of 0.15 mV or less, so that P waves during ventricular standstill
# are not counted (Drew et al., PLoS ONE 2014). It is also what lets the engine
# see a real asystole: the R-peak detector's threshold is relative, so on a
# quiet trace it always "finds" peaks in the noise.
# The rate engine's input must therefore be in millivolts, never normalised.
QRS_MIN_AMP_MV = 0.15
# Amplitude is read over +/- this around each peak: a QRS up to 120 ms, the
# upper limit of a normal complex (same 120 ms line as above).
QRS_AMP_HALF_MS = 60
# A QRS this size or larger is always counted: ANSI/AAMI EC13 asks a
# heart-rate meter to count QRS complexes of 0.5 to 5 mV (the same EC13 line
# as ABSENCE_MAX_PTP_MV). Used by the detector only with ref_amp_mv, which the
# app does not pass (not adopted on 30 Nov 2026: docs/patient_qrs_size.md).
QRS_MUST_COUNT_MV = 0.5
# Small signal at patch-on: the patient's QRS on the patch-on template
# (template_pairs.patient_qrs_mv) under this is small, and the rate is less
# reliable. Philips (ST/AR lead selection): recommended QRS amplitude greater
# than 0.5 mV; EC13: rate meters count QRS of 0.5 to 5 mV. Measured need
# (docs/small_qrs.md): the 5 of 20 Icentia11k patients under it raised 84 of
# the 105 false rate alerts.
SMALL_QRS_MV = 0.5
# Small templates in a row before the caregiver is told: the first asks the
# patient to move the patch, the next (still small) tells the caregiver. Ours.
SMALL_QRS_TRIES = 2
# Width is searched over +/- this. It must be able to measure the widest
# complexes reported clinically: 69% of VT exceeds 140 ms (Wellens 1978) and
# LBBB-pattern VT exceeds 160 ms. The old 60 ms capped every reading at 124 ms.
QRS_SEARCH_HALF_MS = 100
# Half-width of the band around NARROW_QRS_MS where width is reported as
# "uncertain" instead of narrow or wide. Set it from the measured error in
# eval_qrs_width_qtdb (acceptance: IEC 60601-2-25, mean difference within
# +/-10 ms, SD 10 ms against expert measurement). None until then: no band.
QRS_UNCERTAIN_MS = None

# ------------------------------------------------------------------ notification
# Which findings reach the caregiver. Everything else goes to the report.
#
# Base: ambulatory cardiac telemetry practice (MCOT), the same class of device
# as this patch. Physician-notification criteria of a commercial MCOT service
# (Philips BioTel MCOT protocol, as published in J Cardiol Curr Res,
# "Outpatient cardiac telemetry monitoring for early patient discharge"):
# pause of 3 s or more; SVT or AF at 180 bpm or more for 30 s or more;
# bradycardia at 30 bpm or less for 30 s or more; wide-complex tachycardia at
# 150 bpm or more for 6 s or more. In a retrospective series of 26,438 MCOT
# patients (cited in payer medical-policy reviews of MCOT) the potentially
# emergent events were wide-complex tachycardia, pauses of 6 s or longer, and
# sustained bradycardia below 30 bpm.
#
# Bradycardia below 40 held 30 s is also sent (team decision for elderly users
# at home, checked against the literature): the ARIC study's alert criteria
# for the Zio single-lead patch in older adults include "bradycardia < 40 bpm
# sustained for > 30 seconds"; pacing guidelines treat an awake rate below 40
# as significant even without clear symptoms (ACC/AHA; ESC 2008/2021). Caveat:
# the guidelines say awake, and the patch cannot tell sleep from waking.
# Tachycardia stays at the monitoring line, 180: MCOT (>= 180 for 30 s) and
# ARIC (narrow QRS > 180 for 60 s). The AHA 150 line is a bedside rule for
# whether a fast rate explains a patient's instability, not a monitoring alert
# threshold, so 150-180 goes to the report.
#
#   sustained bradycardia  rate below 40, held 30 s          urgent    (ARIC)
#   profound bradycardia   rate at or below 30, held 30 s    emergent  (MCOT)
#   sustained tachycardia  rate at or above 180, held 30 s   urgent    (MCOT, ARIC)
#   pause                  gap longer than PAUSE_WARNING_SEC     urgent
#   asystole               gap longer than ASYSTOLE_CRITICAL_SEC emergent
#   wide-complex rhythm    ventricular-beat detector, not here (ARIC: wide QRS
#                          > 120 bpm for 30 s; MCOT: >= 150 for 6 s)
NOTIFY_SUSTAIN_SEC = 30.0
NOTIFY_BRADY_URGENT_BPM = 40       # strictly below, held NOTIFY_SUSTAIN_SEC
NOTIFY_BRADY_EMERGENT_BPM = 30     # at or below, held NOTIFY_SUSTAIN_SEC
NOTIFY_TACHY_URGENT_BPM = 180      # at or above, held NOTIFY_SUSTAIN_SEC

# Who is told: the client's flow (the flowchart agreed with the client; in the
# code since 16 December 2026, replacing the 13 December "in_app" route, which
# told the caregiver nothing). Every cardiac alert reaches the patient's phone
# with a symptom question (evidence "advice": "symptoms"; the app holds the
# text) and is listed in the caregiver's app. Evidence "caregiver" names the
# route; the app runs it, the decision layer only names it:
#   "now"  (very urgent, critical): an SMS and an alert notification to the
#          caregivers at once, with the instructions; the patient's alarm and
#          symptom question go out at the same time.
#   "ask_patient_first"  (urgent, warning): the patient is asked first and has
#          SYMPTOM_REPLY_WAIT_SEC to answer. Fine: a light notification to the
#          caregiver (the readings are not as usual, the patient says they are
#          fine, please check on them). Symptoms or no answer: an SMS and an
#          alert notification to the caregivers.
# No automated call and no Critical Alert (the team's decisions, 16 Dec 2026):
# every alert is an ordinary push notification, and the SMS above carries the
# very urgent and urgent ones; the patient and the caregivers are told to keep
# Do Not Disturb off (docs/alerts.md).
# Then, on either route once the caregivers are alerted, each is asked after
# CAREGIVER_CHECK_AFTER_SEC whether they called the ambulance: no or no answer,
# an SMS asks them to call 997; yes or on the way, the instructions, and asked
# again after CAREGIVER_RECHECK_SEC. When no caregiver answers, the alert is
# sent to them again every CAREGIVER_RESEND_SEC until one answers (the team's
# decision, 16 Dec 2026, on the client's item 6). Any alert not listed here
# goes "now": an unknown kind takes the most urgent route.
ASK_PATIENT_FIRST = ("pause", "sustained_bradycardia", "sustained_tachycardia", "AF/AFL", "fast_narrow")
SYMPTOM_REPLY_WAIT_SEC = 30.0      # the client's flow
CAREGIVER_CHECK_AFTER_SEC = 60.0   # the client's flow, step 4
CAREGIVER_RECHECK_SEC = 300.0      # the client's flow, step 6
CAREGIVER_RESEND_SEC = 300.0       # no caregiver answered: send again, until one does (the team, 16 Dec 2026)
# Why. The urgent tier holds the kinds of the ARIC ECG patch study's alert
# list (its reviewer form: bradycardia below 40 held over 30 s, narrow QRS
# tachycardia over 180 held 60 s, AF/AFL with a mean rate over 180 or under 40
# held 60 s), with MUNJI's own thresholds and holds; ARIC has a reviewer
# confirm each one. The very urgent tier is VF/VT, WCT, asystole and profound
# bradycardia. In the ISHNE-HRS 2017 consensus's example of
# notification criteria for ambulatory telemetry (Ann Noninvasive Electrocardiol
# 2017;22:e12447, Table 6), only prolonged asystole and sustained regular
# wide-complex tachycardia of 160 bpm or more are emergencies; pauses of 4 s or
# more and symptomatic sustained bradycardia of 30 bpm or less go to the
# physician within 24 h, and the consensus recommends that each practice set its
# own criteria. Those services have a technician review each event first; MUNJI
# has none, so the patient's answer stands in for that review on the urgent
# tier. Most of MUNJI's false rate alerts are pauses, asystole and slow rates
# (300 new Icentia11k patients, 9 Dec 2026: absence 48.0, bradycardia 41.5,
# tachycardia 2.3 false alerts per 24 h), and 76% of the false tachycardia
# alerts that remain with the beat check come from the 22% of patients whose
# patch-on QRS is under 0.5 mV (15 Dec 2026, ours). SVT (fast_narrow) is not on
# the client's flowchart: the team put it with the urgent tier (16 Dec 2026), a
# narrow fast rhythm like sustained tachycardia; an SVT in a patient whose own
# beat is wide is sent as WCT, very urgent. The flowchart's bradycardia during
# sleep (the client's item 9) is not done: the patch cannot tell sleep from
# waking (no accelerometer).

# The rate engine's own "fast narrow" (SVT) label rests on the QRS width
# estimate, which failed against hand-measured QRS on the QT Database: mean
# -50 ms, SD 35 ms against IEC 60601-2-25 limits of +/-10 ms and 10 ms,
# correlation 0.25. It stays off. The SVT label now comes from
# rules/fast_narrow.py (the patient's own beat shape, not width), through
# DecisionLayer.on_fast_narrow: docs/fast_narrow_rhythm.md.
FAST_NARROW_LABEL = False

# Windows the rate engine runs on, derived from the definitions above, not
# chosen. 40 s holds a 30 s sustained run whole (40 - 2.5 > 30), and so also a
# gap longer than 6 s and a 5-beat run at any rate a heart can hold. Latency is
# the definition itself (30 s, or the gap) plus at most one stride, plus the
# app's filter (a sample is final 4 s after it came: app_reference.py); brady
# and sustained tachycardia alerts wait 10 to 17.5 s more for the beat model
# check (BEAT_CHECK, BEAT_CHECK_TACHY), and pause alerts too with
# BEAT_CHECK_PAUSE (off). So an asystole reaches the phone 10 to 12.5 s after
# the last beat (synthetic/asystole: last beat 119.8 s, sent at 131.5 s).
RULES_WINDOW_SEC = 40.0
RULES_STRIDE_SEC = 2.5

# Confirmation windows — N of M consecutive positives before an alert fires.
# A single window must never trigger an alert.
# The rate rules carry their own persistence (beats held, or gap length), so
# one window with a finding is already confirmed: (1, 1). "asystole" covers
# the whole absence family (pause and asystole) in the decision layer.
CONFIRMATION = {
    "vf": (4, 6),
    "asystole": (1, 1),
    "extreme_brady": (1, 1),
    "extreme_tachy": (1, 1),
    "af": (4, 6),
    "fast_narrow": (1, 1),
}

# Window agreement before a pause or bradycardia alert (switch RATE_VOTE, off
# until experiments/rate_vote_eval.py passes and the team agrees). The rate
# engine runs its detector afresh on every 40 s window, every 2.5 s
# (rate_engine.sliding_reports; RULES_WINDOW_SEC, RULES_STRIDE_SEC), so one gap
# or slow run is read again in each window that holds it, each time from
# another start. A real pause or slow rhythm is in the signal and is read
# again; most false ones come from beats the detector missed
# (experiments/rate_alert_why.py: 86% of the false rate alerts), and a miss
# can depend on where the window began. With the switch on, a pause or
# bradycardia episode starts only when its finding is in RATE_VOTE_RULE[0] of
# the family's last RATE_VOTE_RULE[1] windows, as VF and AF need theirs
# (above); a window that could not judge it agrees while a finding waits
# (UNSURE sends). Asystole is never held. Ours: 3 of 4, so one window of four
# may miss, and the alert goes out at least two strides (5 s) later than with
# (1, 1). decision_layer.py ("Window agreement") has the rest.
RATE_VOTE = False
RATE_VOTE_RULE = (3, 4)

# ------------------------------------------------------- beat model check
# Before a brady finding is sent, the beat model's beats in the same 40 s
# window go through the rate engine's own rules (rules/beat_check.py,
# DecisionLayer.on_beat_check): it is kept only if those beats give a brady
# finding too. A pause was checked the same way until 15 December 2026 (kept
# only if they give a pause or an asystole); it is not checked now
# (BEAT_CHECK_PAUSE, below). Asystole is never held: it is sent when its
# window comes. Tachycardia is checked too with BEAT_CHECK_TACHY (below); the
# rest are not checked.
# Insertable cardiac monitors add a second look of this kind before a pause
# alert is sent (Medtronic AccuRhythm AI, a cloud filter of pause and AF
# alerts). The rule passed its bars, fixed before each
# run, twice: experiments/beat_check_eval.py and beat_check_more.py (300 new
# Icentia11k patients: false alerts per 24 h 112.6 -> 94.8; EDB 25% fewer; no
# true alarm lost on CinC 2015 or labelled alert lost on any source). Those
# runs likely had beat model v2 (experiments/beat_check_v3_eval.py, Why).
# With v3, the model the app ships (beat_check_v3_eval.py, 15 Dec 2026, bars
# fixed before the run): no true alarm lost on CinC 2015 (asystole 6, brady
# 28, tachycardia 86, with and without), false alerts on the new Icentia11k
# patients 105.13 -> 66.33 per 24 h, but bars D and I failed. D: 1 of 15
# labelled bradycardia alerts withheld (p02915_s00), where by eye the labels
# likely miss beats (beat_check_v3_why.py). I: 7 of 543 clean built pauses got
# no alert, so pauses are no longer checked (BEAT_CHECK_PAUSE, below).
BEAT_CHECK = True
# The same check before a tachycardia finding, any of the family (over 100 bpm
# held 17 beats, 150 or more, or 180 held 30 s): kept only if the beat model's
# beats in the window give a tachycardia finding too; a window the beat model
# did not cover whole keeps it (UNSURE sends). No threshold is new: the rate
# engine's own rules run on the beat model's beats. Why: every false
# tachycardia alert on the 300 new Icentia11k patients was beats counted on
# top of the real ones, 39 T waves and 14 noise of 54
# (experiments/tachy_false_why.py, ours). With beat model v2 it passed its
# bars, fixed before the run (experiments/tachy_check_eval.py, ours): false
# tachycardia alerts on those patients 54 -> 9 in 341 h (3.81 -> 0.63 per
# 24 h), and none of the 64 true alerts matched without it lost (SHDB-AF, fast
# and real: 55; LTAFDB val: 9). With v3, the model the app ships (15 December
# 2026, the same data and bars, ours): none of the 64 lost, but 54 -> 42
# (2.96 per 24 h), so its bar D (at most half) fails. It stays on by the
# team's decision (15 December 2026): it loses no true alert here and sends
# 22% fewer false ones. The false tachycardia alerts stay open:
# tachy_rules_eval.py's bar F (0.5 per 24 h) is not met. Sustained
# tachycardia alerts then wait 10 to 17.5 s more (median 12.5,
# experiments/tachy_check_app.py, v3), as brady alerts do. Works only with
# BEAT_CHECK on.
BEAT_CHECK_TACHY = True
# The same check before a pause finding: off since 15 December 2026, the
# team's decision (docs/beat_check_pause.md). The beat model can count a
# P wave or noise inside a real pause as a beat, and the check then held the
# pause: of the 18 clean built pauses it held on the new Icentia11k patients, 3
# were broken by P waves, as in a heart block, and 4 by noise in the recording
# (experiments/beat_check_v3_why.py, read by eye). Not checking pauses, or
# holding one only when the beats in the gap are alike the patient's own beat
# (experiments/beat_check_alike_eval.py), lost none of them; the second sent
# 3.31 false alerts per 24 h fewer on those patients (76.54 against 79.85) but
# needs the gap search in the app, so the simpler rule was taken. A pause is
# then decided when its window comes, as with BEAT_CHECK off; brady and
# tachycardia keep the check. Works only with BEAT_CHECK on.
BEAT_CHECK_PAUSE = False
# The beats of a rate window are final once the beat window that starts in its
# last 10 s has ended: 10 to 17.5 s after the rate window ends (beat windows
# 20 s every 10 s, rate windows every 2.5 s). Brady findings, and with their
# switches on tachycardia (BEAT_CHECK_TACHY) and pause (BEAT_CHECK_PAUSE)
# findings, wait for that. Derived, not chosen: a
# finding waits at most one beat window, then is sent unchecked, so a stalled
# beat model never holds a rate alert back longer.
BEAT_CHECK_MAX_WAIT_SEC = WINDOW_SEC["beat"]
# Each beat is placed on the signal band-passed over this much either side of
# it. Measured: the same band-pass as over the whole recording, to about 1e-14
# (tests/test_beat_check.py), so the app places beats as the evaluation did.
BEAT_CHECK_PAD_SEC = 3.0

# ------------------------------------------------ second search for missed beats
# Before a pause or a sustained or profound bradycardia is sent, the rate
# engine searches its own window again for the patient's beat inside the long
# intervals, with the patient's beat learnt next to each (rules/gap_search.py;
# switch gap_search.GAP_SEARCH, off until experiments/gap_search_eval.py passes
# its bars and the team approves). Loop recorders confirm a pause this way
# before they keep it (Medtronic US 2021/0267528 A1; Passman et al., Heart
# Rhythm 2017; Richards et al., PACE 2025: rules/gap_search.py). The search is
# experiments/real_check.py's local check (judge_local), moved unchanged. Every
# number below is a measurement setting, ours, kept as judge_local was tested
# with it (experiments/real_check_eval.py, 7 Dec 2026), not a clinical line.
#
# The part of a gap read for activity, and searched: from this long after the
# beat before (its T wave left out) to this long before the beat after (its P
# wave left out); nothing is trimmed at a window's edge. Ours: the rate
# engine's quiet-gap rule since it was written (rate_engine.long_gaps), the
# same numbers as before, now named.
GAP_TRIM_AFTER_SEC = 0.45
GAP_TRIM_BEFORE_SEC = 0.25
# The intervals searched for a brady finding: between two beats, longer than
# this. Derived, not chosen: only intervals longer than 60 / 40 s can bring a
# rate held 30 s under NOTIFY_BRADY_URGENT_BPM.
GAP_BRADY_RR_SEC = 60.0 / NOTIFY_BRADY_URGENT_BPM
# The patient's beat at a gap is matched twice: its shape (beat_match, 100 ms
# either side of R) and its "wide span", from 100 ms before R to this long
# after it, so the T wave counts too and a P wave, which no T wave follows, is
# turned down. Ours: experiments/template_wct.WIDE_POST_SEC.
GAP_WIDE_AFTER_SEC = 0.25
# The wide span is the median of at least this many beats. Ours:
# template_wct.wide_template's floor.
GAP_WIDE_MIN_BEATS = 3
# judge_local also learns the whole beat (to GAP_TRIM_AFTER_SEC after R), its
# ends taken to zero over this, to add copies of it where it tests what it
# could have seen (real_check.would_see). The app learns exactly as judge_local
# learns, so a side that cannot give the whole beat is passed over there too;
# the app does not use the whole beat otherwise. Ours.
GAP_TAPER_SEC = 0.02

# ShockableNet's operating threshold on P(shockable); an alert also needs
# CONFIRMATION["vf"]. Chosen on full-day cross-validation with the per-window
# AHA labels (eval/shockable_report.py, 5 folds by patient): every threshold
# from 0.54 to 0.58 caught all 83 sustained VF/VT episodes (30 s or more) with
# no more than 0.29 false alarms per patient-day, the wearable defibrillator
# study goal (Poole et al., J Cardiovasc Electrophysiol 2022); 0.53 gave 0.43
# and 0.59 missed a sustained episode. 0.56 is the middle of that range (0.14
# per patient-day), so a small shift in the final model's scores keeps both.
# Training records it in the checkpoint and the TFLite export carries it.
SHOCKABLE_THRESHOLD = 0.56


# ------------------------------------------------------------ own-beat check
# Before a VF/VT alert (decision_layer.on_shockable): are the patient's own
# beats still there? Wearable defibrillators check the same thing: the
# LifeVest compares the QRS with the baseline recorded at fitting
# (rules/beat_template.py), and morphological similarity is used to detect
# noise (US patent 11,793,440). In VF there are no organised QRS complexes at all; tremor and
# other artifact ride on top of a heart that is still beating
# (docs/tremor_stress.md: ShockableNet called 4 to 9 Hz tremor VF/VT while
# the patient's own QRS complexes were plainly there; Knight et al. NEJM 1999).
#
# The alert is held while, over the windows that confirmed it (the last 6
# windows: 5 s + 5 x 2.5 s = 17.5 s), beats the template comparator calls
# alike and of a possible size keep coming:
#   no gap longer than PAUSE_WARNING_SEC (3 s; longer is a pause, so the
#       heart is not shown beating through), from the start of the span to
#       its end;
#   every interval between them over 60 / VT_FAST_BPM s (under 150 bpm, beat
#       by beat): the line under which ShockableNet's labels call VT not
#       shockable, so beats of the patient's own shape under it cannot be the
#       shockable rhythm the alert is for;
#   more than OWN_BEAT_MIN_SHARE of all the beats sent in the span (below).
# A held episode is checked again at every positive window and alerts as soon
# as the check fails; its ECG is kept for the doctor. No template, no beats
# sent, or any doubt: no hold. Safety bar: docs/own_beat_check.md.
#
# OFF (29 November): bar S failed with the template comparator as the
# source of beats. On CUDB and VFDB the check lost 1 of 83 sustained VF/VT
# episodes (cudb cu32) and delayed 7 episodes, by up to 355 s. The rule
# stated beforehand: if bar S fails, the check is not used.
# 30 November: second source, the notch sign (OWN_BEAT_SOURCE below,
# docs/notch_sign.md). Stays OFF until its bars pass.
OWN_BEAT_CHECK = False
OWN_BEAT_MAX_GAP_SEC = PAUSE_WARNING_SEC
OWN_BEAT_MAX_BPM = VT_FAST_BPM

# ------------------------------------------------------------- notch sign
# The patient's own QRS complexes, found under artifact (rules/notch_sign.py;
# docs/notch_sign.md): the second source of beats for the own-beat check,
# after the template comparator failed bar S. Tremor and VF are slow (tremor
# 4 to 12 Hz, MDS 2018; VF's dominant frequency about 4 to 7 Hz on the
# surface ECG), the QRS is sharp: look only at the sharp band.
NOTCH_BAND_HZ = (15.0, 40.0)        # above tremor and VF; QRS best at 17 Hz (Thakor 1984); 40 = MODEL_BAND top
NOTCH_FILTER_ORDER = 4              # Butterworth, zero phase (sosfiltfilt)
NOTCH_INTEGRATION_MS = 150.0        # Pan-Tompkins 1985: the widest QRS
NOTCH_REFRACTORY_MS = 231.0         # rules/qrs_detect.py (Pan-Tompkins++): up to 260 bpm
NOTCH_THRESHOLD_FRACTION = 0.25     # Pan-Tompkins: NPK + 0.25 (SPK - NPK); SPK from the patch-on template
NOTCH_LOCATE_MS = 75.0              # the QRS's largest swing within this of the peak (rules/qrs_detect.py)
NOTCH_HALF_MS = 60.0                # shape compared over 120 ms: the upper limit of a normal QRS
NOTCH_ALIGN_MS = 12.0               # +/- 3 samples at 250 Hz of alignment
NOTCH_MATCH = 0.90                  # the project's "alike" (beat_match.ALIKE_C); was 0.70 (Medtronic Wavelet's
                                    # nominal match, Klein et al. 2006). Changed 30 November by the rule fixed
                                    # before experiments/notch_dev.py ran: fewer false own beats (983 vs 1539
                                    # per hour under tremor) and more hold-able spans (63% vs 52%)
NOTCH_EDGE_SEC = 0.10               # peaks this close to a window's edge are left to the overlapping window
# Pan-Tompkins' T-wave rule, as rules/qrs_detect.py applies it (Pan-Tompkins++):
# a sharp peak within 360 ms after the last beat whose mean slope over 70 ms is
# under 0.6 of that beat's is its T wave, not a beat. Added 30 November: the
# development check's pictures showed most false own beats about 0.35 s after
# a real beat (docs/notch_sign.md).
NOTCH_T_WAVE = True
NOTCH_T_WAVE_MS = 360.0
NOTCH_T_SLOPE = 0.6
NOTCH_SLOPE_MS = 70.0
# Which beats the app sends with each ShockableNet window for the own-beat
# check: "notch" (this) or "comparator" (failed bar S, 29 November).
OWN_BEAT_SOURCE = "notch"
# The own-beat check holds only if the patient's own beats are more than this
# share of all the beats (sharp peaks) sent in the span: most of the sharp
# peaks must be the patient's QRS (ours; VF has none, its sharp peaks are noise).
OWN_BEAT_MIN_SHARE = 0.5
# Two stages (30 November, docs/notch_sign.md). To START holding, every
# interval between own beats must be over 0.4 s. Once held, the hold is KEPT
# while the median interval is over 0.4 s (fewer than half of them fast); the
# gap, share and coverage rules stay the same in both stages. One false beat
# next to a real one must not end a hold; a fast rhythm still does. ICDs call
# VF only when most intervals are fast (Medtronic's standard 18 of 24, 75%):
# ending the hold at half is earlier than that. The development check found
# that, with every interval judged at every window, the hold could not last a
# whole minute in a third of the minutes even without tremor.
# OFF (30 November): bar S2 failed. With a tremor hold on, real VF/VT from
# CUDB/VFDB was alerted up to 17.5 s late, and one episode (vfdb 602) not at
# all: the relaxed second stage let a few sharp peaks in VF keep the hold.
OWN_BEAT_KEEP_MEDIAN = False
