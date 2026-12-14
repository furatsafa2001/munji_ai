# EC13's must-count size in the detector's size rule (`qrs_detect.MUST_COUNT`)

Status (14 December 2026): run done. **It failed its bars** (B, D, F and J), so
`qrs_detect.MUST_COUNT` stays off and the app is unchanged. It is not retried
as it is.

## Why

The one true labelled pause the app missed on LTSTDB
(`experiments/ltstdb_eval.py`, 13 Dec 2026) is in s30771 (lead A-S, patch-on
QRS 2.54 mV): 3.5 s from 49,390.0 s, right after a labelled beat of 0.73 mV.
The detector's size rule (ours) turned that beat down, as under half the
2.67 mV its size memory held, in 15 of the 16 windows holding it
(`experiments/ltstdb_beat_why.py`). The gap the detector measured then began at
the beat before and held the small beat, 0.99 mV peak to peak, so it was not
quiet and no alert was sent (`experiments/ltstdb_miss_why.py`).

ANSI/AAMI EC13:2002 (4.2.6.1) asks a heart rate meter to count QRS complexes of
0.5 to 5 mV and not to respond to 0.15 mV or less. The size rule is ours, there
to keep P waves out of a real pause (sources in `rules/qrs_detect.py`).

## What it changes

With `qrs_detect.MUST_COUNT` on, a recovered beat (search-back, stall rule,
re-learning) of `config.QRS_MUST_COUNT_MV` (0.5 mV) or more is never turned
down by the size rule. Under 0.5 mV nothing changes. All else is the app as it
is.

## How it was judged

`experiments/must_count_eval.py` ran the app today (`now_p`: the gate as
deployed, leads on, the beat model check, the P-wave check) against the same
with `MUST_COUNT` on (`must_p`). The data and the bars were fixed in its
docstring before the run. No test split.

- Icentia11k: the 300 new patients of `gap_search_eval.py` (341 h).
- EDB: 78 records (155 h). Fantasia: 32 records (63 h).
- LTSTDB: 40 records with a lead near CM5 (915 h).
- CinC 2015: the training alarms that experts labelled.
- Synthetic streams: heart blocks after sinus rhythm, sinus bradycardia of 30
  to 39 bpm, pauses with noise, and two sets made for this run: L (a true pause
  right after a small beat, as in s30771) and M (P waves or tall T waves inside
  a true pause).
- True pauses built into every record of Icentia11k, EDB, Fantasia and LTSTDB.

The bars, `must_p` against `now_p`:

| Bar | Pass when |
|---|---|
| A | no error |
| B | CinC 2015, each alarm type: true alarms not fewer, false alarms not more |
| C | synthetic cases: every right answer kept |
| D | no REAL labelled alert lost (Icentia11k, EDB, Fantasia, LTSTDB) |
| E | heart rate within EC13 not lower by more than 0.5 percentage points, each source |
| F | false alerts per 24 h not higher by more than 0.1, each source |
| H | heart blocks: the ventricles' rate read and a bradycardia alert sent |
| I | clean built pauses of the new patients: every alert kept, as strong |
| J | sinus bradycardia of 30 to 39 bpm: every alert kept, no later |
| K | a true pause with noise just under 0.5 mV inside: every alert kept, no later |
| L | every L stream gets an absence alert |
| M | every M stream keeps every alert, no later |

## Results

| Bar | `now_p` -> `must_p` | |
|---|---|---|
| A | 0 errors | pass |
| B, asystole | true 6 -> 7 of 21; **false 14 -> 15 of 88** | **FAIL** |
| B, bradycardia | true 28 -> 29 of 46; false 6 -> 4 of 41 | pass |
| B, tachycardia | true 86 -> 86 of 131; false 4 -> 4 of 9 | pass |
| C | 40 cases and 35 streams: every right answer kept | pass |
| D, Icentia11k | REAL brady alerts 15 -> **14** of 15 | **FAIL** |
| D, EDB, Fantasia, LTSTDB | brady 19 -> 19 of 19; 5 -> 5 of 5; absence 0 -> 0 of 1 | pass |
| E | Icentia11k 0.9189 -> 0.9209; EDB 0.9993 -> 0.9993; Fantasia 0.9999 -> 1.0000; LTSTDB 0.9986 -> 0.9995 | pass |
| F, Icentia11k, EDB, Fantasia | 91.68 -> 65.27; 3.71 -> 3.25; 0.00 -> 0.00 per 24 h | pass |
| F, LTSTDB | **2.10 -> 2.23** per 24 h | **FAIL** |
| H | 13 streams: the same in both | pass |
| I | 558 clean of 1,762 built; `now_p` alerts on 539, `must_p` on all 539, as strong | pass |
| J | 168 streams: **3 lose one alert each** | **FAIL** |
| K | 96 streams: nothing lost | pass |
| L | 90 streams: an absence alert 66 -> 90 | pass |
| M | 48 streams: nothing lost | pass |

The one known limit in H (wide escape beats of 0.4 mV with P waves of 0.5 mV:
rate unread, no bradycardia alert) is the same in both versions.

## What failed

- **B:** one more false asystole alarm on CinC 2015 (14 -> 15 of 88), beside
  one more true one (6 -> 7 of 21).
- **D:** a REAL bradycardia alert lost in Icentia11k p02915_s00 (patch-on QRS
  0.81 mV).
- **F, LTSTDB:** false alerts 80 -> 85 in 915 h (absence 65 -> 79, brady
  14 -> 5, tachycardia 1 -> 1). All 5 more came from the 3 records with a
  patch-on QRS under 0.5 mV (64 -> 69); the other 37 records gave 16 in both
  (ours, from the printed counts).
- **J:** 3 of the 168 streams lost one alert each: two sustained bradycardia
  alerts at 85 s and one profound bradycardia alert at 90 s, at 30 and 33 bpm.
  All three are the long-PR shape with a P wave half the QRS (0.5 mV for a QRS
  of 1.0 mV), 15 ms wide, with no P wave learnt at patch-on. 0.5 mV is the size
  `MUST_COUNT` always counts; that this is what lost the alerts was not checked.

Why each bar failed was not looked into further: the change stays off.

## Reported, not judged

- **s30771's pause, where the idea came from: missed by both versions.** Why
  `must_p` missed it was not looked into. The expected answer, written before
  the run, named the beat model check as the other way it could still be lost:
  that check had counted two waves inside the pause (0.16 and 0.39 mV).
- **False alerts on Icentia11k:** 91.68 -> 65.27 per 24 h (1,302 -> 927
  alerts). The cut, 26.41 per 24 h (95% interval 18.02 to 36.29); 77 of the 115
  patients with a false alert had fewer; the 5 biggest cuts made 30% of it. By
  family: brady 589 -> 216, absence 681 -> 691, tachycardia 32 -> 20.
- **Most false alerts come from a small QRS.** The 67 Icentia11k records with a
  patch-on QRS under 0.5 mV held no REAL alert and gave 931 of the 1,302 false
  alerts (71.5%); with `must_p`, 843 of 927. The other 233 records went from 371
  to 84 (ours, from the printed counts): about 33 to about 8 a day over their
  267 h (hours from `experiments/false_by_size.py`, same records). On LTSTDB,
  the 3 records under 0.5 mV gave 64 of the 80 false alerts.
- **Without the beat model check** (ours alone), per 24 h: Icentia11k
  105.13 -> 72.03, EDB 4.95 -> 4.80, Fantasia 0.38 -> 0.00, LTSTDB
  20.63 -> 10.51.
- **L by the small beat's size:** 0.55 mV 21 -> 30, 0.7 mV 21 -> 30, 0.9 mV
  24 -> 30 of 30.
- UNSURE absences matched on Icentia11k: 5 -> 6 of 20.

## Expected (written before the run) and what came

Expected: A to K pass; false alerts a little lower (a cut under 1 per 24 h on
the new patients); s30771's pause caught by `must_p`, or still lost to the
beat model check.

Came: B, D, F and J failed; the cut on the new patients was 26.41 per 24 h,
far more than expected; s30771's pause was missed by both.

## What this leaves

- `qrs_detect.MUST_COUNT` stays off. The app is unchanged.
- A true pause right after a beat much smaller than the patient's own can be
  missed (s30771, the only true labelled pause in LTSTDB's 915 h). It is a
  known limit (`docs/rules_engine.md`).
- On these patients most false rate alerts come from a patch-on QRS under
  0.5 mV, the size EC13 counts from. The size of the patch's own QRS is still
  open.

## Run

`caffeinate -i python experiments/must_count_eval.py`, ended 14 Dec 2026.
Results in `checkpoints/must_count/must_count_eval.json`, which is not in the
repository. Not run: 15 CinC 2015 records with no signal in the 50 s before the
alarm. Tests: `tests/test_must_count.py`, `tests/test_must_count_eval.py`.

## Sources

- ANSI/AAMI EC13:2002, Cardiac monitors, heart rate meters, and alarms,
  section 4.2.6.1: QRS complexes of 0.5 to 5 mV are counted; 0.15 mV or less
  gets no response.
- The earlier attempt with the patient's size from patch-on, which failed its
  bars on 30 Nov 2026: `docs/patient_qrs_size.md`.
