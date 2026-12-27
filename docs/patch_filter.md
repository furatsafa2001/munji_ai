# The patch's high-pass filter

Decided 26 December 2026 by the team. This file is the one place that states the patch's analog high-pass; the
model cards, `README.md`, `docs/rules_engine.md` and `munji_ai/config.py` point here.

## The decision

| | Today's device (ProtoCentral board) | The new board |
|---|---|---|
| MAX30003 digital high-pass (DHPF, 0.5 Hz) | on | **off** |
| `CNFG_ECG` | `0x405000` | **`0x401000`** (only DHPF changes; the rate and the 40 Hz digital low-pass stay) |
| Analog high-pass (C31 with the chip's internal resistor, first order) | about 0.35 Hz (1 µF) | **0.01 Hz or lower** |
| Fast recovery | | **on, automatic** |

**The capacitor C31:** 100 µF nominal, ceramic X5R or X7R (two 47 µF in parallel if 100 µF does not fit), and at
least 50 µF effective on the board.

**Why 50 µF.** MAX30003 data sheet: fc = 1 / (2π × R_HPF × C_HPF), with R_HPF 320 to 600 kΩ (typical 450 kΩ). At the
lowest R_HPF, 320 kΩ, 0.01 Hz needs 1 / (2π × 320 kΩ × 0.01 Hz) = 49.7 µF, so 50 µF. A ceramic capacitor gives less
than its printed value (under DC bias, temperature and age), so the nominal is twice that: 100 µF. With 50 to 100 µF
effective, fc is 0.0027 to 0.0099 Hz over the whole R_HPF range (ours, the same formula).

**Fast recovery.** A larger capacitor makes the return after the input saturates (a lead coming loose, a large
movement) slower: the data sheet gives 500 ms with 10 µF. Automatic fast recovery is on so the larger C31 does not
lengthen that.

**Why 0.01 Hz and not 0.05 Hz.** 0.05 Hz is the low-frequency bound of the AHA/ACC/HRS recommendations (Kligfield et
al., Circulation 2007;115:1306-24, doi:10.1161/CIRCULATIONAHA.106.180200), and the first value tested. It changed
what the AI decides; 0.01 Hz changed much less (below).

## After manufacturing

1. **Step response on the board:** a time constant τ of 16 s or more, that is fc 0.01 Hz or lower (τ = 1 / (2π fc);
   1 / (2π × 0.01 Hz) = 15.9 s).
2. **On a person:** after the patch is put on and the device's 30 s wait, a steady baseline.

If either fails, the board does not meet the spec the AI was tested on, and the team decides.

## The results behind it (ours)

Both measured on train and val records only, through the app's filter, the chip's high-pass in front of it and the
DHPF off. The numbers are as the scripts' docstrings hold them.

`experiments/chip_hp_eval.py`. Part A: RhythmNet and ShockableNet against the training filter (the bars of
`experiments/filter_window_eval.py`). Part B: the quality gate and the beat model, the app's filter against the app's
filter after the chip's high-pass, no worse than the change accepted on 15 December 2026
(`experiments/gate_beat_filter_eval.py`: 7 beat windows passed one way only, 125 windows whose beats differ, 9 PVC or
PAC beats).

| Bar | 0.05 Hz (F1, 22 and 23 December) | 0.01 Hz (F2, run 23 December, summarized 27 December) |
|---|---|---|
| A1 sustained VF/VT episodes caught: all | 83 of 83, pass | 83 of 83, pass |
| A2 false VF/VT alarms per patient-day: 0.29 or fewer | 0.144, pass | 0.144, pass |
| A3 AF episodes of 6 min or more: as many as the training filter (180) | 179, FAIL | 180, pass |
| A4 false AF alerts on NSRDB: no more than the training filter (2) | 4, FAIL | 2, pass |
| B1 windows passed one way only: rate 0, beat 7 or fewer | rate 0, beat 89, FAIL | rate 0, beat 0, pass |
| B2 beat windows whose beats differ: 125 or fewer | 635 of 88,041, FAIL | **130 of 88,059, FAIL** |
| B3 EC57 QRS the same to four places; PVC and PAC within 9 beats | Icentia11k QRS sensitivity 0.9994 to 0.9995, Fantasia PAC fp 418 to 454, FAIL | QRS the same, PVC and PAC within 5, pass |

## Known limit: B2

At 0.01 Hz, 130 beat windows of 88,059 (0.15%) give beats that differ between the app's filter and the app's filter
after the chip's high-pass, 5 more than the 125 accepted on 15 December 2026 (Icentia11k 41, EDB 47, Fantasia 42). The
beat counts the doctor's report is built on hold: EC57's QRS sensitivity and positive predictivity are the same to
four places in every source, and PVC and PAC true and false positives move by 5 beats at most. Why these 130
windows differ has not been looked at window by window (on 15 December the windows that differed sat at the beat
model's narrowest kept region, `config.BEAT_MIN_REGION_MS`). Accepted by the team on 26 December 2026; it is not
hidden and not fixed now.

## Not covered

- The chip's 40 Hz digital low-pass stays on and is not modelled: its coefficients are not published.
- The final test runs once the board exists and the checks above pass (`docs/test_split.md`).
