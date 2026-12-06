# Model 1: signal quality gate

**Status (6 December 2026):** built, trained and exported. The full description, data, training, results and known limits are in the model card: `docs/model_card_quality_gate_en.md` (Arabic: `docs/model_card_quality_gate_ar.md`). This file keeps the first brief, corrected where the built model differs from it.

The first model in the pipeline. It decides whether a 5-second window is clean enough to analyse. Every stage that reads it waits for its line (below), except ShockableNet: ventricular fibrillation looks like noise, so VF/VT detection runs whatever the gate says, and only lead-off silences it.

## Task

| | |
|---|---|
| Input | `(n, 1250)`: 5 s at 250 Hz, robust-normalised |
| Output | 2 classes: `usable` / `unusable` (the app reads P(usable)) |
| Data | `data/cache/quality_{train,val,test}.npz` |
| Build with | `python -m munji_ai.data.download nsrdb svdb ltafdb cudb vfdb nstdb` then `python -m munji_ai.data.build_cache quality` |

**Two classes, not three.** The first brief had `good` / `qrs_only` / `unusable`, split at 12 dB and 3 dB. The 12 dB line cut through a continuum: merging `good` and `qrs_only` raised accuracy from 0.66 to 0.92 on the same data. What the third class carried comes back as the continuous P(usable), read at two lines:

| Line | `config.GATE_MIN_P` | Read by |
|---|---|---|
| morphology | 0.90 | the beat model (20 s windows, mean of four 5 s windows) |
| rhythm | 0.60 | the rate rules (40 s windows, mean of eight) |

## Where the labels come from

Not human annotation. Windows of public recordings (NSRDB, SVDB, LTAFDB, CUDB, VFDB, so arrhythmias are not learnt as noise) are mixed with real recorded artifact from NSTDB (baseline wander, electrode motion, muscle noise) at a **chosen** SNR, so the label follows from the SNR by construction. 30% of windows stay clean; the rest get noise at an SNR drawn from −6 to 20 dB:

```
SNR >= 3 dB   -> usable
otherwise     -> unusable
```

This is exact ground truth, but it means the model learns *synthetic* degradation. Real hydrogel dry-out over multi-day wear produces gradual impedance rise, which this does not simulate. It is a known limit (model card, section 8).

## Target

```
specificity >= 0.95      of genuinely usable windows, how many were passed
sensitivity >= 0.90      of genuinely unusable windows, how many were caught
```

Measured on the `reject` view: positive class is `unusable`. On the validation split the rhythm line meets both (96.6% passed, 95.5% caught); the morphology line is strict on purpose (87.3% passed, 99.4% caught). Model card, section 7.

---

## From the first brief (November 2026, kept as written)


**Specificity is the priority.** A gate that throws away good signal blinds every downstream model and can cause a missed cardiac event. A gate that passes a slightly noisy window costs a small amount of downstream accuracy. These are not symmetric errors and the loss function should reflect that — weight false rejection of usable signal more heavily than false acceptance.

Use `munji_ai/eval/metrics.py`. It is already written:

```python
from munji_ai.eval.metrics import report, passes_target
print(report(y_true, y_pred, patients=d["patient"], title="quality gate — test"))
ok, detail = passes_target(y_true, y_pred)
```

Report **per-patient spread**, not just pooled numbers. A model at 0.90 pooled that collapses on 10% of patients is not acceptable, and pooled metrics hide exactly that.

## Constraints

- **PyTorch**, must run on CPU and Apple MPS. No CUDA-only ops.
- **Under ~1M parameters.** This eventually runs on a phone alongside three other models. The reference architecture in the single-lead literature is ~770k parameters at ~46 MFLOPs per 10-second window.
- **Inference under ~10 ms per window** on CPU. It runs on every window before anything else.
- No dependency on R-peak detection. The gate runs *before* any peak detector, and a peak detector on unusable signal is meaningless.

## Suggested approach

A small 1D CNN is the sensible baseline — dilated convolutions or a compact ConvNeXt-style 1D block. The discriminating features are largely spectral (noise energy outside the ECG band) and morphological (is there a repeating QRS structure at all), both of which a shallow convolutional stack captures well.

Start simple. Get a baseline number before adding anything. If a 4-layer CNN hits target, the job is done.

## Deliverables

```
munji_ai/models/quality_gate.py     architecture
munji_ai/train/train_quality.py     training loop, CLI, checkpointing
munji_ai/eval/eval_quality.py       loads a checkpoint, prints the report
```

Follow existing conventions: constants in `config.py`, no hardcoded paths, docstrings that explain *why* rather than restating the code.

## Do not

- Train on the test split, or peek at it while tuning. Use `val` for every decision.
- Optimise accuracy. The classes are imbalanced and accuracy will mislead.
- Add augmentation on top of the cache. The noise injection already happened at build time; layering more changes the SNR and invalidates the labels.
- Grow the model to chase the last percent. Under target with a small model beats over target with a model that won't fit on the phone.

## Order of work

1. Read `README.md`, `config.py`, `data/windows.py`, `eval/metrics.py`
2. Load the cache, check the class distribution, plot a few windows from each class
3. Propose the architecture and training setup — **stop and wait for approval**
4. Baseline train, evaluate on `val`
5. Iterate on `val` only
6. Single final evaluation on `test`

## Known issue to check first

Class balance skews toward `good` at the current SNR range (roughly 60/30/10 in synthetic testing). If the real distribution is worse than about 70/20/10, either widen `NOISE_SNR_DB_RANGE` in `config.py` and rebuild the cache, or use class weighting in the loss. Widening the range is cleaner — it fixes the data rather than compensating for it.

Report the actual distribution before proposing an architecture.


**Resolved:** the range was widened from 0 to 24 dB to −6 to 20 dB (`config.NOISE_SNR_DB_RANGE`), then the classes were merged to two (above).
