"""Wave boundaries for the delineator: P, QRS and T as a per-sample mask.

    from munji_ai.data.delineation import build_ludb, mask_to_waves, qrs_bounds
    d = build_ludb(Path("data/ludb"), "train")      # X (n, L), Y (n, L), record, lead
    waves = mask_to_waves(predicted_mask)            # [(class, onset, end)] in samples

Why a delineator
----------------
The rate engine's QRS width failed against cardiologists (QTDB -50 +/- 35 ms,
LUDB V5 -47 +/- 17.5 ms; experiments/qrs_delineation.py), and NeuroKit2's
wavelet delineators failed as well. Width is what monitoring services alert
on for wide-complex tachycardia (ARIC Zio: wide QRS tachycardia over 120 bpm
held 30 s), and a narrow complex is what names a fast rhythm SVT. A learned
delineator is the route the literature reports: U-Nets on single leads reach
QRS boundary errors near IEC 60601-2-25 limits (Jimenez-Perez et al., Sci Rep
2021 and Front Cardiovasc Med 2024; Alam and Stultz 2024, lead I).

Data
----
LUDB (Kalyakulina et al., PhysioNet 1.0.1): 200 ten-second 12-lead ECGs from
different subjects, 500 Hz, every lead marked on its own by cardiologists:
'(' onset, the wave symbol, ')' end, for P ('p'), QRS (a beat symbol) and T
('t'). That per-lead marking is what a single-lead model needs. Each record
is one subject, so the split is by record, through splits.assign, with its
own key: LUDB never touches the MUNJI splits or their test set.

Only the stretch from the first marked onset to the last marked end is
labelled. Outside it the experts marked nothing, so those samples are
IGNORE (left out of the loss and of every score), not background. Inside it,
an unmarked sample is background: the experts marked every wave there, and
a missing P (AF, junctional rhythm) is a real absence.

Signals go through the model path (preprocess.model_path: 250 Hz, 0.5 to 40
Hz, notch), the same as every other model and as the app.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..config import TARGET_FS
from . import preprocess as pp
from .splits import assign

WAVES = ("background", "P", "QRS", "T")
WAVE_ID = {w: i for i, w in enumerate(WAVES)}
IGNORE = -1

# Annotation symbols that are not a wave: rhythm, noise, comment and U-wave
# marks. Brackets are handled by position.
NOT_A_WAVE = {"+", "~", "|", '"', "u", "(", ")"}

# Predicted regions shorter than this are dropped before boundaries are read.
# Engineering, not clinical: well under the shortest wave of its kind (a P
# wave is about 80 to 110 ms, a QRS 60 to 100 ms, a T wave over 100 ms), well
# over the one or two samples of noise a segmenter leaves at a boundary.
MIN_WAVE_MS = {"P": 20.0, "QRS": 30.0, "T": 40.0}

LUDB_KEY = "ludb"        # prefix of the split key, so no id can collide with another dataset's


# -------------------------------------------------------------------- marks
def wave_spans(symbols, samples) -> list:
    """[(class, onset, end)] in the annotation's own samples.

    A wave is '(' symbol ')': 'p' is a P wave, 't' a T wave, any beat symbol
    (N, V, A, ...) a QRS.
    """
    sym, smp = list(symbols), np.asarray(samples, np.int64)
    out = []
    for j in range(1, len(sym) - 1):
        s = sym[j]
        if s in NOT_A_WAVE or sym[j - 1] != "(" or sym[j + 1] != ")":
            continue
        cls = "P" if s == "p" else "T" if s == "t" else "QRS"
        on, end = int(smp[j - 1]), int(smp[j + 1])
        if end > on:
            out.append((cls, on, end))
    return out


def to_mask(spans: list, n_in: int, fs_in: int, fs_out: int = TARGET_FS) -> np.ndarray:
    """Per-sample class ids at fs_out; IGNORE outside the marked stretch."""
    n = int(round(n_in * fs_out / fs_in))
    m = np.full(n, IGNORE, np.int8)
    if not spans:
        return m
    k = fs_out / fs_in
    lo = int(round(min(s[1] for s in spans) * k))
    hi = int(round(max(s[2] for s in spans) * k))
    m[max(lo, 0):min(hi + 1, n)] = WAVE_ID["background"]
    for cls, on, end in spans:
        a, b = int(round(on * k)), int(round(end * k))
        m[max(a, 0):min(b + 1, n)] = WAVE_ID[cls]
    return m


# --------------------------------------------------------------------- LUDB
def ludb_records(root: Path) -> list:
    """The .hea files of LUDB under root, in record order."""
    return sorted(Path(root).rglob("*.hea"), key=lambda p: (str(p.parent), len(p.stem), p.stem))


def ludb_split(record: str) -> str:
    """train / val / test for one LUDB record (one subject), by hash."""
    return assign(f"{LUDB_KEY}:{record}")


def ludb_leads(path: Path) -> list:
    """[(lead, signal on the model path at TARGET_FS, mask)] of one record.

    Annotation files are named by lead: "v5" in LUDB 1.0.1, "atr_v5" in 1.0.0.
    """
    import wfdb
    name = str(Path(path).with_suffix(""))
    rec = wfdb.rdrecord(name)
    fs = int(rec.fs)
    out = []
    for ch, lead in enumerate(rec.sig_name):
        ld = str(lead).strip().lower()
        ann = None
        for ext in (ld, f"atr_{ld}"):
            try:
                ann = wfdb.rdann(name, ext)
                break
            except Exception:                        # noqa: BLE001  no such file
                continue
        if ann is None:
            continue
        spans = wave_spans(ann.symbol, ann.sample)
        if not any(s[0] == "QRS" for s in spans):
            continue
        y = pp.model_path(np.nan_to_num(rec.p_signal[:, ch]), fs)
        m = to_mask(spans, rec.p_signal.shape[0], fs)
        n = min(len(y), len(m))
        out.append((ld, y[:n].astype(np.float32), m[:n]))
    return out


def build_ludb(root: Path, split: str, max_records: int = 0) -> dict:
    """Every lead of every LUDB record in one split, as model inputs.

    X: normalised signals (n, L) float32; Y: masks (n, L) int8; record, lead.
    LUDB records are all 10 s, so every row has the same length.
    """
    X, Y, recs, leads = [], [], [], []
    paths = [p for p in ludb_records(root) if ludb_split(p.stem) == split]
    if max_records:
        paths = paths[:max_records]
    for p in paths:
        for ld, y, m in ludb_leads(p):
            X.append(pp.normalize(y).astype(np.float32))
            Y.append(m)
            recs.append(p.stem)
            leads.append(ld)
    if not X:
        return {"X": np.zeros((0, 0), np.float32), "Y": np.zeros((0, 0), np.int8),
                "record": np.array([]), "lead": np.array([])}
    n = min(len(x) for x in X)
    return {"X": np.stack([x[:n] for x in X]), "Y": np.stack([m[:n] for m in Y]),
            "record": np.array(recs), "lead": np.array(leads)}


# --------------------------------------------------------- reading the mask
def mask_to_waves(mask, fs: int = TARGET_FS, min_ms: dict | None = None) -> list:
    """[(class, onset, end)] from a per-sample mask, end inclusive.

    Runs shorter than MIN_WAVE_MS for their class are dropped. IGNORE and
    background are not waves.
    """
    m = np.asarray(mask).astype(int).ravel()
    lim = {c: int(round(v * fs / 1000.0)) for c, v in (min_ms or MIN_WAVE_MS).items()}
    out, i, n = [], 0, m.size
    while i < n:
        c = int(m[i])
        j = i
        while j < n and int(m[j]) == c:
            j += 1
        if c > 0:
            cls = WAVES[c]
            if j - i >= lim.get(cls, 1):
                out.append((cls, i, j - 1))
        i = j
    return out


def qrs_bounds(mask, fs: int = TARGET_FS) -> tuple:
    """(onsets, ends) of every QRS in a mask, in samples."""
    q = [(a, b) for c, a, b in mask_to_waves(mask, fs) if c == "QRS"]
    if not q:
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    a = np.array(q, np.int64)
    return a[:, 0], a[:, 1]


def match_waves(true: list, pred: list, cls: str) -> list:
    """Pairs (true span, predicted span) of one class, each predicted span
    used once, matched on the largest overlap. Unmatched true spans pair with
    None."""
    t = [(a, b) for c, a, b in true if c == cls]
    p = [(a, b) for c, a, b in pred if c == cls]
    used = np.zeros(len(p), bool)
    out = []
    for a, b in t:
        best, k = 0, -1
        for i, (pa, pb) in enumerate(p):
            if used[i]:
                continue
            ov = min(b, pb) - max(a, pa) + 1
            if ov > best:
                best, k = ov, i
        if k >= 0:
            used[k] = True
            out.append(((a, b), p[k]))
        else:
            out.append(((a, b), None))
    return out


def wave_scores(true_masks, pred_masks, fs: int = TARGET_FS) -> dict:
    """Per class: detection F1 by overlap, and for QRS the onset, end and
    duration errors in ms (predicted minus true). Only the marked stretch of
    each true mask counts: predictions over IGNORE are cut out first."""
    tp = {c: 0 for c in WAVES[1:]}
    n_true = dict(tp)
    n_pred = dict(tp)
    on_e, end_e, dur_e = [], [], []
    to_ms = 1000.0 / fs
    for tm, pm in zip(true_masks, pred_masks):
        tm, pm = np.asarray(tm), np.asarray(pm).copy()
        pm[tm == IGNORE] = 0
        tw, pw = mask_to_waves(np.where(tm == IGNORE, 0, tm), fs), mask_to_waves(pm, fs)
        for c in WAVES[1:]:
            pairs = match_waves(tw, pw, c)
            hit = [(t, p) for t, p in pairs if p is not None]
            tp[c] += len(hit)
            n_true[c] += len(pairs)
            n_pred[c] += sum(1 for w in pw if w[0] == c)
            if c == "QRS":
                for (ta, tb), (pa, pb) in hit:
                    on_e.append((pa - ta) * to_ms)
                    end_e.append((pb - tb) * to_ms)
                    dur_e.append(((pb - pa) - (tb - ta)) * to_ms)
    out = {}
    for c in WAVES[1:]:
        se = tp[c] / n_true[c] if n_true[c] else float("nan")
        ppv = tp[c] / n_pred[c] if n_pred[c] else float("nan")
        f1 = 2 * se * ppv / (se + ppv) if se and ppv and np.isfinite(se + ppv) else float("nan")
        out[c] = {"n": n_true[c], "se": se, "ppv": ppv, "f1": f1}

    def ms(v):
        v = np.asarray(v, float)
        return (float(v.mean()), float(v.std())) if v.size else (float("nan"), float("nan"))
    out["QRS"].update({"onset": ms(on_e), "end": ms(end_e), "duration": ms(dur_e)})
    return out
