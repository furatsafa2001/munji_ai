"""Model 5: the template comparator. Is this beat ventricular, given the patient's own beat?

    from munji_ai.models.template_comparator import TemplateComparator, pair_inputs
    x = pair_inputs(beats, tpl_wide, fs)          # (n, 2, 201): the beat aligned on the template
    p = torch.sigmoid(model(torch.from_numpy(x))) # P(ventricular) per beat

Why
---
The slow VT and WCT alert needs, beat by beat, "did this beat start in the
ventricles?" The beat model judges a beat by its neighbours and fails in
sustained VT, where no normal beat is near (0 of 11 sustained VT alerted, beat
v3 evaluation). The correlation template finds about half of slow VT beats on
VTaC. ICDs answer the question by comparing each beat with the patient's own
sinus beat (morphology discrimination), and the wearable defibrillator keeps a
baseline template too. This model learns that comparison. Plan, data and pass
bars: docs/template_comparator.md.

What the evidence says, and what follows from it
------------------------------------------------
- Normal beats differ so much between people that one person's normal beat
  can look like another's ectopic beat (Kiranyaz et al. 2017, MIT-BIH): so the
  patient's own beat goes in with every beat, as the reference.
- Inter-patient testing (de Chazal 2004; ANSI/AAMI EC57) is the honest test:
  trained, tuned and judged on different patients.
- No RR intervals, no neighbours. Prematurity is the strongest PVC feature in
  most classifiers (de Chazal's RR features), and exactly what sustained VT
  lacks: in a run of VT every beat comes on time. A comparator that leaned on
  timing would repeat the beat model's failure. The model sees one beat and
  the template, nothing else.
- Fusion, aberrant and escape beats are the usual false positives, and a wide
  own beat (LBBB) the usual misses (uPVC-Net, Hamami et al. 2025). Aberrant
  supraventricular beats are in the data as negatives and have their own bar.
- Class imbalance is handled with a weighted loss, as in uPVC-Net.

Input
-----
Two channels of 201 samples (300 ms before R to 500 ms after, so QRS and T),
at 250 Hz:
    0  the beat, shifted within +-40 ms to best match the template's QRS
       (R +-100 ms), as beat_match aligns beats;
    1  the patient's wide template (median of the patch-on beats, as
       data/template_pairs makes it).
Both have their own median removed and are divided by the template's QRS
peak-to-peak, so a beat twice the template's size stays twice its size (size
is part of the judgement, as in beat_match) while the patient's gain drops
out. The model adds a third channel itself: beat minus template.

Shape: (batch, 2, 201) -> (batch,) logits. About 55k parameters.
The window sizes, the alignment band, the scaling and the network are our
engineering choices; the 100 bpm, 30 s and 80% of the rule are not here.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

WIDE_PRE_SEC, WIDE_POST_SEC = 0.30, 0.50   # as data/template_pairs (checked in the tests)
LAG_SEC = 0.04                             # as rules/beat_match.LAG_SEC
QRS_HALF_SEC = 0.10                        # the part used to align and to scale
CLIP = 8.0                                 # template QRS sizes; anything beyond is noise
VERSION = 1


def sizes(fs: int) -> tuple:
    """(samples before R, window W, alignment lag, QRS half width) at fs."""
    pre = int(round(WIDE_PRE_SEC * fs))
    return pre, pre + int(round(WIDE_POST_SEC * fs)) + 1, int(round(LAG_SEC * fs)), int(round(QRS_HALF_SEC * fs))


def _z(a: np.ndarray) -> np.ndarray:
    a = a - a.mean(axis=-1, keepdims=True)
    return a / (np.linalg.norm(a, axis=-1, keepdims=True) + 1e-9)


def align(beats: np.ndarray, tpl_wide: np.ndarray, fs: int) -> tuple:
    """beats (n, W + 2 lag), centred on their detected peak; tpl_wide (W,).
    (aligned beats (n, W), shift in samples): the shift within +-lag whose QRS
    part correlates best with the template's."""
    pre, W, lag, q = sizes(fs)
    beats = np.asarray(beats, np.float64)
    if beats.ndim != 2 or beats.shape[1] != W + 2 * lag:
        raise ValueError(f"beats must be (n, {W + 2 * lag}) at {fs} Hz, got {beats.shape}")
    t = _z(np.asarray(tpl_wide, np.float64)[pre - q:pre + q + 1])
    part = beats[:, pre - q:pre + q + 1 + 2 * lag]
    win = np.lib.stride_tricks.sliding_window_view(part, 2 * q + 1, axis=1)   # (n, 2 lag + 1, 2q + 1)
    k = np.argmax(_z(win) @ t, axis=1)
    idx = k[:, None] + np.arange(W)[None, :]
    return np.take_along_axis(beats, idx, axis=1), k - lag


def pair_inputs(beats: np.ndarray, tpl_wide: np.ndarray, fs: int) -> np.ndarray:
    """(n, 2, W) float32: the aligned beat and the template, each without its
    median, both divided by the template's QRS peak-to-peak. tpl_wide may be
    one template (W,) or one per beat (n, W)."""
    pre, W, lag, q = sizes(fs)
    beats = np.asarray(beats, np.float64)
    tw = np.asarray(tpl_wide, np.float64)
    if tw.ndim == 1:
        tw = np.broadcast_to(tw, (len(beats), W))
    if tw.shape != (len(beats), W):
        raise ValueError(f"templates must be ({W},) or ({len(beats)}, {W}), got {tw.shape}")
    out = np.zeros((len(beats), 2, W), np.float32)
    if len(beats) == 0:
        return out
    # templates are few (one per patient): align each group against its own
    keys, inv = np.unique(tw, axis=0, return_inverse=True)
    inv = inv.reshape(-1)
    for g, t in enumerate(keys):
        rows = np.flatnonzero(inv == g)
        al, _ = align(beats[rows], t, fs)
        b = al - np.median(al, axis=1, keepdims=True)
        tc = t - np.median(t)
        scale = max(float(np.ptp(tc[pre - q:pre + q + 1])), 1e-3)
        out[rows, 0] = np.clip(b / scale, -CLIP, CLIP)
        out[rows, 1] = np.clip(tc / scale, -CLIP, CLIP)
    return out


class _Block(nn.Module):
    """Conv -> BatchNorm -> GELU. A local copy, as in the other models."""

    def __init__(self, cin: int, cout: int, k: int, stride: int = 1, dilation: int = 1):
        super().__init__()
        self.conv = nn.Conv1d(cin, cout, k, stride=stride, padding=dilation * (k // 2), dilation=dilation, bias=False)
        self.bn = nn.BatchNorm1d(cout)
        self.act = nn.GELU()

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class TemplateComparator(nn.Module):
    """(batch, 2, W) beat and template -> (batch,) logit of "ventricular".
    The first layer sees beat, template and their difference side by side,
    so its filters compare them locally, sample by sample."""

    def __init__(self, width: int = 32, dropout: float = 0.2):
        super().__init__()
        w = width
        self.body = nn.Sequential(
            _Block(3, w // 2, 7),              # 201
            _Block(w // 2, w, 7, stride=2),    # 101
            _Block(w, w, 5),
            _Block(w, 2 * w, 5, stride=2),     # 51
            _Block(2 * w, 2 * w, 5, dilation=2),
            _Block(2 * w, 2 * w, 3, stride=2),  # 26
        )
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(4 * w, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.cat([x, x[:, :1] - x[:, 1:2]], dim=1)
        h = self.body(x)
        h = torch.cat([h.mean(dim=-1), h.amax(dim=-1)], dim=1)
        return self.head(self.drop(h)).squeeze(-1)


def _stretch(x: torch.Tensor, factor: torch.Tensor, centre: int) -> torch.Tensor:
    """x (n, c, W) stretched in time about the sample `centre` by factor (n,),
    by linear interpolation; samples from outside the window hold the edge."""
    n, c, W = x.shape
    i = torch.arange(W, device=x.device, dtype=x.dtype)[None, :]
    src = (centre + (i - centre) / factor[:, None]).clamp(0, W - 1)          # (n, W)
    lo = src.floor().long()
    hi = (lo + 1).clamp(max=W - 1)
    w = (src - lo.to(x.dtype))[:, None, :]
    lo, hi = lo[:, None, :].expand(n, c, W), hi[:, None, :].expand(n, c, W)
    return x.gather(2, lo) * (1 - w) + x.gather(2, hi) * w


def augment(x: torch.Tensor, gen: torch.Generator | None = None, fs: int = 250) -> torch.Tensor:
    """Training only. Two kinds (our choices, not measured):

    Joint, the same change to beat and template: whether a beat is ventricular
    depends only on how it differs from the patient's own beat, so any change
    made to both keeps the answer. These make new "patients" without end, and
    keep the model from learning the training patients' shapes instead of the
    comparison: polarity flipped (half the time), QRS and T stretched in time
    together by 0.8 to 1.3 (wide and narrow own beats, as in BBB), a random
    short smoothing filter on both (a different lead angle). Both are then
    scaled again by the template's QRS size, as pair_inputs does.

    Beat only, what a beat does from one hour to the next on a patch: size
    0.85 to 1.15, a shift of up to 2 samples, slow baseline drift up to 0.1,
    noise 0.03 (template QRS sizes). The template gets a little noise too, as
    it is an estimate."""
    n, _, W = x.shape
    dev, dt = x.device, x.dtype
    pre, _, _, q = sizes(fs)

    def u(lo, hi, *shape):
        return (lo + (hi - lo) * torch.rand(*shape, generator=gen)).to(dev, dt)

    def coin(p):
        return (torch.rand(n, generator=gen) < p).to(dev)
    y = x.clone()
    flip = coin(0.5)
    y[flip] = -y[flip]
    st = coin(0.5)
    if st.any():
        y[st] = _stretch(y[st], u(0.8, 1.3, int(st.sum())), pre)
    fl = coin(0.5)
    if fl.any():
        k = u(0.0, 1.0, int(fl.sum()), 5)
        k = k / k.sum(1, keepdim=True)
        z = y[fl]
        pad = torch.nn.functional.pad(z.reshape(-1, 1, W), (2, 2), mode="replicate")
        kk = k.repeat_interleave(2, dim=0)[:, None, :]
        z = torch.nn.functional.conv1d(pad.reshape(1, -1, W + 4), kk, groups=kk.shape[0]).reshape(-1, 2, W)
        y[fl] = z
    t_part = y[:, 1, pre - q:pre + q + 1]
    scale = (t_part.amax(1) - t_part.amin(1)).clamp(min=1e-3)[:, None, None]
    y = y / scale
    b = y[:, 0] * u(0.85, 1.15, n, 1)
    s = torch.randint(-2, 3, (n,), generator=gen).tolist()
    b = torch.stack([torch.roll(r, k) for r, k in zip(b, s)]) if any(s) else b
    t = torch.arange(W, device=dev, dtype=dt)[None, :] / W
    b = b + u(0.0, 0.1, n, 1) * torch.sin(2 * np.pi * u(0.1, 0.6, n, 1) * t + u(0, 2 * np.pi, n, 1))
    b = b + 0.03 * torch.randn(n, W, generator=gen).to(dev, dt)
    tp = y[:, 1] + 0.01 * torch.randn(n, W, generator=gen).to(dev, dt)
    return torch.stack([b, tp], dim=1).clamp(-CLIP, CLIP)


def n_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


# ------------------------------------------------------------------ is it a heartbeat at all?
SIZE_QUANTILE = 0.001       # limits: the 0.1% and 99.9% points of real beats' size (29 November)


def size_ratio(beats: np.ndarray, tpl_wide: np.ndarray, fs: int) -> np.ndarray:
    """Each beat's peak-to-peak over the patient's template's, over the wide
    window (0.30 s before R to 0.50 s after). beats: (n, W + 2 lag) as the
    pairs and the app cut them; tpl_wide: (W,)."""
    _, W, lag, _ = sizes(fs)
    b = np.asarray(beats, float)
    if b.ndim == 1:
        b = b[None]
    return np.ptp(b[:, lag:lag + W], axis=1) / max(float(np.ptp(np.asarray(tpl_wide, float))), 1e-9)


def size_limits(ratios: np.ndarray, q: float = SIZE_QUANTILE) -> tuple:
    """(low, high): the q and 1 - q points of the size of beats the experts
    labelled, from training patients only. Outside them a "beat" is far
    smaller or bigger than any real beat of these patients: noise the quality
    gate let through (seen 29 November: about 100 times the template)."""
    r = np.asarray(ratios, float)
    r = r[np.isfinite(r) & (r > 0)]
    return float(np.quantile(r, q)), float(np.quantile(r, 1.0 - q))


def plausible(ratio: np.ndarray, limits) -> np.ndarray:
    """True where the size is inside the limits; all True without limits."""
    r = np.asarray(ratio, float)
    if limits is None:
        return np.ones(r.shape, bool)
    lo, hi = limits
    return (r >= lo) & (r <= hi)

