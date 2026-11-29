"""The wide-baseline model: is the patient's own beat wide? (docs/wide_baseline.md)

Input: the patch-on wide template (0.30 s before R to 0.50 s after, 201
samples at 250 Hz), centred on its median and scaled by its own peak to peak:
width is a matter of time, not size. Output: one logit, "wide" meaning a
global QRS of 120 ms or more (complete BBB, paced, other wide).
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

VERSION = 1
CLIP = 4.0
W = 201


def prep(templates: np.ndarray) -> np.ndarray:
    """(n, 201) templates -> (n, 1, 201) float32 model input."""
    t = np.asarray(templates, float)
    if t.ndim == 1:
        t = t[None]
    t = t - np.median(t, axis=1, keepdims=True)
    t = t / np.maximum(np.ptp(t, axis=1, keepdims=True), 1e-9)
    return np.clip(t, -CLIP, CLIP)[:, None, :].astype(np.float32)


def augment(x: np.ndarray, gen: np.random.Generator) -> np.ndarray:
    """Changes that keep the width (never a time stretch, which would change
    the answer): size, polarity, a random 5-tap filter (another lead angle),
    a small shift, noise."""
    x = np.array(x, float, copy=True)
    n = len(x)
    x *= gen.uniform(0.7, 1.3, (n, 1, 1))
    x *= np.where(gen.random((n, 1, 1)) < 0.5, -1.0, 1.0)
    for i in range(n):
        k = np.r_[0.0, 0.0, 1.0, 0.0, 0.0] + gen.normal(0, 0.08, 5)
        x[i, 0] = np.convolve(x[i, 0], k, mode="same")
        x[i, 0] = np.roll(x[i, 0], int(gen.integers(-4, 5)))
    x += gen.normal(0, 0.02, x.shape)
    x -= np.median(x, axis=2, keepdims=True)
    x /= np.maximum(np.ptp(x, axis=2, keepdims=True), 1e-9)
    return np.clip(x, -CLIP, CLIP).astype(np.float32)


class _Block(nn.Module):
    """Conv -> BatchNorm -> GELU. A local copy, as in the other models."""

    def __init__(self, cin: int, cout: int, k: int, stride: int = 1, dilation: int = 1):
        super().__init__()
        self.conv = nn.Conv1d(cin, cout, k, stride=stride, padding=dilation * (k // 2), dilation=dilation, bias=False)
        self.bn = nn.BatchNorm1d(cout)
        self.act = nn.GELU()

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class WideBaseline(nn.Module):
    """(batch, 1, 201) template -> (batch,) logit of "wide". Dilated
    convolutions see up to about 200 ms at once, the scale of a wide QRS."""

    def __init__(self, width: int = 24):
        super().__init__()
        w = width
        self.body = nn.Sequential(
            _Block(1, w, 7), _Block(w, w, 7, dilation=2), _Block(w, 2 * w, 7, stride=2),
            _Block(2 * w, 2 * w, 7, dilation=2), _Block(2 * w, 2 * w, 7, dilation=4), _Block(2 * w, 2 * w, 5))
        self.head = nn.Linear(4 * w, 1)

    def forward(self, x):
        h = self.body(x)
        return self.head(torch.cat([h.mean(-1), h.amax(-1)], 1)).squeeze(1)


def n_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
