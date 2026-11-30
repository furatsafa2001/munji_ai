"""Delineator: P, QRS and T boundaries on one lead, as per-sample segmentation.

    from munji_ai.models.delineator import build, predict_long
    model = build()
    logits = model(x)                    # (N, L) -> (N, 4, L): background, P, QRS, T
    mask = predict_long(model, signal)   # any length, normalised windows inside

The beat segmenter's U-Net (ConvNeXt V2 encoder, models/beat_segmenter.py),
with one addition. Its stem downsamples by 4 at once, which suits beat
classes but not boundaries: 4 samples at 250 Hz is 16 ms, more than the IEC
60601-2-25 tolerance of 10 ms on QRS duration. So a full-resolution path
(two small convolutions on the signal and its derivative) joins the decoder's
output before the head, the way a U-Net's first skip connection does. The
encoder, decoder and their sizes are the beat segmenter's, so it costs little
and ports to TFLite the same way.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import TARGET_FS
from ..data.delineation import WAVES
from .beat_segmenter import BeatSegmenter, LayerNorm1d

WINDOW_SEC = 10.0        # LUDB's length; inference slides windows this long
STRIDE_SEC = 5.0         # half-overlap: every sample is seen twice, edges included


class Delineator(BeatSegmenter):
    def __init__(self, n_classes: int = len(WAVES), widths=(24, 48, 96, 128),
                 depths=(2, 2, 3, 2), drop_path: float = 0.05, fine: int = 16):
        super().__init__(n_classes=n_classes, widths=widths, depths=depths,
                         drop_path=drop_path)
        self.fine = nn.Sequential(
            nn.Conv1d(2, fine, 7, padding=3), LayerNorm1d(fine), nn.GELU(),
            nn.Conv1d(fine, fine, 7, padding=3), LayerNorm1d(fine), nn.GELU(),
        )
        self.head = nn.Sequential(
            nn.Conv1d(widths[0] + fine, widths[0], 5, padding=2),
            LayerNorm1d(widths[0]),
            nn.GELU(),
            nn.Conv1d(widths[0], n_classes, 1),
        )

    def forward(self, x):
        if x.dim() == 2:
            x = x.unsqueeze(1)
        if x.shape[1] == 1:
            x = self.with_derivative(x)
        length = x.shape[-1]
        h = self.stem(x)
        skips = []
        for i, stage in enumerate(self.stages):
            h = stage(h)
            if i < len(self.downs):
                skips.append(h)
                h = self.downs[i](h)
        for up, skip in zip(self.ups, reversed(skips)):
            h = up(h, skip)
        h = F.interpolate(h, size=length, mode="linear", align_corners=False)
        return self.head(torch.cat([h, self.fine(x)], dim=1))


def build(**kw) -> Delineator:
    return Delineator(**kw)


@torch.no_grad()
def predict_long(model: nn.Module, signal, fs: int = TARGET_FS, device: str | torch.device = "cpu",
                 window_sec: float = WINDOW_SEC, stride_sec: float = STRIDE_SEC, batch: int = 1) -> np.ndarray:
    """Class mask over a signal of any length (model path, not normalised).

    Each window is normalised on its own, as in training; class
    probabilities of overlapping windows are averaged, then argmax. batch:
    windows per forward pass (the same result, faster on long records).
    """
    from ..data.preprocess import normalize

    model.eval()
    y = np.asarray(signal, np.float64)
    n = y.size
    win, step = int(window_sec * fs), int(stride_sec * fs)
    if n <= win:
        starts = [0]
        win = n
    else:
        starts = list(range(0, n - win + 1, step))
        if starts[-1] != n - win:
            starts.append(n - win)
    acc = np.zeros((len(WAVES), n), np.float64)
    cnt = np.zeros(n, np.float64)
    for k in range(0, len(starts), max(1, batch)):
        group = starts[k:k + max(1, batch)]
        seg = np.stack([normalize(y[s:s + win]) for s in group]).astype(np.float32)
        p = torch.softmax(model(torch.from_numpy(seg).to(device)), dim=1).cpu().numpy()
        for s, ps in zip(group, p):
            acc[:, s:s + win] += ps
            cnt[s:s + win] += 1
    return (acc / np.maximum(cnt, 1)).argmax(axis=0).astype(np.int8)
