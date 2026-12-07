"""Turn-taking via Voice Activity Projection (VAP; Ekstedt & Skantze, 2022).

At every frame the model predicts the voice activity of both speakers over the next 2 s, discretised
into 4 bins (0.2, 0.4, 0.6, 0.8 s) per speaker -> 8 bits -> 256 classes. It is self-supervised
(labels come from voice activity alone) and its marginals answer the questions a dialogue system
needs: is the partner about to stop? is this overlap a backchannel or a barge-in? should I start now?
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

N_SPEAKERS = 2
N_BINS = 4
N_CLASSES = 2 ** (N_SPEAKERS * N_BINS)


def bin_edges(bins_s: Sequence[float], rate: float) -> np.ndarray:
    """Cumulative bin boundaries in frames at ``rate`` Hz: e.g. (0, 10, 30, 60, 100) at 50 Hz."""
    edges = np.concatenate([[0.0], np.cumsum(bins_s)]) * rate
    return np.round(edges).astype(np.int64)


def vap_labels(
    va: np.ndarray,
    va_rate: float,
    frame_rate: float,
    n_frames: int,
    bins_s: Sequence[float] = (0.2, 0.4, 0.6, 0.8),
    threshold: float = 0.5,
) -> tuple[np.ndarray, np.ndarray]:
    """va: (N, 2) voice activity at ``va_rate``. Returns class labels (n_frames,) and validity mask.

    The label of frame t describes the future after the end of frame t. Bit (s * 4 + b) is speaker s
    active in bin b. Frames whose 2 s future window exceeds the recording are invalid.
    """
    va = np.asarray(va, dtype=np.float64)
    N = va.shape[0]
    edges = bin_edges(bins_s, va_rate)
    csum = np.concatenate([np.zeros((1, N_SPEAKERS)), np.cumsum(va, axis=0)], axis=0)
    labels = np.zeros(n_frames, dtype=np.int64)
    valid = np.zeros(n_frames, dtype=bool)
    for t in range(n_frames):
        start = int(round((t + 1) / frame_rate * va_rate))
        if start + edges[-1] > N:
            continue
        cls = 0
        for s in range(N_SPEAKERS):
            for b in range(N_BINS):
                a, e = start + edges[b], start + edges[b + 1]
                mean = (csum[e, s] - csum[a, s]) / max(e - a, 1)
                if mean > threshold:
                    cls |= 1 << (s * N_BINS + b)
        labels[t] = cls
        valid[t] = True
    return labels, valid


def class_bits() -> torch.Tensor:
    """(256, 8) float matrix of bit states for every class."""
    classes = torch.arange(N_CLASSES)
    return ((classes[:, None] >> torch.arange(N_SPEAKERS * N_BINS)[None]) & 1).float()


class VAPHead(nn.Module):
    def __init__(self, d_model: int):
        super().__init__()
        self.proj = nn.Linear(d_model, N_CLASSES)
        self.register_buffer("bits", class_bits(), persistent=False)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.proj(h)

    def bin_probs(self, logits: torch.Tensor) -> torch.Tensor:
        """(..., 256) logits -> (..., 2 speakers, 4 bins) activity probabilities."""
        p = torch.softmax(logits.float(), dim=-1) @ self.bits
        return p.view(*logits.shape[:-1], N_SPEAKERS, N_BINS)

    def summary(self, logits: torch.Tensor) -> dict:
        p = self.bin_probs(logits)
        return {"p_now": p[..., 0], "p_future": p[..., 2:].mean(-1)}


def vap_loss(logits: torch.Tensor, labels: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    if valid.sum() == 0:
        return logits.sum() * 0.0
    return F.cross_entropy(logits[valid], labels[valid])
