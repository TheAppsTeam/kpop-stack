"""Breath Dynamics — pauses and breathing (the "pen lifts" of speech).

Two pieces:

1. ``LungReservoir`` — a deliberately simple, physically motivated latent: an air reservoir L in [0, 1]
   that drains while phonating (faster when loud) and refills during inhalations (and slowly during
   silence). It is computed from data during training and from the model's own predictions during
   generation, and is fed into the dynamic state. The model therefore *feels* when it is running out
   of air, and breath pauses land where a human would put them: at syntactic boundaries *and* when
   the reservoir is low — long sentences get breaths, short ones do not.

2. ``detect_pauses_and_breaths`` — heuristic frame labels {speech, pause, breath} from energy and
   voicing, used to supervise ``BreathPauseHead`` and to know when inhalation happened. Replace with
   a dedicated breath detector when available; heavily denoised corpora (e.g. LibriTTS-R) lose breaths,
   so prefer raw podcast/audiobook audio for this component.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn

SPEECH, PAUSE, BREATH = 0, 1, 2


def detect_pauses_and_breaths(
    energy_db: np.ndarray,
    vuv: np.ndarray,
    min_pause_frames: int = 2,
    quiet_margin_db: float = 12.0,
    silence_margin_db: float = 35.0,
) -> np.ndarray:
    """energy_db / vuv: (T, k) per latent frame (raw dB, 0/1). Returns labels (T,) in {0, 1, 2}.

    A frame is quiet if it is mostly unvoiced and >= ``quiet_margin_db`` below the speech level.
    Runs of quiet frames become pauses; a pause whose level stays within ``silence_margin_db`` of the
    speech level (audible, noise-like) is labelled as a breath.
    """
    T = energy_db.shape[0]
    labels = np.zeros(T, dtype=np.int64)
    if T == 0:
        return labels
    voiced = vuv > 0.5
    ref = energy_db[voiced] if voiced.any() else energy_db.reshape(-1)
    speech_level = float(np.percentile(ref, 90))
    frame_energy = energy_db.mean(axis=1)
    quiet = (voiced.mean(axis=1) < 0.25) & (frame_energy < speech_level - quiet_margin_db)
    t = 0
    while t < T:
        if not quiet[t]:
            t += 1
            continue
        start = t
        while t < T and quiet[t]:
            t += 1
        if t - start >= min_pause_frames:
            seg = frame_energy[start:t]
            audible = seg.max() > speech_level - silence_margin_db
            interior = start > 0 and t < T  # inhalations happen between phrases
            labels[start:t] = BREATH if (audible and interior) else PAUSE
    return labels


@dataclass
class LungReservoir:
    drain: float = 0.02  # per 80 ms frame of phonation at moderate loudness (~4 s breath group)
    refill: float = 0.25  # per frame of inhalation
    rest_refill: float = 0.03  # per frame of silence
    init: float = 1.0

    def step(self, level: torch.Tensor, phonation: torch.Tensor, loudness: torch.Tensor, inhale: torch.Tensor):
        level = (
            level
            - self.drain * phonation * (0.5 + loudness)
            + self.refill * inhale
            + self.rest_refill * (1.0 - phonation) * (1.0 - inhale)
        )
        return level.clamp(0.0, 1.0)

    def simulate(self, phonation: torch.Tensor, loudness: torch.Tensor, inhale: torch.Tensor) -> torch.Tensor:
        """(B, T) inputs -> (B, T) reservoir level *before* each frame (causal)."""
        B, T = phonation.shape
        level = torch.full((B,), self.init, device=phonation.device, dtype=phonation.dtype)
        out = []
        for t in range(T):
            out.append(level)
            level = self.step(level, phonation[:, t], loudness[:, t], inhale[:, t])
        return torch.stack(out, dim=1)


def loudness_from_energy(energy_norm: torch.Tensor) -> torch.Tensor:
    """Normalised energy (see prosody_engine.normalize_energy) -> loudness in [0, 1]."""
    return ((energy_norm + 1.0) / 2.0).clamp(0.0, 1.0)


class BreathPauseHead(nn.Module):
    """Predicts {speech, pause, breath} for the frame being generated from context + reservoir."""

    def __init__(self, d_model: int):
        super().__init__()
        self.proj = nn.Linear(d_model + 1, 3)

    def forward(self, h: torch.Tensor, lung: torch.Tensor) -> torch.Tensor:
        return self.proj(torch.cat([h, lung[..., None].to(h.dtype)], dim=-1))
