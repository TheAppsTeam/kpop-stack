"""Full-Duplex Engine — hearing the partner while speaking.

Two synchronous streams at the latent frame rate (12.5 Hz = 80 ms): the agent's own latents (generated)
and the partner's latents (encoded from the microphone with the same codec). At every frame the
backbone input is the sum of both embeddings — the multi-stream idea of Moshi (Kyutai), here with
continuous latents. The agent always emits a frame; when it is not talking it emits silence-like
latents, so overlaps, backchannels ("угу") and interruptions are modelled natively.

Training data: two-channel dialogues (one speaker per channel), e.g. Expresso improvised dialogues,
AMI headset mics, synthetic two-speaker conversations generated with the TTS itself (as Moshi did).
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


class DuplexFusion(nn.Module):
    """Embeds the partner stream (previous frame latents + voice activity) into the backbone input."""

    def __init__(self, latent_dim: int, dim: int):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(latent_dim + 1, dim), nn.SiLU(), nn.Linear(dim, dim))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, partner_prev: torch.Tensor, partner_vad_prev: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([partner_prev, partner_vad_prev[..., None].to(partner_prev.dtype)], dim=-1))


def energy_vad(chunk: np.ndarray, threshold_db: float = -45.0) -> float:
    """Crude frame VAD (probability-like in [0, 1]) for runtime use; swap for Silero VAD in production."""
    level = 10 * np.log10(np.mean(np.asarray(chunk, dtype=np.float64) ** 2) + 1e-12)
    return float(1.0 / (1.0 + np.exp(-(level - threshold_db) / 3.0)))


def frame_voice_activity(wav: np.ndarray, sample_rate: int, rate: float = 50.0, threshold_db: float = -45.0) -> np.ndarray:
    """Per-frame voice activity (0/1) at ``rate`` Hz from one channel (used to build VAP labels)."""
    hop = int(round(sample_rate / rate))
    n = len(wav) // hop
    if n == 0:
        return np.zeros(0, dtype=np.float32)
    frames = np.asarray(wav[: n * hop], dtype=np.float64).reshape(n, hop)
    level = 10 * np.log10(frames.var(axis=1) + 1e-12)
    active = level > threshold_db
    # fill gaps shorter than 200 ms and remove blips shorter than 100 ms
    out = active.copy()
    gap = int(0.2 * rate)
    blip = int(0.1 * rate)
    idx = np.nonzero(active)[0]
    for a, b in zip(idx[:-1], idx[1:]):
        if 1 < b - a <= gap:
            out[a:b] = True
    t = 0
    while t < n:
        if out[t]:
            s = t
            while t < n and out[t]:
                t += 1
            if t - s < blip:
                out[s:t] = False
        else:
            t += 1
    return out.astype(np.float32)
