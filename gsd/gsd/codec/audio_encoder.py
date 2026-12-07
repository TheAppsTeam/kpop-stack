"""Causal SEANet-style encoder: 24 kHz waveform -> Gaussian posterior over 12.5 Hz continuous latents."""

from __future__ import annotations

import torch
import torch.nn as nn

from gsd.codec.streaming import CausalConv1d, ResidualUnit, StreamingModule, StreamingSequential
from gsd.config import CodecConfig


def channel_plan(cfg: CodecConfig) -> list[int]:
    chans = [cfg.channels]
    for _ in cfg.strides:
        chans.append(min(chans[-1] * 2, cfg.max_channels))
    return chans


class CodecEncoder(StreamingModule):
    def __init__(self, cfg: CodecConfig):
        super().__init__()
        chans = channel_plan(cfg)
        layers: list[nn.Module] = [CausalConv1d(1, chans[0], cfg.kernel_size)]
        for i, s in enumerate(cfg.strides):
            for d in cfg.dilations:
                layers.append(ResidualUnit(chans[i], 3, d))
            layers += [nn.ELU(), CausalConv1d(chans[i], chans[i + 1], 2 * s, stride=s)]
        layers += [nn.ELU(), CausalConv1d(chans[-1], 2 * cfg.latent_dim, 3)]
        self.net = StreamingSequential(*layers)

    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        """(B, 1, N) -> (B, 2 * latent_dim, N / hop) posterior parameters (mean, logvar)."""
        return self.net(wav)

    def init_state(self, batch: int, device=None, dtype=torch.float32):
        return self.net.init_state(batch, device, dtype)

    def stream(self, wav: torch.Tensor, state):
        return self.net.stream(wav, state)
