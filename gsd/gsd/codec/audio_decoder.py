"""Causal SEANet-style decoder: 12.5 Hz continuous latents -> 24 kHz waveform, streamable frame by frame."""

from __future__ import annotations

import torch
import torch.nn as nn

from gsd.codec.audio_encoder import channel_plan
from gsd.codec.streaming import (
    CausalConv1d,
    CausalConvTranspose1d,
    ResidualUnit,
    StreamingModule,
    StreamingSequential,
)
from gsd.config import CodecConfig


class CodecDecoder(StreamingModule):
    def __init__(self, cfg: CodecConfig):
        super().__init__()
        chans = channel_plan(cfg)
        layers: list[nn.Module] = [CausalConv1d(cfg.latent_dim, chans[-1], cfg.kernel_size)]
        for i in reversed(range(len(cfg.strides))):
            s = cfg.strides[i]
            layers += [nn.ELU(), CausalConvTranspose1d(chans[i + 1], chans[i], 2 * s, s)]
            for d in cfg.dilations:
                layers.append(ResidualUnit(chans[i], 3, d))
        layers += [nn.ELU(), CausalConv1d(chans[0], 1, cfg.kernel_size)]
        self.net = StreamingSequential(*layers)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """(B, latent_dim, T) -> (B, 1, T * hop)."""
        return self.net(z)

    def init_state(self, batch: int, device=None, dtype=torch.float32):
        return self.net.init_state(batch, device, dtype)

    def stream(self, z: torch.Tensor, state):
        return self.net.stream(z, state)
