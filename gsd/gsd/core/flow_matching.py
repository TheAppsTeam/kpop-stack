"""Stochastic Flow Head: generates the next continuous audio latent frame.

Rectified flow / flow matching (Lipman et al. 2023, Liu et al. 2023) on a per-frame basis, conditioned
on the backbone context ``h_t`` and the dynamic speech state ``S_t`` — the same family of heads as
CALM / Pocket TTS (Kyutai), which use an MLP with AdaLN conditioning on top of a causal Transformer.

Training: x_tau = (1 - tau) * x0 + tau * x1,  x0 ~ N(0, I),  target velocity = x1 - x0.
Sampling: Euler integration from tau=0 to 1. The initial noise is *supplied by the caller*, which is
how GSD injects temporally correlated frame-level variability (see ``stochastic_state.CorrelatedNoise``):
each frame's noise is still marginally N(0, I) — exactly what the head saw in training — but
consecutive frames are correlated, so variations evolve smoothly instead of flickering.

``temperature`` follows the Pocket TTS convention: it is the *variance* of the initial noise.
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


def timestep_embedding(t: torch.Tensor, dim: int = 256, max_period: float = 10000.0) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(
        -math.log(max_period) * torch.arange(half, device=t.device, dtype=torch.float32) / half
    )
    args = (t.float() * 1000.0)[:, None] * freqs[None]
    return torch.cat([torch.cos(args), torch.sin(args)], dim=-1)


class AdaLNResBlock(nn.Module):
    def __init__(self, width: int, cond_width: int, expansion: int = 2):
        super().__init__()
        self.norm = nn.LayerNorm(width, elementwise_affine=False, eps=1e-6)
        self.mod = nn.Linear(cond_width, 3 * width)
        nn.init.zeros_(self.mod.weight)
        nn.init.zeros_(self.mod.bias)
        self.mlp = nn.Sequential(
            nn.Linear(width, width * expansion), nn.SiLU(), nn.Linear(width * expansion, width)
        )

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        shift, scale, gate = self.mod(c).chunk(3, dim=-1)
        return x + gate * self.mlp(self.norm(x) * (1 + scale) + shift)


class FlowHead(nn.Module):
    def __init__(
        self,
        latent_dim: int,
        cond_dim: int,
        width: int = 512,
        n_layers: int = 6,
        time_sampling: str = "logit_normal",
    ):
        super().__init__()
        self.latent_dim = latent_dim
        self.time_sampling = time_sampling
        self.x_in = nn.Linear(latent_dim, width)
        self.c_in = nn.Linear(cond_dim, width)
        self.t_in = nn.Sequential(nn.Linear(256, width), nn.SiLU(), nn.Linear(width, width))
        self.blocks = nn.ModuleList([AdaLNResBlock(width, width) for _ in range(n_layers)])
        self.out_norm = nn.LayerNorm(width, elementwise_affine=False, eps=1e-6)
        self.out_mod = nn.Linear(width, 2 * width)
        self.out = nn.Linear(width, latent_dim)
        for layer in (self.out_mod, self.out):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, x: torch.Tensor, t: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        """Velocity field v(x_t, t | cond). x: (N, D), t: (N,), cond: (N, C)."""
        c = F.silu(self.c_in(cond) + self.t_in(timestep_embedding(t)))
        h = self.x_in(x)
        for block in self.blocks:
            h = block(h, c)
        shift, scale = self.out_mod(c).chunk(2, dim=-1)
        return self.out(self.out_norm(h) * (1 + scale) + shift)

    def sample_time(self, n: int, device: torch.device) -> torch.Tensor:
        if self.time_sampling == "logit_normal":  # emphasises mid noise levels (SD3)
            return torch.sigmoid(torch.randn(n, device=device))
        return torch.rand(n, device=device)

    def loss(self, x1: torch.Tensor, cond: torch.Tensor, multiplier: int = 1):
        """Flow-matching loss.

        Returns per-item loss (N,), a one-step estimate of x1 for perceptual losses (N, D), and the
        noise level used for that estimate (N,) — its reliability grows with tau.
        """
        N, D = x1.shape
        m = max(1, int(multiplier))
        x1r = x1.repeat_interleave(m, 0) if m > 1 else x1
        cr = cond.repeat_interleave(m, 0) if m > 1 else cond
        t = self.sample_time(N * m, x1.device)
        x0 = torch.randn_like(x1r)
        tt = t[:, None].to(x1r.dtype)
        xt = (1 - tt) * x0 + tt * x1r
        v = self(xt, t, cr)
        per_item = (v.float() - (x1r - x0).float()).pow(2).mean(-1).view(N, m).mean(-1)
        x1_hat = (xt + (1 - tt) * v).view(N, m, D)[:, 0]
        return per_item, x1_hat, t.view(N, m)[:, 0]

    @torch.no_grad()
    def sample(
        self,
        cond: torch.Tensor,
        noise: Optional[torch.Tensor] = None,
        steps: int = 8,
        temperature: float = 1.0,
        cond_uncond: Optional[torch.Tensor] = None,
        guidance: float = 1.0,
    ) -> torch.Tensor:
        N = cond.shape[0]
        x = noise if noise is not None else torch.randn(N, self.latent_dim, device=cond.device)
        x = x.to(cond.dtype) * math.sqrt(max(temperature, 0.0))
        steps = max(1, int(steps))
        dt = 1.0 / steps
        use_cfg = cond_uncond is not None and guidance != 1.0
        for i in range(steps):
            t = torch.full((N,), i * dt, device=cond.device)
            v = self(x, t, cond)
            if use_cfg:
                vu = self(x, t, cond_uncond)
                v = vu + guidance * (v - vu)
            x = x + dt * v
        return x
