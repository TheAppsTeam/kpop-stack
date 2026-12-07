"""Voice DNA — persistent identity of a voice (the analogue of the writer embedding in PenGPT).

A compact vector g that captures timbre, typical F0 range, articulation habits, accent, rhythm and
breathing style. It is computed from reference audio latents (zero-shot) and/or stored in a table of
enrolled voices. It conditions every layer of the backbone through AdaLN, so the voice stays
recognisable whatever the context, state or sampled variation.

The voice is never stored as recordings of words: only g (and optionally a short prompt).
"""

from __future__ import annotations

from typing import Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from gsd.config import VoiceConfig
from gsd.core.stochastic_state import AttentivePooling


class MaskedResConv(nn.Module):
    def __init__(self, dim: int, dilation: int):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.conv = nn.Conv1d(dim, 2 * dim, kernel_size=3, padding=dilation, dilation=dilation)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor]) -> torch.Tensor:
        h = self.norm(x)
        if mask is not None:
            h = h.masked_fill(~mask[..., None], 0.0)
        h = F.glu(self.conv(h.transpose(1, 2)), dim=1).transpose(1, 2)
        return x + h


class VoiceDNA(nn.Module):
    def __init__(self, latent_dim: int, cfg: VoiceConfig):
        super().__init__()
        self.dim = cfg.dim
        self.inp = nn.Linear(latent_dim, cfg.hidden)
        self.blocks = nn.ModuleList([MaskedResConv(cfg.hidden, 2**i) for i in range(cfg.n_layers)])
        self.pool = AttentivePooling(cfg.hidden, cfg.dim)
        self.norm = nn.LayerNorm(cfg.dim)
        self.null = nn.Parameter(torch.zeros(cfg.dim))  # "no voice" (conditioning dropout / CFG)
        self.table = nn.Embedding(cfg.n_enrolled, cfg.dim) if cfg.n_enrolled > 0 else None

    def encode(self, ref: torch.Tensor, ref_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        x = self.inp(ref)
        for block in self.blocks:
            x = block(x, ref_mask)
        return self.norm(self.pool(x, ref_mask))

    def forward(
        self,
        ref: Optional[torch.Tensor] = None,
        ref_mask: Optional[torch.Tensor] = None,
        voice_ids: Optional[torch.Tensor] = None,
        batch_size: Optional[int] = None,
        drop: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if voice_ids is not None and self.table is not None:
            g = self.table(voice_ids)
        elif ref is not None and ref.shape[1] > 0:
            g = self.encode(ref, ref_mask)
            if ref_mask is not None:  # items without any reference frame -> null voice
                g = torch.where(ref_mask.any(-1, keepdim=True), g, self.null.to(g))
        else:
            if batch_size is None:
                raise ValueError("batch_size is required when no reference is given")
            g = self.null[None].expand(batch_size, -1)
        if drop is not None:
            g = torch.where(drop[:, None], self.null.to(g), g)
        return g

    @torch.no_grad()
    def enroll(self, references: Sequence[torch.Tensor]) -> torch.Tensor:
        """Average identity over several reference utterances (each (T, D)) -> persistent DNA (D,)."""
        embs = [self.encode(r[None].to(self.null.device)) for r in references]
        return torch.cat(embs, 0).mean(0)
