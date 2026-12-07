"""Speech Memory — what was said before, and *how* it was said.

Each previous utterance (own or the partner's) is compressed by a Perceiver-style resampler into a
few memory tokens (``n_tokens`` learned queries cross-attending to the utterance latents). The bank
keeps the last ``max_utts`` utterances; the backbone cross-attends to them together with the text.

This gives long-horizon consistency (how a name was pronounced, habitual intonation in this
conversation, the partner's energy) without an ever-growing KV cache — the CSM idea of conditioning
on previous turns, made constant-size.
"""

from __future__ import annotations

from collections import deque
from typing import Optional

import torch
import torch.nn as nn

from gsd.core.transformer import CrossAttention, RMSNorm, SwiGLU

SELF, PARTNER = 0, 1


class SpeechMemory(nn.Module):
    def __init__(self, latent_dim: int, dim: int, n_tokens: int = 8, n_heads: int = 4, max_utts: int = 16):
        super().__init__()
        self.n_tokens = n_tokens
        self.max_utts = max_utts
        self.inp = nn.Linear(latent_dim, dim)
        self.role = nn.Embedding(2, dim)
        self.queries = nn.Parameter(torch.randn(n_tokens, dim) * 0.02)
        self.norm_q = RMSNorm(dim)
        self.norm_kv = RMSNorm(dim)
        self.xattn = CrossAttention(dim, max(1, min(n_heads, dim // 32)))
        self.norm_ffn = RMSNorm(dim)
        self.ffn = SwiGLU(dim, 2.0)
        self.age = nn.Embedding(max_utts, dim)

    def compress(self, latents: torch.Tensor, mask: torch.Tensor, role: torch.Tensor) -> torch.Tensor:
        """(B, T, Da) utterance latents -> (B, n_tokens, dim) memory tokens."""
        B = latents.shape[0]
        kv = self.norm_kv(self.inp(latents) + self.role(role)[:, None])
        q = self.queries[None].expand(B, -1, -1)
        q = q + self.xattn(self.norm_q(q), kv, mask)[0]
        return q + self.ffn(self.norm_ffn(q))

    def assemble(self, tokens: list[torch.Tensor], valid: list[torch.Tensor]):
        """Ordered oldest -> newest lists of (B, n, d) tokens and (B,) validity -> (B, N*n, d), (B, N*n)."""
        if not tokens:
            return None, None
        tokens, valid = tokens[-self.max_utts :], valid[-self.max_utts :]
        n_utts = len(tokens)
        out, masks = [], []
        for i, (tok, ok) in enumerate(zip(tokens, valid)):
            age = n_utts - 1 - i
            out.append(tok + self.age.weight[age])
            masks.append(ok[:, None].expand(-1, tok.shape[1]))
        return torch.cat(out, dim=1), torch.cat(masks, dim=1)


class MemoryBank:
    """Runtime bank of compressed utterances for one conversation (batch size 1 or B)."""

    def __init__(self, max_utts: int = 16):
        self.items: deque = deque(maxlen=max_utts)

    def add(self, tokens: torch.Tensor, valid: Optional[torch.Tensor] = None) -> None:
        if valid is None:
            valid = torch.ones(tokens.shape[0], dtype=torch.bool, device=tokens.device)
        self.items.append((tokens.detach(), valid))

    def clear(self) -> None:
        self.items.clear()

    def __len__(self) -> int:
        return len(self.items)

    def lists(self):
        return [t for t, _ in self.items], [v for _, v in self.items]
