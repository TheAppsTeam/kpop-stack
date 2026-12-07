"""Coarticulation Engine — phonetic context.

Coarticulation is not a post-process in GSD: the backbone generates a *continuous* trajectory of
latents frame by frame, so there are no unit boundaries to smooth. What this module provides is the
context that makes anticipatory coarticulation possible:

- local convolutions over symbols (phonological neighbourhood: palatalisation, assimilation,
  vowel reduction depend on neighbours);
- self-attention with an optional *lookahead window*: in reading mode every symbol sees the whole
  text (lookahead=None); in live mode text arrives incrementally and symbol i only sees symbols up to
  i + lookahead, so its encoding is stable while the rest of the sentence is still being produced;
- emphasis hints (``*word*`` markup or acoustic prominence during training) injected per symbol.

The backbone reads this context through cross-attention, so frame t can "prepare" the upcoming sound
before the current one is finished — the speech analogue of the pen anticipating the next letter.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from gsd.config import TextConfig
from gsd.core.transformer import EncoderBlock, RMSNorm


def lookahead_mask(length: int, lookahead: Optional[int], device=None) -> Optional[torch.Tensor]:
    """(1, 1, L, L) boolean: symbol i may attend to symbols j <= i + lookahead. None = no limit."""
    if lookahead is None:
        return None
    i = torch.arange(length, device=device)
    return (i[None, :] <= i[:, None] + lookahead)[None, None]


def word_pool(h: torch.Tensor, word_ids: torch.Tensor, n_words: int) -> torch.Tensor:
    """Average token features per word: (B, L, d) + (B, L) word ids -> (B, W, d)."""
    if n_words == 0:
        return h.new_zeros(h.shape[0], 0, h.shape[-1])
    onehot = (word_ids[:, None, :] == torch.arange(n_words, device=h.device)[None, :, None]).to(h.dtype)
    return (onehot @ h) / onehot.sum(-1, keepdim=True).clamp_min(1.0)


def broadcast_words(z: torch.Tensor, word_ids: torch.Tensor) -> torch.Tensor:
    """Per-word vectors (B, W, dz) -> per-token (B, L, dz); zeros for tokens outside words."""
    W = z.shape[1]
    if W == 0:
        return z.new_zeros(word_ids.shape[0], word_ids.shape[1], z.shape[-1])
    valid = (word_ids >= 0) & (word_ids < W)
    idx = word_ids.clamp(0, W - 1)
    out = torch.gather(z, 1, idx[..., None].expand(-1, -1, z.shape[-1]))
    return out * valid[..., None].to(z.dtype)


class ConvGLUBlock(nn.Module):
    def __init__(self, dim: int, kernel: int, dropout: float):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.conv = nn.Conv1d(dim, 2 * dim, kernel, padding=kernel // 2)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        h = self.norm(x).masked_fill(~mask[..., None], 0.0)
        h = F.glu(self.conv(h.transpose(1, 2)), dim=1).transpose(1, 2)
        return x + self.drop(h)


class PhoneticContextEncoder(nn.Module):
    def __init__(self, vocab_size: int, dim: int, cfg: TextConfig):
        super().__init__()
        self.cfg = cfg
        self.emb = nn.Embedding(vocab_size, dim)
        self.hint = nn.Linear(2, dim)  # [hint value, hint present]
        nn.init.zeros_(self.hint.weight)
        nn.init.zeros_(self.hint.bias)
        self.convs = nn.ModuleList([ConvGLUBlock(dim, cfg.conv_kernel, cfg.dropout) for _ in range(cfg.n_conv)])
        self.layers = nn.ModuleList([EncoderBlock(dim, cfg.n_heads, dropout=cfg.dropout) for _ in range(cfg.n_layers)])
        self.norm = RMSNorm(dim)

    def forward(
        self,
        tokens: torch.Tensor,
        mask: torch.Tensor,
        hint: Optional[torch.Tensor] = None,
        hint_mask: Optional[torch.Tensor] = None,
        lookahead: Optional[int] = -1,
        cond: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """tokens/mask: (B, L). hint/hint_mask: (B, L) per-token emphasis hints. lookahead=-1 -> config.
        cond: (B, dim) added to every symbol (the language: the same letter, another sound)."""
        x = self.emb(tokens)
        if cond is not None:
            x = x + cond[:, None, :].to(x.dtype)
        if hint is not None and hint_mask is not None:
            hm = hint_mask.to(x.dtype)
            x = x + self.hint(torch.stack([hint.to(x.dtype) * hm, hm], dim=-1))
        for conv in self.convs:
            x = conv(x, mask)
        la = self.cfg.lookahead if lookahead == -1 else lookahead
        attn_mask = lookahead_mask(tokens.shape[1], la, tokens.device)
        for layer in self.layers:
            x = layer(x, attn_mask=attn_mask, key_padding_mask=mask)
        return self.norm(x).masked_fill(~mask[..., None], 0.0)
