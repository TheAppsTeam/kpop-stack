"""Causal Transformer backbone.

Features:
- RoPE positions (relative, no length limit), RMSNorm, SwiGLU feed-forward;
- AdaLN conditioning on a global vector (Voice DNA + conversation/utterance latents), zero-initialised
  so the conditioning can be retro-fitted onto a pretrained backbone without changing its behaviour;
- optional cross-attention to a memory (text, semantic context, speech memory), with attention
  weights available for alignment monitoring;
- KV cache for frame-by-frame streaming generation (cross-attention K/V are cached too).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x32 = x.float()
        y = x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + self.eps)
        return (y * self.weight.float()).to(x.dtype)


class AdaptiveRMSNorm(nn.Module):
    """RMSNorm whose scale/shift are modulated by a global conditioning vector (AdaLN)."""

    def __init__(self, dim: int, cond_dim: int):
        super().__init__()
        self.norm = RMSNorm(dim)
        self.mod = nn.Linear(cond_dim, 2 * dim) if cond_dim > 0 else None
        if self.mod is not None:
            nn.init.zeros_(self.mod.weight)
            nn.init.zeros_(self.mod.bias)

    def forward(self, x: torch.Tensor, cond: Optional[torch.Tensor] = None) -> torch.Tensor:
        h = self.norm(x)
        if self.mod is None or cond is None:
            return h
        scale, shift = self.mod(cond).unsqueeze(1).chunk(2, dim=-1)
        return h * (1 + scale) + shift


def rope_angles(positions: torch.Tensor, head_dim: int, base: float = 10000.0):
    inv_freq = 1.0 / (
        base ** (torch.arange(0, head_dim, 2, device=positions.device, dtype=torch.float32) / head_dim)
    )
    angles = positions.float()[:, None] * inv_freq[None, :]
    return angles.cos(), angles.sin()


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """x: (B, H, T, hd). Half-split (GPT-NeoX style) rotation."""
    x1, x2 = x.float().chunk(2, dim=-1)
    cos, sin = cos[None, None], sin[None, None]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1).to(x.dtype)


class SwiGLU(nn.Module):
    def __init__(self, dim: int, mult: float = 4.0, dropout: float = 0.0):
        super().__init__()
        hidden = int(2 * dim * mult / 3)
        hidden = 64 * ((hidden + 63) // 64)
        self.w12 = nn.Linear(dim, 2 * hidden, bias=False)
        self.w3 = nn.Linear(hidden, dim, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = self.w12(x).chunk(2, dim=-1)
        return self.w3(self.drop(F.silu(a) * b))


class SelfAttention(nn.Module):
    def __init__(self, dim: int, n_heads: int, dropout: float = 0.0, rope_base: float = 10000.0):
        super().__init__()
        if dim % n_heads != 0:
            raise ValueError(f"dim={dim} not divisible by n_heads={n_heads}")
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        if self.head_dim % 2 != 0:
            raise ValueError("head_dim must be even for RoPE")
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.out = nn.Linear(dim, dim, bias=False)
        self.dropout = dropout
        self.rope_base = rope_base

    def forward(
        self,
        x: torch.Tensor,
        positions: torch.Tensor,
        cache: Optional[dict] = None,
        attn_mask: Optional[torch.Tensor] = None,
        causal: bool = True,
    ) -> torch.Tensor:
        B, T, _ = x.shape
        q, k, v = self.qkv(x).view(B, T, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        cos, sin = rope_angles(positions, self.head_dim, self.rope_base)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        if cache is not None:
            if "k" in cache:
                k = torch.cat([cache["k"], k], dim=2)
                v = torch.cat([cache["v"], v], dim=2)
            cache["k"], cache["v"] = k, v
        Tk = k.shape[2]
        p = self.dropout if self.training else 0.0
        if attn_mask is None and causal:
            if Tk == T:
                y = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=p)
            else:  # incremental decoding: queries are the last T positions
                q_pos = torch.arange(Tk - T, Tk, device=x.device)
                k_pos = torch.arange(Tk, device=x.device)
                mask = k_pos[None, :] <= q_pos[:, None]
                y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=p)
        else:
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=p)
        return self.out(y.transpose(1, 2).reshape(B, T, -1))


class CrossAttention(nn.Module):
    """Attention from the frame sequence to a memory. Explicit softmax so weights can be returned."""

    def __init__(self, dim: int, n_heads: int, dropout: float = 0.0):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.q = nn.Linear(dim, dim, bias=False)
        self.kv = nn.Linear(dim, 2 * dim, bias=False)
        self.out = nn.Linear(dim, dim, bias=False)
        self.drop = nn.Dropout(dropout)

    def project_memory(self, memory: torch.Tensor):
        B, M, _ = memory.shape
        k, v = self.kv(memory).view(B, M, 2, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        return k, v

    def forward(
        self,
        x: torch.Tensor,
        memory: Optional[torch.Tensor] = None,
        memory_mask: Optional[torch.Tensor] = None,
        kv: Optional[tuple] = None,
        need_weights: bool = False,
    ):
        if kv is None:
            kv = self.project_memory(memory)
        k, v = kv
        B, T, _ = x.shape
        q = self.q(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        scores = (q.float() @ k.float().transpose(-1, -2)) / math.sqrt(self.head_dim)
        if memory_mask is not None:
            scores = scores.masked_fill(~memory_mask[:, None, None, :], float("-inf"))
        attn = torch.nan_to_num(torch.softmax(scores, dim=-1), nan=0.0)  # empty memory -> zeros
        y = (self.drop(attn).to(v.dtype) @ v).transpose(1, 2).reshape(B, T, -1)
        return self.out(y), (attn.mean(1) if need_weights else None), kv


class EncoderBlock(nn.Module):
    """Pre-norm bidirectional block (text encoder, word prior, memory)."""

    def __init__(self, dim: int, n_heads: int, ffn_mult: float = 4.0, dropout: float = 0.0):
        super().__init__()
        self.norm1 = RMSNorm(dim)
        self.attn = SelfAttention(dim, n_heads, dropout)
        self.norm2 = RMSNorm(dim)
        self.ffn = SwiGLU(dim, ffn_mult, dropout)
        self.drop = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
        key_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        mask = attn_mask
        if key_padding_mask is not None:
            # rows without any valid key would produce NaNs: let them attend everywhere (ignored later)
            kpm = key_padding_mask | ~key_padding_mask.any(-1, keepdim=True)
            kpm = kpm[:, None, None, :]
            mask = kpm if mask is None else (mask & kpm)
        pos = torch.arange(x.shape[1], device=x.device)
        x = x + self.drop(self.attn(self.norm1(x), pos, attn_mask=mask, causal=False))
        return x + self.drop(self.ffn(self.norm2(x)))


class DecoderBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        n_heads: int,
        cond_dim: int,
        ffn_mult: float = 4.0,
        dropout: float = 0.0,
        cross: bool = True,
    ):
        super().__init__()
        self.has_cross = cross
        self.norm1 = AdaptiveRMSNorm(dim, cond_dim)
        self.attn = SelfAttention(dim, n_heads, dropout)
        if cross:
            self.norm_x = AdaptiveRMSNorm(dim, cond_dim)
            self.xattn = CrossAttention(dim, n_heads, dropout)
        self.norm2 = AdaptiveRMSNorm(dim, cond_dim)
        self.ffn = SwiGLU(dim, ffn_mult, dropout)
        self.drop = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        cond: Optional[torch.Tensor],
        positions: torch.Tensor,
        memory: Optional[torch.Tensor] = None,
        memory_mask: Optional[torch.Tensor] = None,
        cache: Optional[dict] = None,
        mem_kv: Optional[tuple] = None,
        need_weights: bool = False,
    ):
        x = x + self.drop(self.attn(self.norm1(x, cond), positions, cache=cache))
        weights, kv = None, mem_kv
        has_memory = mem_kv is not None or (memory is not None and memory.shape[1] > 0)
        if self.has_cross and has_memory:
            h, weights, kv = self.xattn(self.norm_x(x, cond), memory, memory_mask, kv=mem_kv, need_weights=need_weights)
            x = x + self.drop(h)
        x = x + self.drop(self.ffn(self.norm2(x, cond)))
        return x, weights, kv


@dataclass
class TransformerCache:
    """Streaming state: self-attention K/V per layer, cached cross-attention K/V, current length."""

    layers: list = field(default_factory=list)
    mem_kv: list = field(default_factory=list)
    length: int = 0

    @classmethod
    def empty(cls, n_layers: int) -> "TransformerCache":
        return cls([{} for _ in range(n_layers)], [None] * n_layers, 0)

    def reset_memory(self) -> None:
        """Call when the memory (text / context) changes, e.g. new words arrive in live mode."""
        self.mem_kv = [None] * len(self.mem_kv)

    def crop(self, max_len: int) -> None:
        """Sliding window: keep only the last ``max_len`` positions (RoPE stays consistent)."""
        for layer in self.layers:
            if "k" in layer and layer["k"].shape[2] > max_len:
                layer["k"] = layer["k"][:, :, -max_len:]
                layer["v"] = layer["v"][:, :, -max_len:]


class CausalTransformer(nn.Module):
    def __init__(
        self,
        dim: int,
        n_layers: int,
        n_heads: int,
        cond_dim: int = 0,
        ffn_mult: float = 4.0,
        dropout: float = 0.0,
        cross_every: int = 1,
        gradient_checkpointing: bool = False,
    ):
        super().__init__()
        self.blocks = nn.ModuleList(
            [
                DecoderBlock(
                    dim,
                    n_heads,
                    cond_dim,
                    ffn_mult,
                    dropout,
                    cross=(cross_every > 0 and (i % cross_every == cross_every - 1)),
                )
                for i in range(n_layers)
            ]
        )
        self.norm_out = RMSNorm(dim)
        self.gradient_checkpointing = gradient_checkpointing

    @property
    def n_layers(self) -> int:
        return len(self.blocks)

    def new_cache(self) -> TransformerCache:
        return TransformerCache.empty(self.n_layers)

    def forward(
        self,
        x: torch.Tensor,
        cond: Optional[torch.Tensor] = None,
        memory: Optional[torch.Tensor] = None,
        memory_mask: Optional[torch.Tensor] = None,
        cache: Optional[TransformerCache] = None,
        need_weights: bool = False,
    ):
        T = x.shape[1]
        start = cache.length if cache is not None else 0
        positions = torch.arange(start, start + T, device=x.device)
        weights = None
        for i, block in enumerate(self.blocks):
            layer_cache = cache.layers[i] if cache is not None else None
            mem_kv = cache.mem_kv[i] if cache is not None else None
            want = need_weights and block.has_cross
            if self.gradient_checkpointing and self.training and cache is None:
                x, w, kv = checkpoint(
                    block, x, cond, positions, memory, memory_mask, None, None, want, use_reentrant=False
                )
            else:
                x, w, kv = block(x, cond, positions, memory, memory_mask, layer_cache, mem_kv, want)
            if cache is not None and block.has_cross:
                cache.mem_kv[i] = kv
            if w is not None:
                weights = w
        if cache is not None:
            cache.length += T
        return self.norm_out(x), weights
