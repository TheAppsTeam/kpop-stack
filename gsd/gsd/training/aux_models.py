"""Frozen auxiliary models that work directly on codec latents.

They give the Semantic and Speaker losses without decoding to audio inside the training loop:
the TTS model's one-step estimate of each frame is fed to them and their judgement is
back-propagated. Both are small and trained once per latent space (``scripts/train.py --task
latent_asr`` / ``--task latent_spk``), then frozen.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from gsd.core.stochastic_state import AttentivePooling
from gsd.core.transformer import EncoderBlock, RMSNorm


class _MaskedConvBlock(nn.Module):
    def __init__(self, dim: int, kernel: int = 3, dilation: int = 1):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.conv = nn.Conv1d(dim, 2 * dim, kernel, padding=dilation * (kernel - 1) // 2, dilation=dilation)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor]) -> torch.Tensor:
        h = self.norm(x)
        if mask is not None:
            h = h.masked_fill(~mask[..., None], 0.0)
        return x + F.glu(self.conv(h.transpose(1, 2)), dim=1).transpose(1, 2)


class LatentSpeakerEncoder(nn.Module):
    """ECAPA-flavoured speaker embedding from latents, trained with additive-angular-margin softmax."""

    def __init__(self, latent_dim: int = 32, dim: int = 256, emb_dim: int = 192, n_speakers: int = 0):
        super().__init__()
        self.inp = nn.Linear(latent_dim, dim)
        self.blocks = nn.ModuleList([_MaskedConvBlock(dim, 3, d) for d in (1, 2, 3, 4, 1)])
        self.pool = AttentivePooling(dim, emb_dim)
        self.classifier = nn.Parameter(torch.randn(n_speakers, emb_dim) * 0.01) if n_speakers > 0 else None

    def forward(self, latents: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        x = self.inp(latents)
        for block in self.blocks:
            x = block(x, mask)
        return F.normalize(self.pool(x, mask), dim=-1)

    def aam_loss(self, emb: torch.Tensor, labels: torch.Tensor, margin: float = 0.2, scale: float = 30.0):
        if self.classifier is None:
            raise RuntimeError("LatentSpeakerEncoder was built without n_speakers")
        cos = emb @ F.normalize(self.classifier, dim=-1).t()
        theta = torch.acos(cos.clamp(-1 + 1e-6, 1 - 1e-6))
        target = torch.cos(theta + margin)
        onehot = F.one_hot(labels, cos.shape[-1]).to(cos.dtype)
        logits = scale * (onehot * target + (1 - onehot) * cos)
        return F.cross_entropy(logits.float(), labels), (cos.argmax(-1) == labels).float().mean()


class LatentRecognizer(nn.Module):
    """Small CTC recogniser on latents. 12.5 Hz is too coarse for characters, so the sequence is
    upsampled x4 (to 50 Hz) before the CTC output. Blank = token id 0 (the tokenizer's <pad>)."""

    def __init__(
        self,
        latent_dim: int,
        vocab_size: int,
        dim: int = 384,
        n_layers: int = 6,
        n_heads: int = 6,
        upsample: int = 4,
        blank: int = 0,
    ):
        super().__init__()
        self.blank = blank
        self.upsample = upsample
        self.inp = nn.Linear(latent_dim, dim)
        self.pre = nn.ModuleList([_MaskedConvBlock(dim, 5, 1), _MaskedConvBlock(dim, 5, 2)])
        self.up = nn.ConvTranspose1d(dim, dim, kernel_size=upsample, stride=upsample)
        self.layers = nn.ModuleList([EncoderBlock(dim, n_heads, ffn_mult=3.0) for _ in range(n_layers)])
        self.norm = RMSNorm(dim)
        self.out = nn.Linear(dim, vocab_size)

    def forward(self, latents: torch.Tensor, mask: torch.Tensor):
        x = self.inp(latents)
        for block in self.pre:
            x = block(x, mask)
        x = self.up(x.transpose(1, 2)).transpose(1, 2)
        m = mask.repeat_interleave(self.upsample, dim=1)
        for layer in self.layers:
            x = layer(x, key_padding_mask=m)
        logp = F.log_softmax(self.out(self.norm(x)).float(), dim=-1)
        return logp, m.sum(1)

    def ctc_loss(self, latents: torch.Tensor, mask: torch.Tensor, tokens: torch.Tensor, token_mask: torch.Tensor):
        logp, out_len = self(latents, mask)
        tgt_len = token_mask.sum(1)
        targets = tokens[token_mask]
        return F.ctc_loss(
            logp.transpose(0, 1), targets, out_len, tgt_len, blank=self.blank, reduction="mean", zero_infinity=True
        )

    @torch.no_grad()
    def greedy_decode(self, latents: torch.Tensor, mask: torch.Tensor) -> list[list[int]]:
        logp, out_len = self(latents, mask)
        best = logp.argmax(-1)
        out = []
        for b in range(best.shape[0]):
            seq, prev = [], None
            for t in best[b, : int(out_len[b])].tolist():
                if t != prev and t != self.blank:
                    seq.append(t)
                prev = t
            out.append(seq)
        return out


def freeze(module: nn.Module) -> nn.Module:
    module.eval()
    for p in module.parameters():
        p.requires_grad_(False)
    return module


AUX_KINDS = {"latent_asr": LatentRecognizer, "latent_spk": LatentSpeakerEncoder}


def build_aux(kind: str, aux_config: dict) -> nn.Module:
    if kind not in AUX_KINDS:
        raise ValueError(f"Unknown auxiliary model kind '{kind}'")
    return AUX_KINDS[kind](**aux_config)


def load_aux_checkpoint(path: str, device: str = "cpu", use_ema: bool = True) -> nn.Module:
    """Frozen auxiliary model from a ``train.py --task latent_asr|latent_spk`` checkpoint.

    Training wraps the network as ``net`` next to a latent normaliser; only ``net`` is returned (the
    TTS model feeds it latents that are already normalised with the same statistics)."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    net = build_aux(ckpt["kind"], ckpt["aux_config"])
    state = ckpt["ema"] if (use_ema and ckpt.get("ema")) else ckpt["model"]
    inner = {k[len("net."):]: v for k, v in state.items() if k.startswith("net.")}
    net.load_state_dict(inner or state)
    return freeze(net.to(device))
