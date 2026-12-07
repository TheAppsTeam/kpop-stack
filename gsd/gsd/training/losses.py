"""Loss utilities shared by the model and the trainers.

The seven GSD losses map onto code as follows (formulas in docs/05_TRAINING.md):

1. Semantic       — CTC of a frozen latent recogniser on the model's one-step estimates
                    (``LatentRecognizer.ctc_loss``) + guided attention for alignment early in training.
2. Acoustic       — flow matching on codec latents (``FlowHead.loss``); the codec itself is trained with
                    multi-resolution STFT + mel + adversarial losses (``codec/vae.py``).
3. Speaker        — cosine distance between frozen speaker embeddings of estimate vs. reference.
4. Prosody        — F0 NLL + voicing BCE + energy L1 (``prosody_loss``), word prominence, breath/pause.
5. Temporal       — dynamic-state probes and smoothness, stop/EOS.
6. Distribution   — KL of hierarchical posteriors to learned priors + MMD calibration of the prior
                    against the spread of real renditions of the same text (``grouped_mmd``).
7. Dialogue       — voice-activity projection (``vap_loss``) on two-channel dialogue data.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F


def masked_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Mean of ``values`` over positions where ``mask`` is true (broadcast over trailing dims)."""
    m = mask.to(values.dtype)
    while m.dim() < values.dim():
        m = m[..., None]
    m = m.expand_as(values)
    return (values * m).sum() / m.sum().clamp_min(1.0)


def rbf_mmd(x: torch.Tensor, y: torch.Tensor, scales: tuple[float, ...] = (0.5, 1.0, 2.0, 4.0)) -> torch.Tensor:
    """Biased MMD^2 between samples x (n, d) and y (m, d) with a sum of RBF kernels.

    Bandwidths are relative to sqrt(d) so the same scales work for any latent size.
    """
    d = x.shape[-1]
    xy = torch.cat([x, y], dim=0).float()
    dist = torch.cdist(xy, xy).pow(2)
    k = sum(torch.exp(-dist / (2.0 * (s * s) * d)) for s in scales)
    n = x.shape[0]
    kxx, kyy, kxy = k[:n, :n], k[n:, n:], k[:n, n:]
    return kxx.mean() + kyy.mean() - 2.0 * kxy.mean()


def grouped_mmd(z_real: torch.Tensor, z_model: torch.Tensor, groups: torch.Tensor, min_size: int = 2) -> torch.Tensor:
    """Average MMD between real and model samples inside each group of renditions of the same text.

    groups: (B,) group ids (-1 = no group). Groups with fewer than ``min_size`` members are skipped.
    """
    losses = []
    for gid in torch.unique(groups):
        if gid.item() < 0:
            continue
        idx = (groups == gid).nonzero(as_tuple=True)[0]
        if idx.numel() < min_size:
            continue
        losses.append(rbf_mmd(z_real[idx], z_model[idx]))
    if not losses:
        return z_model.sum() * 0.0
    return torch.stack(losses).mean()


def guided_attention_loss(
    weights: torch.Tensor,
    frame_mask: torch.Tensor,
    token_mask: torch.Tensor,
    sigma: float = 0.2,
) -> torch.Tensor:
    """Penalise attention far from the diagonal (Tachibana et al. 2018).

    weights: (B, T, L) attention of frames to text tokens; masks: (B, T), (B, L).
    """
    B, T, L = weights.shape
    n_frames = frame_mask.sum(1).clamp_min(1).float()
    n_tokens = token_mask.sum(1).clamp_min(1).float()
    t = torch.arange(T, device=weights.device).float()[None, :, None] / n_frames[:, None, None]
    l = torch.arange(L, device=weights.device).float()[None, None, :] / n_tokens[:, None, None]
    penalty = 1.0 - torch.exp(-((l - t) ** 2) / (2 * sigma * sigma))
    m = (frame_mask[:, :, None] & token_mask[:, None, :]).float()
    return (weights.float() * penalty * m).sum() / frame_mask.sum().clamp_min(1)


def cosine_distance(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return (1.0 - F.cosine_similarity(a.float(), b.float(), dim=-1)).mean()


def stop_targets(mask: torch.Tensor, is_end: Optional[torch.Tensor] = None) -> torch.Tensor:
    """1 on the last valid frame of each item that really ends there, 0 elsewhere."""
    B, T = mask.shape
    lengths = mask.sum(1)
    tgt = torch.zeros(B, T, device=mask.device)
    rows = torch.arange(B, device=mask.device)
    last = (lengths - 1).clamp_min(0)
    ends = lengths > 0
    if is_end is not None:
        ends = ends & is_end.bool()
    tgt[rows[ends], last[ends]] = 1.0
    return tgt


def kl_weight(step: int, base: float, warmup_steps: int) -> float:
    if warmup_steps <= 0:
        return base
    return base * min(1.0, step / warmup_steps)
