"""Continuous audio representation helpers.

GSD never generates raw samples directly: it works in the continuous latent space of a streaming
audio codec (24 kHz audio -> 12.5 Hz frames of ``latent_dim`` values). Latents are normalised per
dimension with dataset statistics before modelling (Pocket TTS keeps the same statistics as
``flow_lm.emb_mean`` / ``emb_std``).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, Union

import torch
import torch.nn as nn


class LatentNormalizer(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("std", torch.ones(dim))

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.mean.to(x)) / self.std.to(x)

    def denormalize(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.std.to(x) + self.mean.to(x)

    @torch.no_grad()
    def set_stats(self, mean: torch.Tensor, std: torch.Tensor) -> None:
        self.mean.copy_(mean.float())
        self.std.copy_(std.float().clamp_min(1e-5))

    def save(self, path: Union[str, Path]) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump({"mean": self.mean.tolist(), "std": self.std.tolist()}, f)

    @classmethod
    def load(cls, path: Union[str, Path]) -> "LatentNormalizer":
        with open(path) as f:
            stats = json.load(f)
        norm = cls(len(stats["mean"]))
        norm.set_stats(torch.tensor(stats["mean"]), torch.tensor(stats["std"]))
        return norm

    @staticmethod
    def compute(latents: Iterable[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        """Streaming mean/std over many (T, D) tensors (float64 accumulators)."""
        n, s, ss = 0, None, None
        for x in latents:
            x = x.double().reshape(-1, x.shape[-1])
            if s is None:
                s = torch.zeros(x.shape[-1], dtype=torch.float64)
                ss = torch.zeros_like(s)
            n += x.shape[0]
            s += x.sum(0)
            ss += (x * x).sum(0)
        if n == 0:
            raise ValueError("No latents to compute statistics from")
        mean = s / n
        std = (ss / n - mean**2).clamp_min(1e-10).sqrt()
        return mean.float(), std.float()


def shift_right(x: torch.Tensor, bos: torch.Tensor | None = None) -> torch.Tensor:
    """(B, T, D) -> (B, T, D) with out[:, 0] = bos and out[:, t] = x[:, t - 1]."""
    first = torch.zeros_like(x[:, :1]) if bos is None else bos.to(x).expand(x.shape[0], 1, x.shape[-1])
    return torch.cat([first, x[:, :-1]], dim=1)


def frames_for_samples(n_samples: int, sample_rate: int, frame_rate: float) -> int:
    return int(n_samples * frame_rate / sample_rate)


def orient_latents(latents: torch.Tensor, latent_dim: int) -> torch.Tensor:
    """Return (T, D) whatever the stored orientation ((T, D), (D, T), (1, T, D), (1, D, T))."""
    x = latents
    while x.dim() > 2 and x.shape[0] == 1:
        x = x[0]
    if x.dim() != 2:
        raise ValueError(f"Expected 2-D latents, got shape {tuple(latents.shape)}")
    if x.shape[-1] == latent_dim:
        return x
    if x.shape[0] == latent_dim:
        return x.transpose(0, 1)
    raise ValueError(f"Latents of shape {tuple(x.shape)} do not match latent_dim={latent_dim}")


class LatentStats:
    """Streaming per-dimension latent statistics that can be merged across data-preparation shards.

    Saved as JSON with ``mean``/``std`` (what the model needs) plus ``sum``/``sumsq``/``count``
    (what merging needs)."""

    def __init__(self) -> None:
        self.count = 0
        self.sum: torch.Tensor | None = None
        self.sumsq: torch.Tensor | None = None

    def update(self, x: torch.Tensor) -> None:
        x = x.detach().double().reshape(-1, x.shape[-1]).cpu()
        if self.sum is None:
            self.sum = torch.zeros(x.shape[-1], dtype=torch.float64)
            self.sumsq = torch.zeros_like(self.sum)
        self.count += x.shape[0]
        self.sum += x.sum(0)
        self.sumsq += (x * x).sum(0)

    def merge(self, other: "LatentStats") -> "LatentStats":
        if other.sum is None:
            return self
        if self.sum is None:
            self.sum, self.sumsq = other.sum.clone(), other.sumsq.clone()
        else:
            self.sum += other.sum
            self.sumsq += other.sumsq
        self.count += other.count
        return self

    def mean_std(self) -> tuple[torch.Tensor, torch.Tensor]:
        if not self.count:
            raise ValueError("No latents accumulated")
        mean = self.sum / self.count
        std = (self.sumsq / self.count - mean**2).clamp_min(1e-10).sqrt()
        return mean.float(), std.float()

    def to_dict(self, **meta) -> dict:
        mean, std = self.mean_std()
        return {"mean": mean.tolist(), "std": std.tolist(), "count": self.count,
                "sum": self.sum.tolist(), "sumsq": self.sumsq.tolist(), **meta}

    @classmethod
    def from_dict(cls, d: dict) -> "LatentStats":
        st = cls()
        if "sum" in d:
            st.count = int(d["count"])
            st.sum = torch.tensor(d["sum"], dtype=torch.float64)
            st.sumsq = torch.tensor(d["sumsq"], dtype=torch.float64)
        else:  # mean/std only: treat as one pseudo-sample set of size count (default 1)
            n = int(d.get("count", 1))
            mean = torch.tensor(d["mean"], dtype=torch.float64)
            std = torch.tensor(d["std"], dtype=torch.float64)
            st.count, st.sum, st.sumsq = n, mean * n, (std**2 + mean**2) * n
        return st

    def save(self, path: Union[str, Path], **meta) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(self.to_dict(**meta), f)


def load_latent_stats(spec: Union[str, Path]) -> tuple[torch.Tensor, torch.Tensor]:
    """``spec``: a stats JSON or a glob of shard JSONs (merged). Returns (mean, std)."""
    import glob

    files = sorted(glob.glob(str(spec))) or [str(spec)]
    total = LatentStats()
    for fn in files:
        with open(fn) as f:
            total.merge(LatentStats.from_dict(json.load(f)))
    return total.mean_std()
