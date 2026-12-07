"""Codec backends: a common interface over the latent spaces GSD can model.

- ``PocketTTSBackend`` (recommended): the Mimi-VAE of Kyutai's Pocket TTS — 24 kHz audio, 12.5 Hz,
  32-dim continuous latents. Verified against the pocket-tts source:
  ``mimi.encode_to_latent([B, C, T]) -> [B, T, 32]`` and
  ``mimi.decode_from_latent([B, T, 32], state)`` with ``init_states`` / ``increment_steps``.
  Using this space means GSD and a Russian Pocket TTS (track A of the roadmap) share data, latents
  and decoder, and can be compared 1:1.
- ``GSDCodecBackend``: the own streaming VAE from ``gsd.codec.vae``.

All backends take/return *raw* (un-normalised) latents; normalisation is done by
``gsd.core.LatentNormalizer`` with dataset statistics.
"""

from __future__ import annotations

from typing import Any, Optional, Union

import numpy as np
import torch

from gsd.codec.vae import LatentCodec
from gsd.config import CodecConfig


def _to_batch(wav: Union[np.ndarray, torch.Tensor], device) -> torch.Tensor:
    x = torch.as_tensor(np.asarray(wav, dtype=np.float32) if isinstance(wav, np.ndarray) else wav)
    x = x.float().to(device)
    return x[None] if x.dim() == 1 else x


class CodecBackend:
    sample_rate: int
    frame_rate: float
    latent_dim: int

    @property
    def hop(self) -> int:
        return int(round(self.sample_rate / self.frame_rate))

    def encode(self, wav) -> torch.Tensor:  # (B, N) -> (B, T, D)
        raise NotImplementedError

    def decode(self, latents: torch.Tensor) -> torch.Tensor:  # (B, T, D) -> (B, N)
        raise NotImplementedError

    def new_stream(self, batch: int = 1, max_frames: int = 4096) -> Any:
        raise NotImplementedError

    def decode_step(self, latents: torch.Tensor, state: Any):  # (B, t, D) -> (B, t * hop), state
        raise NotImplementedError


class GSDCodecBackend(CodecBackend):
    def __init__(self, codec: LatentCodec):
        self.codec = codec.eval()
        self.sample_rate = codec.sample_rate
        self.frame_rate = codec.frame_rate
        self.latent_dim = codec.latent_dim

    @classmethod
    def from_checkpoint(cls, path: str, device: str = "cpu") -> "GSDCodecBackend":
        ckpt = torch.load(path, map_location=device, weights_only=False)
        cfg = CodecConfig(**{k: tuple(v) if isinstance(v, list) else v for k, v in ckpt["codec_config"].items()})
        codec = LatentCodec(cfg)
        codec.load_state_dict(ckpt["model"])
        return cls(codec.to(device))

    @property
    def device(self):
        return next(self.codec.parameters()).device

    @torch.no_grad()
    def encode(self, wav) -> torch.Tensor:
        return self.codec.encode(_to_batch(wav, self.device))[0]

    @torch.no_grad()
    def decode(self, latents: torch.Tensor) -> torch.Tensor:
        return self.codec.decode(latents.to(self.device))

    def new_stream(self, batch: int = 1, max_frames: int = 4096):
        return self.codec.init_decoder_state(batch)

    @torch.no_grad()
    def decode_step(self, latents: torch.Tensor, state):
        return self.codec.decode_stream(latents.to(self.device), state)


class PocketTTSBackend(CodecBackend):
    """Mimi-VAE latents of Pocket TTS (pip install pocket-tts; weights download from Hugging Face)."""

    def __init__(self, language: Optional[str] = None, config: Optional[str] = None, device: str = "cpu"):
        from pocket_tts import TTSModel  # optional dependency
        from pocket_tts.modules.stateful_module import increment_steps, init_states

        self._init_states = init_states
        self._increment_steps = increment_steps
        self.tts = TTSModel.load_model(language=language, config=config)
        self.tts.to(device)
        self.mimi = self.tts.mimi
        self.sample_rate = int(self.mimi.sample_rate)
        self.frame_rate = float(self.mimi.frame_rate)
        self.latent_dim = int(self.tts.flow_lm.emb_mean.numel())
        self.steps_per_latent = int(self.mimi.encoder_frame_rate / self.mimi.frame_rate)
        self.device = torch.device(device)

    def pocket_stats(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Pocket TTS's own latent normalisation (can initialise gsd.core.LatentNormalizer)."""
        return self.tts.flow_lm.emb_mean.detach().cpu().float(), self.tts.flow_lm.emb_std.detach().cpu().float()

    @torch.no_grad()
    def encode(self, wav) -> torch.Tensor:
        x = _to_batch(wav, self.device)[:, None]  # (B, 1, N)
        return self.mimi.encode_to_latent(x).float()

    @torch.no_grad()
    def decode(self, latents: torch.Tensor) -> torch.Tensor:
        B, T, _ = latents.shape
        state = self._init_states(self.mimi, batch_size=B, sequence_length=max(T, 1) * self.steps_per_latent)
        audio = self.mimi.decode_from_latent(latents.to(self.device).float(), state)
        return audio[:, 0]

    def new_stream(self, batch: int = 1, max_frames: int = 4096):
        return self._init_states(self.mimi, batch_size=batch, sequence_length=max_frames * self.steps_per_latent)

    @torch.no_grad()
    def decode_step(self, latents: torch.Tensor, state):
        audio = self.mimi.decode_from_latent(latents.to(self.device).float(), state)
        self._increment_steps(self.mimi, state, increment=self.steps_per_latent * latents.shape[1])
        return audio[:, 0], state


def build_backend(spec: str, device: str = "cpu") -> CodecBackend:
    """``pocket:<language or config.yaml>`` | ``gsd:<codec checkpoint>``."""
    kind, _, arg = spec.partition(":")
    if kind == "pocket":
        if arg.endswith((".yaml", ".yml")) or arg.startswith("hf://"):
            return PocketTTSBackend(config=arg, device=device)
        return PocketTTSBackend(language=arg or None, device=device)
    if kind == "gsd":
        return GSDCodecBackend.from_checkpoint(arg, device=device)
    raise ValueError(f"Unknown codec backend '{spec}' (use pocket:<lang> or gsd:<ckpt>)")
