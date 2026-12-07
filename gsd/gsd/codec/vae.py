"""Continuous-latent VAE codec (own codec option) with reconstruction and adversarial losses.

The default GSD pipeline reuses the Mimi-VAE latent space of Pocket TTS (32 dims, 12.5 Hz, 24 kHz) —
see ``backends.PocketTTSBackend``. This module exists for when you want your own codec: e.g. trained
on Russian/expressive data, with a different frame rate, or for articulatory research. Same
interface, fully streaming.

Losses: multi-resolution STFT + log-mel L1 + KL to N(0, I) + hinge GAN with a multi-scale STFT
discriminator and feature matching (EnCodec / DAC recipe, simplified).
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.parametrizations import weight_norm

from gsd.codec.audio_decoder import CodecDecoder
from gsd.codec.audio_encoder import CodecEncoder
from gsd.config import CodecConfig
from gsd.core.stochastic_state import kl_normal, reparameterize


class LatentCodec(nn.Module):
    def __init__(self, cfg: CodecConfig):
        super().__init__()
        self.cfg = cfg
        self.encoder = CodecEncoder(cfg)
        self.decoder = CodecDecoder(cfg)

    @property
    def hop(self) -> int:
        return self.cfg.hop

    @property
    def sample_rate(self) -> int:
        return self.cfg.sample_rate

    @property
    def frame_rate(self) -> float:
        return self.cfg.frame_rate

    @property
    def latent_dim(self) -> int:
        return self.cfg.latent_dim

    def _prepare(self, wav: torch.Tensor) -> torch.Tensor:
        if wav.dim() == 1:
            wav = wav[None]
        if wav.dim() == 2:
            wav = wav[:, None]
        pad = (-wav.shape[-1]) % self.hop
        return F.pad(wav, (0, pad))

    def encode(self, wav: torch.Tensor, sample: bool = False):
        """(B, N) waveform -> latents, mu, logvar, all (B, T, D) (latents = mu unless sample=True)."""
        params = self.encoder(self._prepare(wav))
        mu, logvar = params.chunk(2, dim=1)
        logvar = logvar.clamp(-10.0, 5.0)
        z = reparameterize(mu, logvar) if sample else mu
        return z.transpose(1, 2), mu.transpose(1, 2), logvar.transpose(1, 2)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """(B, T, D) -> (B, T * hop)."""
        return self.decoder(z.transpose(1, 2))[:, 0]

    def forward(self, wav: torch.Tensor):
        z, mu, logvar = self.encode(wav, sample=self.training)
        return self.decode(z), mu, logvar

    # -- streaming ------------------------------------------------------------------------------
    def init_decoder_state(self, batch: int = 1):
        p = next(self.parameters())
        return self.decoder.init_state(batch, p.device, p.dtype)

    @torch.no_grad()
    def decode_stream(self, z: torch.Tensor, state):
        """z: (B, t, D) new frames -> audio (B, t * hop), new state."""
        y, state = self.decoder.stream(z.transpose(1, 2), state)
        return y[:, 0], state

    def init_encoder_state(self, batch: int = 1):
        p = next(self.parameters())
        return self.encoder.init_state(batch, p.device, p.dtype)

    @torch.no_grad()
    def encode_stream(self, wav: torch.Tensor, state):
        """wav: (B, n * hop) new samples -> posterior means (B, n, D), new state."""
        params, state = self.encoder.stream(wav[:, None], state)
        return params.chunk(2, dim=1)[0].transpose(1, 2), state


# ----------------------------------------------------------------------------------------------
# Spectral losses
# ----------------------------------------------------------------------------------------------


def _stft_mag(x: torch.Tensor, n_fft: int, hop: int) -> torch.Tensor:
    if x.shape[-1] <= n_fft // 2:  # reflect padding needs a signal longer than half the window
        x = F.pad(x, (0, n_fft // 2 + 1 - x.shape[-1]))
    window = torch.hann_window(n_fft, device=x.device, dtype=x.dtype)
    spec = torch.stft(x, n_fft, hop, n_fft, window=window, return_complex=True)
    return spec.abs().clamp_min(1e-7)


def multi_resolution_stft_loss(x: torch.Tensor, y: torch.Tensor, resolutions=((512, 128), (1024, 256), (2048, 512))):
    loss = x.new_zeros(())
    for n_fft, hop in resolutions:
        mx, my = _stft_mag(x, n_fft, hop), _stft_mag(y, n_fft, hop)
        sc = torch.linalg.norm(my - mx) / torch.linalg.norm(my).clamp_min(1e-7)
        loss = loss + sc + F.l1_loss(torch.log(mx), torch.log(my))
    return loss / len(resolutions)


def mel_filterbank(sample_rate: int, n_fft: int, n_mels: int, fmin: float = 0.0, fmax: Optional[float] = None) -> torch.Tensor:
    """HTK-style triangular mel filterbank (n_mels, n_fft // 2 + 1)."""
    fmax = fmax or sample_rate / 2

    def hz_to_mel(f):
        return 2595.0 * math.log10(1.0 + f / 700.0)

    mels = torch.linspace(hz_to_mel(fmin), hz_to_mel(fmax), n_mels + 2)
    hz = 700.0 * (10 ** (mels / 2595.0) - 1.0)
    freqs = torch.linspace(0, sample_rate / 2, n_fft // 2 + 1)
    fb = torch.zeros(n_mels, n_fft // 2 + 1)
    for i in range(n_mels):
        lo, mid, hi = hz[i], hz[i + 1], hz[i + 2]
        up = (freqs - lo) / (mid - lo).clamp_min(1e-5)
        down = (hi - freqs) / (hi - mid).clamp_min(1e-5)
        fb[i] = torch.clamp(torch.minimum(up, down), min=0.0)
    return fb


class LogMel(nn.Module):
    def __init__(self, sample_rate: int = 24000, n_fft: int = 1024, hop: int = 256, n_mels: int = 80):
        super().__init__()
        self.n_fft, self.hop = n_fft, hop
        self.register_buffer("fb", mel_filterbank(sample_rate, n_fft, n_mels), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mag = _stft_mag(x, self.n_fft, self.hop)
        return torch.log(self.fb.to(mag) @ mag + 1e-5)


# ----------------------------------------------------------------------------------------------
# Multi-scale STFT discriminator
# ----------------------------------------------------------------------------------------------


class STFTDiscriminator(nn.Module):
    def __init__(self, n_fft: int, hop: int, channels: int = 32):
        super().__init__()
        self.n_fft, self.hop = n_fft, hop
        c = channels
        self.convs = nn.ModuleList(
            [
                weight_norm(nn.Conv2d(2, c, (3, 9), padding=(1, 4))),
                weight_norm(nn.Conv2d(c, c, (3, 9), stride=(1, 2), padding=(1, 4))),
                weight_norm(nn.Conv2d(c, c, (3, 9), stride=(1, 2), padding=(1, 4))),
                weight_norm(nn.Conv2d(c, c, (3, 9), stride=(1, 2), padding=(1, 4))),
                weight_norm(nn.Conv2d(c, c, (3, 3), padding=(1, 1))),
            ]
        )
        self.out = weight_norm(nn.Conv2d(c, 1, (3, 3), padding=(1, 1)))

    def forward(self, x: torch.Tensor):
        window = torch.hann_window(self.n_fft, device=x.device, dtype=x.dtype)
        spec = torch.stft(x, self.n_fft, self.hop, self.n_fft, window=window, return_complex=True)
        h = torch.stack([spec.real, spec.imag], dim=1).transpose(2, 3)  # (B, 2, frames, freq)
        feats = []
        for conv in self.convs:
            h = F.leaky_relu(conv(h), 0.2)
            feats.append(h)
        return self.out(h), feats


class MultiScaleSTFTDiscriminator(nn.Module):
    def __init__(self, scales=((2048, 512), (1024, 256), (512, 128))):
        super().__init__()
        self.discs = nn.ModuleList([STFTDiscriminator(n, h) for n, h in scales])

    def forward(self, x: torch.Tensor):
        logits, feats = [], []
        for d in self.discs:
            lo, fe = d(x)
            logits.append(lo)
            feats.append(fe)
        return logits, feats


def discriminator_loss(real_logits, fake_logits) -> torch.Tensor:
    return sum(F.relu(1 - r).mean() + F.relu(1 + f).mean() for r, f in zip(real_logits, fake_logits)) / len(real_logits)


def generator_adv_loss(fake_logits) -> torch.Tensor:
    return sum(F.relu(1 - f).mean() for f in fake_logits) / len(fake_logits)


def feature_matching_loss(real_feats, fake_feats) -> torch.Tensor:
    total, n = 0.0, 0
    for rf, ff in zip(real_feats, fake_feats):
        for r, f in zip(rf, ff):
            total = total + F.l1_loss(f, r.detach()) / (r.detach().abs().mean() + 1e-5)
            n += 1
    return total / max(n, 1)


def codec_generator_losses(codec: LatentCodec, wav: torch.Tensor, mel: LogMel, disc: Optional[MultiScaleSTFTDiscriminator] = None):
    """Losses for the codec (generator) step. wav: (B, N)."""
    cfg = codec.cfg
    recon, mu, logvar = codec(wav)
    target = F.pad(wav, (0, recon.shape[-1] - wav.shape[-1]))
    logs = {
        "stft": multi_resolution_stft_loss(recon, target),
        "mel": F.l1_loss(mel(recon), mel(target)),
        "kl": kl_normal(mu, logvar).mean(),
    }
    total = cfg.stft_weight * logs["stft"] + cfg.mel_weight * logs["mel"] + cfg.kl_weight * logs["kl"]
    if disc is not None:
        fake_logits, fake_feats = disc(recon)
        with torch.no_grad():
            _, real_feats = disc(target)
        logs["adv"] = generator_adv_loss(fake_logits)
        logs["feat"] = feature_matching_loss(real_feats, fake_feats)
        total = total + cfg.adv_weight * logs["adv"] + cfg.feat_weight * logs["feat"]
    logs["total"] = total
    return total, recon.detach(), target, logs
