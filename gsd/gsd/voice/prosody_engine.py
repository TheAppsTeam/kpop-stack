"""Contextual Prosody Engine.

Prosody is represented explicitly at 50 Hz (4 sub-frames per 12.5 Hz latent frame):
log-F0 (continuous, interpolated through unvoiced regions), voicing (V/UV) and energy (dB).

- ``yin_f0`` / ``extract_prosody``: dependency-free, vectorised YIN pitch tracker (de Cheveigné &
  Kawahara, 2002) for data preparation — runs on CPU or GPU.
- ``ProsodyHead``: predicts the prosody of the frame being generated from the backbone context
  (auxiliary "Prosody Loss" — forces the backbone to plan intonation explicitly).
- ``acoustic_prominence``: per-word prominence measured from audio (F0 peak, energy, lengthening).
  It supervises word-level latents, so the model learns *from data* which word carries the emphasis
  in which context — no manual intonation labels. ``*word*`` markup can still override it.
- ``upcoming_stats``: measurable targets for the interpretable dimensions of the dynamic state.
"""

from __future__ import annotations

import math
import warnings
from typing import Optional, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

F0_CENTER = math.log(150.0)  # normalised log-F0 = (log f0 - log 150 Hz) / 0.4
F0_SCALE = 0.4
ENERGY_CENTER = -30.0  # normalised energy = (dB - (-30)) / 15
ENERGY_SCALE = 15.0
STATE_TARGETS = ("f0_level", "f0_range", "energy", "activity", "rate")


# ----------------------------------------------------------------------------------------------
# Feature extraction
# ----------------------------------------------------------------------------------------------


def _as_batch(wav: Union[np.ndarray, torch.Tensor]) -> torch.Tensor:
    x = torch.as_tensor(wav, dtype=torch.float32)
    return x[None] if x.dim() == 1 else x


def yin_f0(
    wav: Union[np.ndarray, torch.Tensor],
    sample_rate: int,
    hop_length: int,
    fmin: float = 50.0,
    fmax: float = 800.0,
    threshold: float = 0.15,
    voicing_threshold: float = 0.35,
    silence_db: float = -55.0,
):
    """Vectorised YIN. Returns f0 (B, F) in Hz (0 = unvoiced), voiced (B, F) bool, aperiodicity (B, F).

    Frame k is centred at sample k * hop_length.
    """
    x = _as_batch(wav)
    tau_min = max(2, int(sample_rate / fmax))
    tau_max = int(math.ceil(sample_rate / fmin))
    W = 2 ** int(math.ceil(math.log2(tau_max)))  # integration window (>= longest period)
    L = W + tau_max
    frames = F.pad(x, (L // 2, L // 2)).unfold(-1, L, hop_length)  # (B, F, L)
    n_fft = 2 ** int(math.ceil(math.log2(L + W)))
    a = frames[..., :W]
    corr = torch.fft.irfft(
        torch.conj(torch.fft.rfft(a, n_fft)) * torch.fft.rfft(frames, n_fft), n_fft
    )[..., : tau_max + 1]
    energy_a = (a * a).sum(-1, keepdim=True)
    csum = torch.cumsum(F.pad(frames * frames, (1, 0)), dim=-1)
    taus = torch.arange(tau_max + 1, device=x.device)
    energy_b = csum[..., taus + W] - csum[..., taus]
    d = (energy_a + energy_b - 2 * corr).clamp_min(0.0)
    cum = torch.cumsum(d[..., 1:], dim=-1)
    cmnd = d[..., 1:] * taus[1:].float() / cum.clamp_min(1e-8)
    cmnd = torch.cat([torch.ones_like(cmnd[..., :1]), cmnd], dim=-1)  # cmnd[0] = 1

    c = cmnd[..., tau_min:tau_max]
    below = c < threshold
    has = below.any(-1)
    first = below.float().argmax(-1)
    idx = torch.arange(c.shape[-1], device=x.device)
    half = (first + tau_min) // 2 + 1
    win = (idx >= first[..., None]) & (idx <= (first + half)[..., None])
    local = c.masked_fill(~win, float("inf")).argmin(-1)
    best = torch.where(has, local, c.argmin(-1))
    tau = best + tau_min
    y0 = cmnd.gather(-1, (tau - 1).clamp(min=1)[..., None])[..., 0]
    y1 = cmnd.gather(-1, tau[..., None])[..., 0]
    y2 = cmnd.gather(-1, (tau + 1).clamp(max=tau_max)[..., None])[..., 0]
    denom = y0 - 2 * y1 + y2
    delta = torch.where(denom.abs() > 1e-8, 0.5 * (y0 - y2) / denom, torch.zeros_like(denom)).clamp(-1, 1)
    f0 = sample_rate / (tau.float() + delta)
    level_db = 10 * torch.log10(energy_a[..., 0] / W + 1e-10)
    voiced = (y1 < voicing_threshold) & (level_db > silence_db)
    return torch.where(voiced, f0, torch.zeros_like(f0)), voiced, y1


def frame_energy_db(wav: Union[np.ndarray, torch.Tensor], hop_length: int, win_length: Optional[int] = None):
    x = _as_batch(wav)
    win = win_length or 2 * hop_length
    frames = F.pad(x, (win // 2, win // 2)).unfold(-1, win, hop_length)
    return 10 * torch.log10(frames.pow(2).mean(-1) + 1e-10)


def interpolate_unvoiced(logf0: np.ndarray, voiced: np.ndarray, fill: float = F0_CENTER) -> np.ndarray:
    idx = np.nonzero(voiced)[0]
    if len(idx) == 0:
        return np.full_like(logf0, fill)
    return np.interp(np.arange(len(logf0)), idx, logf0[idx]).astype(np.float32)


def extract_prosody(
    wav: np.ndarray,
    sample_rate: int,
    frame_hz: float = 50.0,
    fmin: float = 50.0,
    fmax: float = 800.0,
    pitch_sr: int = 16000,
) -> dict:
    """Prosody features at ``frame_hz``: f0 (Hz), logf0 (interpolated log Hz), vuv (0/1), energy (dB)."""
    from gsd.audio import resample

    wav = np.asarray(wav, dtype=np.float32)
    pw = resample(wav, sample_rate, pitch_sr) if sample_rate != pitch_sr else wav
    f0, voiced, aper = yin_f0(pw, pitch_sr, int(round(pitch_sr / frame_hz)), fmin, fmax)
    energy = frame_energy_db(wav, int(round(sample_rate / frame_hz)))
    n = min(f0.shape[-1], energy.shape[-1])
    f0 = f0[0, :n].numpy()
    vuv = voiced[0, :n].numpy().astype(np.float32)
    logf0 = np.where(vuv > 0, np.log(np.maximum(f0, 1.0)), 0.0).astype(np.float32)
    return {
        "f0": f0.astype(np.float32),
        "logf0": interpolate_unvoiced(logf0, vuv > 0),
        "vuv": vuv,
        "energy": energy[0, :n].numpy().astype(np.float32),
        "aperiodicity": aper[0, :n].numpy().astype(np.float32),
    }


def normalize_logf0(logf0):
    return (logf0 - F0_CENTER) / F0_SCALE


def normalize_energy(energy_db):
    return (energy_db - ENERGY_CENTER) / ENERGY_SCALE


def to_subframes(x: np.ndarray, subframes: int, n_frames: int) -> np.ndarray:
    """(F,) at 50 Hz -> (n_frames, subframes); pads by repeating the last value."""
    need = n_frames * subframes
    x = np.asarray(x)
    if len(x) < need:
        pad_value = x[-1] if len(x) else 0
        x = np.concatenate([x, np.full(need - len(x), pad_value, dtype=x.dtype)])
    return x[:need].reshape(n_frames, subframes)


# ----------------------------------------------------------------------------------------------
# Word prominence and state targets
# ----------------------------------------------------------------------------------------------


def _zscore(v: np.ndarray) -> np.ndarray:
    ok = np.isfinite(v)
    if ok.sum() < 2:
        return np.where(ok, 0.0, np.nan)
    mu, sd = v[ok].mean(), v[ok].std() + 1e-6
    return (v - mu) / sd


def acoustic_prominence(
    word_spans: np.ndarray,
    logf0: np.ndarray,
    vuv: np.ndarray,
    energy: np.ndarray,
    n_chars: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Per-word prominence (z-scored within the utterance) from F0 peak, energy and lengthening.

    word_spans: (W, 2) latent-frame [start, end); prosody arrays: (T, k) normalised.
    """
    W = len(word_spans)
    if W == 0:
        return np.zeros(0, dtype=np.float32)
    peak = np.full(W, np.nan)
    loud = np.full(W, np.nan)
    dur = np.full(W, np.nan)
    for w, (s, e) in enumerate(np.asarray(word_spans, dtype=np.int64)):
        if e <= s:
            continue
        f = logf0[s:e].reshape(-1)
        v = vuv[s:e].reshape(-1) > 0.5
        if v.any():
            peak[w] = f[v].max()
        loud[w] = energy[s:e].mean()
        chars = max(int(n_chars[w]), 1) if n_chars is not None else 1
        dur[w] = (e - s) / chars
    feats = np.stack([_zscore(peak), _zscore(loud), _zscore(dur)], axis=0)
    with warnings.catch_warnings():  # words without any measurement -> NaN -> 0
        warnings.simplefilter("ignore", category=RuntimeWarning)
        prom = np.nanmean(feats, axis=0)
    return np.nan_to_num(prom, nan=0.0).astype(np.float32)


def upcoming_stats(
    logf0: np.ndarray,
    vuv: np.ndarray,
    energy: np.ndarray,
    window: int,
    frame_rate: float = 12.5,
    f0_ref: float = 0.0,
) -> dict:
    """Targets for the interpretable state dims: statistics of the next ``window`` frames.

    Inputs are (T, k) normalised arrays. ``f0_ref`` is the speaker's habitual normalised log-F0, so
    ``f0_level`` measures deviation from the speaker's own baseline (a *state*, not an identity).
    """
    T, k = logf0.shape
    lf = logf0.reshape(-1).astype(np.float64) - f0_ref
    v = (vuv.reshape(-1) > 0.5).astype(np.float64)
    en = energy.reshape(-1).astype(np.float64)
    onsets = np.concatenate([[v[0]], np.clip(v[1:] - v[:-1], 0, None)])

    def csum(a):
        return np.concatenate([[0.0], np.cumsum(a)])

    cv, cf, cf2, ce, co = csum(v), csum(v * lf), csum(v * lf * lf), csum(en), csum(onsets)
    starts = np.arange(T) * k
    ends = np.minimum((np.arange(T) + window) * k, T * k)
    n = np.maximum(ends - starts, 1)
    nv = cv[ends] - cv[starts]
    safe = np.maximum(nv, 1)
    level = np.where(nv > 0, (cf[ends] - cf[starts]) / safe, 0.0)
    var = np.where(nv > 0, (cf2[ends] - cf2[starts]) / safe - level**2, 0.0)
    seconds = n / (k * frame_rate)
    out = {
        "f0_level": level,
        "f0_range": 3.0 * np.sqrt(np.maximum(var, 0.0)),
        "energy": (ce[ends] - ce[starts]) / n,
        "activity": 2.0 * nv / n - 1.0,
        "rate": (co[ends] - co[starts]) / seconds / 4.0 - 1.0,
    }
    return {key: val.astype(np.float32) for key, val in out.items()}


# ----------------------------------------------------------------------------------------------
# Heads
# ----------------------------------------------------------------------------------------------


class ProsodyHead(nn.Module):
    def __init__(self, d_model: int, subframes: int):
        super().__init__()
        self.k = subframes
        self.proj = nn.Linear(d_model, 4 * subframes)

    def forward(self, h: torch.Tensor) -> dict:
        mu, logstd, vuv, energy = self.proj(h).chunk(4, dim=-1)
        return {"logf0": mu, "logf0_logstd": logstd.clamp(-5, 2), "vuv_logit": vuv, "energy": energy}


def prosody_loss(pred: dict, logf0: torch.Tensor, vuv: torch.Tensor, energy: torch.Tensor, mask: torch.Tensor):
    """Gaussian NLL on voiced log-F0 + BCE on voicing + L1 on energy. All targets (B, T, k)."""
    m = mask[..., None].to(logf0.dtype).expand_as(logf0)
    voiced = m * (vuv > 0.5).to(logf0.dtype)
    z = (logf0 - pred["logf0"]) * torch.exp(-pred["logf0_logstd"])
    nll = (0.5 * z * z + pred["logf0_logstd"]) * voiced
    l_f0 = nll.sum() / voiced.sum().clamp_min(1.0)
    l_vuv = (F.binary_cross_entropy_with_logits(pred["vuv_logit"], vuv, reduction="none") * m).sum() / m.sum().clamp_min(1.0)
    l_en = ((pred["energy"] - energy).abs() * m).sum() / m.sum().clamp_min(1.0)
    return l_f0 + l_vuv + l_en, {"prosody_f0": l_f0.detach(), "prosody_vuv": l_vuv.detach(), "prosody_energy": l_en.detach()}


class ProminenceHead(nn.Module):
    def __init__(self, d_model: int, word_dim: int):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_model + word_dim, d_model), nn.SiLU(), nn.Linear(d_model, 1))

    def forward(self, word_feats: torch.Tensor, z_word: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([word_feats, z_word], dim=-1)).squeeze(-1)
