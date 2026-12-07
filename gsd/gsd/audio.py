"""Small audio utilities shared by data preparation, evaluation and runtime (no heavy dependencies)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Union

import numpy as np


def load_audio(path: Union[str, Path], sample_rate: int | None = None, start: float = 0.0,
               duration: float | None = None, mono: bool = True) -> tuple[np.ndarray, int]:
    """Load audio as float32 in [-1, 1]. Uses soundfile (wav/flac/ogg/mp3 with libsndfile >= 1.1)."""
    import soundfile as sf

    info = sf.info(str(path))
    sr = info.samplerate
    frame_start = int(round(start * sr))
    frames = -1 if duration is None else int(round(duration * sr))
    wav, sr = sf.read(str(path), start=frame_start, frames=frames, dtype="float32", always_2d=True)
    wav = wav.mean(axis=1) if mono else wav.T
    if sample_rate is not None and sr != sample_rate:
        wav = resample(wav, sr, sample_rate)
        sr = sample_rate
    return wav.astype(np.float32), sr


def save_audio(path: Union[str, Path], wav: np.ndarray, sample_rate: int) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    wav = np.asarray(wav, dtype=np.float32)
    wav = np.clip(wav, -1.0, 1.0)
    try:
        import soundfile as sf

        sf.write(str(path), wav.T if wav.ndim == 2 else wav, sample_rate, subtype="PCM_16")
    except ImportError:  # scipy fallback
        from scipy.io import wavfile

        wavfile.write(str(path), sample_rate, (wav * 32767).astype(np.int16))


def resample(wav: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    """Polyphase resampling (scipy) with a linear-interpolation fallback."""
    if sr_in == sr_out:
        return wav
    try:
        from scipy.signal import resample_poly

        g = math.gcd(int(sr_in), int(sr_out))
        return resample_poly(wav, sr_out // g, sr_in // g, axis=-1).astype(np.float32)
    except ImportError:
        n_out = int(round(wav.shape[-1] * sr_out / sr_in))
        x_old = np.linspace(0.0, 1.0, wav.shape[-1], endpoint=False)
        x_new = np.linspace(0.0, 1.0, n_out, endpoint=False)
        return np.interp(x_new, x_old, wav).astype(np.float32)


def loudness_normalize(wav: np.ndarray, target_dbfs: float = -23.0) -> np.ndarray:
    rms = float(np.sqrt(np.mean(wav.astype(np.float64) ** 2)) + 1e-9)
    gain = 10 ** ((target_dbfs - 20 * math.log10(rms)) / 20)
    return np.clip(wav * gain, -1.0, 1.0).astype(np.float32)
