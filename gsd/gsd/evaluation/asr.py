"""Speech recognisers behind one interface: ``fn(wav, sample_rate) -> text``.

Specs:
- ``hf:<model id>`` — any Hugging Face ``automatic-speech-recognition`` pipeline model
  (Whisper gets ``language`` forced; CTC models such as wav2vec2 work as is).
- ``gigaam:<variant>`` — Sber GigaAM (``pip install gigaam``; variant names per its README,
  e.g. a v3 RNN-T model). Strong for Russian; recommended for the final WER numbers.

Used by ``scripts/evaluate_gsd.py`` (intelligibility = the Semantic loss measured from outside) and by
``scripts/prepare_dialogs.py`` (transcribing dialogue channels).
"""

from __future__ import annotations

import tempfile
from typing import Callable

import numpy as np

from gsd.audio import resample, save_audio

ASRFn = Callable[[np.ndarray, int], str]


def build_asr(spec: str, device: str = "cpu", language: str = "ru") -> ASRFn:
    kind, _, arg = spec.partition(":")
    if kind == "hf":
        from transformers import pipeline

        pipe = pipeline("automatic-speech-recognition", model=arg, device=device)
        extra = {"generate_kwargs": {"language": language, "task": "transcribe"}} if "whisper" in arg.lower() else {}

        def hf_fn(wav: np.ndarray, sample_rate: int) -> str:
            audio = resample(np.asarray(wav, dtype=np.float32), sample_rate, 16000)
            return str(pipe({"raw": audio, "sampling_rate": 16000}, **extra)["text"]).strip()

        return hf_fn
    if kind == "gigaam":
        import gigaam

        model = gigaam.load_model(arg or "v3_e2e_rnnt")

        def giga_fn(wav: np.ndarray, sample_rate: int) -> str:
            with tempfile.NamedTemporaryFile(suffix=".wav") as tmp:
                save_audio(tmp.name, resample(np.asarray(wav, dtype=np.float32), sample_rate, 16000), 16000)
                out = model.transcribe(tmp.name)
            return str(out if isinstance(out, str) else getattr(out, "text", out)).strip()

        return giga_fn
    raise ValueError(f"Unknown ASR spec '{spec}' (use hf:<model> or gigaam:<variant>)")
