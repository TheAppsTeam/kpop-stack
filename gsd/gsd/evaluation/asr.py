"""Speech recognisers behind one interface: ``fn(wav, sample_rate) -> text``.

Specs:
- ``hf:<model id>`` — any Hugging Face ``automatic-speech-recognition`` pipeline model
  (Whisper gets ``language`` forced; CTC models such as wav2vec2 work as is).
- ``gigaam:<variant>`` — Sber GigaAM (``pip install gigaam``; variant names per its README,
  e.g. a v3 RNN-T model). Strong for Russian; recommended for the final WER numbers. Russian only.

Several languages: :class:`ASRPool` picks a recogniser per utterance language — ``auto`` takes the
defaults of ``gsd/text/languages.py`` (ru: GigaAM, uk: Whisper large-v3; a Ukrainian CTC model such as
``hf:Yehor/w2v-bert-uk-v2.1`` is more literal), or ``ru=gigaam:v3_e2e_rnnt,uk=hf:openai/whisper-large-v3``.

Used by ``scripts/evaluate_gsd.py`` (intelligibility = the Semantic loss measured from outside) and by
``scripts/prepare_dialogs.py`` (transcribing dialogue channels).
"""

from __future__ import annotations

import tempfile
import warnings
from typing import Callable, Optional

import numpy as np

from gsd.audio import resample, save_audio

ASRFn = Callable[[np.ndarray, int], str]


def build_asr(spec: str, device: str = "cpu", language: Optional[str] = "ru") -> ASRFn:
    """``language``: forced for Whisper (None = Whisper detects it); CTC models are monolingual anyway."""
    kind, _, arg = spec.partition(":")
    if kind == "hf":
        from transformers import pipeline

        pipe = pipeline("automatic-speech-recognition", model=arg, device=device)
        extra = {}
        if "whisper" in arg.lower():
            extra = {"generate_kwargs": {"task": "transcribe", **({"language": language} if language else {})}}

        def hf_fn(wav: np.ndarray, sample_rate: int) -> str:
            audio = resample(np.asarray(wav, dtype=np.float32), sample_rate, 16000)
            return str(pipe({"raw": audio, "sampling_rate": 16000}, **extra)["text"]).strip()

        return hf_fn
    if kind == "gigaam":
        import gigaam

        if language and language != "ru":
            warnings.warn(f"GigaAM is a Russian recogniser; WER for '{language}' will be meaningless")

        model = gigaam.load_model(arg or "v3_e2e_rnnt")

        def giga_fn(wav: np.ndarray, sample_rate: int) -> str:
            with tempfile.NamedTemporaryFile(suffix=".wav") as tmp:
                save_audio(tmp.name, resample(np.asarray(wav, dtype=np.float32), sample_rate, 16000), 16000)
                out = model.transcribe(tmp.name)
            return str(out if isinstance(out, str) else getattr(out, "text", out)).strip()

        return giga_fn
    raise ValueError(f"Unknown ASR spec '{spec}' (use hf:<model> or gigaam:<variant>)")


class ASRPool:
    """Recognisers by language, built on first use: ``pool(wav, sr, language)``.

    spec: ``auto`` (per-language defaults), one spec for every language, or ``lang=spec`` pairs
    separated by commas (languages not listed fall back to the default)."""

    def __init__(self, spec: str, device: str = "cpu"):
        self.spec = spec
        self.device = device
        self.by_lang: dict[str, str] = {}
        self.single: Optional[str] = None
        if spec != "auto":
            if "=" in spec:
                for part in spec.split(","):
                    lang, _, s = part.partition("=")
                    self.by_lang[lang.strip()] = s.strip()
            else:
                self.single = spec
        self.cache: dict[tuple, ASRFn] = {}

    def spec_for(self, language: str) -> str:
        if self.single:
            return self.single
        if language in self.by_lang:
            return self.by_lang[language]
        from gsd.text.languages import info

        return info(language).asr

    def __call__(self, wav: np.ndarray, sample_rate: int, language: str = "ru") -> str:
        spec = self.spec_for(language)
        key = (spec, language)
        if key not in self.cache:
            self.cache[key] = build_asr(spec, device=self.device, language=language)
        return self.cache[key](wav, sample_rate)
