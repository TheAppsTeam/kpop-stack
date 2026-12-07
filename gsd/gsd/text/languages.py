"""Languages of a GSD model: codes, per-language tools, detection by alphabet.

One model speaks several languages (``model.languages: [ru, uk]``). The alphabet is shared
(:mod:`gsd.text.tokenizer`); the language is a separate condition (a learned embedding added to the
text encoder input and to the global condition), because shared letters do not sound the same:
Ukrainian ``и`` is close to Russian ``ы``, Ukrainian ``г`` is [ɦ], ``е`` is not palatalising, and
unstressed ``о`` is not reduced to [a] as in Russian. Without the condition a bilingual model would
mix the two pronunciations; with it, the same voice (Voice DNA) can speak either language.

Every manifest record may carry ``"language": "uk"``; records without it get ``data.default_language``
(or the model's first language). At inference the language is given explicitly or detected from
the letters of the text (:func:`detect_language`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence


@dataclass(frozen=True)
class LanguageInfo:
    code: str
    name: str
    letters: str  # letters only this language uses (among the supported ones): detection
    stress: str  # tool that adds '+' stress marks (scripts/prepare_manifest.py --stress auto)
    aligner: str  # CTC model for word alignment (scripts/align.py)
    asr: str  # recogniser for transcription/evaluation (gsd.evaluation.asr spec)
    num2words: str  # language code for num2words


LANGUAGES: dict[str, LanguageInfo] = {
    "ru": LanguageInfo(
        "ru", "русский", letters="ыэъё", stress="ruaccent",
        aligner="jonatasgrosman/wav2vec2-large-xlsr-53-russian", asr="gigaam:v3_e2e_rnnt", num2words="ru",
    ),
    "uk": LanguageInfo(
        "uk", "українська", letters="іїєґ", stress="ukrainian",
        aligner="Yehor/w2v-bert-uk-v2.1", asr="hf:openai/whisper-large-v3", num2words="uk",
    ),
    "en": LanguageInfo(
        "en", "English", letters="", stress="none",
        aligner="facebook/wav2vec2-large-960h-lv60-self", asr="hf:openai/whisper-large-v3", num2words="en",
    ),
}  # fmt: skip


def info(code: str) -> LanguageInfo:
    if code not in LANGUAGES:
        raise ValueError(f"Unknown language '{code}'. Known: {sorted(LANGUAGES)}")
    return LANGUAGES[code]


def detect_language(text: str, candidates: Sequence[str] = ("ru", "uk")) -> Optional[str]:
    """Language from distinctive letters (і ї є ґ -> uk; ы э ъ ё -> ru), or None when the text does not
    tell (short phrases with shared letters only). Only ``candidates`` are considered."""
    t = text.lower()
    scores = {c: sum(t.count(ch) for ch in LANGUAGES[c].letters) for c in candidates if c in LANGUAGES}
    scores = {c: s for c, s in scores.items() if s > 0}
    if not scores:
        return None
    return max(scores, key=scores.get)


def language_index(languages: Sequence[str], code: Optional[str]) -> int:
    """Index of ``code`` in the model's ``languages`` (None/"" -> the first one)."""
    if not code:
        return 0
    langs = list(languages)
    if code not in langs:
        raise ValueError(
            f"Language '{code}' is not supported by this model (trained for {langs}). "
            f"Train with model.languages including '{code}' (docs/03_DATA.md, Ukrainian section)."
        )
    return langs.index(code)


def resolve_language(languages: Sequence[str], code: Optional[str], text: str = "", fallback: Optional[str] = None) -> str:
    """Explicit code, or ``"auto"``/None: detected from ``text`` among the model's languages, else
    ``fallback``, else the model's first language."""
    langs = list(languages) or ["ru"]
    if code and code != "auto":
        language_index(langs, code)  # validates
        return code
    found = detect_language(text, langs) if len(langs) > 1 else None
    if found:
        return found
    if fallback and fallback != "auto" and fallback in langs:
        return fallback
    return langs[0]
