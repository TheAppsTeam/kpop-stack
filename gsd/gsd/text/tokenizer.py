"""Text front-end: normalisation, tokenisation with word indices, stress and emphasis markup.

Conventions
- Stress: ``+`` before the stressed vowel (``прив+ет``), as produced by RUAccent and used in the
  Balalaika corpus. A combining acute accent after a vowel (``приве\u0301т``, U+0301) is converted to this form.
- Emphasis markup: ``*word*`` marks a word that must be prominent (contextual prosody override),
  e.g. ``Ты *действительно* это сделал?``. Markup is optional: without it the prosody engine samples
  prominence from context.
- Every token carries the index of the word it belongs to (``-1`` for spaces/punctuation), which links
  text to word-level latents, word alignments and prominence hints.
- Languages: one alphabet serves Russian and Ukrainian (and Latin text). The Ukrainian letters
  ``і ї є ґ`` are appended at the end so the ids of existing symbols never change; the apostrophe
  (``п'ять``, ``сім'я``; ʼ ’ ‘ ` all become ``'``) is part of the word. Shared letters sound different
  in the two languages (uk ``и`` ~ ru ``ы``, uk ``г`` = [ɦ]): the model gets the language as a separate
  condition (``model.languages``), see :mod:`gsd.text.languages`.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from typing import Optional

PAD_ID, BOS_ID, EOS_ID, UNK_ID = 0, 1, 2, 3
SPECIAL_TOKENS = ["<pad>", "<bos>", "<eos>", "<unk>"]

LATIN = "abcdefghijklmnopqrstuvwxyz"
CYRILLIC = "абвгдеёжзийклмнопрстуфхцчшщъыьэюя"
DIGITS = "0123456789"
PUNCT = " .,!?;:-—'\"()…«»"
STRESS = "+"
UKRAINIAN = "іїєґ"  # appended last: ids of the symbols above stay the same
DEFAULT_ALPHABET = PUNCT + LATIN + CYRILLIC + DIGITS + STRESS + UKRAINIAN

_EMPH_OPEN, _EMPH_CLOSE = "\ue000", "\ue001"  # private-use markers that survive normalisation
_REPLACEMENTS = {
    "„": '"',
    "“": '"',
    "”": '"',
    "‘": "'",
    "’": "'",
    "`": "'",
    "\u02bc": "'",  # modifier letter apostrophe, the official Ukrainian one (п\u02bcять)
    "\u02b9": "'",
    "–": "—",
    "‒": "—",
    "―": "—",
    " ": " ",
}


def normalize_text(text: str, lowercase: bool = True) -> str:
    """Unicode/stress/quote normalisation. Numbers are left as digits: expand them beforehand
    (e.g. with ``num2words(n, lang="ru")`` or ``lang="uk"``) if the training data spells numbers out."""
    # combining acute after a vowel -> '+' before it; NFD first, so that a decomposed letter with its
    # own mark (ї = і + U+0308, ё = е + U+0308) followed by the accent is handled too
    text = unicodedata.normalize("NFD", text)
    text = re.sub(r"(\w[\u0300-\u036f]*)\u0301", r"+\1", text)
    text = unicodedata.normalize("NFC", text)
    for src, dst in _REPLACEMENTS.items():
        text = text.replace(src, dst)
    text = text.replace("...", "…")
    if lowercase:
        text = text.lower()
    return re.sub(r"\s+", " ", text).strip()


def strip_stress(word: str) -> str:
    return word.replace(STRESS, "")


def mark_emphasis(text: str) -> str:
    """Replace ``*...*`` emphasis markup by private-use markers (kept through normalisation)."""
    out, open_ = [], False
    for ch in text:
        if ch == "*":
            out.append(_EMPH_CLOSE if open_ else _EMPH_OPEN)
            open_ = not open_
        else:
            out.append(ch)
    return "".join(out)


@dataclass
class TokenizedText:
    ids: list[int]
    word_ids: list[int]
    words: list[str]
    emphasis: list[float] = field(default_factory=list)  # per word: 1.0 if marked with *...*
    text: str = ""


def _is_word_char(ch: str) -> bool:
    return ch.isalnum() or ch in (STRESS, "'")


class CharTokenizer:
    """Character tokenizer for Russian + English (extendable). Deterministic, needs no training."""

    def __init__(self, alphabet: Optional[str] = None):
        chars: list[str] = []
        for ch in alphabet or DEFAULT_ALPHABET:
            if ch not in chars:
                chars.append(ch)
        self.itos = SPECIAL_TOKENS + chars
        self.stoi = {c: i for i, c in enumerate(self.itos)}

    @property
    def vocab_size(self) -> int:
        return len(self.itos)

    @property
    def pad_id(self) -> int:
        return PAD_ID

    def encode(self, text: str, markup: bool = True) -> TokenizedText:
        prepared = mark_emphasis(text) if markup else text.replace("*", "")
        norm = normalize_text(prepared)
        ids: list[int] = []
        word_ids: list[int] = []
        words: list[str] = []
        emphasis: list[float] = []
        clean_chars: list[str] = []
        in_word = False
        emph = False
        chars = list(norm)
        for i, ch in enumerate(chars):
            if ch == _EMPH_OPEN:
                emph = True
                continue
            if ch == _EMPH_CLOSE:
                emph = False
                continue
            word_char = _is_word_char(ch)
            if not word_char and ch == "-" and in_word:  # hyphen inside a word: "кто-то"
                nxt = next((c for c in chars[i + 1 :] if c not in (_EMPH_OPEN, _EMPH_CLOSE)), "")
                word_char = _is_word_char(nxt)
            if word_char:
                if not in_word:
                    words.append("")
                    emphasis.append(0.0)
                    in_word = True
                words[-1] += ch
                if emph:
                    emphasis[-1] = 1.0
                wid = len(words) - 1
            else:
                in_word = False
                wid = -1
            ids.append(self.stoi.get(ch, UNK_ID))
            word_ids.append(wid)
            clean_chars.append(ch)
        return TokenizedText(ids, word_ids, words, emphasis, "".join(clean_chars))

    def decode(self, ids: list[int]) -> str:
        return "".join(self.itos[i] for i in ids if i >= len(SPECIAL_TOKENS) and i < len(self.itos))


class SentencePieceTokenizer:
    """Wrapper for a sentencepiece ``.model`` (e.g. one trained with Pocket TTS ``train_tokenizer.py``).

    Word indices are derived from the ``▁`` word-start marker. Emphasis markup is supported the same way.
    """

    def __init__(self, model_path: str):
        import sentencepiece as spm  # optional dependency

        self.sp = spm.SentencePieceProcessor(model_file=model_path)

    @property
    def vocab_size(self) -> int:
        return self.sp.get_piece_size()

    @property
    def pad_id(self) -> int:
        pid = self.sp.pad_id()
        return pid if pid >= 0 else 0

    def encode(self, text: str, markup: bool = True) -> TokenizedText:
        # emphasis: tokenise segment by segment so we know which words are inside *...*
        segments = re.split(r"(\*[^*]+\*)", text) if markup else [text.replace("*", "")]
        ids: list[int] = []
        word_ids: list[int] = []
        words: list[str] = []
        emphasis: list[float] = []
        for seg in segments:
            if not seg:
                continue
            is_emph = markup and seg.startswith("*") and seg.endswith("*")
            seg_text = normalize_text(seg.strip("*") if is_emph else seg)
            if not seg_text:
                continue
            for piece in self.sp.encode(seg_text, out_type=str):
                starts_word = piece.startswith("▁") or not words
                core = piece.lstrip("▁")
                if starts_word and core and any(_is_word_char(c) for c in core):
                    words.append(core)
                    emphasis.append(1.0 if is_emph else 0.0)
                elif core and words and any(_is_word_char(c) for c in core):
                    words[-1] += core
                ids.append(self.sp.piece_to_id(piece))
                has_word = bool(core) and any(_is_word_char(c) for c in core)
                word_ids.append(len(words) - 1 if has_word else -1)
        return TokenizedText(ids, word_ids, words, emphasis, normalize_text(text.replace("*", "")))

    def decode(self, ids: list[int]) -> str:
        return self.sp.decode(ids)


def build_tokenizer(spec: str = "char"):
    if spec in ("", "char"):
        return CharTokenizer()
    return SentencePieceTokenizer(spec)
