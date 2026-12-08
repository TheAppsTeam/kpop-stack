"""Discourse features of words: where randomness should be centred.

The word latents z_word are sampled from a prior conditioned on the text. Phonetic context alone does
not tell the prior *why* a word should sound one way: a person stresses a word that is new in the
conversation and de-accents it when it comes back, raises the question word of a wh-question but the
last stressed word of a yes/no question, says parenthetical words ("конечно", "мабуть") faster and
lower, slows down at the end of a paragraph. These are properties of the text, computable without any
model, so they are given to the prior explicitly (a zero-initialised projection: a checkpoint trained
without them behaves the same). Sampling then scatters renditions around a sensible centre instead of
around the average reading, so even high variation stays natural.

``word_features(text, lang, n_words, history)`` -> (W, CONTEXT_DIM) float32, one row per word of the
tokenizer (same word segmentation as :class:`gsd.text.tokenizer.CharTokenizer`). ``history``: earlier
texts of the same conversation or book (``SpeechSession`` passes its history; training passes the
previous utterance of the session).
"""

from __future__ import annotations

import re
from typing import Optional, Sequence

import numpy as np

from gsd.text.tokenizer import mark_emphasis, normalize_text

FEATURES = (
    "pos_in_sentence",  # 0..1
    "sentence_first",
    "sentence_last",
    "phrase_last",  # before , ; : — or the end of the sentence
    "question",
    "exclamation",
    "wh_word",  # question word of a wh-question
    "yes_no_question",  # a question without a question word
    "function_word",
    "given",  # seen earlier in this text or in the history: de-accented
    "parenthetical",  # introductory word or inside brackets/dashes
    "text_progress",  # 0..1 sentence index within the text
    "text_last_sentence",
    "quoted",  # inside quotes: direct speech
    "length",  # syllables / 5
)
CONTEXT_DIM = len(FEATURES)
_F = {name: i for i, name in enumerate(FEATURES)}

FUNCTION_WORDS = {
    "ru": set(
        "и а но или да же ли бы б не ни в во на с со к ко по о об обо от до из у за над под при про для без "
        "через что чтобы как так это то тот та те он она оно они я ты мы вы его её ее их мне меня тебе тебя "
        "себе себя нам нас вам вас им ему ей ней нему них мой моя моё мои твой твоя свой своя наш ваш "
        "уж вот ведь лишь только тоже также ещё еще и-то".split()
    ),
    "uk": set(
        "і й та а але чи або ж же б би не ні в у на з із зі до від о об по за над під при про для без через "
        "що щоб як так це то той та ті він вона воно вони я ти ми ви його її їх мені мене тобі тебе собі "
        "себе нам нас вам вас їм йому їй ній ньому них мій моя моє мої твій твоя свій своя наш ваш "
        "ось адже лише тільки теж також ще".split()
    ),
}
WH_WORDS = {
    "ru": set("кто что где куда откуда когда почему зачем как какой какая какое какие каков сколько чей чья "
              "чьё чьи кого кому чем ком чего".split()),
    "uk": set("хто що де куди звідки коли чому навіщо як який яка яке які скільки чий чия чиє чиї кого кому "
              "чим чого".split()),
}  # fmt: skip
PARENTHETICAL = {
    "ru": ["конечно", "наверное", "кстати", "впрочем", "итак", "во-первых", "во-вторых", "в-третьих",
           "например", "кажется", "может быть", "значит", "по-моему", "разумеется", "безусловно",
           "к сожалению", "к счастью", "видимо", "пожалуй", "так сказать", "в общем", "вообще-то"],
    "uk": ["звичайно", "звісно", "мабуть", "до речі", "втім", "отже", "по-перше", "по-друге", "по-третє",
           "наприклад", "здається", "можливо", "значить", "по-моєму", "безумовно", "на жаль", "на щастя",
           "видно", "напевно", "так би мовити", "загалом"],
}  # fmt: skip
VOWELS = "аеёиоуыэюяєії"

_PHRASE_END = set(",;:—()")
_SENT_END = set(".!?…")
_QUOTES = set("«»\"")


def _is_word_char(ch: str) -> bool:
    return ch.isalnum() or ch in "+'"


def segment(text: str):
    """Words with the punctuation around them, segmented like ``CharTokenizer`` (lowercased text).

    Returns (words, gaps): gaps[i] is the non-word text before word i; gaps[-1] follows the last word.
    """
    s = normalize_text(mark_emphasis(text).replace("", "").replace("", ""))
    words, gaps, cur, gap = [], [], "", ""
    for i, ch in enumerate(s):
        wc = _is_word_char(ch) or (ch == "-" and cur and i + 1 < len(s) and _is_word_char(s[i + 1]))
        if wc:
            if not cur:
                gaps.append(gap)
                gap = ""
            cur += ch
        else:
            if cur:
                words.append(cur)
                cur = ""
            gap += ch
    if cur:
        words.append(cur)
    gaps.append(gap)
    return words, gaps


def stem(word: str) -> str:
    """Crude stem for "given" detection: case endings vary, the first letters do not."""
    w = word.replace("+", "").lower()
    return w if len(w) <= 4 else w[: max(4, len(w) - 2)]


def _syllables(word: str) -> int:
    return sum(ch in VOWELS for ch in word.lower())


def seen_stems(history: Optional[Sequence[str]], lang: str = "ru") -> set:
    fw = FUNCTION_WORDS["uk" if lang == "uk" else "ru"]
    out = set()
    for t in history or ():
        for w in segment(t)[0]:
            p = w.replace("+", "")
            if p not in fw and _syllables(p) > 0:
                out.add(stem(p))
    return out


def word_features(
    text: str,
    lang: str = "ru",
    n_words: Optional[int] = None,
    history: Optional[Sequence[str]] = None,
) -> np.ndarray:
    """(W, CONTEXT_DIM) discourse features; zeros if the segmentation disagrees with ``n_words``."""
    lang = "uk" if lang == "uk" else "ru"
    words, gaps = segment(text)
    W = len(words)
    if n_words is not None and n_words != W:
        return np.zeros((n_words, CONTEXT_DIM), np.float32)
    out = np.zeros((W, CONTEXT_DIM), np.float32)
    if W == 0:
        return out
    plain = [w.replace("+", "") for w in words]
    fw, wh = FUNCTION_WORDS[lang], WH_WORDS[lang]

    # sentences: a word ends a sentence if the gap after it holds . ! ? …
    sentences, start = [], 0
    for i in range(W):
        after = gaps[i + 1]
        if any(ch in _SENT_END for ch in after) or i == W - 1:
            sentences.append((start, i, after))
            start = i + 1
    n_sent = len(sentences)
    for si, (a, b, end_gap) in enumerate(sentences):
        n = b - a + 1
        is_q = "?" in end_gap
        has_wh = is_q and any(plain[k] in wh for k in range(a, b + 1))
        for k in range(a, b + 1):
            row = out[k]
            row[_F["pos_in_sentence"]] = (k - a) / max(n - 1, 1)
            row[_F["sentence_first"]] = float(k == a)
            row[_F["sentence_last"]] = float(k == b)
            row[_F["question"]] = float(is_q)
            row[_F["exclamation"]] = float("!" in end_gap)
            row[_F["wh_word"]] = float(has_wh and plain[k] in wh)
            row[_F["yes_no_question"]] = float(is_q and not has_wh)
            row[_F["text_progress"]] = si / max(n_sent - 1, 1)
            row[_F["text_last_sentence"]] = float(si == n_sent - 1)
    for i in range(W):
        after = gaps[i + 1]
        out[i, _F["phrase_last"]] = float(any(ch in _PHRASE_END or ch in _SENT_END for ch in after) or i == W - 1)
        out[i, _F["function_word"]] = float(plain[i] in fw)
        out[i, _F["length"]] = min(_syllables(plain[i]), 10) / 5.0

    # given: content word whose stem was heard before (in this text or the history)
    seen = seen_stems(history, lang)
    for i in range(W):
        if plain[i] in fw or _syllables(plain[i]) == 0:
            continue
        st = stem(plain[i])
        out[i, _F["given"]] = float(st in seen)
        seen.add(st)

    # parenthetical: introductory words/phrases set off by punctuation, and brackets/dashes
    joined = " ".join(plain)
    for phrase in PARENTHETICAL[lang]:
        for m in re.finditer(r"(?<![\w-])" + re.escape(phrase) + r"(?![\w-])", joined):
            k0 = joined[: m.start()].count(" ")
            k1 = k0 + phrase.count(" ")
            before, after = gaps[k0], gaps[k1 + 1]
            if k0 == 0 or any(ch in ",—(" for ch in before) or any(ch in ",—)" for ch in after):
                out[k0 : k1 + 1, _F["parenthetical"]] = 1.0
    depth = 0
    quoted = False
    for i in range(W):
        g = gaps[i]
        depth += g.count("(") - g.count(")")
        for ch in g:
            if ch in _QUOTES:
                quoted = not quoted if ch == '"' else (ch == "«")
        if depth > 0:
            out[i, _F["parenthetical"]] = 1.0
        out[i, _F["quoted"]] = float(quoted)
    return out


def describe(text: str, lang: str = "ru", history: Optional[Sequence[str]] = None) -> list:
    """Readable view for checks: [(word, [active feature names])]."""
    words, _ = segment(text)
    feats = word_features(text, lang, history=history)
    binary = [f for f in FEATURES if f not in ("pos_in_sentence", "text_progress", "length")]
    return [(w, [f for f in binary if feats[i, _F[f]] > 0.5]) for i, w in enumerate(words)]
