"""Stress marks: tools, checks, homographs and a personal lexicon.

Stress is written as ``+`` before the stressed vowel (``прив+ет``). Automatic tools (RUAccent for
Russian, ukrainian-word-stress for Ukrainian) are good but fail exactly where it hurts: homographs
(``з+амок`` / ``зам+ок``), names, rare words. A wrong stress in a training transcript teaches the model
a wrong word; at synthesis it is the error a listener notices first. This module:

- ``stress_tool(kind)``: the automatic marker for a language (``auto``: ru -> ruaccent, uk -> ukrainian);
- ``check_word`` / ``check_text``: problems a tool or a person left: two stresses in one word, a ``+``
  not before a vowel, a word of two or more syllables without stress (``ё`` counts as stressed);
- ``HOMOGRAPHS``: words whose stress depends on meaning; every occurrence is listed for review;
- ``Lexicon``: your own corrections (``word<TAB>stressed form`` per line), applied after the tool and
  winning over it: names, places, words the tool gets wrong. One file serves training and synthesis.

``scripts/check_stress.py`` produces a report for a manifest; ``scripts/prepare_manifest.py
--lexicon`` and ``scripts/synthesize.py --lexicon`` apply the lexicon.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional, Union

VOWELS = {"ru": "аеёиоуыэюя", "uk": "аеєиіїоуюя"}
STRESS = "+"

# plain word -> stressed variants (meaning in brackets): occurrences need a human or a context model
HOMOGRAPHS = {
    "ru": {
        "замок": ("з+амок (дворец)", "зам+ок (запор)"),
        "мука": ("м+ука (страдание)", "мук+а (порошок)"),
        "орган": ("+орган (часть тела, учреждение)", "орг+ан (инструмент)"),
        "атлас": ("+атлас (карты)", "атл+ас (ткань)"),
        "белки": ("б+елки (зверьки)", "белк+и (вещества)"),
        "кружки": ("кр+ужки (чашки)", "кружк+и (кружок)"),
        "стрелки": ("стр+елки (часов)", "стрелк+и (стрелок)"),
        "пропасть": ("пр+опасть (обрыв)", "проп+асть (исчезнуть)"),
        "парить": ("п+арить (готовить на пару)", "пар+ить (лететь)"),
        "писать": ("п+исать (мочиться)", "пис+ать (письмо)"),
        "плачу": ("пл+ачу (плакать)", "плач+у (платить)"),
        "хлопок": ("хл+опок (растение)", "хлоп+ок (звук)"),
        "ирис": ("+ирис (цветок)", "ир+ис (конфета)"),
        "дорога": ("дор+ога (путь)", "дорог+а (ценная)"),
        "руки": ("р+уки (мн. ч.)", "рук+и (род. п.)"),
        "ноги": ("н+оги (мн. ч.)", "ног+и (род. п.)"),
        "воды": ("в+оды (мн. ч.)", "вод+ы (род. п.)"),
        "горы": ("г+оры (мн. ч.)", "гор+ы (род. п.)"),
        "сорока": ("сор+ока (птица)", "сорок+а (числительное)"),
        "уже": ("уж+е (наречие)", "+уже (более узкий)"),
        "все": ("вс+е (все люди)", "всё (= всё)"),
        "узнаю": ("узн+аю (сейчас)", "узна+ю (потом)"),
        "развитой": ("разв+итой (развитый)", "развит+ой (развязанный)"),
        "полки": ("п+олки (войска)", "полк+и (мебель)"),
        "трусы": ("тр+усы (одежда)", "трус+ы (трусливые)"),
        "засыпать": ("засып+ать (уснуть)", "зас+ыпать (насыпать)"),
        "погрузить": ("погруз+ить (в воду)", "погр+узить (в машину), допустимы оба"),
    },
    "uk": {
        "замок": ("з+амок (палац)", "зам+ок (запор)"),
        "мука": ("м+ука (страждання)", "мук+а (борошно)"),
        "атлас": ("+атлас (карти)", "атл+ас (тканина)"),
        "орган": ("+орган (частина тіла)", "орг+ан (інструмент)"),
        "пара": ("п+ара (двоє)", "пар+а (випари)"),
        "дорога": ("дор+ога (шлях)", "дорог+а (цінна)"),
        "обід": ("об+ід (їжа)", "+обід (колеса)"),
        "брати": ("бр+ати (брат, мн.)", "брат+и (дієслово)"),
        "слова": ("сл+ова (мн.)", "слов+а (род. в.)"),
        "руки": ("р+уки (мн.)", "рук+и (род. в.)"),
        "ноги": ("н+оги (мн.)", "ног+и (род. в.)"),
        "води": ("в+оди (мн.)", "вод+и (род. в.)"),
        "гори": ("г+ори (мн.)", "гор+и (дієслово)"),
        "сорока": ("сор+ока (птах)", "сорок+а (числівник)"),
        "вікна": ("в+ікна (мн.)", "вікн+а (род. в.)"),
        "пили": ("п+или (пити)", "пил+и (пиляти)"),
        "плачу": ("пл+ачу (плакати)", "плач+у (платити)"),
    },
}


def _lang(lang: str) -> str:
    return "uk" if lang == "uk" else "ru"


def plain(word: str) -> str:
    """Word without stress marks (``+`` and combining acute), lowercase."""
    return unicodedata.normalize("NFC", word.replace(STRESS, "").replace("́", "")).lower()


def stress_to_plus(text: str) -> str:
    """Combining acute after a vowel -> '+' before it (the convention of the manifests)."""
    text = unicodedata.normalize("NFD", text)
    text = re.sub(r"(\w[̀-ͯ]*)́", r"+\1", text)
    return unicodedata.normalize("NFC", text)


def has_stress(text: str) -> bool:
    return STRESS in text or "́" in text


def syllables(word: str, lang: str = "ru") -> int:
    v = VOWELS[_lang(lang)]
    return sum(ch in v for ch in plain(word))


def check_word(word: str, lang: str = "ru") -> Optional[str]:
    """None if fine, else ``multiple`` | ``misplaced`` | ``missing``."""
    lang = _lang(lang)
    w = stress_to_plus(word).lower()
    v = VOWELS[lang]
    marks = w.count(STRESS)
    yo = lang == "ru" and "ё" in w
    if marks > 1 or (marks == 1 and yo and STRESS + "ё" not in w):
        return "multiple"
    for i, ch in enumerate(w):
        if ch == STRESS and (i + 1 >= len(w) or w[i + 1] not in v):
            return "misplaced"
    if marks == 0 and not yo and syllables(w, lang) >= 2:
        return "missing"
    return None


_WORD = re.compile(r"[\w+'́-]+")


@dataclass
class StressIssue:
    word: str
    index: int  # word index in the text
    kind: str  # multiple | misplaced | missing | homograph
    variants: tuple = ()


def check_text(text: str, lang: str = "ru", homographs: bool = True) -> list:
    """All stress problems of a text, including every homograph (even marked: worth a listen)."""
    lang = _lang(lang)
    issues = []
    for i, m in enumerate(_WORD.finditer(text)):
        word = m.group(0).strip("-'")
        if not word or not any(ch.isalpha() for ch in word):
            continue
        kind = check_word(word, lang)
        if kind:
            issues.append(StressIssue(word, i, kind))
        if homographs and plain(word) in HOMOGRAPHS[lang]:
            issues.append(StressIssue(word, i, "homograph", HOMOGRAPHS[lang][plain(word)]))
    return issues


class Lexicon:
    """Your stress corrections: ``word<TAB>stressed form`` per line, ``#`` comments.

    ``сорока\tсор+ока`` forces the bird; a stressed form may also be a phrase
    (``в замке\tв зам+ке``) to fix a homograph in one context only. Matching ignores case and stress
    marks already present; the first letter keeps its case.
    """

    def __init__(self, entries: Optional[dict] = None):
        self.words: dict = {}
        self.phrases: list = []
        for k, v in (entries or {}).items():
            self.add(k, v)

    def add(self, key: str, stressed: str) -> None:
        key = plain(key.strip())
        stressed = stress_to_plus(stressed.strip())
        if not key:
            return
        if " " in key:
            self.phrases.append((key, stressed))
            self.phrases.sort(key=lambda kv: -len(kv[0]))
        else:
            self.words[key] = stressed

    @classmethod
    def load(cls, path: Union[str, Path, None]) -> "Lexicon":
        lex = cls()
        if not path:
            return lex
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            line = line.split("#", 1)[0].rstrip()
            if not line.strip():
                continue
            parts = re.split(r"\t+|\s{2,}", line.strip(), maxsplit=1)
            if len(parts) == 2:
                lex.add(parts[0], parts[1])
        return lex

    def __len__(self) -> int:
        return len(self.words) + len(self.phrases)

    def apply(self, text: str) -> str:
        if not len(self):
            return text
        for key, stressed in self.phrases:
            pattern = r"(?<!\w)" + r"\s+".join("".join(r"\+?" + re.escape(c) for c in w) for w in key.split()) + r"(?!\w)"
            text = re.sub(pattern, lambda m, s=stressed: _keep_case(m.group(0), s), text, flags=re.IGNORECASE)

        def word(m):
            w = m.group(0)
            rep = self.words.get(plain(w))
            return _keep_case(w, rep) if rep else w

        return _WORD.sub(word, text)


def _keep_case(src: str, dst: str) -> str:
    first = next((c for c in src if c.isalpha()), "")
    i = next((k for k, c in enumerate(dst) if c.isalpha()), None)
    if i is None or not first:
        return dst
    ch = dst[i].upper() if first.isupper() else dst[i].lower()
    return dst[:i] + ch + dst[i + 1 :]


def stress_tool(kind: str, lang: str = "ru") -> Optional[Callable[[str], str]]:
    """function(text) -> text with stress marks, or None for ``none``.

    ruaccent   Russian, RUAccent (pip install ruaccent; API per its README)
    ukrainian  Ukrainian, ukrainian-word-stress (pip install ukrainian-word-stress; MIT; downloads
               Stanza models of ~0.5 GB on first use); words it is unsure about stay unmarked
    auto       by language: ru -> ruaccent, uk -> ukrainian
    """
    if kind == "auto":
        from gsd.text.languages import LANGUAGES

        kind = LANGUAGES[lang].stress if lang in LANGUAGES else "none"
    if kind in ("none", "", None):
        return None
    if kind == "ruaccent":
        from ruaccent import RUAccent

        acc = RUAccent()
        acc.load(omograph_model_size="turbo", use_dictionary=True)
        return acc.process_all
    if kind == "ukrainian":
        from ukrainian_word_stress import StressSymbol, Stressifier

        stressify = Stressifier(stress_symbol=StressSymbol.CombiningAcuteAccent)
        return lambda text: stress_to_plus(stressify(text))
    raise ValueError(f"unknown stress tool '{kind}'")


class Stresser:
    """Tool + lexicon, per language, loaded lazily: ``Stresser("auto", lexicon).apply(text, "uk")``."""

    def __init__(self, tool: str = "auto", lexicon: Union[Lexicon, str, Path, None] = None):
        self.tool = tool
        self.lexicon = lexicon if isinstance(lexicon, Lexicon) else Lexicon.load(lexicon)
        self._tools: dict = {}

    def apply(self, text: str, lang: str = "ru") -> str:
        if self.tool not in ("none", "", None) and not has_stress(text):
            if lang not in self._tools:
                self._tools[lang] = stress_tool(self.tool, lang)
            fn = self._tools[lang]
            if fn is not None:
                text = fn(text)
        return self.lexicon.apply(stress_to_plus(text))
