"""Russian and Ukrainian text normalisation: numbers, dates, times, units and abbreviations -> words.

The model reads letters, so ``5`` must become ``пять`` / ``п'ять`` *in the right case and gender*:
``до 5 книг`` -> ``до пяти книг``, ``2 книги`` -> ``две книги``, ``в 2024 году`` -> ``в две тысячи
двадцать четвёртом году``, ``о 10:30`` -> ``о десятій тридцять``. Errors here are the most frequent
errors of Russian and Ukrainian speech synthesis, and they are easy to avoid without any model.

What is covered (``expand(text, lang)``):
- cardinals up to 10^15 in all six cases and three genders, agreement of the following noun
  (``1 рубль, 2 рубля, 5 рублей``; Ukrainian ``2 гривні, 5 гривень``);
- ordinals with a suffix (``5-й``, ``21-го``, ``3-я``, ``90-х``; Ukrainian ``5-та``, ``3-тя``);
- years (``2024 г.``, ``в 2024 году``, ``1990–2000 гг.``; ``2024 р.``, ``у 2024 році``),
  Roman centuries (``XX век``, ``XXI ст.``), dates (``12 мая``, ``12.05.2024``), times (``10:30``);
- decimals (``3,5`` -> ``три целых пять десятых``), percent, currency (``$5``, ``5,99 руб.``), units
  (``км``, ``кг``, ``мин``, ``тыс.``, ``млн`` ...), negative numbers, ``№``, thousands separated by spaces;
- common abbreviations (``т. е.``, ``и т. д.``, ``напр.``, ``ул.``, ``г. Москва``; ``і т. д.``, ``вул.``).

Case comes from the preposition before the number (``до`` -> genitive, ``к`` -> dative, ``о`` ->
prepositional ...) and from the form of the noun after it (``5 книгами`` -> instrumental); gender comes
from the noun. With ``pymorphy3`` and its ``ru``/``uk`` dictionaries installed (optional) nouns are
analysed with a dictionary, otherwise by their endings. Ambiguous cases fall back to the most common
reading; ``docs/03_DATA.md`` explains how to check a corpus.

Run it before stress marking (``scripts/prepare_manifest.py --expand``), and at inference
(``SpeechSession`` does it by default).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache
from typing import Optional, Sequence

CASES = ("nom", "gen", "dat", "acc", "ins", "loc")
NOM, GEN, DAT, ACC, INS, LOC = CASES
_CI = {c: i for i, c in enumerate(CASES)}

# ==============================================================================================
# Cardinal numerals: forms in the six cases (accusative = nominative: inanimate reading)
# ==============================================================================================


def _soft(nom: str, obl: str, ins: str) -> tuple:
    return (nom, obl, obl, nom, ins, obl)


def _hundreds(nom: str, gen: str, dat: str, ins: str, loc: str) -> tuple:
    return (nom, gen, dat, nom, ins, loc)


_RU_ONE = {
    "m": ("один", "одного", "одному", "один", "одним", "одном"),
    "f": ("одна", "одной", "одной", "одну", "одной", "одной"),
    "n": ("одно", "одного", "одному", "одно", "одним", "одном"),
}
_RU_TWO = {
    "m": ("два", "двух", "двум", "два", "двумя", "двух"),
    "f": ("две", "двух", "двум", "две", "двумя", "двух"),
}
_RU = {
    0: ("ноль", "ноля", "нолю", "ноль", "нолём", "ноле"),
    3: ("три", "трёх", "трём", "три", "тремя", "трёх"),
    4: ("четыре", "четырёх", "четырём", "четыре", "четырьмя", "четырёх"),
    8: _soft("восемь", "восьми", "восемью"),
    40: ("сорок", "сорока", "сорока", "сорок", "сорока", "сорока"),
    90: ("девяносто", "девяноста", "девяноста", "девяносто", "девяноста", "девяноста"),
    100: ("сто", "ста", "ста", "сто", "ста", "ста"),
    50: _soft("пятьдесят", "пятидесяти", "пятьюдесятью"),
    60: _soft("шестьдесят", "шестидесяти", "шестьюдесятью"),
    70: _soft("семьдесят", "семидесяти", "семьюдесятью"),
    80: _soft("восемьдесят", "восьмидесяти", "восемьюдесятью"),
    200: _hundreds("двести", "двухсот", "двумстам", "двумястами", "двухстах"),
    300: _hundreds("триста", "трёхсот", "трёмстам", "тремястами", "трёхстах"),
    400: _hundreds("четыреста", "четырёхсот", "четырёмстам", "четырьмястами", "четырёхстах"),
    500: _hundreds("пятьсот", "пятисот", "пятистам", "пятьюстами", "пятистах"),
    600: _hundreds("шестьсот", "шестисот", "шестистам", "шестьюстами", "шестистах"),
    700: _hundreds("семьсот", "семисот", "семистам", "семьюстами", "семистах"),
    800: _hundreds("восемьсот", "восьмисот", "восьмистам", "восемьюстами", "восьмистах"),
    900: _hundreds("девятьсот", "девятисот", "девятистам", "девятьюстами", "девятистах"),
}
for _n, _w in {
    5: "пять", 6: "шесть", 7: "семь", 9: "девять", 10: "десять", 11: "одиннадцать", 12: "двенадцать",
    13: "тринадцать", 14: "четырнадцать", 15: "пятнадцать", 16: "шестнадцать", 17: "семнадцать",
    18: "восемнадцать", 19: "девятнадцать", 20: "двадцать", 30: "тридцать",
}.items():  # fmt: skip
    _RU[_n] = _soft(_w, _w[:-1] + "и", _w + "ю")

_UK_ONE = {
    "m": ("один", "одного", "одному", "один", "одним", "одному"),
    "f": ("одна", "однієї", "одній", "одну", "однією", "одній"),
    "n": ("одне", "одного", "одному", "одне", "одним", "одному"),
}
_UK_TWO = {
    "m": ("два", "двох", "двом", "два", "двома", "двох"),
    "f": ("дві", "двох", "двом", "дві", "двома", "двох"),
}
_UK = {
    0: ("нуль", "нуля", "нулю", "нуль", "нулем", "нулі"),
    3: ("три", "трьох", "трьом", "три", "трьома", "трьох"),
    4: ("чотири", "чотирьох", "чотирьом", "чотири", "чотирма", "чотирьох"),
    6: _soft("шість", "шести", "шістьма"),
    7: _soft("сім", "семи", "сьома"),
    8: _soft("вісім", "восьми", "вісьма"),
    40: ("сорок", "сорока", "сорока", "сорок", "сорока", "сорока"),
    90: ("дев'яносто", "дев'яноста", "дев'яноста", "дев'яносто", "дев'яноста", "дев'яноста"),
    100: ("сто", "ста", "ста", "сто", "ста", "ста"),
    50: _soft("п'ятдесят", "п'ятдесяти", "п'ятдесятьма"),
    60: _soft("шістдесят", "шістдесяти", "шістдесятьма"),
    70: _soft("сімдесят", "сімдесяти", "сімдесятьма"),
    80: _soft("вісімдесят", "вісімдесяти", "вісімдесятьма"),
    200: _hundreds("двісті", "двохсот", "двомстам", "двомастами", "двохстах"),
    300: _hundreds("триста", "трьохсот", "трьомстам", "трьомастами", "трьохстах"),
    400: _hundreds("чотириста", "чотирьохсот", "чотирьомстам", "чотирмастами", "чотирьохстах"),
    500: _hundreds("п'ятсот", "п'ятисот", "п'ятистам", "п'ятьмастами", "п'ятистах"),
    600: _hundreds("шістсот", "шестисот", "шестистам", "шістьмастами", "шестистах"),
    700: _hundreds("сімсот", "семисот", "семистам", "сьомастами", "семистах"),
    800: _hundreds("вісімсот", "восьмисот", "восьмистам", "вісьмастами", "восьмистах"),
    900: _hundreds("дев'ятсот", "дев'ятисот", "дев'ятистам", "дев'ятьмастами", "дев'ятистах"),
}
for _n, _w in {
    5: "п'ять", 9: "дев'ять", 10: "десять", 11: "одинадцять", 12: "дванадцять", 13: "тринадцять",
    14: "чотирнадцять", 15: "п'ятнадцять", 16: "шістнадцять", 17: "сімнадцять", 18: "вісімнадцять",
    19: "дев'ятнадцять", 20: "двадцять", 30: "тридцять",
}.items():  # fmt: skip
    _UK[_n] = _soft(_w, _w[:-2] + "ти", _w[:-2] + "тьма")

# ==============================================================================================
# Nouns that a number can govern: (singular forms, plural forms, gender)
# ==============================================================================================


@dataclass(frozen=True)
class Noun:
    sg: tuple
    pl: tuple
    gender: str  # m f n

    def form(self, number: str, case: str) -> str:
        return (self.sg if number == "sg" else self.pl)[_CI[case]]


def _ru_hard_m(stem: str) -> Noun:
    return Noun(
        (stem, stem + "а", stem + "у", stem, stem + "ом", stem + "е"),
        (stem + "ы", stem + "ов", stem + "ам", stem + "ы", stem + "ами", stem + "ах"),
        "m",
    )


def _ru_fem_a(stem: str, gen_pl: str, soft_i: bool = False) -> Noun:
    i = "и" if soft_i else "ы"
    return Noun(
        (stem + "а", stem + i, stem + "е", stem + "у", stem + "ой", stem + "е"),
        (stem + i, gen_pl, stem + "ам", stem + i, stem + "ами", stem + "ах"),
        "f",
    )


def _uk_hard_m(stem: str) -> Noun:
    return Noun(
        (stem, stem + "а", stem + "у", stem, stem + "ом", stem + "і"),
        (stem + "и", stem + "ів", stem + "ам", stem + "и", stem + "ами", stem + "ах"),
        "m",
    )


def _uk_fem_a(stem: str, gen_pl: str, dat: Optional[str] = None) -> Noun:
    d = dat or stem + "і"
    return Noun(
        (stem + "а", stem + "и", d, stem + "у", stem + "ою", d),
        (stem + "и", gen_pl, stem + "ам", stem + "и", stem + "ами", stem + "ах"),
        "f",
    )


def _indecl(word: str, gender: str = "n") -> Noun:
    return Noun((word,) * 6, (word,) * 6, gender)


_RU_SCALES = (
    Noun(("тысяча", "тысячи", "тысяче", "тысячу", "тысячей", "тысяче"),
         ("тысячи", "тысяч", "тысячам", "тысячи", "тысячами", "тысячах"), "f"),
    _ru_hard_m("миллион"),
    _ru_hard_m("миллиард"),
    _ru_hard_m("триллион"),
)  # fmt: skip
_UK_SCALES = (
    Noun(("тисяча", "тисячі", "тисячі", "тисячу", "тисячею", "тисячі"),
         ("тисячі", "тисяч", "тисячам", "тисячі", "тисячами", "тисячах"), "f"),
    _uk_hard_m("мільйон"),
    _uk_hard_m("мільярд"),
    _uk_hard_m("трильйон"),
)  # fmt: skip

_RU_NOUNS = {
    "percent": _ru_hard_m("процент"),
    "rub": Noun(("рубль", "рубля", "рублю", "рубль", "рублём", "рубле"),
                ("рубли", "рублей", "рублям", "рубли", "рублями", "рублях"), "m"),
    "kop": _ru_fem_a("копейк", "копеек", soft_i=True),
    "uah": _ru_fem_a("гривн", "гривен"),
    "usd": _ru_hard_m("доллар"),
    "cent": _ru_hard_m("цент"),
    "eur": _indecl("евро"),
    "km": _ru_hard_m("километр"),
    "m": _ru_hard_m("метр"),
    "cm": _ru_hard_m("сантиметр"),
    "mm": _ru_hard_m("миллиметр"),
    "kg": _ru_hard_m("килограмм"),
    "g": _ru_hard_m("грамм"),
    "t": _ru_fem_a("тонн", "тонн"),
    "l": _ru_hard_m("литр"),
    "h": _ru_hard_m("час"),
    "min": _ru_fem_a("минут", "минут"),
    "s": _ru_fem_a("секунд", "секунд"),
    "deg": _ru_hard_m("градус"),
    "thousand": _RU_SCALES[0],
    "million": _RU_SCALES[1],
    "billion": _RU_SCALES[2],
    "year": Noun(("год", "года", "году", "год", "годом", "году"), ("годы", "годов", "годам", "годы", "годами", "годах"), "m"),
    "century": Noun(("век", "века", "веку", "век", "веком", "веке"), ("века", "веков", "векам", "века", "веками", "веках"), "m"),
    "number": _ru_hard_m("номер"),
}  # fmt: skip
_UK_NOUNS = {
    "percent": Noun(("відсоток", "відсотка", "відсотку", "відсоток", "відсотком", "відсотку"),
                    ("відсотки", "відсотків", "відсоткам", "відсотки", "відсотками", "відсотках"), "m"),
    "rub": Noun(("рубль", "рубля", "рублю", "рубль", "рублем", "рублі"),
                ("рублі", "рублів", "рублям", "рублі", "рублями", "рублях"), "m"),
    "kop": _uk_fem_a("копійк", "копійок", "копійці"),
    "uah": Noun(("гривня", "гривні", "гривні", "гривню", "гривнею", "гривні"),
                ("гривні", "гривень", "гривням", "гривні", "гривнями", "гривнях"), "f"),
    "usd": _uk_hard_m("долар"),
    "cent": _uk_hard_m("цент"),
    "eur": _indecl("євро"),
    "km": _uk_hard_m("кілометр"),
    "m": _uk_hard_m("метр"),
    "cm": _uk_hard_m("сантиметр"),
    "mm": _uk_hard_m("міліметр"),
    "kg": _uk_hard_m("кілограм"),
    "g": _uk_hard_m("грам"),
    "t": _uk_fem_a("тонн", "тонн"),
    "l": _uk_hard_m("літр"),
    "h": _uk_fem_a("годин", "годин"),
    "min": _uk_fem_a("хвилин", "хвилин"),
    "s": _uk_fem_a("секунд", "секунд"),
    "deg": _uk_hard_m("градус"),
    "thousand": _UK_SCALES[0],
    "million": _UK_SCALES[1],
    "billion": _UK_SCALES[2],
    "year": Noun(("рік", "року", "року", "рік", "роком", "році"), ("роки", "років", "рокам", "роки", "роками", "роках"), "m"),
    "century": Noun(("століття", "століття", "століттю", "століття", "століттям", "столітті"),
                    ("століття", "століть", "століттям", "століття", "століттями", "століттях"), "n"),
    "number": _uk_hard_m("номер"),
}  # fmt: skip


@dataclass(frozen=True)
class _Lang:
    cards: dict
    one: dict
    two: dict
    scales: tuple
    nouns: dict
    paucal_nom_pl: bool  # Ukrainian: "дві книги" (nominative plural); Russian: "две книги" (genitive sg)
    minus: str
    point: tuple  # forms of "целая": singular and plural tables (adjective, feminine)
    months: tuple  # genitive month names


def _adj_table(lang: str, stem: str, soft_third: bool = False, stressed: bool = False) -> dict:
    """Adjective (ordinal) forms: {gender: 6 cases}, gender in m f n pl (inanimate accusative)."""
    if lang == "ru":
        if soft_third:
            return {
                "m": ("третий", "третьего", "третьему", "третий", "третьим", "третьем"),
                "f": ("третья", "третьей", "третьей", "третью", "третьей", "третьей"),
                "n": ("третье", "третьего", "третьему", "третье", "третьим", "третьем"),
                "pl": ("третьи", "третьих", "третьим", "третьи", "третьими", "третьих"),
            }
        m_nom = stem + ("ой" if stressed else "ый")
        return {
            "m": (m_nom, stem + "ого", stem + "ому", m_nom, stem + "ым", stem + "ом"),
            "f": (stem + "ая", stem + "ой", stem + "ой", stem + "ую", stem + "ой", stem + "ой"),
            "n": (stem + "ое", stem + "ого", stem + "ому", stem + "ое", stem + "ым", stem + "ом"),
            "pl": (stem + "ые", stem + "ых", stem + "ым", stem + "ые", stem + "ыми", stem + "ых"),
        }
    if soft_third:
        return {
            "m": ("третій", "третього", "третьому", "третій", "третім", "третьому"),
            "f": ("третя", "третьої", "третій", "третю", "третьою", "третій"),
            "n": ("третє", "третього", "третьому", "третє", "третім", "третьому"),
            "pl": ("треті", "третіх", "третім", "треті", "третіми", "третіх"),
        }
    return {
        "m": (stem + "ий", stem + "ого", stem + "ому", stem + "ий", stem + "им", stem + "ому"),
        "f": (stem + "а", stem + "ої", stem + "ій", stem + "у", stem + "ою", stem + "ій"),
        "n": (stem + "е", stem + "ого", stem + "ому", stem + "е", stem + "им", stem + "ому"),
        "pl": (stem + "і", stem + "их", stem + "им", stem + "і", stem + "ими", stem + "их"),
    }


_RU_ORD = {
    1: "перв", 2: "втор", 4: "четвёрт", 5: "пят", 6: "шест", 7: "седьм", 8: "восьм", 9: "девят", 10: "десят",
    11: "одиннадцат", 12: "двенадцат", 13: "тринадцат", 14: "четырнадцат", 15: "пятнадцат", 16: "шестнадцат",
    17: "семнадцат", 18: "восемнадцат", 19: "девятнадцат", 20: "двадцат", 30: "тридцат", 40: "сороков",
    50: "пятидесят", 60: "шестидесят", 70: "семидесят", 80: "восьмидесят", 90: "девяност", 100: "сот",
    200: "двухсот", 300: "трёхсот", 400: "четырёхсот", 500: "пятисот", 600: "шестисот", 700: "семисот",
    800: "восьмисот", 900: "девятисот",
}  # fmt: skip
_RU_ORD_STRESSED = {2, 6, 7, 8, 40}
_UK_ORD = {
    1: "перш", 2: "друг", 4: "четверт", 5: "п'ят", 6: "шост", 7: "сьом", 8: "восьм", 9: "дев'ят", 10: "десят",
    11: "одинадцят", 12: "дванадцят", 13: "тринадцят", 14: "чотирнадцят", 15: "п'ятнадцят", 16: "шістнадцят",
    17: "сімнадцят", 18: "вісімнадцят", 19: "дев'ятнадцят", 20: "двадцят", 30: "тридцят", 40: "сороков",
    50: "п'ятдесят", 60: "шістдесят", 70: "сімдесят", 80: "вісімдесят", 90: "дев'яност", 100: "сот",
    200: "двохсот", 300: "трьохсот", 400: "чотирьохсот", 500: "п'ятисот", 600: "шестисот", 700: "семисот",
    800: "восьмисот", 900: "дев'ятисот",
}  # fmt: skip
_RU_SCALE_ORD = ("тысячн", "миллионн", "миллиардн", "триллионн")
_UK_SCALE_ORD = ("тисячн", "мільйонн", "мільярдн", "трильйонн")

LANG = {
    "ru": _Lang(
        _RU, _RU_ONE, _RU_TWO, _RU_SCALES, _RU_NOUNS, False, "минус",
        (("целая", "целой", "целой", "целую", "целой", "целой"), ("целых", "целых", "целым", "целых", "целыми", "целых")),
        ("января", "февраля", "марта", "апреля", "мая", "июня", "июля", "августа", "сентября", "октября",
         "ноября", "декабря"),
    ),
    "uk": _Lang(
        _UK, _UK_ONE, _UK_TWO, _UK_SCALES, _UK_NOUNS, True, "мінус",
        (("ціла", "цілої", "цілій", "цілу", "цілою", "цілій"), ("цілих", "цілих", "цілим", "цілих", "цілими", "цілих")),
        ("січня", "лютого", "березня", "квітня", "травня", "червня", "липня", "серпня", "вересня", "жовтня",
         "листопада", "грудня"),
    ),
}  # fmt: skip


def _lang(lang: str) -> _Lang:
    return LANG["uk" if lang == "uk" else "ru"]


# ==============================================================================================
# Numbers -> words
# ==============================================================================================


def _below_1000(n: int, case: str, gender: str, L: _Lang) -> list:
    words = []
    i = _CI[case]
    h, rest = n // 100 * 100, n % 100
    if h:
        words.append(L.cards[h][i])
    if rest >= 20:
        words.append(L.cards[rest // 10 * 10][i])
        rest %= 10
    if rest == 1:
        words.append(L.one[gender][i])
    elif rest == 2:
        words.append(L.two["f" if gender == "f" else "m"][i])
    elif rest:
        words.append(L.cards[rest][i])
    return words


def count_form(noun: Noun, n: int, case: str, lang: str = "ru") -> str:
    """Form of ``noun`` after the number ``n`` in ``case`` (``5 рублей``, ``2 рубля``, ``пятью рублями``)."""
    L = _lang(lang)
    last, last2 = n % 10, n % 100
    if case in (NOM, ACC):
        if 11 <= last2 <= 14:
            return noun.form("pl", GEN)
        if last == 1:
            return noun.form("sg", case)
        if 2 <= last <= 4:
            return noun.form("pl", NOM) if L.paucal_nom_pl else noun.form("sg", GEN)
        return noun.form("pl", GEN)
    if last == 1 and last2 != 11:
        return noun.form("sg", case)
    return noun.form("pl", case)


def cardinal(n: int, case: str = NOM, gender: str = "m", lang: str = "ru") -> str:
    """``cardinal(21, "gen", "f")`` -> ``двадцати одной``. Accusative is the inanimate one."""
    L = _lang(lang)
    if n < 0:
        return L.minus + " " + cardinal(-n, case, gender, lang)
    if n == 0:
        return L.cards[0][_CI[case]]
    words: list = []
    groups = []
    while n:
        groups.append(n % 1000)
        n //= 1000
    if len(groups) > len(L.scales) + 1:
        raise ValueError("number too large")
    for k in range(len(groups) - 1, -1, -1):
        g = groups[k]
        if not g:
            continue
        if k == 0:
            words += _below_1000(g, case, gender, L)
            continue
        scale = L.scales[k - 1]
        if not (g == 1 and k == len(groups) - 1):  # "тысяча", "миллион" rather than "одна тысяча"
            words += _below_1000(g, case, scale.gender, L)
        words.append(count_form(scale, g, case, lang))
    return " ".join(words)


def _ord_stem(n: int, lang: str):
    """Stem and flags of the ordinal word for 1..999 (only the last word is ordinal)."""
    table = _RU_ORD if lang != "uk" else _UK_ORD
    if n == 3:
        return None, True, False
    return table[n], False, (lang != "uk" and n in _RU_ORD_STRESSED)


def ordinal(n: int, case: str = NOM, gender: str = "m", lang: str = "ru") -> str:
    """``ordinal(2024, "loc")`` -> ``две тысячи двадцать четвёртом``; gender in m f n pl."""
    lang = "uk" if lang == "uk" else "ru"
    i = _CI[case]
    if n == 0:
        return _adj_table(lang, "нулев" if lang == "ru" else "нульов")[gender][i]
    # round thousands/millions: "двухтысячный", "трёхсотмиллионный"
    k = 0
    while n % (1000 ** (k + 1)) == 0:
        k += 1
    if k:
        unit = 1000**k
        group = (n // unit) % 1000
        prefix = n - n % (unit * 1000)
        lead = ""
        if group != 1:
            lead = cardinal(group, GEN, "m", lang).replace(" ", "")
            lead = lead.replace("одного", "одно")
        stem = lead + (_RU_SCALE_ORD if lang == "ru" else _UK_SCALE_ORD)[k - 1]
        word = _adj_table(lang, stem)[gender][i]
        return (cardinal(prefix, NOM, "m", lang) + " " + word) if prefix else word
    g = n % 1000
    if g % 100 == 0:
        last = g
    elif g % 100 < 20 or g % 10 == 0:
        last = g % 100
    else:
        last = g % 10
    stem, soft, stressed = _ord_stem(last, lang)
    word = _adj_table(lang, stem or "", soft_third=soft, stressed=stressed)[gender][i]
    prefix = n - last
    return (cardinal(prefix, NOM, "m", lang) + " " + word) if prefix else word


def digits(s: str, lang: str = "ru") -> str:
    """Digit by digit: phone numbers, codes, ``007``."""
    return " ".join(cardinal(int(ch), NOM, "m", lang) for ch in s if ch.isdigit())


def decimal(int_part: str, frac: str, case: str = NOM, lang: str = "ru") -> str:
    """``3,5`` -> ``три целых пять десятых``; ``1,25`` -> ``одна целая двадцать пять сотых``."""
    L = _lang(lang)
    whole = int(int_part)
    num = int(frac)
    denom = 10 ** len(frac)

    def agree(table_sg, table_pl, n):
        last, last2 = n % 10, n % 100
        if last == 1 and last2 != 11:
            return table_sg[_CI[case]]
        if case in (NOM, ACC):
            return table_pl[_CI[GEN]]
        return table_pl[_CI[case]]

    den_tab = _adj_table("uk" if lang == "uk" else "ru", _ord_stem(10, lang)[0] if denom == 10 else
                         ("сот" if denom == 100 else ("тысячн" if lang != "uk" else "тисячн")))
    parts = [
        cardinal(whole, case, "f", lang),
        agree(L.point[0], L.point[1], whole),
        cardinal(num, case, "f", lang),
        agree(den_tab["f"], den_tab["pl"], num),
    ]
    return " ".join(parts)


# ==============================================================================================
# Context: prepositions and nouns
# ==============================================================================================

# preposition -> possible cases of a following numeral, most likely first
PREPOSITIONS = {
    "ru": {
        "без": (GEN,), "до": (GEN,), "от": (GEN,), "из": (GEN,), "у": (GEN,), "около": (GEN,), "для": (GEN,),
        "после": (GEN,), "кроме": (GEN,), "вместо": (GEN,), "возле": (GEN,), "среди": (GEN,), "из-за": (GEN,),
        "свыше": (GEN,), "более": (GEN,), "менее": (GEN,), "больше": (GEN,), "меньше": (GEN,), "порядка": (GEN,),
        "к": (DAT,), "ко": (DAT,), "благодаря": (DAT,), "согласно": (DAT,),
        "с": (GEN, INS), "со": (GEN, INS), "над": (INS,), "перед": (INS,), "между": (INS,), "под": (INS, ACC),
        "о": (LOC,), "об": (LOC,), "обо": (LOC,), "при": (LOC,),
        "в": (ACC, LOC), "во": (ACC, LOC), "на": (ACC, LOC), "за": (ACC, INS), "через": (ACC,), "про": (ACC,),
        "по": (ACC, DAT),
    },
    "uk": {
        "без": (GEN,), "до": (GEN,), "від": (GEN,), "од": (GEN,), "біля": (GEN,), "коло": (GEN,), "для": (GEN,),
        "після": (GEN,), "крім": (GEN,), "замість": (GEN,), "серед": (GEN,), "близько": (GEN,), "понад": (ACC,),
        "більше": (GEN,), "менше": (GEN,), "протягом": (GEN,), "із-за": (GEN,), "через": (ACC,),
        "з": (GEN, INS), "із": (GEN, INS), "зі": (GEN, INS), "над": (INS,), "перед": (INS,), "між": (INS,),
        "під": (INS, ACC), "о": (LOC,), "об": (LOC,), "при": (LOC,), "по": (LOC, ACC),
        "в": (ACC, LOC), "у": (ACC, LOC), "на": (ACC, LOC), "за": (ACC, INS), "про": (ACC,), "к": (DAT,),
    },
}  # fmt: skip

_TAG_CASES = {"nomn": NOM, "gent": GEN, "gen2": GEN, "datv": DAT, "accs": ACC, "ablt": INS, "loct": LOC, "loc2": LOC, "voct": NOM}
_TAG_GENDER = {"masc": "m", "femn": "f", "neut": "n"}


@dataclass
class NounInfo:
    cases: frozenset
    gender: Optional[str]
    plural: Optional[bool]


@lru_cache(maxsize=4)
def _analyzer(lang: str):
    try:
        import pymorphy3  # optional: pip install pymorphy3 pymorphy3-dicts-ru pymorphy3-dicts-uk
    except ImportError:
        return None
    try:
        return pymorphy3.MorphAnalyzer(lang=lang)
    except Exception:  # dictionaries for this language are not installed
        return None


USE_MORPH = True  # set to False for the dictionary-free heuristics (deterministic across installs)


def _morph_on(lang: str) -> bool:
    return USE_MORPH and _analyzer("uk" if lang == "uk" else "ru") is not None


def noun_info(word: str, lang: str = "ru") -> Optional[NounInfo]:
    """Case/gender/number of a noun after a numeral; None if the word does not look like a noun."""
    return _noun_info(word.lower().replace("+", ""), "uk" if lang == "uk" else "ru", _morph_on(lang))


@lru_cache(maxsize=20000)
def _noun_info(w: str, lang: str, use_morph: bool) -> Optional[NounInfo]:
    if not w or not w[0].isalpha():
        return None
    morph = _analyzer(lang) if use_morph else None
    if morph is not None:
        cases, genders, plural = set(), [], set()
        for p in morph.parse(w):
            if p.tag.POS != "NOUN" or p.score < 0.01:
                continue
            if p.tag.case in _TAG_CASES:
                cases.add(_TAG_CASES[p.tag.case])
            g = p.tag.gender or p.normalized.tag.gender
            if g in _TAG_GENDER:
                genders.append(_TAG_GENDER[g])
            if p.tag.number:
                plural.add(p.tag.number == "plur")
        if cases:
            gender = max(set(genders), key=genders.count) if genders else None
            return NounInfo(frozenset(cases), gender, plural.pop() if len(plural) == 1 else None)
        return None
    return _guess_noun(w, lang)


def _guess_noun(w: str, lang: str) -> Optional[NounInfo]:
    """Ending-based guess of a noun's case and gender after a number (no dictionary)."""
    if len(w) < 3:
        return None
    if lang == "uk":
        if w.endswith(("ами", "ями")):
            return NounInfo(frozenset({INS}), None, True)
        if w.endswith(("ах", "ях")):
            return NounInfo(frozenset({LOC}), None, True)
        if w.endswith(("ам", "ям")):
            return NounInfo(frozenset({DAT}), None, True)
        if w.endswith(("ів", "їв")):
            return NounInfo(frozenset({GEN}), "m", True)
        if w.endswith(("а", "я")):
            return NounInfo(frozenset({NOM, GEN}), None, None)
        if w.endswith(("о", "е", "я")):
            return NounInfo(frozenset({NOM}), "n", False)
        return NounInfo(frozenset({NOM, GEN}), None, None)
    if w.endswith(("ами", "ями")):
        return NounInfo(frozenset({INS}), None, True)
    if w.endswith(("ах", "ях")):
        return NounInfo(frozenset({LOC}), None, True)
    if w.endswith(("ам", "ям")):
        return NounInfo(frozenset({DAT}), None, True)
    if w.endswith(("ов", "ев", "ей")):
        return NounInfo(frozenset({GEN}), "m", True)
    if w.endswith(("ы", "и")):  # "2 книги", "2 недели": genitive singular of a feminine noun
        return NounInfo(frozenset({GEN, NOM}), "f", None)
    if w.endswith(("а", "я")):  # "1 книга" (f) or "2 стола" (m, genitive): ambiguous
        return NounInfo(frozenset({NOM, GEN}), None, None)
    if w.endswith(("о", "е")):
        return NounInfo(frozenset({NOM, ACC}), "n", False)
    return NounInfo(frozenset({NOM, ACC}), "m", False)


def _gender_from_ending(w: str, n: int, lang: str = "ru") -> Optional[str]:
    """Without a dictionary: gender of the counted noun from its ending and the number."""
    last = n % 10
    if n % 100 in (11, 12, 13, 14):
        return None
    if lang == "uk":
        if last == 1 and w.endswith(("а", "я")):
            return "f"
        if last == 1 and w.endswith(("о", "е")):
            return "n"
        return None
    if last == 1:
        if w.endswith(("а", "я")):
            return "f"
        if w.endswith(("о", "е")):
            return "n"
        return "m"
    if last == 2:
        if w.endswith(("ы", "и")):
            return "f"
        return "m"
    return None


# ==============================================================================================
# Text normalisation
# ==============================================================================================

_WORD = r"[A-Za-zА-Яа-яЁёІіЇїЄєҐґ'+\-]+"
_PREV_WORD = re.compile(r"(" + _WORD + r")[\s ]*$")
_NEXT_WORD = re.compile(r"^[\s ]*(" + _WORD + r")")


def _prev_word(s: str, pos: int) -> str:
    m = _PREV_WORD.search(s[max(0, pos - 40) : pos])
    return m.group(1).lower() if m else ""


def _next_word(s: str, pos: int) -> str:
    m = _NEXT_WORD.match(s[pos : pos + 40])
    return m.group(1) if m else ""


def _prep_cases(prev: str, lang: str) -> Optional[tuple]:
    return PREPOSITIONS["uk" if lang == "uk" else "ru"].get(prev)


def _choose_case(prev: str, noun: Optional[NounInfo], lang: str, default: str = NOM) -> str:
    """Case of a numeral from the preposition before it and the noun after it."""
    if noun is not None:
        oblique = noun.cases & {DAT, INS, LOC}
        if oblique and not noun.cases & {NOM, GEN, ACC}:
            return sorted(oblique, key=_CI.get)[0]
        if noun.cases == {ACC} and noun.plural is False:  # "1 минуту"
            return ACC
    pc = _prep_cases(prev, lang)
    if pc:
        if noun is not None:
            for c in pc:
                if c in noun.cases or (c in (NOM, ACC) and noun.cases & {GEN, NOM}):
                    return c
        return pc[0]
    return default


# units and currencies that may follow (or precede) a number
_UNITS = {
    "ru": {
        "%": "percent", "руб.": "rub", "руб": "rub", "р.": "rub", "₽": "rub", "коп.": "kop", "коп": "kop",
        "грн.": "uah", "грн": "uah", "₴": "uah", "$": "usd", "долл.": "usd", "€": "eur", "км": "km", "м": "m",
        "см": "cm", "мм": "mm", "кг": "kg", "г": "g", "гр.": "g", "т": "t", "л": "l", "ч": "h", "ч.": "h",
        "мин": "min", "мин.": "min", "сек": "s", "сек.": "s", "°c": "deg", "°": "deg",
        "тыс.": "thousand", "тыс": "thousand", "млн": "million", "млн.": "million", "млрд": "billion",
        "млрд.": "billion",
    },
    "uk": {
        "%": "percent", "руб.": "rub", "грн.": "uah", "грн": "uah", "₴": "uah", "коп.": "kop", "коп": "kop",
        "$": "usd", "дол.": "usd", "€": "eur", "км": "km", "м": "m", "см": "cm", "мм": "mm", "кг": "kg",
        "г": "g", "т": "t", "л": "l", "год": "h", "год.": "h", "хв": "min", "хв.": "min", "сек": "s",
        "°c": "deg", "°": "deg", "тис.": "thousand", "тис": "thousand", "млн": "million", "млн.": "million",
        "млрд": "billion", "млрд.": "billion",
    },
}  # fmt: skip
_SUBUNIT = {"rub": "kop", "uah": "kop", "usd": "cent", "eur": "cent"}
_PREFIX_CURRENCY = {"$": "usd", "€": "eur", "₽": "rub", "₴": "uah"}

_ABBREVIATIONS = {
    "ru": [
        (r"т\.\s?е\.", "то есть"), (r"т\.\s?д\.", "так далее"), (r"т\.\s?п\.", "тому подобное"),
        (r"т\.\s?к\.", "так как"), (r"т\.\s?н\.", "так называемый"), (r"в\s+т\.\s?ч\.", "в том числе"),
        (r"и\s+др\.", "и другие"), (r"и\s+пр\.", "и прочее"), (r"напр\.", "например"), (r"(?<!\d)(?<!\d\s)см\.", "смотри"),
        (r"ок\.(?=\s*\d)", "около"), (r"рис\.", "рисунок"), (r"стр\.(?=\s*\d)", "страница"),
        (r"гл\.(?=\s*\d)", "глава"), (r"им\.", "имени"), (r"проф\.", "профессор"), (r"акад\.", "академик"),
        (r"д\.(?=\s*\d)", "дом"), (r"кв\.(?=\s*\d)", "квартира"), (r"пр-т", "проспект"),
    ],
    "uk": [
        (r"т\.\s?зв\.", "так званий"), (r"т\.\s?д\.", "так далі"), (r"т\.\s?ін\.", "таке інше"),
        (r"т\.\s?п\.", "тому подібне"), (r"напр\.", "наприклад"), (r"див\.", "дивись"), (r"рис\.", "рисунок"),
        (r"с\.(?=\s*\d)", "сторінка"), (r"ім\.", "імені"), (r"проф\.", "професор"), (r"акад\.", "академік"),
        (r"буд\.(?=\s*\d)", "будинок"), (r"кв\.(?=\s*\d)", "квартира"),
    ],
}  # fmt: skip
# abbreviations whose form depends on a preceding preposition (place: "на ул." -> "на улице")
_PLACE = {
    "ru": [(r"ул\.", "улица", "улице"), (r"(?<!\d)(?<!\d\s)г\.(?=\s*[А-ЯЁ])", "город", "городе"), (r"пл\.", "площадь", "площади")],
    "uk": [(r"вул\.", "вулиця", "вулиці"), (r"(?<!\d)(?<!\d\s)м\.(?=\s*[А-ЯІЇЄҐ])", "місто", "місті"), (r"пл\.", "площа", "площі")],
}
_PLACE_PREPS = {"в", "во", "на", "по", "у"}

_ROMAN = {"I": 1, "V": 5, "X": 10, "L": 50, "C": 100}


def roman_to_int(s: str) -> int:
    total = 0
    for a, b in zip(s, s[1:] + " "):
        v = _ROMAN[a]
        total += -v if b != " " and _ROMAN[b] > v else v
    return total


_ORD_SUFFIX = {
    "ru": [
        (("ый", "ой", "ий", "й"), [(NOM, "m"), (ACC, "m"), (GEN, "f"), (DAT, "f"), (INS, "f"), (LOC, "f")]),
        (("ая", "ья", "я"), [(NOM, "f")]),
        (("ое", "ье", "е"), [(NOM, "n"), (ACC, "n"), (NOM, "pl"), (ACC, "pl")]),
        (("ого", "его", "го"), [(GEN, "m"), (GEN, "n"), (ACC, "m")]),
        (("ому", "ему", "му"), [(DAT, "m"), (DAT, "n")]),
        (("ыми", "ими", "ми"), [(INS, "pl")]),
        (("ым", "ом", "им", "ем", "м"), [(LOC, "m"), (LOC, "n"), (INS, "m"), (INS, "n"), (DAT, "pl")]),
        (("ую", "ю"), [(ACC, "f")]),
        (("ых", "их", "х"), [(GEN, "pl"), (LOC, "pl"), (ACC, "pl")]),
    ],
    "uk": [
        (("ий", "ій", "й"), [(NOM, "m"), (ACC, "m"), (DAT, "f"), (LOC, "f")]),
        (("ша", "га", "тя", "та", "ма", "а", "я"), [(NOM, "f")]),
        (("ге", "тє", "те", "ме", "е", "є"), [(NOM, "n"), (ACC, "n")]),
        (("ого", "го"), [(GEN, "m"), (GEN, "n"), (ACC, "m")]),
        (("ому", "му"), [(DAT, "m"), (LOC, "m"), (DAT, "n"), (LOC, "n")]),
        (("ими", "ми"), [(INS, "pl")]),
        (("им", "м"), [(INS, "m"), (INS, "n"), (DAT, "pl")]),
        (("ої", "ї"), [(GEN, "f")]),
        (("шу", "гу", "ту", "у"), [(ACC, "f")]),
        (("ою", "ю"), [(INS, "f")]),
        (("ті", "і"), [(NOM, "pl"), (ACC, "pl")]),
        (("их", "х"), [(GEN, "pl"), (LOC, "pl")]),
    ],
}  # fmt: skip


def _suffix_candidates(suffix: str, lang: str) -> list:
    for ends, cands in _ORD_SUFFIX["uk" if lang == "uk" else "ru"]:
        if suffix in ends:
            return cands
    return [(NOM, "m")]


def _pick(cands: list, prev: str, noun: Optional[NounInfo], lang: str) -> tuple:
    pool = list(cands)
    if noun is not None:
        g = "pl" if noun.plural else noun.gender
        if g:
            same = [c for c in pool if c[1] == g]
            pool = same or pool
        both = [c for c in pool if c[0] in noun.cases]
        pool = both or pool
    pc = _prep_cases(prev, lang)
    if pc:
        ranked = sorted(pool, key=lambda c: pc.index(c[0]) if c[0] in pc else 99)
        if ranked[0][0] in pc:
            return ranked[0]
    return pool[0]


def _keep_period(s: str, end: int) -> str:
    """An abbreviation that ended a sentence also ate its full stop: give it back."""
    rest = s[end:]
    if not rest.strip() or re.match(r"\s+[A-ZА-ЯЁІЇЄҐ]", rest):
        return "."
    return ""


class Normalizer:
    """``Normalizer("ru").expand("В 2024 г. цены выросли на 15%.")``."""

    def __init__(self, lang: str = "ru"):
        self.lang = "uk" if lang == "uk" else "ru"
        self.L = LANG[self.lang]
        self.units = _UNITS[self.lang]
        unit_keys = sorted(self.units, key=len, reverse=True)
        self._unit_re = "|".join(re.escape(u) for u in unit_keys)

    # -- helpers ---------------------------------------------------------------------------------
    def _noun(self, key: str) -> Noun:
        return self.L.nouns[key]

    def _unit_after(self, s: str, pos: int):
        """Unit or currency right after position ``pos`` -> (key, end) or (None, pos)."""
        m = re.match(r"[\s ]?(" + self._unit_re + r")(?![A-Za-zА-Яа-яЁёІіЇїЄєҐґ])", s[pos:])
        if not m:
            return None, pos
        return self.units[m.group(1).lower()], pos + m.end()

    def _number_words(self, n: int, case: str, gender: str) -> str:
        return cardinal(n, case, gender, self.lang)

    # -- passes ----------------------------------------------------------------------------------
    def expand(self, text: str) -> str:
        s = text
        s = re.sub(r"(?<=\d)[    ](?=\d{3}(?!\d))", "", s)  # 1 000 000 -> 1000000
        s = self._abbreviations(s)
        s = self._dates(s)
        s = self._times(s)
        s = self._year_ranges(s)
        s = self._roman(s)
        s = self._ordinals(s)
        s = self._years(s)
        s = self._day_month(s)
        s = self._numero(s)
        s = self._currency_prefix(s)
        s = self._numbers(s)
        s = self._bare_units(s)
        return re.sub(r"[  ]{2,}", " ", s)

    def _abbreviations(self, s: str) -> str:
        for pat, repl in _ABBREVIATIONS[self.lang]:
            s = re.sub(
                r"(?<![\w.])" + pat,
                lambda m, r=repl: r + _keep_period(m.string, m.end()),
                s,
                flags=re.IGNORECASE,
            )
        for pat, nom, loc in _PLACE[self.lang]:
            def place(m, nom=nom, loc=loc):
                return loc if _prev_word(m.string, m.start()) in _PLACE_PREPS else nom

            s = re.sub(r"(?<![\w.])" + pat, place, s)
        return s

    def _dates(self, s: str) -> str:
        nouns = r"г\.|года|году" if self.lang == "ru" else r"р\.|року|році"

        def repl(m):
            d, mo, y = int(m.group(1)), int(m.group(2)), m.group(3)
            if not (1 <= d <= 31 and 1 <= mo <= 12):
                return m.group(0)
            if len(y) == 2:
                y = ("20" if int(y) < 50 else "19") + y
            case = self._date_case(_prev_word(m.string, m.start()))
            tail = self._noun("year").form("sg", GEN)
            if m.group(4) and m.group(4).endswith("."):
                tail += _keep_period(m.string, m.end())
            return f"{ordinal(d, case, 'n', self.lang)} {self.L.months[mo - 1]} {ordinal(int(y), GEN, 'm', self.lang)} {tail}"

        return re.sub(
            r"(?<![\d.])(\d{1,2})\.(\d{1,2})\.(\d{4}|\d{2})(?![\d.]\d)(?:\s?(" + nouns + r")(?!\w))?", repl, s
        )

    def _date_case(self, prev: str) -> str:
        if prev in ("к", "ко"):
            return DAT
        if prev in ("на", "по"):
            return ACC
        return GEN

    def _times(self, s: str) -> str:
        def repl(m):
            h, mi = int(m.group(1)), m.group(2)
            if h > 24 or int(mi) > 59:
                return m.group(0)
            prev = _prev_word(m.string, m.start())
            pc = _prep_cases(prev, self.lang)
            if self.lang == "uk":
                case = {"о": LOC, "об": LOC, "по": LOC, "на": ACC}.get(prev, GEN if pc and GEN in pc else NOM)
                hour = ordinal(h, case, "f", self.lang) if h else "нуль"
                if mi == "00":
                    return hour
                mins = cardinal(int(mi), GEN if case == GEN else NOM, "f", self.lang)
                return f"{hour} {'нуль ' if mi[0] == '0' else ''}{mins}"
            case = pc[0] if pc and pc[0] in (GEN, DAT, INS) else NOM
            hour = cardinal(h, case, "m", self.lang)
            if mi == "00":
                return f"{hour} ноль-ноль"
            mins = cardinal(int(mi), case, "f", self.lang)
            return f"{hour} {'ноль ' if mi[0] == '0' else ''}{mins}"

        return re.sub(r"(?<![\d:])(\d{1,2}):(\d{2})(?![\d:])", repl, s)

    def _year_noun_case(self, word: str, prev: str) -> Optional[tuple]:
        """(case, number) from a written year noun or abbreviation."""
        w = word.lower()
        year = self._noun("year")
        for number in ("sg", "pl"):
            for c in CASES:
                if year.form(number, c) == w and c != ACC:
                    if number == "sg" and c == DAT and self.lang == "ru":
                        return (LOC if prev in ("в", "во") else DAT), number  # "году"
                    return c, number
        return None

    def _abbr_year_case(self, prev: str, before: str) -> str:
        pc = _prep_cases(prev, self.lang)
        if prev in ("в", "во", "у"):
            return LOC
        if pc:
            return pc[0] if pc[0] != ACC else ACC
        if re.search(r"(" + "|".join(self.L.months) + r")\s*$", before):
            return GEN
        return NOM

    def _year_ranges(self, s: str) -> str:
        abbr = r"гг\.|годах|годы|годов" if self.lang == "ru" else r"рр\.|роках|роки|років"

        def repl(m):
            a, b, noun = int(m.group(1)), int(m.group(2)), m.group(3)
            prev = _prev_word(m.string, m.start())
            if noun.endswith("."):
                case = LOC if prev in ("в", "во", "у") else (_prep_cases(prev, self.lang) or (NOM,))[0]
                noun_w = self._noun("year").form("pl", case)
                dot = _keep_period(m.string, m.end())
            else:
                found = self._year_noun_case(noun, prev)
                case = found[0] if found else NOM
                noun_w, dot = noun, ""
            return f"{ordinal(a, case, 'm', self.lang)} — {ordinal(b, case, 'm', self.lang)} {noun_w}{dot}"

        return re.sub(r"(?<!\d)(\d{3,4})\s*[-–—]\s*(\d{3,4})\s*(" + abbr + r")(?!\w)", repl, s)

    def _roman(self, s: str) -> str:
        if self.lang == "ru":
            nouns = r"век|века|веку|веком|веке|в\.|столетие|столетия|столетии"
        else:
            nouns = r"століття|століттю|століттям|столітті|ст\.|сторіччя"

        def repl(m):
            n = roman_to_int(m.group(1))
            noun = m.group(2)
            prev = _prev_word(m.string, m.start())
            century = self._noun("century")
            if noun.endswith("."):
                case = LOC if prev in ("в", "во", "у") else ((_prep_cases(prev, self.lang) or (NOM,))[0])
                word = century.form("sg", case) + _keep_period(m.string, m.end())
            else:
                case = NOM
                for c in (LOC, INS, DAT, GEN, NOM):
                    if century.form("sg", c) == noun.lower():
                        case = c
                        break
                if self.lang == "uk" and noun.lower() == "століття":
                    pc = _prep_cases(prev, self.lang)
                    case = GEN if pc and GEN in pc else NOM
                if self.lang == "ru" and noun.lower().startswith("столети"):
                    case = {"столетие": NOM, "столетия": GEN, "столетии": LOC}[noun.lower()]
                    return f"{ordinal(n, case, 'n', self.lang)} {noun}"
                word = noun
            return f"{ordinal(n, case, century.gender, self.lang)} {word}"

        return re.sub(r"\b([IVXLC]{1,7})\s+(" + nouns + r")(?!\w)", repl, s)

    def _ordinals(self, s: str) -> str:
        def repl(m):
            n, suffix = int(m.group(1)), m.group(2).lower()
            prev = _prev_word(m.string, m.start())
            nxt = _next_word(m.string, m.end())
            noun = noun_info(nxt, self.lang) if nxt else None
            if self.lang == "ru" and suffix in ("е", "х") and n % 10 == 0 and nxt.lower().startswith("год"):
                case = NOM if suffix == "е" else (GEN if prev not in ("в", "во") else LOC)
                return ordinal(n, case, "pl", self.lang)
            if self.lang == "ru" and n % 10 and (
                (suffix == "х" and 2 <= n % 10 <= 4) or suffix in ("ти", "ми", "мя", "ю", "и")
            ):  # "в 2-х томах", "5-ти": a cardinal with its ending written out
                pc = _prep_cases(prev, self.lang) or (GEN,)
                for c in pc + (GEN, LOC, INS, DAT):
                    if c != NOM and cardinal(n, c, "m", self.lang).endswith(suffix):
                        return cardinal(n, c, "m", self.lang)
            case, gender = _pick(_suffix_candidates(suffix, self.lang), prev, noun, self.lang)
            return ordinal(n, case, gender, self.lang)

        letters = r"[а-яёіїєґ]{1,3}"
        return re.sub(r"(?<![\d,.])(\d+)\s?-\s?(" + letters + r")(?![а-яёіїєґ])", repl, s, flags=re.IGNORECASE)

    def _years(self, s: str) -> str:
        if self.lang == "ru":
            nouns = r"г\.|год|года|году|годом"
        else:
            nouns = r"р\.|рік|року|році|роком"

        def repl(m):
            n, noun = int(m.group(1)), m.group(2)
            prev = _prev_word(m.string, m.start())
            if noun.endswith("."):
                case = self._abbr_year_case(prev, m.string[: m.start()])
                word = self._noun("year").form("sg", case) + _keep_period(m.string, m.end())
            else:
                found = self._year_noun_case(noun, prev)
                case = found[0] if found else NOM
                if case == ACC:
                    case = NOM
                word = noun
            return f"{ordinal(n, case, 'm', self.lang)} {word}"

        return re.sub(r"(?<![\d,.])(\d{3,4})\s?(" + nouns + r")(?![\w])", repl, s)

    def _day_month(self, s: str) -> str:
        months = "|".join(self.L.months)

        def repl(m):
            d = int(m.group(1))
            if not 1 <= d <= 31:
                return m.group(0)
            prev = _prev_word(m.string, m.start())
            return f"{ordinal(d, self._date_case(prev), 'n', self.lang)} {m.group(2)}"

        return re.sub(r"(?<![\d,.])(\d{1,2})\s+(" + months + r")(?!\w)", repl, s, flags=re.IGNORECASE)

    def _numero(self, s: str) -> str:
        word = self._noun("number").form("sg", NOM)
        return re.sub(r"№\s*", word + " ", s)

    def _currency_prefix(self, s: str) -> str:
        def repl(m):
            unit = _PREFIX_CURRENCY[m.group(1)]
            return f"{m.group(2)} {self._currency_sign(unit)}"

        return re.sub(r"([$€₽₴])\s?(\d+(?:[.,]\d+)?)", repl, s)

    def _currency_sign(self, unit: str) -> str:
        for k, v in self.units.items():
            if v == unit and not k[0].isalpha():
                return k
        return unit

    def _numbers(self, s: str) -> str:
        def repl(m):
            sign, whole, frac = m.group(1), m.group(2), m.group(3)
            start, end = m.start(), m.end()
            prev = _prev_word(m.string, start)
            unit, unit_end = self._unit_after(m.string, end)
            nxt = "" if unit else _next_word(m.string, end)
            noun = noun_info(nxt, self.lang) if nxt else None
            minus = (self.L.minus + " ") if sign else ""
            if len(whole) > 1 and whole.startswith("0") and not frac:
                return minus + digits(whole, self.lang)
            if len(whole) > 15:
                return minus + digits(whole, self.lang)
            n = int(whole)
            if frac and unit in _SUBUNIT and len(frac) == 2:
                case = _choose_case(prev, None, self.lang)
                main, sub = self._noun(unit), self._noun(_SUBUNIT[unit])
                cents = int(frac)
                words = f"{cardinal(n, case, main.gender, self.lang)} {count_form(main, n, case, self.lang)}"
                if cents:
                    words += f" {cardinal(cents, case, sub.gender, self.lang)} {count_form(sub, cents, case, self.lang)}"
                return _Replacement(minus + words + self._unit_tail(m.string, unit_end), unit_end)
            if frac:
                case = _choose_case(prev, noun, self.lang)
                words = decimal(whole, frac[:3], case, self.lang)
                if unit:
                    words += " " + self._noun(unit).form("sg", GEN) + self._unit_tail(m.string, unit_end)
                    return _Replacement(minus + words, unit_end)
                return minus + words
            if unit:
                case = _choose_case(prev, None, self.lang)
                noun_obj = self._noun(unit)
                words = f"{cardinal(n, case, noun_obj.gender, self.lang)} {count_form(noun_obj, n, case, self.lang)}"
                # "5 тыс. руб." -> "пять тысяч рублей": a unit after a scale word counts like after 5
                unit2, unit2_end = self._unit_after(m.string, unit_end)
                if unit in ("thousand", "million", "billion") and unit2:
                    n2 = self._noun(unit2)
                    words += " " + n2.form("pl", GEN)  # "тысяча" governs the genitive plural in every case
                    return _Replacement(minus + words + self._unit_tail(m.string, unit2_end), unit2_end)
                return _Replacement(minus + words + self._unit_tail(m.string, unit_end), unit_end)
            case = _choose_case(prev, noun, self.lang)
            gender = noun.gender if noun is not None and noun.gender else "m"
            if nxt and not _morph_on(self.lang):
                gender = _gender_from_ending(nxt.lower(), n, self.lang) or gender
            return minus + cardinal(n, case, gender, self.lang)

        out, pos = [], 0
        pattern = re.compile(r"(?<![\w.,])([-−](?=\d))?(\d+)(?:[.,](\d+))?(?!\d)")
        while True:
            m = pattern.search(s, pos)
            if not m:
                out.append(s[pos:])
                break
            r = repl(m)
            out.append(s[pos : m.start()])
            if isinstance(r, _Replacement):
                out.append(r.text)
                pos = r.end
            else:
                out.append(r)
                pos = m.end()
        return "".join(out)

    def _unit_tail(self, s: str, end: int) -> str:
        return "." if end > 0 and s[end - 1] == "." and _keep_period(s, end) else ""

    def _bare_units(self, s: str) -> str:
        """Scale abbreviations without a number before them: "млн" -> "миллионов"."""
        for key in ("thousand", "million", "billion"):
            for abbr, unit in self.units.items():
                if unit == key:
                    s = re.sub(
                        r"(?<![\w.])" + re.escape(abbr) + r"(?![\w])",
                        self._noun(key).form("pl", GEN),
                        s,
                    )
        return s


@dataclass
class _Replacement:
    text: str
    end: int


def expand(text: str, lang: str = "ru") -> str:
    """Numbers, dates, units and abbreviations of ``text`` in words (Russian or Ukrainian)."""
    return Normalizer(lang).expand(text)


def expand_auto(text: str, languages: Sequence[str] = ("ru", "uk"), default: str = "ru") -> str:
    from gsd.text.languages import detect_language

    lang = detect_language(text, languages) or default
    return expand(text, lang) if lang in ("ru", "uk") else text
