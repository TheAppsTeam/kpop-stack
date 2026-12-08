"""Russian/Ukrainian normalisation: numbers, dates, units, abbreviations -> words."""

import pytest

from gsd.text import numbers as N


@pytest.fixture(params=[True, False], ids=["morph", "endings"])
def morph(request, monkeypatch):
    if request.param and N._analyzer("ru") is None:
        pytest.skip("pymorphy3 not installed")
    monkeypatch.setattr(N, "USE_MORPH", request.param)
    return request.param


def test_cardinal_tables():
    assert N.cardinal(0) == "ноль"
    assert N.cardinal(21, "gen", "f") == "двадцати одной"
    assert N.cardinal(5, "ins") == "пятью"
    assert N.cardinal(1_000_000) == "миллион"
    assert N.cardinal(2_345_001) == "два миллиона триста сорок пять тысяч один"
    assert N.cardinal(2000, lang="uk") == "дві тисячі"
    assert N.cardinal(5000, lang="uk") == "п'ять тисяч"
    assert N.cardinal(8, "ins", lang="uk") == "вісьма"
    assert N.cardinal(-3) == "минус три"


def test_ordinal_tables():
    assert N.ordinal(2024, "loc") == "две тысячи двадцать четвёртом"
    assert N.ordinal(2000) == "двухтысячный"
    assert N.ordinal(1900, "loc") == "тысяча девятисотом"
    assert N.ordinal(3, "gen", "f") == "третьей"
    assert N.ordinal(40) == "сороковой"
    assert N.ordinal(21, "loc", "f", "uk") == "двадцять першій"
    assert N.ordinal(3, "nom", "n", "uk") == "третє"
    assert N.ordinal(2000, lang="uk") == "двохтисячний"


def test_count_agreement():
    rub = N.LANG["ru"].nouns["rub"]
    assert [N.count_form(rub, n, "nom") for n in (1, 2, 5, 11, 21, 22)] == [
        "рубль", "рубля", "рублей", "рублей", "рубль", "рубля"]
    uah = N.LANG["uk"].nouns["uah"]
    assert [N.count_form(uah, n, "nom", "uk") for n in (1, 2, 5)] == ["гривня", "гривні", "гривень"]


@pytest.mark.parametrize("src,dst", [
    ("У меня 2 книги и 1 ручка, а у него 5 книг.", "У меня две книги и одна ручка, а у него пять книг."),
    ("До 5 книг, к 3 часам, с 5 друзьями.", "До пяти книг, к трём часам, с пятью друзьями."),
    ("В 2024 году цены выросли на 15%.", "В две тысячи двадцать четвёртом году цены выросли на пятнадцать процентов."),
    ("Он родился 5 мая 1985 г. Потом переехал.",
     "Он родился пятого мая тысяча девятьсот восемьдесят пятого года. Потом переехал."),
    ("Цена 5,99 руб.", "Цена пять рублей девяносто девять копеек."),
    ("Длина 3,5 км", "Длина три целых пять десятых километра"),
    ("На 2-м этаже, в 2-х томах, 90-е годы.", "На втором этаже, в двух томах, девяностые годы."),
    ("В XX веке, т.е. давно и т. д.", "В двадцатом веке, то есть давно и так далее."),
    ("Встреча 12.05.2024 в 10:30.", "Встреча двенадцатого мая две тысячи двадцать четвёртого года в десять тридцать."),
    ("$5 и 1 000 000 рублей", "пять долларов и миллион рублей"),
    ("Код 007, -5 градусов", "Код ноль ноль семь, минус пять градусов"),
    ("на ул. Ленина, д. 5", "на улице Ленина, дом пять"),
])
def test_expand_ru(src, dst, morph):
    assert N.expand(src, "ru") == dst


@pytest.mark.parametrize("src,dst", [
    ("У мене 2 книги і 5 гривень, 21 гривня.", "У мене дві книги і п'ять гривень, двадцять одна гривня."),
    ("О 10:30 і до 12:00.", "О десятій тридцять і до дванадцятої."),
    ("У 2024 році ціни зросли на 15%.", "У дві тисячі двадцять четвертому році ціни зросли на п'ятнадцять відсотків."),
    ("З 12 травня, 01.09.2023", "З дванадцятого травня, першого вересня дві тисячі двадцять третього року"),
    ("У XXI ст. на вул. Шевченка", "У двадцять першому столітті на вулиці Шевченка"),
    ("На 3-му поверсі, 5-та книга", "На третьому поверсі, п'ята книга"),
    ("2 тис. грн і 5,99 грн", "дві тисячі гривень і п'ять гривень дев'яносто дев'ять копійок"),
])
def test_expand_uk(src, dst, morph):
    if not morph and "2 книги" in src:
        pytest.skip("gender after 2-4 in Ukrainian needs the dictionary (дві книги / два столи)")
    assert N.expand(src, "uk") == dst


def test_no_numbers_untouched():
    text = "Мука и замок: ничего числового, правда?"
    assert N.expand(text) == text
