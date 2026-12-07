from gsd.text.tokenizer import CharTokenizer, normalize_text


def test_normalisation_and_stress():
    assert normalize_text("За\u0301мок  «Старый»...") == "з+амок «старый»…"
    tok = CharTokenizer()
    enc = tok.encode("Мама мы+ла раму.")
    assert enc.words == ["мама", "мы+ла", "раму"]
    assert tok.decode(enc.ids) == "мама мы+ла раму."


def test_emphasis_and_word_ids():
    tok = CharTokenizer()
    enc = tok.encode("Я *очень* рад, кто-то пришёл")
    assert enc.words == ["я", "очень", "рад", "кто-то", "пришёл"]
    assert enc.emphasis == [0.0, 1.0, 0.0, 0.0, 0.0]
    assert len(enc.ids) == len(enc.word_ids)
    assert enc.word_ids[0] == 0 and enc.word_ids[1] == -1  # the space belongs to no word
    assert "*" not in tok.decode(enc.ids)


def test_hyphen_not_part_of_word_at_edges():
    tok = CharTokenizer()
    enc = tok.encode("слово - дело")
    assert enc.words == ["слово", "дело"]
