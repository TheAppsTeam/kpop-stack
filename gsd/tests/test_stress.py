"""Stress marks: checks, homographs, lexicon, manifest report."""

import json

from gsd.text.stress import Lexicon, Stresser, check_text, check_word, stress_to_plus


def test_check_word():
    assert check_word("прив+ет") is None
    assert check_word("привет") == "missing"
    assert check_word("дом") is None  # one syllable
    assert check_word("ёлка") is None  # ё is stressed
    assert check_word("пр+ив+ет") == "multiple"
    assert check_word("при+вет") == "misplaced"
    assert check_word("прив+іт", "uk") is None
    assert check_word("приві́т", "uk") is None  # combining acute is accepted


def test_check_text_homographs():
    issues = check_text("Старый з+амок и мука.", "ru")
    kinds = [(i.word, i.kind) for i in issues]
    assert ("з+амок", "homograph") in kinds and ("мука", "homograph") in kinds and ("мука", "missing") in kinds
    assert any(i.kind == "homograph" and i.word == "обід" for i in check_text("Час на обід", "uk"))


def test_lexicon(tmp_path):
    path = tmp_path / "lex.tsv"
    path.write_text("# мои ударения\nсорока\tсор+ока\nв замке\tв зам+ке\nКиев\tК+иев\n", encoding="utf-8")
    lex = Lexicon.load(path)
    assert len(lex) == 3
    assert lex.apply("Сорока села, сорок+а лет") == "Сор+ока села, сор+ока лет"
    assert lex.apply("Ключ в з+амке и в замке.") == "Ключ в зам+ке и в зам+ке."
    assert lex.apply("В киев, в Киев") == "В к+иев, в К+иев"  # exact forms: "Киева" needs its own line
    st = Stresser("none", lex)
    assert st.apply("Сорока́", "ru") == "Сор+ока"
    assert stress_to_plus("приве́т") == "прив+ет"



def test_check_stress_report(tmp_path):
    import importlib
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    check_stress = importlib.import_module("check_stress")
    man = tmp_path / "m.jsonl"
    recs = [{"transcript": "Стар+ый з+амок стоит.", "language": "ru"},
            {"transcript": "Мук+а и сахар.", "language": "ru"},
            {"transcript": "Добр+ий д+ень, сорока.", "language": "uk"}]
    man.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in recs), encoding="utf-8")
    out = tmp_path / "rep"
    assert check_stress.main([str(man), "--out", str(out)]) == 0
    rep = json.loads((out / "report.json").read_text(encoding="utf-8"))
    assert rep["records"] == 3 and rep["issues"]["homograph"] == 3
    todo = (out / "lexicon_todo.tsv").read_text(encoding="utf-8")
    assert "стоит\t" in todo and "сахар\t" in todo
    assert "з+амок" in (out / "report.md").read_text(encoding="utf-8")
