#!/usr/bin/env python
"""Stress report for a manifest: what the automatic tool missed or may have got wrong.

    python scripts/check_stress.py data/ru/balalaika/train.jsonl --out eval/stress_ru
    python scripts/check_stress.py data/own/train.jsonl --lexicon my_stress.tsv --out eval/stress_own

Writes to --out:
  report.md          summary in Russian: share of stressed words, problems by kind, homographs
  report.json        the same, machine-readable
  lexicon_todo.tsv   most frequent words without stress, "word<TAB>" per line: fill in the stressed form,
                     add to your lexicon (gsd.text.stress.Lexicon) and pass it as --lexicon to
                     prepare_manifest.py and synthesize.py
  homographs.tsv     every homograph occurrence with its text: listen to those records, fix the lexicon

A transcript without any '+' is counted as "not stressed" as a whole (the tool was not run).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

from _common import ROOT  # noqa: F401

from gsd.text.stress import HOMOGRAPHS, Lexicon, check_text, has_stress, plain, syllables

KINDS = {
    "missing": "нет ударения (2+ слога)",
    "multiple": "два ударения в слове",
    "misplaced": "«+» не перед гласной",
    "homograph": "омограф: проверить на слух",
}


def analyse(records, lexicon: Lexicon, top: int = 50, examples: int = 3) -> dict:
    stats = Counter()
    kinds = Counter()
    missing = Counter()
    homo = defaultdict(Counter)
    homo_rows = []
    bad_examples = defaultdict(list)
    for rec in records:
        text = str(rec.get("transcript", ""))
        lang = rec.get("language") or "ru"
        stats["records"] += 1
        if not has_stress(text):
            stats["unstressed_records"] += 1
        text = lexicon.apply(text)
        words = [w for w in text.split() if any(ch.isalpha() for ch in w)]
        stats["words"] += len(words)
        stats["polysyllabic"] += sum(syllables(w, lang) >= 2 for w in words)
        for issue in check_text(text, lang):
            kinds[issue.kind] += 1
            if issue.kind == "missing":
                missing[(lang, plain(issue.word).strip(".,!?;:«»\"()"))] += 1
            elif issue.kind == "homograph":
                homo[(lang, plain(issue.word))][issue.word.lower().strip(".,!?;:«»\"()")] += 1
                homo_rows.append((lang, plain(issue.word), rec.get("path", rec.get("id", "")), text))
            if len(bad_examples[issue.kind]) < examples and issue.kind != "homograph":
                bad_examples[issue.kind].append({"word": issue.word, "text": text})
    stressed = stats["polysyllabic"] - kinds["missing"]
    return {
        "records": stats["records"],
        "unstressed_records": stats["unstressed_records"],
        "words": stats["words"],
        "stressed_share": round(stressed / stats["polysyllabic"], 4) if stats["polysyllabic"] else None,
        "issues": dict(kinds),
        "examples": dict(bad_examples),
        "missing_top": [{"language": k[0], "word": k[1], "count": c} for k, c in missing.most_common(top)],
        "homographs": [
            {"language": k[0], "word": k[1], "count": sum(v.values()), "forms": dict(v),
             "variants": list(HOMOGRAPHS[k[0]][k[1]])}
            for k, v in sorted(homo.items(), key=lambda kv: -sum(kv[1].values()))
        ],
        "_homograph_rows": homo_rows,
    }


def write_report(rep: dict, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    rows = rep.pop("_homograph_rows")
    (out / "report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    with open(out / "homographs.tsv", "w", encoding="utf-8") as f:
        f.write("language\tword\trecord\ttext\n")
        for lang, word, path, text in rows:
            f.write(f"{lang}\t{word}\t{path}\t{text}\n")
    with open(out / "lexicon_todo.tsv", "w", encoding="utf-8") as f:
        f.write("# впишите ударную форму после табуляции: слово\tсл+ово\n")
        for m in rep["missing_top"]:
            f.write(f"{m['word']}\t\n")
    share = rep["stressed_share"]
    lines = [
        "# Ударения",
        "",
        f"- Записей: {rep['records']}, из них без единого «+»: {rep['unstressed_records']}",
        f"- Слов: {rep['words']}; слов из 2+ слогов с ударением: "
        + (f"{share * 100:.1f}%" if share is not None else "—"),
        "",
        "| Проблема | Сколько |",
        "|---|---|",
    ]
    lines += [f"| {KINDS[k]} | {v} |" for k, v in sorted(rep["issues"].items(), key=lambda kv: -kv[1])]
    if rep["homographs"]:
        lines += ["", "## Омографы", "", "| Слово | Сколько | Как размечено | Варианты |", "|---|---|---|---|"]
        for h in rep["homographs"]:
            forms = ", ".join(f"{k} ×{v}" for k, v in h["forms"].items())
            lines.append(f"| {h['word']} ({h['language']}) | {h['count']} | {forms} | {' / '.join(h['variants'])} |")
        lines += ["", "Каждое вхождение — в `homographs.tsv`: послушайте записи и закрепите формы в словаре."]
    if rep["missing_top"]:
        lines += ["", "## Чаще всего без ударения", ""]
        lines += [f"- {m['word']} ({m['language']}) ×{m['count']}" for m in rep["missing_top"][:20]]
        lines += ["", "Полный список — `lexicon_todo.tsv`: впишите формы и подайте файл как `--lexicon`."]
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("manifest", nargs="+", help="JSONL manifests with transcript (+ language)")
    ap.add_argument("--lexicon", default=None, help="your corrections, applied before checking")
    ap.add_argument("--out", required=True)
    ap.add_argument("--top", type=int, default=200, help="words without stress to list")
    ap.add_argument("--examples", type=int, default=3)
    args = ap.parse_args(argv)

    def records():
        for path in args.manifest:
            with open(path, encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        yield json.loads(line)

    rep = analyse(records(), Lexicon.load(args.lexicon), args.top, args.examples)
    write_report(rep, Path(args.out))
    print(json.dumps({k: rep[k] for k in ("records", "words", "stressed_share", "issues")}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
