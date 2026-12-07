#!/usr/bin/env python
"""Registry of speech datasets for GSD (Russian and Ukrainian) + download helper.

    python scripts/data_registry.py list [--markdown]
    python scripts/data_registry.py info balalaika
    python scripts/data_registry.py download balalaika --out data/raw [--include "*.parquet"] [--lang-filter ru]
    python scripts/data_registry.py list --language uk

Licences below were checked during planning (December 2026) on the dataset cards / papers; entries
marked ``verified=False`` must be checked by you on the linked page before use. Everything here is
for personal, non-commercial training: NC licences allow that, ND/NC data must not be redistributed and
models trained on it should not be published.
Gated Hugging Face datasets need ``huggingface-cli login`` and accepting the terms on the website.
"""

from __future__ import annotations

import argparse
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

from _common import ROOT  # noqa: F401  (puts the package on sys.path)


@dataclass
class DatasetInfo:
    name: str
    title: str
    language: str
    size: str
    license: str
    verified: bool
    role: str
    links: list[str]
    source: dict = field(default_factory=dict)  # {"kind": "hf", "repo": ...} | {"kind": "manual", "how": ...}
    notes: str = ""


DATASETS: list[DatasetInfo] = [
    DatasetInfo(
        "balalaika", "Balalaika", "ru", ">2000 ч студийной речи; подмножества 100/500/1000 ч",
        "CC BY-NC-ND 4.0 (актуальная карточка; старая ревизия 1000H — CC BY-NC-SA 4.0)", True,
        "Основной русский TTS-корпус (Track A и B): пунктуация и ударения в разметке",
        ["https://huggingface.co/datasets/lab260/Balalaika", "https://arxiv.org/abs/2507.13563"],
        {"kind": "hf", "repo": "lab260/Balalaika"},
        "Некоммерческое использование, файлы не распространять. Подмножества лежат в отдельных репозиториях "
        "(например lab260/Balalaika500H, MTUCI/Balalaika1000H).",
    ),
    DatasetInfo(
        "balalaika_longform", "Balalaika-Longform", "ru", "длинные непрерывные записи (объём не проверен)",
        "проверить на карточке (лицензия — заявление загрузчика, не аудит прав)", False,
        "Длинная форма: дыхание, контекст между фразами, Speech Memory, continuity",
        ["https://arxiv.org/abs/2610.00658"],
        {"kind": "manual", "how": "Репозиторий lab260 на Hugging Face (имя уточнить по статье)."},
    ),
    DatasetInfo(
        "golos", "Golos (SberDevices)", "ru", "≈1240 ч (crowd + farfield)",
        "лицензия Sber: исследования и коммерция с атрибуцией и условиями — прочитать PDF в репозитории", False,
        "Разнообразие голосов и микрофонов: латентные ASR/спикер-модели, претрейн после фильтрации",
        ["https://github.com/sberdevices/golos", "https://huggingface.co/datasets/SberDevices/Golos"],
        {"kind": "manual", "how": "Ссылки на архивы — в README репозитория sberdevices/golos; манифесты NeMo-формата "
         "конвертировать: prepare_manifest.py --format nemo."},
    ),
    DatasetInfo(
        "dusha", "Dusha", "ru", "≈350 ч, >300 тыс. записей; эмоции: радость, грусть, злость, нейтраль",
        "открытая лицензия (в папке license репозитория golos) — проверить текст", False,
        "Эмоциональная вариативность; метки эмоций как наблюдаемые цели для состояния S_t",
        ["https://github.com/sberdevices/golos", "https://arxiv.org/abs/2212.12266"],
        {"kind": "manual", "how": "Ссылки на загрузку — в README (раздел Dusha) репозитория golos."},
    ),
    DatasetInfo(
        "ruslan", "RUSLAN", "ru", "31+ ч, один диктор (мужской голос)",
        "CC BY-NC-SA 4.0 (по статье)", True,
        "Однодикторный корпус: отладка конвейера, baseline, длинное чтение",
        ["https://arxiv.org/abs/1906.11645"],
        {"kind": "manual", "how": "Ссылка на загрузку указана в статье."},
    ),
    DatasetInfo(
        "openstt", "Russian Open Speech To Text (OpenSTT)", "ru", "≈20 000 ч, ≈16 млн фраз (много доменов, шум)",
        "некоммерческое использование с атрибуцией; коммерция — по договорённости с авторами", True,
        "Большой шумный ASR-корпус: латентный распознаватель и спикер-энкодер; TTS — только после чистки",
        ["https://learn.microsoft.com/en-us/azure/open-datasets/dataset-open-speech-text",
         "https://github.com/snakers4/open_stt"],
        {"kind": "manual", "how": "Инструкции по загрузке — в репозитории open_stt / на странице Azure Open Datasets."},
    ),
    DatasetInfo(
        "common_voice_ru", "Mozilla Common Voice (ru)", "ru", "зависит от версии; много дикторов, короткие фразы",
        "CC0; с октября 2025 загрузка только через Mozilla Data Collective (аккаунт + условия)", True,
        "Много голосов: Voice DNA, спикер-энкодер, проверка zero-shot",
        ["https://huggingface.co/datasets/mozilla-foundation/common_voice_17_0",
         "https://discourse.mozilla.org/t/common-voice-dataset-segments-now-available-on-mdc/149060"],
        {"kind": "manual", "how": "Mozilla Data Collective: создать аккаунт, принять условия, скачать сегмент ru; "
         "затем prepare_manifest.py --format tsv --audio-dir clips --text-column sentence --speaker-column client_id."},
    ),
    DatasetInfo(
        "yodas2_ru", "YODAS2 (русская часть)", "ru", "длинные записи 24 кГц; объём ru не проверен",
        "CC BY 3.0 (только видео YouTube с CC-лицензией)", True,
        "Спонтанная и диалоговая просодия, длинная форма; субтитры частично автоматические",
        ["https://huggingface.co/datasets/espnet/yodas2", "https://arxiv.org/abs/2406.00899"],
        {"kind": "hf", "repo": "espnet/yodas2", "lang_filter": "ru"},
    ),
    DatasetInfo(
        "emilia", "Emilia / Emilia-YODAS", "en, zh, de, fr, ja, ko (русского нет)",
        "101k ч (Emilia) + 114k ч (Emilia-YODAS)",
        "Emilia: CC BY-NC 4.0; Emilia-YODAS: CC BY 4.0; доступ по заявке (gated)", True,
        "Только многоязычный претрейн (опционально, Фаза 2)",
        ["https://huggingface.co/datasets/amphion/Emilia-Dataset", "https://arxiv.org/abs/2501.15907"],
        {"kind": "hf", "repo": "amphion/Emilia-Dataset"},
    ),
    DatasetInfo(
        "expresso", "Expresso", "en", "≈47 ч, 4 диктора: чтение (8 стилей) + импровизированные диалоги (26 стилей, стерео)",
        "CC BY-NC 4.0", True,
        "Full-Duplex: двухканальные диалоги (по каналу на актёра) — VAP, перебивания, backchannel; стили",
        ["https://speechbot.github.io/expresso", "https://arxiv.org/abs/2308.05725",
         "https://huggingface.co/datasets/ylacombe/expresso"],
        {"kind": "manual", "how": "Официальный архив со стерео-диалогами — по ссылке на speechbot.github.io/expresso; "
         "затем prepare_dialogs.py."},
    ),
    DatasetInfo(
        "hifitts2", "HiFiTTS-2 (англ., данные Pocket TTS)", "en", "LibriVox 44.1 кГц; Pocket TTS берёт 200–2000 ч",
        "проверить на карточке", False,
        "Только для воспроизведения рецепта Pocket TTS на английском (проверка Track A)",
        ["https://github.com/kyutai-labs/pocket-tts/tree/main/training"],
        {"kind": "manual", "how": "В репозитории pocket-tts: python -m training.scripts.prepare_data --hours 200"},
    ),
    # -- Ukrainian ----------------------------------------------------------------------------------
    DatasetInfo(
        "lada", "Ukrainian TTS: Lada", "uk", "≈10.6 ч принятых записей (+≈1 ч отбракованных), один женский голос, студия",
        "Apache 2.0 (карточка HF; архив также на Zenodo 7396774)", True,
        "Основной украинский TTS-корпус: чистое чтение, отладка украинской ветки, Track A для uk",
        ["https://huggingface.co/datasets/Yehor/ukrainian-tts-lada", "https://zenodo.org/records/7396774",
         "https://github.com/egorsmkv/ukrainian-tts-datasets"],
        {"kind": "hf", "repo": "Yehor/ukrainian-tts-lada"},
    ),
    DatasetInfo(
        "mykyta", "Ukrainian TTS: Mykyta", "uk", "1–10 тыс. фраз, один мужской голос",
        "Apache 2.0 (карточка HF)", True,
        "Второй студийный украинский голос (мужской): разнообразие тембров",
        ["https://huggingface.co/datasets/Yehor/ukrainian-tts-mykyta",
         "https://huggingface.co/datasets/speech-uk/opentts-mykyta"],
        {"kind": "hf", "repo": "Yehor/ukrainian-tts-mykyta"},
    ),
    DatasetInfo(
        "opentts_uk", "OpenTTS-UK (несколько голосов: kateryna, lada, ...)", "uk", "несколько голосов; объём проверить",
        "на HF не указана; репозиторий egorsmkv/ukrainian-tts-datasets указывает Apache 2.0 — проверить", False,
        "Дополнительные украинские голоса для Voice DNA",
        ["https://huggingface.co/datasets/Yehor/opentts-uk", "https://github.com/egorsmkv/ukrainian-tts-datasets"],
        {"kind": "hf", "repo": "Yehor/opentts-uk"},
    ),
    DatasetInfo(
        "mailabs_uk", "M-AILABS Speech Dataset: Ukrainian", "uk", "≈83 ч, 34 189 фраз, 6 дикторов (5 женских, 1 мужской), аудиокниги",
        "«M-AILABS License» — прочитать текст; украинское аудио предоставлено Nash Format и Gwara Media "
        "«только для машинного обучения»", False,
        "Длинное чтение книг: дыхание, continuity, Speech Memory; многодикторный претрейн uk",
        ["https://www.caito.de/2019/01/03/the-m-ailabs-speech-dataset/",
         "https://mfa-models.readthedocs.io/en/latest/corpus/M-AILABS%20Speech%20Dataset%20(Ukrainian).html"],
        {"kind": "manual", "how": "Архив uk_UK.tgz со страницы M-AILABS (ссылка caito.de/data/Training/stt_tts/uk_UK.tgz; "
         "доступность проверить); затем prepare_manifest.py --format ljspeech --input <распакованная папка>/by_book "
         "--language uk --speaker-prefix mailabs_."},
    ),
    DatasetInfo(
        "openstt_uk", "Open STT Ukrainian (speech-uk)", "uk", "100 тыс.–1 млн фраз (несколько доменов, в т.ч. VOA)",
        "CC BY 4.0 (карточка HF)", True,
        "Большой ASR-корпус: латентный распознаватель и спикер-энкодер для uk; TTS — только после чистки",
        ["https://huggingface.co/datasets/Yehor/openstt-uk"],
        {"kind": "hf", "repo": "Yehor/openstt-uk"},
    ),
    DatasetInfo(
        "common_voice_uk", "Mozilla Common Voice (uk)", "uk", "зависит от версии; много дикторов, короткие фразы",
        "CC0; загрузка через Mozilla Data Collective", True,
        "Много голосов: Voice DNA, спикер-энкодер, zero-shot на украинском",
        ["https://commonvoice.mozilla.org/uk/datasets"],
        {"kind": "manual", "how": "Mozilla Data Collective: сегмент uk; затем prepare_manifest.py --format tsv "
         "--audio-dir clips --text-column sentence --speaker-column client_id --language uk."},
    ),
    DatasetInfo(
        "fleurs_uk", "FLEURS (uk_ua)", "uk", "≈12 ч чтения предложений из Википедии на язык, несколько дикторов",
        "CC BY 4.0", True,
        "Тестовый набор: WER/CER и сходство голоса на украинском (не для обучения)",
        ["https://huggingface.co/datasets/google/fleurs"],
        {"kind": "hf", "repo": "google/fleurs", "lang_filter": "uk_ua"},
    ),
    DatasetInfo(
        "yodas2_uk", "YODAS2 (украинская часть)", "uk", "длинные записи 24 кГц; объём uk не проверен",
        "CC BY 3.0 (только видео YouTube с CC-лицензией)", True,
        "Спонтанная и диалоговая украинская просодия; субтитры частично автоматические",
        ["https://huggingface.co/datasets/espnet/yodas2", "https://arxiv.org/abs/2406.00899"],
        {"kind": "hf", "repo": "espnet/yodas2", "lang_filter": "uk"},
    ),
    # -- own -----------------------------------------------------------------------------------------
    DatasetInfo(
        "own_voice", "Собственные записи", "ru, uk", "цель 3–10 ч на язык (минимум 1 ч)", "ваши данные", True,
        "Voice DNA, повторы одного текста (распределение вариативности), дыхание, стили; один голос на двух языках",
        [], {"kind": "manual", "how": "python scripts/record_voice.py --speaker me --out data/own "
             "(украинский: --prompts prompts/uk_phonetic.txt --language uk --out data/own_uk)"},
    ),
    DatasetInfo(
        "own_dialogs", "Собственные диалоги (два микрофона)", "ru, uk", "цель 5–20 ч", "ваши данные (+ согласие собеседника)", True,
        "Full-Duplex: перебивания, поддакивания, паузы, перекрытия (в т.ч. смешанные ru/uk разговоры)",
        [], {"kind": "manual", "how": "Записать стерео (канал на человека) и выполнить scripts/prepare_dialogs.py"},
    ),
]

BY_NAME = {d.name: d for d in DATASETS}


def _speaks(d: DatasetInfo, language: str | None) -> bool:
    return language is None or language in [x.strip() for x in re.split(r"[,(]", d.language)]


def print_table(markdown: bool = False, language: str | None = None) -> None:
    rows = [d for d in DATASETS if _speaks(d, language)]
    if markdown:
        print("| Датасет | Язык | Объём | Лицензия | Роль | Ссылки |")
        print("|---|---|---|---|---|---|")
        for d in rows:
            lic = d.license + ("" if d.verified else " ⚠️")
            links = ", ".join(f"[{i + 1}]({u})" for i, u in enumerate(d.links)) or "—"
            print(f"| {d.title} | {d.language} | {d.size} | {lic} | {d.role} | {links} |")
        return
    for d in rows:
        flag = "" if d.verified else "  [лицензию проверить]"
        print(f"{d.name:20s} {d.language:6s} {d.title}{flag}\n{'':27s}{d.size}\n{'':27s}{d.license}")


def print_info(d: DatasetInfo) -> None:
    print(f"{d.title} ({d.name})\n  язык: {d.language}\n  объём: {d.size}\n  лицензия: {d.license}"
          f"{'' if d.verified else ' — ПРОВЕРИТЬ'}\n  роль: {d.role}")
    for u in d.links:
        print(f"  ссылка: {u}")
    if d.source.get("kind") == "manual":
        print(f"  загрузка: {d.source['how']}")
    elif d.source.get("kind") == "hf":
        print(f"  загрузка: python scripts/data_registry.py download {d.name} --out data/raw")
    if d.notes:
        print(f"  примечание: {d.notes}")


def _lang_files(repo: str, lang: str) -> list[str]:
    """Files of a HF dataset repo whose path has a segment like 'ru', 'ru000', 'ru_...'."""
    from huggingface_hub import list_repo_files

    pat = re.compile(rf"(^|/){re.escape(lang)}(\d+|[_-][^/]*)?(/|\.|$)")
    return [f for f in list_repo_files(repo, repo_type="dataset") if pat.search(f) or f.lower() == "readme.md"]


def download(d: DatasetInfo, out: Path, include: list[str], lang_filter: str | None, revision: str | None) -> None:
    if d.source.get("kind") != "hf":
        print(f"{d.title}: автоматическая загрузка не предусмотрена.\n  {d.source.get('how', '')}")
        for u in d.links:
            print(f"  {u}")
        return
    from huggingface_hub import hf_hub_download, snapshot_download

    target = out / d.name
    lang = lang_filter or d.source.get("lang_filter")
    print(f"Загрузка {d.source['repo']} -> {target}\n  лицензия: {d.license}")
    if lang and not include:
        files = _lang_files(d.source["repo"], lang)
        print(f"  файлов для языка '{lang}': {len(files)}")
        for i, f in enumerate(files):
            hf_hub_download(d.source["repo"], f, repo_type="dataset", local_dir=str(target), revision=revision)
            print(f"\r  {i + 1}/{len(files)}", end="", flush=True)
        print()
        return
    snapshot_download(d.source["repo"], repo_type="dataset", local_dir=str(target),
                      allow_patterns=include or None, revision=revision)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("list")
    p.add_argument("--markdown", action="store_true")
    p.add_argument("--language", default=None, help="only datasets of this language (ru, uk, en)")
    p = sub.add_parser("info")
    p.add_argument("name", choices=sorted(BY_NAME))
    p = sub.add_parser("download")
    p.add_argument("name", choices=sorted(BY_NAME))
    p.add_argument("--out", default="data/raw")
    p.add_argument("--include", nargs="*", default=[], help="glob patterns (huggingface_hub allow_patterns)")
    p.add_argument("--lang-filter", default=None, help="keep only files of this language (e.g. ru)")
    p.add_argument("--revision", default=None)
    args = ap.parse_args(argv)
    if args.cmd == "list":
        print_table(args.markdown, args.language)
    elif args.cmd == "info":
        print_info(BY_NAME[args.name])
    else:
        download(BY_NAME[args.name], Path(args.out), args.include, args.lang_filter, args.revision)
    return 0


if __name__ == "__main__":
    sys.exit(main())
