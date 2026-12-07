#!/usr/bin/env python
"""Registry of pretrained models GSD builds on or compares against + download helper.

    python scripts/model_registry.py list [--markdown]
    python scripts/model_registry.py info pocket_tts
    python scripts/model_registry.py download wav2vec2_ru --out models/

Roles: codec = latent space GSD models; align/asr = data preparation and evaluation; reference =
architecture GSD borrows from; baseline = what GSD is compared with; thinker = text brain for live mode.
Licences marked ``verified=False`` were not confirmed during planning: read the linked card first.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass, field
from pathlib import Path

from _common import ROOT  # noqa: F401


@dataclass
class ModelInfo:
    name: str
    title: str
    role: str
    license: str
    verified: bool
    links: list[str]
    hf_repo: str = ""
    install: str = ""
    notes: str = ""
    tags: list[str] = field(default_factory=list)


MODELS: list[ModelInfo] = [
    ModelInfo(
        "pocket_tts", "Kyutai Pocket TTS (~100M, CPU, 6 языков без русского)",
        "codec + baseline: Mimi-VAE латенты (32 × 12.5 Гц, 24 кГц), Track A — дообучение на русский",
        "код MIT; веса — CC BY 4.0 по зеркалам на HF (проверить карточку); голоса — по своим карточкам", False,
        ["https://github.com/kyutai-labs/pocket-tts", "https://huggingface.co/kyutai/pocket-tts",
         "https://arxiv.org/abs/2509.06926"],
        install="pip install pocket-tts  # обучение: git clone репозитория (папка training/)",
        tags=["codec", "baseline"],
    ),
    ModelInfo(
        "moshi", "Kyutai Moshi + Mimi", "reference: full-duplex (два аудиопотока + inner monologue), кодек Mimi",
        "проверить (у кода и весов разные лицензии)", False,
        ["https://github.com/kyutai-labs/moshi", "https://arxiv.org/abs/2410.00037"], tags=["reference"],
    ),
    ModelInfo(
        "csm", "Sesame CSM", "reference: речь, обусловленная историей диалога (контекст реплик и их звучания)",
        "проверить", False, ["https://github.com/SesameAILabs/csm"], tags=["reference"],
    ),
    ModelInfo(
        "styletts2", "StyleTTS 2", "reference: стиль как латент, диффузия стиля, адверсариальное обучение",
        "проверить (код)", False, ["https://github.com/yl4579/StyleTTS2", "https://arxiv.org/abs/2306.07691"],
        tags=["reference"],
    ),
    ModelInfo(
        "vits", "VITS", "reference: VAE + normalizing flow + стохастический предсказатель длительностей",
        "проверить (код)", False, ["https://github.com/jaywalnut310/vits", "https://arxiv.org/abs/2106.06103"],
        tags=["reference"],
    ),
    ModelInfo(
        "sparc", "SPARC (Speech Articulatory Coding, UC Berkeley)",
        "artic: артикуляторные траектории (EMA) + F0 + громкость из речи — цели Coarticulation Engine",
        "проверить в репозитории", False,
        ["https://github.com/Berkeley-Speech-Group/Speech-Articulatory-Coding", "https://arxiv.org/abs/2406.12998",
         "https://pypi.org/project/speech-articulatory-coding/"],
        install="pip install speech-articulatory-coding  # PyPI ссылается на github.com/cheoljun95 — сверить с репозиторием Berkeley",
        notes="Пример из PyPI: load_model('en', device='cpu'). Модель английская: на русском проверить качество инверсии.",
        tags=["artic"],
    ),
    ModelInfo(
        "ddsp_artic", "Articulatory DDSP vocoder", "reference: синтез из EMA+F0+громкости (0.4M параметров)",
        "проверить", False, ["https://arxiv.org/abs/2409.02451"],
        notes="Код и примеры — по ссылке tinyurl.com/ddsp-vocoder из статьи.", tags=["reference", "artic"],
    ),
    ModelInfo(
        "gigaam_v3", "GigaAM v3 (Sber)", "asr: русский ASR для WER/CER и расшифровки своих записей",
        "MIT (по карточке HF)", True,
        ["https://huggingface.co/ai-sage/GigaAM-v3", "https://github.com/salute-developers/GigaAM"],
        hf_repo="ai-sage/GigaAM-v3", install="pip install gigaam  # или из github salute-developers/GigaAM",
        tags=["asr"],
    ),
    ModelInfo(
        "t_one", "T-one (T-Bank)", "asr: потоковый русский ASR (телефония) — listen() в Live-режиме",
        "Apache 2.0", True, ["https://huggingface.co/t-tech/T-one", "https://github.com/voicekit-team/T-one"],
        hf_repo="t-tech/T-one", tags=["asr", "live"],
    ),
    ModelInfo(
        "wav2vec2_ru", "wav2vec2-large-xlsr-53-russian", "align: CTC forced alignment слов (scripts/align.py)",
        "проверить карточку", False, ["https://huggingface.co/jonatasgrosman/wav2vec2-large-xlsr-53-russian"],
        hf_repo="jonatasgrosman/wav2vec2-large-xlsr-53-russian", tags=["align"],
    ),
    ModelInfo(
        "ruaccent", "RUAccent", "text: ударения (+) и снятие омографии в русском тексте",
        "не подтверждена — проверить LICENSE", False,
        ["https://github.com/Den4ikAI/ruaccent", "https://aclanthology.org/2025.coling-main.444"],
        install="pip install ruaccent", tags=["text"],
    ),
    ModelInfo(
        "vap", "Voice Activity Projection", "reference/teacher: предсказание смены реплик (turn-taking)",
        "проверить", False,
        ["https://github.com/ErikEkstedt/VoiceActivityProjection", "https://arxiv.org/abs/2401.04868"],
        tags=["reference", "duplex"],
    ),
    ModelInfo(
        "qwen3_omni", "Qwen3-Omni-30B-A3B-Instruct", "thinker: «мозг» Live-режима (понимание и ответ; речь вкл. русский)",
        "Apache 2.0", True,
        ["https://huggingface.co/Qwen/Qwen3-Omni-30B-A3B-Instruct", "https://github.com/QwenLM/Qwen3-Omni",
         "https://arxiv.org/abs/2509.17765"],
        hf_repo="Qwen/Qwen3-Omni-30B-A3B-Instruct", tags=["thinker"],
        notes="Большая модель (MoE 30B, 3B активных): для одной GPU нужен квантованный вариант. "
              "Схема thinker–talker на такте 80 мс: arXiv 2611.14774.",
    ),
    ModelInfo(
        "chatterbox_ml", "Chatterbox Multilingual (Resemble AI, 0.5B)",
        "baseline + синтетические собеседники для диалоговых данных (поддерживает русский)",
        "MIT (по карточке HF)", True, ["https://huggingface.co/ResembleAI/chatterbox"],
        hf_repo="ResembleAI/chatterbox", install="pip install chatterbox-tts", tags=["baseline"],
    ),
    ModelInfo(
        "espeech", "ESpeech-TTS-1 (F5-TTS, русский)", "baseline: русский TTS", "Apache 2.0 (по карточке)", True,
        ["https://huggingface.co/ESpeech/ESpeech-TTS-1_SFT-256K"], hf_repo="ESpeech/ESpeech-TTS-1_SFT-256K",
        tags=["baseline"],
    ),
    ModelInfo(
        "f5_tts_ru", "F5-TTS-Russian", "baseline: русский TTS", "CC BY-NC-SA 4.0", True,
        ["https://huggingface.co/hotstone228/F5-TTS-Russian"], hf_repo="hotstone228/F5-TTS-Russian", tags=["baseline"],
    ),
    ModelInfo(
        "vibevoice", "Microsoft VibeVoice", "reference: непрерывные токенайзеры 7.5 Гц + next-token diffusion",
        "TTS-код удалён из официального репозитория (ASR и Realtime-0.5B остаются)", True,
        ["https://github.com/microsoft/VibeVoice"], tags=["reference"],
    ),
]

BY_NAME = {m.name: m for m in MODELS}


def print_table(markdown: bool = False) -> None:
    if markdown:
        print("| Модель | Роль | Лицензия | Ссылки |")
        print("|---|---|---|---|")
        for m in MODELS:
            lic = m.license + ("" if m.verified else " ⚠️")
            links = ", ".join(f"[{i + 1}]({u})" for i, u in enumerate(m.links))
            print(f"| {m.title} | {m.role} | {lic} | {links} |")
        return
    for m in MODELS:
        flag = "" if m.verified else "  [лицензию проверить]"
        print(f"{m.name:14s} {m.title}{flag}\n{'':15s}{m.role}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("list")
    p.add_argument("--markdown", action="store_true")
    p = sub.add_parser("info")
    p.add_argument("name", choices=sorted(BY_NAME))
    p = sub.add_parser("download")
    p.add_argument("name", choices=sorted(BY_NAME))
    p.add_argument("--out", default="models")
    args = ap.parse_args(argv)
    if args.cmd == "list":
        print_table(args.markdown)
        return 0
    m = BY_NAME[args.name]
    if args.cmd == "info":
        print(f"{m.title} ({m.name})\n  роль: {m.role}\n  лицензия: {m.license}{'' if m.verified else ' — ПРОВЕРИТЬ'}")
        for u in m.links:
            print(f"  ссылка: {u}")
        if m.install:
            print(f"  установка: {m.install}")
        if m.notes:
            print(f"  примечание: {m.notes}")
        return 0
    if not m.hf_repo:
        print(f"{m.title}: нет репозитория весов для загрузки.")
        if m.install:
            print(f"  установка: {m.install}")
        for u in m.links:
            print(f"  {u}")
        return 0
    from huggingface_hub import snapshot_download

    target = Path(args.out) / m.name
    print(f"Загрузка {m.hf_repo} -> {target}\n  лицензия: {m.license}")
    snapshot_download(m.hf_repo, local_dir=str(target))
    return 0


if __name__ == "__main__":
    sys.exit(main())
