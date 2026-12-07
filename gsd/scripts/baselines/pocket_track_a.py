#!/usr/bin/env python
"""Track A: a Russian (or Ukrainian) Pocket TTS with the official training code (baseline + shared latent space).

GSD (track B) models the same Mimi-VAE latents, so both tracks share data preparation, latents and
decoder, and can be compared 1:1 on the same test set.

    # 0. clone the training code:  git clone https://github.com/kyutai-labs/pocket-tts ../pocket-tts
    python scripts/baselines/pocket_track_a.py commands --pocket-repo ../pocket-tts --data data/ru
    python scripts/baselines/pocket_track_a.py commands --pocket-repo ../pocket-tts --data data/uk/lada --language uk
    python scripts/baselines/pocket_track_a.py tokenizer --manifest data/ru/train.jsonl --out data/ru/tokenizer
    python scripts/baselines/pocket_track_a.py config --pocket-repo ../pocket-tts --data data/ru \
        --tokenizer data/ru/tokenizer.model --out configs/pocket_ru.yaml --batch-size 16 --grad-accum 4
    python scripts/baselines/pocket_track_a.py generate --config <yaml> --voice me.wav --text "Привет!"
    python scripts/baselines/pocket_track_a.py generate --config <yaml> --voice me.wav \
        --text-file eval/gsd/texts.txt --renditions 4 --out eval/pocket_wavs      # then scripts/evaluate_wavs.py

Facts used (training/README.md and training/configs of kyutai-labs/pocket-tts, read Dec 2026):
``finetune_language.yaml`` starts from the pretrained 24-layer English model and re-initialises the text
embedding for a new tokenizer (on Czech it reached the WER of a scratch run ~2.5x sooner); default
batch 64 wants ~56 GB, ``batch_size: 16`` + ``grad_accum_steps: 4`` fits ~16 GB; the tokenizer is a
sentencepiece unigram model with 4000 pieces (``train_tokenizer.py``); the default aligner is English
(``facebook/wav2vec2-base-960h``) — use a Russian CTC model for Russian.

Pocket TTS has no language condition: Track A is one model per language (its own tokenizer). For
Ukrainian, align with ``scripts/align.py --language uk`` (w2v-BERT 2.0 CTC; whether the official
``align_data.py`` loads w2v-BERT models was not checked — it was written for wav2vec2).
"""

from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys
import tempfile
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common import ROOT  # noqa: E402,F401

RU_ALIGNER = "jonatasgrosman/wav2vec2-large-xlsr-53-russian"


def cmd_commands(args) -> None:
    repo, data = Path(args.pocket_repo).resolve(), Path(args.data).resolve()
    tok = data / "tokenizer"
    lang = args.language
    if lang == "ru":
        align = (f"cd {repo} && python -m training.scripts.align_data {data}/train.jsonl {data}/train_aligned.jsonl "
                 f"--model {RU_ALIGNER} --device cuda\n   (или: python scripts/align.py {data}/train.jsonl "
                 f"{data}/train_aligned.jsonl)")
    else:
        align = (f"python scripts/align.py {data}/train.jsonl {data}/train_aligned.jsonl --language {lang} --device cuda"
                 f"\n   python scripts/align.py {data}/valid.jsonl {data}/valid_aligned.jsonl --language {lang} --device cuda")
    steps = [
        ("Сырые манифесты (формат Pocket TTS)",
         f"python scripts/prepare_manifest.py --format <pairs|nemo|tsv|parquet|ljspeech> --input <корпус> "
         f"--language {lang} --stress auto --out {data}"),
        (f"Выравнивание слов (CTC-модель для '{lang}')", align),
        ("Токенизатор", f"cd {repo} && python -m training.scripts.train_tokenizer {tok} {data}/train.jsonl"
                        f"\n   (затем python -m training.scripts.convert_tokenizer {tok}.model — как печатает скрипт)"),
        ("Конфиг дообучения на язык",
         f"python scripts/baselines/pocket_track_a.py config --pocket-repo {repo} --data {data} "
         f"--tokenizer {tok}.model --out {data}/pocket_{lang}.yaml --run-dir runs/pocket_{lang}"),
        ("Латенты Mimi (общие для Track A и B)",
         f"cd {repo} && python -m training.scripts.precompute_latents {data}/pocket_{lang}.yaml"),
        ("Обучение", f"cd {repo} && python training/train.py {data}/pocket_{lang}.yaml"),
        ("Дистилляция 24 -> 6 слоёв (по рецепту depth_distill.yaml)", f"cd {repo} && см. training/README.md"),
        ("Синтез", "pocket-tts generate --config <yaml модели> --voice <ваш.wav> --text \"Привет!\""),
        ("GSD на тех же латентах",
         f"python scripts/extract_features.py {data}/train_aligned_latents.jsonl --out {data}/gsd --name train "
         f"--skip-latents --latents-root {repo}\n"
         f"   python scripts/extract_features.py {data}/valid_aligned.jsonl --out {data}/gsd --name valid "
         f"--codec pocket:english   # valid: Mimi of the base model the fine-tune started from"),
    ]
    for i, (title, cmd) in enumerate(steps, 1):
        print(f"{i}. {title}\n   {cmd}\n")


def cmd_tokenizer(args) -> None:
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if args.pocket_repo:  # the official script (identical settings guaranteed)
        cmd = [sys.executable, "-m", "training.scripts.train_tokenizer", str(out.resolve()),
               *[str(Path(m).resolve()) for m in args.manifest], "--vocab-size", str(args.vocab_size)]
        print(" ".join(map(shlex.quote, cmd)))
        subprocess.run(cmd, cwd=args.pocket_repo, check=True)
        return
    import sentencepiece as spm

    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8") as tmp:
        for m in args.manifest:
            with open(m, encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        tmp.write(json.loads(line).get("transcript", "").strip() + "\n")
    # same settings as Pocket TTS train_tokenizer.py: unigram, coverage 0.9995, pad id 3, byte fallback,
    # identity normalisation
    spm.SentencePieceTrainer.train(
        input=tmp.name, model_prefix=str(out), vocab_size=args.vocab_size, model_type="unigram",
        character_coverage=0.9995, pad_id=3, byte_fallback=True, normalization_rule_name="identity",
    )
    print(f"{out}.model / {out}.vocab — для Pocket TTS выполните convert_tokenizer из его репозитория;"
          f" для GSD: data.tokenizer={out}.model")


def _set_keys(node, values: dict, found: set) -> None:
    if isinstance(node, dict):
        for k in list(node):
            leaf = k.split(".")[-1]
            if leaf in values:
                node[k] = values[leaf]
                found.add(leaf)
            else:
                _set_keys(node[k], values, found)
    elif isinstance(node, list):
        for v in node:
            _set_keys(v, values, found)


def cmd_config(args) -> None:
    src = Path(args.pocket_repo) / "training" / "configs" / "finetune_language.yaml"
    cfg = yaml.safe_load(src.read_text(encoding="utf-8"))
    data = Path(args.data).resolve()
    values = {
        "train_jsonl": str(data / "train_aligned.jsonl"),
        "valid_jsonl": str(data / "valid_aligned.jsonl"),
        "tokenizer_path": str(Path(args.tokenizer).resolve()),
        "run_dir": args.run_dir,
    }
    if args.batch_size:
        values["batch_size"] = args.batch_size
    if args.grad_accum:
        values["grad_accum_steps"] = args.grad_accum
    found: set = set()
    _set_keys(cfg, values, found)
    missing = sorted(set(values) - found)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")
    print(f"{args.out}: заданы {sorted(found)}")
    if missing:
        print(f"[!] в {src.name} не найдены ключи {missing} — впишите вручную (формат конфига мог измениться)")


def cmd_generate(args) -> None:
    if not args.text_file:
        if not args.text:
            sys.exit("generate: give --text (one phrase, via the pocket-tts CLI) or --text-file (batch)")
        cmd = ["pocket-tts", "generate", "--config", args.config, "--voice", args.voice, "--text", args.text, *args.extra]
        print(" ".join(map(shlex.quote, cmd)))
        subprocess.run(cmd, check=True)
        return
    # Batch mode for evaluation: <out>/<line:04d>_<rendition>.wav, the naming of scripts/synthesize.py, so
    # scripts/evaluate_wavs.py scores both tracks the same way. Python API of pocket-tts (checked in 4.0.1):
    # TTSModel.load_model(config=, temp=, checkpoint=), get_state_for_audio_prompt(), generate_audio().
    import soundfile as sf
    import torch
    from pocket_tts import TTSModel

    with open(args.text_file, encoding="utf-8") as f:
        texts = [line.strip() for line in f if line.strip()]
    model = TTSModel.load_model(config=args.config, temp=args.temp, checkpoint=args.checkpoint)
    voice = model.get_state_for_audio_prompt(args.voice)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for i, text in enumerate(texts):
        for k in range(args.renditions):
            torch.manual_seed(args.seed * 1000 + k)
            audio = model.generate_audio(voice, text, copy_state=True)
            wav = audio.detach().float().cpu().numpy().reshape(-1)
            name = f"{i:04d}_{k}" if args.renditions > 1 else f"{i:04d}"
            sf.write(str(out / f"{name}.wav"), wav, model.sample_rate)
        print(f"[{i + 1}/{len(texts)}] {text[:60]}", flush=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("commands", help="print the whole track A pipeline")
    p.add_argument("--pocket-repo", default="../pocket-tts")
    p.add_argument("--data", default="data/ru")
    p.add_argument("--language", default="ru", help="ru | uk (aligner and file names)")
    p = sub.add_parser("tokenizer", help="train the sentencepiece tokenizer")
    p.add_argument("--manifest", nargs="+", required=True)
    p.add_argument("--out", required=True, help="model prefix")
    p.add_argument("--vocab-size", type=int, default=4000)
    p.add_argument("--pocket-repo", default=None, help="use the official train_tokenizer.py")
    p = sub.add_parser("config", help="finetune_language.yaml with your paths")
    p.add_argument("--pocket-repo", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--tokenizer", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--run-dir", default="runs/pocket_ru")
    p.add_argument("--batch-size", type=int, default=0)
    p.add_argument("--grad-accum", type=int, default=0)
    p = sub.add_parser("generate", help="pocket-tts generate: one --text (CLI, extra args after --) or a --text-file")
    p.add_argument("--config", required=True, help="model yaml (local, https:// or hf://)")
    p.add_argument("--voice", required=True, help="reference recording (voice cloning)")
    p.add_argument("--text", default=None)
    p.add_argument("--text-file", default=None, help="batch: one text per line -> <out>/<line>_<rendition>.wav")
    p.add_argument("--renditions", type=int, default=1)
    p.add_argument("--out", default="out/pocket")
    p.add_argument("--temp", type=float, default=None, help="sampling temperature (model default: 0.3)")
    p.add_argument("--checkpoint", default=None, help="a training checkpoint .pt instead of the exported weights")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("extra", nargs=argparse.REMAINDER)
    args = ap.parse_args(argv)
    {"commands": cmd_commands, "tokenizer": cmd_tokenizer, "config": cmd_config, "generate": cmd_generate}[args.cmd](args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
