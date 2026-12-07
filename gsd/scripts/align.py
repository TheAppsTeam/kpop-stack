#!/usr/bin/env python
"""Word alignment for a manifest: adds ``words: [{"word", "start", "end"}]`` (seconds, utterance-relative).

    python scripts/align.py data/ru/train.jsonl data/ru/train_aligned.jsonl --device cuda
    python scripts/align.py data/uk/train.jsonl data/uk/train_aligned.jsonl --language uk   # w2v-BERT uk
    python scripts/align.py in.jsonl out.jsonl --aligner proportional      # no model, rough

The CTC model is chosen per record language (``language`` field, else ``--language``) from
``gsd/text/languages.py`` (ru: jonatasgrosman/wav2vec2-large-xlsr-53-russian, uk: Yehor/w2v-bert-uk-v2.1);
``--model`` forces one model for everything.

Same output format as Pocket TTS ``training/scripts/align_data.py`` (whose default model is English:
for Russian pass a Cyrillic CTC model there too). Records that already have ``words`` are copied.
``--resume`` appends to an existing output and skips utterances already in it; ``--shard i/n`` lets
several processes split the work (concatenate the outputs afterwards).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from _common import iter_shard, parse_shard, pick_device, read_segment

from gsd.training.alignment import proportional_alignment, split_words
from gsd.training.dataset import read_jsonl


def key_of(r: dict) -> str:
    return f"{r.get('audio_filepath') or r.get('path')}@{r.get('start', 0)}"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("manifest")
    ap.add_argument("output")
    ap.add_argument("--aligner", choices=["wav2vec2", "proportional"], default="wav2vec2")
    ap.add_argument("--model", default=None, help="CTC model for all records (default: per language)")
    ap.add_argument("--language", default="ru", help="language of records without a 'language' field")
    ap.add_argument("--translit", action="store_true", help="for Latin-alphabet CTC models")
    ap.add_argument("--fallback", choices=["proportional", "none"], default="proportional",
                    help="what to do when CTC alignment fails")
    ap.add_argument("--device", default=None)
    ap.add_argument("--shard", default=None, help="i/n")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--overwrite-words", action="store_true", help="re-align records that already have words")
    args = ap.parse_args(argv)

    from gsd.voice.prosody_engine import extract_prosody

    src = Path(args.manifest)
    out = Path(args.output)
    records = read_jsonl(src)
    done = set()
    if args.resume and out.exists():
        done = {key_of(r) for r in read_jsonl(out)}
    elif out.exists():
        out.unlink()
    aligners: dict = {}

    def aligner_for(lang: str):
        """One CTC model per language (loaded on first use)."""
        if args.aligner != "wav2vec2":
            return None
        from gsd.text.languages import info
        from gsd.training.alignment import Wav2Vec2Aligner

        name = args.model or info(lang).aligner
        if (name, lang) not in aligners:
            print(f"\n[{lang}] aligner {name}", flush=True)
            aligners[(name, lang)] = Wav2Vec2Aligner(name, device=pick_device(args.device),
                                                     translit_words=args.translit, language=lang)
        return aligners[(name, lang)]
    counts = {"ctc": 0, "proportional": 0, "kept": 0, "failed": 0, "skipped": 0}
    shard = parse_shard(args.shard)
    todo = list(iter_shard(records, shard))
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "a", encoding="utf-8") as f:
        for n, (_, r) in enumerate(todo):
            if key_of(r) in done:
                counts["skipped"] += 1
                continue
            if r.get("words") and not args.overwrite_words:
                counts["kept"] += 1
            else:
                words = split_words(r.get("transcript", ""))
                aligner = aligner_for(str(r.get("language") or args.language))
                sr = aligner.sample_rate if aligner is not None else 16000
                try:
                    wav = read_segment(r, src.parent, sr)
                except Exception as e:  # unreadable audio: drop the record
                    print(f"\n[skip] {key_of(r)}: {e}", file=sys.stderr)
                    counts["failed"] += 1
                    continue
                result = aligner.align(wav, sr, r.get("transcript", "")) if aligner is not None else None
                ok = result is not None and any(w["start"] is not None for w in result)
                if ok:
                    r["words"], r["align"] = result, "ctc"
                    counts["ctc"] += 1
                elif args.fallback == "proportional" or aligner is None:
                    pros = extract_prosody(wav, sr, frame_hz=50.0)
                    r["words"], r["align"] = proportional_alignment(words, pros["vuv"], 50.0), "proportional"
                    counts["proportional"] += 1
                else:
                    counts["failed"] += 1
                    continue
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            if n % 50 == 0:
                print(f"\r{n + 1}/{len(todo)} {counts}", end="", flush=True)
    print(f"\ndone: {counts}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
