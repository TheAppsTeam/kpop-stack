#!/usr/bin/env python
"""Build a raw manifest (Pocket TTS format + GSD ``session``) from common corpus layouts.

Output: ``<out>/train.jsonl`` and ``<out>/valid.jsonl``, one utterance per line::

    {"path": "/abs/file.wav", "start": 0.0, "duration": 3.42, "transcript": "...", "speaker": "spk",
     "audio_filepath": "/abs/file.wav", "session": "book1/ch03", "language": "ru"}

Formats
  pairs     audio files with a sibling transcript (x.wav + x.txt / x.lab), any folder depth
  ljspeech  metadata.csv with ``id|text[|normalized]`` and wavs/<id>.wav; a folder is searched recursively,
            so M-AILABS (by_book/<gender>/<speaker>/<book>/metadata.csv) works as is
  nemo      JSONL with audio_filepath / text / duration (Golos and many ASR corpora)
  tsv       delimited table (Common Voice: --audio-dir clips --text-column sentence --speaker-column client_id)
  parquet   Hugging Face parquet shards with an audio column ({"bytes": ...}); audio is written to <out>/audio
  manifest  an existing JSONL manifest (re-filter / re-split / add stress)

Examples
  python scripts/prepare_manifest.py --format pairs --input data/own/wav --speaker me --out data/own
  python scripts/prepare_manifest.py --format parquet --input data/raw/balalaika --text-column text \
      --speaker-column speaker --out data/ru
  # Ukrainian (records get "language": "uk"; stress by ukrainian-word-stress)
  python scripts/prepare_manifest.py --format parquet --input data/raw/lada --language uk --stress auto \
      --speaker lada --out data/uk/lada
  python scripts/prepare_manifest.py --format ljspeech --input data/raw/uk_UK/by_book --language uk \
      --stress auto --speaker-prefix mailabs_ --out data/uk/mailabs

Several corpora in one training run: give every corpus its own folder and list them with a glob
(``data.train_manifest: data/*/gsd/train_gsd*.jsonl``); ``--speaker-prefix`` keeps speaker names of
different corpora apart (the voice reference of an utterance is drawn from the same speaker).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import re
import sys
from pathlib import Path
from typing import Iterator, Optional

from _common import ROOT  # noqa: F401

AUDIO_EXT = (".wav", ".flac", ".mp3", ".ogg", ".opus")


def clean_text(text: str) -> str:
    """Collapse whitespace. Stress marks (+ or a combining acute) are kept: the tokenizer handles both."""
    return re.sub(r"\s+", " ", text).strip()


def audio_duration(path: Path) -> Optional[float]:
    import soundfile as sf

    try:
        info = sf.info(str(path))
        return info.frames / float(info.samplerate)
    except Exception:  # unreadable / unsupported file
        return None


# ----------------------------------------------------------------------------------------------
# Readers: yield dicts with path, transcript, speaker, session (+ optional duration/start)
# ----------------------------------------------------------------------------------------------


def read_pairs(inp: Path, args) -> Iterator[dict]:
    for audio in sorted(p for p in inp.rglob("*") if p.suffix.lower() in AUDIO_EXT):
        txt = next((audio.with_suffix(s) for s in (".txt", ".lab", ".normalized.txt") if audio.with_suffix(s).exists()), None)
        if txt is None:
            continue
        rel_dir = audio.parent.relative_to(inp)
        speaker = args.speaker or (rel_dir.parts[0] if rel_dir.parts else inp.name)
        yield {"path": audio, "transcript": txt.read_text(encoding="utf-8"), "speaker": speaker,
               "session": str(rel_dir) if str(rel_dir) != "." else inp.name}


def read_ljspeech(inp: Path, args) -> Iterator[dict]:
    if inp.is_dir():
        metas = [inp / "metadata.csv"] if (inp / "metadata.csv").exists() else sorted(inp.rglob("metadata.csv"))
    else:
        metas = [inp]
    for meta in metas:
        wavs = meta.parent / "wavs"
        # M-AILABS: .../by_book/<gender>/<speaker>/<book>/metadata.csv -> speaker = <speaker>, session = <book>
        mailabs = "by_book" in meta.parts and len(meta.parts) >= 3
        speaker = args.speaker or (meta.parent.parent.name if mailabs else meta.parent.name)
        with open(meta, encoding="utf-8") as f:
            for line in f:
                parts = line.rstrip("\n").split("|")
                if len(parts) < 2:
                    continue
                text = parts[2] if len(parts) > 2 and parts[2] and not args.raw_text else parts[1]
                yield {"path": wavs / f"{parts[0]}.wav", "transcript": text, "speaker": speaker,
                       "session": f"{speaker}/{meta.parent.name}" if mailabs else meta.parent.name}


def read_nemo(inp: Path, args) -> Iterator[dict]:
    files = sorted(inp.rglob("*.jsonl")) + sorted(inp.rglob("*.json")) if inp.is_dir() else [inp]
    for mf in files:
        with open(mf, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                path = Path(r.get("audio_filepath") or r["path"])
                if not path.is_absolute():
                    path = mf.parent / path
                spk = r.get(args.speaker_column or "speaker") or r.get("spk_id") or args.speaker or mf.stem
                yield {"path": path, "transcript": r.get(args.text_column or "text", ""), "speaker": str(spk),
                       "session": str(r.get("session") or mf.stem), "duration": r.get("duration")}


def read_tsv(inp: Path, args) -> Iterator[dict]:
    files = sorted(inp.glob("*.tsv")) + sorted(inp.glob("*.csv")) if inp.is_dir() else [inp]
    audio_dir = Path(args.audio_dir) if args.audio_dir else None
    for tf in files:
        delim = "\t" if tf.suffix == ".tsv" else ","
        with open(tf, encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f, delimiter=delim, quoting=csv.QUOTE_NONE if delim == "\t" else csv.QUOTE_MINIMAL):
                rel = row.get(args.audio_column or "path")
                if not rel:
                    continue
                path = Path(rel) if Path(rel).is_absolute() else (audio_dir or tf.parent) / rel
                spk = row.get(args.speaker_column or "client_id") or args.speaker or tf.stem
                yield {"path": path, "transcript": row.get(args.text_column or "sentence", ""), "speaker": str(spk),
                       "session": str(spk)}


def read_parquet(inp: Path, args) -> Iterator[dict]:
    import pyarrow.parquet as pq
    import soundfile as sf

    out_audio = Path(args.out) / "audio"
    files = sorted(inp.rglob("*.parquet")) if inp.is_dir() else [inp]
    text_col = args.text_column or "text"
    audio_col = args.audio_column or "audio"
    for pf in files:
        table = pq.read_table(pf)
        cols = table.column_names
        if audio_col not in cols or text_col not in cols:
            print(f"[skip] {pf}: columns {cols}", file=sys.stderr)
            continue
        for i, row in enumerate(table.to_pylist()):
            audio = row[audio_col]
            data = audio.get("bytes") if isinstance(audio, dict) else audio
            name = Path(audio.get("path") or f"{pf.stem}_{i:07d}.wav").stem if isinstance(audio, dict) else f"{pf.stem}_{i:07d}"
            target = out_audio / pf.stem / f"{name}.wav"
            if not target.exists():
                wav, sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
                target.parent.mkdir(parents=True, exist_ok=True)
                sf.write(str(target), wav.mean(axis=1), sr, subtype="PCM_16")
            spk = row.get(args.speaker_column) if args.speaker_column else None
            yield {"path": target, "transcript": row[text_col] or "", "speaker": str(spk or args.speaker or pf.stem),
                   "session": str(row.get(args.session_column) if args.session_column else spk or pf.stem)}


def read_manifest(inp: Path, args) -> Iterator[dict]:
    with open(inp, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                r["path"] = Path(r.get("path") or r["audio_filepath"])
                if not r["path"].is_absolute():
                    r["path"] = inp.parent / r["path"]
                yield r


READERS = {"pairs": read_pairs, "ljspeech": read_ljspeech, "nemo": read_nemo, "tsv": read_tsv,
           "parquet": read_parquet, "manifest": read_manifest}


# ----------------------------------------------------------------------------------------------


def stress_marker(kind: str):
    """function(text) -> text with stress marks ('+' before the stressed vowel, or a combining acute
    after it: the tokenizer turns both into '+').

    ruaccent   Russian, RUAccent (pip install ruaccent; API per its README)
    ukrainian  Ukrainian, ukrainian-word-stress (pip install ukrainian-word-stress; MIT; downloads
               Stanza models of ~0.5 GB on first use); words it is unsure about stay unmarked
    """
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


def stress_to_plus(text: str) -> str:
    """Combining acute after a vowel -> '+' before it (the convention of the manifests)."""
    import unicodedata

    text = unicodedata.normalize("NFD", text)
    text = re.sub(r"(\w[\u0300-\u036f]*)\u0301", r"+\1", text)
    return unicodedata.normalize("NFC", text)


def has_stress(text: str) -> bool:
    return "+" in text or "\u0301" in text


def is_valid(key: str, fraction: float) -> bool:
    h = int(hashlib.md5(key.encode("utf-8")).hexdigest()[:8], 16) / 0xFFFFFFFF
    return h < fraction


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--format", required=True, choices=sorted(READERS))
    ap.add_argument("--input", required=True)
    ap.add_argument("--out", required=True, help="output folder for train.jsonl / valid.jsonl")
    ap.add_argument("--speaker", default=None, help="speaker name for all files (default: from folders/columns)")
    ap.add_argument("--text-column", default=None)
    ap.add_argument("--audio-column", default=None)
    ap.add_argument("--speaker-column", default=None)
    ap.add_argument("--session-column", default=None)
    ap.add_argument("--audio-dir", default=None, help="tsv: folder with the audio files (e.g. clips)")
    ap.add_argument("--raw-text", action="store_true", help="ljspeech: use column 2 instead of the normalized column 3")
    ap.add_argument("--min-duration", type=float, default=0.5)
    ap.add_argument("--max-duration", type=float, default=30.0)
    ap.add_argument("--valid-fraction", type=float, default=0.01)
    ap.add_argument("--valid-speakers", nargs="*", default=[], help="hold these speakers out entirely")
    ap.add_argument("--valid-by", choices=["utterance", "session", "group"], default="session",
                    help="split unit: session keeps neighbouring utterances together; group keeps all "
                         "renditions of one text together (own recordings, see record_voice.py)")
    ap.add_argument("--language", default=None,
                    help="language code written to every record (ru, uk, ...); default: kept from --format "
                         "manifest records, else ru")
    ap.add_argument("--speaker-prefix", default="", help="prepended to speaker names (keeps corpora apart)")
    ap.add_argument("--stress", choices=["none", "auto", "ruaccent", "ukrainian"], default="none",
                    help="add stress marks to transcripts that have none (auto: by language: ru -> ruaccent, "
                         "uk -> ukrainian)")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args(argv)

    inp, out = Path(args.input), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stressers: dict = {}

    def stress_for(lang: str):
        kind = args.stress
        if kind == "auto":
            from gsd.text.languages import LANGUAGES

            kind = LANGUAGES[lang].stress if lang in LANGUAGES else "none"
        if kind == "none":
            return None
        if kind not in stressers:
            stressers[kind] = stress_marker(kind)
        return stressers[kind]
    train, valid = [], []
    stats = {"seen": 0, "no_audio": 0, "short": 0, "long": 0, "empty": 0}
    for item in READERS[args.format](inp, args):
        stats["seen"] += 1
        path = Path(item["path"]).resolve()
        text = clean_text(str(item.get("transcript", "")))
        if not text:
            stats["empty"] += 1
            continue
        start = float(item.get("start") or 0.0)
        dur = item.get("duration")
        if dur is None or args.format != "manifest":
            full = audio_duration(path)
            if full is None:
                stats["no_audio"] += 1
                continue
            dur = float(dur) if dur is not None else full - start
        dur = float(dur)
        if dur < args.min_duration:
            stats["short"] += 1
            continue
        if dur > args.max_duration:
            stats["long"] += 1
            continue
        lang = args.language or item.get("language") or "ru"
        add_stress = stress_for(lang)
        if add_stress is not None and not has_stress(text):
            text = add_stress(text)
        rec = dict(item) if args.format == "manifest" else {}
        rec.update({"path": str(path), "start": round(start, 4), "duration": round(dur, 4), "transcript": text,
                    "speaker": args.speaker_prefix + str(item.get("speaker", "")),
                    "audio_filepath": str(item.get("audio_filepath") or path),
                    "session": args.speaker_prefix + str(item.get("session") or path.parent.name),
                    "language": lang})
        for key in ("group", "is_end", "style"):
            if item.get(key) is not None:
                rec[key] = item[key]
        unit = rec["audio_filepath"] + str(start)
        if args.valid_by == "session":
            unit = rec["session"]
        elif args.valid_by == "group" and rec.get("group") is not None:
            unit = f"group:{rec['group']}"
        held = (rec["speaker"] in args.valid_speakers or str(item.get("speaker", "")) in args.valid_speakers
                or is_valid(unit, args.valid_fraction))
        (valid if held else train).append(rec)
        if args.limit and len(train) + len(valid) >= args.limit:
            break
    for name, recs in (("train", train), ("valid", valid)):
        with open(out / f"{name}.jsonl", "w", encoding="utf-8") as f:
            for r in recs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    hours = sum(r["duration"] for r in train) / 3600
    langs = sorted({r["language"] for r in train + valid})
    print(json.dumps({**stats, "train": len(train), "valid": len(valid), "train_hours": round(hours, 2),
                      "speakers": len({r['speaker'] for r in train}), "languages": langs}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
