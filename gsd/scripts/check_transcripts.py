#!/usr/bin/env python
"""Find utterances whose transcript does not match the audio: an ASR listens, WER flags the mismatches.

    python scripts/check_transcripts.py data/own/recordings.jsonl --asr auto --out data/own/check.tsv
    python scripts/check_transcripts.py data/uk/openstt/train.jsonl --asr uk=hf:Yehor/w2v-bert-uk-v2.1 \
        --limit 5000 --write-clean data/uk/openstt/train_clean.jsonl

Recognisers per language as in evaluate_gsd.py: ``auto`` = ru GigaAM, uk Whisper large-v3; a literal CTC
model (``hf:Yehor/w2v-bert-uk-v2.1``) is stricter than Whisper, which tidies up what it hears.

The report (TSV, worst first): WER, path, start, transcript, what the ASR heard. Use it to fix transcripts
of your own recordings (conversational takes, slips; edit ``transcript`` in recordings.jsonl) or, with
``--write-clean``, to keep only the utterances of a corpus with WER <= --threshold. Stress marks, emphasis
markup, case, punctuation and apostrophes do not count as errors.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Callable, Optional

from _common import pick_device

from gsd.training.dataset import read_manifests, record_root, resolve_path

PATH_KEYS = ("path", "audio_filepath", "latents_file", "features_file", "artic_file")


def check(records: list[dict], asr: Callable, load: Callable, default_language: str = "ru") -> list[dict]:
    """[{wer, record, heard}] for every record; ``asr(wav, sr, language) -> text``, ``load(record) -> (wav, sr)``."""
    from gsd.evaluation.metrics import wer

    rows = []
    for r in records:
        language = str(r.get("language") or default_language)
        wav, sr = load(r)
        heard = asr(wav, sr, language)
        rows.append({"wer": wer(str(r.get("transcript", "")), heard), "record": r, "heard": heard})
    return rows


def portable(r: dict, root: Path) -> dict:
    """Record without the in-memory ``_`` keys, its file paths absolute (valid from any folder)."""
    out = {k: v for k, v in r.items() if not k.startswith("_")}
    for key in PATH_KEYS:
        if isinstance(out.get(key), str) and out[key]:
            out[key] = str(resolve_path(out[key], record_root(r, root)).resolve())
    return out


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("manifest", help="manifest path, glob or comma-separated list (as data.train_manifest)")
    ap.add_argument("--asr", default="auto", help="auto | hf:<model> | gigaam:<variant> | ru=<spec>,uk=<spec>")
    ap.add_argument("--language", default="ru", help="language of records without a 'language' field")
    ap.add_argument("--threshold", type=float, default=0.25, help="WER above this is reported as a mismatch")
    ap.add_argument("--limit", type=int, default=0, help="check only the first N records")
    ap.add_argument("--out", default=None, help="TSV report (default: print the mismatches)")
    ap.add_argument("--write-clean", default=None, help="manifest of the records with WER <= --threshold")
    ap.add_argument("--device", default=None)
    args = ap.parse_args(argv)

    from gsd.audio import load_audio
    from gsd.evaluation.asr import ASRPool

    records, root = read_manifests(args.manifest)
    if args.limit:
        records = records[: args.limit]
    pool = ASRPool(args.asr, device=pick_device(args.device))

    def load(r: dict):
        dur = r.get("duration")
        return load_audio(resolve_path(r["path"], record_root(r, root)), start=float(r.get("start") or 0.0),
                          duration=float(dur) if dur is not None else None)

    rows = check(records, pool, load, args.language)  # manifest order (kept by --write-clean)
    ranked = sorted(rows, key=lambda x: -x["wer"])
    bad = [x for x in ranked if x["wer"] > args.threshold]
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            f.write("wer\tpath\tstart\ttranscript\theard\n")
            for x in ranked:
                r = x["record"]
                f.write(f"{x['wer']:.3f}\t{r.get('path')}\t{r.get('start', 0)}\t{r.get('transcript', '')}\t{x['heard']}\n")
    else:
        for x in bad:
            r = x["record"]
            print(f"{x['wer']:.2f}  {r.get('path')}  [{r.get('start', 0)}]\n      текст: {r.get('transcript', '')}\n      ASR:   {x['heard']}")
    if args.write_clean:
        Path(args.write_clean).parent.mkdir(parents=True, exist_ok=True)
        with open(args.write_clean, "w", encoding="utf-8") as f:
            for x in rows:
                if x["wer"] <= args.threshold:
                    f.write(json.dumps(portable(x["record"], root), ensure_ascii=False) + "\n")
    mean = sum(x["wer"] for x in rows) / max(len(rows), 1)
    print(json.dumps({"checked": len(rows), "mismatches": len(bad), "mean_wer": round(mean, 4),
                      "threshold": args.threshold}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
