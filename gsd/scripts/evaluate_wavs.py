#!/usr/bin/env python
"""Score a folder of synthesised wavs on given texts: the metrics of evaluate_gsd.py for *any* system.

Used to compare Track A (Pocket TTS) and GSD on the same texts with the same ASR:

    python scripts/evaluate_gsd.py --checkpoint runs/gsd_small_ru/latest.pt ... --out eval/gsd   # writes texts.txt
    python scripts/baselines/pocket_track_a.py generate --config <yaml> --voice me.wav \
        --text-file eval/gsd/texts.txt --renditions 4 --out eval/pocket_wavs
    python scripts/evaluate_wavs.py --wavs eval/pocket_wavs --texts eval/gsd/texts.txt \
        --asr gigaam:v3_e2e_rnnt --out eval/pocket
    # identity and latent variability (in the latent space of --codec, normalised like GSD's training data):
        --codec pocket:english --latent-stats 'data/ru/gsd/train_latent_stats*.json' \
        --speaker-encoder runs/latent_spk/latest.pt --reference me.wav
    # near repeats in units of your own take-to-take spread (scripts/novelty.py calibrate):
        --memory voices/me.history.jsonl

Near repeats: every rendition gets an ``audio_fingerprint`` (intonation, loudness, pauses, tempo, voice
of the moment). ``min_pair_distance`` is the distance of the two most similar renditions of a text,
``near_repeat_rate`` the share of rendition pairs closer than ``--novelty`` — with a calibrated
``--memory`` in units of your spread (1.0 = as different as two of your takes), else in raw units.
``identity_z`` (calibrated memory only): how far the voice of the moment is from your real takes.

File names: ``<line>_<rendition>.wav`` or ``<line>.wav``, where <line> is the 0-based line of --texts
(zero padding allowed) — the naming of ``synthesize.py --renditions`` and ``pocket_track_a.py generate``.

Language of each text: ``languages.txt`` next to --texts (written by evaluate_gsd.py), else
``--language`` (``auto``: from the letters of the text, ``--default-language`` when it does not tell).
``--asr auto`` then picks the recogniser per language (ru: GigaAM, uk: Whisper large-v3).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from _common import pick_device

from gsd.audio import load_audio
from gsd.evaluation.metrics import cer, duration_cv, f0_statistics, pairwise_variability, speaker_similarity, wer
from gsd.text.tokenizer import normalize_text, strip_stress
from gsd.voice.novelty import RenditionMemory, audio_fingerprint, pairwise_distances
from gsd.voice.prosody_engine import extract_prosody

NAME = re.compile(r"^(\d+)(?:_(\d+))?$")
SR = 24000


def plain(text: str) -> str:
    return strip_stress(normalize_text(text.replace("*", "")))


def nanmean(values) -> float:
    v = [x for x in values if x is not None and not (isinstance(x, float) and np.isnan(x))]
    return float(np.mean(v)) if v else float("nan")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--wavs", required=True, help="folder with <line>_<rendition>.wav")
    ap.add_argument("--texts", required=True, help="one text per line (e.g. texts.txt from evaluate_gsd.py)")
    ap.add_argument("--asr", default=None, help="hf:<model> | gigaam:<variant> | auto | ru=<spec>,uk=<spec>")
    ap.add_argument("--language", default="auto", help="language of the texts: ru | uk | auto")
    ap.add_argument("--default-language", default="ru", help="for --language auto when the letters do not tell")
    ap.add_argument("--codec", default=None, help="pocket:<lang|config> | gsd:<ckpt>: latent variability, identity")
    ap.add_argument("--latent-stats", default=None, help="latent statistics json/glob (as data.latent_stats)")
    ap.add_argument("--speaker-encoder", default=None, help="latent_spk checkpoint (needs --codec, --latent-stats)")
    ap.add_argument("--reference", nargs="*", default=[], help="real recordings of the target voice")
    ap.add_argument("--max-dtw-frames", type=int, default=250)
    ap.add_argument("--memory", default=None, help="calibrated memory (scripts/novelty.py calibrate): units, identity")
    ap.add_argument("--novelty", type=float, default=0.5, help="pairs closer than this count as near repeats")
    ap.add_argument("--out", default="eval/wavs")
    ap.add_argument("--device", default=None)
    args = ap.parse_args(argv)

    device = pick_device(args.device)
    with open(args.texts, encoding="utf-8") as f:
        texts = [line.rstrip("\n") for line in f]
    from gsd.text.languages import detect_language

    lang_file = Path(args.texts).with_name("languages.txt")
    if args.language == "auto" and lang_file.exists():
        with open(lang_file, encoding="utf-8") as f:
            languages = [line.strip() or args.default_language for line in f]
        languages += [args.default_language] * (len(texts) - len(languages))
    elif args.language == "auto":
        languages = [detect_language(t) or args.default_language for t in texts]
    else:
        languages = [args.language] * len(texts)
    files: dict[int, list[Path]] = defaultdict(list)
    for fn in sorted(Path(args.wavs).glob("*.wav")):
        m = NAME.match(fn.stem)
        if m and int(m.group(1)) < len(texts) and texts[int(m.group(1))].strip():
            files[int(m.group(1))].append(fn)
    if not files:
        ap.error(f"no <line>_<rendition>.wav files for the texts in {args.wavs}")

    asr = None
    if args.asr:
        from gsd.evaluation.asr import ASRPool

        asr = ASRPool(args.asr, device=device)
    backend = normalizer = spk = None
    if args.codec:
        from gsd.codec.backends import build_backend

        backend = build_backend(args.codec, device=device)
    if args.latent_stats:
        from gsd.core.continuous_audio import LatentNormalizer, load_latent_stats

        mean, std = load_latent_stats(args.latent_stats)
        normalizer = LatentNormalizer(mean.numel())
        normalizer.set_stats(mean, std)
    if args.speaker_encoder:
        if backend is None or normalizer is None:
            ap.error("--speaker-encoder needs --codec and --latent-stats")
        from gsd.training.aux_models import load_aux_checkpoint

        spk = load_aux_checkpoint(args.speaker_encoder, device)

    def latents(wav: np.ndarray) -> torch.Tensor:
        """Normalised latents (T, D) of a waveform at the codec's sample rate."""
        lat = backend.encode(wav)[0].float().cpu()
        return normalizer.normalize(lat) if normalizer is not None else lat

    def embedding(lat: torch.Tensor) -> np.ndarray:
        with torch.no_grad():
            return spk(lat[None].to(device)).cpu().numpy()[0]

    codec_sr = int(backend.sample_rate) if backend is not None else SR
    e_ref = None
    if spk is not None and args.reference:
        e_ref = np.mean([embedding(latents(load_audio(r, codec_sr)[0])) for r in args.reference], axis=0)

    memory = RenditionMemory(args.memory) if args.memory else None
    scale = memory.scale if memory is not None else 1.0
    calibrated = memory is not None and memory.calibrated
    near_pairs = all_pairs = 0
    clip = args.max_dtw_frames
    per_text = []
    for i in sorted(files):
        text = texts[i]
        durs, hyps, contours, f0_rows, lats, embs, fps = [], [], [], [], [], [], []
        for fn in files[i]:
            wav, sr = load_audio(fn, codec_sr)
            durs.append(len(wav) / sr)
            pros = extract_prosody(wav, sr, frame_hz=50.0)
            v = pros["vuv"] > 0.5
            contours.append(pros["logf0"][v] - pros["logf0"][v].mean() if v.sum() > 5 else pros["logf0"][:0])
            f0_rows.append(f0_statistics(pros["logf0"], pros["vuv"]))
            fps.append(audio_fingerprint(wav, sr, prosody=pros))
            if asr is not None:
                hyps.append(asr(wav, sr, languages[i]))
            if backend is not None:
                lats.append(latents(wav))
                if spk is not None:
                    embs.append(embedding(lats[-1]))
        row: dict = {"line": i, "text": text, "language": languages[i], "files": len(files[i]),
                     "dur_s": [round(d, 2) for d in durs],
                     "duration_cv": duration_cv(durs)}
        row["f0_variability"] = pairwise_variability([c[: clip * 4] for c in contours if len(c)])
        row["f0"] = {k: nanmean([f[k] for f in f0_rows]) for k in f0_rows[0]}
        pair_d = pairwise_distances(fps, scale)
        if pair_d:
            row["min_pair_distance"] = min(pair_d)
            row["near_repeats"] = sum(d < args.novelty for d in pair_d) / len(pair_d)
            near_pairs += sum(d < args.novelty for d in pair_d)
            all_pairs += len(pair_d)
        if calibrated:
            row["identity_z"] = nanmean([memory.identity_distance(fp) for fp in fps])
        if lats:
            row["latent_variability"] = pairwise_variability([x[:clip].numpy() for x in lats])
        if hyps:
            ref = plain(text)
            row["asr"] = hyps
            row["wer"] = nanmean([wer(ref, plain(h)) for h in hyps])
            row["cer"] = nanmean([cer(ref, plain(h)) for h in hyps])
        if embs and e_ref is not None:
            row["speaker_sim"] = speaker_similarity(embs, e_ref)["sim_mean"]
        per_text.append(row)
        print(f"[{len(per_text)}/{len(files)}] " + json.dumps({k: v for k, v in row.items() if k not in ("asr", "dur_s")},
                                                             ensure_ascii=False, default=float))

    summary = {
        "texts": len(per_text),
        "renditions": max(r["files"] for r in per_text),
        "duration_cv": nanmean([r["duration_cv"] for r in per_text]),
        "f0_variability": nanmean([r.get("f0_variability") for r in per_text]),
        "latent_variability": nanmean([r.get("latent_variability") for r in per_text]),
        "wer": nanmean([r.get("wer") for r in per_text]),
        "cer": nanmean([r.get("cer") for r in per_text]),
        "speaker_sim": nanmean([r.get("speaker_sim") for r in per_text]),
        "min_pair_distance": nanmean([r.get("min_pair_distance") for r in per_text]),
        "near_repeat_rate": near_pairs / all_pairs if all_pairs else float("nan"),
        "identity_z": nanmean([r.get("identity_z") for r in per_text]),
        "novelty_units": "calibrated" if calibrated else "raw",
    }
    langs = sorted({r["language"] for r in per_text})
    if len(langs) > 1:
        for lang in langs:
            rows = [r for r in per_text if r["language"] == lang]
            summary[f"texts[{lang}]"] = len(rows)
            for key in ("wer", "cer", "speaker_sim", "duration_cv", "latent_variability", "min_pair_distance"):
                summary[f"{key}[{lang}]"] = nanmean([r.get(key) for r in rows])
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "report.json", "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "per_text": per_text, "wavs": str(args.wavs)}, f, ensure_ascii=False, indent=1,
                  default=float)
    with open(out / "summary.md", "w", encoding="utf-8") as f:
        f.write("| метрика | значение |\n|---|---|\n")
        for k, v in summary.items():
            f.write(f"| {k} | {v:.4g} |\n" if isinstance(v, float) else f"| {k} | {v} |\n")
    print(json.dumps(summary, ensure_ascii=False, indent=1, default=float))
    return 0


if __name__ == "__main__":
    sys.exit(main())
