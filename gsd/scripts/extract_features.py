#!/usr/bin/env python
"""Latents + prosody (+ articulatory) features for an aligned manifest -> GSD training manifest.

    python scripts/extract_features.py data/ru/train_aligned.jsonl --out data/ru/gsd --name train --codec pocket:english
    python scripts/extract_features.py data/ru/train_aligned_latents.jsonl --out data/ru/gsd --name train --skip-latents

Writes into ``--out`` (``<stem>`` = ``--name``, default: the input file stem):
  latents/<stem>_<idx>.safetensors   (T, D) float32, key "latents" (same format as Pocket TTS precompute_latents)
  features/<stem>_<idx>.npz          50 Hz f0 / logf0 / vuv / energy (dB) / aperiodicity
  artic/<stem>_<idx>.npy             50 Hz articulatory features (with --artic sparc)
  <stem>_gsd.jsonl                   input records + latents_file, latent_frames, features_file, f0_mean
  <stem>_latent_stats.json           per-dimension mean/std (+ sums, mergeable across shards)

With ``--shard i/n`` the two last files get a ``.shardIofN`` suffix; training reads them all with a glob
(``data.train_manifest: data/ru/gsd/train_gsd*.jsonl``, ``data.latent_stats: data/ru/gsd/train_latent_stats*.json``).

``--skip-latents`` reuses ``latents_file`` from a manifest produced by Pocket TTS
``precompute_latents.py`` (so both tracks share exactly the same latents).
Codecs: ``pocket:<language or config.yaml or hf://...>`` (Mimi-VAE, 24 kHz, 12.5 Hz, 32 dims) or
``gsd:<codec checkpoint>`` (own VAE from ``train.py --task codec``).
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
from _common import iter_shard, parse_shard, pick_device, read_segment, relpath

from gsd.audio import loudness_normalize
from gsd.core.continuous_audio import LatentStats, frames_for_samples
from gsd.training.dataset import load_latents, read_jsonl, resolve_path, save_latents
from gsd.voice.prosody_engine import extract_prosody, normalize_logf0


def utterance_f0_mean(pros: dict) -> float | None:
    voiced = pros["vuv"] > 0.5
    if voiced.sum() < 5:
        return None
    return float(np.mean(normalize_logf0(np.log(np.maximum(pros["f0"][voiced], 1.0)))))


def sparc_extractor(device: str):
    """SPARC articulatory analysis (pip install speech-articulatory-coding; API per its README).
    Returns fn(wav16k) -> (F, 14) at 50 Hz: 12 EMA channels + pitch + loudness."""
    from sparc import load_model

    coder = load_model("en", device=device)

    def fn(wav: np.ndarray) -> np.ndarray:
        code = coder.encode(wav)
        ema = np.asarray(code["ema"], dtype=np.float32)
        n = ema.shape[0]
        pitch = np.asarray(code["pitch"], dtype=np.float32).reshape(-1)[:n, None]
        loud = np.asarray(code["loudness"], dtype=np.float32).reshape(-1)[:n, None]
        return np.concatenate([ema, np.log1p(np.maximum(pitch, 0.0)), loud], axis=-1)

    return fn


def encode_batch(backend, wavs: list[np.ndarray]) -> list[torch.Tensor]:
    n = max(len(w) for w in wavs)
    x = np.zeros((len(wavs), n), np.float32)
    for i, w in enumerate(wavs):
        x[i, : len(w)] = w
    lat = backend.encode(torch.from_numpy(x)).float().cpu()
    return [lat[i, : frames_for_samples(len(w), backend.sample_rate, backend.frame_rate)] for i, w in enumerate(wavs)]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("manifest")
    ap.add_argument("--out", required=True)
    ap.add_argument("--codec", default=None, help="pocket:<lang|config> | gsd:<ckpt> (not needed with --skip-latents)")
    ap.add_argument("--device", default=None)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--shard", default=None, help="i/n")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--skip-latents", action="store_true", help="reuse latents_file from the input manifest")
    ap.add_argument("--skip-prosody", action="store_true")
    ap.add_argument("--artic", choices=["none", "sparc"], default="none")
    ap.add_argument("--loudness-dbfs", type=float, default=None, help="normalise loudness before encoding")
    ap.add_argument("--latent-dim", type=int, default=32, help="only for --skip-latents")
    ap.add_argument("--latents-root", default=None,
                    help="--skip-latents: folder relative latents_file paths start from (e.g. the pocket-tts checkout)")
    ap.add_argument("--stats-max-utts", type=int, default=20000, help="utterances sampled for latent statistics")
    ap.add_argument("--name", default=None,
                    help="output name: <name>_gsd.jsonl, <name>_latent_stats.json (default: input file stem)")
    args = ap.parse_args(argv)

    src = Path(args.manifest)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    shard = parse_shard(args.shard)
    suffix = f".shard{shard[0]}of{shard[1]}" if shard[1] > 1 else ""
    stem = args.name or src.stem
    out_manifest = out / f"{stem}_gsd{suffix}.jsonl"
    stats_path = out / f"{stem}_latent_stats{suffix}.json"
    device = pick_device(args.device)

    backend = None
    sr = 24000
    if not args.skip_latents:
        if not args.codec:
            ap.error("--codec is required unless --skip-latents")
        from gsd.codec.backends import build_backend

        backend = build_backend(args.codec, device=device)
        sr = backend.sample_rate
    artic_fn = sparc_extractor(device) if args.artic == "sparc" else None

    records = read_jsonl(src)
    lat_root = Path(args.latents_root) if args.latents_root else src.parent
    done: set[int] = set()
    if args.resume and out_manifest.exists():
        done = {int(r["_idx"]) for r in read_jsonl(out_manifest) if "_idx" in r}
    elif out_manifest.exists():
        out_manifest.unlink()
    todo = [(i, r) for i, r in iter_shard(records, shard) if i not in done]
    todo.sort(key=lambda ir: float(ir[1].get("duration") or 0.0))  # similar lengths per batch -> less padding
    print(f"{len(todo)} utterances to process ({len(done)} already done) -> {out_manifest}")

    n_ok = n_fail = 0
    with open(out_manifest, "a", encoding="utf-8") as f:
        for b0 in range(0, len(todo), args.batch_size):
            chunk = todo[b0 : b0 + args.batch_size]
            wavs, keep = [], []
            for idx, r in chunk:
                try:
                    wav = read_segment(r, src.parent, sr)
                except Exception as e:
                    print(f"[skip] #{idx}: {e}", file=sys.stderr)
                    n_fail += 1
                    continue
                if args.loudness_dbfs is not None:
                    wav = loudness_normalize(wav, args.loudness_dbfs)
                wavs.append(wav)
                keep.append((idx, r))
            if not keep:
                continue
            if backend is not None:
                lats = encode_batch(backend, wavs)
            else:
                lats = [load_latents(resolve_path(r["latents_file"], lat_root), args.latent_dim) for _, r in keep]
            for (idx, r), wav, lat in zip(keep, wavs, lats):
                rec = dict(r)
                for key in ("path", "audio_filepath"):
                    if rec.get(key):
                        rec[key] = str(resolve_path(rec[key], src.parent).resolve())
                name = f"{stem}_{idx:08d}"
                if backend is not None:
                    lat_path = out / "latents" / f"{name}.safetensors"
                    save_latents(lat_path, lat)
                    rec["latents_file"] = relpath(lat_path, out)
                else:
                    rec["latents_file"] = str(resolve_path(r["latents_file"], lat_root).resolve())
                rec["latent_frames"] = int(lat.shape[0])
                if not args.skip_prosody:
                    pros = extract_prosody(wav, sr, frame_hz=50.0)
                    feat_path = out / "features" / f"{name}.npz"
                    feat_path.parent.mkdir(parents=True, exist_ok=True)
                    np.savez_compressed(feat_path, **pros)
                    rec["features_file"] = relpath(feat_path, out)
                    rec["f0_mean"] = utterance_f0_mean(pros)
                if artic_fn is not None:
                    from gsd.audio import resample

                    art = artic_fn(resample(wav, sr, 16000))
                    art_path = out / "artic" / f"{name}.npy"
                    art_path.parent.mkdir(parents=True, exist_ok=True)
                    np.save(art_path, art)
                    rec["artic_file"] = relpath(art_path, out)
                rec["_idx"] = idx
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                n_ok += 1
            print(f"\r{min(b0 + args.batch_size, len(todo))}/{len(todo)}", end="", flush=True)
    print(f"\nwritten {n_ok}, failed {n_fail}")

    # latent statistics over (a sample of) everything in the output manifest
    final = read_jsonl(out_manifest)
    random.Random(0).shuffle(final)
    stats = LatentStats()
    for r in final[: args.stats_max_utts]:
        stats.update(load_latents(resolve_path(r["latents_file"], out), args.latent_dim if backend is None else backend.latent_dim))
    if stats.count:
        stats.save(stats_path, codec=args.codec or "precomputed", utterances=min(len(final), args.stats_max_utts))
        print(f"latent stats -> {stats_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
