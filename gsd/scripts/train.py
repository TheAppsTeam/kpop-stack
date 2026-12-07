#!/usr/bin/env python
"""Train GSD and its helper models.

    python scripts/train.py --config configs/tiny.yaml --synthetic                 # CPU smoke test (minutes)
    python scripts/train.py --config configs/small.yaml                            # GSD TTS (reading mode)
    python scripts/train.py --config configs/small.yaml train.batch_size=16 train.grad_accum=4
    python scripts/train.py --task codec --config configs/codec.yaml --audio-manifest data/ru/train.jsonl
    python scripts/train.py --task latent_asr --config configs/small.yaml          # helper for the Semantic loss
    python scripts/train.py --task latent_spk --config configs/small.yaml          # helper for the Speaker loss
    python scripts/train.py --config configs/small.yaml loss.semantic=0.1 loss.speaker=0.1 \
        --aux-recognizer runs/latent_asr/latest.pt --aux-speaker runs/latent_spk/latest.pt

Positional ``key=value`` arguments override the YAML. A run resumes automatically from
``<run_dir>/latest.pt``; ``train.init_from=<ckpt>`` warm-starts a new run from another checkpoint
(e.g. live/duplex stages from the reading-mode model).
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from _common import pick_device
from torch.utils.data import DataLoader, Dataset

from gsd.config import GSDConfig, load_config, save_config
from gsd.core.continuous_audio import LatentNormalizer, load_latent_stats
from gsd.evaluation.metrics import cer
from gsd.model import GSDModel, count_parameters
from gsd.text.tokenizer import build_tokenizer
from gsd.training.aux_models import LatentRecognizer, LatentSpeakerEncoder, load_aux_checkpoint
from gsd.training.dataset import BucketBatchSampler, GSDDataset, SyntheticDataset, collate, read_manifests, resolve_path
from gsd.training.trainer import Trainer, train_codec


# ----------------------------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------------------------


def latent_loaders(cfg: GSDConfig, tok, args):
    tc = cfg.train
    if args.synthetic:
        train_ds = SyntheticDataset(tok, cfg, n_items=args.synthetic_items, seed=tc.seed)
        valid_ds = SyntheticDataset(tok, cfg, n_items=max(16, args.synthetic_items // 8), seed=tc.seed, offset=100000)
        train = DataLoader(train_ds, batch_size=tc.batch_size, shuffle=True, collate_fn=collate, drop_last=True)
        valid = DataLoader(valid_ds, batch_size=tc.batch_size, collate_fn=collate)
        return train, valid, train_ds
    if not cfg.data.train_manifest:
        raise SystemExit("data.train_manifest is not set (or use --synthetic)")
    train_ds = GSDDataset(cfg.data.train_manifest, cfg, tok, train=True)
    if len(train_ds) == 0:
        raise SystemExit(f"No usable utterances in {cfg.data.train_manifest} (need latents_file; see extract_features.py)")
    unique = len(set(train_ds.index))
    print(f"training utterances: {unique}" + (f" ({len(train_ds)} with repeats)" if len(train_ds) != unique else ""))
    print("languages:", {lang: f"{h:.1f} h x{train_ds.language_repeat.get(lang, 1)}"
                         for lang, h in sorted(train_ds.language_hours.items())})
    missing = [lang for lang in cfg.model.languages if lang not in train_ds.language_hours]
    if missing:
        print(f"warning: no training data for {missing} (model.languages={list(cfg.model.languages)})")
    grouped = cfg.data.group_batches
    sampler = BucketBatchSampler(
        train_ds.lengths(), tc.batch_size, groups=train_ds.groups() if grouped else None,
        group_size=cfg.data.group_size if grouped else 0, shuffle=True, seed=tc.seed,
        drop_last=len(train_ds) >= 4 * tc.batch_size,
    )
    nw = tc.num_workers
    train = DataLoader(train_ds, batch_sampler=sampler, collate_fn=collate, num_workers=nw, persistent_workers=nw > 0)
    valid = None
    if cfg.data.valid_manifest:
        valid_ds = GSDDataset(cfg.data.valid_manifest, cfg, tok, train=False)
        if len(valid_ds):
            vs = BucketBatchSampler(valid_ds.lengths(), tc.batch_size, shuffle=False, drop_last=False)
            valid = DataLoader(valid_ds, batch_sampler=vs, collate_fn=collate, num_workers=min(nw, 2))
    return train, valid, train_ds


class AudioCrops(Dataset):
    """Random fixed-length crops of the utterances of a manifest (codec training)."""

    def __init__(self, manifest: str, sample_rate: int, segment_s: float, train: bool = True):
        records, self.root = read_manifests(manifest)
        self.records = [r for r in records if float(r.get("duration") or 0) > 0.2]
        self.sr = sample_rate
        self.n = int(segment_s * sample_rate)
        self.train = train

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, i: int) -> torch.Tensor:
        from gsd.audio import load_audio

        r = self.records[i]
        dur = float(r["duration"])
        seg = self.n / self.sr
        offset = random.uniform(0.0, max(0.0, dur - seg)) if self.train else 0.0
        path = resolve_path(r.get("path") or r["audio_filepath"], self.root)
        wav, _ = load_audio(path, self.sr, start=float(r.get("start") or 0.0) + offset, duration=min(seg, dur))
        out = np.zeros(self.n, np.float32)
        out[: min(self.n, len(wav))] = wav[: self.n]
        if self.train:
            out *= 10 ** (random.uniform(-6, 3) / 20)  # loudness augmentation
        return torch.from_numpy(np.clip(out, -1, 1))


class SyntheticAudio(Dataset):
    """Harmonic tones with vibrato and noise bursts: lets the codec loop run without any data."""

    def __init__(self, sample_rate: int, segment_s: float, n: int = 512):
        self.sr, self.n_samples, self.n = sample_rate, int(segment_s * sample_rate), n

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, i: int) -> torch.Tensor:
        rng = np.random.default_rng(i)
        t = np.arange(self.n_samples) / self.sr
        f0 = rng.uniform(90, 300) * (1 + 0.03 * np.sin(2 * np.pi * rng.uniform(3, 7) * t))
        phase = 2 * np.pi * np.cumsum(f0) / self.sr
        wav = sum(np.sin(k * phase) / k for k in range(1, 8)) * 0.1
        wav = wav * (0.5 + 0.5 * np.sin(2 * np.pi * rng.uniform(0.5, 3) * t) ** 2)
        wav = wav + 0.01 * rng.normal(size=self.n_samples)
        return torch.from_numpy(wav.astype(np.float32))


def audio_collate(items: list[torch.Tensor]) -> dict:
    return {"audio": torch.stack(items)}


# ----------------------------------------------------------------------------------------------
# Tasks
# ----------------------------------------------------------------------------------------------


class AuxWrapper(nn.Module):
    """Auxiliary network + the latent normaliser it was trained with (normalised latents in, like
    inside the TTS losses)."""

    def __init__(self, net: nn.Module, latent_dim: int):
        super().__init__()
        self.net = net
        self.normalizer = LatentNormalizer(latent_dim)


def set_stats(module, cfg: GSDConfig, args) -> None:
    if args.synthetic or not cfg.data.latent_stats:
        return
    mean, std = load_latent_stats(cfg.data.latent_stats)
    module.normalizer.set_stats(mean, std)  # GSDModel and AuxWrapper both own a LatentNormalizer
    print(f"latent statistics from {cfg.data.latent_stats}")


def make_sample_fn(tok, cfg: GSDConfig, args, device: str):
    if not args.sample_text:
        return None
    backend = None
    if args.sample_codec:
        from gsd.codec.backends import build_backend

        backend = build_backend(args.sample_codec, device=device)

    def sample(model, step, run_dir):
        from gsd.audio import save_audio
        from gsd.runtime.inference import GSDSynthesizer
        from gsd.training.dataset import save_latents

        synth = GSDSynthesizer(model, tok, backend, device)
        out = Path(run_dir) / "samples"
        for k, text in enumerate(args.sample_text):
            lat, _ = synth.generate_latents(text, variation="natural", seed=k)
            save_latents(out / f"{step:08d}_{k}.safetensors", lat[0])
            if backend is not None:
                save_audio(out / f"{step:08d}_{k}.wav", synth.decode(lat)[0], synth.sample_rate)

    return sample


def run_tts(cfg: GSDConfig, tok, args, device: str) -> None:
    model = GSDModel(cfg.model, tok.vocab_size)
    set_stats(model, cfg, args)
    params = count_parameters(model)
    print("parameters:", {k: f"{v / 1e6:.2f}M" for k, v in params.items()})
    aux = {}
    if args.aux_recognizer:
        aux["recognizer"] = load_aux_checkpoint(args.aux_recognizer, device)
    if args.aux_speaker:
        aux["speaker"] = load_aux_checkpoint(args.aux_speaker, device)
    if (cfg.loss.semantic > 0) != ("recognizer" in aux) or (cfg.loss.speaker > 0) != ("speaker" in aux):
        print("[warn] loss.semantic / loss.speaker > 0 need --aux-recognizer / --aux-speaker (and vice versa)")
    train, valid, _ = latent_loaders(cfg, tok, args)
    loss_fn = lambda m, b, s: m.compute_losses(b, s, cfg.loss, aux or None)  # noqa: E731
    extra = lambda: {"kind": "gsd", "vocab_size": tok.vocab_size}  # noqa: E731
    trainer = Trainer(model, loss_fn, train, cfg.train, valid, device=device, full_config=cfg,
                      checkpoint_extra=extra, sample_fn=make_sample_fn(tok, cfg, args, device))
    start(trainer, cfg)


def run_latent_asr(cfg: GSDConfig, tok, args, device: str) -> None:
    aux_config = {"latent_dim": cfg.model.latent_dim, "vocab_size": tok.vocab_size, "dim": args.aux_dim,
                  "n_layers": args.aux_layers, "n_heads": max(1, args.aux_dim // 64)}
    model = AuxWrapper(LatentRecognizer(**aux_config), cfg.model.latent_dim)
    set_stats(model, cfg, args)
    train, valid, _ = latent_loaders(cfg, tok, args)

    def loss_fn(m, b, step):
        keep = b["token_mask"].any(1)
        x = m.normalizer.normalize(b["latents"].float())[keep]
        mask, tokens, tmask = b["latent_mask"][keep].bool(), b["tokens"][keep], b["token_mask"][keep].bool()
        loss = m.net.ctc_loss(x, mask, tokens, tmask)
        logs = {"ctc": loss.detach()}
        if not m.training:
            hyps = m.net.greedy_decode(x, mask)
            refs = [tokens[i][tmask[i]].tolist() for i in range(tokens.shape[0])]
            logs["cer"] = torch.tensor(float(np.mean([cer(tok.decode(r), tok.decode(h)) for r, h in zip(refs, hyps)])))
        return loss, logs

    extra = lambda: {"kind": "latent_asr", "aux_config": aux_config}  # noqa: E731
    start(Trainer(model, loss_fn, train, cfg.train, valid, device=device, full_config=cfg, checkpoint_extra=extra), cfg)


def run_latent_spk(cfg: GSDConfig, tok, args, device: str) -> None:
    train, valid, train_ds = latent_loaders(cfg, tok, args)
    if args.synthetic:
        speakers = [f"syn{i}" for i in range(train_ds.n_speakers)]
    else:
        speakers = sorted(train_ds.by_speaker)
    index = {s: i for i, s in enumerate(speakers)}
    aux_config = {"latent_dim": cfg.model.latent_dim, "dim": args.aux_dim, "emb_dim": 192, "n_speakers": len(speakers)}
    model = AuxWrapper(LatentSpeakerEncoder(**aux_config), cfg.model.latent_dim)
    set_stats(model, cfg, args)
    print(f"{len(speakers)} training speakers")

    def loss_fn(m, b, step):
        labels = torch.tensor([index.get(s, -1) for s in b["speakers"]], device=b["latents"].device)
        keep = labels >= 0
        if not keep.any():
            zero = m.normalizer.mean.sum() * 0.0
            return zero, {"aam": zero.detach()}
        x = m.normalizer.normalize(b["latents"].float())[keep]
        emb = m.net(x, b["latent_mask"][keep].bool())
        loss, acc = m.net.aam_loss(emb, labels[keep])
        return loss, {"aam": loss.detach(), "acc": acc.detach()}

    extra = lambda: {"kind": "latent_spk", "aux_config": aux_config, "speakers": speakers}  # noqa: E731
    start(Trainer(model, loss_fn, train, cfg.train, valid, device=device, full_config=cfg, checkpoint_extra=extra), cfg)


def run_codec(cfg: GSDConfig, args, device: str) -> None:
    sr = cfg.codec.sample_rate
    if args.synthetic:
        ds: Dataset = SyntheticAudio(sr, args.segment_s)
    else:
        manifest = args.audio_manifest or cfg.data.train_manifest
        if not manifest:
            raise SystemExit("--audio-manifest (or data.train_manifest) is required for the codec")
        ds = AudioCrops(manifest, sr, args.segment_s)
    loader = DataLoader(ds, batch_size=cfg.train.batch_size, shuffle=True, collate_fn=audio_collate,
                        num_workers=cfg.train.num_workers, drop_last=len(ds) >= cfg.train.batch_size)
    path = train_codec(cfg, loader, cfg.train.max_steps, device=device, disc_start=args.disc_start)
    print(f"codec checkpoint: {path}  (use it as --codec gsd:{path})")


def start(trainer: Trainer, cfg: GSDConfig) -> None:
    latest = trainer.run_dir / "latest.pt"
    kind = trainer.checkpoint_extra()["kind"] if trainer.checkpoint_extra else "gsd"
    if latest.exists():
        found = torch.load(latest, map_location="cpu", weights_only=False).get("kind", "gsd")
        if found != kind:
            raise SystemExit(f"{latest} holds a '{found}' checkpoint, this task trains '{kind}': use another train.run_dir")
    save_config(cfg, trainer.run_dir / "config.yaml")
    if trainer.resume():
        print(f"resumed from {trainer.run_dir / 'latest.pt'} at step {trainer.step}")
    elif cfg.train.init_from:
        print(f"warm start from {cfg.train.init_from}:", {k: (v if isinstance(v, int) else len(v))
                                                          for k, v in trainer.warm_start(cfg.train.init_from).items()})
    trainer.train()
    print(f"done: {trainer.run_dir / 'latest.pt'}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("overrides", nargs="*", help="config overrides key.sub=value")
    ap.add_argument("--config", default=None)
    ap.add_argument("--task", choices=["tts", "codec", "latent_asr", "latent_spk"], default="tts")
    ap.add_argument("--synthetic", action="store_true", help="toy data generated on the fly (no files needed)")
    ap.add_argument("--synthetic-items", type=int, default=256)
    ap.add_argument("--device", default=None)
    ap.add_argument("--aux-recognizer", default=None, help="latent_asr checkpoint for the Semantic loss")
    ap.add_argument("--aux-speaker", default=None, help="latent_spk checkpoint for the Speaker loss")
    ap.add_argument("--aux-dim", type=int, default=384)
    ap.add_argument("--aux-layers", type=int, default=6)
    ap.add_argument("--audio-manifest", default=None, help="codec: manifest with audio paths")
    ap.add_argument("--segment-s", type=float, default=1.0, help="codec: training crop length")
    ap.add_argument("--disc-start", type=int, default=2000, help="codec: step at which the GAN losses start")
    ap.add_argument("--sample-text", nargs="*", default=[], help="tts: texts to synthesise at every evaluation")
    ap.add_argument("--sample-codec", default=None, help="tts: codec to decode the samples to wav")
    args = ap.parse_args(argv)

    cfg = load_config(args.config, args.overrides)
    if args.task != "tts" and not any(o.startswith("train.run_dir=") for o in args.overrides):
        cfg.train.run_dir = str(Path(cfg.train.run_dir).parent / args.task)
    tok_spec = cfg.data.tokenizer
    if tok_spec not in ("", "char") and Path(tok_spec).exists():
        cfg.data.tokenizer = str(Path(tok_spec).resolve())  # checkpoints stay usable from any folder
    random.seed(cfg.train.seed)
    np.random.seed(cfg.train.seed)
    torch.manual_seed(cfg.train.seed)
    device = pick_device(args.device)
    if args.task == "codec":
        run_codec(cfg, args, device)
        return 0
    tok = build_tokenizer(cfg.data.tokenizer)
    {"tts": run_tts, "latent_asr": run_latent_asr, "latent_spk": run_latent_spk}[args.task](cfg, tok, args, device)
    return 0


if __name__ == "__main__":
    sys.exit(main())
