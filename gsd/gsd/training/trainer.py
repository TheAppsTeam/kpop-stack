"""Training loops: one generic trainer (GSD model and the auxiliary latent models) and the codec GAN loop.

Features: AdamW with decoupled weight decay (no decay on norms, biases, embeddings), linear warm-up then
cosine or constant schedule, EMA of weights (used for evaluation and inference), bf16/fp16 autocast,
gradient accumulation and clipping, atomic checkpoints with rotation, resume, JSONL logs.
"""

from __future__ import annotations

import contextlib
import json
import math
import time
from pathlib import Path
from typing import Callable, Iterable, Optional

import torch
import torch.nn as nn

from gsd.config import GSDConfig, TrainConfig, config_to_dict
from gsd.training.dataset import move_batch


def param_groups(model: nn.Module, weight_decay: float) -> list[dict]:
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.dim() < 2 or "norm" in name or name.endswith(".bias") or "emb" in name or "table" in name:
            no_decay.append(p)
        else:
            decay.append(p)
    return [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}]


def lr_lambda(tc: TrainConfig) -> Callable[[int], float]:
    def fn(step: int) -> float:
        if step < tc.warmup_steps:
            return (step + 1) / max(1, tc.warmup_steps)
        if tc.schedule == "constant":
            return 1.0
        progress = min(1.0, (step - tc.warmup_steps) / max(1, tc.max_steps - tc.warmup_steps))
        return tc.min_lr_ratio + (1 - tc.min_lr_ratio) * 0.5 * (1 + math.cos(math.pi * progress))

    return fn


class EMA:
    """Exponential moving average of parameters (float32 shadow) + copies of buffers."""

    def __init__(self, model: nn.Module, decay: float = 0.999):
        self.decay = decay
        self.shadow = {k: v.detach().float().clone() for k, v in model.state_dict().items()}
        self.param_names = {n for n, _ in model.named_parameters()}

    @torch.no_grad()
    def update(self, model: nn.Module, step: Optional[int] = None) -> None:
        d = self.decay if step is None else min(self.decay, (1 + step) / (10 + step))
        for k, v in model.state_dict().items():
            if k in self.param_names and v.dtype.is_floating_point:
                self.shadow[k].mul_(d).add_(v.detach().float(), alpha=1 - d)
            else:
                self.shadow[k] = v.detach().clone() if not v.dtype.is_floating_point else v.detach().float().clone()

    def state_dict(self) -> dict:
        return {k: v.clone() for k, v in self.shadow.items()}

    def load_state_dict(self, state: dict) -> None:
        self.shadow = {k: v.float().clone() if v.dtype.is_floating_point else v.clone() for k, v in state.items()}

    @contextlib.contextmanager
    def apply_to(self, model: nn.Module):
        backup = {k: v.detach().clone() for k, v in model.state_dict().items()}
        model.load_state_dict({k: v.to(backup[k].dtype) for k, v in self.shadow.items()})
        try:
            yield model
        finally:
            model.load_state_dict(backup)


def autocast_context(device: torch.device, precision: str):
    if device.type == "cuda" and precision in ("bf16", "fp16"):
        dtype = torch.bfloat16 if precision == "bf16" else torch.float16
        return torch.autocast("cuda", dtype=dtype)
    return contextlib.nullcontext()


class Trainer:
    """Generic loop. ``loss_fn(model, batch, step) -> (loss, logs)``."""

    def __init__(
        self,
        model: nn.Module,
        loss_fn: Callable,
        train_loader: Iterable,
        tc: TrainConfig,
        valid_loader: Optional[Iterable] = None,
        device: Optional[str] = None,
        full_config: Optional[GSDConfig] = None,
        checkpoint_extra: Optional[Callable[[], dict]] = None,
        sample_fn: Optional[Callable] = None,
    ):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model = model.to(self.device)
        self.loss_fn = loss_fn
        self.train_loader = train_loader
        self.valid_loader = valid_loader
        self.tc = tc
        self.full_config = full_config
        self.checkpoint_extra = checkpoint_extra
        self.sample_fn = sample_fn
        fused = self.device.type == "cuda"
        self.opt = torch.optim.AdamW(
            param_groups(model, tc.weight_decay), lr=tc.lr, betas=tuple(tc.betas), fused=fused
        )
        self.sched = torch.optim.lr_scheduler.LambdaLR(self.opt, lr_lambda(tc))
        self.ema = EMA(model, tc.ema_decay) if tc.ema_decay > 0 else None
        self.precision = tc.precision if self.device.type == "cuda" else "fp32"
        self.scaler = torch.amp.GradScaler("cuda") if self.precision == "fp16" else None
        self.run_dir = Path(tc.run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.log_path = self.run_dir / "log.jsonl"
        self.step = 0
        self.epoch = 0

    # -- checkpoints ----------------------------------------------------------------------------
    def checkpoint_path(self, step: int) -> Path:
        return self.run_dir / f"ckpt_{step:08d}.pt"

    def save(self, path: Optional[Path] = None) -> Path:
        path = Path(path) if path else self.checkpoint_path(self.step)
        payload = {
            "model": self.model.state_dict(),
            "optimizer": self.opt.state_dict(),
            "scheduler": self.sched.state_dict(),
            "step": self.step,
            "epoch": self.epoch,
        }
        if self.ema is not None:
            payload["ema"] = self.ema.state_dict()
        if self.full_config is not None:
            payload["config"] = config_to_dict(self.full_config)
        if self.checkpoint_extra is not None:
            payload.update(self.checkpoint_extra())
        tmp = path.with_suffix(".tmp")
        torch.save(payload, tmp)
        tmp.replace(path)
        latest = self.run_dir / "latest.pt"
        if latest.exists() or latest.is_symlink():
            latest.unlink()
        try:
            latest.symlink_to(path.name)
        except OSError:
            torch.save(payload, latest)
        ckpts = sorted(self.run_dir.glob("ckpt_*.pt"))
        for old in ckpts[: max(0, len(ckpts) - self.tc.keep_ckpts)]:
            old.unlink(missing_ok=True)
        return path

    def resume(self, path: Optional[Path] = None) -> bool:
        path = Path(path) if path else self.run_dir / "latest.pt"
        if not path.exists():
            return False
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        self.model.load_state_dict(ckpt["model"])
        self.opt.load_state_dict(ckpt["optimizer"])
        self.sched.load_state_dict(ckpt["scheduler"])
        if self.ema is not None and "ema" in ckpt:
            self.ema.load_state_dict(ckpt["ema"])
        self.step = int(ckpt.get("step", 0))
        self.epoch = int(ckpt.get("epoch", 0))
        return True

    def warm_start(self, path: str) -> dict:
        """Non-strict load (e.g. from a smaller/older run); reports missing/unexpected keys.

        Embedding tables that grew (more symbols in the alphabet, more languages, more enrolled
        voices) keep the rows of the checkpoint; the new rows keep their fresh initialisation."""
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        state = ckpt.get("ema") or ckpt.get("model") or ckpt
        own = self.model.state_dict()
        tables = {f"{name}.weight" for name, m in self.model.named_modules() if isinstance(m, torch.nn.Embedding)}
        compatible, grown = {}, []
        for k, v in state.items():
            if k not in own:
                continue
            if own[k].shape == v.shape:
                compatible[k] = v
            elif k in tables and v.dim() == 2 and own[k].shape[1] == v.shape[1]:
                merged = own[k].clone()
                n = min(merged.shape[0], v.shape[0])
                merged[:n] = v[:n].to(merged)
                compatible[k] = merged
                grown.append(k)
        result = self.model.load_state_dict(compatible, strict=False)
        if self.ema is not None:
            self.ema = EMA(self.model, self.tc.ema_decay)
        return {"loaded": len(compatible), "grown": grown, "missing": list(result.missing_keys),
                "skipped": [k for k in state if k not in compatible]}

    # -- logging --------------------------------------------------------------------------------
    def log(self, record: dict) -> None:
        clean = {k: (float(v) if torch.is_tensor(v) or (isinstance(v, float) or (isinstance(v, int) and k != "step"))
                     else v) for k, v in record.items()}
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(clean, ensure_ascii=False) + "\n")
        keys = [k for k in clean if k not in ("step", "time", "split")]
        msg = " ".join(f"{k}={clean[k]:.4g}" for k in keys if isinstance(clean[k], float))
        print(f"[{clean.get('split', 'train')} {clean.get('step', self.step)}] {msg}", flush=True)

    # -- loops ----------------------------------------------------------------------------------
    def _batches(self):
        while True:
            sampler = getattr(self.train_loader, "batch_sampler", None)
            if sampler is not None and hasattr(sampler, "set_epoch"):
                sampler.set_epoch(self.epoch)
            for batch in self.train_loader:
                yield batch
            self.epoch += 1

    @torch.no_grad()
    def evaluate(self, max_batches: int = 50) -> dict:
        if self.valid_loader is None:
            return {}
        ctx = self.ema.apply_to(self.model) if self.ema is not None else contextlib.nullcontext()
        sums: dict = {}
        n = 0
        with ctx:
            self.model.eval()
            for i, batch in enumerate(self.valid_loader):
                if i >= max_batches:
                    break
                batch = move_batch(batch, self.device)
                with autocast_context(self.device, self.precision):
                    _, logs = self.loss_fn(self.model, batch, self.step)
                for k, v in logs.items():
                    sums[k] = sums.get(k, 0.0) + float(v)
                n += 1
            if self.sample_fn is not None:
                self.sample_fn(self.model, self.step, self.run_dir)
            self.model.train()
        return {k: v / max(n, 1) for k, v in sums.items()}

    def train(self, max_steps: Optional[int] = None) -> None:
        tc = self.tc
        max_steps = max_steps or tc.max_steps
        self.model.train()
        it = self._batches()
        t0 = time.time()
        acc: dict = {}
        n_acc = 0
        while self.step < max_steps:
            self.opt.zero_grad(set_to_none=True)
            for _ in range(tc.grad_accum):
                batch = move_batch(next(it), self.device)
                with autocast_context(self.device, self.precision):
                    loss, logs = self.loss_fn(self.model, batch, self.step)
                loss = loss / tc.grad_accum
                if self.scaler is not None:
                    self.scaler.scale(loss).backward()
                else:
                    loss.backward()
                for k, v in logs.items():
                    acc[k] = acc.get(k, 0.0) + float(v) / tc.grad_accum
            if self.scaler is not None:
                self.scaler.unscale_(self.opt)
            gnorm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), tc.grad_clip)
            if not torch.isfinite(gnorm):
                print(f"[warn] non-finite gradient at step {self.step}, skipping update", flush=True)
                self.opt.zero_grad(set_to_none=True)
                if self.scaler is not None:
                    self.scaler.update()
                self.step += 1
                continue
            if self.scaler is not None:
                self.scaler.step(self.opt)
                self.scaler.update()
            else:
                self.opt.step()
            self.sched.step()
            if self.ema is not None:
                self.ema.update(self.model, self.step)
            self.step += 1
            n_acc += 1
            acc["grad_norm"] = acc.get("grad_norm", 0.0) + float(gnorm)
            if self.step % tc.log_every == 0 or self.step == max_steps:
                rec = {k: v / n_acc for k, v in acc.items()}
                rec.update(step=self.step, lr=self.sched.get_last_lr()[0], time=time.time() - t0, split="train")
                self.log(rec)
                acc, n_acc = {}, 0
            if self.valid_loader is not None and self.step % tc.eval_every == 0:
                rec = self.evaluate()
                rec.update(step=self.step, split="valid")
                self.log(rec)
            if self.step % tc.ckpt_every == 0 or self.step == max_steps:
                self.save()


# ----------------------------------------------------------------------------------------------
# Codec (VAE + GAN)
# ----------------------------------------------------------------------------------------------


def train_codec(
    cfg: GSDConfig,
    loader: Iterable,
    max_steps: int,
    device: Optional[str] = None,
    disc_start: int = 2000,
    resume: bool = True,
) -> Path:
    """Train the own streaming VAE codec. Batches are dicts with "audio" (B, N) at cfg.codec.sample_rate."""
    from gsd.codec.vae import (
        LatentCodec,
        LogMel,
        MultiScaleSTFTDiscriminator,
        codec_generator_losses,
        discriminator_loss,
    )

    tc = cfg.train
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    codec = LatentCodec(cfg.codec).to(dev)
    disc = MultiScaleSTFTDiscriminator().to(dev)
    mel = LogMel(cfg.codec.sample_rate).to(dev)
    opt_g = torch.optim.AdamW(codec.parameters(), lr=tc.lr, betas=(0.8, 0.99))
    opt_d = torch.optim.AdamW(disc.parameters(), lr=tc.lr, betas=(0.8, 0.99))
    run = Path(tc.run_dir)
    run.mkdir(parents=True, exist_ok=True)
    step = 0
    latest = run / "codec_latest.pt"
    if resume and latest.exists():
        ck = torch.load(latest, map_location="cpu", weights_only=False)
        codec.load_state_dict(ck["model"])
        disc.load_state_dict(ck["disc"])
        opt_g.load_state_dict(ck["opt_g"])
        opt_d.load_state_dict(ck["opt_d"])
        step = int(ck["step"])
    log = open(run / "codec_log.jsonl", "a", encoding="utf-8")
    t0 = time.time()

    def batches():
        while True:
            yield from loader

    for batch in batches():
        if step >= max_steps:
            break
        wav = batch["audio"].to(dev)
        use_adv = step >= disc_start
        total, recon, target, logs = codec_generator_losses(codec, wav, mel, disc if use_adv else None)
        opt_g.zero_grad(set_to_none=True)
        total.backward()
        torch.nn.utils.clip_grad_norm_(codec.parameters(), tc.grad_clip * 10)
        opt_g.step()
        if use_adv:
            real_logits, _ = disc(target)
            fake_logits, _ = disc(recon.detach())
            d_loss = discriminator_loss(real_logits, fake_logits)
            opt_d.zero_grad(set_to_none=True)
            d_loss.backward()
            opt_d.step()
            logs["disc"] = d_loss.detach()
        step += 1
        if step % tc.log_every == 0:
            rec = {k: float(v) for k, v in logs.items()}
            rec.update(step=step, time=time.time() - t0)
            log.write(json.dumps(rec) + "\n")
            log.flush()
            print(f"[codec {step}] " + " ".join(f"{k}={v:.4g}" for k, v in rec.items() if k != "step"), flush=True)
        if step % tc.ckpt_every == 0 or step == max_steps:
            payload = {
                "kind": "codec",
                "model": codec.state_dict(),
                "disc": disc.state_dict(),
                "opt_g": opt_g.state_dict(),
                "opt_d": opt_d.state_dict(),
                "step": step,
                "codec_config": config_to_dict(cfg.codec),
            }
            torch.save(payload, run / "codec_tmp.pt")
            (run / "codec_tmp.pt").replace(latest)
    log.close()
    return latest
