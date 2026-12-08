"""Configuration dataclasses for GSD.

Every experiment is described by one YAML file (see ``configs/``) that maps onto
:class:`GSDConfig`. Unknown keys raise an error, so typos never silently fall back to defaults.
Dotted overrides (``model.d_model=768``) can be applied on the command line. ``extends: other.yaml``
(path relative to the file) takes another config as the base and changes only what is listed.
"""

from __future__ import annotations

import dataclasses
import math
import types
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Sequence, Union, get_args, get_origin, get_type_hints

import yaml


@dataclass
class CodecConfig:
    """Own streaming VAE codec (used when not relying on the Pocket TTS / Mimi latent space)."""

    sample_rate: int = 24000
    latent_dim: int = 32
    strides: tuple[int, ...] = (2, 4, 5, 6, 8)  # hop = 1920 samples -> 12.5 Hz at 24 kHz
    channels: int = 32
    max_channels: int = 512
    kernel_size: int = 7
    dilations: tuple[int, ...] = (1, 3, 9)
    kl_weight: float = 1e-4
    mel_weight: float = 15.0
    stft_weight: float = 1.0
    adv_weight: float = 1.0
    feat_weight: float = 2.0

    @property
    def hop(self) -> int:
        return int(math.prod(self.strides))

    @property
    def frame_rate(self) -> float:
        return self.sample_rate / self.hop


@dataclass
class TextConfig:
    n_layers: int = 4
    n_heads: int = 8
    n_conv: int = 3
    conv_kernel: int = 5
    lookahead: Optional[int] = None  # None: full bidirectional context (reading mode)
    semantic_dim: int = 0  # >0: accept external LM embeddings as extra memory tokens
    dropout: float = 0.1


@dataclass
class VoiceConfig:
    dim: int = 256
    hidden: int = 256
    n_layers: int = 3
    n_enrolled: int = 0  # >0: learned table of known voices (like a writer embedding in PenGPT)


@dataclass
class StateConfig:
    dim: int = 64
    # The first len(targets) dimensions are tied to interpretable, automatically measured quantities.
    targets: tuple[str, ...] = ("f0_level", "f0_range", "energy", "activity", "rate")
    probe_window: int = 12  # frames (~1 s) of upcoming speech summarised by the probes
    init_kappa: float = 0.05  # initial relaxation rate towards the intent target per frame
    train_noise: float = 0.02  # state noise during training (robustness)
    infer_noise: float = 0.05  # state noise at inference (scaled by the variation knob)
    noise_tau_s: float = 2.0  # correlation time of the state noise (Ornstein-Uhlenbeck)


@dataclass
class HierarchyConfig:
    conv_dim: int = 16  # conversation-level latent (mood, manner)
    utt_dim: int = 32  # utterance/sentence-level latent (tempo, intonation plan)
    word_dim: int = 8  # word-level latent (duration, stress, pronunciation variant)
    free_bits: float = 0.05  # nats per latent dimension
    word_prior_layers: int = 2
    prominence_hint_prob: float = 0.5  # training: probability to expose emphasis hints


@dataclass
class FlowConfig:
    width: int = 512
    n_layers: int = 6
    batch_multiplier: int = 4  # noise levels sampled per frame (CALM trick)
    steps: int = 8  # Euler steps at inference
    time_sampling: str = "logit_normal"  # or "uniform"


@dataclass
class ModelConfig:
    latent_dim: int = 32  # matches Pocket TTS Mimi-VAE inner_dim
    frame_rate: float = 12.5
    d_model: int = 512
    n_layers: int = 12
    n_heads: int = 8
    ffn_mult: float = 4.0
    dropout: float = 0.0
    cross_attention_every: int = 1
    gradient_checkpointing: bool = False
    text: TextConfig = field(default_factory=TextConfig)
    voice: VoiceConfig = field(default_factory=VoiceConfig)
    state: StateConfig = field(default_factory=StateConfig)
    hierarchy: HierarchyConfig = field(default_factory=HierarchyConfig)
    flow: FlowConfig = field(default_factory=FlowConfig)
    prosody_subframes: int = 4  # prosody at 50 Hz = 4 sub-frames per 12.5 Hz latent frame
    articulatory_dim: int = 0  # e.g. 14 for SPARC (12 EMA + pitch + loudness) per sub-frame
    memory_tokens: int = 8
    memory_max_utts: int = 16
    duplex: bool = False
    vap_bins_s: tuple[float, ...] = (0.2, 0.4, 0.6, 0.8)
    use_breath: bool = True
    # language codes the model speaks (gsd/text/languages.py); with more than one, a learned language
    # embedding conditions the text encoder and the global condition. Append new languages at the end
    # (the index is the embedding row), e.g. [ru, uk].
    languages: tuple[str, ...] = ("ru",)
    # discourse features per word (gsd/text/context.py: new/given word, question type, parenthetical,
    # position in sentence and text ...): 0 = off, 15 = on. They condition the word-latent prior through
    # a zero-initialised projection, so the random variation is centred on a reading that fits the text.
    context_features: int = 0
    input_noise: float = 0.0  # std of Gaussian noise on previous-frame inputs in training (CALM-style robustness)
    text_dropout: float = 0.1  # conditioning dropout for classifier-free guidance
    voice_dropout: float = 0.1


@dataclass
class LossConfig:
    flow: float = 1.0
    stop: float = 0.1
    stop_pos_weight: float = 5.0  # the single end frame is rare: up-weight it
    prosody: float = 0.1
    kl: float = 0.01
    kl_warmup_steps: int = 10000
    state_probe: float = 0.05
    state_smooth: float = 0.01
    prominence: float = 0.05
    breath: float = 0.05
    vap: float = 0.1
    articulatory: float = 0.1
    speaker: float = 0.0  # needs a frozen LatentSpeakerEncoder (training/aux_models.py)
    semantic: float = 0.0  # needs a frozen LatentRecognizer
    distribution: float = 0.0  # MMD prior calibration, needs grouped batches
    guided_attention: float = 0.0
    guided_attention_sigma: float = 0.2
    aux_min_tau: float = 0.3  # speaker/semantic losses only use one-step estimates from tau above this


@dataclass
class TrainConfig:
    lr: float = 2e-4
    min_lr_ratio: float = 0.1
    weight_decay: float = 0.01
    betas: tuple[float, ...] = (0.9, 0.95)
    warmup_steps: int = 1000
    max_steps: int = 400_000
    schedule: str = "cosine"  # or "constant"
    batch_size: int = 32
    grad_accum: int = 1
    grad_clip: float = 1.0
    ema_decay: float = 0.999
    precision: str = "bf16"  # bf16 | fp16 | fp32 (fp32 is forced on CPU)
    log_every: int = 50
    ckpt_every: int = 2500
    eval_every: int = 2500
    keep_ckpts: int = 3
    run_dir: str = "runs/gsd"
    num_workers: int = 4
    seed: int = 0
    init_from: str = ""  # checkpoint to warm-start from (non-strict)


@dataclass
class DataConfig:
    train_manifest: str = ""
    valid_manifest: str = ""
    latent_stats: str = ""  # json with per-dim mean/std of latents
    tokenizer: str = "char"  # "char" or path to a sentencepiece .model
    max_frames: int = 375  # 30 s at 12.5 Hz
    min_frames: int = 6
    ref_frames: tuple[int, ...] = (37, 125)  # voice reference length range (3-10 s)
    use_context: bool = True
    group_batches: bool = False  # pack repeated renditions of the same text (for MMD)
    group_size: int = 4
    default_language: str = ""  # language of records without a "language" field ("" = model.languages[0])
    # balance languages in training: the share of a language in the batches is proportional to
    # hours**alpha (1 = as in the data, 0.5 = flattened, 0 = equal); done by repeating the smaller ones
    language_sampling_alpha: float = 1.0
    max_language_repeat: int = 50  # cap on the repetition factor of a small language


@dataclass
class GSDConfig:
    model: ModelConfig = field(default_factory=ModelConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    data: DataConfig = field(default_factory=DataConfig)
    codec: CodecConfig = field(default_factory=CodecConfig)


# --------------------------------------------------------------------------------------
# YAML <-> dataclass conversion
# --------------------------------------------------------------------------------------


def _is_union(tp: Any) -> bool:
    origin = get_origin(tp)
    return origin is Union or origin is types.UnionType


def _coerce(tp: Any, value: Any) -> Any:
    if value is None:
        return None
    if _is_union(tp):
        args = [a for a in get_args(tp) if a is not type(None)]
        return _coerce(args[0], value) if args else value
    origin = get_origin(tp)
    if origin is tuple and isinstance(value, (list, tuple)):
        args = get_args(tp)
        inner = args[0] if args else Any
        return tuple(_coerce(inner, v) for v in value)
    if tp is float and isinstance(value, int) and not isinstance(value, bool):
        return float(value)
    return value


def _build(cls: type, data: Optional[dict]) -> Any:
    if data is None:
        return cls()
    if not isinstance(data, dict):
        raise TypeError(f"Expected a mapping for {cls.__name__}, got {type(data).__name__}")
    hints = get_type_hints(cls)
    names = {f.name for f in dataclasses.fields(cls)}
    kwargs = {}
    for key, value in data.items():
        if key not in names:
            raise KeyError(f"Unknown config key '{key}' for {cls.__name__}. Allowed: {sorted(names)}")
        tp = hints[key]
        if dataclasses.is_dataclass(tp):
            kwargs[key] = _build(tp, value)
        else:
            kwargs[key] = _coerce(tp, value)
    return cls(**kwargs)


def apply_overrides(data: dict, overrides: Sequence[str]) -> dict:
    """Apply ``a.b.c=value`` overrides (values parsed as YAML) to a nested dict in place."""
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"Override must look like key.sub=value, got '{item}'")
        key, raw = item.split("=", 1)
        parts = key.strip().split(".")
        cur = data
        for part in parts[:-1]:
            cur = cur.setdefault(part, {})
        cur[parts[-1]] = yaml.safe_load(raw)
    return data


def config_from_dict(data: dict) -> GSDConfig:
    return _build(GSDConfig, data)


def config_to_dict(cfg: Any) -> dict:
    def convert(obj: Any) -> Any:
        if dataclasses.is_dataclass(obj):
            return {f.name: convert(getattr(obj, f.name)) for f in dataclasses.fields(obj)}
        if isinstance(obj, tuple):
            return [convert(v) for v in obj]
        return obj

    return convert(cfg)


def _deep_merge(base: dict, over: dict) -> dict:
    out = dict(base)
    for key, value in over.items():
        out[key] = _deep_merge(out[key], value) if isinstance(value, dict) and isinstance(out.get(key), dict) else value
    return out


def read_config_dict(path: Union[str, Path], _seen: Optional[set] = None) -> dict:
    """YAML of a config with its ``extends`` chain resolved (the child wins, nested sections merge)."""
    path = Path(path)
    seen = set(_seen or ())
    if path.resolve() in seen:
        raise ValueError(f"Config inheritance loop at {path}")
    seen.add(path.resolve())
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    parent = data.pop("extends", None)
    if parent:
        data = _deep_merge(read_config_dict(path.parent / parent, seen), data)
    return data


def load_config(path: Optional[Union[str, Path]] = None, overrides: Sequence[str] = ()) -> GSDConfig:
    data: dict = read_config_dict(path) if path is not None else {}
    apply_overrides(data, overrides)
    return config_from_dict(data)


def save_config(cfg: GSDConfig, path: Union[str, Path]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(config_to_dict(cfg), f, sort_keys=False, allow_unicode=True)
