"""CPU deployment helpers: dynamic int8 quantisation and a quick speed check.

Pocket TTS shows that a ~100M-parameter continuous-latent model runs faster than real time on a laptop
CPU. GSD keeps the same budget: the backbone and flow head are Linear-heavy, so dynamic int8
quantisation of ``nn.Linear`` gives most of the gain with no calibration data.
"""

from __future__ import annotations

import copy
import time

import torch
import torch.nn as nn


def quantize_dynamic_int8(model: nn.Module, inplace: bool = False) -> nn.Module:
    target = model if inplace else copy.deepcopy(model)
    target.eval()
    try:
        from torch.ao.quantization import quantize_dynamic
    except ImportError:  # very old torch
        from torch.quantization import quantize_dynamic
    return quantize_dynamic(target, {nn.Linear}, dtype=torch.qint8, inplace=True)


def model_size_mb(model: nn.Module) -> float:
    total = 0
    for t in list(model.state_dict().values()):
        if torch.is_tensor(t):
            total += t.numel() * t.element_size()
    return total / 2**20


@torch.no_grad()
def frames_per_second(model, prepare_inputs: dict, n_frames: int = 50) -> float:
    """Generation speed in latent frames/s (real time = model.cfg.frame_rate frames/s)."""
    gs = model.prepare(**prepare_inputs)
    model.step(gs)  # warm-up
    t0 = time.perf_counter()
    for _ in range(n_frames):
        model.step(gs)
    return n_frames / (time.perf_counter() - t0)
