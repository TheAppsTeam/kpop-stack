"""Streaming convolution primitives with *exact* chunked equivalence.

Every module implements ``forward(x)`` (whole signal) and ``stream(x, state) -> (y, state)``.
Feeding a signal chunk by chunk through ``stream`` gives bit-for-bit (up to float rounding) the same
output as ``forward`` on the whole signal; tests/test_codec.py checks this. Chunks must be multiples
of the module's total stride.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.parametrizations import weight_norm


class StreamingModule(nn.Module):
    def init_state(self, batch: int, device=None, dtype=torch.float32) -> Any:
        return None

    def stream(self, x: torch.Tensor, state: Any):
        return self(x), state


class CausalConv1d(StreamingModule):
    """Causal (optionally strided / dilated) conv. Output frame n sees inputs up to n * stride + stride - 1."""

    def __init__(self, cin: int, cout: int, kernel: int, stride: int = 1, dilation: int = 1, bias: bool = True):
        super().__init__()
        self.left = (kernel - 1) * dilation - (stride - 1)
        if self.left < 0:
            raise ValueError("kernel too small for stride (use kernel >= stride)")
        self.cin = cin
        self.stride = stride
        self.conv = weight_norm(nn.Conv1d(cin, cout, kernel, stride=stride, dilation=dilation, bias=bias))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(F.pad(x, (self.left, 0)))

    def init_state(self, batch: int, device=None, dtype=torch.float32):
        return torch.zeros(batch, self.cin, self.left, device=device, dtype=dtype)

    def stream(self, x: torch.Tensor, state: torch.Tensor):
        if x.shape[-1] % self.stride != 0:
            raise ValueError(f"chunk length {x.shape[-1]} must be a multiple of stride {self.stride}")
        xx = torch.cat([state, x], dim=-1)
        y = self.conv(xx)
        return y, xx[..., xx.shape[-1] - self.left :]


class CausalConvTranspose1d(StreamingModule):
    """Causal transposed conv (upsampling by ``stride``); output sample j depends on frames <= j // stride."""

    def __init__(self, cin: int, cout: int, kernel: int, stride: int):
        super().__init__()
        if not stride <= kernel <= 2 * stride:
            raise ValueError("need stride <= kernel <= 2 * stride")
        self.stride = stride
        self.cout = cout
        self.trim = kernel - stride
        self.conv = weight_norm(nn.ConvTranspose1d(cin, cout, kernel, stride=stride))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.conv(x)
        return y[..., : y.shape[-1] - self.trim] if self.trim > 0 else y

    def init_state(self, batch: int, device=None, dtype=torch.float32):
        return torch.zeros(batch, self.cout, self.trim, device=device, dtype=dtype)

    def stream(self, x: torch.Tensor, state: torch.Tensor):
        y = F.conv_transpose1d(x, self.conv.weight, None, stride=self.stride)
        n_out = x.shape[-1] * self.stride
        if self.trim > 0:
            y = torch.cat([y[..., : self.trim] + state, y[..., self.trim :]], dim=-1)
        out, new_state = y[..., :n_out], y[..., n_out:]
        if self.conv.bias is not None:
            out = out + self.conv.bias[None, :, None]
        return out, new_state


class ResidualUnit(StreamingModule):
    def __init__(self, channels: int, kernel: int = 3, dilation: int = 1):
        super().__init__()
        self.act1 = nn.ELU()
        self.conv1 = CausalConv1d(channels, channels, kernel, dilation=dilation)
        self.act2 = nn.ELU()
        self.conv2 = CausalConv1d(channels, channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.conv2(self.act2(self.conv1(self.act1(x))))

    def init_state(self, batch: int, device=None, dtype=torch.float32):
        return [self.conv1.init_state(batch, device, dtype), self.conv2.init_state(batch, device, dtype)]

    def stream(self, x: torch.Tensor, state):
        h, s1 = self.conv1.stream(self.act1(x), state[0])
        h, s2 = self.conv2.stream(self.act2(h), state[1])
        return x + h, [s1, s2]


class StreamingSequential(StreamingModule):
    def __init__(self, *modules: nn.Module):
        super().__init__()
        self.mods = nn.ModuleList(modules)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for m in self.mods:
            x = m(x)
        return x

    def init_state(self, batch: int, device=None, dtype=torch.float32):
        return [m.init_state(batch, device, dtype) if isinstance(m, StreamingModule) else None for m in self.mods]

    def stream(self, x: torch.Tensor, state):
        new_state = []
        for m, s in zip(self.mods, state):
            if isinstance(m, StreamingModule):
                x, s = m.stream(x, s)
            else:
                x = m(x)
            new_state.append(s)
        return x, new_state
