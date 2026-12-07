import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from gsd.config import load_config  # noqa: E402
from gsd.text.tokenizer import CharTokenizer  # noqa: E402


@pytest.fixture(autouse=True)
def _seed():
    torch.manual_seed(0)
    np.random.seed(0)


@pytest.fixture
def tiny_cfg():
    return load_config(ROOT / "configs" / "tiny.yaml")


@pytest.fixture
def tok():
    return CharTokenizer()


class FakeBackend:
    """Deterministic linear 'codec' for runtime tests: 80 ms frames <-> 32-dim latents."""

    def __init__(self, sample_rate=24000, frame_rate=12.5, latent_dim=32, seed=0):
        g = torch.Generator().manual_seed(seed)
        self.sample_rate = sample_rate
        self.frame_rate = frame_rate
        self.latent_dim = latent_dim
        self.hop = int(sample_rate / frame_rate)
        self.enc = torch.randn(self.hop, latent_dim, generator=g) / self.hop**0.5
        self.dec = torch.randn(latent_dim, self.hop, generator=g) * 0.01

    def encode(self, wav):
        x = torch.as_tensor(np.asarray(wav, dtype=np.float32)).reshape(1, -1)
        n = x.shape[1] // self.hop
        return (x[:, : n * self.hop].reshape(1, n, self.hop) @ self.enc).float()

    def decode(self, latents):
        return (latents.float() @ self.dec).reshape(latents.shape[0], -1)

    def new_stream(self, batch=1, max_frames=4096):
        return None

    def decode_step(self, latents, state):
        return self.decode(latents), state


@pytest.fixture
def fake_backend():
    return FakeBackend()
