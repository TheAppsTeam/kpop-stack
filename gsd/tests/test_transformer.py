import torch

from gsd.core.transformer import CausalTransformer


def _model():
    torch.manual_seed(0)
    m = CausalTransformer(32, 3, 4, cond_dim=16, cross_every=2).eval()
    with torch.no_grad():  # zero-initialised AdaLN would hide conditioning bugs
        for n, p in m.named_parameters():
            if "mod" in n:
                p.normal_(0, 0.1)
    return m


def test_causality():
    m = _model()
    x = torch.randn(2, 10, 32)
    cond = torch.randn(2, 16)
    mem = torch.randn(2, 5, 32)
    y1, _ = m(x, cond, mem)
    x2 = x.clone()
    x2[:, 6:] += torch.randn(2, 4, 32)
    y2, _ = m(x2, cond, mem)
    assert torch.allclose(y1[:, :6], y2[:, :6], atol=1e-5)
    assert not torch.allclose(y1[:, 6:], y2[:, 6:], atol=1e-3)


def test_kv_cache_matches_full_forward():
    m = _model()
    x = torch.randn(2, 9, 32)
    cond = torch.randn(2, 16)
    mem = torch.randn(2, 5, 32)
    mask = torch.tensor([[True] * 5, [True, True, True, False, False]])
    full, w_full = m(x, cond, mem, mask, need_weights=True)
    cache = m.new_cache()
    outs = []
    for t in range(0, 9, 3):  # chunks of 3 frames
        y, w = m(x[:, t : t + 3], cond, mem, mask, cache=cache, need_weights=True)
        outs.append(y)
    assert torch.allclose(torch.cat(outs, 1), full, atol=1e-5)
    assert cache.length == 9
    assert w_full.shape == (2, 9, 5)
    assert torch.allclose(w_full[1, :, 3:], torch.zeros(9, 2))  # masked memory gets no attention


def test_empty_memory_is_safe():
    m = _model()
    x = torch.randn(1, 4, 32)
    mem = torch.randn(1, 3, 32)
    y, _ = m(x, None, mem, torch.zeros(1, 3, dtype=torch.bool))
    assert torch.isfinite(y).all()
