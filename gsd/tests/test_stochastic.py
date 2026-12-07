import math

import torch

from gsd.config import HierarchyConfig, StateConfig
from gsd.core.stochastic_state import (
    CorrelatedNoise,
    DynamicSpeechState,
    HierarchicalLatents,
    free_bits,
    kl_normal,
    ou_sequence,
    rho_from_timescale,
)


def test_ou_noise_statistics():
    rho = rho_from_timescale(0.5, 12.5)
    assert abs(rho - math.exp(-1 / 6.25)) < 1e-9
    x = ou_sequence(64, 400, 4, rho)
    assert abs(x.var().item() - 1.0) < 0.1  # stationary unit variance
    lag1 = (x[:, 1:] * x[:, :-1]).mean().item()
    assert abs(lag1 - rho) < 0.05
    white = CorrelatedNoise((3,), 0.0)
    assert white.next().shape == (3,)


def test_kl_and_free_bits():
    mu, lv = torch.zeros(5, 3), torch.zeros(5, 3)
    assert torch.allclose(kl_normal(mu, lv), torch.zeros(5, 3))
    kl = torch.rand(5, 3) * 0.01
    clamped, raw = free_bits(kl, None, 0.05)
    assert abs(clamped.item() - 0.15) < 1e-6 and raw.item() < clamped.item()
    mask = torch.zeros(5, dtype=torch.bool)
    zero, _ = free_bits(kl, mask, 0.05)
    assert zero.item() == 0.0


def test_hierarchy_shapes_and_unaligned_words():
    cfg = HierarchyConfig(conv_dim=4, utt_dim=6, word_dim=3, word_prior_layers=1)
    h = HierarchicalLatents(latent_dim=8, d_model=32, voice_dim=16, cfg=cfg)
    B, T, W = 2, 20, 4
    lat = torch.randn(B, T, 8)
    mask = torch.ones(B, T, dtype=torch.bool)
    spans = torch.tensor([[[0, 5], [5, 10], [10, 15], [15, 20]]] * B)
    span_ok = torch.tensor([[True, True, False, True], [True, True, True, True]])
    word_mask = torch.tensor([[True] * 4, [True, True, True, False]])
    z, kl, stats = h.forward_train(lat, mask, torch.randn(B, 32), torch.randn(B, 16), torch.randn(B, W, 32), spans, word_mask, span_ok, lat[:, :6], mask[:, :6])
    assert z["conv"].shape == (B, 4) and z["utt"].shape == (B, 6) and z["word"].shape == (B, W, 3)
    assert set(kl) == {"conv", "utt", "word"}
    prior = h.sample_prior(torch.randn(B, 32), torch.randn(B, 16), torch.randn(B, W, 32), word_mask, (0.0, 0.0, 0.0))
    assert prior["word"].shape == (B, W, 3)
    assert torch.allclose(prior["conv"], torch.zeros(B, 4))


def test_dynamic_state_drifts_to_steered_target():
    cfg = StateConfig(dim=8, init_kappa=0.2)
    st = DynamicSpeechState(obs_dim=5, cond_dim=10, cfg=cfg)
    with torch.no_grad():  # make the GRU a near-identity so drift dominates
        st.cell.weight_ih.zero_()
        st.cell.weight_hh.zero_()
        st.cell.bias_ih.zero_()
        st.cell.bias_hh.zero_()
        st.cell.bias_ih[8:16] = 20.0  # update gate ~1 -> keep previous state
    cond = torch.randn(1, 10)
    _, mu = st.initial(cond)
    mu = st.steer_target(mu, {"energy": 0.5})
    states, final = st(torch.zeros(1, 60, 5), cond, mu=mu)
    energy = st.probe(states)[0, :, st.target_names.index("energy")]
    assert abs(energy[-1].item() - 0.5) < 0.05
    assert abs(energy[0].item() - 0.5) > abs(energy[-1].item() - 0.5)  # gradual drift, not a jump
