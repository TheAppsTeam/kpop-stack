import torch

from gsd.core.flow_matching import FlowHead


def test_flow_head_learns_conditional_mapping():
    torch.manual_seed(0)
    head = FlowHead(latent_dim=4, cond_dim=8, width=64, n_layers=2, time_sampling="uniform")
    proj = torch.randn(8, 4)
    opt = torch.optim.Adam(head.parameters(), lr=3e-3)
    for _ in range(400):
        c = torch.randn(256, 8)
        x1 = torch.tanh(c @ proj) + 0.05 * torch.randn(256, 4)
        loss, x1_hat, tau = head.loss(x1, c, multiplier=2)
        opt.zero_grad()
        loss.mean().backward()
        opt.step()
    c = torch.randn(512, 8)
    target = torch.tanh(c @ proj)
    sample = head.sample(c, steps=8, temperature=1.0)
    assert (sample - target).pow(2).mean() < 0.05
    det = head.sample(c, noise=torch.zeros(512, 4), steps=8)  # temperature 0 path ~ conditional mean
    assert (det - target).pow(2).mean() < 0.03
    assert x1_hat.shape == (256, 4) and tau.shape == (256,)


def test_cfg_changes_output():
    head = FlowHead(4, 8, width=32, n_layers=1)
    for p in head.parameters():
        torch.nn.init.normal_(p, 0, 0.1)
    c, cu = torch.randn(3, 8), torch.randn(3, 8)
    n = torch.randn(3, 4)
    a = head.sample(c, noise=n, guidance=1.0, cond_uncond=cu)
    b = head.sample(c, noise=n, guidance=3.0, cond_uncond=cu)
    assert not torch.allclose(a, b)
