import json

import torch
from torch.utils.data import DataLoader

from gsd.model import GSDModel
from gsd.training.dataset import SyntheticDataset, collate
from gsd.training.trainer import EMA, Trainer


def _trainer(cfg, tok, tmp_path, steps):
    cfg.train.run_dir = str(tmp_path / "run")
    cfg.train.max_steps = steps
    cfg.train.log_every = 20
    cfg.train.ckpt_every = steps
    cfg.train.eval_every = steps
    model = GSDModel(cfg.model, tok.vocab_size)
    train = DataLoader(SyntheticDataset(tok, cfg, n_items=64), batch_size=16, shuffle=True, collate_fn=collate)
    valid = DataLoader(SyntheticDataset(tok, cfg, n_items=16, offset=100000), batch_size=8, collate_fn=collate)
    loss_fn = lambda m, b, s: m.compute_losses(b, s, cfg.loss)  # noqa: E731
    return Trainer(model, loss_fn, train, cfg.train, valid, device="cpu", full_config=cfg)


def test_tiny_training_reduces_loss(tiny_cfg, tok, tmp_path):
    torch.manual_seed(0)
    tr = _trainer(tiny_cfg, tok, tmp_path, steps=160)
    first = tr.evaluate()["flow"]
    tr.train()
    log = [json.loads(line) for line in open(tr.log_path)]
    valid = [r for r in log if r.get("split") == "valid"]
    assert valid and valid[-1]["flow"] < 0.7 * first, (first, valid[-1]["flow"])
    assert (tmp_path / "run" / "latest.pt").exists()


def test_resume_and_ema(tiny_cfg, tok, tmp_path):
    tr = _trainer(tiny_cfg, tok, tmp_path, steps=4)
    tr.train()
    tr2 = _trainer(tiny_cfg, tok, tmp_path, steps=6)
    assert tr2.resume() and tr2.step == 4
    tr2.train()
    assert tr2.step == 6
    ema = EMA(tr2.model, 0.5)
    with torch.no_grad():
        for p in tr2.model.parameters():
            p.add_(1.0)
    ema.update(tr2.model)
    name = next(n for n, _ in tr2.model.named_parameters())
    before = tr2.model.state_dict()[name].clone()
    with ema.apply_to(tr2.model):
        assert not torch.equal(tr2.model.state_dict()[name], before)
    assert torch.equal(tr2.model.state_dict()[name], before)
