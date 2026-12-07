import torch

from gsd.config import config_from_dict
from gsd.model import GSDModel, load_model, save_checkpoint
from gsd.training.aux_models import LatentRecognizer, LatentSpeakerEncoder, freeze
from gsd.training.dataset import SyntheticDataset, collate

TINY = {
    "d_model": 64, "n_layers": 3, "n_heads": 4,
    "text": {"n_layers": 1, "n_heads": 4, "n_conv": 1},
    "voice": {"dim": 32, "hidden": 32, "n_layers": 1},
    "state": {"dim": 16},
    "hierarchy": {"conv_dim": 4, "utt_dim": 8, "word_dim": 4, "word_prior_layers": 1},
    "flow": {"width": 64, "n_layers": 2},
    "memory_tokens": 2,
}


def _setup(**model_overrides):
    m = dict(TINY)
    m.update(model_overrides)
    cfg = config_from_dict({"model": m})
    from gsd.text.tokenizer import CharTokenizer

    tok = CharTokenizer()
    model = GSDModel(cfg.model, tok.vocab_size)
    ds = SyntheticDataset(tok, cfg, n_items=8)
    return cfg, tok, model, ds


def _randomise_zero_init(model):
    with torch.no_grad():
        for p in model.parameters():
            if p.dim() > 1 and p.abs().sum() == 0:
                p.normal_(0, 0.02)


def test_forward_backward_all_losses(tiny_cfg):
    cfg, tok, model, ds = _setup(duplex=True, articulatory_dim=3, text={"n_layers": 1, "n_heads": 4, "n_conv": 1, "semantic_dim": 6})
    items = [ds[i] for i in range(4)]
    for k, it in enumerate(items):
        T = it["latents"].shape[0]
        it["ctx_latents"] = torch.randn(7, 32)
        it["ctx_role"] = k % 2
        it["partner_latents"] = torch.randn(T, 32)
        it["partner_vad"] = torch.rand(T).numpy()
        it["vap_labels"] = torch.randint(0, 256, (T,)).numpy()
        it["vap_valid"] = (torch.rand(T) > 0.3).numpy()
        it["artic"] = torch.randn(T, 12).numpy()
        it["semantic"] = torch.randn(5, 6).numpy()
        it["group"] = k // 2
    batch = collate(items)
    lc = cfg.loss
    lc.speaker, lc.semantic, lc.distribution, lc.guided_attention, lc.aux_min_tau = 0.1, 0.1, 0.1, 0.1, 0.0
    aux = {
        "speaker": freeze(LatentSpeakerEncoder(32, 32, 16)),
        "recognizer": freeze(LatentRecognizer(32, tok.vocab_size, dim=32, n_layers=1, n_heads=4)),
    }
    model.train()
    loss, logs = model.compute_losses(batch, step=5000, loss_cfg=lc, aux=aux)
    loss.backward()
    expected = {"flow", "stop", "prosody_f0", "kl_utt", "kl_word", "kl_conv", "mmd", "state_probe", "prominence",
                "breath", "vap", "articulatory", "speaker", "semantic", "guided_attention"}
    assert expected <= set(logs), expected - set(logs)
    assert torch.isfinite(loss)
    assert all(p.grad is None for p in aux["speaker"].parameters())
    assert model.speech_memory.queries.grad is not None


def test_streaming_matches_teacher_forcing():
    for duplex in (False, True):
        cfg, tok, model, ds = _setup(use_breath=False, duplex=duplex)
        model.eval()
        _randomise_zero_init(model)
        batch = collate([ds[0], ds[1]])
        B, T, D = batch["latents"].shape
        W = batch["word_mask"].shape[1]
        z = {"conv": torch.randn(B, 4), "utt": torch.randn(B, 8), "word": torch.randn(B, W, 4)}
        gs = model.prepare(batch["tokens"], batch["token_mask"], batch["word_ids"], batch["word_mask"],
                           ref_latents=batch["ref_latents"], ref_mask=batch["ref_mask"], z=z, state_noise_scale=0.0)
        x = model.normalize(batch["latents"])
        partner = torch.randn(B, T, D) if duplex else None
        pvad = torch.rand(B, T) if duplex else None
        ref = model.teacher_forced(x, gs.cond, gs.memory, gs.memory_mask, partner=partner, partner_vad=pvad)
        for t in range(T):
            kw = {}
            if duplex:
                prev = partner[:, t - 1] if t > 0 else torch.zeros(B, D)
                kw = {"partner": model.denormalize(prev), "partner_vad": pvad[:, t - 1] if t > 0 else torch.zeros(B)}
            _, info = model.step(gs, force_frame=batch["latents"][:, t], **kw)
            assert torch.allclose(info["h"], ref["h"][:, t], atol=1e-4)
            assert torch.allclose(info["state"], ref["states"][:, t], atol=1e-4)


def test_generation_cfg_steer_and_live_update():
    cfg, tok, model, ds = _setup()
    model.eval()
    batch = collate([ds[0]])
    gs = model.prepare(batch["tokens"], batch["token_mask"], batch["word_ids"], batch["word_mask"],
                       guidance=2.0, steer={"energy": 0.5, "rate": -0.3})
    assert gs.cfg_active and gs.cond.shape[0] == 2
    lat, lengths = model.generate(gs, 12, min_frames=12)
    assert lat.shape == (1, 12, 32) and int(lengths[0]) == 12
    longer = collate([ds[1]])
    model.update_text(gs, longer["tokens"], longer["token_mask"], longer["word_ids"], longer["word_mask"])
    x, info = model.step(gs, return_attention=True)
    assert info["attention"].shape[-1] == gs.memory.shape[1]
    assert "breath_probs" in info and 0.0 <= float(gs.lung[0]) <= 1.0


def test_checkpoint_roundtrip(tmp_path):
    cfg, tok, model, ds = _setup()
    model.set_latent_stats(torch.randn(32), torch.rand(32) + 0.5)
    path = tmp_path / "m.pt"
    save_checkpoint(path, model, cfg, step=3)
    loaded, cfg2, tok2 = load_model(path)
    for (n, a), (_, b) in zip(model.state_dict().items(), loaded.state_dict().items()):
        assert torch.equal(a, b), n
    assert cfg2.model == cfg.model
