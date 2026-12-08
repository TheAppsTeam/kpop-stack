"""Discourse features of words: computation, data, model conditioning, session history."""

import numpy as np
import torch

from gsd.config import config_from_dict
from gsd.model import GSDModel
from gsd.runtime.inference import GSDSynthesizer, SpeechSession
from gsd.text.context import CONTEXT_DIM, FEATURES, describe, word_features
from gsd.text.tokenizer import CharTokenizer
from gsd.training.dataset import SyntheticDataset, collate

F = {n: i for i, n in enumerate(FEATURES)}


def test_features_follow_the_text():
    rows = describe("Где ты был? Ты, конечно, был дома. Дома тихо (почти).")
    d = dict(rows)  # a repeated word keeps its last occurrence
    assert "wh_word" in d["где"] and "question" in rows[2][1] and "question" not in rows[5][1]
    assert "given" in rows[5][1] and "given" in rows[7][1]
    assert "parenthetical" in d["конечно"] and "parenthetical" in d["почти"]
    assert "function_word" in d["ты"]
    yn = dict(describe("Чи ти прийшов? Мабуть, так.", "uk"))
    assert "yes_no_question" in yn["прийшов"] and "parenthetical" in yn["мабуть"]
    f = word_features("Кот спит. Кот ест.", "ru")
    assert f.shape == (4, CONTEXT_DIM)
    assert f[0, F["given"]] == 0 and f[2, F["given"]] == 1  # the cat is new, then given
    assert f[3, F["text_last_sentence"]] == 1 and f[0, F["text_progress"]] == 0
    h = word_features("Кот спит.", "ru", history=["Вот кот."])
    assert h[0, F["given"]] == 1  # heard earlier in the conversation
    q = dict(describe('Он сказал: «Иди домой».'))
    assert "quoted" in q["иди"] and "quoted" not in q["сказал"]


def test_segmentation_matches_tokenizer():
    tok = CharTokenizer()
    for text in ["Кто-то сказал: «Нет!» и ушёл… п'ять", "*Ты* правда?", "Прив+ет, мир!"]:
        assert word_features(text, n_words=len(tok.encode(text).words)).any()
    assert not word_features("раз два", n_words=3).any()  # disagreement -> zeros, never a shifted row


def _cfg(features: int):
    return config_from_dict({"model": {
        "d_model": 64, "n_layers": 2, "n_heads": 4, "text": {"n_layers": 1, "n_heads": 4, "n_conv": 1},
        "voice": {"dim": 32, "hidden": 32, "n_layers": 1}, "state": {"dim": 16},
        "hierarchy": {"conv_dim": 4, "utt_dim": 8, "word_dim": 4, "word_prior_layers": 1},
        "flow": {"width": 64, "n_layers": 2}, "memory_tokens": 2, "context_features": features}})


def test_dataset_batch_and_training_step():
    cfg = _cfg(CONTEXT_DIM)
    tok = CharTokenizer()
    ds = SyntheticDataset(tok, cfg, n_items=4)
    batch = collate([ds[i] for i in range(4)])
    assert batch["word_context"].shape == (4, batch["word_mask"].shape[1], CONTEXT_DIM)
    model = GSDModel(cfg.model, tok.vocab_size)
    loss, _ = model.compute_losses(batch)
    loss.backward()
    assert model.context_proj.weight.grad is not None and model.context_proj.weight.grad.abs().sum() > 0


def test_zero_init_keeps_old_behaviour_and_features_matter():
    torch.manual_seed(0)
    old = GSDModel(_cfg(0).model, CharTokenizer().vocab_size)
    torch.manual_seed(0)
    new = GSDModel(_cfg(CONTEXT_DIM).model, CharTokenizer().vocab_size).eval()
    shared = {k: v for k, v in new.state_dict().items() if not k.startswith("context_proj")}
    assert all(torch.equal(shared[k], v) for k, v in old.state_dict().items())  # same initialisation
    tok = CharTokenizer()
    e = tok.encode("Где ты был? Дома.")
    ids = torch.tensor([e.ids])
    wid = torch.tensor([e.word_ids])
    mask = torch.ones_like(ids, dtype=torch.bool)
    ctx = torch.from_numpy(word_features("Где ты был? Дома.", n_words=len(e.words)))[None]
    a = new.encode_text(ids, mask, wid, len(e.words), word_context=ctx)[2]
    b = new.encode_text(ids, mask, wid, len(e.words))[2]
    assert torch.allclose(a, b)  # zero projection: nothing changes until trained
    with torch.no_grad():
        new.context_proj.weight.normal_()
    c = new.encode_text(ids, mask, wid, len(e.words), word_context=ctx)[2]
    assert not torch.allclose(a, c)


def test_session_passes_history(fake_backend):
    cfg = _cfg(CONTEXT_DIM)
    tok = CharTokenizer()
    synth = GSDSynthesizer(GSDModel(cfg.model, tok.vocab_size), tok, fake_backend)
    seen = []
    orig = synth.text_batch

    def spy(texts, languages=None, history=None):
        out = orig(texts, languages, history)
        seen.append((list(history or []), out["word_context"].clone()))
        return out

    synth.text_batch = spy
    s = SpeechSession(synth, None, seed=0)
    s.say("Кот спит.", max_frames=3)
    s.say("Кот ест 2 рыбы.", max_frames=3)
    hist, ctx = seen[-1]
    assert hist == ["Кот спит."]
    assert ctx[0, 0, F["given"]] == 1 and ctx[0, 2, F["length"]] > 0  # "две" (expanded) is a word too
    assert np.isclose(float(ctx[0, :, F["text_last_sentence"]].min()), 1.0)
