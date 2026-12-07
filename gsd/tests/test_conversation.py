import numpy as np
import torch

from gsd.conversation.interruption import Action, InterruptionPolicy
from gsd.conversation.speech_memory import PARTNER, SELF, MemoryBank, SpeechMemory
from gsd.conversation.turn_taking import N_CLASSES, VAPHead, vap_labels, vap_loss


def test_vap_labels():
    rate = 50
    va = np.zeros((rate * 5, 2), np.float32)
    va[: rate * 2, 0] = 1  # self speaks for 2 s
    va[rate * 2 :, 1] = 1  # then the partner
    labels, valid = vap_labels(va, rate, 12.5, n_frames=40)
    assert valid[:30].all() and not valid[-1]
    bits = lambda c: [(c >> i) & 1 for i in range(8)]  # noqa: E731
    assert bits(labels[0])[:4] == [1, 1, 1, 1] and bits(labels[0])[4:] == [0, 0, 0, 0]
    assert bits(labels[25])[:4] == [0, 0, 0, 0] and bits(labels[25])[4:] == [1, 1, 1, 1]
    head = VAPHead(16)
    logits = head(torch.randn(2, 40, 16))
    assert logits.shape[-1] == N_CLASSES
    assert vap_loss(logits[0], torch.as_tensor(labels), torch.as_tensor(valid)).item() > 0
    s = head.summary(logits)
    assert s["p_future"].shape == (2, 40, 2)


def test_interruption_backchannel_vs_barge_in():
    pol = InterruptionPolicy()
    actions = [pol.step(False, 0.1, True) for _ in range(3)]
    assert Action.START_SPEAKING in actions
    # short "угу" (2 frames) while speaking -> keep talking
    assert [pol.step(True, 0.9, True) for _ in range(2)] == [Action.CONTINUE] * 2
    assert pol.step(False, 0.1, True) == Action.CONTINUE
    # sustained overlap with partner predicted to continue -> yield
    acts = [pol.step(True, 0.9, True) for _ in range(6)]
    assert Action.FADE_OUT in acts and Action.STOP in acts


def test_speech_memory():
    mem = SpeechMemory(latent_dim=8, dim=32, n_tokens=3, n_heads=4, max_utts=4)
    a = mem.compress(torch.randn(2, 10, 8), torch.ones(2, 10, dtype=torch.bool), torch.tensor([SELF, PARTNER]))
    assert a.shape == (2, 3, 32)
    bank = MemoryBank(max_utts=2)
    for _ in range(3):
        bank.add(a)
    tokens, valid = bank.lists()
    memory, mask = mem.assemble(tokens, valid)
    assert memory.shape == (2, 6, 32) and mask.all()
