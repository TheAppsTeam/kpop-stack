import asyncio
import json

import numpy as np
import torch

from gsd.model import GSDModel
from gsd.runtime.audio_io import ArraySource, NullSink, WavFileSink
from gsd.runtime.duplex import DuplexConversation
from gsd.runtime.inference import GSDSynthesizer, SpeechSession, Variation
from gsd.runtime.language_bindings import Voice, VoiceSpec
from gsd.runtime.server import VoiceServer, b64_pcm16, pcm16_b64


def _synth(tiny_cfg, tok, backend):
    model = GSDModel(tiny_cfg.model, tok.vocab_size)
    with torch.no_grad():
        model.stop_head.bias.fill_(-3.0)  # untrained model: keep it talking for a while
    return GSDSynthesizer(model, tok, backend)


def test_variation_presets():
    assert Variation.parse("fixed").frame == 0.0
    assert Variation.parse(2.0).conv == 2.0
    assert Variation.parse("adaptive").adaptive


def test_synthesize_and_stream(tiny_cfg, tok, fake_backend):
    synth = _synth(tiny_cfg, tok, fake_backend)
    dna = synth.voice_from_audio([np.random.randn(24000).astype(np.float32)], 24000)
    wav = synth.synthesize("привет мир", voice=dna, max_frames=10, seed=1)
    assert wav.ndim == 1 and len(wav) % fake_backend.hop == 0 and 0 < len(wav) <= 10 * fake_backend.hop
    chunks = list(synth.stream("привет мир", voice=dna, max_frames=6))
    assert all(len(c) == fake_backend.hop for c in chunks)


def test_session_continuity_memory_and_adaptive(tiny_cfg, tok, fake_backend):
    synth = _synth(tiny_cfg, tok, fake_backend)
    s = SpeechSession(synth, None, variation="adaptive", seed=0)
    s.say("как дела", max_frames=5)
    assert s.state is not None and len(s.bank) == 1
    s.hear(np.random.randn(12000).astype(np.float32), 24000)
    assert len(s.bank) == 2
    assert s._variation_for("как дела").utt > s.variation.utt
    s.set_state(energy=0.4)
    chunks = list(s.say_stream("ещё раз", max_frames=4))
    assert chunks and len(s.bank) == 3 and len(s.history) == 2


def test_live_text_stream(tiny_cfg, tok, fake_backend):
    synth = _synth(tiny_cfg, tok, fake_backend)
    chunks = list(synth.stream_live(iter(["привет, ", "как ", "дела?"]), max_frames=8))
    assert len(chunks) == 8


def test_duplex_conversation_loop(tiny_cfg, tok, fake_backend):
    synth = _synth(tiny_cfg, tok, fake_backend)
    session = SpeechSession(synth, None, variation="natural", seed=0)
    sr, hop = 24000, fake_backend.hop
    t = np.arange(sr) / sr
    partner = np.zeros(sr * 3, np.float32)
    partner[: sr] = 0.3 * np.sin(2 * np.pi * 180 * t)  # partner talks for 1 s, then silence
    heard = []
    conv = DuplexConversation(session, input=ArraySource(partner, sr), output=NullSink(sr),
                              transcribe=lambda w, s: "вопрос", respond=lambda txt: heard.append(txt) or "ответ")
    events = conv.run(max_seconds=3.0)
    kinds = [e["event"] for e in events]
    assert heard == ["вопрос"] and "partner_turn" in kinds and "start" in kinds


def test_voice_object_and_server(tiny_cfg, tok, fake_backend, tmp_path):
    synth = _synth(tiny_cfg, tok, fake_backend)
    voice = Voice(VoiceSpec(name="Nova", identity="zero_shot"), synth=synth)
    out = tmp_path / "hello.wav"
    voice.speak("привет", output=str(out), max_frames=4)
    assert out.exists()
    server = VoiceServer({"Nova": voice})
    sent = []

    async def send(obj):
        sent.append(obj)

    async def go():
        await server.handle({"id": 1, "cmd": "speak", "text": "да", "max_frames": 3}, send)
        await server.handle({"id": 2, "cmd": "set_state", "energy": 0.3}, send)
        await server.handle({"id": 3, "cmd": "nope"}, send)

    asyncio.run(go())
    assert sent[-3]["done"] and sent[-2]["ok"] and "error" in sent[-1]
    audio = b64_pcm16(sent[0]["audio"])
    assert len(audio) == fake_backend.hop
    assert np.allclose(b64_pcm16(pcm16_b64(np.array([0.5, -0.5]))), [0.5, -0.5], atol=1e-4)
