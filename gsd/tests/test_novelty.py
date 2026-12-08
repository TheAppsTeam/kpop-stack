"""Never the same twice: audio fingerprints, the memory of renditions, the session, the DSL, the CLI."""

import importlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from gsd.audio import save_audio
from gsd.model import GSDModel
from gsd.runtime.inference import GSDSynthesizer, SpeechSession
from gsd.runtime.language_bindings import Voice, VoiceSpec, parse
from gsd.voice.novelty import (
    RenditionMemory,
    audio_fingerprint,
    fingerprint_block,
    history_path_for,
    pairwise_distances,
    text_key,
)

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))
SR = 24000


def speech(sr=SR, dur=2.0, f0=(140, 180, 120), amp=(0.3, 0.5, 0.2), seed=0, pause=None):
    """A voiced 'utterance': harmonics on an F0 contour, a loudness envelope, an optional pause."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(sr * dur)) / sr
    phase = 2 * np.pi * np.cumsum(np.interp(t, np.linspace(0, dur, len(f0)), f0)) / sr
    x = sum(np.sin(k * phase) / k for k in range(1, 12)) * np.interp(t, np.linspace(0, dur, len(amp)), amp)
    x = x + 0.003 * rng.standard_normal(len(t))
    if pause:
        a, b = int(pause[0] * sr), int(pause[1] * sr)
        x[a:b] = 0.0005 * rng.standard_normal(b - a)
    return np.concatenate([np.zeros(sr // 4), x, np.zeros(sr // 3)]).astype(np.float32)


def test_fingerprint_hears_how_not_noise():
    a = audio_fingerprint(speech(), SR)
    d = lambda w, sr=SR: float(np.linalg.norm(a - audio_fingerprint(w, sr)))  # noqa: E731
    assert d(speech(seed=1)) < 0.05  # the same rendition with other background noise
    assert d(speech(f0=(140, 120, 180))) > 1.0  # another intonation
    assert d(speech(dur=2.4)) > 0.5  # 20 % slower
    assert d(speech(pause=(0.8, 1.1))) > 1.0  # a pause where there was none
    assert d(speech(f0=(160, 205, 137))) > 0.5  # two semitones higher: another voice of the day
    assert d(speech(sr=48000), 48000) < 0.05  # sample rate does not matter: engines compare
    assert 4.0 < fingerprint_block(a, "voice")[0] < 11.0  # pitch level, semitones above 100 Hz
    lead = audio_fingerprint(np.concatenate([np.zeros(SR), speech()]), SR)
    assert np.linalg.norm(a - lead) < 0.05  # leading silence is ignored
    for silent in (np.zeros(SR, np.float32), np.zeros(10, np.float32)):
        assert np.isfinite(audio_fingerprint(silent, SR)).all()


def test_memory_rejects_repeats_remembers_and_forgets(tmp_path):
    path = tmp_path / "me.history.jsonl"
    mem = RenditionMemory(path, min_distance=0.5)
    a = np.zeros(10, np.float32)
    near, far = a + 0.1, a + 1.0
    assert mem.novelty("Привет!", a) == math.inf and mem.pick("Привет!", [a]) == 0
    mem.add("Привет!", a)
    assert text_key("  ПРИ+ВЕТ!  ") == text_key("*Привет*!") == "привет!"
    assert mem.pick("ПРИВЕТ!", [near, far]) == 1  # too close to what was said: rejected
    assert mem.pick("Привет?", [near]) == 0 and mem.novelty("Привет?", near) == math.inf  # another text
    assert mem.pick("Привет!", [far, far * 2]) == 0  # the first acceptable one (rejection sampling)
    assert mem.pick("Привет!", [near, a + 0.3]) == 1  # none acceptable: the most novel
    again = RenditionMemory(path)
    assert len(again) == 1 and abs(again.novelty("привет!", near) - 0.1 * math.sqrt(10)) < 1e-2
    fifo = RenditionMemory(None, max_per_text=2)
    for v in (1.0, 2.0, 3.0):
        fifo.add("да", a + v)
    assert [float(f[0]) for f in fifo.fingerprints("да")] == [2.0, 3.0]
    big = tmp_path / "big.jsonl"
    many = RenditionMemory(big, max_per_text=1)
    for v in range(1200):
        many.add("да", a + v)
    assert len(RenditionMemory(big, max_per_text=1)) == 1
    assert len(big.read_text(encoding="utf-8").splitlines()) == 1  # forgotten renditions compacted away


def test_calibration_sets_units_and_identity(tmp_path):
    groups = []
    for text in range(3):
        base = (130 + 10 * text, 175, 120)
        groups.append([audio_fingerprint(speech(f0=(base[0] + k, base[1] - 2 * k, base[2]), dur=2.0 + 0.1 * k,
                                                seed=k), SR) for k in range(3)])
    mem = RenditionMemory(tmp_path / "h.jsonl")
    stats = mem.calibrate(groups)
    assert stats["groups"] == 3 and stats["pairs"] == 9 and mem.calibrated
    within = [d for g in groups for d in pairwise_distances(g, mem.scale)]
    assert abs(float(np.median(within)) - 1.0) < 1e-6  # 1.0 = as different as two of your takes
    take = groups[0][1]
    octave_up = audio_fingerprint(speech(f0=(280, 350, 240)), SR)
    assert mem.identity_distance(take) < mem.max_identity < mem.identity_distance(octave_up)
    assert not mem.acceptable("новый текст", octave_up)  # new, but not you any more
    assert mem.pick("новый текст", [octave_up, take]) == 1
    reloaded = RenditionMemory(tmp_path / "h.jsonl")
    assert reloaded.calibrated and reloaded.scale == pytest.approx(mem.scale)
    with pytest.raises(ValueError):
        RenditionMemory().calibrate([[take]])


def _synth(tiny_cfg, tok, backend):
    model = GSDModel(tiny_cfg.model, tok.vocab_size)
    with torch.no_grad():
        model.stop_head.bias.fill_(-3.0)
    return GSDSynthesizer(model, tok, backend)


def test_session_never_repeats_a_rendition(tiny_cfg, tok, fake_backend, tmp_path):
    synth = _synth(tiny_cfg, tok, fake_backend)
    mem = RenditionMemory(tmp_path / "h.jsonl", min_distance=1e-3)
    s = SpeechSession(synth, None, variation="natural", seed=0, continuity=False, use_memory=False,
                      renditions=mem, attempts=3)
    first = s.say("Привет.", seed=5, max_frames=8)
    assert s.last_novelty == math.inf and len(mem) == 1
    # the same seed and inputs would give the very same audio: the memory makes it move on
    second = s.say("Привет.", seed=5, max_frames=8)
    assert s.last_novelty > 1e-3 and len(mem) == 2
    assert len(first) != len(second) or not np.allclose(first, second)
    plain = SpeechSession(synth, None, variation="natural", seed=0, continuity=False, use_memory=False)
    assert np.allclose(plain.say("Привет.", seed=5, max_frames=8), first)  # without memory: a repeat
    chunks = list(s.say_stream("Ещё раз.", max_frames=5))
    assert chunks and len(mem) == 3 and s.last_novelty == math.inf
    fixed = SpeechSession(synth, None, variation="fixed", renditions=mem)
    fixed.say("Привет.", max_frames=4)
    assert len(mem) == 3  # fixed variation repeats by design: not remembered
    assert len((tmp_path / "h.jsonl").read_text(encoding="utf-8").splitlines()) == 3


def test_dsl_history_fields(tiny_cfg, tok, fake_backend, tmp_path):
    voices, _ = parse('''
        voice A { identity: zero_shot; history: "a.jsonl"; novelty: 0.3; attempts: 2; }
        voice B { dna: "voices/nova.pt"; }
        voice C { dna: "voices/nova.pt"; history: none; }
    ''')
    assert voices["A"].history_path == "a.jsonl" and voices["A"].novelty == 0.3 and voices["A"].attempts == 2
    assert Path(voices["B"].history_path) == history_path_for("voices/nova.pt") == Path("voices/nova.history.jsonl")
    assert voices["C"].history_path is None
    for bad in ("attempts: 0;", "novelty: -1;", 'attempts: "x";'):
        with pytest.raises(ValueError):
            parse("voice D { identity: zero_shot; " + bad + " }")
    path = tmp_path / "nova.history.jsonl"
    voice = Voice(VoiceSpec(name="Nova", identity="zero_shot", history=str(path)), synth=_synth(tiny_cfg, tok, fake_backend))
    voice.speak("привет", max_frames=4)
    voice.speak("привет", max_frames=4)
    assert voice.session.renditions is not None and len(RenditionMemory(path)) == 2


def test_novelty_script(tmp_path):
    novelty = importlib.import_module("novelty")
    rec = tmp_path / "rec"
    lines = []
    for g in range(2):
        for k in range(3):
            path = rec / f"g{g}_{k}.wav"
            save_audio(path, speech(f0=(130 + 20 * g + 3 * k, 175 - 4 * k, 120), dur=1.8 + 0.1 * k, seed=k), SR)
            lines.append(json.dumps({"path": path.name, "transcript": f"текст {g}", "group": f"g{g}",
                                     "style": "neutral" if k < 2 else "fast"}, ensure_ascii=False))
    (rec / "recordings.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    mem = tmp_path / "me.history.jsonl"
    assert novelty.main(["calibrate", str(rec / "recordings.jsonl"), "--memory", str(mem)]) == 0
    assert RenditionMemory(mem).calibrated  # unit from the neutral pairs, "still you" from every take
    assert novelty.main(["calibrate", str(rec / "recordings.jsonl"), "--memory", str(tmp_path / "x.jsonl"),
                         "--style", "whisper"]) == 2  # no pairs of that manner

    cands = tmp_path / "cands"
    save_audio(cands / "0000_0.wav", speech(f0=(140, 180, 120)), SR)
    save_audio(cands / "0000_1.wav", speech(f0=(140, 120, 180)), SR)
    save_audio(cands / "0001_0.wav", speech(f0=(150, 170, 125), dur=1.7), SR)
    texts = tmp_path / "texts.txt"
    texts.write_text("Одна и та же фраза.\nДругая фраза.\n", encoding="utf-8")
    picked = []
    for run in range(2):
        out = tmp_path / f"picked{run}"
        assert novelty.main(["pick", "--wavs", str(cands), "--texts", str(texts), "--memory", str(mem),
                             "--out", str(out)]) == 0
        report = json.loads((out / "picked.json").read_text(encoding="utf-8"))
        assert (out / "0000.wav").exists() and (out / "0001.wav").exists() and report["summary"]["lines"] == 2
        picked.append(report["lines"][0]["chosen"])
    assert picked[0] != picked[1]  # the second time the line is read, the other candidate
    assert len(RenditionMemory(mem)) == 4

    ref = tmp_path / "ref.wav"
    save_audio(ref, np.concatenate([speech(dur=3.0), speech(dur=3.0, seed=3)]), SR)
    out = tmp_path / "prompt.wav"
    assert novelty.main(["vary-prompt", str(ref), "--seconds", "2.5", "--seed", "1", "--out", str(out)]) == 0
    from gsd.audio import load_audio

    wav, sr = load_audio(out)
    assert sr == SR and 1.0 < len(wav) / SR < 4.0 and np.abs(wav).max() <= 1.0
