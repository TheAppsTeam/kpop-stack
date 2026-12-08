"""Readers comparison: the ACE-Step reading script (with a stand-in generator) and compare_readers.py."""

import importlib
import json
import sys
from pathlib import Path

import numpy as np

from gsd.audio import load_audio, save_audio

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "scripts", ROOT / "scripts" / "baselines"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
SR = 24000


def speech(dur=1.5, f0=150.0, seed=0, sr=SR):
    rng = np.random.default_rng(seed)
    t = np.arange(int(sr * dur)) / sr
    ph = 2 * np.pi * np.cumsum(f0 * (1 + 0.1 * np.sin(2 * np.pi * (1 + seed) * t))) / sr
    x = sum(np.sin(k * ph) / k for k in range(1, 8)) * 0.2 * np.sin(np.pi * t / dur) ** 2
    return (x + 0.002 * rng.standard_normal(len(t))).astype(np.float32)


def test_acestep_read_with_a_stand_in(tmp_path):
    acestep_read = importlib.import_module("acestep_read")
    calls = []

    def fake_generate(**kw):  # what ACE-Step would return: 48 kHz, the source kept before the repaint
        calls.append(kw)
        sr = 48000
        if kw["task_type"] == "repaint":
            src, _ = load_audio(kw["src_audio"], sr)
            n0 = int(round(kw["repainting_start"] * sr))
            return np.concatenate([src[:n0], speech(1.2, seed=kw["seed"] % 7, sr=sr)]), sr
        return speech(kw["duration"], seed=kw["seed"] % 7, sr=sr), sr

    texts = tmp_path / "texts.txt"
    texts.write_text("Доброе утро! Ты хорошо выспался?\n\nДоброго ранку! Чи добре ти виспався сьогодні?\n",
                     encoding="utf-8")
    voice = tmp_path / "me.wav"
    save_audio(voice, np.concatenate([speech(3.0), speech(3.0, seed=2)]), SR)
    out = tmp_path / "ace"
    assert acestep_read.main(["--texts", str(texts), "--voice", str(voice), "--out", str(out), "--renditions", "2",
                              "--prompt-seconds", "2", "--vary", "rendition", "--seed", "3"], generate=fake_generate) == 0
    names = sorted(f.name for f in out.glob("*.wav"))
    assert names == ["0000_0.wav", "0000_1.wav", "0002_0.wav", "0002_1.wav"]
    wav, sr = load_audio(out / "0000_0.wav")
    assert sr == 48000 and abs(len(wav) / sr - 1.2) < 0.05  # the prompt is cut off
    assert [c["vocal_language"] for c in calls] == ["ru", "ru", "uk", "uk"]
    assert all(c["chunk_mask_mode"] == "explicit" and "no music" in c["caption"] for c in calls)
    gen = json.loads((out / "generation.json").read_text(encoding="utf-8"))
    assert len(gen["files"]) == 4 and "pitch_st" in gen["files"][0]["prompt"]
    assert (out / "languages.txt").read_text(encoding="utf-8").split() == ["ru", "ru", "uk"]
    text_out = tmp_path / "ace_text"
    calls.clear()
    assert acestep_read.main(["--texts", str(texts), "--voice", str(voice), "--out", str(text_out), "--mode", "text",
                              "--renditions", "1", "--limit", "1"], generate=fake_generate) == 0
    assert calls[0]["task_type"] == "text2music" and calls[0]["thinking"] is False and calls[0]["duration"] > 1


def test_compare_readers(tmp_path):
    compare = importlib.import_module("compare_readers")
    texts = tmp_path / "texts.txt"
    texts.write_text("Доброе утро!\nВ этом году зима пришла рано.\n", encoding="utf-8")
    a, b = tmp_path / "a", tmp_path / "b"
    for line in range(2):
        for k in range(3):
            save_audio(a / f"{line:04d}_{k}.wav", speech(1.4, 140 + 10 * k, seed=k), SR)
            save_audio(b / f"{line:04d}_{k}.wav", speech(1.4, 150, seed=0), SR)  # the same reading each time
    (a / "generation.json").write_text(json.dumps({"files": [{"audio_s": 2.0, "compute_s": 1.0}]}), encoding="utf-8")
    out = tmp_path / "cmp"
    assert compare.main(["--texts", str(texts), "--system", f"alive={a}", "--system", f"robot={b}", "--asr", "none",
                         "--out", str(out), "--blind"]) == 0
    res = json.loads((out / "compare.json").read_text(encoding="utf-8"))
    assert res["alive"]["rtf"] == 0.5 and res["robot"]["rtf"] is None
    assert res["robot"]["near_repeat_rate"] == 1.0 and res["alive"]["near_repeat_rate"] < 1.0
    assert res["alive"]["min_pair_distance"] > res["robot"]["min_pair_distance"]
    md = (out / "compare.md").read_text(encoding="utf-8")
    assert "near_repeat_rate" in md and "| alive | robot |" in md
    page = (out / "listen.html").read_text(encoding="utf-8")
    key = json.loads((out / "key.json").read_text(encoding="utf-8"))
    assert page.count("<audio") == 12 and set(key["0"].values()) == {"alive", "robot"} and "robot" not in page
    assert "/a/" not in page and "'a/" not in page and len(list((out / "audio").glob("*.wav"))) == 12
