"""End-to-end smoke test of the command-line pipeline on tiny synthetic audio (CPU, ~1 min):
wav+txt -> prepare_manifest -> align (proportional) -> extract_features (untrained own codec)
-> train (tiny) -> synthesize -> evaluate_gsd / evaluate_wavs; plus the registries, recording plan and dialogues."""

import importlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from gsd.audio import save_audio  # noqa: E402
from gsd.codec.vae import LatentCodec  # noqa: E402
from gsd.config import CodecConfig, config_to_dict  # noqa: E402

SR = 24000
TEXTS = ["мама мыла раму", "кот спит на окне", "утром был туман", "мы идём домой", "где мой зонт", "тихо стало вокруг"]


def script(name):
    return importlib.import_module(name)


def voice(seed: int, seconds: float, f0: float) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * SR)) / SR
    phase = 2 * np.pi * np.cumsum(f0 * (1 + 0.05 * np.sin(2 * np.pi * 3 * t))) / SR
    env = (np.sin(np.pi * t / seconds) ** 2) * (0.6 + 0.4 * np.sin(2 * np.pi * 4 * t) ** 2)
    wav = sum(np.sin(k * phase) / k for k in range(1, 6)) * 0.2 * env + 0.003 * rng.normal(size=len(t))
    pad = np.zeros(int(0.2 * SR))
    return np.concatenate([pad, wav, pad]).astype(np.float32)


@pytest.fixture(scope="module")
def corpus(tmp_path_factory):
    root = tmp_path_factory.mktemp("corpus")
    raw = root / "raw"
    for i, text in enumerate(TEXTS):
        spk = f"spk{i % 2}"
        path = raw / spk / f"utt{i}.wav"
        save_audio(path, voice(i, 1.6 + 0.2 * i, 120 + 60 * (i % 2)), SR)
        path.with_suffix(".txt").write_text(text, encoding="utf-8")
    codec_cfg = CodecConfig(channels=8, max_channels=32)
    torch.manual_seed(0)
    codec = LatentCodec(codec_cfg)
    ckpt = root / "codec.pt"
    torch.save({"kind": "codec", "model": codec.state_dict(), "codec_config": config_to_dict(codec_cfg)}, ckpt)
    return root, ckpt


@pytest.fixture(scope="module")
def pipeline(corpus):
    root, codec = corpus
    data = root / "data"
    assert script("prepare_manifest").main(
        ["--format", "pairs", "--input", str(root / "raw"), "--out", str(data), "--valid-fraction", "0.0"]) == 0
    train = [json.loads(line) for line in open(data / "train.jsonl", encoding="utf-8")]
    assert len(train) == len(TEXTS) and {r["speaker"] for r in train} == {"spk0", "spk1"}
    assert script("align").main([str(data / "train.jsonl"), str(data / "train_aligned.jsonl"), "--aligner", "proportional"]) == 0
    aligned = [json.loads(line) for line in open(data / "train_aligned.jsonl", encoding="utf-8")]
    assert all(r["words"] and r["words"][0]["start"] is not None for r in aligned)
    gsd_dir = data / "gsd"
    assert script("extract_features").main(
        [str(data / "train_aligned.jsonl"), "--out", str(gsd_dir), "--codec", f"gsd:{codec}", "--batch-size", "2"]) == 0
    manifest = gsd_dir / "train_aligned_gsd.jsonl"
    stats = gsd_dir / "train_aligned_latent_stats.json"
    recs = [json.loads(line) for line in open(manifest, encoding="utf-8")]
    assert len(recs) == len(TEXTS) and all(r["latent_frames"] >= 20 and r["features_file"] for r in recs)
    assert len(json.load(open(stats))["mean"]) == 32
    run = root / "run"
    assert script("train").main([
        "--config", str(ROOT / "configs" / "tiny.yaml"), f"data.train_manifest={manifest}",
        f"data.valid_manifest={manifest}", f"data.latent_stats={stats}", "train.max_steps=4", "train.batch_size=3",
        "train.log_every=2", "train.eval_every=4", "train.ckpt_every=4", f"train.run_dir={run}",
    ]) == 0
    return root, codec, manifest, run / "latest.pt"


def test_pipeline_trains(pipeline):
    _, _, _, ckpt = pipeline
    state = torch.load(ckpt, map_location="cpu", weights_only=False)
    assert state["kind"] == "gsd" and state["step"] == 4
    assert not torch.allclose(state["model"]["normalizer.std"], torch.ones(32))  # dataset statistics were used


def test_synthesize_and_evaluate(pipeline, tmp_path):
    root, codec, manifest, ckpt = pipeline
    out = tmp_path / "synth"
    ref = next((root / "raw" / "spk0").glob("*.wav"))
    assert script("synthesize").main([
        "--checkpoint", str(ckpt), "--codec", f"gsd:{codec}", "--text", "привет мир", "--renditions", "2",
        "--seed", "0", "--reference", str(ref), "--save-voice", str(tmp_path / "v.pt"), "--out", str(out),
    ]) == 0
    assert (out / "0000_0.wav").exists() and (out / "0000_1.wav").exists() and (tmp_path / "v.pt").exists()
    assert script("synthesize").main([
        "--checkpoint", str(ckpt), "--codec", f"gsd:{codec}", "--voice", str(tmp_path / "v.pt"),
        "--text", "раз", "два", "--session", "--out", str(tmp_path / "sess"),
    ]) == 0
    assert (tmp_path / "sess" / "session.wav").exists()
    # never the same twice, across runs: the second run must sound unlike the renditions of the first
    hist = tmp_path / "me.history.jsonl"
    for run in range(2):
        assert script("synthesize").main([
            "--checkpoint", str(ckpt), "--codec", f"gsd:{codec}", "--voice", str(tmp_path / "v.pt"),
            "--text", "привет мир", "--renditions", "2", "--seed", "0", "--history", str(hist),
            "--novelty", "0.001", "--out", str(tmp_path / f"hist{run}"),
        ]) == 0
    rep = json.load(open(tmp_path / "hist1" / "report.json"))
    assert len(hist.read_text(encoding="utf-8").splitlines()) == 4
    assert all(r["novelty"] is not None and r["novelty"] > 0.001 for r in rep)  # same seeds, yet no repeat
    ev = tmp_path / "eval"
    assert script("evaluate_gsd").main([
        "--checkpoint", str(ckpt), "--manifest", str(manifest), "--codec", f"gsd:{codec}",
        "--n-texts", "2", "--renditions", "2", "--out", str(ev), "--max-dtw-frames", "40",
    ]) == 0
    summary = json.load(open(ev / "report.json"))["summary"]
    assert summary["texts"] == 2 and summary["rtf"] > 0 and np.isfinite(summary["latent_variability"])
    assert len((ev / "texts.txt").read_text(encoding="utf-8").splitlines()) == 2

    # any system's wavs on the same texts (how Track A is scored): here the GSD renditions from above
    from gsd.training.aux_models import LatentSpeakerEncoder

    texts = tmp_path / "texts.txt"
    texts.write_text("привет мир\n", encoding="utf-8")
    aux_config = {"latent_dim": 32, "dim": 32, "emb_dim": 16, "n_speakers": 0}
    spk_ckpt = tmp_path / "spk.pt"
    torch.save({"kind": "latent_spk", "aux_config": aux_config,
                "model": LatentSpeakerEncoder(**aux_config).state_dict()}, spk_ckpt)
    ew = tmp_path / "eval_wavs"
    assert script("evaluate_wavs").main([
        "--wavs", str(out), "--texts", str(texts), "--codec", f"gsd:{codec}",
        "--latent-stats", str(manifest.parent / "train_aligned_latent_stats.json"),
        "--speaker-encoder", str(spk_ckpt), "--reference", str(ref), "--max-dtw-frames", "40", "--out", str(ew),
    ]) == 0
    s = json.load(open(ew / "report.json"))["summary"]
    assert s["texts"] == 1 and s["renditions"] == 2
    assert np.isfinite(s["latent_variability"]) and np.isfinite(s["speaker_sim"]) and np.isfinite(s["duration_cv"])
    assert np.isfinite(s["min_pair_distance"]) and 0.0 <= s["near_repeat_rate"] <= 1.0 and s["novelty_units"] == "raw"


def test_registries_and_recording_plan(tmp_path, capsys):
    assert script("data_registry").main(["list", "--markdown"]) == 0
    assert script("model_registry").main(["list"]) == 0
    out = capsys.readouterr().out
    assert "Balalaika" in out and "pocket_tts" in out
    rv = script("record_voice")
    assert rv.main(["--speaker", "me", "--out", str(tmp_path), "--plan"]) == 0
    rows = (tmp_path / "plan.csv").read_text(encoding="utf-8").splitlines()
    assert len(rows) > 300
    # importing recordings made elsewhere: <prompt_id>__<style>__<take>.wav
    first = rows[1].split(",")
    takes = tmp_path / "takes"
    save_audio(takes / f"{first[0]}__{first[1]}__{first[2]}.wav", voice(0, 1.0, 150), SR)
    assert rv.main(["--speaker", "me", "--out", str(tmp_path), "--import-dir", str(takes)]) == 0
    rec = json.loads((tmp_path / "recordings.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert rec["group"] == first[0] and "*" not in rec["transcript"] or rec["style"] == "emphasis"
    assert rec["language"] == "ru"
    assert rv.main(["--speaker", "me", "--out", str(tmp_path / "uk"), "--plan",
                    "--prompts", str(ROOT / "prompts" / "uk_phonetic.txt")]) == 0
    uk_rows = (tmp_path / "uk" / "plan.csv").read_text(encoding="utf-8").splitlines()
    assert len(uk_rows) > 300 and uk_rows[1].endswith(",uk")


def test_prepare_dialogs(corpus, tmp_path):
    root, codec = corpus
    dlg = tmp_path / "dlg"
    a, b = voice(1, 6.0, 120), voice(2, 6.0, 200)
    b = np.roll(b, int(1.5 * SR))  # partner speaks later, with overlap
    save_audio(dlg / "talk.wav", np.stack([a, b[: len(a)]]), SR)
    out = tmp_path / "out"
    assert script("prepare_dialogs").main([
        "--input", str(dlg), "--out", str(out), "--codec", f"gsd:{codec}", "--chunk-s", "4", "--hop-s", "3",
        "--both-roles", "--valid-fraction", "0",
    ]) == 0
    recs = [json.loads(line) for line in open(out / "train.jsonl", encoding="utf-8")]
    assert len(recs) >= 4 and all(r["partner_latents_file"] and r["vad_file"] for r in recs)
    with np.load(out / recs[0]["vad_file"]) as v:
        assert v["va"].shape[1] == 2 and float(v["rate"]) == 50.0


def test_check_transcripts(tmp_path, monkeypatch):
    check_transcripts = importlib.import_module("check_transcripts")
    import gsd.evaluation.asr as asr_mod

    for i in range(3):
        save_audio(tmp_path / "wav" / f"u{i}.wav", np.zeros(16000, np.float32), 16000)
    recs = [{"path": f"wav/u{i}.wav", "start": 0.0, "duration": 1.0, "transcript": t, "language": lang}
            for i, (t, lang) in enumerate([("Прив+іт, *світе*!", "uk"), ("мы поедем", "ru"), ("добрий день", "uk")])]
    (tmp_path / "m.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in recs), encoding="utf-8")
    heard = {"uk": iter(["привіт світе", "добрий вечір"]), "ru": iter(["мы поедем"])}

    class FakePool:  # an ASR per language without downloading anything
        def __init__(self, spec, device="cpu"):
            self.spec = spec

        def __call__(self, wav, sr, language="ru"):
            return next(heard[language])

    monkeypatch.setattr(asr_mod, "ASRPool", FakePool)
    clean = tmp_path / "out" / "clean.jsonl"
    assert check_transcripts.main([str(tmp_path / "m.jsonl"), "--out", str(tmp_path / "out" / "r.tsv"),
                                   "--threshold", "0.25", "--write-clean", str(clean)]) == 0
    report = (tmp_path / "out" / "r.tsv").read_text(encoding="utf-8").splitlines()
    assert report[1].startswith("0.500") and "добрий вечір" in report[1]  # worst first
    kept = [json.loads(line) for line in clean.read_text(encoding="utf-8").splitlines()]
    assert [r["transcript"] for r in kept] == ["Прив+іт, *світе*!", "мы поедем"]  # stress/emphasis are not errors
    assert all(Path(r["path"]).is_absolute() and Path(r["path"]).exists() and "_root" not in r for r in kept)
