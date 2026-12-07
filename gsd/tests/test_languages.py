"""Ukrainian and multilingual support: text, language detection, bilingual model, data, config, runtime."""

import json
import sys
import unicodedata
from pathlib import Path

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from gsd.config import config_from_dict, load_config
from gsd.model import GSDModel, save_checkpoint
from gsd.text.languages import detect_language, language_index, resolve_language
from gsd.text.tokenizer import DEFAULT_ALPHABET, UKRAINIAN, UNK_ID, CharTokenizer, normalize_text
from gsd.training.dataset import GSDDataset, SyntheticDataset, collate, language_repeats, save_latents
from gsd.training.trainer import Trainer

ROOT = Path(__file__).resolve().parents[1]
TINY = {
    "d_model": 64, "n_layers": 2, "n_heads": 4,
    "text": {"n_layers": 1, "n_heads": 4, "n_conv": 1},
    "voice": {"dim": 32, "hidden": 32, "n_layers": 1},
    "state": {"dim": 16},
    "hierarchy": {"conv_dim": 4, "utt_dim": 8, "word_dim": 4, "word_prior_layers": 1},
    "flow": {"width": 64, "n_layers": 2},
    "memory_tokens": 2,
}


def _cfg(languages=("ru", "uk"), **data):
    return config_from_dict({"model": {**TINY, "languages": list(languages)}, "data": data})


# -- text ---------------------------------------------------------------------------------------------


def test_ukrainian_normalisation_and_tokens():
    assert normalize_text("Пʼять, сім’я і м`ята") == "п'ять, сім'я і м'ята"
    decomposed = unicodedata.normalize("NFD", "Ї́жак")  # і + U+0308 + accent
    assert normalize_text(decomposed) == "+їжак"
    tok = CharTokenizer()
    enc = tok.encode("Ґанок, їжак, є і п'ять.")
    assert UNK_ID not in enc.ids
    assert enc.words == ["ґанок", "їжак", "є", "і", "п'ять"]


def test_russian_ids_do_not_change():
    old = CharTokenizer(DEFAULT_ALPHABET[: -len(UKRAINIAN)])  # the alphabet before Ukrainian was added
    new = CharTokenizer()
    text = "Съешь же ещё этих мягких французских булок, да выпей чаю! +ё 123"
    assert old.encode(text).ids == new.encode(text).ids
    assert new.vocab_size == old.vocab_size + len(UKRAINIAN)


def test_detect_and_resolve_language():
    assert detect_language("Привіт, як справи?") == "uk"
    assert detect_language("Съешь ещё булок") == "ru"
    assert detect_language("так") is None
    langs = ("ru", "uk")
    assert resolve_language(langs, "auto", "Їжак") == "uk"
    assert resolve_language(langs, None, "так", fallback="uk") == "uk"
    assert resolve_language(langs, None, "так") == "ru"
    assert resolve_language(("ru",), None, "Привіт") == "ru"  # one-language model: nothing to choose
    assert language_index(langs, "uk") == 1 and language_index(langs, None) == 0
    with pytest.raises(ValueError, match="not supported"):
        language_index(("ru",), "uk")


# -- model --------------------------------------------------------------------------------------------


def test_bilingual_model_trains_and_generates():
    cfg = _cfg()
    tok = CharTokenizer()
    model = GSDModel(cfg.model, tok.vocab_size)
    assert model.lang_text is not None and float(model.lang_text.weight.detach().abs().sum()) == 0.0  # starts neutral
    ds = SyntheticDataset(tok, cfg, n_items=8, n_speakers=2)
    batch = collate([ds[i] for i in range(8)])
    assert set(batch["lang_ids"].tolist()) == {0, 1}
    model.train()
    loss, logs = model.compute_losses(batch, step=100, loss_cfg=cfg.loss)
    loss.backward()
    assert model.lang_text.weight.grad.abs().sum() > 0 and model.lang_cond.weight.grad.abs().sum() > 0
    # the language changes the condition once the embeddings are learned
    model.eval()
    with torch.no_grad():
        model.lang_text.weight.normal_(0, 0.5)
        model.lang_cond.weight.normal_(0, 0.5)
    enc = tok.encode("ми поїдемо")
    t = torch.tensor([enc.ids])
    args = (t, torch.ones_like(t, dtype=torch.bool), torch.tensor([enc.word_ids]), torch.ones(1, len(enc.words), dtype=torch.bool))
    conds = []
    for code in ("ru", "uk"):
        torch.manual_seed(0)
        gs = model.prepare(*args, temperatures=(0, 0, 0), lang_ids=model.language_ids(code))
        assert gs.extra["lang_ids"].tolist() == [model.languages.index(code)]
        conds.append(gs.cond)
        x, _ = model.step(gs)
        assert torch.isfinite(x).all()
    assert not torch.allclose(conds[0], conds[1])


def test_one_language_model_is_unchanged():
    cfg = _cfg(languages=("ru",))
    model = GSDModel(cfg.model, CharTokenizer().vocab_size)
    assert model.lang_text is None and not any("lang" in n for n, _ in model.named_parameters())
    with pytest.raises(ValueError):
        model.language_ids("uk")


def test_warm_start_grows_text_embedding(tmp_path):
    tok = CharTokenizer()
    old_vocab = tok.vocab_size - len(UKRAINIAN)
    ru_cfg = _cfg(languages=("ru",))
    ru_model = GSDModel(ru_cfg.model, old_vocab)  # a model trained before Ukrainian letters existed
    ckpt = tmp_path / "ru.pt"
    save_checkpoint(ckpt, ru_model, ru_cfg)
    cfg = _cfg()
    cfg.train.run_dir = str(tmp_path / "run")
    model = GSDModel(cfg.model, tok.vocab_size)
    loader = DataLoader(SyntheticDataset(tok, cfg, n_items=4), batch_size=2, collate_fn=collate)
    trainer = Trainer(model, lambda m, b, s: m.compute_losses(b, s, cfg.loss), loader, cfg.train, device="cpu", full_config=cfg)
    report = trainer.warm_start(str(ckpt))
    assert "text_encoder.emb.weight" in report["grown"]
    assert torch.equal(model.text_encoder.emb.weight[:old_vocab], ru_model.text_encoder.emb.weight)
    own = model.state_dict()
    for name, value in ru_model.state_dict().items():  # everything else is taken over as is
        if name != "text_encoder.emb.weight":
            assert torch.equal(own[name], value), name
    assert "lang_text.weight" in report["missing"] and float(model.lang_text.weight.detach().abs().sum()) == 0.0


# -- data ---------------------------------------------------------------------------------------------


def _corpus(folder: Path, n: int, language=None, speaker="a", frames=40):
    folder.mkdir(parents=True, exist_ok=True)
    recs = []
    for i in range(n):
        save_latents(folder / f"u{i}.safetensors", torch.randn(frames, 32))
        F = frames * 4
        np.savez(folder / f"f{i}.npz", logf0=np.full(F, np.log(150.0), np.float32),
                 vuv=np.ones(F, np.float32), energy=np.full(F, -30.0, np.float32))
        r = {"path": "x.wav", "start": 5.0 * i, "duration": frames / 12.5, "speaker": speaker,
             "transcript": "ми поїдемо" if language == "uk" else "мы поедем",
             "latents_file": f"u{i}.safetensors", "features_file": f"f{i}.npz", "session": f"{speaker}/s"}
        if language:
            r["language"] = language
        recs.append(r)
    (folder / "train.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in recs), encoding="utf-8")
    return folder / "train.jsonl"


def test_dataset_languages_roots_and_balancing(tmp_path):
    _corpus(tmp_path / "ru", 4)  # no language field -> the default (ru)
    _corpus(tmp_path / "uk" / "lada", 2, language="uk", speaker="lada")
    spec = f"{tmp_path / 'ru' / 'train.jsonl'},{tmp_path / 'uk' / '*' / 'train.jsonl'}"
    tok = CharTokenizer()
    ds = GSDDataset(spec, _cfg(), tok, train=False)  # relative paths resolve per manifest folder
    assert len(ds) == 6 and sorted(ds.language_hours) == ["ru", "uk"]
    items = [ds[i] for i in range(len(ds))]
    assert sorted(it["lang_id"] for it in items) == [0, 0, 0, 0, 1, 1]
    assert all(it["logf0"] is not None for it in items)
    assert collate(items)["lang_ids"].tolist().count(1) == 2
    balanced = GSDDataset(spec, _cfg(language_sampling_alpha=0.0), tok, train=True)
    assert balanced.language_repeat == {"ru": 1, "uk": 2} and len(balanced) == 8
    assert len(GSDDataset(spec, _cfg(language_sampling_alpha=0.0), tok, train=False)) == 6  # validation: as is
    with pytest.raises(ValueError, match="languages"):
        GSDDataset(spec, _cfg(languages=("ru",)), tok)


def test_manifest_repeat_and_groups(tmp_path):
    from gsd.training.dataset import manifest_parts, read_manifests

    corpus = _corpus(tmp_path / "corpus", 4, speaker="c")
    own = _corpus(tmp_path / "own", 2, language="uk", speaker="me")
    recs = [json.loads(line) for line in own.read_text(encoding="utf-8").splitlines()]
    for r in recs:
        r["group"] = "p1"  # two renditions of one text
    own.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in recs), encoding="utf-8")
    spec = f"{tmp_path / 'own' / '*.jsonl'}@3,{corpus}"
    assert manifest_parts(spec) == [(str(own), 3), (str(corpus), 1)]
    records, _ = read_manifests(spec)
    assert [r.get("_repeat", 1) for r in records] == [3, 3, 1, 1, 1, 1]
    with pytest.raises(ValueError):
        manifest_parts(f"{corpus}@0")
    tok = CharTokenizer()
    ds = GSDDataset(spec, _cfg(), tok, train=True)
    assert len(ds) == 2 * 3 + 4
    assert len(GSDDataset(spec, _cfg(), tok, train=False)) == 6  # validation: no repeats
    # language balance multiplies the manifest repeat: uk (2 utts) x2 by alpha=0 -> 2 x 3 x 2
    assert len(GSDDataset(spec, _cfg(language_sampling_alpha=0.0), tok, train=True)) == 12 + 4
    groups = ds.groups()
    by_group: dict = {}
    for j, g in enumerate(groups):
        if g >= 0:
            by_group.setdefault(g, []).append(ds.index[j])
    assert len(by_group) == 3  # one group per copy
    assert all(sorted(members) == sorted(set(members)) and len(members) == 2 for members in by_group.values())


def test_language_repeats():
    assert language_repeats({"ru": 1000.0, "uk": 10.0}, 0.5) == {"ru": 1, "uk": 10}
    assert language_repeats({"ru": 1000.0, "uk": 10.0}, 1.0) == {"ru": 1, "uk": 1}
    assert language_repeats({"ru": 1000.0, "uk": 1.0}, 0.0, max_repeat=50) == {"ru": 1, "uk": 50}


# -- config, DSL, runtime -------------------------------------------------------------------------------


def test_config_extends(tmp_path):
    cfg = load_config(ROOT / "configs" / "small_ru_uk.yaml")
    small = load_config(ROOT / "configs" / "small.yaml")
    assert cfg.model.languages == ("ru", "uk") and cfg.model.n_layers == small.model.n_layers
    assert cfg.model.text.n_layers == small.model.text.n_layers and cfg.loss.guided_attention == small.loss.guided_attention
    assert "data/uk/" in cfg.data.train_manifest and cfg.train.run_dir == "runs/gsd_small_ru_uk"
    (tmp_path / "a.yaml").write_text("extends: b.yaml\n", encoding="utf-8")
    (tmp_path / "b.yaml").write_text("extends: a.yaml\n", encoding="utf-8")
    with pytest.raises(ValueError, match="loop"):
        load_config(tmp_path / "a.yaml")


def test_dsl_language_field():
    from gsd.runtime.language_bindings import parse

    voices, calls = parse('voice Oksana { identity: ephemeral; language: uk; }\nOksana.speak("Привіт", language: uk);')
    assert voices["Oksana"].language == "uk" and calls[0].kwargs == {"language": "uk"}
    assert parse("voice A { identity: ephemeral; language: auto; }")[0]["A"].language == "auto"
    with pytest.raises(ValueError, match="language"):
        parse("voice A { identity: ephemeral; language: ukrainian; }")


def test_session_follows_language(fake_backend):
    from gsd.runtime.inference import GSDSynthesizer, SpeechSession

    cfg = _cfg()
    tok = CharTokenizer()
    model = GSDModel(cfg.model, tok.vocab_size)
    with torch.no_grad():
        model.stop_head.bias.fill_(-3.0)
    synth = GSDSynthesizer(model, tok, fake_backend)
    session = SpeechSession(synth, None, variation="low", seed=0)
    session.say("Привіт, як справи?", max_frames=3)
    assert session.last_language == "uk"
    session.say("так", max_frames=3)  # no distinctive letters: keeps the language of the conversation
    assert session.last_language == "uk"
    session.say("Всё хорошо, спасибо.", max_frames=3)
    assert session.last_language == "ru"
    session.say("так", max_frames=3, language="uk")
    assert session.last_language == "uk"
    with pytest.raises(ValueError):
        synth.prepare("hallo", language="de")


# -- scripts and evaluation ---------------------------------------------------------------------------


def test_prepare_manifest_language_and_prefix(tmp_path):
    scripts = ROOT / "scripts"
    if str(scripts) not in sys.path:
        sys.path.insert(0, str(scripts))
    import prepare_manifest

    from gsd.audio import save_audio

    for i, text in enumerate(["Привіт, світе.", "Добрий день!"]):
        save_audio(tmp_path / "raw" / "spk0" / f"u{i}.wav", np.zeros(24000, np.float32), 24000)
        (tmp_path / "raw" / "spk0" / f"u{i}.txt").write_text(text, encoding="utf-8")
    out = tmp_path / "uk"
    assert prepare_manifest.main(["--format", "pairs", "--input", str(tmp_path / "raw"), "--out", str(out),
                                  "--language", "uk", "--speaker-prefix", "lada_", "--valid-fraction", "0"]) == 0
    recs = [json.loads(line) for line in open(out / "train.jsonl", encoding="utf-8")]
    assert len(recs) == 2 and {r["language"] for r in recs} == {"uk"} and {r["speaker"] for r in recs} == {"lada_spk0"}
    assert prepare_manifest.stress_to_plus("Приві́т, сві́те") == "Прив+іт, св+іте"
    # own recordings: every rendition of a text lands on the same side of the split
    own = [{"path": str(tmp_path / "raw" / "spk0" / f"u{i % 2}.wav"), "start": 0.0, "duration": 1.0,
            "transcript": "Текст номер {}.".format(i // 4), "speaker": "me", "session": f"me/s0{i % 3}",
            "group": f"uk_phonetic_{i // 4:04d}", "style": "neutral", "take": i % 4, "language": "uk"}
           for i in range(40)]
    (tmp_path / "recordings.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in own), encoding="utf-8")
    assert prepare_manifest.main(["--format", "manifest", "--input", str(tmp_path / "recordings.jsonl"),
                                  "--out", str(tmp_path / "own"), "--valid-by", "group", "--valid-fraction", "0.5"]) == 0
    sides = {}
    for name in ("train", "valid"):
        for line in open(tmp_path / "own" / f"{name}.jsonl", encoding="utf-8"):
            sides.setdefault(json.loads(line)["group"], set()).add(name)
    assert len(sides) == 10 and all(len(v) == 1 for v in sides.values())
    assert {"train", "valid"} == set().union(*sides.values())
    assert prepare_manifest.has_stress("з+амок") and not prepare_manifest.has_stress("замок")


def test_asr_pool_specs_and_wer():
    from gsd.evaluation.asr import ASRPool
    from gsd.evaluation.metrics import wer
    from gsd.training.alignment import translit

    assert ASRPool("auto").spec_for("uk") == "hf:openai/whisper-large-v3"
    assert ASRPool("auto").spec_for("ru").startswith("gigaam:")
    pool = ASRPool("ru=gigaam:v3_e2e_rnnt,uk=hf:Yehor/w2v-bert-uk-v2.1")
    assert pool.spec_for("uk") == "hf:Yehor/w2v-bert-uk-v2.1" and pool.spec_for("ru") == "gigaam:v3_e2e_rnnt"
    assert ASRPool("hf:x").spec_for("uk") == "hf:x"
    assert wer("п'ять гривень", "пʼять гривень") == 0.0 and wer("п'ять", "пять") == 0.0
    assert translit("гриб", "uk") == "hryb" and translit("гриб", "ru") == "grib"
