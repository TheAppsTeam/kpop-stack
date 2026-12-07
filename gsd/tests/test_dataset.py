import json

import numpy as np
import pytest
import torch

from gsd.training.dataset import BucketBatchSampler, GSDDataset, collate, map_alignment, save_latents


def _make_corpus(tmp_path, n=6, frames=50, long_frames=500):
    recs = []
    rng = np.random.default_rng(0)
    for i in range(n):
        T = long_frames if i == 0 else frames
        lat_path = tmp_path / "lat" / f"u{i}.safetensors"
        save_latents(lat_path, torch.randn(T, 32))
        F = T * 4
        feats = {
            "logf0": np.log(np.full(F, 150.0, np.float32)),
            "vuv": (rng.random(F) > 0.3).astype(np.float32),
            "energy": rng.uniform(-40, -20, F).astype(np.float32),
        }
        np.savez(tmp_path / f"f{i}.npz", **feats)
        n_words = 40 if i == 0 else 4
        dur = T / 12.5
        words = [{"word": f"слово{w}", "start": dur * w / n_words, "end": dur * (w + 0.8) / n_words} for w in range(n_words)]
        words[1]["start"] = words[1]["end"] = None  # one word could not be aligned
        recs.append({
            "path": "book.wav", "start": 10.0 * i, "duration": dur, "speaker": "a" if i % 2 == 0 else "b",
            "transcript": " ".join(w["word"] for w in words) + ".", "words": words,
            "latents_file": str(lat_path), "features_file": f"f{i}.npz", "f0_mean": 0.1,
            "session": "s1", "group": "g1" if i < 4 else None,
        })
    manifest = tmp_path / "train.jsonl"
    manifest.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in recs))
    return manifest


def test_dataset_items_and_crop(tmp_path, tiny_cfg, tok):
    manifest = _make_corpus(tmp_path)
    tiny_cfg.data.max_frames = 100
    ds = GSDDataset(manifest, tiny_cfg, tok, train=True)
    assert len(ds) == 6
    item = ds[0]  # 500 frames -> cropped to <= 100 frames at word boundaries
    T = item["latents"].shape[0]
    assert T <= 100 and item["n_words"] >= 1
    assert (item["word_spans"][item["span_mask"]] <= T).all()
    assert item["is_end"] in (True, False)
    assert item["logf0"].shape == (T, 4) and item["state_targets"].shape == (T, 5)
    assert item["ref_latents"] is not None
    item3 = ds[3]
    assert item3["ctx_latents"] is not None or ds.ctx_drop > 0
    batch = collate([ds[i] for i in range(4)])
    assert batch["latents"].shape[0] == 4 and batch["word_spans"].shape[-1] == 2
    assert batch["prosody_mask"].any() and (batch["breath"][~batch["latent_mask"]] == -100).all()


def test_alignment_mapping():
    spans = map_alignment(["привет", "мир"], [{"word": "Привет", "start": 0.1, "end": 0.4}, {"word": "мир", "start": None, "end": None}])
    assert spans == [(0.1, 0.4), None]
    spans = map_alignment(["а", "б", "в"], [{"word": "а", "start": 0, "end": 1}, {"word": "в", "start": 2, "end": 3}])
    assert spans == [(0.0, 1.0), None, (2.0, 3.0)]


def test_bucket_sampler_groups():
    lengths = [10, 50, 12, 48, 30, 31, 5, 7]
    groups = [0, 0, 0, 0, 1, 1, -1, -1]
    s = BucketBatchSampler(lengths, batch_size=4, groups=groups, group_size=2, seed=1)
    batches = list(s)
    flat = sorted(i for b in batches for i in b)
    assert flat == list(range(8))
    for b in batches:  # members of a group unit stay together
        g = [groups[i] for i in b if groups[i] >= 0]
        for gid in set(g):
            assert g.count(gid) % 2 == 0


def test_read_manifests_glob(tmp_path):
    from gsd.training.dataset import read_manifests, write_jsonl

    write_jsonl(tmp_path / "train_gsd.shard0of2.jsonl", [{"_idx": 0}, {"_idx": 2}])
    write_jsonl(tmp_path / "train_gsd.shard1of2.jsonl", [{"_idx": 1}])
    records, root = read_manifests(tmp_path / "train_gsd*.jsonl")
    assert sorted(r["_idx"] for r in records) == [0, 1, 2]
    assert root == tmp_path
    single, _ = read_manifests(tmp_path / "train_gsd.shard1of2.jsonl")
    assert len(single) == 1
    with pytest.raises(FileNotFoundError):
        read_manifests(tmp_path / "missing_*.jsonl")
