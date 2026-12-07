import pytest

from gsd.config import GSDConfig, config_from_dict, config_to_dict, load_config


def test_defaults_roundtrip():
    cfg = GSDConfig()
    again = config_from_dict(config_to_dict(cfg))
    assert again == cfg
    assert cfg.codec.hop == 1920 and abs(cfg.codec.frame_rate - 12.5) < 1e-9


def test_unknown_key_rejected():
    with pytest.raises(KeyError):
        config_from_dict({"model": {"d_modle": 3}})


def test_overrides_and_types(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("model:\n  d_model: 128\n  vap_bins_s: [0.1, 0.2]\n")
    cfg = load_config(p, ["model.n_layers=3", "train.lr=0.001", "model.text.lookahead=4"])
    assert cfg.model.d_model == 128 and cfg.model.n_layers == 3
    assert cfg.model.vap_bins_s == (0.1, 0.2)
    assert isinstance(cfg.train.lr, float) and cfg.model.text.lookahead == 4


@pytest.mark.parametrize("name", ["tiny", "small", "small_ru_uk", "base", "live", "duplex", "codec"])
def test_shipped_configs_load(name):
    from pathlib import Path

    load_config(Path(__file__).resolve().parents[1] / "configs" / f"{name}.yaml")
