from pathlib import Path

import pytest

from echo.audio import Waveform
from echo.config import Config, load_config
from echo.pipeline import featurize

ROOT = Path(__file__).resolve().parents[2]


def test_default_toml_matches_dataclass_defaults():
    assert load_config(ROOT / "configs" / "default.toml") == Config()


def test_round_trip_through_dict():
    cfg = Config.from_dict({"seed": 7, "window": {"seconds": 2.0}})
    assert cfg.seed == 7 and cfg.window.seconds == 2.0
    assert Config.from_dict(cfg.to_dict()) == cfg


def test_unknown_keys_are_rejected():
    with pytest.raises(ValueError, match="hop_secs"):
        Config.from_dict({"window": {"hop_secs": 0.1}})


def test_featurize_uses_config(rng):
    cfg = Config.from_dict({"window": {"seconds": 0.5, "hop_seconds": 0.25}})
    wave = Waveform(rng.standard_normal(16_000).astype("float32"), 16_000)
    windows, spec = featurize(wave, cfg)
    assert len(windows) == 3
    assert spec.shape[:2] == (3, cfg.features.n_mels)
