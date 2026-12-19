import numpy as np
import pytest

from echo.config import FeatureConfig
from echo.features import log_mel, mfcc, summarize, window_vectors

SR = 16_000


def tone(freq: float, seconds: float = 1.0) -> np.ndarray:
    t = np.arange(int(seconds * SR)) / SR
    return (0.5 * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def test_log_mel_shape():
    cfg = FeatureConfig()
    frames = np.stack([tone(440), tone(2000), tone(5000)])
    spec = log_mel(frames, SR, cfg)
    assert spec.shape == (3, cfg.n_mels, 1 + (SR - cfg.n_fft) // cfg.hop_length)
    assert spec.dtype == np.float32


def test_log_mel_peak_follows_frequency():
    spec = log_mel(np.stack([tone(300), tone(4000)]), SR, FeatureConfig())
    low_peak, high_peak = spec.mean(axis=-1).argmax(axis=-1)
    assert low_peak < high_peak


def test_log_mel_is_absolute_scale():
    quiet, loud = log_mel(np.stack([0.01 * tone(1000), tone(1000)]), SR, FeatureConfig())
    assert loud.max() - quiet.max() == pytest.approx(40.0, abs=1.0)  # 100x amplitude


def test_mfcc_and_summary_shapes():
    spec = np.random.default_rng(0).normal(size=(4, 64, 32)).astype(np.float32)
    assert mfcc(spec, 13).shape == (4, 13, 32)
    assert summarize(spec).shape == (4, 128)


@pytest.mark.parametrize("representation, dim", [("log_mel", 128), ("mfcc", 40)])
def test_window_vectors(representation, dim):
    spec = np.zeros((2, 64, 32), dtype=np.float32)
    cfg = FeatureConfig(representation=representation)
    assert window_vectors(spec, cfg).shape == (2, dim)


def test_window_vectors_rejects_unknown():
    with pytest.raises(ValueError):
        window_vectors(np.zeros((1, 64, 8)), FeatureConfig(representation="wavelet"))
