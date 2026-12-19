import numpy as np
import pytest
import soundfile as sf


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(0)


@pytest.fixture
def wav_file(tmp_path, rng):
    """A 2 s, 2-channel 16 kHz recording with different content per channel."""
    sr = 16_000
    t = np.arange(2 * sr) / sr
    left = 0.5 * np.sin(2 * np.pi * 440 * t)
    right = 0.1 * rng.standard_normal(len(t))
    path = tmp_path / "clip.wav"
    sf.write(path, np.stack([left, right], axis=1), sr)
    return path
