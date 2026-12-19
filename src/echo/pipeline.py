"""The single preprocessing path shared by training, evaluation and inference."""

from __future__ import annotations

import numpy as np

from echo.audio import AudioSource, Waveform, Windows, load_audio, segment
from echo.config import Config
from echo.features import log_mel


def load(source: AudioSource, cfg: Config) -> Waveform:
    return load_audio(
        source,
        sample_rate=cfg.audio.sample_rate,
        channel=None if cfg.audio.channel < 0 else cfg.audio.channel,
        max_duration=cfg.audio.max_duration,
    )


def featurize(wave: Waveform, cfg: Config) -> tuple[Windows, np.ndarray]:
    """Window a waveform and return its log-Mel tensor (n_windows, n_mels, t)."""
    windows = segment(wave.samples, wave.sample_rate, cfg.window.seconds, cfg.window.hop_seconds)
    return windows, log_mel(windows.frames, wave.sample_rate, cfg.features)
