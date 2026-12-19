"""The single preprocessing path shared by training, evaluation and inference."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed

from echo.audio import AudioSource, Waveform, Windows, load_audio, segment
from echo.config import Config
from echo.features import log_mel
from echo.models.scoring import ScoredRecording, score_recording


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


def featurize_file(path: Path, cfg: Config) -> tuple[Windows, np.ndarray]:
    return featurize(load(path, cfg), cfg)


def featurize_files(
    paths: Sequence[Path], cfg: Config, n_jobs: int = 1
) -> list[tuple[Windows, np.ndarray]]:
    """Featurize many recordings, optionally in parallel processes."""
    return Parallel(n_jobs=n_jobs)(delayed(featurize_file)(p, cfg) for p in paths)


def score_features(
    detector, features: Sequence[tuple[Windows, np.ndarray]], cfg: Config
) -> list[ScoredRecording]:
    """Score featurized recordings: window scores, clip score and timeline."""
    return [
        score_recording(detector, w.starts, w.window_seconds, spec, w.duration, cfg.scoring)
        for w, spec in features
    ]
