"""MFCCs and per-window summary vectors for the classical baselines."""

from __future__ import annotations

import librosa
import numpy as np

from echo.config import FeatureConfig


def mfcc(log_mel_db: np.ndarray, n_mfcc: int) -> np.ndarray:
    """MFCCs from a dB log-Mel spectrogram: (..., n_mels, t) -> (..., n_mfcc, t)."""
    return librosa.feature.mfcc(S=log_mel_db, n_mfcc=n_mfcc).astype(np.float32)


def summarize(spec: np.ndarray) -> np.ndarray:
    """Mean and standard deviation over time: (n, bins, t) -> (n, 2 * bins)."""
    return np.concatenate([spec.mean(axis=-1), spec.std(axis=-1)], axis=-1)


def window_vectors(log_mel_db: np.ndarray, cfg: FeatureConfig) -> np.ndarray:
    """Fixed-length vector per window, used by the scikit-learn baselines."""
    if cfg.representation == "log_mel":
        return summarize(log_mel_db)
    if cfg.representation == "mfcc":
        return summarize(mfcc(log_mel_db, cfg.n_mfcc))
    raise ValueError(f"unknown representation: {cfg.representation!r}")
