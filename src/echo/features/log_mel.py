"""Log-Mel spectrograms of analysis windows."""

from __future__ import annotations

import librosa
import numpy as np

from echo.config import FeatureConfig


def log_mel(frames: np.ndarray, sample_rate: int, cfg: FeatureConfig) -> np.ndarray:
    """Log-Mel spectrogram in dB for each window.

    ``frames`` has shape (n_windows, n_samples); the result has shape
    (n_windows, n_mels, n_time_frames). The dB scale is absolute (ref=1, no
    ``top_db`` clipping) so a machine getting louder is visible to the models.

    ``center=False``: frames lie entirely inside the window. With centring,
    the first and last frames are half zero-padding, which the autoencoder
    reconstructs badly and which showed up as false peaks at clip edges.
    """
    mel = librosa.feature.melspectrogram(
        y=frames,
        sr=sample_rate,
        n_fft=cfg.n_fft,
        hop_length=cfg.hop_length,
        n_mels=cfg.n_mels,
        fmin=cfg.fmin,
        fmax=min(cfg.fmax, sample_rate / 2),
        power=2.0,
        center=False,
    )
    return librosa.power_to_db(mel, ref=1.0, top_db=None).astype(np.float32)


def mel_band_centres(cfg: FeatureConfig, sample_rate: int) -> np.ndarray:
    """Centre frequency in Hz of each mel band, to report bands in human units."""
    fmax = min(cfg.fmax, sample_rate / 2)
    return librosa.mel_frequencies(n_mels=cfg.n_mels + 2, fmin=cfg.fmin, fmax=fmax)[1:-1]


def top_bands(band_scores: np.ndarray, centres: np.ndarray, k: int = 3) -> list[float]:
    """Centre frequencies of the ``k`` highest-scoring bands, highest first."""
    return [round(float(centres[i]), 1) for i in np.argsort(band_scores)[::-1][:k]]
