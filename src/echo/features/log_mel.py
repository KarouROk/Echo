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
    )
    return librosa.power_to_db(mel, ref=1.0, top_db=None).astype(np.float32)
