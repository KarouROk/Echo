"""Split a waveform into fixed-length, overlapping analysis windows."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from echo.audio.io import AudioError


@dataclass(frozen=True)
class Windows:
    frames: np.ndarray  # (n_windows, window_samples)
    starts: np.ndarray  # start time of each window, in seconds
    window_seconds: float
    duration: float  # of the whole signal, seconds

    def __len__(self) -> int:
        return len(self.frames)

    @property
    def ends(self) -> np.ndarray:
        return self.starts + self.window_seconds


def window_starts(n_samples: int, window: int, hop: int) -> np.ndarray:
    """Start indices of every window, in samples.

    Windows advance by ``hop``. If the last regular window does not reach the
    end of the signal, one extra window is aligned to the end so the tail is
    still scored (instead of padding it with artificial silence).
    """
    if n_samples < window:
        raise AudioError(f"signal has {n_samples} samples, need at least {window} for one window")
    starts = np.arange(0, n_samples - window + 1, hop)
    if starts[-1] + window < n_samples:
        starts = np.append(starts, n_samples - window)
    return starts


def segment(
    samples: np.ndarray, sample_rate: int, window_seconds: float, hop_seconds: float
) -> Windows:
    window = round(window_seconds * sample_rate)
    hop = round(hop_seconds * sample_rate)
    if window <= 0 or hop <= 0:
        raise ValueError("window and hop must be positive")
    if hop > window:
        raise ValueError("hop longer than the window would skip audio")

    starts = window_starts(len(samples), window, hop)
    frames = np.stack([samples[s : s + window] for s in starts])
    return Windows(frames, starts / sample_rate, window / sample_rate, len(samples) / sample_rate)
