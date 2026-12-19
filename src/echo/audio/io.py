"""Read recordings into mono float32 waveforms at a fixed sample rate."""

from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

AudioSource = str | Path | bytes


class AudioError(ValueError):
    """Raised when a recording is unreadable or unusable."""


@dataclass(frozen=True)
class Waveform:
    samples: np.ndarray  # shape (n_samples,), float32
    sample_rate: int

    @property
    def duration(self) -> float:
        return len(self.samples) / self.sample_rate


def load_audio(
    source: AudioSource,
    sample_rate: int = 16_000,
    channel: int | None = 0,
    max_duration: float | None = None,
) -> Waveform:
    """Load a recording as a mono waveform resampled to ``sample_rate``.

    ``channel`` selects one channel of a multichannel file (MIMII is 8-channel);
    ``None`` averages all channels. ``max_duration`` (seconds) is checked from the
    file header *before* decoding, so an oversized upload is rejected cheaply.
    """
    if isinstance(source, bytes):
        source = io.BytesIO(source)

    try:
        with sf.SoundFile(source) as f:
            if f.frames <= 0:
                raise AudioError("recording is empty")
            if max_duration is not None and f.frames / f.samplerate > max_duration:
                raise AudioError(
                    f"recording is {f.frames / f.samplerate:.1f}s, limit is {max_duration:.1f}s"
                )
            data = f.read(dtype="float32", always_2d=True)  # (n_samples, n_channels)
            native_rate = f.samplerate
    except (sf.SoundFileError, RuntimeError) as exc:
        raise AudioError(f"could not decode audio: {exc}") from exc

    if channel is None:
        samples = data.mean(axis=1)
    elif 0 <= channel < data.shape[1]:
        samples = data[:, channel]
    else:
        raise AudioError(f"channel {channel} requested but file has {data.shape[1]}")

    if not np.all(np.isfinite(samples)):
        raise AudioError("recording contains NaN or infinite samples")

    if native_rate != sample_rate:
        samples = librosa.resample(samples, orig_sr=native_rate, target_sr=sample_rate)

    return Waveform(np.ascontiguousarray(samples, dtype=np.float32), sample_rate)
