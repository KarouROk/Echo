"""Experiment configuration loaded from TOML.

Every parameter that changes the features or the model lives here, and the
resolved config is saved next to each trained model, so inference always
replays exactly the preprocessing used during training.
"""

from __future__ import annotations

import tomllib
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class AudioConfig:
    sample_rate: int = 16_000
    channel: int = 0  # -1 averages all channels
    max_duration: float = 60.0  # seconds; longer files are rejected


@dataclass(frozen=True)
class WindowConfig:
    seconds: float = 1.0
    hop_seconds: float = 0.5


@dataclass(frozen=True)
class FeatureConfig:
    n_fft: int = 1024
    hop_length: int = 512
    n_mels: int = 64
    fmin: float = 0.0
    fmax: float = 8_000.0
    n_mfcc: int = 20
    representation: str = "log_mel"  # baseline input: "log_mel" or "mfcc"


@dataclass(frozen=True)
class ScoringConfig:
    aggregation: str = "mean"  # clip score from window scores: "mean" or "max"
    clip_quantile: float = 0.95  # of validation clip scores -> clip threshold
    frame_quantile: float = 0.99  # of validation timeline scores -> frame threshold
    smoothing_seconds: float = 0.25  # median filter on the score timeline
    min_segment_seconds: float = 0.1  # shorter detections are dropped
    merge_gap_seconds: float = 0.1  # detections closer than this are merged


@dataclass(frozen=True)
class AutoencoderConfig:
    base_channels: int = 32
    latent_channels: int = 16
    epochs: int = 40
    batch_size: int = 128
    learning_rate: float = 1e-3
    weight_decay: float = 1e-5
    patience: int = 5  # epochs without validation improvement before stopping


@dataclass(frozen=True)
class Config:
    audio: AudioConfig = field(default_factory=AudioConfig)
    window: WindowConfig = field(default_factory=WindowConfig)
    features: FeatureConfig = field(default_factory=FeatureConfig)
    scoring: ScoringConfig = field(default_factory=ScoringConfig)
    autoencoder: AutoencoderConfig = field(default_factory=AutoencoderConfig)
    seed: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Config:
        return _build(cls, data)


def load_config(path: str | Path) -> Config:
    with Path(path).open("rb") as f:
        return Config.from_dict(tomllib.load(f))


def _build(cls: type, data: dict[str, Any]):
    """Instantiate a (nested) dataclass, rejecting unknown keys to catch typos."""
    known = {f.name: f for f in fields(cls)}
    unknown = set(data) - set(known)
    if unknown:
        raise ValueError(f"unknown {cls.__name__} keys: {sorted(unknown)}")

    kwargs = {}
    for name, value in data.items():
        default = known[name].default_factory  # nested sections use a factory
        if isinstance(value, dict) and callable(default):
            kwargs[name] = _build(type(default()), value)
        else:
            kwargs[name] = value
    return cls(**kwargs)
