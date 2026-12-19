"""Anomaly detectors. Each one maps log-Mel windows to one score per window."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from echo.artifacts import read_artifact
from echo.config import Config
from echo.models.autoencoder import AutoencoderDetector
from echo.models.baselines import GMMDetector, IsolationForestDetector


class Detector(Protocol):
    kind: str
    weights_file: str

    def window_scores(self, log_mel_db: np.ndarray) -> np.ndarray: ...

    def save(self, out_dir: Path) -> None: ...


DETECTORS = {
    IsolationForestDetector.kind: IsolationForestDetector,
    GMMDetector.kind: GMMDetector,
    AutoencoderDetector.kind: AutoencoderDetector,
}


@dataclass
class TrainedModel:
    cfg: Config
    metadata: dict[str, Any]
    detector: Detector

    @property
    def thresholds(self) -> dict[str, float]:
        return self.metadata["thresholds"]


def load_model(model_dir: str | Path) -> TrainedModel:
    cfg, meta, weights = read_artifact(model_dir)
    try:
        cls = DETECTORS[meta["kind"]]
    except KeyError:
        raise ValueError(f"unknown model kind: {meta.get('kind')!r}") from None
    if cls is AutoencoderDetector:
        detector = cls.load(weights, cfg.features, cfg.autoencoder)
    else:
        detector = cls.load(weights, cfg.features)
    return TrainedModel(cfg, meta, detector)
