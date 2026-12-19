"""Helpers shared by the baseline and autoencoder training workflows."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from echo.audio import Windows
from echo.config import Config
from echo.datasets.mimii import Recording, resolve, select
from echo.models.scoring import calibrate
from echo.pipeline import featurize_files, score_features

log = logging.getLogger(__name__)


def load_split(
    recordings: list[Recording], root: Path, split: str, cfg: Config, n_jobs: int = 1
) -> list[tuple[Windows, np.ndarray]]:
    """(windows, log-Mel tensor) for every recording in ``split``."""
    chosen = select(recordings, split=split)
    log.info("featurizing %d %s recordings", len(chosen), split)
    return featurize_files([resolve(root, r) for r in chosen], cfg, n_jobs)


def calibrate_detector(detector, val, cfg: Config) -> dict[str, float]:
    scored = score_features(detector, val, cfg)
    thresholds = calibrate(scored, cfg.scoring)
    log.info("thresholds: %s", thresholds)
    return thresholds
