"""Fit a scikit-learn baseline on the normal training clips of one machine."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from echo.artifacts import write_artifact
from echo.audio import Windows
from echo.config import Config
from echo.datasets.mimii import Recording, resolve, select
from echo.models import DETECTORS
from echo.models.scoring import ScoredRecording, calibrate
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
    scored: list[ScoredRecording] = score_features(detector, val, cfg)
    thresholds = calibrate(scored, cfg.scoring)
    log.info("thresholds: %s", thresholds)
    return thresholds


def train_baseline(
    recordings: list[Recording],
    root: Path,
    cfg: Config,
    out_dir: Path,
    kind: str = "isolation_forest",
    n_jobs: int = 1,
) -> Path:
    if kind not in DETECTORS:
        raise ValueError(f"unknown baseline {kind!r}; choose from {sorted(DETECTORS)}")

    train = load_split(recordings, root, "train", cfg, n_jobs)
    val = load_split(recordings, root, "val", cfg, n_jobs)
    if not train:
        raise ValueError("no training recordings in the manifest")

    windows = np.concatenate([spec for _, spec in train])
    log.info("fitting %s on %d windows", kind, len(windows))
    detector = DETECTORS[kind](cfg.features, seed=cfg.seed).fit(windows)
    thresholds = calibrate_detector(detector, val, cfg)

    out_dir.mkdir(parents=True, exist_ok=True)
    detector.save(out_dir)
    return write_artifact(
        out_dir,
        cfg,
        detector.weights_file,
        {
            "kind": kind,
            "groups": sorted({r.group for r in recordings}),
            "thresholds": thresholds,
            "train": {"recordings": len(train), "windows": int(len(windows))},
            "val": {"recordings": len(val)},
        },
    )
