"""Fit a scikit-learn baseline on the normal training clips of one machine."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from echo.artifacts import write_artifact
from echo.config import Config
from echo.datasets.mimii import Recording
from echo.models.baselines import GMMDetector, IsolationForestDetector
from echo.training.common import calibrate_detector, load_split

log = logging.getLogger(__name__)

BASELINES = {cls.kind: cls for cls in (IsolationForestDetector, GMMDetector)}


def train_baseline(
    recordings: list[Recording],
    root: Path,
    cfg: Config,
    out_dir: Path,
    kind: str = "isolation_forest",
    n_jobs: int = 1,
) -> Path:
    if kind not in BASELINES:
        raise ValueError(f"unknown baseline {kind!r}; choose from {sorted(BASELINES)}")

    train = load_split(recordings, root, "train", cfg, n_jobs)
    val = load_split(recordings, root, "val", cfg, n_jobs)
    if not train:
        raise ValueError("no training recordings in the manifest")

    windows = np.concatenate([spec for _, spec in train])
    log.info("fitting %s on %d windows", kind, len(windows))
    detector = BASELINES[kind](cfg.features, seed=cfg.seed).fit(windows)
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
