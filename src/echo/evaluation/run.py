"""Score the test split with a trained model and report metrics."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np

from echo.datasets.mimii import Recording, resolve, select
from echo.evaluation.metrics import detection_metrics
from echo.models import load_model
from echo.models.scoring import aggregate
from echo.pipeline import featurize_files

log = logging.getLogger(__name__)


def evaluate(
    model_dir: Path, recordings: list[Recording], root: Path, n_jobs: int = 1
) -> dict[str, Any]:
    model = load_model(model_dir)
    test = select(recordings, split="test")
    if not test:
        raise ValueError("no test recordings in the manifest")

    log.info("scoring %d test recordings", len(test))
    features = featurize_files([resolve(root, r) for r in test], model.cfg, n_jobs)
    scores = np.array(
        [
            aggregate(model.detector.window_scores(spec), model.cfg.scoring.aggregation)
            for _, spec in features
        ]
    )
    labels = np.array([r.is_anomalous for r in test], dtype=int)

    return {
        "model": model.metadata["kind"],
        "groups": sorted({r.group for r in test}),
        "clip": detection_metrics(labels, scores, model.thresholds["clip"]),
    }
