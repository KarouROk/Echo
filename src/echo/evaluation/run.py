"""Score the test split with a trained model and report metrics."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np

from echo.datasets.mimii import Recording, resolve, select
from echo.evaluation.localization import localization_metrics
from echo.evaluation.metrics import detection_metrics
from echo.models import load_model
from echo.models.scoring import find_segments
from echo.pipeline import featurize_files, score_features

log = logging.getLogger(__name__)


def evaluate(
    model_dir: Path,
    recordings: list[Recording],
    root: Path,
    events: dict[str, list[tuple[float, float]]] | None = None,
    n_jobs: int = 1,
) -> dict[str, Any]:
    """Clip-level metrics, plus localisation metrics when reference ``events`` are given."""
    model = load_model(model_dir)
    test = select(recordings, split="test")
    if not test:
        raise ValueError("no test recordings in the manifest")

    log.info("scoring %d test recordings", len(test))
    features = featurize_files([resolve(root, r) for r in test], model.cfg, n_jobs)
    scored = score_features(model.detector, features, model.cfg)
    scores = np.array([r.clip_score for r in scored])
    labels = np.array([r.is_anomalous for r in test], dtype=int)

    report = {
        "model": model.metadata["kind"],
        "groups": sorted({r.group for r in test}),
        "clip": detection_metrics(labels, scores, model.thresholds["clip"]),
    }

    if events is not None:
        sc = model.cfg.scoring
        predictions = [
            find_segments(
                r.timeline, model.thresholds["frame"], sc.min_segment_seconds, sc.merge_gap_seconds
            )  # fmt: skip
            for r in scored
        ]
        references = [events.get(r.path, []) for r in test]
        report["localization"] = localization_metrics(
            [r.timeline for r in scored], predictions, references
        )
    return report
