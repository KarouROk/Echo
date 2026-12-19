"""Turning window scores into clip scores and thresholds.

Convention used everywhere in Echo: a higher score means more anomalous.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from echo.config import ScoringConfig


def aggregate(window_scores: np.ndarray, method: str = "mean") -> float:
    if len(window_scores) == 0:
        raise ValueError("no window scores to aggregate")
    if method == "mean":
        return float(np.mean(window_scores))
    if method == "max":
        return float(np.max(window_scores))
    raise ValueError(f"unknown aggregation: {method!r}")


def calibrate_threshold(normal_scores: np.ndarray, quantile: float) -> float:
    """Threshold that flags roughly ``1 - quantile`` of normal data.

    Calibrated on validation clips that contain only normal operation, so
    no anomalous data (and nothing from the test set) is used.
    """
    if not 0 < quantile < 1:
        raise ValueError("quantile must be in (0, 1)")
    if len(normal_scores) == 0:
        raise ValueError("need at least one normal score to calibrate")
    return float(np.quantile(normal_scores, quantile))


def calibrate(val_window_scores: Sequence[np.ndarray], cfg: ScoringConfig) -> dict[str, float]:
    """Clip- and window-level thresholds from validation recordings."""
    if not val_window_scores:
        raise ValueError("no validation recordings; set a val_fraction > 0 when splitting")
    clip_scores = np.array([aggregate(s, cfg.aggregation) for s in val_window_scores])
    return {
        "clip": calibrate_threshold(clip_scores, cfg.clip_quantile),
        "window": calibrate_threshold(np.concatenate(val_window_scores), cfg.window_quantile),
    }
