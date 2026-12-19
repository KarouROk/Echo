import numpy as np
import pytest

from echo.config import ScoringConfig
from echo.evaluation.metrics import detection_metrics
from echo.models.scoring import aggregate, calibrate, calibrate_threshold


def test_aggregate():
    scores = np.array([1.0, 2.0, 6.0])
    assert aggregate(scores, "mean") == 3.0
    assert aggregate(scores, "max") == 6.0
    with pytest.raises(ValueError):
        aggregate(scores, "median")
    with pytest.raises(ValueError):
        aggregate(np.array([]))


def test_calibrate_threshold_quantile():
    assert calibrate_threshold(np.arange(101.0), 0.9) == pytest.approx(90.0)
    with pytest.raises(ValueError):
        calibrate_threshold(np.arange(10.0), 1.0)


def test_calibrate_returns_both_thresholds():
    val = [np.array([0.0, 1.0]), np.array([2.0, 3.0])]
    thresholds = calibrate(val, ScoringConfig(clip_quantile=0.5, window_quantile=0.5))
    assert thresholds == {"clip": pytest.approx(1.5), "window": pytest.approx(1.5)}
    with pytest.raises(ValueError, match="val_fraction"):
        calibrate([], ScoringConfig())


def test_detection_metrics_perfect_separation():
    labels = np.array([0, 0, 0, 1, 1])
    scores = np.array([0.1, 0.2, 0.3, 0.8, 0.9])
    m = detection_metrics(labels, scores, threshold=0.5)
    assert m["auc"] == 1.0 and m["pauc"] == 1.0
    assert m["precision"] == m["recall"] == m["f1"] == 1.0


def test_detection_metrics_needs_both_classes():
    with pytest.raises(ValueError):
        detection_metrics(np.zeros(3), np.zeros(3), 0.0)
