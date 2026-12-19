import numpy as np
import pytest

from echo.config import ScoringConfig
from echo.evaluation.metrics import detection_metrics
from echo.models.scoring import (
    ScoredRecording,
    Timeline,
    aggregate,
    calibrate,
    calibrate_threshold,
    find_segments,
    score_timeline,
)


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
    val = [
        ScoredRecording(np.array([0.0]), 1.0, Timeline(np.arange(2.0), np.array([0.0, 1.0]), 1.0)),
        ScoredRecording(np.array([0.0]), 2.0, Timeline(np.arange(2.0), np.array([2.0, 3.0]), 1.0)),
    ]
    thresholds = calibrate(val, ScoringConfig(clip_quantile=0.5, frame_quantile=0.5))
    assert thresholds == {"clip": pytest.approx(1.5), "frame": pytest.approx(1.5)}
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


def test_timeline_averages_overlapping_windows():
    # two 1 s windows with 2 frames each, overlapping by 0.5 s
    starts = np.array([0.0, 0.5])
    frames = np.array([[1.0, 1.0], [3.0, 3.0]])
    tl = score_timeline(starts, 1.0, frames, duration=1.5)
    assert tl.resolution == 0.5
    np.testing.assert_allclose(tl.scores, [1.0, 2.0, 3.0])
    np.testing.assert_allclose(tl.times, [0.0, 0.5, 1.0])


def test_timeline_median_smoothing_removes_spike():
    starts = np.arange(10.0)
    frames = np.zeros((10, 1))
    frames[4] = 100.0
    tl = score_timeline(starts, 1.0, frames, duration=10.0, smoothing_seconds=3.0)
    assert tl.scores.max() == 0.0


def test_find_segments_merges_and_filters():
    scores = np.array([0, 5, 5, 0, 5, 0, 0, 0, 5, 0], dtype=float)
    tl = Timeline(np.arange(10) * 0.1, scores, 0.1)
    segs = find_segments(tl, threshold=1.0, merge_gap=0.1)
    assert [(round(s.start, 2), round(s.end, 2)) for s in segs] == [(0.1, 0.5), (0.8, 0.9)]
    long_only = find_segments(tl, threshold=1.0, merge_gap=0.1, min_duration=0.2)
    assert len(long_only) == 1 and long_only[0].peak == 5.0


def test_find_segments_none_above_threshold():
    tl = Timeline(np.arange(3.0), np.zeros(3), 1.0)
    assert find_segments(tl, threshold=1.0) == []
