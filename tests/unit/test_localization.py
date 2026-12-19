import math

import numpy as np
import pytest

from echo.evaluation.localization import interval_mask, iou, localization_metrics
from echo.models.scoring import Segment, Timeline


def make_timeline(scores):
    scores = np.asarray(scores, dtype=float)
    return Timeline(np.arange(len(scores)) * 0.5, scores, 0.5)


def test_interval_mask_uses_cell_centres():
    times = np.arange(4) * 0.5  # cells centred at .25 .75 1.25 1.75
    assert interval_mask(times, 0.5, [(0.5, 1.3)]).tolist() == [False, True, True, False]


def test_iou():
    a = np.array([1, 1, 0, 0], dtype=bool)
    b = np.array([0, 1, 1, 0], dtype=bool)
    assert iou(a, b) == pytest.approx(1 / 3)
    assert iou(np.zeros(3, bool), np.zeros(3, bool)) == 1.0


def test_perfect_localization():
    timelines = [make_timeline([0, 0, 5, 5, 0]), make_timeline([0, 0, 0, 0, 0])]
    predictions = [[Segment(1.0, 2.0, 5.0)], []]
    references = [[(1.0, 2.0)], []]
    m = localization_metrics(timelines, predictions, references)
    assert m["frame_auc"] == 1.0
    assert m["mean_iou"] == 1.0
    assert m["event_recall"] == 1.0
    assert m["segment_precision"] == 1.0


def test_false_alarm_lowers_precision():
    timelines = [make_timeline([0, 0, 5, 5, 0]), make_timeline([0, 0, 0, 0, 0])]
    predictions = [[Segment(1.0, 2.0, 5.0)], [Segment(0.0, 0.5, 1.0)]]
    references = [[(1.0, 2.0)], []]
    m = localization_metrics(timelines, predictions, references)
    assert m["segment_precision"] == 0.5
    assert m["event_recall"] == 1.0


def test_no_events_gives_nan():
    m = localization_metrics([make_timeline([0, 1])], [[]], [[]])
    assert math.isnan(m["frame_auc"]) and math.isnan(m["event_recall"])
