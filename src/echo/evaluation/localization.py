"""How well predicted anomalies line up in time with reference events.

MIMII only labels whole clips, so time-level references come from the
synthetic fault injection in ``echo.datasets.synthetic``. All metrics work on
the timeline grid produced by ``echo.models.scoring.score_timeline``.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from sklearn.metrics import roc_auc_score

from echo.models.scoring import Segment, Timeline

Interval = tuple[float, float]


def interval_mask(
    times: np.ndarray, resolution: float, intervals: Sequence[Interval]
) -> np.ndarray:
    """True for every grid cell whose centre falls inside one of the intervals."""
    centers = times + resolution / 2
    mask = np.zeros(len(times), dtype=bool)
    for start, end in intervals:
        mask |= (centers >= start) & (centers < end)
    return mask


def iou(a: np.ndarray, b: np.ndarray) -> float:
    union = np.sum(a | b)
    return float(np.sum(a & b) / union) if union else 1.0


def overlaps(a: Interval, b: Interval) -> bool:
    return a[0] < b[1] and b[0] < a[1]


def localization_metrics(
    timelines: Sequence[Timeline],
    predictions: Sequence[Sequence[Segment]],
    references: Sequence[Sequence[Interval]],
) -> dict[str, float]:
    """Frame- and event-level metrics pooled over recordings.

    - ``frame_auc``: ROC AUC of timeline scores against the reference mask,
      threshold-free, so it measures the *ranking* of moments in time.
    - ``mean_iou``: overlap between predicted and reference anomalous time,
      averaged over recordings that contain at least one reference event.
    - ``event_recall``: share of reference events touched by a prediction.
    - ``segment_precision``: share of predicted segments touching an event.
    """
    labels, scores, ious = [], [], []
    hit_events = n_events = good_segments = n_segments = 0

    for timeline, predicted, reference in zip(timelines, predictions, references, strict=True):
        truth = interval_mask(timeline.times, timeline.resolution, reference)
        labels.append(truth)
        scores.append(timeline.scores)

        pred_intervals = [(s.start, s.end) for s in predicted]
        if reference:
            pred_mask = interval_mask(timeline.times, timeline.resolution, pred_intervals)
            ious.append(iou(pred_mask, truth))

        n_events += len(reference)
        hit_events += sum(any(overlaps(e, p) for p in pred_intervals) for e in reference)
        n_segments += len(pred_intervals)
        good_segments += sum(any(overlaps(p, e) for e in reference) for p in pred_intervals)

    all_labels = np.concatenate(labels)
    all_scores = np.concatenate(scores)
    has_both = 0 < all_labels.sum() < len(all_labels)

    return {
        "frame_auc": float(roc_auc_score(all_labels, all_scores)) if has_both else float("nan"),
        "mean_iou": float(np.mean(ious)) if ious else float("nan"),
        "event_recall": hit_events / n_events if n_events else float("nan"),
        "segment_precision": good_segments / n_segments if n_segments else float("nan"),
        "n_events": n_events,
        "n_segments": n_segments,
    }
