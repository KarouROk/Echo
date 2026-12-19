"""Clip-level detection metrics."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score


def detection_metrics(
    labels: np.ndarray, scores: np.ndarray, threshold: float, max_fpr: float = 0.1
) -> dict[str, float]:
    """AUC, partial AUC and the operating point at ``threshold``.

    ``labels`` are 1 for anomalous clips. The partial AUC uses scikit-learn's
    standardised pAUC over [0, max_fpr], the same metric as the DCASE
    machine-condition-monitoring challenge.
    """
    labels = np.asarray(labels, dtype=int)
    scores = np.asarray(scores, dtype=float)
    if len(np.unique(labels)) != 2:
        raise ValueError("need both normal and anomalous clips to compute AUC")

    predicted = scores > threshold
    tp = int(np.sum(predicted & (labels == 1)))
    fp = int(np.sum(predicted & (labels == 0)))
    fn = int(np.sum(~predicted & (labels == 1)))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0

    return {
        "auc": float(roc_auc_score(labels, scores)),
        "pauc": float(roc_auc_score(labels, scores, max_fpr=max_fpr)),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "threshold": float(threshold),
        "n_normal": int(np.sum(labels == 0)),
        "n_anomalous": int(np.sum(labels == 1)),
    }
