"""From model outputs to clip scores, a score timeline and anomalous segments.

Convention used everywhere in Echo: a higher score means more anomalous.

Windows overlap, so every instant is seen by several windows. Each window
contributes one score per spectrogram frame (a baseline repeats its single
window score; the autoencoder has a real per-frame reconstruction error).
Contributions are averaged on a regular time grid, giving a timeline whose
resolution is one spectrogram frame (about 33 ms by default) instead of the window
hop. Thresholding that timeline yields the anomalous segments.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import median_filter

from echo.config import ScoringConfig


@dataclass(frozen=True)
class Segment:
    start: float  # seconds
    end: float
    peak: float  # highest smoothed score inside the segment

    @property
    def duration(self) -> float:
        return self.end - self.start


@dataclass(frozen=True)
class Timeline:
    times: np.ndarray  # start time of each grid cell, seconds
    scores: np.ndarray  # smoothed score of each cell
    resolution: float  # cell length, seconds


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


def score_timeline(
    starts: np.ndarray,
    window_seconds: float,
    frame_scores: np.ndarray,
    duration: float,
    smoothing_seconds: float = 0.0,
) -> Timeline:
    """Average overlapping per-frame scores onto one regular time grid.

    ``frame_scores`` has shape (n_windows, n_frames); frame ``j`` of a window
    starting at ``s`` is placed at ``s + (j + 0.5) * window_seconds / n_frames``.
    """
    n_windows, n_frames = frame_scores.shape
    if n_windows != len(starts):
        raise ValueError("one row of frame scores is needed per window")

    resolution = window_seconds / n_frames
    n_cells = max(1, int(np.ceil(duration / resolution)))
    centers = starts[:, None] + (np.arange(n_frames) + 0.5) * resolution
    cells = np.clip((centers / resolution).astype(int), 0, n_cells - 1)

    sums = np.zeros(n_cells)
    counts = np.zeros(n_cells)
    np.add.at(sums, cells.ravel(), frame_scores.ravel())
    np.add.at(counts, cells.ravel(), 1)

    covered = counts > 0
    idx = np.arange(n_cells)
    scores = np.interp(idx, idx[covered], sums[covered] / counts[covered])

    kernel = int(round(smoothing_seconds / resolution))
    if kernel > 1:
        scores = median_filter(scores, size=kernel | 1, mode="nearest")  # odd size
    return Timeline(idx * resolution, scores, resolution)


def find_segments(
    timeline: Timeline,
    threshold: float,
    min_duration: float = 0.0,
    merge_gap: float = 0.0,
) -> list[Segment]:
    """Contiguous runs of the timeline above ``threshold``."""
    above = np.concatenate([[False], timeline.scores > threshold, [False]])
    edges = np.flatnonzero(np.diff(above.astype(int)))
    runs = list(zip(edges[::2], edges[1::2], strict=True))  # [start, end) cell indices

    merged: list[list[int]] = []
    for start, end in runs:
        if merged and (start - merged[-1][1]) * timeline.resolution <= merge_gap:
            merged[-1][1] = end
        else:
            merged.append([start, end])

    segments = []
    for start, end in merged:
        seg = Segment(
            start=float(start * timeline.resolution),
            end=float(end * timeline.resolution),
            peak=float(timeline.scores[start:end].max()),
        )
        if seg.duration >= min_duration:
            segments.append(seg)
    return segments


@dataclass(frozen=True)
class ScoredRecording:
    window_scores: np.ndarray
    clip_score: float
    timeline: Timeline


def score_recording(
    detector,
    starts: np.ndarray,
    window_seconds: float,
    log_mel_db: np.ndarray,
    duration: float,
    cfg: ScoringConfig,
) -> ScoredRecording:
    """Run a detector on one recording's windows and build its timeline."""
    window_scores = detector.window_scores(log_mel_db)
    if hasattr(detector, "frame_scores"):
        frames = detector.frame_scores(log_mel_db)
    else:
        frames = np.repeat(window_scores[:, None], log_mel_db.shape[-1], axis=1)
    timeline = score_timeline(starts, window_seconds, frames, duration, cfg.smoothing_seconds)
    return ScoredRecording(window_scores, aggregate(window_scores, cfg.aggregation), timeline)


def calibrate(val: Sequence[ScoredRecording], cfg: ScoringConfig) -> dict[str, float]:
    """Clip- and frame-level thresholds from scored validation recordings."""
    if not val:
        raise ValueError("no validation recordings; set a val_fraction > 0 when splitting")
    return {
        "clip": calibrate_threshold(np.array([r.clip_score for r in val]), cfg.clip_quantile),
        "frame": calibrate_threshold(
            np.concatenate([r.timeline.scores for r in val]), cfg.frame_quantile
        ),
    }
