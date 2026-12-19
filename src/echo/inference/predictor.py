"""Score one recording end to end with a trained model."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import librosa
import numpy as np

from echo.audio import AudioSource, Waveform
from echo.models import TrainedModel, load_model
from echo.models.scoring import Segment, find_segments, score_recording
from echo.pipeline import featurize, load


@dataclass
class Prediction:
    clip_score: float
    threshold: float
    is_anomalous: bool
    duration: float
    segments: list[Segment]
    windows: list[dict[str, float]]
    # for each segment, the mel-band centre frequencies that deviate the most
    # (autoencoder only; empty for the baselines)
    segment_bands_hz: list[list[float]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["segments"] = [
            {**asdict(s), "top_bands_hz": bands}
            for s, bands in zip(
                self.segments, self.segment_bands_hz or [[]] * len(self.segments), strict=True
            )
        ]
        del out["segment_bands_hz"]
        return out


class Predictor:
    def __init__(self, model: TrainedModel):
        self.model = model
        self.cfg = model.cfg

    @classmethod
    def from_dir(cls, model_dir: str | Path) -> Predictor:
        return cls(load_model(model_dir))

    def predict(self, source: AudioSource) -> Prediction:
        return self.predict_waveform(load(source, self.cfg))

    def predict_waveform(self, wave: Waveform) -> Prediction:
        windows, spec = featurize(wave, self.cfg)
        scored = score_recording(
            self.model.detector,
            windows.starts,
            windows.window_seconds,
            spec,
            windows.duration,
            self.cfg.scoring,
        )
        sc = self.cfg.scoring
        segments = find_segments(
            scored.timeline,
            self.model.thresholds["frame"],
            sc.min_segment_seconds,
            sc.merge_gap_seconds,
        )
        return Prediction(
            clip_score=scored.clip_score,
            threshold=self.model.thresholds["clip"],
            is_anomalous=scored.clip_score > self.model.thresholds["clip"],
            duration=windows.duration,
            segments=segments,
            windows=[
                {"start": float(s), "end": float(e), "score": float(v)}
                for s, e, v in zip(windows.starts, windows.ends, scored.window_scores, strict=True)
            ],
            segment_bands_hz=self._explain(segments, windows.starts, windows.ends, spec),
        )

    def _explain(self, segments, starts, ends, spec, top_k: int = 3) -> list[list[float]]:
        """Top deviating frequency bands of the windows overlapping each segment."""
        detector = self.model.detector
        if not segments or not hasattr(detector, "band_scores"):
            return []
        f = self.cfg.features
        centres = librosa.mel_frequencies(
            n_mels=f.n_mels + 2, fmin=f.fmin, fmax=min(f.fmax, self.cfg.audio.sample_rate / 2)
        )[1:-1]
        bands = detector.band_scores(spec)
        out = []
        for seg in segments:
            overlapping = (starts < seg.end) & (ends > seg.start)
            profile = bands[overlapping].mean(axis=0)
            out.append([round(float(centres[i]), 1) for i in np.argsort(profile)[::-1][:top_k]])
        return out
