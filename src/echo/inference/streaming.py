"""Real-time scoring of a live audio stream.

Audio arrives in arbitrary chunks (e.g. 4096 samples from a microphone).
Samples are buffered; every time a full window is available it is scored,
and the buffer advances by one hop. A small hysteresis turns noisy
per-window decisions into a stable alarm.

Two ways to get a scorer:

- a model trained offline (``model_scorer``), or
- ``LiveProfile``: learn what *this* machine sounds like from the first
  few seconds of the stream, then monitor. No dataset needed.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass, field

import numpy as np

from echo.audio import Waveform
from echo.config import Config
from echo.features import log_mel, mel_band_centres, summarize, top_bands
from echo.models import TrainedModel
from echo.pipeline import featurize

# log-Mel windows -> (window scores, per-band deviation or None)
Scorer = Callable[[np.ndarray], tuple[np.ndarray, np.ndarray | None]]


@dataclass
class StreamUpdate:
    time: float  # end of the scored window, seconds since the stream started
    score: float
    threshold: float
    alarm: bool
    bands_hz: list[float] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {"type": "score", **asdict(self)}


class Alarm:
    """On after ``trigger`` consecutive windows above threshold, off after ``release`` below."""

    def __init__(self, trigger: int = 2, release: int = 4):
        self.trigger, self.release = trigger, release
        self.active = False
        self._run = 0  # length of the current run that could flip the state

    def update(self, above: bool) -> bool:
        flips = above != self.active
        self._run = self._run + 1 if flips else 0
        if flips and self._run >= (self.trigger if above else self.release):
            self.active, self._run = above, 0
        return self.active


class StreamingDetector:
    def __init__(self, cfg: Config, scorer: Scorer, threshold: float, alarm: Alarm | None = None):
        self.cfg = cfg
        self.scorer = scorer
        self.threshold = threshold
        self.alarm = alarm or Alarm()
        self.sample_rate = cfg.audio.sample_rate
        self.window = round(cfg.window.seconds * self.sample_rate)
        self.hop = round(cfg.window.hop_seconds * self.sample_rate)
        self._centres = mel_band_centres(cfg.features, self.sample_rate)
        self._buffer = np.zeros(0, dtype=np.float32)
        self._dropped = 0  # samples already removed from the front of the buffer

    def feed(self, samples: np.ndarray) -> list[StreamUpdate]:
        self._buffer = np.concatenate([self._buffer, samples.astype(np.float32)])
        frames, ends = [], []
        while len(self._buffer) >= self.window:
            frames.append(self._buffer[: self.window])
            ends.append((self._dropped + self.window) / self.sample_rate)
            self._buffer = self._buffer[self.hop :]
            self._dropped += self.hop
        if not frames:
            return []

        spec = log_mel(np.stack(frames), self.sample_rate, self.cfg.features)
        scores, bands = self.scorer(spec)
        updates = []
        for i, (end, score) in enumerate(zip(ends, scores, strict=True)):
            alarm = self.alarm.update(bool(score > self.threshold))
            hz = top_bands(bands[i], self._centres) if bands is not None and alarm else []
            updates.append(StreamUpdate(end, float(score), self.threshold, alarm, hz))
        return updates


def model_scorer(model: TrainedModel) -> Scorer:
    detector = model.detector

    def score(spec: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
        bands = detector.band_scores(spec) if hasattr(detector, "band_scores") else None
        return detector.window_scores(spec), bands

    return score


class LiveProfile:
    """A per-feature Gaussian of normal sound, learnt from a few seconds of audio.

    Each window is summarised by the mean and spread of every mel band. The
    score is the average squared z-score, i.e. how far the window is from what
    was heard while learning. It needs far less data than the trained models
    and is easy to read: the per-band z-scores say which frequencies changed.

    Windows are level-normalised first (their overall dB level is subtracted),
    so moving the microphone or a gain change doesn't look like a fault; only
    a change in the *shape* of the spectrum does.
    """

    def __init__(self, holdout: float = 0.3, min_std: float = 1.0, margin: float = 1.5):
        self.holdout = holdout
        self.min_std = min_std  # dB; stops perfectly steady bands from exploding
        self.margin = margin
        self.mean: np.ndarray | None = None
        self.std: np.ndarray | None = None
        self.threshold = float("nan")

    @staticmethod
    def _vectors(spec: np.ndarray) -> np.ndarray:
        return summarize(spec - spec.mean(axis=(1, 2), keepdims=True))

    def fit(self, spec: np.ndarray) -> LiveProfile:
        """Fit on the first part of the recording, set the threshold on the rest.

        The threshold is ``margin`` times the highest score on the held-out
        (later) normal windows, so it reflects how much normal sound drifts
        over time, not only how well the fitted windows match themselves.
        """
        vectors = self._vectors(spec)
        n_fit = int(len(vectors) * (1 - self.holdout))
        if n_fit < 8 or len(vectors) - n_fit < 4:
            raise ValueError("not enough audio to learn from; record for longer")

        self.mean = vectors[:n_fit].mean(axis=0)
        self.std = np.maximum(vectors[:n_fit].std(axis=0), self.min_std)
        held_out, _ = self(spec[n_fit:])
        self.threshold = float(self.margin * held_out.max())
        return self

    def __call__(self, spec: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        z = (self._vectors(spec) - self.mean) / self.std
        n_mels = spec.shape[1]
        return np.mean(z**2, axis=1), np.abs(z[:, :n_mels])  # band levels only


class LiveSession:
    """Learn for ``learn_seconds``, then monitor. Produces JSON-ready messages."""

    def __init__(self, cfg: Config, learn_seconds: float = 20.0):
        if not 5 <= learn_seconds <= 300:
            raise ValueError("learn_seconds must be between 5 and 300")
        self.cfg = cfg
        self.learn_samples = int(learn_seconds * cfg.audio.sample_rate)
        self._recorded: list[np.ndarray] = []
        self._n_recorded = 0
        self.detector: StreamingDetector | None = None

    @property
    def learning(self) -> bool:
        return self.detector is None

    def feed(self, samples: np.ndarray) -> list[dict]:
        if not self.learning:
            return [u.to_dict() for u in self.detector.feed(samples)]

        self._recorded.append(samples.astype(np.float32))
        self._n_recorded += len(samples)
        if self._n_recorded < self.learn_samples:
            return [{"type": "learning", "progress": self._n_recorded / self.learn_samples}]

        audio = np.concatenate(self._recorded)
        self._recorded = []
        _, spec = featurize(Waveform(audio, self.cfg.audio.sample_rate), self.cfg)
        profile = LiveProfile().fit(spec)
        self.detector = StreamingDetector(self.cfg, profile, profile.threshold)
        return [{"type": "ready", "threshold": profile.threshold}]
