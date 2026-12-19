"""Classical baselines on per-window summary vectors (scikit-learn)."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
from sklearn.base import BaseEstimator
from sklearn.ensemble import IsolationForest
from sklearn.mixture import GaussianMixture
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from echo.config import FeatureConfig
from echo.features import window_vectors


class SklearnDetector:
    """Standardise window vectors, then score them with an unsupervised estimator.

    Both estimators below implement ``score_samples`` where *higher* means
    more normal, so the anomaly score is its negation.
    """

    kind = ""
    weights_file = "model.joblib"

    def __init__(self, features: FeatureConfig, pipeline: Pipeline | None = None, seed: int = 0):
        self.features = features
        self.pipeline = pipeline or make_pipeline(StandardScaler(), self.estimator(seed))

    @staticmethod
    def estimator(seed: int) -> BaseEstimator:
        raise NotImplementedError

    def fit(self, log_mel_db: np.ndarray) -> SklearnDetector:
        self.pipeline.fit(window_vectors(log_mel_db, self.features))
        return self

    def window_scores(self, log_mel_db: np.ndarray) -> np.ndarray:
        return -self.pipeline.score_samples(window_vectors(log_mel_db, self.features))

    def save(self, out_dir: Path) -> None:
        joblib.dump(self.pipeline, out_dir / self.weights_file)

    @classmethod
    def load(cls, weights: Path, features: FeatureConfig) -> SklearnDetector:
        return cls(features, pipeline=joblib.load(weights))


class IsolationForestDetector(SklearnDetector):
    kind = "isolation_forest"

    @staticmethod
    def estimator(seed: int) -> BaseEstimator:
        return IsolationForest(n_estimators=200, random_state=seed)


class GMMDetector(SklearnDetector):
    """Negative log-likelihood under a Gaussian mixture of normal windows."""

    kind = "gmm"

    @staticmethod
    def estimator(seed: int) -> BaseEstimator:
        return GaussianMixture(
            n_components=8, covariance_type="diag", reg_covar=1e-4, random_state=seed
        )
