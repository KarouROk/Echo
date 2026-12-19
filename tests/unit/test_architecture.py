"""Smoke tests that keep the planned package boundaries importable."""

from importlib import import_module

import pytest

MODULES = (
    "echo.datasets.mimii",
    "echo.audio.io",
    "echo.audio.segmentation",
    "echo.features.mfcc",
    "echo.features.log_mel",
    "echo.models.baselines",
    "echo.cli",
    "echo.config",
    "echo.pipeline",
    "echo.artifacts",
    "echo.datasets.synthetic",
    "echo.training.common",
    "echo.evaluation.run",
    "echo.models.autoencoder",
    "echo.models.scoring",
    "echo.training.baseline",
    "echo.training.autoencoder",
    "echo.evaluation.metrics",
    "echo.evaluation.localization",
    "echo.inference.predictor",
    "echo.inference.api",
    "echo.inference.streaming",
)


@pytest.mark.parametrize("module_name", MODULES)
def test_architecture_module_is_importable(module_name: str) -> None:
    module = import_module(module_name)
    assert module.__doc__
