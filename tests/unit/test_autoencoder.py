import numpy as np
import pytest
import torch

from echo.config import AutoencoderConfig, FeatureConfig
from echo.models.autoencoder import AutoencoderDetector, ConvAutoencoder


@pytest.mark.parametrize("shape", [(64, 32), (40, 30), (13, 7)])
def test_reconstruction_has_input_shape(shape):
    model = ConvAutoencoder(n_mels=shape[0], base=8, latent=4).eval()
    x = torch.randn(3, 1, *shape)
    assert model(x).shape == x.shape


def test_detector_score_shapes():
    features = FeatureConfig(n_mels=32)
    det = AutoencoderDetector.build(features, AutoencoderConfig(base_channels=8, latent_channels=4))
    spec = np.random.default_rng(0).normal(size=(5, 32, 16)).astype(np.float32)
    assert det.window_scores(spec).shape == (5,)
    assert det.frame_scores(spec).shape == (5, 16)
    assert det.band_scores(spec).shape == (5, 32)
    assert np.all(det.window_scores(spec) >= 0)


def test_save_load_round_trip(tmp_path):
    features = FeatureConfig(n_mels=16)
    cfg = AutoencoderConfig(base_channels=8, latent_channels=4)
    det = AutoencoderDetector.build(features, cfg)
    det.model.mean.fill_(3.0)
    det.save(tmp_path)

    loaded = AutoencoderDetector.load(tmp_path / det.weights_file, features, cfg)
    spec = np.random.default_rng(1).normal(size=(2, 16, 8)).astype(np.float32)
    np.testing.assert_allclose(loaded.window_scores(spec), det.window_scores(spec), rtol=1e-5)
    assert float(loaded.model.mean[0]) == 3.0
