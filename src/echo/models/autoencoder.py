"""Convolutional autoencoder on log-Mel windows.

Trained on normal windows only, the network learns to reconstruct normal
machine sound. Anomalous sound reconstructs badly, so the squared error is
the anomaly score. Because the error is a full (mel x time) map, it can be
read out per frame (finer localisation than one score per window) and per
mel band (which frequencies look wrong).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from echo.config import AutoencoderConfig, FeatureConfig


def _down(c_in: int, c_out: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, kernel_size=3, stride=2, padding=1),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
    )


def _up(c_in: int, c_out: int) -> nn.Sequential:
    return nn.Sequential(
        nn.ConvTranspose2d(c_in, c_out, kernel_size=4, stride=2, padding=1),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
    )


class ConvAutoencoder(nn.Module):
    """Three stride-2 conv blocks down to a 1x1-conv bottleneck, mirrored back up.

    Input and output have shape (batch, 1, n_mels, n_frames). Inputs are
    standardised per mel band with statistics of the training windows, which
    are stored as buffers so they are saved and restored with the weights.
    """

    def __init__(self, n_mels: int, base: int = 32, latent: int = 16):
        super().__init__()
        self.encoder = nn.Sequential(
            _down(1, base),
            _down(base, 2 * base),
            _down(2 * base, 4 * base),
            nn.Conv2d(4 * base, latent, kernel_size=1),
        )
        self.decoder = nn.Sequential(
            nn.Conv2d(latent, 4 * base, kernel_size=1),
            nn.ReLU(inplace=True),
            _up(4 * base, 2 * base),
            _up(2 * base, base),
            nn.ConvTranspose2d(base, 1, kernel_size=4, stride=2, padding=1),
        )
        self.register_buffer("mean", torch.zeros(n_mels, 1))
        self.register_buffer("std", torch.ones(n_mels, 1))

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.mean) / self.std

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Reconstruct an already-normalised batch, padding to a multiple of 8."""
        h, w = x.shape[-2:]
        pad_h, pad_w = -h % 8, -w % 8
        padded = F.pad(x, (0, pad_w, 0, pad_h), mode="replicate")
        return self.decoder(self.encoder(padded))[..., :h, :w]


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class AutoencoderDetector:
    kind = "autoencoder"
    weights_file = "model.pt"

    def __init__(self, features: FeatureConfig, model: ConvAutoencoder, device: str = "cpu"):
        self.features = features
        self.device = torch.device(device)
        self.model = model.to(self.device).eval()

    @classmethod
    def build(cls, features: FeatureConfig, cfg: AutoencoderConfig) -> AutoencoderDetector:
        model = ConvAutoencoder(features.n_mels, cfg.base_channels, cfg.latent_channels)
        return cls(features, model)

    @torch.no_grad()
    def error_map(self, log_mel_db: np.ndarray, batch_size: int = 256) -> np.ndarray:
        """Squared reconstruction error, same shape as the input (n, mels, frames)."""
        self.model.eval()
        out = []
        for i in range(0, len(log_mel_db), batch_size):
            x = torch.from_numpy(log_mel_db[i : i + batch_size]).to(self.device).unsqueeze(1)
            x = self.model.normalize(x)
            out.append(((self.model(x) - x) ** 2).squeeze(1).cpu().numpy())
        return np.concatenate(out)

    def window_scores(self, log_mel_db: np.ndarray) -> np.ndarray:
        return self.error_map(log_mel_db).mean(axis=(1, 2))

    def frame_scores(self, log_mel_db: np.ndarray) -> np.ndarray:
        """(n_windows, n_frames): error per spectrogram frame, for localisation."""
        return self.error_map(log_mel_db).mean(axis=1)

    def band_scores(self, log_mel_db: np.ndarray) -> np.ndarray:
        """(n_windows, n_mels): error per mel band, i.e. *which* frequencies are off."""
        return self.error_map(log_mel_db).mean(axis=2)

    def save(self, out_dir: Path) -> None:
        torch.save(
            {"n_mels": self.features.n_mels, "state_dict": self.model.state_dict()},
            out_dir / self.weights_file,
        )

    @classmethod
    def load(
        cls, weights: Path, features: FeatureConfig, cfg: AutoencoderConfig
    ) -> AutoencoderDetector:
        # weights_only=True: tensors and plain containers only, no arbitrary pickles
        checkpoint = torch.load(weights, map_location="cpu", weights_only=True)
        model = ConvAutoencoder(checkpoint["n_mels"], cfg.base_channels, cfg.latent_channels)
        model.load_state_dict(checkpoint["state_dict"])
        return cls(features, model)
