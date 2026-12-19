"""Train the convolutional autoencoder on normal windows of one machine."""

from __future__ import annotations

import copy
import logging
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from echo.artifacts import write_artifact
from echo.config import Config
from echo.datasets.mimii import Recording
from echo.models.autoencoder import AutoencoderDetector, pick_device
from echo.training.common import calibrate_detector, load_split

log = logging.getLogger(__name__)


def seed_everything(seed: int) -> torch.Generator:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    return torch.Generator().manual_seed(seed)


def run_epoch(model, loader, device, optimizer=None) -> float:
    """One pass over ``loader``; trains when an optimizer is given. Returns mean loss."""
    model.train(optimizer is not None)
    total, count = 0.0, 0
    with torch.set_grad_enabled(optimizer is not None):
        for (batch,) in loader:
            x = model.normalize(batch.to(device).unsqueeze(1))
            loss = torch.mean((model(x) - x) ** 2)
            if optimizer is not None:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total += loss.item() * len(batch)
            count += len(batch)
    return total / count


def train_autoencoder(
    recordings: list[Recording],
    root: Path,
    cfg: Config,
    out_dir: Path,
    n_jobs: int = 1,
    device: str | None = None,
) -> Path:
    generator = seed_everything(cfg.seed)
    ae = cfg.autoencoder

    train = load_split(recordings, root, "train", cfg, n_jobs)
    val = load_split(recordings, root, "val", cfg, n_jobs)
    if not train or not val:
        raise ValueError("the autoencoder needs both train and val recordings")
    train_x = torch.from_numpy(np.concatenate([spec for _, spec in train]))
    val_x = torch.from_numpy(np.concatenate([spec for _, spec in val]))

    detector = AutoencoderDetector.build(cfg.features, ae)
    model = detector.model
    # per-mel-band statistics from training data only
    model.mean.copy_(train_x.mean(dim=(0, 2)).unsqueeze(-1))
    model.std.copy_(train_x.std(dim=(0, 2)).unsqueeze(-1).clamp_min(1e-3))

    dev = torch.device(device) if device else pick_device()
    model.to(dev)
    log.info("training on %d windows (%d val) on %s", len(train_x), len(val_x), dev)

    train_loader = DataLoader(
        TensorDataset(train_x), batch_size=ae.batch_size, shuffle=True, generator=generator
    )
    val_loader = DataLoader(TensorDataset(val_x), batch_size=ae.batch_size)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=ae.learning_rate, weight_decay=ae.weight_decay
    )

    history = []
    best_loss, best_epoch, best_state = float("inf"), 0, None
    for epoch in range(1, ae.epochs + 1):
        train_loss = run_epoch(model, train_loader, dev, optimizer)
        val_loss = run_epoch(model, val_loader, dev)
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss})
        log.info("epoch %3d  train %.4f  val %.4f", epoch, train_loss, val_loss)

        if val_loss < best_loss:
            best_loss, best_epoch = val_loss, epoch
            best_state = copy.deepcopy(model.state_dict())
        elif epoch - best_epoch >= ae.patience:
            log.info("no improvement for %d epochs, stopping", ae.patience)
            break

    model.load_state_dict(best_state)
    detector = AutoencoderDetector(cfg.features, model.cpu())
    thresholds = calibrate_detector(detector, val, cfg)

    out_dir.mkdir(parents=True, exist_ok=True)
    detector.save(out_dir)
    return write_artifact(
        out_dir,
        cfg,
        detector.weights_file,
        {
            "kind": detector.kind,
            "groups": sorted({r.group for r in recordings}),
            "thresholds": thresholds,
            "train": {"recordings": len(train), "windows": len(train_x)},
            "val": {"recordings": len(val), "windows": len(val_x)},
            "best_epoch": best_epoch,
            "history": history,
        },
    )
