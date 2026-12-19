"""Saving and loading trained models together with their config.

A model directory contains::

    config.json     the full Config used for training (replayed at inference)
    metadata.json   model kind, thresholds, training summary, weights checksum
    model.joblib | model.pt

The checksum is verified before the weights are deserialised. That catches a
swapped or corrupted file, but it is not a signature: only load model
directories you created or trust, because joblib files are pickles.
"""

from __future__ import annotations

import hashlib
import json
import platform
from datetime import UTC, datetime
from importlib import metadata as importlib_metadata
from pathlib import Path
from typing import Any

from echo.config import Config

CONFIG_FILE = "config.json"
METADATA_FILE = "metadata.json"


def sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def environment() -> dict[str, str]:
    versions = {"python": platform.python_version()}
    for package in ("echo", "numpy", "librosa", "scikit-learn", "torch"):
        try:
            versions[package] = importlib_metadata.version(package)
        except importlib_metadata.PackageNotFoundError:
            pass
    return versions


def write_artifact(
    out_dir: str | Path, cfg: Config, weights_file: str, metadata: dict[str, Any]
) -> Path:
    """Write config and metadata next to an already-saved weights file."""
    out_dir = Path(out_dir)
    full = {
        **metadata,
        "weights_file": weights_file,
        "weights_sha256": sha256(out_dir / weights_file),
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "environment": environment(),
    }
    (out_dir / CONFIG_FILE).write_text(json.dumps(cfg.to_dict(), indent=2))
    (out_dir / METADATA_FILE).write_text(json.dumps(full, indent=2))
    return out_dir


def read_artifact(model_dir: str | Path) -> tuple[Config, dict[str, Any], Path]:
    """Return (config, metadata, verified weights path)."""
    model_dir = Path(model_dir)
    cfg = Config.from_dict(json.loads((model_dir / CONFIG_FILE).read_text()))
    meta = json.loads((model_dir / METADATA_FILE).read_text())

    weights = (model_dir / meta["weights_file"]).resolve()
    if weights.parent != model_dir.resolve():
        raise ValueError("weights file must live inside the model directory")
    if sha256(weights) != meta["weights_sha256"]:
        raise ValueError(f"checksum mismatch for {weights.name}; refusing to load it")
    return cfg, meta, weights
