"""Discover MIMII recordings and build reproducible train/val/test splits.

Expected layout after unzipping MIMII (one archive per SNR and machine type)::

    <root>/6_dB_fan/fan/id_00/normal/00000000.wav
    <root>/6_dB_fan/fan/id_00/abnormal/00000000.wav

Only the last four path components are required
(``<machine_type>/<machine_id>/<label>/<file>.wav``); the SNR is read from
any parent folder named like ``6_dB_fan`` or ``-6_dB_valve`` if present.
"""

from __future__ import annotations

import csv
import re
from collections import defaultdict
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path

import numpy as np

LABELS = ("normal", "abnormal")
SPLITS = ("train", "val", "test")
_SNR_PATTERN = re.compile(r"^(-?\d+)_dB")


@dataclass(frozen=True)
class Recording:
    path: str  # relative to the dataset root, POSIX separators
    machine_type: str
    machine_id: str
    label: str
    snr: str = ""
    split: str = ""

    @property
    def is_anomalous(self) -> bool:
        return self.label == "abnormal"

    @property
    def group(self) -> str:
        """Each machine is modelled separately, as in the DCASE protocol."""
        return f"{self.machine_type}/{self.machine_id}"


def discover(root: str | Path) -> list[Recording]:
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"dataset root not found: {root}")

    recordings = []
    for wav in sorted(root.rglob("*.wav")):
        rel = wav.relative_to(root)
        if len(rel.parts) < 4:
            continue
        machine_type, machine_id, label = rel.parts[-4:-1]
        if label not in LABELS or not machine_id.startswith("id_"):
            continue
        snr = next(
            (m.group(1) for part in rel.parts[:-4] if (m := _SNR_PATTERN.match(part))),
            "",
        )
        recordings.append(Recording(rel.as_posix(), machine_type, machine_id, label, snr))
    return recordings


def split(recordings: list[Recording], val_fraction: float = 0.1, seed: int = 0) -> list[Recording]:
    """Assign every recording to train, val or test.

    Per machine: all abnormal clips go to test together with the same number of
    normal clips (but never more than half the normals). The remaining normal
    clips are split into train and val. Models therefore never see an
    anomaly during training, and the threshold is calibrated on val, not test.
    """
    if not 0 <= val_fraction < 1:
        raise ValueError("val_fraction must be in [0, 1)")

    rng = np.random.default_rng(seed)
    by_group: dict[str, list[Recording]] = defaultdict(list)
    for rec in recordings:
        by_group[rec.group].append(rec)

    out = []
    for group in sorted(by_group):
        items = sorted(by_group[group], key=lambda r: r.path)
        normal = [r for r in items if not r.is_anomalous]
        abnormal = [r for r in items if r.is_anomalous]

        order = rng.permutation(len(normal))
        normal = [normal[i] for i in order]
        n_test = min(len(abnormal), len(normal) // 2)
        n_val = int(round((len(normal) - n_test) * val_fraction))

        out += [replace(r, split="test") for r in abnormal + normal[:n_test]]
        out += [replace(r, split="val") for r in normal[n_test : n_test + n_val]]
        out += [replace(r, split="train") for r in normal[n_test + n_val :]]
    return sorted(out, key=lambda r: r.path)


def write_manifest(recordings: list[Recording], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[fl.name for fl in fields(Recording)])
        writer.writeheader()
        writer.writerows(asdict(r) for r in recordings)


def read_manifest(path: str | Path) -> list[Recording]:
    with Path(path).open(newline="") as f:
        return [Recording(**row) for row in csv.DictReader(f)]


def resolve(root: str | Path, recording: Recording) -> Path:
    """Absolute path of a recording, refusing paths that escape ``root``."""
    root = Path(root).resolve()
    full = (root / recording.path).resolve()
    if not full.is_relative_to(root):
        raise ValueError(f"manifest path escapes the dataset root: {recording.path}")
    return full


def select(
    recordings: list[Recording], split: str | None = None, group: str | None = None
) -> list[Recording]:
    return [
        r
        for r in recordings
        if (split is None or r.split == split) and (group is None or r.group == group)
    ]
