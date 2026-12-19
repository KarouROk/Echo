"""Benchmark every model on the synthetic fault dataset.

    uv run python scripts/benchmark_synthetic.py --out artifacts/benchmark

Generates the dataset, trains one model per machine and per model type,
evaluates on the held-out test split, and writes ``results.json`` and a
Markdown table (``results.md``) averaged over machines.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np

from echo.config import Config
from echo.datasets import mimii
from echo.datasets.synthetic import make_dataset, read_events
from echo.evaluation.run import evaluate
from echo.training.autoencoder import train_autoencoder
from echo.training.baseline import train_baseline

MODELS = ("isolation_forest", "gmm", "autoencoder")
COLUMNS = [
    ("clip", "auc", "AUC"),
    ("clip", "pauc", "pAUC"),
    ("localization", "frame_auc", "Frame AUC"),
    ("localization", "mean_iou", "IoU"),
    ("localization", "event_recall", "Event recall"),
    ("localization", "segment_precision", "Segment precision"),
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="artifacts/benchmark")
    parser.add_argument("--machines", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s: %(message)s")

    out = Path(args.out)
    data = out / "data"
    if not (data / "events.csv").exists():
        make_dataset(data, n_machines=args.machines, n_normal=120, n_abnormal=40, seed=args.seed)
    events = read_events(data / "events.csv")
    recordings = mimii.split(mimii.discover(data), val_fraction=0.15, seed=args.seed)
    cfg = Config(seed=args.seed)

    results: dict[str, list[dict]] = {m: [] for m in MODELS}
    for group in sorted({r.group for r in recordings}):
        recs = mimii.select(recordings, group=group)
        for model in MODELS:
            model_dir = out / "models" / group.replace("/", "_") / model
            if model == "autoencoder":
                train_autoencoder(recs, data, cfg, model_dir, n_jobs=args.jobs)
            else:
                train_baseline(recs, data, cfg, model_dir, model, n_jobs=args.jobs)
            results[model].append(evaluate(model_dir, recs, data, events, n_jobs=args.jobs))

    (out / "results.json").write_text(json.dumps(results, indent=2))
    lines = [
        "| Model | " + " | ".join(c[2] for c in COLUMNS) + " |",
        "|---" * (len(COLUMNS) + 1) + "|",
    ]
    for model, reports in results.items():
        cells = [f"{np.mean([r[s][k] for r in reports]):.3f}" for s, k, _ in COLUMNS]
        lines.append(f"| {model} | " + " | ".join(cells) + " |")
    (out / "results.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
