
# Echo

Industrial Acoustic Anomaly Detection.

Echo is a machine learning engineering project exploring
unsupervised anomaly detection in industrial audio.

## Objectives

- Explore public industrial acoustic datasets.
- Implement audio preprocessing and segmentation.
- Investigate MFCC and Log-Mel representations.
- Establish an Isolation Forest baseline.
- Develop a PyTorch convolutional autoencoder.
- Evaluate anomaly scores and temporal localisation.
- Build a reproducible inference pipeline.
- Expose predictions through FastAPI.

## Dataset

The project intends to use the public MIMII dataset.

Original recordings will remain outside Git.
Dataset provenance and processing instructions will
be documented.

## Architecture

See [docs/architecture.md](docs/architecture.md).

## Development

Python 3.11 and uv are used for environment management.

```bash
uv sync
uv run pytest
```

## Status

Architecture and repository setup in progress.

Audio processing, feature extraction, anomaly
detection, training and inference are not yet
implemented.

## License
    Apache License
Version 2.0, January 2004
