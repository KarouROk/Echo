# Echo architecture

This document defines the intended responsibilities of the initial package layout. The modules are architectural placeholders at this stage; they do not yet perform audio or ML operations.

## End-to-end flow

```text
MIMII files and metadata
        │
        ▼
Dataset inventory and split definitions
        │
        ▼
Audio loading and validation
        │
        ▼
Window segmentation
        │
        ▼
Feature representation (MFCC / Log-Mel)
        │
        ├───────────────┐
        ▼               ▼
Isolation Forest   Convolutional autoencoder
        │               │
        └───────┬───────┘
                ▼
         Window anomaly scores
                │
                ▼
       Evaluation and localisation
                │
                ▼
        Prediction interface / API
```

## Package responsibilities

### `datasets/`

Dataset-specific discovery and metadata rules. `mimii.py` will translate the chosen MIMII directory layout into a consistent inventory of recordings and labels. It should not implement signal processing or model training.

### `audio/`

Operations on waveform data before feature representation:

- `io.py`: read recordings, validate file metadata and make sample-rate behaviour explicit.
- `segmentation.py`: split a waveform into time windows, with defined window length and hop length.

This package is not responsible for MFCC or Log-Mel transforms.

### `features/`

Convert audio windows into numerical representations usable by models:

- `mfcc.py`: MFCC extraction and its parameters.
- `log_mel.py`: Log-Mel spectrogram extraction and its parameters.

The same configuration and transformation logic must be used consistently during training and inference.

### `models/`

Model definitions and model-specific scoring:

- `isolation_forest.py`: scikit-learn baseline wrapper and its expected input shape.
- `autoencoder.py`: PyTorch convolutional autoencoder architecture.
- `scoring.py`: convert model outputs into a documented anomaly score convention.

A model definition should not decide which files belong to train, validation or test sets.

### `training/`

Training orchestration:

- `baseline.py`: fit and persist the Isolation Forest baseline.
- `autoencoder.py`: training loop, optimisation, checkpoint selection and reproducibility for the autoencoder.

Training code coordinates datasets, features and models; it should not duplicate low-level audio loading or feature extraction.

### `evaluation/`

Measure model behaviour on held-out data:

- `metrics.py`: dataset-level metrics and summary calculations.
- `localization.py`: compare window-level scores with known anomalous time regions where labels permit.

Evaluation must use held-out data and report the split and metric definitions. Do not tune on the test set.

### `inference/`

Use the trained artefacts to score new recordings:

- `predictor.py`: coordinate loading, segmentation, feature extraction and model scoring for one recording.
- `api.py`: future FastAPI application entry point. The API should call the predictor rather than reimplement ML logic.

### `tests/`

Tests mirror the application boundaries. Unit tests should cover deterministic components; integration tests can later check a small, legally usable fixture through multiple stages. Large MIMII files and model checkpoints should not be committed as test fixtures.

## Key design rules

1. **One preprocessing path:** training and inference must share the same audio and feature transformations.
2. **Explicit units:** represent sample rate in samples/second, window and hop lengths in seconds or samples with clear names, and scores with a documented direction.
3. **No data leakage:** split recordings deliberately before fitting transforms or models that learn from data.
4. **Reproducibility:** record dataset subset, split, parameters, random seeds, software versions and model artefact identifiers.
5. **Small interfaces:** pass arrays and metadata between stages; avoid a large framework or plugin architecture before it is needed.
6. **Honest evaluation:** report measured values only, with the evaluation protocol beside them.

## Important open decisions

These decisions should be made after inspecting MIMII, not guessed in advance:

- Which machine category and section to start with.
- Whether to keep the original sample rate or resample, and to what rate.
- Window duration and overlap.
- MFCC versus Log-Mel parameters.
- Normal-only training split and validation strategy.
- Score aggregation and threshold selection.
