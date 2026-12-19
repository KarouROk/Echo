# Architecture

## Data flow

```text
recordings (MIMII or synthetic)
    │  datasets.mimii.discover / split          -> manifest CSV (train / val / test)
    ▼
pipeline.load                                    mono float32, fixed sample rate
    ▼
audio.segmentation.segment                       1 s windows, 0.5 s hop, last window end-aligned
    ▼
features.log_mel                                 (n_windows, 64 mels, 30 frames), absolute dB
    ▼
detector.window_scores / frame_scores / band_scores
    ▼
models.scoring.score_recording                   clip score + ~33 ms timeline
    ▼
models.scoring.find_segments                     anomalous [start, end) segments
```

`echo.pipeline` is the only place where audio is turned into features. Training, evaluation, the predictor and the streaming detector all call it (or `features.log_mel` with the same config), so the preprocessing can't drift between training and serving.

## Packages

| Package | Responsibility |
|---|---|
| `audio/` | decoding, channel selection, resampling, validation, windowing |
| `datasets/` | MIMII discovery, the split protocol, manifest I/O, synthetic fault generation |
| `features/` | log-Mel, MFCC, per-window summary vectors, mel band frequencies |
| `models/` | detectors behind one small interface, plus all scoring logic |
| `training/` | fitting, threshold calibration and saving model directories |
| `evaluation/` | clip metrics (AUC, pAUC, F1) and localisation metrics |
| `inference/` | predictor, streaming detector, live profile, FastAPI app, dashboard |

## Detector interface

Every detector implements:

```python
window_scores(log_mel_db) -> (n_windows,)        # required
frame_scores(log_mel_db)  -> (n_windows, n_frames)   # optional, finer localisation
band_scores(log_mel_db)   -> (n_windows, n_mels)     # optional, explanations
save(out_dir) / load(weights, ...)
```

The baselines only provide `window_scores`; the scoring code repeats that score over the window's frames. The autoencoder provides all three from its squared reconstruction error map.

## Localisation

Windows overlap, so each instant is covered by several of them. `score_timeline` places each window's frame scores on a common grid (one cell per spectrogram frame, about 33 ms) and averages every contribution that lands in a cell. The timeline is median-filtered (0.25 s) and compared with the frame threshold; runs above it become segments, merged across gaps under 0.1 s and dropped if shorter than 0.1 s.

## Thresholds

Both thresholds are quantiles of scores on the **validation** split, which only contains normal clips:

- clip threshold: 95th percentile of validation clip scores
- frame threshold: 99th percentile of validation timeline values

The test split is used for evaluation only.

## Model directory

```text
config.json     full Config used for training
metadata.json   kind, thresholds, training summary, library versions, weights SHA-256
model.joblib    (baselines)  or  model.pt (autoencoder state dict)
```

`artifacts.read_artifact` checks the checksum before anything is deserialised.

## Streaming

`StreamingDetector` buffers incoming samples and scores each full window as soon as it is available, advancing by the hop. The per-window decision goes through `Alarm`, which needs 2 consecutive windows above threshold to raise and 4 below to clear.

`LiveSession` wraps this for learn mode: it records `learn_seconds` of audio, fits a `LiveProfile` (per-band Gaussian on level-normalised summary vectors) on the first 70% and sets the threshold to 1.5× the highest score on the remaining 30%.

## Design rules

1. One preprocessing path for training and inference.
2. Higher score = more anomalous, everywhere.
3. Models are fitted on normal training clips only; thresholds come from normal validation clips; test is for reporting.
4. Every model directory is self-describing (config, thresholds, versions, checksum).
5. Report measured numbers only, with the protocol that produced them.
