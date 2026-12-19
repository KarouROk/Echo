# Echo

[![CI](https://github.com/KarouROk/Echo/actions/workflows/ci.yml/badge.svg)](https://github.com/KarouROk/Echo/actions/workflows/ci.yml)

**Industrial acoustic anomaly detection: find when a machine starts to sound wrong, and when in the recording it happens.**

Echo is an end-to-end audio ML pipeline: MIMII-style recordings go in, and you get a clip-level anomaly decision, the time segments that sound abnormal and the frequency bands responsible. It ships baselines (Isolation Forest, GMM), a PyTorch convolutional autoencoder, a FastAPI service and a live dashboard that can learn a machine from your microphone in about 20 seconds.

![Live dashboard](docs/images/dashboard.jpg)

## Highlights

- **Reproducible pipeline**: seeded per-machine splits exported to CSV, a single preprocessing path shared by training and inference, and a TOML config saved with every model.
- **Log-Mel features** and summary vectors (log-Mel or MFCC) for the classical baselines.
- **Three detectors**: Isolation Forest, Gaussian mixture and a convolutional autoencoder trained on normal sound only.
- **Localisation**: overlapping window scores are merged into a ~33 ms score timeline, then thresholded into anomalous segments. The autoencoder's per-frame reconstruction error gives much tighter segments than one score per window.
- **Ground truth for localisation**: MIMII only labels whole clips, so Echo can generate machine audio with faults (clicks, whine, rubbing, knocks) injected at known times, and score frame AUC, IoU and event recall against them.
- **Explanations**: for the autoencoder, each detected segment lists the frequency bands with the largest error ("most of the deviation is around 3.5 kHz").
- **Real-time streaming** over WebSocket with alarm hysteresis, and a **learn-this-machine mode** that needs no dataset.
- **Secure-by-default API**: upload size limits, in-memory decoding, optional API key (constant-time check), same-origin WebSocket check, and checksummed model files loaded with `weights_only=True`.

## Results

Synthetic benchmark: 3 machines, 120 normal and 40 faulty 10 s clips each, held-out test split, averaged over machines. Reproduce with `uv run python scripts/benchmark_synthetic.py`.

| Model | AUC | pAUC | Frame AUC | IoU | Event recall | Segment precision |
|---|---|---|---|---|---|---|
| Isolation Forest | 0.744 | 0.566 | 0.849 | 0.278 | 0.450 | 0.789 |
| GMM | 0.982 | 0.946 | 0.974 | 0.517 | 0.942 | 0.920 |
| Autoencoder | 0.970 | 0.941 | 0.945 | **0.730** | 0.925 | 0.670 |

The GMM is a strong clip-level baseline. The autoencoder matches it on detection and improves temporal overlap with the true fault (IoU 0.52 → 0.73), because it scores every spectrogram frame instead of whole windows. Its weak spot is precision: it produces more short, spurious segments, which is the next thing to work on.

![Localisation example](docs/images/localisation.png)

*Same faulty clip, two models. The GMM flags a 2 s region around the fault; the autoencoder's segment hugs the actual clicks.*

These numbers come from synthetic data and say nothing about MIMII performance; see [Running on MIMII](#running-on-mimii).

## Quick start

Requires Python 3.11 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run pytest
```

End to end on synthetic data (about 2 minutes on a laptop CPU):

```bash
uv run echo-ad make-synthetic --out data/synthetic --machines 1
uv run echo-ad split --root data/synthetic --out data/splits/synthetic.csv --val-fraction 0.15
uv run echo-ad train --manifest data/splits/synthetic.csv --root data/synthetic \
    --model autoencoder --out artifacts/models/synthetic_ae --jobs 4
uv run echo-ad evaluate --model-dir artifacts/models/synthetic_ae \
    --manifest data/splits/synthetic.csv --root data/synthetic \
    --events data/synthetic/events.csv
```

Score a single file:

```bash
uv run echo-ad predict --model-dir artifacts/models/synthetic_ae \
    --file data/synthetic/synthetic_fan/id_00/abnormal/00000006.wav
```

## Live dashboard

```bash
uv run echo-ad serve                                        # learn mode only
uv run echo-ad serve --model-dir artifacts/models/synthetic_ae
```

Open http://127.0.0.1:8000, pick **Microphone** and **Learn this machine**, and point the laptop at something with a steady sound: a fan, a fridge, a 3D printer. After it has learnt the sound, tap near it, change the fan speed or play a tone, and watch the alarm and the affected frequencies.

Learn mode fits a simple per-band profile of the sound (mean and spread of every mel band, level-normalised so moving the microphone doesn't count as a fault). It tunes its threshold on the last 30% of what it heard, so the threshold reflects how much normal sound drifts over time.

## Running on MIMII

[MIMII](https://zenodo.org/records/3384388) contains 10 s, 8-channel, 16 kHz recordings of fans, pumps, valves and slide rails at three SNRs. Unzip the archives you want under `data/raw/mimii/`, then train one model per machine:

```bash
uv run echo-ad split --root data/raw/mimii --group fan/id_00 --out data/splits/fan_id_00.csv
uv run echo-ad train --manifest data/splits/fan_id_00.csv --root data/raw/mimii \
    --model gmm --out artifacts/models/fan_id_00_gmm --jobs 8
uv run echo-ad evaluate --model-dir artifacts/models/fan_id_00_gmm \
    --manifest data/splits/fan_id_00.csv --root data/raw/mimii --out artifacts/fan_id_00_gmm.json
```

The split follows the usual protocol: all abnormal clips plus the same number of normal clips form the test set, and models only ever see normal audio. Thresholds are calibrated on a held-out normal validation slice, never on test data. pAUC uses max FPR = 0.1, as in DCASE.

## API

| Method | Path | |
|---|---|---|
| `GET` | `/health` | liveness, whether a model is loaded and whether auth is on |
| `GET` | `/model` | model kind, thresholds, training date |
| `POST` | `/predict` | multipart upload of an audio file, returns score, decision, segments and window scores |
| `WS` | `/ws/stream` | real-time scoring of float32 PCM (see `echo/inference/api.py` for the protocol) |
| `GET` | `/` | the dashboard |

```bash
curl -F file=@clip.wav -H "X-API-Key: $ECHO_API_KEY" http://127.0.0.1:8000/predict
```

Response for a synthetic clip with a rubbing fault injected between 8.13 s and 9.80 s (rounded, windows truncated):

```json
{
  "clip_score": 0.67,
  "threshold": 0.57,
  "is_anomalous": true,
  "duration": 10.0,
  "segments": [{"start": 8.13, "end": 9.9, "peak": 1.15, "top_bands_hz": [1903.6, 1814.6, 1498.5]}],
  "windows": [{"start": 0.0, "end": 1.0, "score": 0.59}, {"start": 0.5, "end": 1.5, "score": 0.55}]
}
```

Configuration is through environment variables: `ECHO_MODEL_DIR`, `ECHO_API_KEY`, `ECHO_MAX_UPLOAD_MB` and `ECHO_ALLOWED_ORIGINS`.

### Docker

```bash
docker build -t echo .
docker run --rm -p 8000:8000 \
    -v "$PWD/artifacts/models/synthetic_ae:/model:ro" \
    -e ECHO_MODEL_DIR=/model -e ECHO_API_KEY=change-me echo
```

The image installs PyTorch from PyPI, which on Linux includes the CUDA libraries, so it is large. For a CPU-only deployment, install torch from the PyTorch CPU index instead.

## How it works

```text
wav ──► load (mono, 16 kHz) ──► 1 s windows, 0.5 s hop ──► log-Mel (64 bands)
                                                              │
                     ┌────────────────────────────────────────┤
                     ▼                                        ▼
       mean/std per band ──► IForest / GMM        conv autoencoder ──► error map
                     │        (score per window)              │   (per frame, per band)
                     └──────────────┬─────────────────────────┘
                                    ▼
             overlapping scores averaged on a ~33 ms timeline, median filtered
                                    │
               clip score ◄─────────┼─────────► segments above the frame threshold
```

- Scores always mean "higher is more anomalous".
- Two thresholds are calibrated on normal validation clips: a clip threshold (95th percentile of clip scores) and a frame threshold (99th percentile of timeline values).
- Segments shorter than 0.1 s are dropped and gaps under 0.1 s are merged.

More detail in [docs/architecture.md](docs/architecture.md).

## Project layout

```text
src/echo/
  audio/         loading, validation, windowing
  datasets/      MIMII discovery and splits, synthetic fault generator
  features/      log-Mel, MFCC, summary vectors
  models/        baselines, autoencoder, scoring and localisation logic
  training/      baseline and autoencoder training
  evaluation/    detection and localisation metrics
  inference/     predictor, streaming, FastAPI app, dashboard
  pipeline.py    the shared preprocessing path
  config.py      typed config loaded from TOML
  cli.py         echo-ad command line
configs/         default experiment config
scripts/         benchmark and figure generation
tests/           unit and integration tests (no dataset download needed)
```

## Security notes

- Oversized uploads are refused from their `Content-Length` before the body is read, the body is size-checked again while reading, and audio is decoded in memory. The duration limit is checked from the file header before decoding.
- The WebSocket caps message size, stream length and the number of concurrent streams, rejects cross-site origins and expects the API key in its first message rather than in the URL.
- Model directories store a SHA-256 of the weights, which is verified before loading. Autoencoder checkpoints are plain state dicts loaded with `weights_only=True`. Scikit-learn models are joblib pickles, so only load model directories you created.
- `echo-ad serve` binds to 127.0.0.1 unless told otherwise; set `ECHO_API_KEY` before exposing it.

## Development

```bash
uv run ruff check . && uv run ruff format --check .
uv run pytest
```

CI runs both on every push and pull request.

## License

Apache License 2.0. See [LICENSE](LICENSE).
