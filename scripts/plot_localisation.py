"""Figure: where in a clip each model thinks the anomaly is.

    uv run python scripts/plot_localisation.py --bench artifacts/benchmark \
        --out docs/images/localisation.png

Uses the dataset and models written by ``benchmark_synthetic.py``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import librosa
import matplotlib.pyplot as plt

from echo.datasets import mimii
from echo.datasets.synthetic import read_events
from echo.inference import Predictor
from echo.models.scoring import score_recording
from echo.pipeline import featurize, load

MODELS = {"gmm": ("GMM baseline", "#8b95a1"), "autoencoder": ("Autoencoder", "#0d9488")}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bench", default="artifacts/benchmark")
    parser.add_argument("--out", default="docs/images/localisation.png")
    parser.add_argument("--machine", default="synthetic_fan/id_00")
    parser.add_argument("--index", type=int, default=0, help="which faulty test clip to plot")
    args = parser.parse_args()

    bench = Path(args.bench)
    events = read_events(bench / "data" / "events.csv")
    recs = mimii.select(
        mimii.split(mimii.discover(bench / "data"), val_fraction=0.15), "test", args.machine
    )
    rec = [r for r in recs if r.is_anomalous][args.index]
    path = mimii.resolve(bench / "data", rec)
    model_root = bench / "models" / args.machine.replace("/", "_")

    fig, (ax_spec, ax_score) = plt.subplots(2, 1, figsize=(10, 5.2), sharex=True,
                                            gridspec_kw={"height_ratios": [1.1, 1]})  # fmt: skip
    first = Predictor.from_dir(model_root / "gmm")
    wave = load(path, first.cfg)
    mel = librosa.power_to_db(
        librosa.feature.melspectrogram(
            y=wave.samples, sr=wave.sample_rate, n_mels=64, n_fft=1024, hop_length=512
        )  # fmt: skip
    )
    ax_spec.imshow(mel, origin="lower", aspect="auto", cmap="magma",
                   extent=[0, wave.duration, 0, 64])  # fmt: skip
    ax_spec.set_ylabel("mel band")
    ax_spec.set_title(f"{rec.path}  (fault: {events[rec.path]})", fontsize=9, loc="left")

    for start, end in events[rec.path]:
        for ax in (ax_spec, ax_score):
            ax.axvspan(start, end, color="#f43f5e", alpha=0.15, lw=0)
    ax_score.plot([], [], color="#f43f5e", alpha=0.4, lw=8, label="true fault")

    for i, (kind, (label, colour)) in enumerate(MODELS.items()):
        predictor = Predictor.from_dir(model_root / kind)
        windows, spec = featurize(wave, predictor.cfg)
        scored = score_recording(predictor.model.detector, windows.starts, windows.window_seconds,
                                 spec, windows.duration, predictor.cfg.scoring)  # fmt: skip
        threshold = predictor.model.thresholds["frame"]
        tl = scored.timeline
        # baselines and the autoencoder use different units; plot relative to each threshold
        ax_score.plot(tl.times, tl.scores / threshold, color=colour, lw=1.6, label=label)
        for seg in predictor.predict_waveform(wave).segments:
            ax_score.plot([seg.start, seg.end], [-0.15 - 0.15 * i] * 2, color=colour, lw=4)

    ax_score.axhline(1.0, color="#fbbf24", ls="--", lw=1, label="threshold")
    ax_score.set_ylim(-0.55, 3.5)  # the baseline peaks far higher; the shape is what matters
    ax_score.set_ylabel("score / threshold")
    ax_score.set_xlabel("time (s)  —  bars below 0: detected segments")
    ax_score.legend(loc="upper right", fontsize=8, frameon=False, ncol=4)
    fig.tight_layout()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=130)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
