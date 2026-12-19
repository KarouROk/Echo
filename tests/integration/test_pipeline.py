import json

import pytest

from echo.cli import main
from echo.config import AutoencoderConfig, Config
from echo.datasets.mimii import read_manifest
from echo.evaluation.run import evaluate
from echo.models import load_model
from echo.training.autoencoder import train_autoencoder


@pytest.mark.parametrize("model", ["isolation_forest", "gmm"])
def test_split_train_evaluate(toy_mimii, tmp_path, model):
    manifest = tmp_path / "split.csv"
    model_dir = tmp_path / "model"
    report = tmp_path / "report.json"

    main(["split", "--root", str(toy_mimii), "--out", str(manifest), "--val-fraction", "0.25"])
    main(["train", "--manifest", str(manifest), "--root", str(toy_mimii),
          "--out", str(model_dir), "--model", model])  # fmt: skip
    main(["evaluate", "--model-dir", str(model_dir), "--manifest", str(manifest),
          "--root", str(toy_mimii), "--out", str(report)])  # fmt: skip

    metrics = json.loads(report.read_text())["clip"]
    assert metrics["n_anomalous"] == 6
    assert metrics["auc"] > 0.75  # well above chance; the toy set has only 12 test clips

    loaded = load_model(model_dir)
    assert set(loaded.thresholds) == {"clip", "frame"}


def test_tampered_weights_are_refused(toy_mimii, tmp_path):
    manifest = tmp_path / "split.csv"
    model_dir = tmp_path / "model"
    main(["split", "--root", str(toy_mimii), "--out", str(manifest)])
    main(["train", "--manifest", str(manifest), "--root", str(toy_mimii), "--out", str(model_dir)])

    with (model_dir / "model.joblib").open("ab") as f:
        f.write(b"\x00")
    with pytest.raises(ValueError, match="checksum"):
        load_model(model_dir)


def test_autoencoder_pipeline(toy_mimii, tmp_path):
    manifest = tmp_path / "split.csv"
    main(["split", "--root", str(toy_mimii), "--out", str(manifest), "--val-fraction", "0.25"])
    recordings = read_manifest(manifest)
    cfg = Config(autoencoder=AutoencoderConfig(epochs=3, base_channels=8, latent_channels=4))

    model_dir = train_autoencoder(recordings, toy_mimii, cfg, tmp_path / "ae", device="cpu")
    meta = json.loads((model_dir / "metadata.json").read_text())
    assert meta["kind"] == "autoencoder"
    assert len(meta["history"]) == 3

    report = evaluate(model_dir, recordings, toy_mimii)
    assert 0.0 <= report["clip"]["auc"] <= 1.0
