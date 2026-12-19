import json

import pytest

from echo.cli import main
from echo.models import load_model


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
    assert metrics["auc"] > 0.9  # the injected whine is easy to spot

    loaded = load_model(model_dir)
    assert set(loaded.thresholds) == {"clip", "window"}


def test_tampered_weights_are_refused(toy_mimii, tmp_path):
    manifest = tmp_path / "split.csv"
    model_dir = tmp_path / "model"
    main(["split", "--root", str(toy_mimii), "--out", str(manifest)])
    main(["train", "--manifest", str(manifest), "--root", str(toy_mimii), "--out", str(model_dir)])

    with (model_dir / "model.joblib").open("ab") as f:
        f.write(b"\x00")
    with pytest.raises(ValueError, match="checksum"):
        load_model(model_dir)
