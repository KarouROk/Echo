import io

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

from echo.cli import main
from echo.inference import Predictor
from echo.inference.api import Settings, create_app


@pytest.fixture(scope="module")
def model_dir(toy_mimii, tmp_path_factory):
    tmp = tmp_path_factory.mktemp("api")
    manifest = tmp / "split.csv"
    main(["split", "--root", str(toy_mimii), "--out", str(manifest), "--val-fraction", "0.25"])
    main(["train", "--manifest", str(manifest), "--root", str(toy_mimii),
          "--out", str(tmp / "model"), "--model", "gmm"])  # fmt: skip
    return tmp / "model"


@pytest.fixture(scope="module")
def predictor(model_dir):
    return Predictor.from_dir(model_dir)


def wav_bytes(seconds: float = 2.0, sr: int = 16_000) -> bytes:
    buf = io.BytesIO()
    t = np.arange(int(seconds * sr)) / sr
    sf.write(buf, 0.1 * np.sin(2 * np.pi * 120 * t), sr, format="WAV")
    return buf.getvalue()


def client(predictor, **settings) -> TestClient:
    return TestClient(create_app(Settings(**settings), predictor))


def test_predictor_on_anomalous_file(predictor, toy_mimii):
    path = next((toy_mimii / "6_dB_pump/pump/id_00/abnormal").glob("*.wav"))
    result = predictor.predict(path).to_dict()
    assert result["is_anomalous"]
    assert result["duration"] == pytest.approx(3.0)
    assert len(result["windows"]) == 5
    assert result["segments"] and result["segments"][0]["top_bands_hz"] == []


def test_health_and_model(predictor):
    c = client(predictor)
    assert c.get("/health").json()["status"] == "ok"
    info = c.get("/model").json()
    assert info["kind"] == "gmm"
    assert set(info["thresholds"]) == {"clip", "frame"}


def test_predict_upload(predictor):
    r = client(predictor).post("/predict", files={"file": ("a.wav", wav_bytes(), "audio/wav")})
    assert r.status_code == 200
    body = r.json()
    assert {"clip_score", "is_anomalous", "segments", "windows"} <= set(body)


def test_predict_rejects_non_audio(predictor):
    r = client(predictor).post("/predict", files={"file": ("a.wav", b"hello", "audio/wav")})
    assert r.status_code == 422


def test_predict_rejects_large_upload(predictor):
    c = client(predictor, max_upload_bytes=1000)
    r = c.post("/predict", files={"file": ("a.wav", wav_bytes(), "audio/wav")})
    assert r.status_code == 413


def test_api_key_required_when_configured(predictor):
    c = client(predictor, api_key="s3cret")
    assert c.get("/health").status_code == 200  # health stays open for probes
    assert c.get("/model").status_code == 401
    assert c.get("/model", headers={"X-API-Key": "wrong"}).status_code == 401
    assert c.get("/model", headers={"X-API-Key": "s3cret"}).status_code == 200


def test_dashboard_is_served(predictor):
    r = client(predictor).get("/")
    assert r.status_code == 200 and "ECHO" in r.text


def test_health_reports_capabilities():
    c = TestClient(create_app(Settings(api_key="k")))
    assert c.get("/health").json() == {
        "status": "ok",
        "model_loaded": False,
        "auth_required": True,
    }
    assert c.get("/model", headers={"X-API-Key": "k"}).status_code == 503


def test_websocket_learn_mode_with_resampling():
    sr = 48_000
    rng = np.random.default_rng(0)
    t = np.arange(12 * sr) / sr
    audio = (0.2 * np.sin(2 * np.pi * 150 * t) + 0.01 * rng.standard_normal(len(t))).astype("f4")

    c = TestClient(create_app(Settings()))
    with c.websocket_connect("/ws/stream") as ws:
        ws.send_json({"mode": "learn", "sample_rate": sr, "learn_seconds": 8})
        assert ws.receive_json() == {"type": "started", "mode": "learn"}
        for i in range(0, len(audio), 12_000):  # 0.25 s chunks
            ws.send_bytes(audio[i : i + 12_000].tobytes())
        types = set()
        while "score" not in types:
            types.add(ws.receive_json()["type"])
    assert {"learning", "ready", "score"} <= types


def test_websocket_model_mode(predictor, toy_mimii):
    audio, sr = sf.read(next((toy_mimii / "6_dB_pump/pump/id_00/abnormal").glob("*.wav")))
    with client(predictor).websocket_connect("/ws/stream") as ws:
        ws.send_json({"mode": "model", "sample_rate": sr})
        assert ws.receive_json()["type"] == "started"
        ws.send_bytes(audio.astype("<f4").tobytes())
        msg = ws.receive_json()
    assert msg["type"] == "score" and msg["time"] == 1.0


@pytest.mark.parametrize(
    "hello",
    [
        {"mode": "learn", "sample_rate": 1},
        {"mode": "dance", "sample_rate": 16_000},
        {"mode": "model", "sample_rate": 16_000},  # no model loaded
        {"sample_rate": 16_000},
    ],
)
def test_websocket_rejects_bad_hello(hello):
    with TestClient(create_app(Settings())).websocket_connect("/ws/stream") as ws:
        ws.send_json(hello)
        assert ws.receive_json()["type"] == "error"


def test_websocket_requires_api_key():
    c = TestClient(create_app(Settings(api_key="k")))
    with c.websocket_connect("/ws/stream") as ws:
        ws.send_json({"mode": "learn", "sample_rate": 16_000})
        assert ws.receive_json() == {"type": "error", "message": "invalid or missing API key"}
    with c.websocket_connect("/ws/stream") as ws:
        ws.send_json({"mode": "learn", "sample_rate": 16_000, "api_key": "k"})
        assert ws.receive_json()["type"] == "started"


def test_websocket_rejects_foreign_origin():
    from starlette.websockets import WebSocketDisconnect

    c = TestClient(create_app(Settings()))
    with (
        pytest.raises(WebSocketDisconnect),
        c.websocket_connect("/ws/stream", headers={"origin": "https://evil.example"}) as ws,
    ):
        ws.receive_json()


def test_upload_rejected_from_content_length(predictor):
    c = client(predictor, max_upload_bytes=1000)
    r = c.post("/predict", content=b"x" * 10, headers={"content-length": str(10**9)})
    assert r.status_code == 413


def test_concurrent_stream_limit():
    from starlette.websockets import WebSocketDisconnect

    c = TestClient(create_app(Settings(max_streams=1)))
    with c.websocket_connect("/ws/stream") as first:
        first.send_json({"mode": "learn", "sample_rate": 16_000})
        assert first.receive_json()["type"] == "started"
        with pytest.raises(WebSocketDisconnect), c.websocket_connect("/ws/stream") as second:
            second.receive_json()
    with c.websocket_connect("/ws/stream") as again:  # slot freed after disconnect
        again.send_json({"mode": "learn", "sample_rate": 16_000})
        assert again.receive_json()["type"] == "started"
