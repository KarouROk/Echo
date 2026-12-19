"""HTTP API around the predictor.

Run with ``echo-ad serve --model-dir <dir>`` or, for deployment::

    ECHO_MODEL_DIR=artifacts/models/fan_id_00 uvicorn echo.inference.api:app

Settings come from environment variables:

- ``ECHO_MODEL_DIR``    trained model directory (required)
- ``ECHO_API_KEY``      if set, every request must send it in ``X-API-Key``
- ``ECHO_MAX_UPLOAD_MB`` upload size limit, default 10
"""

from __future__ import annotations

import logging
import os
import secrets
from dataclasses import dataclass
from typing import Annotated

from fastapi import Depends, FastAPI, File, HTTPException, Request, UploadFile, status
from fastapi.security import APIKeyHeader

from echo import __version__
from echo.audio import AudioError
from echo.inference.predictor import Predictor

log = logging.getLogger(__name__)

_api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)
_CHUNK = 1 << 16


@dataclass(frozen=True)
class Settings:
    model_dir: str
    api_key: str | None = None
    max_upload_bytes: int = 10 * 1024 * 1024

    @classmethod
    def from_env(cls) -> Settings:
        model_dir = os.environ.get("ECHO_MODEL_DIR")
        if not model_dir:
            raise RuntimeError("set ECHO_MODEL_DIR to a trained model directory")
        return cls(
            model_dir=model_dir,
            api_key=os.environ.get("ECHO_API_KEY") or None,
            max_upload_bytes=int(float(os.environ.get("ECHO_MAX_UPLOAD_MB", "10")) * 1024 * 1024),
        )


def read_limited(upload: UploadFile, limit: int) -> bytes:
    """Read an upload in chunks and stop as soon as it exceeds ``limit`` bytes."""
    data = bytearray()
    while chunk := upload.file.read(_CHUNK):
        data += chunk
        if len(data) > limit:
            raise HTTPException(413, f"upload exceeds {limit} bytes")
    return bytes(data)


def create_app(settings: Settings, predictor: Predictor | None = None) -> FastAPI:
    predictor = predictor or Predictor.from_dir(settings.model_dir)
    if settings.api_key is None:
        log.warning("ECHO_API_KEY is not set: the API accepts unauthenticated requests")

    def require_key(key: Annotated[str | None, Depends(_api_key_header)]) -> None:
        if settings.api_key is None:
            return
        # constant-time comparison so the key can't be guessed byte by byte
        if key is None or not secrets.compare_digest(key.encode(), settings.api_key.encode()):
            raise HTTPException(status.HTTP_401_UNAUTHORIZED, "invalid or missing API key")

    app = FastAPI(title="Echo", version=__version__, description="Acoustic anomaly detection")
    app.state.predictor = predictor
    app.state.settings = settings
    protected = [Depends(require_key)]

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/model", dependencies=protected)
    def model_info() -> dict:
        meta = predictor.model.metadata
        return {
            "kind": meta["kind"],
            "groups": meta.get("groups", []),
            "thresholds": meta["thresholds"],
            "created_at": meta.get("created_at"),
            "sample_rate": predictor.cfg.audio.sample_rate,
            "window_seconds": predictor.cfg.window.seconds,
        }

    @app.post("/predict", dependencies=protected)
    def predict(request: Request, file: Annotated[UploadFile, File()]) -> dict:
        data = read_limited(file, settings.max_upload_bytes)
        try:
            prediction = predictor.predict(data)
        except AudioError as exc:
            raise HTTPException(422, str(exc)) from exc
        return prediction.to_dict()

    return app


def __getattr__(name: str):
    """``uvicorn echo.inference.api:app`` builds the app from the environment lazily."""
    if name == "app":
        return create_app(Settings.from_env())
    raise AttributeError(name)
