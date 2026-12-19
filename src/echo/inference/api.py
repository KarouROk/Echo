"""HTTP and WebSocket API, plus the live dashboard.

Run with ``echo-ad serve [--model-dir <dir>]`` and open http://127.0.0.1:8000.
Without a model only the live "learn this machine" mode is available.

Settings come from environment variables:

- ``ECHO_MODEL_DIR``         trained model directory (optional)
- ``ECHO_API_KEY``           if set, required in ``X-API-Key`` (HTTP) or the
                             first WebSocket message
- ``ECHO_MAX_UPLOAD_MB``     upload size limit, default 10
- ``ECHO_ALLOWED_ORIGINS``   extra comma-separated origins allowed to open
                             the WebSocket (same-origin is always allowed)
"""

from __future__ import annotations

import asyncio
import logging
import os
import secrets
from dataclasses import dataclass
from importlib import resources
from typing import Annotated
from urllib.parse import urlparse

import numpy as np
import soxr
from fastapi import (
    Depends,
    FastAPI,
    File,
    HTTPException,
    Request,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
    status,
)
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.security import APIKeyHeader

from echo import __version__
from echo.audio import AudioError
from echo.config import Config
from echo.inference.predictor import Predictor
from echo.inference.streaming import LiveSession, StreamingDetector, model_scorer

log = logging.getLogger(__name__)

_api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)
_CHUNK = 1 << 16
_MAX_WS_MESSAGE = 1 << 20  # 1 MiB, about 5 s of float32 audio at 48 kHz
_HELLO_TIMEOUT = 10.0  # seconds to send the first WebSocket message

# WebSocket close codes (RFC 6455)
_POLICY_VIOLATION = 1008
_TOO_BIG = 1009
_TRY_AGAIN_LATER = 1013


@dataclass(frozen=True)
class Settings:
    model_dir: str | None = None
    api_key: str | None = None
    max_upload_bytes: int = 10 * 1024 * 1024
    max_stream_seconds: float = 30 * 60
    max_streams: int = 4  # concurrent WebSocket sessions
    allowed_origins: tuple[str, ...] = ()

    @classmethod
    def from_env(cls, model_dir: str | None = None) -> Settings:
        origins = os.environ.get("ECHO_ALLOWED_ORIGINS", "")
        return cls(
            model_dir=model_dir or os.environ.get("ECHO_MODEL_DIR") or None,
            api_key=os.environ.get("ECHO_API_KEY") or None,
            max_upload_bytes=int(float(os.environ.get("ECHO_MAX_UPLOAD_MB", "10")) * 1024 * 1024),
            allowed_origins=tuple(o.strip() for o in origins.split(",") if o.strip()),
        )


def read_limited(upload: UploadFile, limit: int) -> bytes:
    """Read an upload in chunks and stop as soon as it exceeds ``limit`` bytes."""
    data = bytearray()
    while chunk := upload.file.read(_CHUNK):
        data += chunk
        if len(data) > limit:
            raise HTTPException(413, f"upload exceeds {limit} bytes")
    return bytes(data)


def key_matches(given: str | None, expected: str | None) -> bool:
    if expected is None:
        return True
    # constant-time comparison so the key can't be guessed byte by byte
    return given is not None and secrets.compare_digest(given.encode(), expected.encode())


def origin_allowed(origin: str | None, host: str | None, allowed: tuple[str, ...]) -> bool:
    """Block other websites from opening a WebSocket to this server from a visitor's browser.

    Browsers always send ``Origin``; scripts and CLI clients usually don't.
    """
    if origin is None or origin in allowed:
        return True
    return urlparse(origin).netloc == host


def create_app(settings: Settings, predictor: Predictor | None = None) -> FastAPI:
    if predictor is None and settings.model_dir:
        predictor = Predictor.from_dir(settings.model_dir)
    if settings.api_key is None:
        log.warning("ECHO_API_KEY is not set: the API accepts unauthenticated requests")

    def require_key(key: Annotated[str | None, Depends(_api_key_header)]) -> None:
        if not key_matches(key, settings.api_key):
            raise HTTPException(status.HTTP_401_UNAUTHORIZED, "invalid or missing API key")

    # (closures can't be referenced inside string annotations, hence Depends() defaults below)
    def require_model() -> Predictor:
        if predictor is None:
            raise HTTPException(503, "no model loaded; start the server with --model-dir")
        return predictor

    app = FastAPI(title="Echo", version=__version__, description="Acoustic anomaly detection")
    protected = [Depends(require_key)]
    active_streams = 0

    @app.middleware("http")
    async def limit_body_size(request: Request, call_next):
        """Refuse oversized uploads from the header, before the body is spooled to disk."""
        if request.method == "POST":
            length = request.headers.get("content-length")
            if length is None:
                return JSONResponse({"detail": "Content-Length required"}, status_code=411)
            # multipart framing adds a little on top of the file itself
            if not length.isdigit() or int(length) > settings.max_upload_bytes + 64 * 1024:
                return JSONResponse({"detail": "upload too large"}, status_code=413)
        return await call_next(request)

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    def dashboard() -> str:
        return resources.files("echo.inference").joinpath("static/index.html").read_text()

    @app.get("/health")
    def health() -> dict:
        return {
            "status": "ok",
            "model_loaded": predictor is not None,
            "auth_required": settings.api_key is not None,
        }

    @app.get("/model", dependencies=protected)
    def model_info(p: Predictor = Depends(require_model)) -> dict:
        meta = p.model.metadata
        return {
            "kind": meta["kind"],
            "groups": meta.get("groups", []),
            "thresholds": meta["thresholds"],
            "created_at": meta.get("created_at"),
            "sample_rate": p.cfg.audio.sample_rate,
            "window_seconds": p.cfg.window.seconds,
        }

    @app.post("/predict", dependencies=protected)
    def predict(file: Annotated[UploadFile, File()], p: Predictor = Depends(require_model)) -> dict:
        data = read_limited(file, settings.max_upload_bytes)
        try:
            prediction = p.predict(data)
        except AudioError as exc:
            raise HTTPException(422, str(exc)) from exc
        return prediction.to_dict()

    @app.websocket("/ws/stream")
    async def stream(ws: WebSocket) -> None:
        """Protocol:

        1. client sends JSON ``{"mode": "learn" | "model", "sample_rate": 48000,
           "learn_seconds": 20, "api_key": "..."}``
        2. client sends binary messages of mono little-endian float32 PCM
        3. server replies with JSON messages: ``learning`` (progress),
           ``ready`` (threshold) and ``score`` (one per scored window)
        """
        nonlocal active_streams
        if not origin_allowed(
            ws.headers.get("origin"), ws.headers.get("host"), settings.allowed_origins
        ):
            await ws.close(code=_POLICY_VIOLATION)
            return
        if active_streams >= settings.max_streams:
            await ws.close(code=_TRY_AGAIN_LATER)
            return
        active_streams += 1
        try:
            await ws.accept()
            await _serve_stream(ws)
        finally:
            active_streams -= 1

    async def _serve_stream(ws: WebSocket) -> None:

        try:
            hello = await asyncio.wait_for(ws.receive_json(), timeout=_HELLO_TIMEOUT)
            session, sample_rate = _start_session(hello, predictor, settings)
        except (TimeoutError, ValueError, KeyError, TypeError) as exc:
            await ws.send_json({"type": "error", "message": str(exc) or "bad hello"})
            await ws.close(code=_POLICY_VIOLATION)
            return
        except WebSocketDisconnect:
            return

        target_rate = session.cfg.audio.sample_rate
        resampler = (
            soxr.ResampleStream(sample_rate, target_rate, 1, dtype="float32")
            if sample_rate != target_rate
            else None
        )
        await ws.send_json({"type": "started", "mode": hello["mode"]})

        received = 0.0
        try:
            while True:
                data = await ws.receive_bytes()
                if len(data) > _MAX_WS_MESSAGE or len(data) % 4:
                    await ws.close(code=_TOO_BIG)
                    return
                received += len(data) / 4 / sample_rate
                if received > settings.max_stream_seconds:
                    await ws.send_json({"type": "error", "message": "stream length limit reached"})
                    await ws.close(code=_POLICY_VIOLATION)
                    return

                samples = np.frombuffer(data, dtype="<f4")
                samples = np.clip(np.nan_to_num(samples), -1.0, 1.0)
                if resampler is not None:
                    samples = resampler.resample_chunk(samples)
                for message in await run_in_threadpool(session.feed, samples):
                    await ws.send_json(message)
        except WebSocketDisconnect:
            pass

    return app


class _ModelSession:
    """Adapts a StreamingDetector to the same ``feed`` interface as LiveSession."""

    def __init__(self, predictor: Predictor):
        self.cfg: Config = predictor.cfg
        self.detector = StreamingDetector(
            self.cfg, model_scorer(predictor.model), predictor.model.thresholds["frame"]
        )

    def feed(self, samples: np.ndarray) -> list[dict]:
        return [u.to_dict() for u in self.detector.feed(samples)]


def _start_session(hello: dict, predictor: Predictor | None, settings: Settings):
    if not key_matches(hello.get("api_key"), settings.api_key):
        raise ValueError("invalid or missing API key")

    sample_rate = int(hello["sample_rate"])
    if not 8_000 <= sample_rate <= 192_000:
        raise ValueError("sample_rate must be between 8000 and 192000")

    mode = hello["mode"]
    if mode == "learn":
        cfg = Config.from_dict({"window": {"hop_seconds": 0.25}})  # more frequent updates
        return LiveSession(cfg, float(hello.get("learn_seconds", 20))), sample_rate
    if mode == "model":
        if predictor is None:
            raise ValueError("no model loaded on the server; use learn mode")
        return _ModelSession(predictor), sample_rate
    raise ValueError(f"unknown mode {mode!r}")


def __getattr__(name: str):
    """``uvicorn echo.inference.api:app`` builds the app from the environment lazily."""
    if name == "app":
        return create_app(Settings.from_env())
    raise AttributeError(name)
