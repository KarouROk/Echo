# Echo inference server: API + live dashboard.
#
#   docker build -t echo .
#   docker run --rm -p 8000:8000 echo                        # live "learn" mode only
#   docker run --rm -p 8000:8000 \
#       -v "$PWD/artifacts/models/fan_id_00:/model:ro" -e ECHO_MODEL_DIR=/model \
#       -e ECHO_API_KEY=change-me echo

FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy

RUN pip install --no-cache-dir uv==0.11.32

WORKDIR /app

# Dependencies first so they stay cached when only the source changes.
COPY pyproject.toml uv.lock README.md LICENSE ./
RUN uv sync --locked --no-dev --no-install-project

COPY src ./src
RUN uv sync --locked --no-dev

# Run as an unprivileged user; the model is mounted read-only.
RUN useradd --create-home --uid 10001 echo
USER echo

ENV PATH="/app/.venv/bin:$PATH"
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')"

CMD ["echo-ad", "serve", "--host", "0.0.0.0", "--port", "8000"]
