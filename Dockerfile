# syntax=docker/dockerfile:1.10
# Serving image: ONNX Runtime + FastAPI + the int8 model. No PyTorch, no training code.

FROM python:3.13-slim AS deps
COPY --from=ghcr.io/astral-sh/uv:0.13 /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never UV_PROJECT_ENVIRONMENT=/app/.venv
WORKDIR /src
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project
COPY src ./src
RUN uv sync --frozen --no-dev --no-editable

FROM python:3.13-slim AS runtime
LABEL org.opencontainers.image.title="ThemDau" \
      org.opencontainers.image.description="Restores Vietnamese diacritics (BiLSTM, ONNX Runtime)" \
      org.opencontainers.image.source="https://github.com/Avenger6406/themdau" \
      org.opencontainers.image.licenses="MIT"
# Security fixes released since the base image was built, then an unprivileged user. pip goes too:
# nothing installs packages at runtime, and the libraries pip bundles only widen what an attacker could use.
RUN apt-get update && apt-get upgrade --yes --no-install-recommends && rm -rf /var/lib/apt/lists/* \
 && python -m pip uninstall --yes --quiet pip \
 && groupadd --system --gid 10001 themdau \
 && useradd --system --uid 10001 --gid themdau --no-create-home --shell /usr/sbin/nologin themdau
WORKDIR /app
COPY --from=deps /app/.venv /app/.venv
COPY models/themdau.onnx models/bigram.npz models/vocab.json models/model.json ./models/
ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    THEMDAU_MODELS=/app/models \
    THEMDAU_THREADS=1
USER 10001:10001
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s --start-period=10s --retries=3 \
  CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/healthz', timeout=2)"]
CMD ["uvicorn", "--factory", "themdau.api:create_app", "--host", "0.0.0.0", "--port", "8000"]
